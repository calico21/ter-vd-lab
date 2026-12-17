#!/usr/bin/env python3
"""
Global 14-DOF Chassis + IMU + Universal Tire Co-Identification (phi_calibrated_universal)
using Exact Reverse-Mode CasADi Adjoint Gradients on data/telemetry_ter26_corrected/ (calib split only).

Keeps Legacy v1 outputs/differentiable_deep_validation/ter26_adjoint_calibration_report.json
(phi_calibrated) completely untouched for fair apples-to-apples comparison.

Co-identifies the 22 observable parameters:
  - 19 vehicle/actuator/IMU parameters matching ter26_adjoint_calibration.ALL_OPT_NAMES
  - 3 observable tire adaptation scalars [lambda_mux, lambda_muy, lambda_ky] in [0.35, 1.15]
Freezes unobservable tire scalars strictly at 1.0:
  - lambda_kx = 1.0 (front_wheel_speed_present == False)
  - lambda_mz = 1.0 (no steering-torque / Mz sensor)
  - lambda_therm = 1.0 (ir_frames_found == 0; live 2-state thermo starts at 20.0 C ambient)

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import casadi as ca
import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.differentiable_casadi.vehicle_14dof_casadi import (  # noqa: E402
    DifferentiableVehicle14Dof,
    NTHETA,
    NU,
    NX,
    NY,
    PARAM_IDX,
    STATE_IDX,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead  # noqa: E402
from vd_correlation_lab.validation.ter26_adjoint_calibration import (  # noqa: E402
    ALL_OPT_NAMES,
    IMU_OPT_NAMES,
    N_ACT_OPT,
    N_IMU_OPT,
    N_PHI,
    N_THETA_OPT,
    THETA_OPT_NAMES,
    _default_act_params,
    _default_imu_params,
    build_imu_obs_function,
    build_smooth_rwd_ctrl_function,
    pack_phi,
    unpack_phi,
)

TIRE_OPT_NAMES: Tuple[str, ...] = ("lambda_mux", "lambda_muy", "kya_scale")
JOINT_OPT_NAMES: Tuple[str, ...] = ALL_OPT_NAMES + TIRE_OPT_NAMES
N_TIRE_OPT: int = len(TIRE_OPT_NAMES)  # 3
N_JOINT: int = len(JOINT_OPT_NAMES)    # 22

CALIB_RUN_IDS: Tuple[str, ...] = ("20261003T172622.377Z", "20261004T093600.310Z")
HELD_OUT_VAL_RUN_ID: str = "20261004T095356.855Z"


def _unpack_joint(
    phi_joint: np.ndarray, theta_base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack 22-dim phi_joint into (theta[28], act[4], imu[5])."""
    phi19 = phi_joint[:N_PHI]
    th, act, imu = unpack_phi(phi19, theta_base)
    th[PARAM_IDX["lambda_mux"]] = float(phi_joint[N_PHI + 0])
    th[PARAM_IDX["lambda_muy"]] = float(phi_joint[N_PHI + 1])
    th[PARAM_IDX["kya_scale"]] = float(phi_joint[N_PHI + 2])
    return th, act, imu


def _select_calib_windows(
    df: pd.DataFrame,
    model: DifferentiableVehicle14Dof,
    win_len: int = 180,
    n_per_run: int = 6,
    t_init_c: float = 20.0,
) -> List[Dict[str, Any]]:
    """Select stratified 1.8 s dynamic windows at 100 Hz strictly from calib track runs."""
    windows: List[Dict[str, Any]] = []
    for rid in CALIB_RUN_IDS:
        g = df[df["run_id"] == rid].iloc[::2].reset_index(drop=True)  # 200 Hz -> 100 Hz
        n = len(g)
        active = (g["is_active"].to_numpy(dtype=bool)) & (g["valid_for_sysid"].to_numpy(dtype=bool))
        vx = g["vx_ref_ms"].to_numpy(dtype=np.float64)
        ay = g["ay_ms2"].to_numpy(dtype=np.float64)
        ax = g["ax_ms2"].to_numpy(dtype=np.float64)
        wz = g["wz_rads"].to_numpy(dtype=np.float64)
        delta = g["delta_wheel_rad"].to_numpy(dtype=np.float64)
        thr = g["throttle"].to_numpy(dtype=np.float64)
        brk = g["brake"].to_numpy(dtype=np.float64)
        rpm_rl = g["omega_rl_rads"].to_numpy(dtype=np.float64) * (60.0 / (2.0 * math.pi))
        rpm_rr = g["omega_rr_rads"].to_numpy(dtype=np.float64) * (60.0 / (2.0 * math.pi))
        t_s = g["t_s"].to_numpy(dtype=np.float64)

        lat_cands: List[Tuple[float, int]] = []
        long_cands: List[Tuple[float, int]] = []
        mix_cands: List[Tuple[float, int]] = []
        step = 75
        for i0 in range(0, n - win_len - 1, step):
            sl = slice(i0, i0 + win_len)
            if not bool(np.all(active[sl])) or float(np.min(vx[sl])) < 4.0:
                continue
            lat_sc = float(np.std(ay[sl])) / 5.0 + float(np.std(wz[sl])) / 0.4
            long_sc = (
                float(np.std(ax[sl])) / 2.5
                + 1.0 * float(np.mean(thr[sl] > 0.15))
                + 1.5 * float(np.mean(brk[sl] > 0.10))
                + 1.0 * float(np.mean((thr[sl] < 0.05) & (brk[sl] < 0.02)))
            )
            mix_sc = 0.7 * lat_sc + 0.7 * long_sc - 0.5 * abs(float(np.mean(ax[sl])))
            lat_cands.append((lat_sc, i0))
            long_cands.append((long_sc - 0.3 * float(np.mean(np.abs(wz[sl]))), i0))
            mix_cands.append((mix_sc, i0))

        lat_cands.sort(key=lambda item: item[0], reverse=True)
        long_cands.sort(key=lambda item: item[0], reverse=True)
        mix_cands.sort(key=lambda item: item[0], reverse=True)

        picked: List[int] = []
        quotas = [("lateral", lat_cands, 2), ("longitudinal", long_cands, 2), ("mixed", mix_cands, max(n_per_run - 4, 2))]
        for kind, cands, quota in quotas:
            taken = 0
            for sc, i0 in cands:
                if any(abs(i0 - s) < win_len for s in picked):
                    continue
                picked.append(i0)
                sl = slice(i0, i0 + win_len)
                x0 = model.default_state(
                    vx=max(float(vx[i0]), 1.0),
                    vy=0.0,
                    wz=float(wz[i0]),
                    t_init_c=t_init_c,
                )
                x0[STATE_IDX["omega_RL"]] = float(rpm_rl[i0]) * (2.0 * math.pi / 60.0)
                x0[STATE_IDX["omega_RR"]] = float(rpm_rr[i0]) * (2.0 * math.pi / 60.0)
                windows.append(
                    {
                        "run_id": rid,
                        "i0": int(i0),
                        "t_start_s": round(float(t_s[i0]), 2),
                        "kind": kind,
                        "score": round(sc, 3),
                        "x0": x0,
                        "drv_seq": np.column_stack([delta[sl], thr[sl], brk[sl]]),
                        "obs_tgt": np.column_stack([wz[sl], ay[sl], ax[sl], vx[sl], rpm_rl[sl], rpm_rr[sl]]),
                    }
                )
                taken += 1
                if taken >= quota:
                    break
    return windows


def _window_loss_and_adjoint_universal(
    model: DifferentiableVehicle14Dof,
    fn_ctrl: ca.Function,
    fn_obs: ca.Function,
    fn_step_rev: ca.Function,
    fn_ctrl_rev: ca.Function,
    fn_obs_rev: ca.Function,
    x0: np.ndarray,
    drv_seq: np.ndarray,
    obs_target: np.ndarray,
    phi_joint: np.ndarray,
    w: np.ndarray,
    obs_weights: np.ndarray,
    compute_grad: bool = True,
) -> Tuple[float, np.ndarray]:
    """Forward rollout + exact reverse-mode CasADi VJP adjoint over a 40-state Universal 14-DOF window."""
    theta_base = model.default_theta()
    th, act, imu = _unpack_joint(phi_joint, theta_base)
    n = len(drv_seq)
    nx_eff = model.nx_eff

    xs = np.zeros((n + 1, nx_eff), dtype=np.float64)
    us = np.zeros((n, NU), dtype=np.float64)
    ys = np.zeros((n, NY), dtype=np.float64)
    obss = np.zeros((n, 6), dtype=np.float64)

    x = x0.copy()
    xs[0] = x
    loss = 0.0
    inv_n = 1.0 / float(n)

    for k in range(n):
        u_k = np.asarray(fn_ctrl(x[:NX], drv_seq[k], act), dtype=np.float64).ravel()
        x_next, y_k = model.step(x, u_k, th, w)
        obs_k = np.asarray(fn_obs(x_next[:NX], y_k, imu), dtype=np.float64).ravel()
        us[k] = u_k
        xs[k + 1] = x_next
        ys[k] = y_k
        obss[k] = obs_k
        diff = obs_k - obs_target[k]
        loss += 0.5 * float(np.dot(obs_weights, diff * diff)) * inv_n
        x = x_next

    if not compute_grad:
        return float(loss), np.zeros(N_JOINT, dtype=np.float64)

    lam_x = np.zeros(nx_eff, dtype=np.float64)
    grad_th_full = np.zeros(NTHETA, dtype=np.float64)
    grad_act = np.zeros(N_ACT_OPT, dtype=np.float64)
    grad_imu = np.zeros(N_IMU_OPT, dtype=np.float64)

    for k in range(n - 1, -1, -1):
        dL_dobs = obs_weights * (obss[k] - obs_target[k]) * inv_n
        adj_x_obs, adj_y_obs, adj_imu_k = fn_obs_rev(xs[k + 1][:NX], ys[k], imu, obss[k], dL_dobs)
        lam_x_tot = lam_x.copy()
        lam_x_tot[:NX] += np.asarray(adj_x_obs, dtype=np.float64).ravel()
        adj_y_np = np.asarray(adj_y_obs, dtype=np.float64).ravel()
        grad_imu += np.asarray(adj_imu_k, dtype=np.float64).ravel()

        adj_x_st, adj_u_st, adj_th_k, _ = fn_step_rev(
            xs[k], us[k], th, w, xs[k + 1], ys[k], lam_x_tot, adj_y_np
        )
        adj_u_np = np.asarray(adj_u_st, dtype=np.float64).ravel()
        grad_th_full += np.asarray(adj_th_k, dtype=np.float64).ravel()

        adj_x_ct, _, adj_act_k = fn_ctrl_rev(xs[k][:NX], drv_seq[k], act, us[k], adj_u_np)
        grad_act += np.asarray(adj_act_k, dtype=np.float64).ravel()
        lam_x = np.asarray(adj_x_st, dtype=np.float64).ravel()
        lam_x[:NX] += np.asarray(adj_x_ct, dtype=np.float64).ravel()

    grad_th_sub = np.array([grad_th_full[PARAM_IDX[name]] for name in THETA_OPT_NAMES], dtype=np.float64)
    grad_tire_sub = np.array([grad_th_full[PARAM_IDX[name]] for name in TIRE_OPT_NAMES], dtype=np.float64)
    grad_joint = np.concatenate([grad_th_sub, grad_act, grad_imu, grad_tire_sub])
    return float(loss), grad_joint


def run_universal_14dof_co_identification(
    corrected_parquet: Path | None = None,
    out_dir: Path | None = None,
    maxiter: int = 25,
) -> Dict[str, Any]:
    """Co-identify 14-DOF chassis + IMU + Universal Tire on the calib split only."""
    src = corrected_parquet or (REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet")
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2")
    dst.mkdir(parents=True, exist_ok=True)

    sysid_v2 = json.loads((dst / "ter26_sysid_results.json").read_text(encoding="utf-8"))
    obs_info = sysid_v2["observability"]
    t_init_c = float(obs_info.get("t_init_c", 20.0))

    # Build 40-state Universal 14-DOF model with base lambda_track=1.0 so theta[22..24] carry the tire head cleanly
    m_univ = DifferentiableVehicle14Dof(
        vehicle_id="ter26_rwd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        grip_profile="COLD_TEST_OCT",
        dt=0.01,
        rk4_substeps=2,
        use_universal_tire=True,
        include_thermal_states=True,
        universal_adaptation=TrackAdaptationHead(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    fn_ctrl = build_smooth_rwd_ctrl_function(0.2032)
    fn_obs = build_imu_obs_function(9.81)
    fn_step_rev = m_univ.fn_step.reverse(1)
    fn_ctrl_rev = fn_ctrl.reverse(1)
    fn_obs_rev = fn_obs.reverse(1)

    df = pd.read_parquet(src)
    train_windows = _select_calib_windows(df, m_univ, win_len=180, n_per_run=6, t_init_c=t_init_c)
    print(f"[univ-co-sysid] Selected {len(train_windows)} calib windows (1.8 s @ 100 Hz) from {CALIB_RUN_IDS}", flush=True)

    theta_nom = m_univ.default_theta()
    phi19_nom = pack_phi(theta_nom, _default_act_params(), _default_imu_params())
    lam_seed = sysid_v2["identified_lambda_track"]
    tire_nom = np.array([float(lam_seed["lambda_mux"]), float(lam_seed["lambda_muy"]), float(lam_seed["lambda_ky"])], dtype=np.float64)
    phi_joint_nom = np.concatenate([phi19_nom, tire_nom])

    ks_f = float(theta_nom[PARAM_IDX["k_spring_f"]])
    ks_r = float(theta_nom[PARAM_IDX["k_spring_r"]])
    ka_f = float(theta_nom[PARAM_IDX["k_arb_f"]])
    ka_r = float(theta_nom[PARAM_IDX["k_arb_r"]])

    raw_bounds: List[Tuple[float, float]] = [
        (2.20, 5.50),               # cl_a
        (0.55, 2.00),               # cd_a
        (45.0, 115.0),              # i_zz
        (0.65 * ks_f, 1.50 * ks_f), # k_spring_f
        (0.65 * ks_r, 1.50 * ks_r), # k_spring_r
        (0.45 * ka_f, 2.00 * ka_f), # k_arb_f
        (0.45 * ka_r, 2.00 * ka_r), # k_arb_r
        (1800.0, 25000.0),          # k_steer_comp
        (0.04, 0.55),               # sigma_y
        (0.04, 0.45),               # sigma_x
        (0.75, 1.15),               # eta_drive
        (1500.0, 4200.0),           # k_brake_gain
        (0.52, 0.80),               # brake_bias_f
        (0.0, 240.0),               # f_coast_drag
        (-0.10, 0.10),              # imu_yaw_rad
        (-0.05, 0.05),              # imu_pitch_rad
        (-0.05, 0.05),              # imu_roll_rad
        (-0.45, 0.45),              # ax_bias
        (-0.45, 0.45),              # ay_bias
        (0.35, 1.15),               # lambda_mux
        (0.35, 1.15),               # lambda_muy
        (0.35, 1.15),               # kya_scale (lambda_ky)
    ]
    scales = np.array([
        1.5, 0.5, 20.0, 0.3 * ks_f, 0.3 * ks_r, 0.4 * ka_f, 0.4 * ka_r,
        5000.0, 0.15, 0.10,
        0.10, 600.0, 0.10, 80.0,
        0.04, 0.02, 0.02, 0.20, 0.20,
        0.25, 0.25, 0.25,
    ], dtype=np.float64)

    z_bounds = [
        ((lo - float(phi_joint_nom[j])) / float(scales[j]), (hi - float(phi_joint_nom[j])) / float(scales[j]))
        for j, (lo, hi) in enumerate(raw_bounds)
    ]
    reg_weights = np.array([
        2e-3, 2e-3, 2e-3, 3e-3, 3e-3, 3e-3, 3e-3, 2e-3, 1e-3, 2e-3,
        4e-3, 2e-3, 3e-3, 1e-3,
        6e-3, 1.5e-2, 1.5e-2, 1.5e-2, 1.5e-2,
        1e-3, 1e-3, 1e-3,
    ], dtype=np.float64)
    obs_weights = np.array([
        1.40 / (0.35 ** 2),    # wz [rad/s]
        1.20 / (4.50 ** 2),    # ay [m/s^2]
        1.40 / (2.00 ** 2),    # ax [m/s^2]
        1.20 / (1.80 ** 2),    # vx [m/s]
        0.90 / (85.0 ** 2),    # wheel_rpm_rl
        0.90 / (85.0 ** 2),    # wheel_rpm_rr
    ], dtype=np.float64)

    w_eval = m_univ.default_disturbance(t_tire_c=t_init_c, t_motor_c=55.0)
    inv_nw = 1.0 / float(len(train_windows))
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    def _obj_and_grad(z: np.ndarray) -> Tuple[float, np.ndarray]:
        phi_j = phi_joint_nom + z * scales
        tot_loss = 0.0
        tot_grad = np.zeros(N_JOINT, dtype=np.float64)
        for win in train_windows:
            lw, gw = _window_loss_and_adjoint_universal(
                m_univ, fn_ctrl, fn_obs, fn_step_rev, fn_ctrl_rev, fn_obs_rev,
                win["x0"], win["drv_seq"], win["obs_tgt"], phi_j, w_eval, obs_weights, compute_grad=True,
            )
            tot_loss += lw * inv_nw
            tot_grad += gw * inv_nw
        reg_loss = 0.5 * float(np.sum(reg_weights * (z ** 2)))
        total = tot_loss + reg_loss
        grad_z = tot_grad * scales + reg_weights * z
        history.append({
            "eval": len(history),
            "data_loss": round(float(tot_loss), 6),
            "total_loss": round(float(total), 6),
            "grad_norm": round(float(np.linalg.norm(grad_z)), 6),
        })
        print(
            f"  [Univ-14DOF L-BFGS-B] eval={len(history):2d} | data_loss={tot_loss:.5f} | |g|={np.linalg.norm(grad_z):.3e}",
            flush=True,
        )
        return float(total), grad_z

    # Quick 1-window AD vs FD sanity verification on lambda_muy before running L-BFGS-B
    w_chk = train_windows[0]
    phi_chk = phi_joint_nom.copy()
    l_chk, g_chk = _window_loss_and_adjoint_universal(
        m_univ, fn_ctrl, fn_obs, fn_step_rev, fn_ctrl_rev, fn_obs_rev,
        w_chk["x0"], w_chk["drv_seq"][:25], w_chk["obs_tgt"][:25], phi_chk, w_eval, obs_weights, compute_grad=True,
    )
    eps_fd = 1e-5
    pp = phi_chk.copy(); pp[N_PHI + 1] += eps_fd
    pm = phi_chk.copy(); pm[N_PHI + 1] -= eps_fd
    lp, _ = _window_loss_and_adjoint_universal(
        m_univ, fn_ctrl, fn_obs, fn_step_rev, fn_ctrl_rev, fn_obs_rev,
        w_chk["x0"], w_chk["drv_seq"][:25], w_chk["obs_tgt"][:25], pp, w_eval, obs_weights, compute_grad=False,
    )
    lm, _ = _window_loss_and_adjoint_universal(
        m_univ, fn_ctrl, fn_obs, fn_step_rev, fn_ctrl_rev, fn_obs_rev,
        w_chk["x0"], w_chk["drv_seq"][:25], w_chk["obs_tgt"][:25], pm, w_eval, obs_weights, compute_grad=False,
    )
    fd_grad = (lp - lm) / (2.0 * eps_fd)
    ad_grad = float(g_chk[N_PHI + 1])
    ad_fd_err = abs(ad_grad - fd_grad) / max(abs(fd_grad), abs(ad_grad), 1e-10)
    print(f"[univ-co-sysid] AD vs FD sanity (lambda_muy): ad={ad_grad:.6f}, fd={fd_grad:.6f}, rel_err={ad_fd_err:.2e}", flush=True)
    assert ad_fd_err < 1e-4, f"Adjoint gradient mismatch: {ad_fd_err}"

    res = minimize(
        _obj_and_grad,
        np.zeros(N_JOINT, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=z_bounds,
        options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-5},
    )
    wall_s = time.perf_counter() - t0
    phi_opt_joint = phi_joint_nom + res.x * scales
    phi19_opt = phi_opt_joint[:N_PHI]
    lmux_opt, lmuy_opt, lky_opt = [float(v) for v in phi_opt_joint[N_PHI:]]

    ad_opt = TrackAdaptationHead(
        lambda_mux=lmux_opt,
        lambda_muy=lmuy_opt,
        lambda_kx=1.0,
        lambda_ky=lky_opt,
        lambda_mz=1.0,
        lambda_therm=1.0,
    )

    param_summary: Dict[str, Any] = {}
    for j, name in enumerate(JOINT_OPT_NAMES):
        lo, hi = raw_bounds[j]
        val = float(phi_opt_joint[j])
        param_summary[name] = {
            "nominal": round(float(phi_joint_nom[j]), 6),
            "calibrated": round(val, 6),
            "bounds": [round(float(lo), 6), round(float(hi), 6)],
            "at_bound": bool(abs(val - lo) < 1e-4 or abs(val - hi) < 1e-4),
        }

    out = {
        "method": "Joint 22-param 14-DOF CasADi reverse-mode adjoint L-BFGS-B (use_universal_tire=True, include_thermal_states=True)",
        "data_source": str(src.relative_to(REPO_ROOT)),
        "calib_run_ids": list(CALIB_RUN_IDS),
        "held_out_val_run_id": HELD_OUT_VAL_RUN_ID,
        "n_calib_windows": len(train_windows),
        "window_len_samples_100hz": 180,
        "observability": obs_info,
        "frozen_parameters": {
            "lambda_kx": 1.0,
            "lambda_mz": 1.0,
            "lambda_therm": 1.0,
        },
        "ad_vs_fd_rel_err_check": float(ad_fd_err),
        "converged": bool(res.success),
        "message": str(res.message),
        "n_iterations": int(res.nit),
        "n_evaluations": int(res.nfev),
        "initial_data_loss": history[0]["data_loss"],
        "final_data_loss": history[-1]["data_loss"],
        "loss_reduction_pct": round(100.0 * (1.0 - history[-1]["data_loss"] / max(history[0]["data_loss"], 1e-12)), 3),
        "wall_time_s": round(wall_s, 2),
        "phi_calibrated_universal": phi19_opt.tolist(),
        "identified_lambda_track_14dof": ad_opt.to_dict(),
        "parameters": param_summary,
        "any_tire_lambda_at_bound": any(param_summary[k]["at_bound"] for k in TIRE_OPT_NAMES),
        "convergence_history": history,
    }
    (dst / "phi_calibrated_universal.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[univ-co-sysid] Saved phi_calibrated_universal.json in {wall_s:.1f}s | loss {out['initial_data_loss']:.4f} -> {out['final_data_loss']:.4f} "
        f"(-{out['loss_reduction_pct']:.1f}%) | lambda_track={ad_opt.to_dict()}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    run_universal_14dof_co_identification()

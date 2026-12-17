#!/usr/bin/env python3
"""
Direct 44-State Joint Adjoint Co-Identification (phi_calibrated_44dof_v2.json)
for TeR26 RWD + UniversalHybridTire v2 + TeR_Suspension v2.

Simultaneously co-identifies 28 physical parameters on the TeR26 calibration runs ONLY
using exact reverse-mode CasADi adjoint VJPs across:
  - Chassis / Suspension / Tire (13): cl_a, cd_a, i_zz, k_spring_f/r, k_arb_f/r,
      k_steer_comp, sigma_y, sigma_x, lambda_mux, lambda_muy, kya_scale
  - Nonlinear Pedal / Hydraulic Brake / Mechanical LSD (10): torque_scale_rwd,
      pedal_expo, drivetrain_drag_n, brake_gain_n, brake_bias_f, brake_expo,
      lsd_preload_nm, lsd_k_drive, lsd_k_coast, kappa_tc_onset
  - 3D IMU Mounting & Biases (5): imu_yaw_rad, imu_pitch_rad, imu_roll_rad, ax_bias, ay_bias

Features:
  - C-infinity nonlinear concave pedal-to-torque map for mid-throttle +3.5..+4.0 m/s^2
    and cornering drive balance without artificial induced drag drops.
  - Smooth C-infinity mechanical LSD on RWD rear axle (preload + drive/coast ramps).
  - Anti-lock hydraulic front bias calibration including omega_fl supervision.
  - Steering sensor saturation masking (|steer_deg| >= 20.5 deg) in wz/ay loss terms.
  - Strictly freezes unobservable lambda_kx = lambda_mz = lambda_therm = 1.0.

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

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import (  # noqa: E402
    sclip,
    smax,
    smin,
    spos,
)
from vd_correlation_lab.models.differentiable_casadi.vehicle_14dof_casadi import (  # noqa: E402
    NTHETA,
    NU,
    NX,
    NY,
    OUTPUT_IDX,
    PARAM_IDX,
    STATE_IDX,
    DifferentiableVehicle14Dof,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead  # noqa: E402

CALIB_RUN_IDS: Tuple[str, ...] = ("20261003T172622.377Z", "20261004T093600.310Z")
HELD_OUT_VAL_RUN_ID: str = "20261004T095356.855Z"

THETA_OPT_NAMES: Tuple[str, ...] = (
    "cl_a", "cd_a", "i_zz", "k_spring_f", "k_spring_r", "k_arb_f", "k_arb_r",
    "k_steer_comp", "sigma_y", "sigma_x",
    "lambda_mux", "lambda_muy", "kya_scale",
)  # 13

ACT_V2_NAMES: Tuple[str, ...] = (
    "torque_scale_rwd",
    "pedal_expo",
    "drivetrain_drag_n",
    "brake_gain_n",
    "brake_bias_f",
    "brake_expo",
    "lsd_preload_nm",
    "lsd_k_drive",
    "lsd_k_coast",
    "kappa_tc_onset",
)  # 10

IMU_OPT_NAMES: Tuple[str, ...] = (
    "imu_yaw_rad", "imu_pitch_rad", "imu_roll_rad", "ax_bias", "ay_bias", "re_scale_f", "re_scale_r",
)  # 7

ALL_30_NAMES: Tuple[str, ...] = THETA_OPT_NAMES + ACT_V2_NAMES + IMU_OPT_NAMES
ALL_29_NAMES: Tuple[str, ...] = ALL_30_NAMES
N_TH: int = len(THETA_OPT_NAMES)   # 13
N_ACT: int = len(ACT_V2_NAMES)     # 10
N_IMU: int = len(IMU_OPT_NAMES)    # 7
N_OPT: int = len(ALL_30_NAMES)     # 30


def default_act_v2_params() -> np.ndarray:
    return np.array([
        1.12,    # torque_scale_rwd
        0.72,    # pedal_expo (concave so 0.50 thr delivers stronger launch without spin chaos)
        40.0,    # drivetrain_drag_n (coast only)
        2400.0,  # brake_gain_n
        0.56,    # brake_bias_f (balanced front brake bias -> no false lockup)
        0.95,    # brake_expo
        28.0,    # lsd_preload_nm
        0.35,    # lsd_k_drive
        0.22,    # lsd_k_coast
        0.10,    # kappa_tc_onset (allows peak traction 8-12% slip ~85-90 rad/s, prevents runaway spin chaos)
    ], dtype=np.float64)


def build_upgraded_rwd_ctrl_function(wheel_r: float = 0.2032) -> ca.Function:
    """
    Build C2-smooth CasADi SX actuator + nonlinear pedal + hydraulic brake + LSD function:
      (x[32], drv[3] = [delta_rad, throttle, brake], phi_act[10]) -> u[9]
    """
    x = ca.SX.sym("x", NX)
    drv = ca.SX.sym("drv", 3)
    phi_act = ca.SX.sym("phi_act", N_ACT)

    delta_rad = drv[0]
    thr = sclip(drv[1], 0.0, 1.0, 1e-4)
    brk = sclip(drv[2], 0.0, 1.0, 1e-4)

    torque_scale = phi_act[0]
    pedal_expo = sclip(phi_act[1], 0.25, 1.60, 1e-3)
    drag_coast = spos(phi_act[2], 1e-2)
    k_brk_gain = phi_act[3]
    brk_bias_f = sclip(phi_act[4], 0.45, 0.70, 1e-4)
    brk_expo = sclip(phi_act[5], 0.50, 1.60, 1e-3)
    lsd_preload = spos(phi_act[6], 1e-2)
    lsd_k_drv = spos(phi_act[7], 1e-3)
    lsd_k_cst = spos(phi_act[8], 1e-3)
    kap_tc_on = sclip(phi_act[9], 0.06, 0.18, 1e-3)

    vx = x[STATE_IDX["vx"]]
    om_rl = x[STATE_IDX["omega_RL"]]
    om_rr = x[STATE_IDX["omega_RR"]]

    # Concave smooth pedal map: at thr = 0.50 with expo ~ 0.60, thr_eff ~ 0.66
    eps_t = 1e-3
    thr_eff = (ca.power(thr + eps_t, pedal_expo) - (eps_t ** pedal_expo)) / (
        (1.0 + eps_t) ** pedal_expo - (eps_t ** pedal_expo)
    )
    brk_eff = (ca.power(brk + eps_t, brk_expo) - (eps_t ** brk_expo)) / (
        (1.0 + eps_t) ** brk_expo - (eps_t ** brk_expo)
    )

    v_safe = smax(vx, 0.5, 1e-3)
    om_w = v_safe / wheel_r
    t_pwr_tot = (80000.0 * 0.96 * torque_scale) / smax(om_w, 1.0, 1e-3)
    t_nom_tot = 2.0 * 21.0 * 11.5 * 0.96 * torque_scale
    t_drv_each = 0.5 * thr_eff * smin(t_nom_tot, t_pwr_tot, 1.0)

    v_slip_den = smax(v_safe, 1.5, 1e-3)
    kap_rl = (om_rl * wheel_r - v_safe) / v_slip_den
    kap_rr = (om_rr * wheel_r - v_safe) / v_slip_den
    tc_rl = sclip(1.0 - spos(kap_rl - kap_tc_on, 1e-3) / 0.08, 0.05, 1.0, 1e-3)
    tc_rr = sclip(1.0 - spos(kap_rr - kap_tc_on, 1e-3) / 0.08, 0.05, 1.0, 1e-3)

    # Smooth coast-only drag (strictly OFF when thr > 0.03)
    g_thr = 0.5 * (1.0 - ca.tanh((thr - 0.025) / 0.012))
    g_brk = 0.5 * (1.0 - ca.tanh((brk - 0.020) / 0.012))
    g_spd = 0.5 * (1.0 + ca.tanh((v_safe - 1.5) / 0.25))
    coast_gate = g_thr * g_brk * g_spd

    t_brk_tot = (brk_eff * k_brk_gain + coast_gate * drag_coast) * wheel_r
    t_brk_f = 0.5 * brk_bias_f * t_brk_tot
    t_brk_r = 0.5 * (1.0 - brk_bias_f) * t_brk_tot

    t_rl_raw = t_drv_each * tc_rl
    t_rr_raw = t_drv_each * tc_rr
    t_axle = t_rl_raw + t_rr_raw - 2.0 * t_brk_r
    t_lock = lsd_preload + lsd_k_drv * spos(t_axle, 1.0) + lsd_k_cst * spos(-t_axle, 1.0)
    dt_lsd = t_lock * ca.tanh((om_rl - om_rr) / 1.5)

    u = ca.vertcat(
        delta_rad,
        0.0,
        0.0,
        t_rl_raw - dt_lsd,
        t_rr_raw + dt_lsd,
        t_brk_f,
        t_brk_f,
        t_brk_r,
        t_brk_r,
    )
    return ca.Function("upgraded_rwd_ctrl", [x, drv, phi_act], [u], ["x", "drv", "phi_act"], ["u"])


def build_imu_obs7_function() -> ca.Function:
    """
    7-channel observation map:
      obs = [wz, ay_imu, ax_imu, vx, rpm_rl, rpm_rr, omega_fl]
    """
    x = ca.SX.sym("x", NX)
    y = ca.SX.sym("y", NY)
    phi_imu = ca.SX.sym("phi_imu", N_IMU)

    psi_m = phi_imu[0]
    theta_m = phi_imu[1]
    phi_m = phi_imu[2]
    ax_b0 = phi_imu[3]
    ay_b0 = phi_imu[4]
    re_scale_f = sclip(phi_imu[5], 0.92, 1.08, 1e-4)
    re_scale_r = sclip(phi_imu[6], 0.92, 1.12, 1e-4)

    ax_body = y[OUTPUT_IDX["ax"]]
    ay_body = y[OUTPUT_IDX["ay"]]
    az_imu = y[OUTPUT_IDX["az"]]

    cy, sy = ca.cos(psi_m), ca.sin(psi_m)
    cp, sp = ca.cos(theta_m), ca.sin(theta_m)
    cr, sr = ca.cos(phi_m), ca.sin(phi_m)

    ax_tilt = cp * ax_body + sp * az_imu
    ay_tilt = cr * ay_body - sr * az_imu
    ax_obs = cy * ax_tilt - sy * ay_tilt + ax_b0
    ay_obs = sy * ax_tilt + cy * ay_tilt + ay_b0

    rpm_scale = 60.0 / (2.0 * math.pi)
    obs = ca.vertcat(
        x[STATE_IDX["wz"]],
        ay_obs,
        ax_obs,
        x[STATE_IDX["vx"]],
        (x[STATE_IDX["omega_RL"]] / re_scale_r) * rpm_scale,
        (x[STATE_IDX["omega_RR"]] / re_scale_r) * rpm_scale,
        x[STATE_IDX["omega_FL"]] / re_scale_f,
    )
    return ca.Function("imu_obs7_map", [x, y, phi_imu], [obs], ["x", "y", "phi_imu"], ["obs"])


def unpack_phi_30(phi: np.ndarray, theta_base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    th = theta_base.copy()
    for j, name in enumerate(THETA_OPT_NAMES):
        th[PARAM_IDX[name]] = float(phi[j])
    act = phi[N_TH:N_TH + N_ACT].copy()
    imu_raw = phi[N_TH + N_ACT:].copy()
    imu = np.zeros(N_IMU, dtype=np.float64)
    imu[5] = 1.0
    imu[6] = 1.0
    k = min(len(imu_raw), N_IMU)
    if k > 0:
        imu[:k] = imu_raw[:k]
    if len(imu_raw) == 6:
        imu[6] = imu_raw[5]
    return th, act, imu


unpack_phi_29 = unpack_phi_30
unpack_phi_28 = unpack_phi_30


def pack_phi_30(th: np.ndarray, act: np.ndarray, imu: np.ndarray) -> np.ndarray:
    v_th = np.array([float(th[PARAM_IDX[name]]) for name in THETA_OPT_NAMES], dtype=np.float64)
    return np.concatenate([v_th, np.asarray(act, dtype=np.float64), np.asarray(imu, dtype=np.float64)])


pack_phi_29 = pack_phi_30


def _select_calib_windows(
    df: pd.DataFrame,
    model: DifferentiableVehicle14Dof,
    win_len: int = 160,
    t_init_c: float = 20.0,
) -> List[Dict[str, Any]]:
    windows: List[Dict[str, Any]] = []
    for rid in CALIB_RUN_IDS:
        g = df[df["run_id"] == rid].iloc[::2].reset_index(drop=True)  # 100 Hz
        n = len(g)
        active = (g["is_active"].to_numpy(dtype=bool)) & (g["valid_for_sysid"].to_numpy(dtype=bool))
        vx = g["vx_ref_ms"].to_numpy(dtype=np.float64)
        ay = g["ay_cg_ms2"].to_numpy(dtype=np.float64)
        ax = g["ax_cg_ms2"].to_numpy(dtype=np.float64)
        wz = g["wz_rads"].to_numpy(dtype=np.float64)
        delta = g["delta_wheel_rad"].to_numpy(dtype=np.float64)
        steer_deg = g["steer_deg"].to_numpy(dtype=np.float64)
        thr = g["throttle"].to_numpy(dtype=np.float64)
        brk = g["brake"].to_numpy(dtype=np.float64)
        om_fl = g["omega_fl_rads"].to_numpy(dtype=np.float64)
        rpm_rl = g["omega_rl_rads"].to_numpy(dtype=np.float64) * (60.0 / (2.0 * math.pi))
        rpm_rr = g["omega_rr_rads"].to_numpy(dtype=np.float64) * (60.0 / (2.0 * math.pi))
        t_s = g["t_s"].to_numpy(dtype=np.float64)

        cands: Dict[str, List[Tuple[float, int]]] = {"peak_lat": [], "mid_accel": [], "heavy_brk": [], "sust_corner": []}
        for i0 in range(0, n - win_len - 1, 70):
            sl = slice(i0, i0 + win_len)
            if not bool(np.all(active[sl])) or float(np.min(vx[sl])) < 3.5:
                continue
            sat_frac = float(np.mean(np.abs(steer_deg[sl]) >= 20.5))
            if sat_frac > 0.30:
                continue
            cands["peak_lat"].append((float(np.percentile(np.abs(ay[sl]), 95)) + 2.0 * float(np.std(wz[sl])), i0))
            cands["mid_accel"].append((float(np.mean((thr[sl] > 0.35) & (brk[sl] < 0.02))) * (1.0 + float(np.max(ax[sl]))), i0))
            cands["heavy_brk"].append((float(np.mean(brk[sl] > 0.15)) * (1.0 + float(np.max(-ax[sl]))), i0))
            cands["sust_corner"].append((float(np.mean((np.abs(ay[sl]) > 8.0) & (brk[sl] < 0.02))), i0))

        picked: List[int] = []
        quotas = [("peak_lat", 2), ("mid_accel", 1), ("heavy_brk", 1), ("sust_corner", 1)]
        for kind, q in quotas:
            cands[kind].sort(key=lambda item: item[0], reverse=True)
            taken = 0
            for sc, i0 in cands[kind]:
                if any(abs(i0 - p) < win_len for p in picked):
                    continue
                picked.append(i0)
                sl = slice(i0, i0 + win_len)
                x0 = model.default_state(vx=max(float(vx[i0]), 1.0), vy=0.0, wz=float(wz[i0]), t_init_c=t_init_c)
                x0[STATE_IDX["omega_RL"]] = float(rpm_rl[i0]) * (2.0 * math.pi / 60.0)
                x0[STATE_IDX["omega_RR"]] = float(rpm_rr[i0]) * (2.0 * math.pi / 60.0)
                x0[STATE_IDX["omega_FL"]] = float(om_fl[i0])
                x0[STATE_IDX["omega_FR"]] = float(om_fl[i0])
                # Mask saturated steering readings (|steer_deg| >= 20.5) out of wz/ay targets
                nonsat = (np.abs(steer_deg[sl]) < 20.5).astype(np.float64)
                windows.append({
                    "run_id": rid,
                    "t_start_s": round(float(t_s[i0]), 2),
                    "kind": kind,
                    "x0": x0,
                    "drv_seq": np.column_stack([delta[sl], thr[sl], brk[sl]]),
                    "obs_tgt": np.column_stack([wz[sl], ay[sl], ax[sl], vx[sl], rpm_rl[sl], rpm_rr[sl], om_fl[sl]]),
                    "nonsat_mask": nonsat,
                })
                taken += 1
                if taken >= q:
                    break
    return windows


def _window_loss_and_grad(
    model: DifferentiableVehicle14Dof,
    fn_ctrl: ca.Function,
    fn_obs: ca.Function,
    fn_step_rev: ca.Function,
    fn_ctrl_rev: ca.Function,
    fn_obs_rev: ca.Function,
    win: Dict[str, Any],
    phi29: np.ndarray,
    w: np.ndarray,
    base_weights: np.ndarray,
    gamma_peak: float = 2.5,
    deriv_weights: Tuple[Tuple[int, float], ...] = ((0, 0.35 / (4.0 ** 2)), (1, 0.45 / (25.0 ** 2))),
    compute_grad: bool = True,
) -> Tuple[float, np.ndarray]:
    theta_base = model.default_theta()
    th, act, imu = unpack_phi_29(phi29, theta_base)
    drv_seq = win["drv_seq"]
    obs_tgt = win["obs_tgt"]
    nonsat = win["nonsat_mask"]
    n = len(drv_seq)
    nx_eff = model.nx_eff
    dt = float(model.dt)

    xs = np.zeros((n + 1, nx_eff), dtype=np.float64)
    us = np.zeros((n, NU), dtype=np.float64)
    ys = np.zeros((n, NY), dtype=np.float64)
    obss = np.zeros((n, 7), dtype=np.float64)

    # Peak-amplified weighting eliminates regression-to-the-mean flattening on wz, ay, ax peaks
    w_eff = np.tile(base_weights, (n, 1))
    w_eff[:, 0] *= (1.0 + gamma_peak * (np.abs(obs_tgt[:, 0]) / 0.85) ** 2) * nonsat
    w_eff[:, 1] *= (1.0 + gamma_peak * (np.abs(obs_tgt[:, 1]) / 8.0) ** 2) * nonsat
    w_eff[:, 2] *= 1.0 + gamma_peak * (np.abs(obs_tgt[:, 2]) / 3.5) ** 2

    x = win["x0"].copy()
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
        diff = obs_k - obs_tgt[k]
        loss += 0.5 * float(np.dot(w_eff[k], diff * diff)) * inv_n
        x = x_next

    # Temporal derivative matching on dwz/dt and day/dt for crisp turn-in & peak tracking
    nonsat_d = nonsat[:-1] * nonsat[1:]
    inv_nm1 = 1.0 / float(max(n - 1, 1))
    dL_dobs = w_eff * (obss - obs_tgt) * inv_n
    for c_idx, w_d in deriv_weights:
        d_sim = (obss[1:, c_idx] - obss[:-1, c_idx]) / dt
        d_tgt = (obs_tgt[1:, c_idx] - obs_tgt[:-1, c_idx]) / dt
        d_err = d_sim - d_tgt
        loss += 0.5 * float(np.sum(w_d * nonsat_d * d_err * d_err)) * inv_nm1
        if compute_grad:
            g_d = (w_d * nonsat_d * inv_nm1) * d_err / dt
            dL_dobs[1:, c_idx] += g_d
            dL_dobs[:-1, c_idx] -= g_d

    if not compute_grad:
        return float(loss), np.zeros(N_OPT, dtype=np.float64)

    lam_x = np.zeros(nx_eff, dtype=np.float64)
    grad_th_full = np.zeros(NTHETA, dtype=np.float64)
    grad_act = np.zeros(N_ACT, dtype=np.float64)
    grad_imu = np.zeros(N_IMU, dtype=np.float64)

    for k in range(n - 1, -1, -1):
        adj_x_obs, adj_y_obs, adj_imu_k = fn_obs_rev(xs[k + 1][:NX], ys[k], imu, obss[k], dL_dobs[k])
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

    grad_th = np.array([grad_th_full[PARAM_IDX[name]] for name in THETA_OPT_NAMES], dtype=np.float64)
    return float(loss), np.concatenate([grad_th, grad_act, grad_imu])


def run_44dof_physics_co_sysid(
    corrected_parquet: Path | None = None,
    out_dir: Path | None = None,
    maxiter: int = 25,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    src = corrected_parquet or (REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet")
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2")
    dst.mkdir(parents=True, exist_ok=True)

    print("[44dof-sysid] Building 44-state CasADi model (Universal Tire v2 + Suspension v2)...", flush=True)
    m44 = DifferentiableVehicle14Dof(
        vehicle_id="ter26_rwd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        grip_profile="COLD_TEST_OCT",
        dt=0.01,
        rk4_substeps=2,
        use_universal_tire=True,
        include_thermal_states=True,
        use_suspension_v2=True,
        universal_adaptation=TrackAdaptationHead(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    assert m44.nx_eff == 44
    fn_ctrl = build_upgraded_rwd_ctrl_function(float(m44.cfg.wheel_radius))
    fn_obs = build_imu_obs7_function()
    fn_step_rev = m44.fn_step.reverse(1)
    fn_ctrl_rev = fn_ctrl.reverse(1)
    fn_obs_rev = fn_obs.reverse(1)

    df = pd.read_parquet(src)
    windows = _select_calib_windows(df, m44, win_len=120, t_init_c=20.0)
    print(f"[44dof-sysid] Selected {len(windows)} calib windows (1.2 s @ 100 Hz) strictly from {CALIB_RUN_IDS}", flush=True)

    # Seed from previous phi_calibrated_universal if available, else nominal
    th_seed = m44.default_theta().copy()
    imu_seed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0115, 1.0510], dtype=np.float64)
    old_phi_path = dst / "phi_calibrated_universal.json"
    if old_phi_path.exists():
        old_rep = json.loads(old_phi_path.read_text(encoding="utf-8"))
        p_old = old_rep["parameters"]
        for k in THETA_OPT_NAMES:
            if k in p_old:
                th_seed[PARAM_IDX[k]] = float(p_old[k]["calibrated"])
        lam_old = old_rep["identified_lambda_track_14dof"]
        th_seed[PARAM_IDX["lambda_mux"]] = max(0.75, float(lam_old["lambda_mux"]))
        imu_seed[:5] = np.asarray(old_rep["phi_calibrated_universal"][14:19], dtype=np.float64)
    # Remove mechanical over-damping & raise nonlinear lateral saturation floor
    th_seed[PARAM_IDX["cd_a"]] = 1.35
    th_seed[PARAM_IDX["i_zz"]] = 56.0
    th_seed[PARAM_IDX["sigma_y"]] = 0.10
    th_seed[PARAM_IDX["sigma_x"]] = 0.08
    th_seed[PARAM_IDX["lambda_muy"]] = 0.86
    th_seed[PARAM_IDX["kya_scale"]] = 1.02
    act_seed = default_act_v2_params()
    act_seed[1] = 0.62  # pedal_expo seed balanced inside [0.50, 1.25]
    phi_nom = pack_phi_30(th_seed, act_seed, imu_seed)

    ks_f = float(m44.default_theta()[PARAM_IDX["k_spring_f"]])
    ks_r = float(m44.default_theta()[PARAM_IDX["k_spring_r"]])
    ka_f = float(m44.default_theta()[PARAM_IDX["k_arb_f"]])
    ka_r = float(m44.default_theta()[PARAM_IDX["k_arb_r"]])

    raw_bounds: List[Tuple[float, float]] = [
        (1.80, 5.50),               # cl_a
        (0.95, 1.85),               # cd_a (physical drag prevents open-loop +1.1 m/s vx drift)
        (50.0, 72.0),               # i_zz (prevent rotational over-damping)
        (0.60 * ks_f, 1.55 * ks_f), # k_spring_f
        (0.60 * ks_r, 1.55 * ks_r), # k_spring_r
        (0.40 * ka_f, 2.20 * ka_f), # k_arb_f
        (0.40 * ka_r, 2.20 * ka_r), # k_arb_r
        (1800.0, 35000.0),          # k_steer_comp
        (0.06, 0.22),               # sigma_y (crisp transient tire force buildup)
        (0.03, 0.35),               # sigma_x
        (0.45, 1.45),               # lambda_mux
        (0.74, 1.08),               # lambda_muy (match real 1.35-1.45 g envelope)
        (0.85, 1.30),               # kya_scale (eliminate -15 deg front understeer clipping)
        (0.75, 1.85),               # torque_scale_rwd
        (0.50, 1.25),               # pedal_expo
        (0.0, 140.0),               # drivetrain_drag_n
        (1400.0, 4000.0),           # brake_gain_n
        (0.48, 0.64),               # brake_bias_f (anti-false-front-lockup bound!)
        (0.65, 1.35),               # brake_expo
        (5.0, 85.0),                # lsd_preload_nm
        (0.05, 0.70),               # lsd_k_drive
        (0.02, 0.55),               # lsd_k_coast
        (0.07, 0.16),               # kappa_tc_onset
        (-0.10, 0.10),              # imu_yaw_rad
        (-0.05, 0.05),              # imu_pitch_rad
        (-0.05, 0.05),              # imu_roll_rad
        (-0.45, 0.45),              # ax_bias
        (-0.45, 0.45),              # ay_bias
        (0.96, 1.03),               # re_scale_f (front effective rolling radius scale)
        (0.96, 1.06),               # re_scale_r (rear driven rolling radius / encoder scale)
    ]
    scales = np.array([
        1.5, 0.4, 10.0, 0.3 * ks_f, 0.3 * ks_r, 0.4 * ka_f, 0.4 * ka_r,
        5000.0, 0.06, 0.10,
        0.25, 0.12, 0.15,
        0.35, 0.25, 50.0, 600.0, 0.06, 0.20, 20.0, 0.20, 0.15, 0.10,
        0.04, 0.02, 0.02, 0.20, 0.20, 0.02, 0.02,
    ], dtype=np.float64)

    z_bounds = [
        ((lo - float(phi_nom[j])) / float(scales[j]), (hi - float(phi_nom[j])) / float(scales[j]))
        for j, (lo, hi) in enumerate(raw_bounds)
    ]
    reg_w = np.array([
        1e-3, 1e-3, 1e-3, 2e-3, 2e-3, 2e-3, 2e-3, 1e-3, 1e-3, 1e-3,
        1e-3, 1e-3, 1e-3,
        1e-3, 2e-3, 1e-3, 1e-3, 3e-3, 2e-3, 2e-3, 2e-3, 2e-3, 2e-3,
        5e-3, 1e-2, 1e-2, 1e-2, 1e-2, 2e-3, 2e-3,
    ], dtype=np.float64)

    # Emphasize wz/ay/ax peaks, vx centering, rear spin & front anti-lock omega_fl
    base_weights = np.array([
        1.0 / (0.60 ** 2),     # wz
        1.4 / (4.50 ** 2),     # ay
        1.8 / (2.00 ** 2),     # ax
        2.2 / (1.50 ** 2),     # vx
        1.2 / (80.0 ** 2),     # rpm_rl (~8.4 rad/s scale)
        1.2 / (80.0 ** 2),     # rpm_rr
        1.4 / (10.0 ** 2),     # omega_fl
    ], dtype=np.float64)
    gamma_peak = 2.5
    deriv_weights = ((0, 0.35 / (4.0 ** 2)), (1, 0.45 / (25.0 ** 2)))
    w_dist = m44.default_disturbance(t_tire_c=20.0, t_motor_c=55.0)

    def eval_obj(z: np.ndarray, compute_grad: bool = True) -> Tuple[float, np.ndarray]:
        phi = phi_nom + z * scales
        tot_l = 0.0
        tot_g = np.zeros(N_OPT, dtype=np.float64)
        inv_nw = 1.0 / float(len(windows))
        for win in windows:
            lk, gk = _window_loss_and_grad(
                m44, fn_ctrl, fn_obs, fn_step_rev, fn_ctrl_rev, fn_obs_rev,
                win, phi, w_dist, base_weights,
                gamma_peak=gamma_peak, deriv_weights=deriv_weights, compute_grad=compute_grad,
            )
            tot_l += lk * inv_nw
            if compute_grad:
                tot_g += gk * inv_nw
        reg_l = 0.5 * float(np.sum(reg_w * z * z))
        if compute_grad:
            tot_g_z = tot_g * scales + reg_w * z
            return float(tot_l + reg_l), tot_g_z
        return float(tot_l + reg_l), np.zeros(N_OPT, dtype=np.float64)

    # Quick spot AD-vs-FD parity check across all parameter blocks including re_scale_f/r
    l0, g_ad = eval_obj(np.zeros(N_OPT), compute_grad=True)
    max_rel = 0.0
    for j in (0, 11, 13, 17, 26, 28, 29):
        eps = 1e-6
        zp = np.zeros(N_OPT); zp[j] = eps
        zm = np.zeros(N_OPT); zm[j] = -eps
        lp, _ = eval_obj(zp, compute_grad=False)
        lm, _ = eval_obj(zm, compute_grad=False)
        g_fd = (lp - lm) / (2.0 * eps)
        rel = abs(float(g_ad[j]) - g_fd) / max(abs(g_fd), 1e-5)
        max_rel = max(max_rel, rel)
    print(f"[44dof-sysid] Initial data+reg loss={l0:.4f} | AD-vs-FD max_rel_err={max_rel:.3e}", flush=True)

    hist: List[Dict[str, Any]] = []
    it = [0]

    def obj_fn(z: np.ndarray) -> Tuple[float, np.ndarray]:
        l_val, g_val = eval_obj(z, compute_grad=True)
        it[0] += 1
        phi_c = phi_nom + z * scales
        if it[0] <= 3 or it[0] % 5 == 0:
            print(
                f"  [eval {it[0]:02d}] L={l_val:.4f} | lmuy={phi_c[11]:.3f}, kya={phi_c[12]:.3f}, "
                f"ref={phi_c[28]:.4f}, rer={phi_c[29]:.4f}, cd={phi_c[1]:.2f}, trq={phi_c[13]:.3f}",
                flush=True,
            )
        hist.append({"eval": int(it[0]), "loss": round(float(l_val), 6)})
        return float(l_val), g_val

    res = minimize(
        obj_fn,
        np.zeros(N_OPT, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=z_bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-7, "gtol": 1e-5},
    )
    phi_opt = phi_nom + res.x * scales
    th_opt, act_opt, imu_opt = unpack_phi_30(phi_opt, m44.default_theta())
    wall = time.perf_counter() - t0

    param_table = {}
    for j, name in enumerate(ALL_30_NAMES):
        lo, hi = raw_bounds[j]
        val = float(phi_opt[j])
        param_table[name] = {
            "seed": round(float(phi_nom[j]), 6),
            "calibrated": round(val, 6),
            "bounds": [round(lo, 4), round(hi, 4)],
            "at_bound": bool(abs(val - lo) < 1e-4 or abs(val - hi) < 1e-4),
        }

    out_doc = {
        "schema_version": "ter26_44dof_physics_v2_calib_peak_deriv",
        "method": "Direct 44-state CasADi Adjoint L-BFGS-B (Peak-Weighted + Temporal Derivative Loss + re_scale_f/r)",
        "data_source": "data/telemetry_ter26_corrected/ter26_corrected_all.parquet",
        "calib_run_ids": list(CALIB_RUN_IDS),
        "held_out_val_run_id": HELD_OUT_VAL_RUN_ID,
        "steering_saturation_mask_deg": 20.5,
        "loss_config": {
            "gamma_peak": gamma_peak,
            "wz_deriv_weight": deriv_weights[0][1],
            "ay_deriv_weight": deriv_weights[1][1],
        },
        "observability_frozen_parameters": {"lambda_kx": 1.0, "lambda_mz": 1.0, "lambda_therm": 1.0},
        "ad_vs_fd_max_rel_err": round(float(max_rel), 10),
        "initial_loss": round(float(l0), 6),
        "final_loss": round(float(res.fun), 6),
        "loss_reduction_pct": round(100.0 * (l0 - float(res.fun)) / max(l0, 1e-9), 3),
        "n_evaluations": int(res.nfev),
        "wall_time_s": round(wall, 2),
        "phi_30_names": list(ALL_30_NAMES),
        "phi_calibrated_30": [float(v) for v in phi_opt],
        "phi_29_names": list(ALL_30_NAMES[:29]),
        "phi_calibrated_29": [float(v) for v in phi_opt[:29]],
        "phi_28_names": list(ALL_30_NAMES[:28]),
        "phi_calibrated_28": [float(v) for v in phi_opt[:28]],
        "theta_opt_13": [float(th_opt[PARAM_IDX[k]]) for k in THETA_OPT_NAMES],
        "act_v2_10": [float(v) for v in act_opt],
        "imu_7": [float(v) for v in imu_opt],
        "imu_6": [float(v) for v in imu_opt[:6]],
        "imu_5": [float(v) for v in imu_opt[:5]],
        "re_scale": float(imu_opt[5]),
        "re_scale_f": float(imu_opt[5]),
        "re_scale_r": float(imu_opt[6]),
        "identified_lambda_track_14dof": {
            "lambda_mux": float(th_opt[PARAM_IDX["lambda_mux"]]),
            "lambda_muy": float(th_opt[PARAM_IDX["lambda_muy"]]),
            "lambda_kx": 1.0,
            "lambda_ky": float(th_opt[PARAM_IDX["kya_scale"]]),
            "lambda_mz": 1.0,
            "lambda_therm": 1.0,
        },
        "parameters": param_table,
        "history": hist,
    }
    out_path = dst / "phi_calibrated_44dof_v2.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[44dof-sysid] Saved {out_path} in {wall:.1f}s (loss {l0:.4f} -> {res.fun:.4f})", flush=True)
    return out_doc


if __name__ == "__main__":
    run_44dof_physics_co_sysid(maxiter=25)

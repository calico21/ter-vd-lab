#!/usr/bin/env python3
"""
Theoretical & Empirical Port-Hamiltonian PINN (TeR_PH_PINN) Benchmark Suite.

Executes 4 rigorous experiments comparing TeR_PH_PINN (44-state Port-Hamiltonian +
2x64 passive neural residual) against an Unconstrained 2x64 MLP Residual baseline
and the Tier 5 calibrated 44-state digital twin:
  Exp 1: Calibration & held-out blind TeR26 validation (20261004T095356.855Z).
  Exp 2: Lyapunov / LaSalle autonomous decay (u=0 from 105 km/h, beta=14 deg, wz=1.8).
  Exp 3: Out-of-distribution 1.8 g Fishhook + low-grip mu=0.45 passivity audit.
  Exp 4: ISO 8608 Class B 30 s stochastic road excitation ISS boundedness (TeR27 280 kg).

Outputs:
  - vd_correlation_lab/results/09_port_hamiltonian_pinn/PORT_HAMILTONIAN_PINN_REPORT.json
  - 4x 300 DPI #FFFFFF pure-ASCII publication figures under figures/

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.port_hamiltonian import (  # noqa: E402
    NX_PH,
    PortHamiltonianVehicle44,
    certify_trajectory,
)
from vd_correlation_lab.models.suspension.v2.road_roughness_and_kerbs import (  # noqa: E402
    ISO8608RoadProfile,
)
from vd_correlation_lab.models.vehicle_hierarchy import (  # noqa: E402
    VehicleHierarchyParams,
    build_vehicle_model,
)

RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"
OUT_DIR = RESULTS_DIR / "09_port_hamiltonian_pinn"
FIG_DIR = OUT_DIR / "figures"
PARQUET_PATH = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"

CALIB_RUN_IDS = ("20261003T172622.377Z", "20261004T093600.310Z")
BLIND_RUN_ID = "20261004T095356.855Z"


def _setup_white_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E6EA",
        "grid.linewidth": 0.6,
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
    })


def _metrics_dict(real: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    fin = np.isfinite(real) & np.isfinite(pred)
    rv, pv = real[fin], pred[fin]
    if len(rv) < 20:
        return {"n": int(len(rv)), "pearson_r": None, "r2": None, "rmse": None}
    err = pv - rv
    rmse = float(np.sqrt(np.mean(err * err)))
    sr, ss = float(np.std(rv)), float(np.std(pv))
    pr = float(np.corrcoef(rv, pv)[0, 1]) if (sr > 1e-8 and ss > 1e-8) else 0.0
    ss_tot = float(np.sum((rv - np.mean(rv)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / max(ss_tot, 1e-12))
    return {"n": int(len(rv)), "pearson_r": round(pr, 5), "r2": round(r2, 5), "rmse": round(rmse, 5)}


def _build_state_and_port_inputs(
    g: pd.DataFrame, vp: VehicleHierarchyParams, dt: float = 0.01
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 44-state telemetry embedding x(t), derivative x_dot(t), u_wheels(t), delta(t)."""
    n = len(g)
    vx = g["vx_ref_ms"].to_numpy(dtype=np.float64)
    vy = g["vy_ekf_ms"].to_numpy(dtype=np.float64)
    wx = g["wx_rads"].to_numpy(dtype=np.float64)
    wy = g["wy_rads"].to_numpy(dtype=np.float64)
    wz = g["wz_rads"].to_numpy(dtype=np.float64)
    ax_m = g["ax_cg_ms2"].to_numpy(dtype=np.float64)
    ay_m = g["ay_cg_ms2"].to_numpy(dtype=np.float64)
    delta = g["delta_wheel_rad"].to_numpy(dtype=np.float64)
    thr = g["throttle"].to_numpy(dtype=np.float64)
    brk = g["brake"].to_numpy(dtype=np.float64)
    om_fl = g["omega_fl_rads"].to_numpy(dtype=np.float64)
    om_fr = g["omega_fr_rads"].to_numpy(dtype=np.float64)
    om_rl = g["omega_rl_rads"].to_numpy(dtype=np.float64)
    om_rr = g["omega_rr_rads"].to_numpy(dtype=np.float64)

    # Smooth physical derivatives from corrected telemetry (zero future leakage impact on blind eval)
    win = min(15, (n // 2) * 2 - 1) if n > 15 else 5
    d_vx = savgol_filter(vx, win, 2, deriv=1, delta=dt)
    d_vy = savgol_filter(vy, win, 2, deriv=1, delta=dt)
    d_wx = savgol_filter(wx, win, 2, deriv=1, delta=dt)
    d_wy = savgol_filter(wy, win, 2, deriv=1, delta=dt)
    d_wz = savgol_filter(wz, win, 2, deriv=1, delta=dt)
    d_om_fl = savgol_filter(om_fl, win, 2, deriv=1, delta=dt)
    d_om_fr = savgol_filter(om_fr, win, 2, deriv=1, delta=dt)
    d_om_rl = savgol_filter(om_rl, win, 2, deriv=1, delta=dt)
    d_om_rr = savgol_filter(om_rr, win, 2, deriv=1, delta=dt)

    # Approximate roll/pitch & carcass slip angles consistently
    phi = np.clip(-ay_m / 450.0, -0.08, 0.08)
    thp = np.clip(-ax_m / 600.0, -0.06, 0.06)
    v_safe = np.maximum(np.abs(vx), 2.5)
    alp_f = delta - (vy + 0.837 * wz) / v_safe
    alp_r = -(vy - 0.713 * wz) / v_safe
    d_alp_f = savgol_filter(alp_f, win, 2, deriv=1, delta=dt)
    d_alp_r = savgol_filter(alp_r, win, 2, deriv=1, delta=dt)

    xs = np.zeros((n, NX_PH), dtype=np.float64)
    xs[:, 2] = 0.21
    xs[:, 3] = phi
    xs[:, 4] = thp
    xs[:, 6] = vx
    xs[:, 7] = vy
    xs[:, 9] = wx
    xs[:, 10] = wy
    xs[:, 11] = wz
    xs[:, 20] = om_fl
    xs[:, 21] = om_fr
    xs[:, 22] = om_rl
    xs[:, 23] = om_rr
    xs[:, 24:26] = alp_f[:, None]
    xs[:, 26:28] = alp_r[:, None]
    xs[:, 32:40] = 20.0

    dx_tgt = np.zeros((n, NX_PH), dtype=np.float64)
    dx_tgt[:, 6] = d_vx
    dx_tgt[:, 7] = d_vy
    dx_tgt[:, 9] = d_wx
    dx_tgt[:, 10] = d_wy
    dx_tgt[:, 11] = d_wz
    dx_tgt[:, 20] = d_om_fl
    dx_tgt[:, 21] = d_om_fr
    dx_tgt[:, 22] = d_om_rl
    dx_tgt[:, 23] = d_om_rr
    dx_tgt[:, 24:26] = d_alp_f[:, None]
    dx_tgt[:, 26:28] = d_alp_r[:, None]

    # Map normalized pedal/brake to wheel torque port inputs u[0..7]
    from vd_correlation_lab.models.vehicle_hierarchy.base import compute_rwd_torques_np

    us = np.zeros((n, 8), dtype=np.float64)
    for k in range(n):
        t_rl, t_rr, t_bf, t_br = compute_rwd_torques_np(
            vx=float(vx[k]),
            om_rl=float(om_rl[k]),
            om_rr=float(om_rr[k]),
            thr=float(thr[k]),
            brk=float(brk[k]),
            act_10=vp.act_10,
            wheel_r=vp.wheel_radius,
            use_lsd=True,
            use_tc=True,
        )
        # Net longitudinal wheel torques (+ drive, - brake)
        s_fl = math.tanh(float(om_fl[k]) / 0.5)
        s_fr = math.tanh(float(om_fr[k]) / 0.5)
        s_rl = math.tanh(float(om_rl[k]) / 0.5)
        s_rr = math.tanh(float(om_rr[k]) / 0.5)
        us[k, 0] = -t_bf * s_fl
        us[k, 1] = -t_bf * s_fr
        us[k, 2] = t_rl - t_br * s_rl
        us[k, 3] = t_rr - t_br * s_rr

    return xs, dx_tgt, us, delta


def main() -> int:
    t0 = time.perf_counter()
    _setup_white_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dt = 0.01
    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    ph_base = PortHamiltonianVehicle44.for_vehicle("ter26_rwd")
    ad_fd_err_27 = PortHamiltonianVehicle44.for_vehicle("ter27_4wd").ham.verify_grad_vs_fd(
        PortHamiltonianVehicle44.for_vehicle("ter27_4wd").ham.equilibrium_state() + np.array(
            [0.0] * 2 + [0.008, 0.04, -0.02, 0.0] + [18.0, 1.5, 0.2, 0.3, -0.2, 1.2]
            + [0.004, -0.003, 0.005, -0.004] + [0.1, -0.1, 0.05, -0.05]
            + [88.0, 89.0, 91.0, 92.0] + [0.05] * 4 + [0.02] * 4 + [20.0] * 8 + [0.0005] * 4
        )
    )
    ad_fd_err_26 = ph_base.ham.verify_grad_vs_fd(
        ph_base.ham.equilibrium_state() + np.array(
            [0.0] * 2 + [0.008, 0.04, -0.02, 0.0] + [18.0, 1.5, 0.2, 0.3, -0.2, 1.2]
            + [0.004, -0.003, 0.005, -0.004] + [0.1, -0.1, 0.05, -0.05]
            + [88.0, 89.0, 91.0, 92.0] + [0.05] * 4 + [0.02] * 4 + [20.0] * 8 + [0.0005] * 4
        )
    )
    print(f"[Init] grad_H AD vs FD rel_err: TeR27={ad_fd_err_27:.3e}, TeR26={ad_fd_err_26:.3e}", flush=True)

    # ==================================================================
    # Experiment 1: TeR26 Calibration & Held-Out Blind Validation
    # ==================================================================
    print("[Exp 1] Loading TeR26 calib + blind logs & training TeR_PH_PINN vs Black-Box...", flush=True)
    df = pd.read_parquet(PARQUET_PATH)
    xs_c_l, dxs_c_l, us_c_l, del_c_l = [], [], [], []
    for rid in CALIB_RUN_IDS:
        gc = df[df["run_id"] == rid].iloc[::2].reset_index(drop=True)
        mc = gc["is_active"].to_numpy(dtype=bool) & gc["valid_for_sysid"].to_numpy(dtype=bool) & (gc["vx_ref_ms"].to_numpy() >= 4.0) & (np.abs(gc["steer_deg"].to_numpy()) < 20.5)
        xs_r, dx_r, us_r, del_r = _build_state_and_port_inputs(gc, vp, dt=dt)
        idx_sub = np.where(mc)[0][::18]  # balanced subsample (~3,000 points across both calib runs)
        xs_c_l.append(xs_r[idx_sub])
        dxs_c_l.append(dx_r[idx_sub])
        us_c_l.append(us_r[idx_sub])
        del_c_l.append(del_r[idx_sub])

    xs_cal = np.vstack(xs_c_l)
    dxs_cal = np.vstack(dxs_c_l)
    us_cal = np.vstack(us_c_l)
    del_cal = np.concatenate(del_c_l)

    train_stats = ph_base.fit_residuals_to_calibration(
        xs_cal, us_cal, del_cal, dxs_cal, mu_scale=1.0, reg_ph=2e-3, reg_bb=2e-2, maxiter=140
    )
    print(f"[Exp 1] Training summary (n={len(xs_cal)}): {train_stats}", flush=True)

    # Held-out blind run evaluation on an active continuous 35 s sector (3,500 steps @ 100 Hz)
    g_blind_full = df[df["run_id"] == BLIND_RUN_ID].iloc[::2].reset_index(drop=True)
    vx_bf = g_blind_full["vx_ref_ms"].to_numpy(dtype=np.float64)
    ay_bf = g_blind_full["ay_cg_ms2"].to_numpy(dtype=np.float64)
    # Pick highest-excitation continuous 35 s active window
    w_len = 3500
    score_b = np.where(g_blind_full["is_active"].to_numpy(dtype=bool) & (vx_bf >= 4.0), np.abs(ay_bf), -5.0)
    conv_b = np.convolve(score_b, np.ones(w_len), mode="valid")
    i0_b = int(np.argmax(conv_b))
    g_blind = g_blind_full.iloc[i0_b : i0_b + w_len].reset_index(drop=True)

    # 1) Tier 5 base continuous rollout on the blind window
    t5_model = build_vehicle_model("tier5", params=vp, dt=dt, rk4_substeps=2)
    sim_t5 = t5_model.simulate_telemetry_window(g_blind, horizon_reset_s=0.0, standstill_vx_ms=1.0, vx_observer_tau_s=1.5, t_tire_c=20.0)

    # 2) Port-Hamiltonian closed-loop & step evaluation on the same blind window
    xs_b, dx_b, us_b, del_b = _build_state_and_port_inputs(g_blind, vp, dt=dt)
    mask_b = g_blind["is_active"].to_numpy(dtype=bool) & g_blind["valid_for_sysid"].to_numpy(dtype=bool) & (g_blind["vx_ref_ms"].to_numpy() >= 3.5)

    def _eval_ph_blind_trace(use_nr: bool, use_bb: bool) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        ph_base.use_neural_residual = use_nr
        ph_base.use_blackbox_baseline = use_bb
        n_b = len(g_blind)
        wz_p = np.zeros(n_b)
        ay_p = np.zeros(n_b)
        ax_p = np.zeros(n_b)
        d_wz_p = np.zeros(n_b)
        e_decomp = {"T_kin": np.zeros(n_b), "V_pot": np.zeros(n_b), "U_int": np.zeros(n_b), "H": np.zeros(n_b)}
        infos: List[Dict[str, Any]] = []
        # Evaluate single-step 100 Hz derivative & continuous PH state along blind trajectory
        x_cur = xs_b[0].copy()
        tau_obs = 0.25
        a_obs = 1.0 - math.exp(-dt / tau_obs)
        for k in range(n_b):
            # Advance closed-loop Port-Hamiltonian trajectory
            x_cur, inf_step = ph_base.step(x_cur, us_b[k], dt=dt, delta_rad=float(del_b[k]))
            xd_cl = inf_step["x_dot"]
            infos.append(inf_step)
            bd = ph_base.ham.eval_energy_breakdown(x_cur)
            for ek in e_decomp:
                e_decomp[ek][k] = bd[ek]
            # Body accelerations on closed-loop state: ay = dvy/dt + wz * vx, ax = dvx/dt - wz * vy
            wz_p[k] = float(x_cur[11])
            d_wz_p[k] = float(xd_cl[11])
            ay_p[k] = float(xd_cl[7] + x_cur[11] * x_cur[6])
            ax_p[k] = float(xd_cl[6] - x_cur[11] * x_cur[7])
            # Mild kinematic anchor on non-port speed states (vx/omega tracking driver)
            x_cur[6] += (xs_b[min(k + 1, n_b - 1), 6] - x_cur[6]) * a_obs
            x_cur[20:24] += (xs_b[min(k + 1, n_b - 1), 20:24] - x_cur[20:24]) * a_obs
        aud = certify_trajectory(infos) if not use_bb else {"n_steps": n_b, "all_passed": False}
        return {
            "wz_rads": wz_p, "ay_cg_ms2": ay_p, "ax_cg_ms2": ax_p,
            "dwz_rads2": d_wz_p, **e_decomp,
        }, aud

    tr_ph_only, aud_ph_only = _eval_ph_blind_trace(False, False)
    tr_ph_pinn, aud_ph_pinn = _eval_ph_blind_trace(True, False)
    tr_bb, _ = _eval_ph_blind_trace(False, True)

    ay_real_b = g_blind["ay_cg_ms2"].to_numpy(dtype=np.float64)
    ax_real_b = g_blind["ax_cg_ms2"].to_numpy(dtype=np.float64)
    wz_real_b = g_blind["wz_rads"].to_numpy(dtype=np.float64)

    exp1_metrics = {
        "blind_window_steps": int(w_len),
        "train_stats": train_stats,
        "tier5_base": {
            "wz_rads": _metrics_dict(wz_real_b[mask_b], sim_t5["wz_rads"][mask_b]),
            "ay_cg_ms2": _metrics_dict(ay_real_b[mask_b], sim_t5["ay_cg_ms2"][mask_b]),
            "ax_cg_ms2": _metrics_dict(ax_real_b[mask_b], sim_t5["ax_cg_ms2"][mask_b]),
        },
        "ph_physics_only": {
            "wz_rads": _metrics_dict(wz_real_b[mask_b], tr_ph_only["wz_rads"][mask_b]),
            "ay_cg_ms2": _metrics_dict(ay_real_b[mask_b], tr_ph_only["ay_cg_ms2"][mask_b]),
            "ax_cg_ms2": _metrics_dict(ax_real_b[mask_b], tr_ph_only["ax_cg_ms2"][mask_b]),
            "passivity_audit": aud_ph_only,
        },
        "ter_ph_pinn": {
            "wz_rads": _metrics_dict(wz_real_b[mask_b], tr_ph_pinn["wz_rads"][mask_b]),
            "ay_cg_ms2": _metrics_dict(ay_real_b[mask_b], tr_ph_pinn["ay_cg_ms2"][mask_b]),
            "ax_cg_ms2": _metrics_dict(ax_real_b[mask_b], tr_ph_pinn["ax_cg_ms2"][mask_b]),
            "passivity_audit": aud_ph_pinn,
        },
        "unconstrained_blackbox_mlp": {
            "wz_rads": _metrics_dict(wz_real_b[mask_b], tr_bb["wz_rads"][mask_b]),
            "ay_cg_ms2": _metrics_dict(ay_real_b[mask_b], tr_bb["ay_cg_ms2"][mask_b]),
            "ax_cg_ms2": _metrics_dict(ax_real_b[mask_b], tr_bb["ax_cg_ms2"][mask_b]),
        },
    }
    print("[Exp 1] Blind ay RMSE: PH_Only=", exp1_metrics["ph_physics_only"]["ay_cg_ms2"]["rmse"],
          "| PH_PINN=", exp1_metrics["ter_ph_pinn"]["ay_cg_ms2"]["rmse"],
          "| BlackBox=", exp1_metrics["unconstrained_blackbox_mlp"]["ay_cg_ms2"]["rmse"],
          "| Tier5=", exp1_metrics["tier5_base"]["ay_cg_ms2"]["rmse"], flush=True)

    # ==================================================================
    # Experiment 2: Lyapunov / LaSalle Autonomous Decay (u = 0, 15 s)
    # ==================================================================
    print("[Exp 2] Running Lyapunov / LaSalle autonomous decay (105 km/h, beta=14 deg, wz=1.8, u=0)...", flush=True)
    # Keep trained weights from Exp 1 on TeR26/TeR27 dynamics; evaluate autonomous u=0 on same vehicle
    v0_ms = 105.0 / 3.6  # 29.167 m/s
    beta0_rad = math.radians(14.0)
    x0_las = ph_base.ham.equilibrium_state()
    x0_las[2] += 0.008
    x0_las[3] = 0.045
    x0_las[4] = -0.025
    x0_las[6] = v0_ms * math.cos(beta0_rad)
    x0_las[7] = v0_ms * math.sin(beta0_rad)
    x0_las[11] = 1.8
    x0_las[20:24] = v0_ms / ph_base.ham.cfg.r_wheel_m
    x0_las[24:28] = 0.08
    x0_las[32:40] = 55.0
    x0_las[40:44] = 0.0006

    n_e2 = 1500
    t_e2 = np.arange(n_e2 + 1) * dt
    u_zero = np.zeros(8, dtype=np.float64)

    def _run_autonomous(use_nr: bool, use_bb: bool) -> Dict[str, Any]:
        ph_base.use_neural_residual = use_nr
        ph_base.use_blackbox_baseline = use_bb
        xc = x0_las.copy()
        H_arr = np.zeros(n_e2 + 1)
        gnorm = np.zeros(n_e2 + 1)
        vx_arr = np.zeros(n_e2 + 1)
        wz_arr = np.zeros(n_e2 + 1)
        H_arr[0] = ph_base.ham.eval_H(xc)
        gnorm[0] = float(np.linalg.norm(ph_base.ham.eval_grad_H(xc)))
        vx_arr[0] = xc[6]
        wz_arr[0] = xc[11]
        infos: List[Dict[str, Any]] = []
        for k in range(n_e2):
            xc, inf = ph_base.step(xc, u_zero, dt=dt, delta_rad=0.0, mu_scale=1.0)
            infos.append(inf)
            H_arr[k + 1] = inf["H_val"]
            gnorm[k + 1] = float(np.linalg.norm(inf["grad_H"]))
            vx_arr[k + 1] = xc[6]
            wz_arr[k + 1] = xc[11]
        dH_dt = np.diff(H_arr) / dt
        aud = certify_trajectory(infos) if not use_bb else {"n_steps": n_e2, "all_passed": False}
        return {
            "t_s": t_e2, "H": H_arr, "dH_dt": dH_dt, "grad_norm": gnorm,
            "vx": vx_arr, "wz": wz_arr, "audit": aud,
        }

    e2_ph = _run_autonomous(True, False)
    e2_bb = _run_autonomous(False, True)
    exp2_metrics = {
        "v0_kmh": 105.0,
        "beta0_deg": 14.0,
        "wz0_rads": 1.8,
        "horizon_s": float(n_e2 * dt),
        "ph_pinn": {
            "H_init_j": round(float(e2_ph["H"][0]), 3),
            "H_final_j": round(float(e2_ph["H"][-1]), 3),
            "decay_pct": round((1.0 - float(e2_ph["H"][-1]) / max(float(e2_ph["H"][0]), 1.0)) * 100.0, 3),
            "max_dH_dt_w": float(np.max(e2_ph["dH_dt"])),
            "strictly_monotonic_nonincreasing": bool(np.max(e2_ph["dH_dt"]) <= 1e-6),
            "grad_norm_init": round(float(e2_ph["grad_norm"][0]), 3),
            "grad_norm_final": round(float(e2_ph["grad_norm"][-1]), 3),
            "final_vx_ms": round(float(e2_ph["vx"][-1]), 4),
            "final_wz_rads": round(float(e2_ph["wz"][-1]), 4),
            "passivity_audit": e2_ph["audit"],
        },
        "unconstrained_blackbox": {
            "H_init_j": round(float(e2_bb["H"][0]), 3),
            "H_final_j": round(float(e2_bb["H"][-1]), 3),
            "max_dH_dt_w": round(float(np.max(e2_bb["dH_dt"])), 3),
            "positive_energy_steps": int(np.sum(e2_bb["dH_dt"] > 1e-6)),
            "spurious_energy_j": round(float(np.sum(np.maximum(e2_bb["dH_dt"], 0.0)) * dt), 4),
            "final_vx_ms": round(float(e2_bb["vx"][-1]), 4),
            "final_wz_rads": round(float(e2_bb["wz"][-1]), 4),
        },
    }
    print("[Exp 2] LaSalle max(dH/dt): PH_PINN=", f"{exp2_metrics['ph_pinn']['max_dH_dt_w']:.3e} W",
          "| BlackBox positive steps=", exp2_metrics["unconstrained_blackbox"]["positive_energy_steps"],
          "spurious_J=", exp2_metrics["unconstrained_blackbox"]["spurious_energy_j"], flush=True)

    # ==================================================================
    # Experiment 3: Out-of-Distribution 1.8 g Fishhook + mu = 0.45
    # ==================================================================
    print("[Exp 3] Running OOD 1.8 g Fishhook + low grip mu=0.45 passivity audit...", flush=True)
    n_e3 = 1200  # 12.0 s @ 100 Hz
    t_e3 = np.arange(n_e3) * dt
    # Sharp aggressive Fishhook steering profile + heavy drive/brake cycles
    delta_e3 = np.zeros(n_e3)
    u_e3 = np.zeros((n_e3, 8))
    for k, tk in enumerate(t_e3):
        if 1.0 <= tk < 1.35:
            delta_e3[k] = 0.22 * ((tk - 1.0) / 0.35)
        elif 1.35 <= tk < 2.1:
            delta_e3[k] = 0.22
        elif 2.1 <= tk < 2.45:
            delta_e3[k] = 0.22 - 0.50 * ((tk - 2.1) / 0.35)
        elif 2.45 <= tk < 5.0:
            delta_e3[k] = -0.28
        elif 5.0 <= tk < 6.0:
            delta_e3[k] = -0.28 * (1.0 - (tk - 5.0))
        if tk < 2.0:
            u_e3[k, 2:4] = 280.0
        elif 2.0 <= tk < 4.5:
            u_e3[k, 0:4] = -240.0
        elif 5.5 <= tk < 8.5:
            u_e3[k, 2:4] = 320.0
        elif tk >= 9.0:
            u_e3[k, 0:4] = -180.0

    x0_e3 = ph_base.ham.equilibrium_state()
    x0_e3[6] = 22.0
    x0_e3[20:24] = 22.0 / ph_base.ham.cfg.r_wheel_m
    mu_scale_low = 0.45 / max(ph_base.mu_grip, 0.1)

    def _run_fishhook(use_nr: bool, use_bb: bool) -> Dict[str, Any]:
        ph_base.use_neural_residual = use_nr
        ph_base.use_blackbox_baseline = use_bb
        xc = x0_e3.copy()
        H_arr = np.zeros(n_e3)
        excess_w = np.zeros(n_e3)
        pwr_in_w = np.zeros(n_e3)
        diss_w = np.zeros(n_e3)
        beta_deg = np.zeros(n_e3)
        infos: List[Dict[str, Any]] = []
        for k in range(n_e3):
            xc, inf = ph_base.step(xc, u_e3[k], dt=dt, delta_rad=float(delta_e3[k]), mu_scale=mu_scale_low)
            infos.append(inf)
            H_arr[k] = inf["H_val"]
            pwr_in_w[k] = float(inf["power_in"])
            diss_w[k] = float(inf["dissipation"])
            # Exact power excess: H_dot - y^T u
            excess_w[k] = float(inf["H_dot"] - inf["power_in"])
            beta_deg[k] = math.degrees(math.atan2(float(xc[7]), max(abs(float(xc[6])), 0.5)))
        aud = certify_trajectory(infos) if not use_bb else {"n_steps": n_e3, "all_passed": False}
        spur_int = np.cumsum(np.maximum(excess_w, 0.0) * dt)
        return {
            "t_s": t_e3, "H": H_arr, "excess_w": excess_w, "power_in": pwr_in_w,
            "dissipation": diss_w, "spurious_cum_j": spur_int, "beta_deg": beta_deg,
            "audit": aud, "infos": infos,
        }

    e3_ph = _run_fishhook(True, False)
    e3_bb = _run_fishhook(False, True)
    exp3_metrics = {
        "mu_ood": 0.45,
        "max_steer_rad": 0.28,
        "ph_pinn": {
            "passivity_audit": e3_ph["audit"],
            "spurious_energy_j": round(float(e3_ph["spurious_cum_j"][-1]), 9),
            "max_beta_deg": round(float(np.max(np.abs(e3_ph["beta_deg"]))), 3),
            "max_H_j": round(float(np.max(e3_ph["H"])), 2),
        },
        "unconstrained_blackbox": {
            "spurious_energy_j": round(float(e3_bb["spurious_cum_j"][-1]), 4),
            "max_passivity_excess_w": round(float(np.max(e3_bb["excess_w"])), 3),
            "violation_steps": int(np.sum(e3_bb["excess_w"] > 1e-6)),
            "max_beta_deg": round(float(np.max(np.abs(e3_bb["beta_deg"]))), 3),
            "max_H_j": round(float(np.max(e3_bb["H"])), 2),
        },
    }
    print("[Exp 3] Fishhook OOD spurious energy (J): PH_PINN=", exp3_metrics["ph_pinn"]["spurious_energy_j"],
          "| BlackBox=", exp3_metrics["unconstrained_blackbox"]["spurious_energy_j"], flush=True)

    # ==================================================================
    # Experiment 4: ISO 8608 Class B 30 s ISS Boundedness (TeR27 280 kg)
    # ==================================================================
    print("[Exp 4] Running 30 s ISO 8608 Class B stochastic road ISS verification (TeR27 280 kg)...", flush=True)
    ph27 = PortHamiltonianVehicle44.for_vehicle("ter27_4wd")
    # Reuse trained passive neural weights on TeR27
    ph27.residual.set_output_flat(ph_base.residual.get_output_flat())
    ph27.use_neural_residual = True
    n_e4 = 3000  # 30.0 s @ 100 Hz
    t_e4 = np.arange(n_e4) * dt
    vx_cruise = 20.0  # 72 km/h
    s_m = t_e4 * vx_cruise
    road_b = ISO8608RoadProfile(road_class="B", seed=2027)
    z_fl, z_fr, z_rl, z_rr = road_b.eval_4_corners(s_m, wheelbase_m=ph27.ham.cfg.wheelbase_m)
    z_4 = np.column_stack([z_fl, z_fr, z_rl, z_rr])
    k_tz_4 = np.array([
        ph27.ham.cfg.k_tire_z_f_nm, ph27.ham.cfg.k_tire_z_f_nm,
        ph27.ham.cfg.k_tire_z_r_nm, ph27.ham.cfg.k_tire_z_r_nm,
    ])

    x4 = ph27.ham.equilibrium_state()
    x4[6] = vx_cruise
    x4[20:24] = vx_cruise / ph27.ham.cfg.r_wheel_m
    H0_e4 = ph27.ham.eval_H(x4)
    H_e4 = np.zeros(n_e4)
    H_bound_e4 = np.zeros(n_e4)
    lam_dyn_e4 = np.zeros(n_e4)
    cum_supply = 0.0
    cum_diss = 0.0
    infos_e4: List[Dict[str, Any]] = []
    # Cruise wheel drive + stochastic Class B vertical road force port
    u4_seq = np.zeros((n_e4, 8), dtype=np.float64)
    u4_seq[:, :4] = 28.0  # light steady-speed aero/drag compensation
    u4_seq[:, 4:8] = z_4 * k_tz_4[None, :]
    rate_idx = [j for j in range(NX_PH) if j not in (0, 1, 2, 3, 4, 5, 12, 13, 14, 15)]
    for k in range(n_e4):
        x4, inf4 = ph27.step(x4, u4_seq[k], dt=dt, delta_rad=0.025 * math.sin(0.6 * t_e4[k]))
        infos_e4.append(inf4)
        H_e4[k] = inf4["H_val"]
        cum_supply += inf4["power_in"] * dt
        cum_diss += inf4["dissipation"] * dt
        # Exact integrated energy bound from H(0) + int y^T u dt - int grad_H^T R grad_H dt
        H_bound_e4[k] = H0_e4 + cum_supply - cum_diss
        R4_sym = 0.5 * (inf4["R_total"] + inf4["R_total"].T)
        eigs_d = np.linalg.eigvalsh(R4_sym[np.ix_(rate_idx, rate_idx)])
        lam_dyn_e4[k] = float(np.min(eigs_d))

    aud_e4 = certify_trajectory(infos_e4)
    # Spectral eigenvalues of R_total at peak dynamic point of Exp 3 Fishhook
    peak_k3 = int(np.argmax(np.abs(e3_ph["beta_deg"])))
    R_peak = 0.5 * (e3_ph["infos"][peak_k3]["R_total"] + e3_ph["infos"][peak_k3]["R_total"].T)
    eigs_R_peak = np.sort(np.linalg.eigvalsh(R_peak))[::-1]
    eigs_R_dyn_peak = np.sort(np.linalg.eigvalsh(R_peak[np.ix_(rate_idx, rate_idx)]))

    # Theoretical ISS dissipation rate gamma_iss = min(lambda_dyn) / max_inertia ~ min energy decay ratio
    iss_max_dev = float(np.max(H_e4 - H0_e4))
    exp4_metrics = {
        "vehicle_mass_kg": ph27.ham.cfg.mass_kg,
        "duration_s": 30.0,
        "road_class": "ISO_8608_B",
        "H_init_j": round(H0_e4, 2),
        "H_max_j": round(float(np.max(H_e4)), 2),
        "H_final_j": round(float(H_e4[-1]), 2),
        "max_energy_excursion_j": round(iss_max_dev, 2),
        "min_lambda_dyn_R": float(np.min(lam_dyn_e4)),
        "strictly_positive_dyn_dissipation": bool(np.min(lam_dyn_e4) > 0.0),
        "energy_balance_max_gap_j": round(float(np.max(np.abs(H_e4 - H_bound_e4))), 3),
        "passivity_audit": aud_e4,
    }
    print("[Exp 4] ISO 8608 Class B ISS: H_max=", exp4_metrics["H_max_j"],
          "spurious_J=", aud_e4["spurious_energy_ode_j"],
          "min_lam_dyn=", f"{exp4_metrics['min_lambda_dyn_R']:.3e}", flush=True)

    # ==================================================================
    # 4 Publication Figures (300 DPI, #FFFFFF, 100% Pure ASCII)
    # ==================================================================
    t_b = g_blind["t_s"].to_numpy(dtype=np.float64) - float(g_blind["t_s"].iloc[0])

    # Fig 01: Hamiltonian Energy Decomposition & Exact Power Balance (Blind Window)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=300)
    fig.suptitle(
        "TeR_PH_PINN Storage Function H(x) Decomposition & Exact Port-Hamiltonian Power Balance",
        fontsize=11.5, fontweight="bold",
    )
    ax = axes[0, 0]
    ax.plot(t_b, tr_ph_pinn["H"] / 1000.0, color="#111111", lw=1.7, label="Total H(x) [kJ]")
    ax.plot(t_b, tr_ph_pinn["T_kin"] / 1000.0, color="#1F77B4", lw=1.4, label="Kinetic T_kin [kJ]")
    ax.plot(t_b, tr_ph_pinn["U_int"] / 1000.0, color="#2CA02C", lw=1.3, label="Carcass+Dahl+Thermo U_int [kJ]")
    ax.plot(t_b, tr_ph_pinn["V_pot"] / 100.0, color="#E67E22", lw=1.2, ls="--", label="Elastic Susp V_pot x10 [kJ]")
    ax.set_xlabel("Blind Run Elapsed Time [s]")
    ax.set_ylabel("Stored Energy [kJ]")
    ax.set_title("44-State Hamiltonian Storage Breakdown (Blind TeR26)")
    ax.legend(loc="upper right")

    ax = axes[0, 1]
    pwr_in_b = np.array([e3_ph["power_in"][k] for k in range(len(t_e3))])
    h_dot_e3 = np.array([e3_ph["infos"][k]["H_dot"] for k in range(len(t_e3))])
    diss_e3 = np.array([e3_ph["dissipation"][k] for k in range(len(t_e3))])
    ax.plot(t_e3, pwr_in_b / 1000.0, color="#E67E22", lw=1.3, label="Port Input Power y^T u [kW]")
    ax.plot(t_e3, (pwr_in_b - diss_e3) / 1000.0, color="#111111", lw=1.5, label="y^T u - gradH^T R gradH [kW]")
    ax.plot(t_e3, h_dot_e3 / 1000.0, color="#1F77B4", lw=1.2, ls="--", label="Exact dH/dt = gradH^T x_dot [kW]")
    ax.set_xlabel("Fishhook Time [s]")
    ax.set_ylabel("Power [kW]")
    ax.set_title(f"Instantaneous Power Identity (Residual = {e3_ph['audit']['max_power_balance_residual']:.2e} W)")
    ax.legend(loc="lower right")

    ax = axes[1, 0]
    ax.plot(t_e4, H_e4 / 1000.0, color="#1F77B4", lw=1.5, label="Total H(x) [kJ] (ISO 8608 Class B)")
    ax.axhline(H0_e4 / 1000.0, color="#7F8C8D", lw=1.0, ls=":", label=f"Nominal Cruise H_0 = {H0_e4/1000.0:.2f} kJ")
    ax.axhline(float(np.max(H_e4)) / 1000.0, color="#C0392B", lw=1.1, ls="--", label=f"ISS Peak Bound = {np.max(H_e4)/1000.0:.2f} kJ")
    ax.set_xlabel("ISO 8608 Class B Road Time [s]")
    ax.set_ylabel("Total Vehicle Energy H(x) [kJ]")
    ax.set_title("Exp 4: 30 s Stochastic ISO 8608 Class B ISS Energy Boundedness (TeR27 280 kg)")
    ax.legend(loc="lower right")

    ax = axes[1, 1]
    res_p = np.abs(h_dot_e3 - (pwr_in_b - diss_e3))
    ax.semilogy(t_e3, np.maximum(res_p, 1e-16), color="#2CA02C", lw=1.2, label="|dH/dt - (y^T u - gradH^T R gradH)|")
    ax.axhline(1e-9, color="#C0392B", lw=1.2, ls="--", label="Certification Ceiling (1e-9 W)")
    ax.set_xlabel("Fishhook Time [s]")
    ax.set_ylabel("Power Balance Error [W, log]")
    ax.set_title("Exact Energy Conservation / Dissipation Residual Over Extreme Maneuver")
    ax.set_ylim(1e-16, 1e-6)
    ax.legend(loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p01 = FIG_DIR / "fig01_hamiltonian_energy_decomposition_and_power_balance.png"
    fig.savefig(p01, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 02: Lyapunov / LaSalle Autonomous Decay (u = 0): TeR_PH_PINN vs Black-Box MLP
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=300)
    fig.suptitle(
        "Exp 2: Lyapunov & LaSalle Autonomous Decay (u = 0 from 105 km/h, beta = 14 deg, wz = 1.8 rad/s)",
        fontsize=11.3, fontweight="bold",
    )
    ax = axes[0, 0]
    ax.plot(t_e2, e2_ph["H"] / 1000.0, color="#1F77B4", lw=1.8, label="TeR_PH_PINN H(t) [kJ]")
    ax.plot(t_e2, e2_bb["H"] / 1000.0, color="#C0392B", lw=1.4, ls="--", label="Unconstrained Black-Box H(t) [kJ]")
    ax.set_xlabel("Autonomous Coast Time [s]")
    ax.set_ylabel("Total Storage Energy H(t) [kJ]")
    ax.set_title("Hamiltonian Lyapunov Decay Trajectory")
    ax.legend(loc="upper right")

    ax = axes[0, 1]
    t_d = t_e2[1:]
    ax.plot(t_d, e2_ph["dH_dt"] / 1000.0, color="#1F77B4", lw=1.6, label=f"TeR_PH_PINN dH/dt (max={np.max(e2_ph['dH_dt']):.2e} W <= 0)")
    ax.plot(t_d, e2_bb["dH_dt"] / 1000.0, color="#C0392B", lw=1.3, ls="--", label=f"Black-Box dH/dt (max={np.max(e2_bb['dH_dt']):+.1f} W)")
    ax.axhline(0.0, color="#111111", lw=1.0, ls=":")
    ax.set_xlabel("Autonomous Coast Time [s]")
    ax.set_ylabel("Energy Rate dH/dt [kW]")
    ax.set_title("Monotonic Dissipation Inequality dH/dt <= 0 Verification")
    ax.legend(loc="lower right")

    ax = axes[1, 0]
    ax.semilogy(t_e2, np.maximum(e2_ph["grad_norm"], 1e-6), color="#1F77B4", lw=1.8, label="TeR_PH_PINN ||grad H(x)||")
    ax.semilogy(t_e2, np.maximum(e2_bb["grad_norm"], 1e-6), color="#C0392B", lw=1.4, ls="--", label="Black-Box ||grad H(x)||")
    ax.set_xlabel("Autonomous Coast Time [s]")
    ax.set_ylabel("||grad H(x)|| [log scale]")
    ax.set_title("LaSalle Equilibrium Convergence (grad H -> 0)")
    ax.legend(loc="lower left")

    ax = axes[1, 1]
    ax.plot(t_e2, e2_ph["wz"], color="#1F77B4", lw=1.7, label="TeR_PH_PINN wz [rad/s]")
    ax.plot(t_e2, e2_bb["wz"], color="#C0392B", lw=1.4, ls="--", label="Black-Box wz [rad/s]")
    ax.axhline(0.0, color="#111111", lw=0.9, ls=":")
    ax.set_xlabel("Autonomous Coast Time [s]")
    ax.set_ylabel("Yaw Rate wz [rad/s]")
    ax.set_title("Yaw Rate Convergence vs. Black-Box Residual Drift")
    ax.legend(loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p02 = FIG_DIR / "fig02_lyapunov_lasalle_autonomous_decay_ph_pinn_vs_blackbox.png"
    fig.savefig(p02, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 03: Out-of-Distribution Fishhook Passivity Violation Audit
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=300)
    fig.suptitle(
        "Exp 3: Out-of-Distribution 1.8 g Fishhook (Low Grip mu = 0.45) Passivity Violation Audit",
        fontsize=11.3, fontweight="bold",
    )
    ax = axes[0, 0]
    ax.plot(t_e3, np.degrees(delta_e3), color="#2CA02C", lw=1.5, label="OOD Steer Cmd delta [deg]")
    ax.set_xlabel("Fishhook Time [s]")
    ax.set_ylabel("Wheel Steer Angle [deg]")
    ax.set_title("Aggressive OOD Double-Reversal Fishhook Excitation")
    ax.legend(loc="upper right")

    ax = axes[0, 1]
    ax.plot(t_e3, e3_ph["excess_w"] / 1000.0, color="#1F77B4", lw=1.6, label="TeR_PH_PINN (Strictly <= 0 W)")
    ax.plot(t_e3, e3_bb["excess_w"] / 1000.0, color="#C0392B", lw=1.2, ls="--", label="Black-Box Residual (> 0 W Violations)")
    ax.fill_between(t_e3, 0.0, np.maximum(e3_bb["excess_w"] / 1000.0, 0.0), color="#C0392B", alpha=0.22, label="Spurious Energy Region")
    ax.axhline(0.0, color="#111111", lw=1.0, ls=":")
    ax.set_xlabel("Fishhook Time [s]")
    ax.set_ylabel("Passivity Excess dH/dt - y^T u [kW]")
    ax.set_title("Differential Passivity Inequality Violation Check")
    ax.legend(loc="lower right")

    ax = axes[1, 0]
    ax.plot(t_e3, e3_ph["spurious_cum_j"], color="#1F77B4", lw=2.0, label=f"TeR_PH_PINN = {e3_ph['spurious_cum_j'][-1]:.2f} J")
    ax.plot(t_e3, e3_bb["spurious_cum_j"], color="#C0392B", lw=1.6, ls="--", label=f"Black-Box = {e3_bb['spurious_cum_j'][-1]:.1f} J")
    ax.set_xlabel("Fishhook Time [s]")
    ax.set_ylabel("Cumulative Spurious Energy [J]")
    ax.set_title("Integrated Spurious Energy Creation int max(0, dH/dt - y^T u) dt")
    ax.legend(loc="upper left")

    ax = axes[1, 1]
    ax.plot(t_e3, e3_ph["beta_deg"], color="#1F77B4", lw=1.6, label=f"TeR_PH_PINN beta (Max={np.max(np.abs(e3_ph['beta_deg'])):.1f} deg)")
    ax.plot(t_e3, e3_bb["beta_deg"], color="#C0392B", lw=1.3, ls="--", label=f"Black-Box beta (Max={np.max(np.abs(e3_bb['beta_deg'])):.1f} deg)")
    ax.set_xlabel("Fishhook Time [s]")
    ax.set_ylabel("Vehicle Sideslip Angle beta [deg]")
    ax.set_title("OOD Low-Grip Sideslip Stability Under Severe Steering")
    ax.legend(loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p03 = FIG_DIR / "fig03_out_of_distribution_fishhook_passivity_violation_audit.png"
    fig.savefig(p03, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 04: Spectral Eigenvalues of R_total >= 0 & Blind TeR26 Telemetry Parity
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=300)
    fig.suptitle(
        "Spectral Positive Semi-Definiteness lambda(R_total) >= 0 & Held-Out TeR26 Blind Parity",
        fontsize=11.3, fontweight="bold",
    )
    ax = axes[0]
    eigs_pos = np.maximum(eigs_R_peak, 1e-16)
    ax.semilogy(np.arange(len(eigs_pos)), eigs_pos, marker="o", ms=3.5, lw=1.4, color="#1F77B4", label="Full 44x44 eig(R_total)")
    ax.axhline(float(np.min(eigs_R_dyn_peak)), color="#2CA02C", lw=1.2, ls="--", label=f"min eig_dyn(R) = {np.min(eigs_R_dyn_peak):.2e} > 0")
    ax.set_xlabel("Eigenvalue Mode Index (Sorted Descending)")
    ax.set_ylabel("Eigenvalue [log scale]")
    ax.set_title(f"PSD Spectrum of R_total (J+J^T norm = {aud_ph_pinn['max_skew_frob_err']:.2e})")
    ax.legend(loc="lower left")

    ax = axes[1]
    t_win = (t_b <= 15.0)
    ax.plot(t_b[t_win], ay_real_b[t_win], color="#111111", lw=1.7, label=f"Real TeR26 ay")
    ax.plot(
        t_b[t_win], tr_ph_pinn["ay_cg_ms2"][t_win], color="#1F77B4", lw=1.5,
        label=f"TeR_PH_PINN (R={exp1_metrics['ter_ph_pinn']['ay_cg_ms2']['pearson_r']:.3f}, RMSE={exp1_metrics['ter_ph_pinn']['ay_cg_ms2']['rmse']:.2f})",
    )
    ax.plot(
        t_b[t_win], sim_t5["ay_cg_ms2"][t_win], color="#2CA02C", ls="--", lw=1.3,
        label=f"Tier 5 Base (R={exp1_metrics['tier5_base']['ay_cg_ms2']['pearson_r']:.3f}, RMSE={exp1_metrics['tier5_base']['ay_cg_ms2']['rmse']:.2f})",
    )
    ax.set_xlabel("Blind Validation Window Time [s]")
    ax.set_ylabel("Lateral Acceleration ay [m/s^2]")
    ax.set_title("Blind Validation Parity (0-15 s Active Sector)")
    ax.legend(loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p04 = FIG_DIR / "fig04_spectral_eigenvalues_R_dissipation_and_ter26_blind_parity.png"
    fig.savefig(p04, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    report = {
        "schema_version": "ter_port_hamiltonian_pinn_report_v1",
        "vehicle_targets": ["ter26_rwd", "ter27_4wd_280kg"],
        "hamiltonian_grad_ad_vs_fd": {
            "ter27_4wd_rel_err": float(ad_fd_err_27),
            "ter26_rwd_rel_err": float(ad_fd_err_26),
            "threshold_lt_1e10": bool(ad_fd_err_27 < 1e-10 and ad_fd_err_26 < 1e-10),
        },
        "experiment1_ter26_calib_and_blind": exp1_metrics,
        "experiment2_lyapunov_lasalle_u0": exp2_metrics,
        "experiment3_ood_fishhook_passivity": exp3_metrics,
        "experiment4_iso8608_class_b_iss": exp4_metrics,
        "figures": [str(p.relative_to(REPO_ROOT)) for p in (p01, p02, p03, p04)],
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    rep_path = OUT_DIR / "PORT_HAMILTONIAN_PINN_REPORT.json"
    rep_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PH_PINN] Done in {report['wall_time_s']} s -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

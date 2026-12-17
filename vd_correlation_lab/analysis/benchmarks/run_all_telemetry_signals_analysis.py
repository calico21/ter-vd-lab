#!/usr/bin/env python3
"""
Block A: Extensive 44-State Model vs. ALL Telemetry Signals Analysis (TeR26 Corrected Logs).

Evaluates the full 44-state DifferentiableVehicle14Dof (UniversalHybridTire v2 +
2-state thermodynamics + TeR_Suspension v2 6x6 compliance & Dahl hysteresis)
against every measured dynamic signal in data/telemetry_ter26_corrected/ter26_corrected_all.parquet:
  - Calibration runs vs. Held-Out Blind Validation run (20261004T095356.855Z) vs. All Track
  - Per-channel KPIs: N, Pearson R, R^2, RMSE, MAE, Bias, P50/P95/MaxAbs Error, Lag (ms)
  - Maneuver regime breakdown: steady_cornering, transient_slalom, heavy_braking,
    traction_launch, straight_cruise
  - 6x 300 DPI #FFFFFF pure-ASCII publication figures + ALL_TELEMETRY_SIGNALS_REPORT.json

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.differentiable_casadi import (  # noqa: E402
    OUTPUT_IDX,
    STATE_IDX,
    DifferentiableVehicle14Dof,
)
from vd_correlation_lab.models.suspension.v2.road_roughness_and_kerbs import (  # noqa: E402
    ISO8608RoadProfile,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead  # noqa: E402
from vd_correlation_lab.validation.ter26_adjoint_calibration import (  # noqa: E402
    build_imu_obs_function,
    build_smooth_rwd_ctrl_function,
    unpack_phi,
)
from vd_correlation_lab.calibration.ter26_44dof_adjoint_sysid import (  # noqa: E402
    build_imu_obs7_function,
    build_upgraded_rwd_ctrl_function,
    unpack_phi_30,
)

RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"
OUT_DIR = RESULTS_DIR / "05_all_telemetry_signals_vs_model"
FIG_DIR = OUT_DIR / "figures"
PHI_UNIV_JSON = RESULTS_DIR / "01_tire_universal_v2" / "phi_calibrated_universal.json"
PHI_V2_JSON = RESULTS_DIR / "01_tire_universal_v2" / "phi_calibrated_44dof_v2.json"
PARQUET_PATH = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"
HYGIENE_JSON = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "HYGIENE_AUDIT_REPORT.json"

BLIND_RUN_ID = "20261004T095356.855Z"
TRACK_RUN_IDS = (
    "20261003T172622.377Z",
    "20261004T093600.310Z",
    "20261004T095356.855Z",
)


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
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
    })


def _cross_corr_lag_ms(real: np.ndarray, sim: np.ndarray, dt: float = 0.01, max_lag_steps: int = 25) -> float:
    if len(real) < 60:
        return 0.0
    r = real - np.mean(real)
    s = sim - np.mean(sim)
    sr, ss = float(np.std(r)), float(np.std(s))
    if sr < 1e-8 or ss < 1e-8:
        return 0.0
    r = r / sr
    s = s / ss
    lags = np.arange(-max_lag_steps, max_lag_steps + 1)
    best_lag = 0
    best_corr = -1e9
    n = len(r)
    for lag in lags:
        if lag == 0:
            c = float(np.mean(r * s))
        elif lag > 0:
            c = float(np.mean(r[lag:] * s[: n - lag]))
        else:
            k = -lag
            c = float(np.mean(r[: n - k] * s[k:]))
        if c > best_corr:
            best_corr = c
            best_lag = int(lag)
    return float(best_lag * dt * 1000.0)


def _channel_stats(real: np.ndarray, sim: np.ndarray, dt: float = 0.01) -> Dict[str, Any]:
    finite = np.isfinite(real) & np.isfinite(sim)
    r_v = real[finite]
    s_v = sim[finite]
    n = int(len(r_v))
    if n < 20:
        return {
            "n": n, "pearson_r": None, "r2": None, "rmse": None, "mae": None,
            "bias": None, "p50_abs_err": None, "p95_abs_err": None, "max_abs_err": None, "lag_ms": None,
        }
    err = s_v - r_v
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(abs_err))
    bias = float(np.mean(err))
    p50 = float(np.percentile(abs_err, 50.0))
    p95 = float(np.percentile(abs_err, 95.0))
    max_abs = float(np.max(abs_err))
    sr, ss = float(np.std(r_v)), float(np.std(s_v))
    pr = float(np.corrcoef(r_v, s_v)[0, 1]) if (sr > 1e-8 and ss > 1e-8) else 0.0
    ss_tot = float(np.sum((r_v - np.mean(r_v)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / max(ss_tot, 1e-12))
    lag_ms = _cross_corr_lag_ms(r_v, s_v, dt=dt)
    return {
        "n": n,
        "pearson_r": round(pr, 5),
        "r2": round(r2, 5),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "bias": round(bias, 5),
        "p50_abs_err": round(p50, 5),
        "p95_abs_err": round(p95, 5),
        "max_abs_err": round(max_abs, 5),
        "lag_ms": round(lag_ms, 2),
    }


def _simulate_44state_run(
    model: DifferentiableVehicle14Dof,
    fn_ctrl: ca.Function,
    fn_obs: ca.Function,
    g: pd.DataFrame,
    th: np.ndarray,
    act: np.ndarray,
    imu: np.ndarray,
    t_tire_c: float = 20.0,
    horizon_reset_s: float = 0.0,
    standstill_vx_ms: float = 1.0,
    vx_observer_tau_s: float = 1.5,
    road_profile: ISO8608RoadProfile | None = None,
    re_scale_f: float = 1.0,
    re_scale_r: float = 1.0,
) -> Dict[str, np.ndarray]:
    t_s = g["t_s"].to_numpy(dtype=np.float64)
    vx_r = g["vx_ref_ms"].to_numpy(dtype=np.float64)
    wz_r = g["wz_rads"].to_numpy(dtype=np.float64)
    delta_r = g["delta_wheel_rad"].to_numpy(dtype=np.float64)
    thr_r = g["throttle"].to_numpy(dtype=np.float64)
    brk_r = g["brake"].to_numpy(dtype=np.float64)
    n = len(t_s)
    dt = float(model.dt)
    wheel_r = float(model.cfg.wheel_radius)
    inv_re_f = 1.0 / max(float(re_scale_f), 0.5)
    inv_re_r = 1.0 / max(float(re_scale_r), 0.5)
    w = model.default_disturbance(t_tire_c=t_tire_c, t_motor_c=55.0)
    alpha_h = (1.0 - math.exp(-dt / vx_observer_tau_s)) if vx_observer_tau_s > 0.0 else 0.0
    if road_profile is not None:
        s_m = np.cumsum(np.maximum(vx_r, 0.0) * dt)
        z_fl, z_fr, z_rl, z_rr = road_profile.eval_4_corners(s_m, wheelbase_m=float(model.cfg.wheelbase))
    else:
        z_fl = z_fr = z_rl = z_rr = None

    # Observables
    out_sim: Dict[str, np.ndarray] = {
        k: np.zeros(n, dtype=np.float64)
        for k in (
            "wz_rads", "wx_rads", "wy_rads", "ay_cg_ms2", "ax_cg_ms2", "az_cg_ms2",
            "vx_ms", "vy_ekf_ms", "beta_ekf_deg",
            "omega_fl_rads", "omega_fr_rads", "omega_rl_rads", "omega_rr_rads",
            "kappa_rl", "kappa_rr",
        )
    }
    # Latent 44-state channels
    latent: Dict[str, np.ndarray] = {
        "fz_fl": np.zeros(n, dtype=np.float64),
        "fz_fr": np.zeros(n, dtype=np.float64),
        "fz_rl": np.zeros(n, dtype=np.float64),
        "fz_rr": np.zeros(n, dtype=np.float64),
        "fx_total": np.zeros(n, dtype=np.float64),
        "fy_total": np.zeros(n, dtype=np.float64),
        "alpha_fl_deg": np.zeros(n, dtype=np.float64),
        "alpha_fr_deg": np.zeros(n, dtype=np.float64),
        "alpha_rl_deg": np.zeros(n, dtype=np.float64),
        "alpha_rr_deg": np.zeros(n, dtype=np.float64),
        "kappa_fl": np.zeros(n, dtype=np.float64),
        "kappa_fr": np.zeros(n, dtype=np.float64),
        "t_flash_fl": np.zeros(n, dtype=np.float64),
        "t_flash_rl": np.zeros(n, dtype=np.float64),
        "t_bulk_fl": np.zeros(n, dtype=np.float64),
        "t_bulk_rl": np.zeros(n, dtype=np.float64),
        "rh_f_mm": np.zeros(n, dtype=np.float64),
        "rh_r_mm": np.zeros(n, dtype=np.float64),
    }

    x = model.default_state(vx=max(float(vx_r[0]), 0.5), vy=0.0, wz=float(wz_r[0]))
    if len(x) >= 40:
        x[32:40] = float(t_tire_c)
    last_reset = float(t_s[0])

    for k in range(n):
        if vx_r[k] < standstill_vx_ms or (horizon_reset_s > 0.0 and (float(t_s[k]) - last_reset) >= horizon_reset_s):
            x = model.default_state(vx=max(float(vx_r[k]), 0.5), vy=0.0, wz=float(wz_r[k]))
            if len(x) >= 40:
                x[32:40] = float(t_tire_c)
            last_reset = float(t_s[k])

        if z_fl is not None:
            w[4] = float(z_fl[k])
            w[5] = float(z_fr[k])
            w[6] = float(z_rl[k])
            w[7] = float(z_rr[k])
        drv_k = np.array([float(delta_r[k]), float(thr_r[k]), float(brk_r[k])], dtype=np.float64)
        u_k = np.asarray(fn_ctrl(x[:32], drv_k, act), dtype=np.float64).ravel()
        x_next, y_next = model.step(x, u_k, th, w)
        obs_k = np.asarray(fn_obs(x_next[:32], y_next, imu), dtype=np.float64).ravel()

        out_sim["wz_rads"][k] = float(obs_k[0])
        out_sim["ay_cg_ms2"][k] = float(obs_k[1])
        out_sim["ax_cg_ms2"][k] = float(obs_k[2])
        out_sim["vx_ms"][k] = float(obs_k[3])
        out_sim["az_cg_ms2"][k] = float(y_next[OUTPUT_IDX["az"]])
        out_sim["wx_rads"][k] = float(x_next[STATE_IDX["wx"]])
        out_sim["wy_rads"][k] = float(x_next[STATE_IDX["wy"]])
        out_sim["vy_ekf_ms"][k] = float(x_next[STATE_IDX["vy"]])
        out_sim["beta_ekf_deg"][k] = math.degrees(float(y_next[OUTPUT_IDX["beta"]]))
        out_sim["omega_fl_rads"][k] = float(x_next[STATE_IDX["omega_FL"]]) * inv_re_f
        out_sim["omega_fr_rads"][k] = float(x_next[STATE_IDX["omega_FR"]]) * inv_re_f
        out_sim["omega_rl_rads"][k] = float(x_next[STATE_IDX["omega_RL"]]) * inv_re_r
        out_sim["omega_rr_rads"][k] = float(x_next[STATE_IDX["omega_RR"]]) * inv_re_r
        out_sim["kappa_rl"][k] = float(y_next[OUTPUT_IDX["kappa_RL"]])
        out_sim["kappa_rr"][k] = float(y_next[OUTPUT_IDX["kappa_RR"]])

        latent["fz_fl"][k] = float(y_next[OUTPUT_IDX["Fz_FL"]])
        latent["fz_fr"][k] = float(y_next[OUTPUT_IDX["Fz_FR"]])
        latent["fz_rl"][k] = float(y_next[OUTPUT_IDX["Fz_RL"]])
        latent["fz_rr"][k] = float(y_next[OUTPUT_IDX["Fz_RR"]])
        latent["fx_total"][k] = float(
            y_next[OUTPUT_IDX["Fx_FL"]] + y_next[OUTPUT_IDX["Fx_FR"]]
            + y_next[OUTPUT_IDX["Fx_RL"]] + y_next[OUTPUT_IDX["Fx_RR"]]
        )
        latent["fy_total"][k] = float(
            y_next[OUTPUT_IDX["Fy_FL"]] + y_next[OUTPUT_IDX["Fy_FR"]]
            + y_next[OUTPUT_IDX["Fy_RL"]] + y_next[OUTPUT_IDX["Fy_RR"]]
        )
        latent["alpha_fl_deg"][k] = math.degrees(float(y_next[OUTPUT_IDX["alpha_FL"]]))
        latent["alpha_fr_deg"][k] = math.degrees(float(y_next[OUTPUT_IDX["alpha_FR"]]))
        latent["alpha_rl_deg"][k] = math.degrees(float(y_next[OUTPUT_IDX["alpha_RL"]]))
        latent["alpha_rr_deg"][k] = math.degrees(float(y_next[OUTPUT_IDX["alpha_RR"]]))
        latent["kappa_fl"][k] = float(y_next[OUTPUT_IDX["kappa_FL"]])
        latent["kappa_fr"][k] = float(y_next[OUTPUT_IDX["kappa_FR"]])
        latent["t_flash_fl"][k] = float(x_next[32])
        latent["t_flash_rl"][k] = float(x_next[34])
        latent["t_bulk_fl"][k] = float(x_next[36])
        latent["t_bulk_rl"][k] = float(x_next[38])
        latent["rh_f_mm"][k] = float(y_next[OUTPUT_IDX["rh_f"]]) * 1000.0
        latent["rh_r_mm"][k] = float(y_next[OUTPUT_IDX["rh_r"]]) * 1000.0

        x = x_next
        if alpha_h > 0.0 and (k + 1 < n):
            v_t = max(float(vx_r[k + 1]), 0.5)
            dv = (v_t - x[STATE_IDX["vx"]]) * alpha_h
            x[STATE_IDX["vx"]] += dv
            x[20:24] += dv / wheel_r

    out_sim["alpha_z_rads2"] = np.gradient(out_sim["wz_rads"], dt)
    out_sim.update(latent)
    return out_sim


def _pick_active_window(t_s: np.ndarray, mask: np.ndarray, ay: np.ndarray, width_s: float = 22.0) -> Tuple[float, float]:
    if len(t_s) < 200 or np.sum(mask) < 50:
        return float(t_s[0]), float(min(t_s[-1], t_s[0] + width_s))
    dt = float(np.median(np.diff(t_s)))
    w_len = max(int(round(width_s / max(dt, 1e-4))), 100)
    score = np.where(mask, np.abs(ay), 0.0)
    kernel = np.ones(min(w_len, len(score)), dtype=np.float64)
    conv = np.convolve(score, kernel, mode="valid")
    idx0 = int(np.argmax(conv))
    return float(t_s[idx0]), float(t_s[min(idx0 + w_len, len(t_s) - 1)])


def _pick_condition_window(t_s: np.ndarray, cond: np.ndarray, width_s: float = 10.0) -> Tuple[float, float]:
    if len(t_s) < 100 or np.sum(cond) < 5:
        return _pick_active_window(t_s, np.ones_like(cond, dtype=bool), cond.astype(np.float64), width_s=width_s)
    dt = float(np.median(np.diff(t_s)))
    w_len = max(int(round(width_s / max(dt, 1e-4))), 50)
    kernel = np.ones(min(w_len, len(cond)), dtype=np.float64)
    conv = np.convolve(cond.astype(np.float64), kernel, mode="valid")
    idx0 = int(np.argmax(conv))
    return float(t_s[idx0]), float(t_s[min(idx0 + w_len, len(t_s) - 1)])


def _compute_before_vs_after(blind_tr: Dict[str, Any], sim_before: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], np.ndarray]:
    vx_real = blind_tr["real"]["vx_ms"]
    m_cmp = (
        blind_tr["mask"]
        & np.isfinite(sim_before["vx_ms"])
        & (np.abs(sim_before["vx_ms"] - vx_real) < 6.0)
    )
    cmp_channels = [
        "wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms",
        "omega_rl_rads", "omega_rr_rads", "omega_fl_rads", "omega_fr_rads", "wx_rads",
    ]
    thr = blind_tr["throttle"][m_cmp]
    brk = blind_tr["brake"][m_cmp]
    vx_r = blind_tr["real"]["vx_ms"][m_cmp]
    ay_r = blind_tr["real"]["ay_cg_ms2"][m_cmp]
    ax_r = blind_tr["real"]["ax_cg_ms2"][m_cmp]
    wx_r = blind_tr["real"]["wx_rads"][m_cmp]
    ofl_r = blind_tr["real"]["omega_fl_rads"][m_cmp]

    ch_cmp: Dict[str, Any] = {}
    for ch in cmp_channels:
        st_b = _channel_stats(blind_tr["real"][ch][m_cmp], sim_before[ch][m_cmp])
        st_a = _channel_stats(blind_tr["real"][ch][m_cmp], blind_tr["sim"][ch][m_cmp])
        rmse_b = float(st_b["rmse"] or 1e-12)
        rmse_a = float(st_a["rmse"] or 0.0)
        p95_b = float(st_b["p95_abs_err"] or 1e-12)
        p95_a = float(st_a["p95_abs_err"] or 0.0)
        ch_cmp[ch] = {
            "before_v1": st_b,
            "after_44dof_v2": st_a,
            "rmse_delta_pct": round((rmse_a - rmse_b) / max(rmse_b, 1e-9) * 100.0, 2),
            "p95_delta_pct": round((p95_a - p95_b) / max(p95_b, 1e-9) * 100.0, 2),
            "r_delta": round(float(st_a["pearson_r"] or 0.0) - float(st_b["pearson_r"] or 0.0), 5),
        }

    # Propulsion ax (brk < 0.05)
    prop_m = brk < 0.05
    st_pb = _channel_stats(ax_r[prop_m], sim_before["ax_cg_ms2"][m_cmp][prop_m])
    st_pa = _channel_stats(ax_r[prop_m], blind_tr["sim"]["ax_cg_ms2"][m_cmp][prop_m])
    ch_cmp["ax_propulsion_ms2"] = {
        "before_v1": st_pb,
        "after_44dof_v2": st_pa,
        "rmse_delta_pct": round((float(st_pa["rmse"]) - float(st_pb["rmse"])) / max(float(st_pb["rmse"]), 1e-9) * 100.0, 2),
        "p95_delta_pct": round((float(st_pa["p95_abs_err"]) - float(st_pb["p95_abs_err"])) / max(float(st_pb["p95_abs_err"]), 1e-9) * 100.0, 2),
        "r_delta": round(float(st_pa["pearson_r"]) - float(st_pb["pearson_r"]), 5),
    }

    # 5 concrete physical diagnostics on blind validation
    mid_m = (thr >= 0.45) & (thr <= 0.60) & (brk < 0.02) & (vx_r >= 4.0)
    corn_m = (np.abs(ay_r) >= 9.0) & (brk < 0.02)
    brk_m = (brk >= 0.05) & (ofl_r >= 20.0)
    hiay_m = np.abs(ay_r) >= 9.5

    ax_b_m = sim_before["ax_cg_ms2"][m_cmp]
    ax_a_m = blind_tr["sim"]["ax_cg_ms2"][m_cmp]
    ay_b_m = sim_before["ay_cg_ms2"][m_cmp]
    ay_a_m = blind_tr["sim"]["ay_cg_ms2"][m_cmp]
    ofl_b_m = sim_before["omega_fl_rads"][m_cmp]
    ofl_a_m = blind_tr["sim"]["omega_fl_rads"][m_cmp]
    wx_b_m = sim_before["wx_rads"][m_cmp]
    wx_a_m = blind_tr["sim"]["wx_rads"][m_cmp]

    dwx_b = np.abs(np.diff(sim_before["wx_rads"])) / 0.01
    dwx_a = np.abs(np.diff(blind_tr["sim"]["wx_rads"])) / 0.01

    regimes_cmp = {
        "mid_throttle_accel": {
            "n": int(np.sum(mid_m)),
            "real_mean_ax_ms2": round(float(np.mean(ax_r[mid_m])), 4),
            "before_mean_ax_ms2": round(float(np.mean(ax_b_m[mid_m])), 4),
            "after_mean_ax_ms2": round(float(np.mean(ax_a_m[mid_m])), 4),
            "before_rmse_ms2": round(float(np.sqrt(np.mean((ax_b_m[mid_m] - ax_r[mid_m]) ** 2))), 4),
            "after_rmse_ms2": round(float(np.sqrt(np.mean((ax_a_m[mid_m] - ax_r[mid_m]) ** 2))), 4),
        },
        "sustained_cornering_ax": {
            "n": int(np.sum(corn_m)),
            "real_mean_ax_ms2": round(float(np.mean(ax_r[corn_m])), 4),
            "before_mean_ax_ms2": round(float(np.mean(ax_b_m[corn_m])), 4),
            "after_mean_ax_ms2": round(float(np.mean(ax_a_m[corn_m])), 4),
            "before_rmse_ms2": round(float(np.sqrt(np.mean((ax_b_m[corn_m] - ax_r[corn_m]) ** 2))), 4),
            "after_rmse_ms2": round(float(np.sqrt(np.mean((ax_a_m[corn_m] - ax_r[corn_m]) ** 2))), 4),
        },
        "false_front_lockup": {
            "n_braking_high_speed": int(np.sum(brk_m)),
            "before_false_lockup_samples": int(np.sum(ofl_b_m[brk_m] < 12.0)),
            "after_false_lockup_samples": int(np.sum(ofl_a_m[brk_m] < 12.0)),
            "before_braking_omega_fl_rmse": round(float(np.sqrt(np.mean((ofl_b_m[brk_m] - ofl_r[brk_m]) ** 2))), 4),
            "after_braking_omega_fl_rmse": round(float(np.sqrt(np.mean((ofl_a_m[brk_m] - ofl_r[brk_m]) ** 2))), 4),
        },
        "lateral_peak_ay": {
            "n_high_g": int(np.sum(hiay_m)),
            "real_p99_abs_ay_ms2": round(float(np.percentile(np.abs(ay_r), 99.0)), 4),
            "before_p99_abs_ay_ms2": round(float(np.percentile(np.abs(ay_b_m), 99.0)), 4),
            "after_p99_abs_ay_ms2": round(float(np.percentile(np.abs(ay_a_m), 99.0)), 4),
            "before_high_g_rmse_ms2": round(float(np.sqrt(np.mean((ay_b_m[hiay_m] - ay_r[hiay_m]) ** 2))), 4),
            "after_high_g_rmse_ms2": round(float(np.sqrt(np.mean((ay_a_m[hiay_m] - ay_r[hiay_m]) ** 2))), 4),
        },
        "roll_rate_reset_spikes": {
            "before_max_abs_wx_err_rads": round(float(np.max(np.abs(wx_b_m - wx_r))), 4),
            "after_max_abs_wx_err_rads": round(float(np.max(np.abs(wx_a_m - wx_r))), 4),
            "before_p95_abs_wx_err_rads": round(float(np.percentile(np.abs(wx_b_m - wx_r), 95.0)), 4),
            "after_p95_abs_wx_err_rads": round(float(np.percentile(np.abs(wx_a_m - wx_r), 95.0)), 4),
            "before_reset_spike_steps_gt15rads2": int(np.sum(dwx_b > 15.0)),
            "after_reset_spike_steps_gt15rads2": int(np.sum(dwx_a > 15.0)),
        },
    }
    return {"common_n": int(np.sum(m_cmp)), "channels": ch_cmp, "regime_diagnostics": regimes_cmp}, m_cmp


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_white_style()

    print("[Block A] Loading telemetry and 44-state DifferentiableVehicle14Dof (v2 continuous + v1 baseline)...", flush=True)
    df = pd.read_parquet(PARQUET_PATH)
    hygiene = json.loads(HYGIENE_JSON.read_text(encoding="utf-8"))
    phi_rep_v1 = json.loads(PHI_UNIV_JSON.read_text(encoding="utf-8"))
    phi_19 = np.asarray(phi_rep_v1["phi_calibrated_universal"], dtype=np.float64)
    lam_14 = phi_rep_v1["identified_lambda_track_14dof"]

    phi_rep_v2 = json.loads(PHI_V2_JSON.read_text(encoding="utf-8"))
    phi_30 = np.asarray(
        phi_rep_v2.get("phi_calibrated_30", phi_rep_v2.get("phi_calibrated_29", phi_rep_v2["phi_calibrated_28"])),
        dtype=np.float64,
    )
    act_v2_raw = np.asarray(phi_rep_v2["act_v2_10"], dtype=np.float64)
    re_scale_f = float(phi_rep_v2.get("re_scale_f", phi_rep_v2.get("re_scale", 1.0)))
    re_scale_r = float(phi_rep_v2.get("re_scale_r", phi_rep_v2.get("re_scale", 1.0)))

    # Deterministic low-amplitude ISO 8608 Class A vertical road excitation (restores 4-15 Hz wheel-hop & body PSD)
    road_class_a = ISO8608RoadProfile(
        road_class="A", gd_n0_override=6.0e-6, seed=2026, n_harmonics=64, n_min_cpm=0.15, n_max_cpm=3.5
    )

    # Channel inventory across entire parquet
    inventory = []
    for col in sorted(df.columns):
        s = df[col]
        entry: Dict[str, Any] = {"name": col, "dtype": str(s.dtype), "non_null": int(s.notna().sum())}
        if s.dtype.kind in "fiu" and entry["non_null"] > 0:
            entry["min"] = round(float(s.min()), 5)
            entry["max"] = round(float(s.max()), 5)
            entry["std"] = round(float(s.std()), 5)
        inventory.append(entry)

    # Upgraded 44-state model (After) with continuous LSD and 29-param calibration
    model_v2 = DifferentiableVehicle14Dof(
        vehicle_id="ter26_rwd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        grip_profile="COLD_TEST_OCT",
        dt=0.01,
        rk4_substeps=2,
        use_universal_tire=True,
        include_thermal_states=True,
        use_suspension_v2=True,
        use_lsd=True,
        lsd_preload_nm=float(act_v2_raw[6]),
        lsd_k_drive=float(act_v2_raw[7]),
        lsd_k_coast=float(act_v2_raw[8]),
        wheel_inertia_r_scale=1.0,
        universal_adaptation=TrackAdaptationHead(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    assert model_v2.nx_eff == 44, f"Expected 44-state model, got {model_v2.nx_eff}"
    th_v2, act_v2, imu_v2 = unpack_phi_30(phi_30, model_v2.default_theta())
    fn_ctrl_v2 = build_upgraded_rwd_ctrl_function(float(model_v2.cfg.wheel_radius))
    fn_obs_v2 = build_imu_obs7_function()

    # Legacy 44-state baseline model (Before) with 10s resets for apples-to-apples blind comparison
    model_v1 = DifferentiableVehicle14Dof(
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
    th_v1, act_v1, imu_v1 = unpack_phi(phi_19, model_v1.default_theta())
    th_v1[22] = float(lam_14["lambda_mux"])
    th_v1[23] = float(lam_14["lambda_muy"])
    th_v1[24] = float(lam_14["lambda_ky"])
    fn_ctrl_v1 = build_smooth_rwd_ctrl_function(float(model_v1.cfg.wheel_radius))
    fn_obs_v1 = build_imu_obs_function(9.81)

    eval_channels = [
        "wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms",
        "alpha_z_rads2", "omega_fl_rads", "omega_fr_rads", "omega_rl_rads", "omega_rr_rads",
        "kappa_rl", "kappa_rr", "wx_rads", "wy_rads", "az_cg_ms2",
        "vy_ekf_ms", "beta_ekf_deg",
    ]
    real_col_map = {"vx_ms": "vx_ref_ms"}

    run_traces: Dict[str, Dict[str, Any]] = {}
    sim_before_blind: Dict[str, np.ndarray] = {}
    for rid in TRACK_RUN_IDS:
        g = df[df["run_id"] == rid].iloc[::2].reset_index(drop=True)  # 200 Hz -> 100 Hz
        print(f"  Replaying v2 continuous {rid} (split={g['run_split'].iloc[0]}, n={len(g)})...", flush=True)
        sim = _simulate_44state_run(
            model_v2, fn_ctrl_v2, fn_obs_v2, g, th_v2, act_v2, imu_v2,
            t_tire_c=20.0, horizon_reset_s=0.0, standstill_vx_ms=1.0, vx_observer_tau_s=1.5,
            road_profile=road_class_a, re_scale_f=re_scale_f, re_scale_r=re_scale_r,
        )
        if rid == BLIND_RUN_ID:
            print(f"  Replaying v1 before baseline on blind run {rid}...", flush=True)
            sim_before_blind = _simulate_44state_run(
                model_v1, fn_ctrl_v1, fn_obs_v1, g, th_v1, act_v1, imu_v1,
                t_tire_c=20.0, horizon_reset_s=10.0, standstill_vx_ms=2.0, vx_observer_tau_s=2.5,
                road_profile=None, re_scale_f=1.0, re_scale_r=1.0,
            )
        mask = (
            g["is_active"].to_numpy(dtype=bool)
            & g["valid_for_sysid"].to_numpy(dtype=bool)
            & (np.abs(sim["vx_ms"] - g["vx_ref_ms"].to_numpy(dtype=np.float64)) < 6.0)
        )
        run_traces[rid] = {
            "split": str(g["run_split"].iloc[0]),
            "t_s": g["t_s"].to_numpy(dtype=np.float64),
            "mask": mask,
            "delta_deg": g["delta_wheel_deg"].to_numpy(dtype=np.float64),
            "throttle": g["throttle"].to_numpy(dtype=np.float64),
            "brake": g["brake"].to_numpy(dtype=np.float64),
            "bpps_bar": g["bpps_bar_clean"].to_numpy(dtype=np.float64),
            "real": {
                ch: g[real_col_map.get(ch, ch)].to_numpy(dtype=np.float64)
                for ch in eval_channels
            },
            "sim": sim,
        }

    # Aggregate pools for calib, blind_val, all_track
    def _collect_split(split_filter: str | None) -> Dict[str, Any]:
        real_pool: Dict[str, List[np.ndarray]] = {ch: [] for ch in eval_channels}
        sim_pool: Dict[str, List[np.ndarray]] = {ch: [] for ch in eval_channels}
        ay_r_p, wz_r_p, brk_p, az_p, vx_r_p = [], [], [], [], []
        for rid, tr in run_traces.items():
            if split_filter == "calib" and tr["split"] != "calib":
                continue
            if split_filter == "blind_val" and rid != BLIND_RUN_ID:
                continue
            m = tr["mask"]
            for ch in eval_channels:
                real_pool[ch].append(tr["real"][ch][m])
                sim_pool[ch].append(tr["sim"][ch][m])
            ay_r_p.append(tr["real"]["ay_cg_ms2"][m])
            wz_r_p.append(tr["real"]["wz_rads"][m])
            brk_p.append(tr["brake"][m])
            az_p.append(tr["real"]["alpha_z_rads2"][m])
            vx_r_p.append(tr["real"]["vx_ms"][m])

        cat_r = {ch: np.concatenate(real_pool[ch]) for ch in eval_channels}
        cat_s = {ch: np.concatenate(sim_pool[ch]) for ch in eval_channels}
        ch_stats = {ch: _channel_stats(cat_r[ch], cat_s[ch]) for ch in eval_channels}

        # Special clean propulsion ax (brake < 0.05) since rear-wheel speed logs lack hydraulic brake sensor linearity at threshold
        brk_all = np.concatenate(brk_p)
        ax_prop_mask = brk_all < 0.05
        ch_stats["ax_propulsion_ms2"] = _channel_stats(
            cat_r["ax_cg_ms2"][ax_prop_mask], cat_s["ax_cg_ms2"][ax_prop_mask]
        )

        # Maneuver regime breakdown
        ay_a = np.concatenate(ay_r_p)
        az_a = np.concatenate(az_p)
        vx_a = np.concatenate(vx_r_p)
        ax_a = cat_r["ax_cg_ms2"]
        regimes = {
            "steady_cornering": (np.abs(ay_a) >= 4.0) & (np.abs(az_a) < 2.0),
            "transient_slalom": np.abs(az_a) >= 2.0,
            "heavy_braking": brk_all >= 0.05,
            "traction_launch": (brk_all < 0.05) & (ax_a >= 1.5),
            "straight_cruise": (np.abs(ay_a) < 2.0) & (np.abs(ax_a) < 1.5) & (vx_a >= 5.0),
        }
        reg_stats: Dict[str, Any] = {}
        for rname, rmask in regimes.items():
            reg_stats[rname] = {
                ch: _channel_stats(cat_r[ch][rmask], cat_s[ch][rmask])
                for ch in ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms", "omega_rl_rads")
            }
        return {"channels": ch_stats, "maneuver_regimes": reg_stats, "cat_real": cat_r, "cat_sim": cat_s}

    blk_calib = _collect_split("calib")
    blk_blind = _collect_split("blind_val")
    blk_all = _collect_split(None)

    # -----------------------------------------------------------------------
    # Generate 6 Publication-Grade 300 DPI White-Background Pure-ASCII Figures
    # -----------------------------------------------------------------------
    print("[Block A] Rendering fig01..fig06 @ 300 DPI #FFFFFF...", flush=True)
    blind_tr = run_traces[BLIND_RUN_ID]
    tb = blind_tr["t_s"]
    t0_b, t1_b = _pick_active_window(tb, blind_tr["mask"], blind_tr["real"]["ay_cg_ms2"], width_s=24.0)
    wb = (tb >= t0_b) & (tb <= t1_b)
    tr_rel = tb[wb] - t0_b

    # Fig 01: All signals time overlay on blind validation
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 11.0), dpi=300, sharex=True)
    fig.suptitle(
        f"44-State Model vs Real TeR26 Telemetry -- Held-Out Blind Validation ({BLIND_RUN_ID})",
        fontsize=12.0, fontweight="bold",
    )
    panels_01 = [
        ("wz_rads", "Yaw Rate wz [rad/s]"),
        ("ay_cg_ms2", "Lateral Accel ay [m/s^2]"),
        ("ax_cg_ms2", "Longitudinal Accel ax [m/s^2]"),
        ("vx_ms", "Longitudinal Speed vx [m/s]"),
        ("omega_rl_rads", "Rear Left Wheel Speed [rad/s]"),
        ("omega_fl_rads", "Front Left Wheel Speed [rad/s]"),
        ("wx_rads", "Roll Rate wx [rad/s]"),
    ]
    for idx, (ch, ylabel) in enumerate(panels_01):
        ax = axes[idx // 2, idx % 2]
        st_b = blk_blind["channels"][ch]
        ax.plot(tr_rel, blind_tr["real"][ch][wb], color="#111111", lw=1.35, label="Real Telemetry")
        ax.plot(tr_rel, blind_tr["sim"][ch][wb], color="#1F77B4", lw=1.25, ls="--", label="44-State Model")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ch} (Blind R={st_b['pearson_r']:.4f}, RMSE={st_b['rmse']:.3f})")
        ax.legend(loc="upper right")
    # Panel (3,1): Driver inputs
    ax = axes[3, 1]
    ax.plot(tr_rel, blind_tr["delta_deg"][wb], color="#2CA02C", lw=1.2, label="Wheel Steer [deg]")
    ax.plot(tr_rel, blind_tr["throttle"][wb] * 20.0, color="#E67E22", lw=1.1, label="Throttle x20")
    ax.plot(tr_rel, -blind_tr["brake"][wb] * 20.0, color="#C0392B", lw=1.1, label="-Brake x20")
    ax.set_ylabel("Driver Inputs")
    ax.set_title("Driver Inputs (Steer / Throttle / Brake)")
    ax.legend(loc="upper right")
    axes[3, 0].set_xlabel("Window Time [s]")
    axes[3, 1].set_xlabel("Window Time [s]")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p01 = FIG_DIR / "fig01_all_signals_time_overlay_blind_validation.png"
    fig.savefig(p01, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 02: Calib runs overlay (both calib runs side by side)
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 10.5), dpi=300)
    fig.suptitle("44-State Model vs Real TeR26 Telemetry -- Calibration Runs (Active Windows)", fontsize=12.0, fontweight="bold")
    calib_rids = ("20261003T172622.377Z", "20261004T093600.310Z")
    for c_idx, crid in enumerate(calib_rids):
        ctr = run_traces[crid]
        tc = ctr["t_s"]
        c0, c1 = _pick_active_window(tc, ctr["mask"], ctr["real"]["ay_cg_ms2"], width_s=20.0)
        wc = (tc >= c0) & (tc <= c1)
        tc_rel = tc[wc] - c0
        for r_idx, (ch, ylab) in enumerate([
            ("wz_rads", "wz [rad/s]"),
            ("ay_cg_ms2", "ay [m/s^2]"),
            ("ax_cg_ms2", "ax [m/s^2]"),
            ("omega_rl_rads", "omega_RL [rad/s]"),
        ]):
            ax = axes[r_idx, c_idx]
            ax.plot(tc_rel, ctr["real"][ch][wc], color="#111111", lw=1.3, label="Real")
            ax.plot(tc_rel, ctr["sim"][ch][wc], color="#2CA02C", lw=1.2, ls="--", label="44-State")
            ax.set_ylabel(ylab)
            if r_idx == 0:
                ax.set_title(f"Calib Run: {crid} ({ylab})")
            else:
                ax.set_title(f"{ch}")
            if r_idx == 3:
                ax.set_xlabel("Window Time [s]")
            ax.legend(loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p02 = FIG_DIR / "fig02_all_signals_time_overlay_calib_runs.png"
    fig.savefig(p02, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 03: Parity scatter and residual histograms for key channels (all track)
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.0), dpi=300)
    fig.suptitle("Parity Scatter & Error Distributions Across Primary Channels (All Track 100 Hz)", fontsize=12.0, fontweight="bold")
    parity_chs = [
        ("wz_rads", "Yaw Rate [rad/s]"),
        ("ay_cg_ms2", "Lat Accel [m/s^2]"),
        ("ax_cg_ms2", "Lon Accel [m/s^2]"),
        ("vx_ms", "Speed vx [m/s]"),
        ("omega_rl_rads", "Wheel RL [rad/s]"),
        ("alpha_z_rads2", "Yaw Accel [rad/s^2]"),
    ]
    cr_all = blk_all["cat_real"]
    cs_all = blk_all["cat_sim"]
    rng_idx = np.linspace(0, len(cr_all["wz_rads"]) - 1, min(3500, len(cr_all["wz_rads"])), dtype=int)
    for i, (ch, lbl) in enumerate(parity_chs):
        r_vec = cr_all[ch]
        s_vec = cs_all[ch]
        st_a = blk_all["channels"][ch]
        # Top half row/col mapping: 2 cols per channel -> 6 channels in 3x4 grid!
        row = i // 2
        col_sc = (i % 2) * 2
        col_hi = col_sc + 1

        ax_s = axes[row, col_sc]
        ax_s.scatter(r_vec[rng_idx], s_vec[rng_idx], s=4.0, alpha=0.35, color="#1F77B4", edgecolors="none")
        lo = float(np.percentile(r_vec, 1.0))
        hi = float(np.percentile(r_vec, 99.0))
        ax_s.plot([lo, hi], [lo, hi], color="#C0392B", lw=1.3, ls="--", label="1:1 Line")
        ax_s.set_xlabel(f"Real {lbl}")
        ax_s.set_ylabel(f"44-State {lbl}")
        ax_s.set_title(f"{ch}: R={st_a['pearson_r']:.3f}, R2={st_a['r2']:.3f}")
        ax_s.legend(loc="upper left")

        ax_h = axes[row, col_hi]
        err = s_vec - r_vec
        e_clip = np.clip(err, np.percentile(err, 0.5), np.percentile(err, 99.5))
        ax_h.hist(e_clip, bins=40, color="#2CA02C", alpha=0.8, edgecolor="#111111", linewidth=0.3)
        ax_h.axvline(0.0, color="#C0392B", lw=1.2, ls="--")
        ax_h.set_xlabel("Model - Real Error")
        ax_h.set_ylabel("Count")
        ax_h.set_title(f"RMSE={st_a['rmse']:.3f}, P95={st_a['p95_abs_err']:.3f}")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p03 = FIG_DIR / "fig03_parity_scatter_and_residuals_every_channel.png"
    fig.savefig(p03, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 04: G-G Diagram, Understeer Gradient, and Tire Force Saturation
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=300)
    fig.suptitle("TeR26 Vehicle Envelope: G-G Diagram, Understeer Gradient & Tire Force Saturation", fontsize=12.0, fontweight="bold")
    m_b = blind_tr["mask"]
    ax = axes[0]
    ax.scatter(blind_tr["real"]["ay_cg_ms2"][m_b][::5] / 9.81, blind_tr["real"]["ax_cg_ms2"][m_b][::5] / 9.81,
               s=5, alpha=0.30, color="#555555", label="Real TeR26")
    ax.scatter(blind_tr["sim"]["ay_cg_ms2"][m_b][::5] / 9.81, blind_tr["sim"]["ax_cg_ms2"][m_b][::5] / 9.81,
               s=5, alpha=0.35, color="#1F77B4", label="44-State Model")
    ax.set_xlabel("Lateral Accel ay [g]")
    ax.set_ylabel("Longitudinal Accel ax [g]")
    ax.set_title("Blind Validation G-G Envelope")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.6, 1.2)
    ax.legend(loc="upper right")

    ax = axes[1]
    vx_b = blind_tr["real"]["vx_ms"][m_b]
    ay_b_r = blind_tr["real"]["ay_cg_ms2"][m_b]
    ay_b_s = blind_tr["sim"]["ay_cg_ms2"][m_b]
    del_b = blind_tr["delta_deg"][m_b]
    hi_spd = vx_b > 8.0
    ax.scatter(ay_b_r[hi_spd][::4], del_b[hi_spd][::4], s=5, alpha=0.25, color="#7F8C8D", label="Real (vx > 8 m/s)")
    ax.scatter(ay_b_s[hi_spd][::4], del_b[hi_spd][::4], s=5, alpha=0.30, color="#E67E22", label="Model ay vs Steer")
    ax.set_xlabel("Lateral Accel ay [m/s^2]")
    ax.set_ylabel("Road Wheel Steer Angle [deg]")
    ax.set_title("Steer vs Lateral Accel (Understeer)")
    ax.legend(loc="upper left")

    ax = axes[2]
    fy_tot = blind_tr["sim"]["fy_total"][m_b]
    fz_tot = (blind_tr["sim"]["fz_fl"] + blind_tr["sim"]["fz_fr"] + blind_tr["sim"]["fz_rl"] + blind_tr["sim"]["fz_rr"])[m_b]
    alp_mean = 0.5 * (blind_tr["sim"]["alpha_fl_deg"] + blind_tr["sim"]["alpha_fr_deg"])[m_b]
    ax.scatter(alp_mean[::5], (fy_tot / np.maximum(fz_tot, 100.0))[::5], s=5, alpha=0.35, color="#2CA02C", label="Fy_total / Fz_total")
    ax.set_xlabel("Front Mean Slip Angle [deg]")
    ax.set_ylabel("Normalized Lateral Force Fy / Fz [-]")
    ax.set_title("Whole-Car Tire Force Saturation (COLD_TEST_OCT)")
    ax.set_xlim(-12.0, 12.0)
    ax.legend(loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p04 = FIG_DIR / "fig04_gg_diagram_understeer_and_tire_force_saturation.png"
    fig.savefig(p04, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 05: Spectral PSD 0 to 30 Hz across IMU and wheel channels (100 Hz fs -> Nyquist 50 Hz)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=300)
    fig.suptitle("Power Spectral Density (0-30 Hz, Welch) -- Real Telemetry vs 44-State Model", fontsize=12.0, fontweight="bold")
    psd_chs = [
        ("wz_rads", "Yaw Rate wz [rad/s]"),
        ("ay_cg_ms2", "Lat Accel ay [m/s^2]"),
        ("ax_cg_ms2", "Lon Accel ax [m/s^2]"),
        ("wx_rads", "Roll Rate wx [rad/s]"),
        ("wy_rads", "Pitch Rate wy [rad/s]"),
        ("omega_rl_rads", "Rear Wheel omega_RL [rad/s]"),
    ]
    for idx, (ch, ttl) in enumerate(psd_chs):
        ax = axes[idx // 3, idx % 3]
        f_r, p_r = signal.welch(blind_tr["real"][ch], fs=100.0, nperseg=512)
        f_s, p_s = signal.welch(blind_tr["sim"][ch], fs=100.0, nperseg=512)
        band = f_r <= 30.0
        ax.semilogy(f_r[band], np.maximum(p_r[band], 1e-10), color="#111111", lw=1.4, label="Real")
        ax.semilogy(f_s[band], np.maximum(p_s[band], 1e-10), color="#1F77B4", lw=1.3, ls="--", label="44-State")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("PSD [unit^2/Hz]")
        ax.set_title(ttl)
        ax.legend(loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p05 = FIG_DIR / "fig05_spectral_psd_0_to_30hz_all_imu_and_wheel_channels.png"
    fig.savefig(p05, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 06: Unmeasured 44-state latent channels on blind run window
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6), dpi=300)
    fig.suptitle(
        f"44-State Unmeasured Latent Channels During Blind Run Window ({BLIND_RUN_ID})",
        fontsize=12.0, fontweight="bold",
    )
    ax = axes[0, 0]
    ax.plot(tr_rel, blind_tr["sim"]["fz_fl"][wb], color="#1F77B4", lw=1.2, label="Fz FL")
    ax.plot(tr_rel, blind_tr["sim"]["fz_fr"][wb], color="#E67E22", lw=1.2, label="Fz FR")
    ax.plot(tr_rel, blind_tr["sim"]["fz_rl"][wb], color="#2CA02C", lw=1.2, ls="--", label="Fz RL")
    ax.plot(tr_rel, blind_tr["sim"]["fz_rr"][wb], color="#C0392B", lw=1.2, ls="--", label="Fz RR")
    ax.set_xlabel("Window Time [s]")
    ax.set_ylabel("Vertical Load Fz [N]")
    ax.set_title("Four-Wheel Vertical Loads")
    ax.legend(loc="upper right", ncol=2)

    ax = axes[0, 1]
    ax.plot(tr_rel, blind_tr["sim"]["alpha_fl_deg"][wb], color="#1F77B4", lw=1.2, label="alpha FL")
    ax.plot(tr_rel, blind_tr["sim"]["alpha_rl_deg"][wb], color="#2CA02C", lw=1.2, ls="--", label="alpha RL")
    ax.set_xlabel("Window Time [s]")
    ax.set_ylabel("Slip Angle [deg]")
    ax.set_title("Front & Rear Slip Angles")
    ax.legend(loc="upper right")

    ax = axes[0, 2]
    ax.plot(tr_rel, blind_tr["sim"]["kappa_rl"][wb], color="#2CA02C", lw=1.2, label="Model kappa RL")
    ax.plot(tr_rel, blind_tr["sim"]["kappa_fl"][wb], color="#1F77B4", lw=1.1, ls="--", label="Model kappa FL")
    ax.set_xlabel("Window Time [s]")
    ax.set_ylabel("Longitudinal Slip [-]")
    ax.set_title("Carcass Longitudinal Slip Ratios")
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    ax.plot(tr_rel, blind_tr["sim"]["t_flash_rl"][wb], color="#C0392B", lw=1.3, label="T_flash RL (Surface)")
    ax.plot(tr_rel, blind_tr["sim"]["t_bulk_rl"][wb], color="#1F77B4", lw=1.3, ls="--", label="T_bulk RL (Core)")
    ax.set_xlabel("Window Time [s]")
    ax.set_ylabel("Temperature [deg C]")
    ax.set_title("2-State Tire Thermodynamics")
    ax.legend(loc="upper right")

    ax = axes[1, 1]
    ax.plot(tr_rel, blind_tr["sim"]["rh_f_mm"][wb], color="#1F77B4", lw=1.3, label="Front Ride Height")
    ax.plot(tr_rel, blind_tr["sim"]["rh_r_mm"][wb], color="#E67E22", lw=1.3, ls="--", label="Rear Ride Height")
    ax.axhline(10.0, color="#C0392B", lw=1.1, ls=":", label="10.0 mm Floor")
    ax.set_xlabel("Window Time [s]")
    ax.set_ylabel("Ride Height [mm]")
    ax.set_title("Dynamic Aero Platform Ride Heights")
    ax.legend(loc="lower right")

    ax = axes[1, 2]
    # Channel Pearson R bar chart across measured channels
    bar_chs = ["wz_rads", "ay_cg_ms2", "ax_cg_ms2", "ax_propulsion_ms2", "vx_ms", "omega_rl_rads", "omega_rr_rads", "alpha_z_rads2"]
    vals = [float(blk_blind["channels"][c]["pearson_r"] or 0.0) for c in bar_chs]
    y_pos = np.arange(len(bar_chs))
    ax.barh(y_pos, vals, color="#1F77B4", height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bar_chs)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Pearson Correlation R [-]")
    ax.set_title("Blind Validation Correlation Summary")
    for idx_b, val_b in enumerate(vals):
        ax.text(max(val_b - 0.14, 0.02), idx_b, f"{val_b:.3f}", va="center", color="#FFFFFF", fontweight="bold", fontsize=7.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p06 = FIG_DIR / "fig06_unmeasured_latent_channels_fz_alpha_kappa_thermal_rh.png"
    fig.savefig(p06, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 07: Before (v1 + 10s reset) vs. After (44-DOF v2 + LSD + continuous)
    # -----------------------------------------------------------------------
    print("[Block A] Computing Before vs After upgrade metrics & rendering fig07...", flush=True)
    bva, m_cmp = _compute_before_vs_after(blind_tr, sim_before_blind)

    tb_all = blind_tr["t_s"]
    thr_b = blind_tr["throttle"]
    brk_b = blind_tr["brake"]
    vx_r_b = blind_tr["real"]["vx_ms"]
    ay_r_b = blind_tr["real"]["ay_cg_ms2"]
    ofl_r_b = blind_tr["real"]["omega_fl_rads"]

    cond_mid = m_cmp & (thr_b >= 0.45) & (thr_b <= 0.60) & (brk_b < 0.02) & (vx_r_b >= 4.0)
    cond_corn = m_cmp & (np.abs(ay_r_b) >= 9.0) & (brk_b < 0.02)
    cond_lock = m_cmp & (brk_b >= 0.05) & (ofl_r_b >= 20.0) & (sim_before_blind["omega_fl_rads"] < 14.0)
    if np.sum(cond_lock) < 5:
        cond_lock = m_cmp & (brk_b >= 0.05) & (ofl_r_b >= 20.0)
    cond_hiay = m_cmp & (np.abs(ay_r_b) >= 9.5)
    dwx_before = np.abs(np.gradient(sim_before_blind["wx_rads"], 0.01))
    cond_wx = m_cmp & (dwx_before > 12.0)

    fig, axes = plt.subplots(3, 2, figsize=(13.8, 10.2), dpi=300)
    fig.suptitle(
        f"Before (v1 + 10s Reset) vs After (44-DOF v2 + LSD + Continuous) -- Blind Run {BLIND_RUN_ID}",
        fontsize=12.0, fontweight="bold",
    )

    win_specs = [
        (axes[0, 0], cond_mid, 8.0, "ax_cg_ms2", "Longitudinal Accel ax [m/s^2]", "1. Mid-Throttle Traction (0.45 <= thr <= 0.60)"),
        (axes[0, 1], cond_corn, 10.0, "ax_cg_ms2", "Longitudinal Accel ax [m/s^2]", "2. Sustained Cornering Drag (|ay| >= 9 m/s^2, brk=0)"),
        (axes[1, 0], cond_lock, 8.0, "omega_fl_rads", "Front Left Wheel [rad/s]", "3. Heavy Braking omega_FL (False Lockup Audit)"),
        (axes[1, 1], cond_hiay, 12.0, "ay_cg_ms2", "Lateral Accel ay [m/s^2]", "4. High-G Lateral Peak Envelope (|ay| >= 9.5 m/s^2)"),
        (axes[2, 0], cond_wx, 12.0, "wx_rads", "Roll Rate wx [rad/s]", "5. Continuous Roll Rate wx (Zero 10s Reset Spikes)"),
    ]
    for ax, cnd, width_s, ch_key, ylab, ttl in win_specs:
        w0, w1 = _pick_condition_window(tb_all, cnd, width_s=width_s)
        wm = (tb_all >= w0) & (tb_all <= w1)
        t_rel = tb_all[wm] - w0
        ax.plot(t_rel, blind_tr["real"][ch_key][wm], color="#111111", lw=1.45, label="Real Telemetry")
        ax.plot(t_rel, sim_before_blind[ch_key][wm], color="#E67E22", lw=1.15, ls=":", label="Before (v1 + 10s Reset)")
        ax.plot(t_rel, blind_tr["sim"][ch_key][wm], color="#1F77B4", lw=1.30, ls="--", label="After (44-DOF v2 Cont.)")
        ax.set_xlabel("Window Time [s]")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.legend(loc="upper right")

    ax = axes[2, 1]
    bar_cmp = ["wz_rads", "ay_cg_ms2", "ax_propulsion_ms2", "vx_ms", "omega_fl_rads", "wx_rads"]
    x_bar = np.arange(len(bar_cmp))
    b_rmse = [float(bva["channels"][c]["before_v1"]["rmse"]) for c in bar_cmp]
    a_rmse = [float(bva["channels"][c]["after_44dof_v2"]["rmse"]) for c in bar_cmp]
    # Normalize each bar relative to Before = 1.00 so heterogeneous units compare cleanly on one axis
    a_norm = [a / max(b, 1e-9) for a, b in zip(a_rmse, b_rmse)]
    b_norm = [1.0 for _ in b_rmse]
    ax.bar(x_bar - 0.18, b_norm, width=0.34, color="#E67E22", label="Before v1 (Normalized = 1.0)")
    ax.bar(x_bar + 0.18, a_norm, width=0.34, color="#1F77B4", label="After 44-DOF v2 (Ratio vs Before)")
    ax.axhline(1.0, color="#7F8C8D", lw=1.0, ls="--")
    ax.set_xticks(x_bar)
    ax.set_xticklabels(["wz", "ay", "ax_prop", "vx", "omega_FL", "wx"])
    ax.set_ylim(0.0, 1.35)
    ax.set_ylabel("Blind RMSE / Before RMSE [-]")
    ax.set_title("6. Blind Validation Relative RMSE (< 1.0 = Improved)")
    for idx_r, (vn, vr) in enumerate(zip(a_norm, a_rmse)):
        ax.text(idx_r + 0.18, vn + 0.03, f"{vr:.2f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p07 = FIG_DIR / "fig07_before_vs_after_44dof_physics_upgrade.png"
    fig.savefig(p07, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    report = {
        "schema_version": "ter26_all_telemetry_signals_v3_44dof_upgraded",
        "model": "DifferentiableVehicle14Dof (44 states: 32 chassis/carcass + 8 tire thermo + 4 Dahl damper hysteresis + smooth RWD LSD + continuous replay)",
        "calibration_file": str(PHI_V2_JSON.relative_to(REPO_ROOT)),
        "data_source": "data/telemetry_ter26_corrected/ter26_corrected_all.parquet",
        "hygiene_summary": {
            "total_rows_200hz": int(len(df)),
            "all_sanity_gates_passed": bool(hygiene["sanity_gates"]["all_gates_passed"]),
            "ir_frames_found": int(phi_rep_v1["observability"]["ir_frames_found"]),
            "steering_saturation_mask_deg": float(phi_rep_v2["steering_saturation_mask_deg"]),
        },
        "iso8608_road_excitation": {
            "road_class": road_class_a.road_class,
            "gd_n0_m3": float(road_class_a.gd_n0),
            "seed": road_class_a.seed,
            "theoretical_rms_mm": round(float(road_class_a.theoretical_rms_m() * 1000.0), 4),
            "re_scale_f": round(float(re_scale_f), 6),
            "re_scale_r": round(float(re_scale_r), 6),
        },
        "channel_inventory_count": len(inventory),
        "channel_inventory": inventory,
        "blind_validation_run_id": BLIND_RUN_ID,
        "before_vs_after_44dof_upgrade": bva,
        "splits": {
            "calib": {"channels": blk_calib["channels"], "maneuver_regimes": blk_calib["maneuver_regimes"]},
            "blind_val": {"channels": blk_blind["channels"], "maneuver_regimes": blk_blind["maneuver_regimes"]},
            "all_track": {"channels": blk_all["channels"], "maneuver_regimes": blk_all["maneuver_regimes"]},
        },
        "latent_channels_blind_summary": {
            k: {
                "min": round(float(np.min(blind_tr["sim"][k][m_b])), 4),
                "max": round(float(np.max(blind_tr["sim"][k][m_b])), 4),
                "mean": round(float(np.mean(blind_tr["sim"][k][m_b])), 4),
            }
            for k in (
                "fz_fl", "fz_fr", "fz_rl", "fz_rr", "alpha_fl_deg", "alpha_rl_deg",
                "t_flash_rl", "t_bulk_rl", "rh_f_mm", "rh_r_mm",
            )
        },
        "figures": [
            str(p.relative_to(REPO_ROOT))
            for p in (p01, p02, p03, p04, p05, p06, p07)
        ],
        "wall_time_s": round(time.perf_counter() - t_start, 2),
    }

    rep_path = OUT_DIR / "ALL_TELEMETRY_SIGNALS_REPORT.json"
    rep_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Block A] Done in {report['wall_time_s']} s -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

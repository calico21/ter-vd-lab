#!/usr/bin/env python3
"""
Multi-Fidelity Vehicle Dynamics Benchmark (Tier 1 -> Tier 5) vs. Real TeR26 Telemetry.

Evaluates all 5 unified tiers from vd_correlation_lab/models/vehicle_hierarchy/
using identical physical parameters (phi_calibrated_44dof_v2.json), continuous
rollout protocol (horizon_reset_s=0.0, standstill_vx_ms=1.0, tau_vx=1.5 s),
and fixed evaluation masks across:
  - Calibration split (20261003T172622.377Z, 20261004T093600.310Z)
  - Held-out Blind Validation run (20261004T095356.855Z)

Outputs:
  - vd_correlation_lab/results/08_model_complexity_comparison/MODEL_COMPLEXITY_COMPARISON_REPORT.json
  - 5x 300 DPI #FFFFFF pure-ASCII superimposed figures in figures/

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
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.vehicle_hierarchy import (  # noqa: E402
    TIER_ORDER,
    VehicleHierarchyParams,
    build_vehicle_model,
    list_vehicle_tiers,
)

RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"
OUT_DIR = RESULTS_DIR / "08_model_complexity_comparison"
FIG_DIR = OUT_DIR / "figures"
PARQUET_PATH = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"

CALIB_RUN_IDS = ("20261003T172622.377Z", "20261004T093600.310Z")
BLIND_RUN_ID = "20261004T095356.855Z"
TRACK_RUN_IDS = CALIB_RUN_IDS + (BLIND_RUN_ID,)

TIER_COLORS: Dict[str, str] = {
    "tier1": "#7F8C8D",
    "tier2": "#E67E22",
    "tier3": "#2CA02C",
    "tier4": "#9B59B6",
    "tier5": "#1F77B4",
}
TIER_SHORT: Dict[str, str] = {
    "tier1": "Tier 1 (3-DOF Lin)",
    "tier2": "Tier 2 (5-DOF NL-Bic)",
    "tier3": "Tier 3 (7-DOF 4W+LSD)",
    "tier4": "Tier 4 (14-DOF LinSusp)",
    "tier5": "Tier 5 (44-State Twin)",
}
TIER_LS: Dict[str, str] = {
    "tier1": ":",
    "tier2": "-.",
    "tier3": "--",
    "tier4": (0, (3, 1, 1, 1)),
    "tier5": "-",
}

EVAL_CHANNELS = ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms", "omega_rl_rads", "wx_rads")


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
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
    })


def _channel_metrics(real: np.ndarray, sim: np.ndarray) -> Dict[str, Any]:
    finite = np.isfinite(real) & np.isfinite(sim)
    r_v = real[finite]
    s_v = sim[finite]
    n = int(len(r_v))
    if n < 20:
        return {
            "n": n, "pearson_r": None, "r2": None, "rmse": None,
            "mae": None, "p95_abs_err": None, "peak_capture_ratio": None,
        }
    err = s_v - r_v
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(abs_err))
    p95 = float(np.percentile(abs_err, 95.0))
    sr, ss = float(np.std(r_v)), float(np.std(s_v))
    pr = float(np.corrcoef(r_v, s_v)[0, 1]) if (sr > 1e-8 and ss > 1e-8) else 0.0
    ss_tot = float(np.sum((r_v - np.mean(r_v)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / max(ss_tot, 1e-12))

    # Peak capture ratio on top 5% magnitude real samples
    abs_r = np.abs(r_v)
    thr95 = float(np.percentile(abs_r, 95.0))
    top_mask = abs_r >= max(thr95, 1e-6)
    peak_ratio = float(np.mean(np.abs(s_v[top_mask])) / max(float(np.mean(abs_r[top_mask])), 1e-6))
    return {
        "n": n,
        "pearson_r": round(pr, 5),
        "r2": round(r2, 5),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "p95_abs_err": round(p95, 5),
        "peak_capture_ratio": round(peak_ratio, 4),
    }


def _pick_window_by_score(
    t_s: np.ndarray, score: np.ndarray, width_s: float
) -> Tuple[int, int]:
    dt = float(np.median(np.diff(t_s)))
    w_len = max(int(round(width_s / max(dt, 1e-4))), 50)
    w_len = min(w_len, len(t_s) - 1)
    kernel = np.ones(w_len, dtype=np.float64)
    conv = np.convolve(np.where(np.isfinite(score), score, 0.0), kernel, mode="valid")
    idx0 = int(np.argmax(conv))
    return idx0, min(idx0 + w_len, len(t_s))


def _gg_hull_xy(ax_arr: np.ndarray, ay_arr: np.ndarray, n_angles: int = 36, q: float = 98.5) -> Tuple[np.ndarray, np.ndarray]:
    """Extract clean angular envelope in (ay/g, ax/g) polar bins."""
    gx = ax_arr / 9.81
    gy = ay_arr / 9.81
    ang = np.arctan2(gx, gy)
    rad = np.hypot(gx, gy)
    edges = np.linspace(-math.pi, math.pi, n_angles + 1)
    xs, ys = [], []
    for k in range(n_angles):
        m = (ang >= edges[k]) & (ang < edges[k + 1])
        if np.sum(m) < 12:
            continue
        r_q = float(np.percentile(rad[m], q))
        th = 0.5 * (edges[k] + edges[k + 1])
        ys.append(r_q * math.cos(th))
        xs.append(r_q * math.sin(th))
    if xs:
        xs.append(xs[0])
        ys.append(ys[0])
    return np.asarray(ys), np.asarray(xs)  # (ay_g, ax_g)


def _understeer_curve_bins(
    ay_arr: np.ndarray, delta_deg_arr: np.ndarray, mask_ss: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Bin mean |delta_wheel_deg| across |ay|/g bins in steady cornering."""
    ay_g = np.abs(ay_arr[mask_ss]) / 9.81
    d_abs = np.abs(delta_deg_arr[mask_ss])
    bins = np.arange(0.10, 1.55, 0.12)
    c_g, c_d = [], []
    for j in range(len(bins) - 1):
        m = (ay_g >= bins[j]) & (ay_g < bins[j + 1])
        if np.sum(m) >= 25:
            c_g.append(float(0.5 * (bins[j] + bins[j + 1])))
            c_d.append(float(np.median(d_abs[m])))
    return np.asarray(c_g), np.asarray(c_d)


def main() -> int:
    t0 = time.perf_counter()
    _setup_white_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    tiers_meta = list_vehicle_tiers()
    df = pd.read_parquet(PARQUET_PATH)

    runs_df: Dict[str, pd.DataFrame] = {}
    for rid in TRACK_RUN_IDS:
        runs_df[rid] = df[df["run_id"] == rid].iloc[::2].reset_index(drop=True)  # 100 Hz (dt = 0.01 s)

    # Simulate all 5 tiers continuously across all calib + blind runs
    sim_results: Dict[str, Dict[str, Dict[str, Any]]] = {t: {} for t in TIER_ORDER}
    pareto_stats: Dict[str, Dict[str, float]] = {}

    for tkey in TIER_ORDER:
        model = build_vehicle_model(tkey, params=vp, dt=0.01, rk4_substeps=2)
        tot_cpu_s = 0.0
        tot_sim_s = 0.0
        blind_ms_per_s = 0.0
        for rid in TRACK_RUN_IDS:
            g = runs_df[rid]
            print(f"[{tkey}] Simulating {rid} ({len(g)} steps @ 100 Hz)...", flush=True)
            sim = model.simulate_telemetry_window(
                g, horizon_reset_s=0.0, standstill_vx_ms=1.0, vx_observer_tau_s=1.5, t_tire_c=20.0
            )
            sim_results[tkey][rid] = sim
            tot_cpu_s += float(sim["cpu_time_s"])
            tot_sim_s += float(sim["sim_time_s"])
            if rid == BLIND_RUN_ID:
                blind_ms_per_s = float(sim["cpu_ms_per_sim_s"])
        pareto_stats[tkey] = {
            "n_states": int(model.metadata.n_states),
            "blind_cpu_ms_per_sim_s": round(blind_ms_per_s, 3),
            "overall_cpu_ms_per_sim_s": round((tot_cpu_s * 1000.0) / max(tot_sim_s, 1e-6), 3),
            "realtime_factor_x": round(1000.0 / max(blind_ms_per_s, 1e-6), 2),
        }

    # Build fixed split masks so all 5 tiers are evaluated on the EXACT same real samples
    real_data: Dict[str, Dict[str, np.ndarray]] = {}
    eval_masks: Dict[str, np.ndarray] = {}
    for rid in TRACK_RUN_IDS:
        g = runs_df[rid]
        eval_masks[rid] = (
            g["is_active"].to_numpy(dtype=bool)
            & g["valid_for_sysid"].to_numpy(dtype=bool)
            & (g["vx_ref_ms"].to_numpy(dtype=np.float64) >= 3.0)
        )
        real_data[rid] = {
            "t_s": g["t_s"].to_numpy(dtype=np.float64),
            "wz_rads": g["wz_rads"].to_numpy(dtype=np.float64),
            "ay_cg_ms2": g["ay_cg_ms2"].to_numpy(dtype=np.float64),
            "ax_cg_ms2": g["ax_cg_ms2"].to_numpy(dtype=np.float64),
            "vx_ms": g["vx_ref_ms"].to_numpy(dtype=np.float64),
            "omega_rl_rads": g["omega_rl_rads"].to_numpy(dtype=np.float64),
            "wx_rads": g["wx_rads"].to_numpy(dtype=np.float64),
            "alpha_z_rads2": g["alpha_z_rads2"].to_numpy(dtype=np.float64),
            "delta_wheel_deg": g["delta_wheel_deg"].to_numpy(dtype=np.float64),
            "steer_deg": g["steer_deg"].to_numpy(dtype=np.float64),
            "throttle": g["throttle"].to_numpy(dtype=np.float64),
            "brake": g["brake"].to_numpy(dtype=np.float64),
        }

    def _concat_pool(rids: Tuple[str, ...]) -> Dict[str, Any]:
        pool_r: Dict[str, List[np.ndarray]] = {ch: [] for ch in EVAL_CHANNELS}
        pool_s: Dict[str, Dict[str, List[np.ndarray]]] = {t: {ch: [] for ch in EVAL_CHANNELS} for t in TIER_ORDER}
        extra_keys = ("alpha_z_rads2", "delta_wheel_deg", "steer_deg", "throttle", "brake")
        pool_e: Dict[str, List[np.ndarray]] = {k: [] for k in extra_keys}
        for rid in rids:
            m = eval_masks[rid]
            for ch in EVAL_CHANNELS:
                pool_r[ch].append(real_data[rid][ch][m])
                for tkey in TIER_ORDER:
                    pool_s[tkey][ch].append(sim_results[tkey][rid][ch][m])
            for k in extra_keys:
                pool_e[k].append(real_data[rid][k][m])
        return {
            "real": {k: np.concatenate(v) for k, v in pool_r.items()},
            "sim": {t: {ch: np.concatenate(v) for ch, v in pool_s[t].items()} for t in TIER_ORDER},
            "extra": {k: np.concatenate(v) for k, v in pool_e.items()},
        }

    pools = {
        "blind_val": _concat_pool((BLIND_RUN_ID,)),
        "calib": _concat_pool(CALIB_RUN_IDS),
        "all_track": _concat_pool(TRACK_RUN_IDS),
    }

    # Global per-split, per-tier, per-channel metrics
    split_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sp_name, pdata in pools.items():
        split_metrics[sp_name] = {}
        for tkey in TIER_ORDER:
            split_metrics[sp_name][tkey] = {
                ch: _channel_metrics(pdata["real"][ch], pdata["sim"][tkey][ch])
                for ch in EVAL_CHANNELS
            }

    # Regime breakdown on held-out blind validation
    br = pools["blind_val"]["real"]
    be = pools["blind_val"]["extra"]
    nonsat = np.abs(be["steer_deg"]) < 20.5
    regimes: Dict[str, np.ndarray] = {
        "linear_mild": nonsat & (np.abs(br["ay_cg_ms2"]) < 0.5 * 9.81) & (np.abs(br["ax_cg_ms2"]) < 0.3 * 9.81),
        "limit_cornering": nonsat & (np.abs(br["ay_cg_ms2"]) >= 0.95 * 9.81),
        "transient_slalom": nonsat & (np.abs(be["alpha_z_rads2"]) > 1.5),
        "braking_and_lsd_traction": (br["ax_cg_ms2"] < -0.5 * 9.81) | (br["ax_cg_ms2"] > 0.35 * 9.81),
        "heavy_braking": br["ax_cg_ms2"] < -0.5 * 9.81,
        "lsd_traction": br["ax_cg_ms2"] > 0.35 * 9.81,
    }
    regime_channels = ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "omega_rl_rads")
    regime_metrics: Dict[str, Dict[str, Any]] = {}
    for rname, rmask in regimes.items():
        regime_metrics[rname] = {"n_samples": int(np.sum(rmask)), "tiers": {}}
        for tkey in TIER_ORDER:
            regime_metrics[rname]["tiers"][tkey] = {
                ch: _channel_metrics(br[ch][rmask], pools["blind_val"]["sim"][tkey][ch][rmask])
                for ch in regime_channels
            }

    # Composite blind normalized RMSE score vs Tier 1 = 1.00 for Pareto summary
    t1_wz = max(float(split_metrics["blind_val"]["tier1"]["wz_rads"]["rmse"]), 1e-6)
    t1_ay = max(float(split_metrics["blind_val"]["tier1"]["ay_cg_ms2"]["rmse"]), 1e-6)
    t1_ax = max(float(split_metrics["blind_val"]["tier1"]["ax_cg_ms2"]["rmse"]), 1e-6)
    t1_om = max(float(split_metrics["blind_val"]["tier1"]["omega_rl_rads"]["rmse"]), 1e-6)
    for tkey in TIER_ORDER:
        bm = split_metrics["blind_val"][tkey]
        comp = 0.25 * (
            bm["wz_rads"]["rmse"] / t1_wz
            + bm["ay_cg_ms2"]["rmse"] / t1_ay
            + bm["ax_cg_ms2"]["rmse"] / t1_ax
            + bm["omega_rl_rads"]["rmse"] / t1_om
        )
        pareto_stats[tkey]["composite_blind_rmse_rel_tier1"] = round(float(comp), 4)
        pareto_stats[tkey]["blind_wz_rmse"] = bm["wz_rads"]["rmse"]
        pareto_stats[tkey]["blind_ay_rmse"] = bm["ay_cg_ms2"]["rmse"]

    # Marginal step-up improvements
    tier_step_deltas: Dict[str, Dict[str, float]] = {}
    for idx in range(1, len(TIER_ORDER)):
        tp, tc = TIER_ORDER[idx - 1], TIER_ORDER[idx]
        bp = split_metrics["blind_val"][tp]
        bc = split_metrics["blind_val"][tc]
        tier_step_deltas[f"{tp}_to_{tc}"] = {
            f"{ch}_rmse_delta_pct": round((bc[ch]["rmse"] - bp[ch]["rmse"]) / max(bp[ch]["rmse"], 1e-6) * 100.0, 2)
            for ch in ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "omega_rl_rads")
        }

    # ------------------------------------------------------------------
    # Figures (5 x 300 DPI, #FFFFFF white background, 100% ASCII)
    # ------------------------------------------------------------------
    rb = real_data[BLIND_RUN_ID]
    tb = rb["t_s"]
    mb = eval_masks[BLIND_RUN_ID]

    # Fig 01: 25 s continuous overlay of Real + all 5 Tiers
    score_ov = np.where(mb, np.abs(rb["ay_cg_ms2"]) + 2.0 * np.abs(rb["ax_cg_ms2"]) + 2.0 * np.abs(rb["wz_rads"]), 0.0)
    i0_f1, i1_f1 = _pick_window_by_score(tb, score_ov, width_s=24.0)
    sl1 = slice(i0_f1, i1_f1)
    t_ov = tb[sl1] - tb[i0_f1]

    fig, axes = plt.subplots(5, 1, figsize=(13.6, 11.2), dpi=300, sharex=True)
    fig.suptitle(
        f"Held-Out Blind Validation ({BLIND_RUN_ID}): Real TeR26 vs. Tier 1..Tier 5 Overlay",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    ch_labels = [
        ("wz_rads", "Yaw Rate wz [rad/s]"),
        ("ay_cg_ms2", "Lateral Accel ay [m/s^2]"),
        ("ax_cg_ms2", "Longitudinal ax [m/s^2]"),
        ("vx_ms", "Speed vx [m/s]"),
        ("omega_rl_rads", "Rear Wheel omega_RL [rad/s]"),
    ]
    for r_i, (ch, ylab) in enumerate(ch_labels):
        ax = axes[r_i]
        ax.plot(t_ov, rb[ch][sl1], color="#111111", lw=1.7, label="Real TeR26" if r_i == 0 else None, zorder=6)
        for tkey in TIER_ORDER:
            lw = 1.45 if tkey in ("tier3", "tier5") else 1.1
            ax.plot(
                t_ov, sim_results[tkey][BLIND_RUN_ID][ch][sl1],
                color=TIER_COLORS[tkey], ls=TIER_LS[tkey], lw=lw,
                label=TIER_SHORT[tkey] if r_i == 0 else None, alpha=0.92,
                zorder=5 if tkey == "tier5" else 3,
            )
        ax.set_ylabel(ylab)
    axes[-1].set_xlabel("Blind Validation Window Elapsed Time [s]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.960), ncol=6, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.932])
    p01 = FIG_DIR / "fig01_blind_validation_all_5_tiers_time_overlay.png"
    fig.savefig(p01, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 02: Zoomed Maneuvers (Linear Mild < 0.5 g vs Limit Cornering > 1.1 g vs Heavy Braking < -0.7 g)
    m_lin = mb & (np.abs(rb["ay_cg_ms2"]) < 4.9) & (np.abs(rb["ay_cg_ms2"]) > 1.8) & (np.abs(rb["ax_cg_ms2"]) < 2.5)
    m_lim = mb & (np.abs(rb["ay_cg_ms2"]) > 10.8) & (np.abs(rb["steer_deg"]) < 20.5)
    m_brk = mb & (rb["ax_cg_ms2"] < -6.5)
    w_lin = _pick_window_by_score(tb, m_lin.astype(np.float64), width_s=6.0)
    w_lim = _pick_window_by_score(tb, np.where(m_lim, np.abs(rb["ay_cg_ms2"]), 0.0), width_s=6.0)
    w_brk = _pick_window_by_score(tb, np.where(m_brk, -rb["ax_cg_ms2"], 0.0), width_s=5.0)

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), dpi=300)
    fig.suptitle(
        "Zoomed Blind Maneuver Comparison: Linear Corner vs. Limit Cornering (>1.1 g) vs. Heavy Braking",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    cols = [
        ("Mild Linear Corner (< 0.5 g)", w_lin, "ay_cg_ms2", "wz_rads", "ay [m/s^2]", "wz [rad/s]"),
        ("Limit Cornering (> 1.1 g)", w_lim, "ay_cg_ms2", "wz_rads", "ay [m/s^2]", "wz [rad/s]"),
        ("Heavy Braking (< -0.7 g) & Slip", w_brk, "ax_cg_ms2", "omega_rl_rads", "ax [m/s^2]", "omega_RL [rad/s]"),
    ]
    for c_i, (ctitle, (i0w, i1w), ch_top, ch_bot, y_top, y_bot) in enumerate(cols):
        slw = slice(i0w, i1w)
        tw = tb[slw] - tb[i0w]
        for r_i, (ch, yl) in enumerate(((ch_top, y_top), (ch_bot, y_bot))):
            ax = axes[r_i, c_i]
            ax.plot(tw, rb[ch][slw], color="#111111", lw=1.7, label="Real TeR26" if (c_i == 0 and r_i == 0) else None, zorder=6)
            for tkey in TIER_ORDER:
                lw = 1.5 if tkey in ("tier3", "tier5") else 1.15
                ax.plot(
                    tw, sim_results[tkey][BLIND_RUN_ID][ch][slw],
                    color=TIER_COLORS[tkey], ls=TIER_LS[tkey], lw=lw,
                    label=TIER_SHORT[tkey] if (c_i == 0 and r_i == 0) else None,
                    alpha=0.92,
                )
            if r_i == 0:
                ax.set_title(ctitle)
            else:
                ax.set_xlabel("Maneuver Time [s]")
            ax.set_ylabel(yl)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    p02 = FIG_DIR / "fig02_zoomed_maneuvers_linear_vs_limit_cornering_vs_braking.png"
    fig.savefig(p02, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 03: Correlation R and RMSE Progression by Operating Regime
    reg_plot = [
        ("linear_mild", "Linear Mild (<0.5g)"),
        ("limit_cornering", "Limit Corner (>=0.95g)"),
        ("transient_slalom", "Transient Slalom"),
        ("braking_and_lsd_traction", "Braking & LSD Traction"),
    ]
    reg_cols_map = {
        "linear_mild": "#1F77B4",
        "limit_cornering": "#C0392B",
        "transient_slalom": "#2CA02C",
        "braking_and_lsd_traction": "#E67E22",
    }
    x_idx = np.arange(len(TIER_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=300)
    fig.suptitle(
        "Accuracy Progression from Tier 1 to Tier 5 Across Operating Regimes (Held-Out Blind Run)",
        fontsize=11.3, fontweight="bold",
    )
    ax = axes[0]
    for rkey, rlab in reg_plot:
        ch = "ax_cg_ms2" if "braking" in rkey else "ay_cg_ms2"
        vals = [float(regime_metrics[rkey]["tiers"][t][ch]["rmse"]) for t in TIER_ORDER]
        ax.plot(x_idx, vals, marker="o", lw=1.8, color=reg_cols_map[rkey], label=f"{rlab} ({ch.split('_')[0]} RMSE)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"T{i+1}" for i in range(5)])
    ax.set_ylabel("Blind RMSE [m/s^2]")
    ax.set_title("Acceleration RMSE Progression by Dynamic Regime")
    ax.legend(loc="upper right")

    ax = axes[1]
    for rkey, rlab in reg_plot:
        ch = "ax_cg_ms2" if "braking" in rkey else "wz_rads"
        vals = [float(regime_metrics[rkey]["tiers"][t][ch]["pearson_r"]) for t in TIER_ORDER]
        ax.plot(x_idx, vals, marker="s", lw=1.8, color=reg_cols_map[rkey], label=f"{rlab} ({ch.split('_')[0]} R)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"T{i+1}" for i in range(5)])
    ax.set_ylabel("Pearson Correlation R [-]")
    ax.set_title("Yaw Rate & Longitudinal Pearson R by Regime")
    ax.set_ylim(0.55, 1.01)
    ax.legend(loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p03 = FIG_DIR / "fig03_correlation_and_rmse_progression_by_regime.png"
    fig.savefig(p03, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 04: G-G Envelope & Understeer Curve (Tier 1..5 vs Real)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    fig.suptitle(
        "Friction Envelope (G-G P98.5) & Understeer Characteristic (Blind Validation)",
        fontsize=11.3, fontweight="bold",
    )
    ax = axes[0]
    ax.scatter(br["ay_cg_ms2"] / 9.81, br["ax_cg_ms2"] / 9.81, s=2.0, c="#CBD5E1", alpha=0.35, label="Real Samples")
    ry_env, rx_env = _gg_hull_xy(br["ax_cg_ms2"], br["ay_cg_ms2"])
    ax.plot(ry_env, rx_env, color="#111111", lw=2.0, label="Real TeR26 Hull")
    for tkey in TIER_ORDER:
        sy_e, sx_e = _gg_hull_xy(pools["blind_val"]["sim"][tkey]["ax_cg_ms2"], pools["blind_val"]["sim"][tkey]["ay_cg_ms2"])
        ax.plot(sy_e, sx_e, color=TIER_COLORS[tkey], ls=TIER_LS[tkey], lw=1.5, label=TIER_SHORT[tkey])
    ax.set_xlabel("Lateral Acceleration ay [g]")
    ax.set_ylabel("Longitudinal Acceleration ax [g]")
    ax.set_title("G-G Capability Envelope (No-Saturation Tier 1 vs Saturated Tiers)")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.6, 1.1)
    ax.legend(loc="upper right", fontsize=6.9)

    ax = axes[1]
    ss_mask = (
        mb
        & (np.abs(rb["steer_deg"]) < 20.5)
        & (rb["vx_ms"] >= 8.0)
        & (np.abs(rb["alpha_z_rads2"]) < 1.0)
    )
    bg_r, bd_r = _understeer_curve_bins(rb["ay_cg_ms2"], rb["delta_wheel_deg"], ss_mask)
    ax.plot(bg_r, bd_r, color="#111111", lw=2.2, marker="o", ms=4.5, label="Real TeR26")
    for tkey in TIER_ORDER:
        # Compare simulated |ay|/g achieved for the same driver wheel steer bins
        _, bd_s = _understeer_curve_bins(sim_results[tkey][BLIND_RUN_ID]["ay_cg_ms2"], rb["delta_wheel_deg"], ss_mask)
        bg_s, bd_s = _understeer_curve_bins(sim_results[tkey][BLIND_RUN_ID]["ay_cg_ms2"], rb["delta_wheel_deg"], ss_mask)
        ax.plot(bg_s, bd_s, color=TIER_COLORS[tkey], ls=TIER_LS[tkey], lw=1.5, marker=".", ms=5.0, label=TIER_SHORT[tkey])
    ax.set_xlabel("Lateral Acceleration |ay| [g]")
    ax.set_ylabel("Median Wheel Steer Angle |delta| [deg]")
    ax.set_title("Quasi-Steady Understeer Gradient Curve (vx >= 8 m/s)")
    ax.set_xlim(0.05, 1.65)
    ax.legend(loc="upper left", fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p04 = FIG_DIR / "fig04_gg_envelope_and_understeer_curve_tier1_to_tier5.png"
    fig.savefig(p04, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 05: Pareto Frontier (Accuracy vs Compute Cost) & PSD (0..20 Hz)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    fig.suptitle(
        "Complexity Tradeoff: Pareto Frontier (Accuracy vs. CPU Cost) & 0-20 Hz Frequency Spectrum",
        fontsize=11.3, fontweight="bold",
    )
    ax = axes[0]
    costs = [pareto_stats[t]["blind_cpu_ms_per_sim_s"] for t in TIER_ORDER]
    errs = [pareto_stats[t]["composite_blind_rmse_rel_tier1"] for t in TIER_ORDER]
    ax.plot(costs, errs, color="#95A5A6", lw=1.1, ls="--", zorder=1)
    offsets = {
        "tier1": (12, -4),
        "tier2": (12, 4),
        "tier3": (10, 12),
        "tier4": (-24, -28),
        "tier5": (-45, 16),
    }
    for tkey in TIER_ORDER:
        ps = pareto_stats[tkey]
        ax.scatter(
            [ps["blind_cpu_ms_per_sim_s"]],
            [ps["composite_blind_rmse_rel_tier1"]],
            s=110, color=TIER_COLORS[tkey], edgecolor="#111111", lw=0.8, zorder=4,
            label=f"{TIER_SHORT[tkey]} ({ps['n_states']} st)",
        )
        dx_p, dy_p = offsets[tkey]
        ax.annotate(
            f"{tkey.upper()} ({ps['n_states']}st)\n{ps['blind_cpu_ms_per_sim_s']:.1f} ms/s",
            xy=(ps["blind_cpu_ms_per_sim_s"], ps["composite_blind_rmse_rel_tier1"]),
            xytext=(dx_p, dy_p), textcoords="offset points",
            fontsize=7.3, fontweight="bold",
        )
    ax.axvline(1000.0, color="#C0392B", lw=1.1, ls=":", label="1.0x Real-Time Ceiling (1000 ms/s)")
    ax.set_xscale("log")
    ax.set_xlabel("CPU Simulation Cost [ms per simulated second, log scale]")
    ax.set_ylabel("Composite Normalized Blind RMSE (Tier 1 = 1.00)")
    ax.set_title("Pareto Frontier: Physics Fidelity vs. Compute Cost")
    ax.set_xlim(2.5, 2200.0)
    ax.set_ylim(0.50, 1.08)
    ax.legend(loc="upper right", fontsize=7.0)

    ax = axes[1]
    fs = 100.0
    r_ay_act = br["ay_cg_ms2"]
    freqs, psd_r = signal.welch(r_ay_act, fs=fs, nperseg=min(1024, len(r_ay_act)))
    m_f = freqs <= 20.0
    ax.plot(freqs[m_f], 10.0 * np.log10(np.maximum(psd_r[m_f], 1e-10)), color="#111111", lw=1.8, label="Real TeR26 ay")
    for tkey in TIER_ORDER:
        _, psd_s = signal.welch(pools["blind_val"]["sim"][tkey]["ay_cg_ms2"], fs=fs, nperseg=min(1024, len(r_ay_act)))
        ax.plot(
            freqs[m_f], 10.0 * np.log10(np.maximum(psd_s[m_f], 1e-10)),
            color=TIER_COLORS[tkey], ls=TIER_LS[tkey], lw=1.35, label=TIER_SHORT[tkey],
        )
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Lateral Accel ay PSD [dB (m/s^2)^2/Hz]")
    ax.set_title("0-20 Hz Frequency Response Comparison (Blind Run)")
    ax.set_xlim(0.0, 20.0)
    ax.legend(loc="upper right", fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p05 = FIG_DIR / "fig05_pareto_frontier_accuracy_vs_compute_cost_and_psd.png"
    fig.savefig(p05, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    report: Dict[str, Any] = {
        "schema_version": "ter26_model_complexity_comparison_v1",
        "protocol": {
            "dt_s": 0.01,
            "horizon_reset_s": 0.0,
            "standstill_vx_ms": 1.0,
            "vx_observer_tau_s": 1.5,
            "t_tire_c": 20.0,
            "calib_runs": list(CALIB_RUN_IDS),
            "blind_run": BLIND_RUN_ID,
            "c_alpha_f_axle_nrad": round(vp.c_alpha_f_axle, 2),
            "c_alpha_r_axle_nrad": round(vp.c_alpha_r_axle, 2),
            "lltd_front": round(vp.lltd_front, 4),
        },
        "tiers_metadata": tiers_meta,
        "splits": split_metrics,
        "blind_regimes": regime_metrics,
        "pareto_frontier": pareto_stats,
        "marginal_step_deltas_blind": tier_step_deltas,
        "figures": [
            str(p.relative_to(REPO_ROOT))
            for p in (p01, p02, p03, p04, p05)
        ],
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    rep_path = OUT_DIR / "MODEL_COMPLEXITY_COMPARISON_REPORT.json"
    rep_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[ModelHierarchy] Done in {report['wall_time_s']} s -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

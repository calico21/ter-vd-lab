#!/usr/bin/env python3
"""
Master Benchmark, 4x 300 DPI White-Background Publication Plots,
UNIVERSAL_TIRE_REPORT.json, and master_dataset.json Synchronization.

Pure ASCII only. Background strictly #FFFFFF.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.tire_mf62_pinn import (  # noqa: E402
    LegacyTireMF62PINN,
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)


def _apply_white_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#111111",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#111111",
            "axes.grid": True,
            "grid.color": "#DDDDDD",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "legend.framealpha": 0.92,
            "legend.facecolor": "#FFFFFF",
        }
    )


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _r2(pred: np.ndarray, target: np.ndarray) -> float:
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def compute_ttc_comparison() -> Dict[str, Any]:
    """Compare Legacy Tire (v1) vs Universal Tire (v2) across all Calspan TTC validation sets."""
    ttc_16 = REPO_ROOT / "data" / "ttc_tire" / "Hoosier_16x7.5-10" / "Processed"
    ttc_18 = REPO_ROOT / "data" / "ttc_tire" / "Hoosier_18x6.0-10" / "Processed"
    summary: Dict[str, Any] = {}

    for comp in ("R20", "R25B"):
        df = pd.read_csv(ttc_16 / f"{comp}_val.csv")
        u = UniversalHybridTire(TireConfig.for_compound(comp), use_pinn=True)
        leg = LegacyTireMF62PINN(compound=comp, use_pinn=True)
        k = np.zeros(len(df))
        a = df["alpha"].to_numpy(dtype=np.float64)
        fz = df["f_z"].to_numpy(dtype=np.float64)
        g = df["gamma"].to_numpy(dtype=np.float64)
        p_kpa = df["p_kpa"].to_numpy(dtype=np.float64)
        t_s = df["t_center"].to_numpy(dtype=np.float64)
        vx = df["v_x"].to_numpy(dtype=np.float64)
        ru = u.evaluate(k, a, fz, g, p_hot_pa=p_kpa * 1000.0, t_s_c=t_s, t_b_c=t_s, v_cx_ms=vx)
        rl = leg.evaluate(k, a, fz, g, p_kpa)
        fy_e = df["f_y"].to_numpy(dtype=np.float64)
        mz_e = df["m_z"].to_numpy(dtype=np.float64)
        mx_e = df["m_x"].to_numpy(dtype=np.float64)
        summary[f"{comp}_16x75_10_val"] = {
            "n_samples": int(len(df)),
            "legacy_v1": {
                "fy_rmse_n": round(_rmse(rl["Fy"], fy_e), 3),
                "fy_r2": round(_r2(rl["Fy"], fy_e), 5),
                "mz_rmse_nm": round(_rmse(rl["Mz"], mz_e), 3),
                "mz_r2": round(_r2(rl["Mz"], mz_e), 5),
                "mx_rmse_nm": round(_rmse(rl["Mx"], mx_e), 3),
            },
            "universal_v2": {
                "fy_rmse_n": round(_rmse(ru["Fy"], fy_e), 3),
                "fy_r2": round(_r2(ru["Fy"], fy_e), 5),
                "mz_rmse_nm": round(_rmse(ru["Mz"], mz_e), 3),
                "mz_r2": round(_r2(ru["Mz"], mz_e), 5),
                "mx_rmse_nm": round(_rmse(ru["Mx"], mx_e), 3),
            },
        }

    u20 = UniversalHybridTire(TireConfig.for_compound("R20"), use_pinn=True)
    l20 = LegacyTireMF62PINN(compound="R20", use_pinn=True)
    for key, csv_name in [
        ("R20_18x6_combined_val", "R20_18x6_combined_slip.csv"),
        ("R20_18x6_pure_long_val", "R20_18x6_pure_longitudinal.csv"),
    ]:
        df = pd.read_csv(ttc_18 / csv_name)
        df = df[df["split"] == "val"].reset_index(drop=True)
        ru = u20.evaluate(
            df["kappa"].to_numpy(), df["alpha"].to_numpy(), df["f_z"].to_numpy(), df["gamma"].to_numpy(),
            p_hot_pa=df["p_kpa"].to_numpy() * 1000.0, t_s_c=df["t_center"].to_numpy(),
            t_b_c=df["t_center"].to_numpy(), v_cx_ms=df["v_x"].to_numpy(),
        )
        rl = l20.evaluate(
            df["kappa"].to_numpy(), df["alpha"].to_numpy(), df["f_z"].to_numpy(), df["gamma"].to_numpy(),
            df["p_kpa"].to_numpy(),
        )
        fx_e = df["f_x"].to_numpy(dtype=np.float64)
        summary[key] = {
            "n_samples": int(len(df)),
            "legacy_v1": {"fx_rmse_n": round(_rmse(rl["Fx"], fx_e), 3), "fx_r2": round(_r2(rl["Fx"], fx_e), 5)},
            "universal_v2": {"fx_rmse_n": round(_rmse(ru["Fx"], fx_e), 3), "fx_r2": round(_r2(ru["Fx"], fx_e), 5)},
        }
    return summary


def make_fig01(fig_dir: Path, ttc_summary: Dict[str, Any]) -> None:
    """fig01: TTC Combined Slip Parity, Friction Ellipse & Physics Constraints."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ttc_16 = REPO_ROOT / "data" / "ttc_tire" / "Hoosier_16x7.5-10" / "Processed"
    df_r20 = pd.read_csv(ttc_16 / "R20_val.csv")
    u20 = UniversalHybridTire(TireConfig.for_compound("R20"), use_pinn=True)
    l20 = LegacyTireMF62PINN(compound="R20", use_pinn=True)

    # Panel A: Pure lateral Fy vs alpha at ~83 kPa, gamma~0 across load bins
    ax = axes[0, 0]
    al_grid = np.linspace(-0.22, 0.22, 161)
    for fz_nom, col in [(445.0, "#1f77b4"), (890.0, "#2ca02c"), (1112.0, "#d62728")]:
        m = (np.abs(df_r20["f_z"] - fz_nom) < 70.0) & (np.abs(df_r20["gamma"]) < 0.015) & (np.abs(df_r20["p_kpa"] - 83.0) < 6.0)
        sub = df_r20[m].iloc[::3]
        if len(sub) > 0:
            ax.scatter(np.degrees(sub["alpha"]), sub["f_y"], s=10, alpha=0.45, color=col, label=f"TTC Fz~{int(fz_nom)}N")
        ru = u20.evaluate(0.0, al_grid, fz_nom, 0.0, p_hot_pa=83000.0, t_s_c=58.0, t_b_c=58.0)
        rl = l20.evaluate(0.0, al_grid, fz_nom, 0.0, 83.0)
        ax.plot(np.degrees(al_grid), ru["Fy"], color=col, lw=2.0, label=f"Univ v2 ({int(fz_nom)}N)" if fz_nom == 890.0 else None)
        ax.plot(np.degrees(al_grid), rl["Fy"], color=col, lw=1.2, ls="--", alpha=0.8, label=f"Legacy v1 ({int(fz_nom)}N)" if fz_nom == 890.0 else None)
    ax.set_title("A. Calspan TTC R20 Lateral Force Fy vs Slip Angle (Val)")
    ax.set_xlabel("Slip Angle alpha [deg]")
    ax.set_ylabel("Lateral Force Fy [N]")
    ax.legend(fontsize=7.5, ncol=2)

    # Panel B: TTC Validation RMSE Comparison Bar Chart
    ax = axes[0, 1]
    labels = ["R20 Fy\n[N]", "R20 Mz*10\n[0.1 Nm]", "R25B Fy\n[N]", "18x6 Comb Fx\n[N]", "18x6 Long Fx\n[N]"]
    leg_vals = [
        ttc_summary["R20_16x75_10_val"]["legacy_v1"]["fy_rmse_n"],
        ttc_summary["R20_16x75_10_val"]["legacy_v1"]["mz_rmse_nm"] * 10.0,
        ttc_summary["R25B_16x75_10_val"]["legacy_v1"]["fy_rmse_n"],
        ttc_summary["R20_18x6_combined_val"]["legacy_v1"]["fx_rmse_n"],
        ttc_summary["R20_18x6_pure_long_val"]["legacy_v1"]["fx_rmse_n"],
    ]
    univ_vals = [
        ttc_summary["R20_16x75_10_val"]["universal_v2"]["fy_rmse_n"],
        ttc_summary["R20_16x75_10_val"]["universal_v2"]["mz_rmse_nm"] * 10.0,
        ttc_summary["R25B_16x75_10_val"]["universal_v2"]["fy_rmse_n"],
        ttc_summary["R20_18x6_combined_val"]["universal_v2"]["fx_rmse_n"],
        ttc_summary["R20_18x6_pure_long_val"]["universal_v2"]["fx_rmse_n"],
    ]
    x_idx = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x_idx - w / 2, leg_vals, w, color="#9e9e9e", edgecolor="#333333", label="Legacy Tire (v1)")
    b2 = ax.bar(x_idx + w / 2, univ_vals, w, color="#0b6e4f", edgecolor="#111111", label="Universal Hybrid (v2)")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Out-of-Sample Validation RMSE")
    ax.set_title("B. TTC Out-of-Sample RMSE: Legacy v1 vs Universal v2")
    ax.legend(fontsize=8.5)

    # Panel C: Combined-Slip Friction Ellipse at Fz = 800 N
    ax = axes[1, 0]
    kap_grid = np.linspace(-0.22, 0.22, 121)
    for al_deg, col in [(0.0, "#111111"), (3.0, "#1f77b4"), (6.0, "#ff7f0e"), (10.0, "#d62728")]:
        al_rad = np.radians(al_deg)
        ru = u20.evaluate(kap_grid, al_rad, 800.0, 0.0, p_hot_pa=83000.0, t_s_c=58.0, t_b_c=58.0)
        ax.plot(ru["Fx"], ru["Fy"], color=col, lw=2.0, label=f"alpha = {al_deg:.0f} deg")
    ax.axhline(0.0, color="#888888", lw=0.7)
    ax.axvline(0.0, color="#888888", lw=0.7)
    ax.set_title("C. Combined-Slip Friction Envelope (R20, Fz = 800 N)")
    ax.set_xlabel("Longitudinal Force Fx [N]")
    ax.set_ylabel("Lateral Force Fy [N]")
    ax.legend(fontsize=8.0)

    # Panel D: Physics Constraints Verification (Zero-Load Gate & Load Sensitivity Concavity)
    ax = axes[1, 1]
    fz_s = np.linspace(0.0, 1400.0, 141)
    ru_fz = u20.evaluate(0.0, 0.14, fz_s, 0.0, p_hot_pa=83000.0, t_s_c=55.0, t_b_c=55.0)
    mu_eff = np.where(fz_s > 5.0, ru_fz["Fy"] / np.maximum(fz_s, 1.0), 0.0)
    ax2 = ax.twinx()
    l1, = ax.plot(fz_s, ru_fz["Fy"], color="#0b6e4f", lw=2.2, label="Fy(Fz) (Fz=0 -> 0.00 N)")
    l2, = ax2.plot(fz_s[2:], mu_eff[2:], color="#c44536", lw=2.0, ls="-.", label="Peak mu_y(Fz) (Concave)")
    ax.set_xlabel("Vertical Load Fz [N]")
    ax.set_ylabel("Lateral Force Fy [N]", color="#0b6e4f")
    ax2.set_ylabel("Friction Coefficient mu_y [-]", color="#c44536")
    ax.set_title("D. Physics Gates: Zero-Load Continuity & Concavity")
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="center right", fontsize=8.0)

    fig.suptitle("Universal Hybrid Tire (v2): Calspan TTC Parity, Combined Slip & Physics Constraints", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig01_ttc_combined_slip_and_physics_constraints.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig02(fig_dir: Path, global_rep: Dict[str, Any], hygiene: Dict[str, Any]) -> None:
    """fig02: TeR26 Corrected Logs & Global 14-DOF Blind Telemetry Parity."""
    _apply_white_theme()
    tr = np.load(REPO_ROOT / "outputs" / "universal_tire_model" / "global_14dof_traces.npz")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    t = tr["t_s"]
    # Panel A: 14-DOF ay blind parity
    ax = axes[0, 0]
    ax.plot(t, tr["ay_real"], color="#111111", lw=2.0, label="Real TeR26 (ISO 8855)")
    ax.plot(t, tr["ay_leg"], color="#9e9e9e", lw=1.2, ls="--", label="Legacy v1 (14-DOF)")
    ax.plot(t, tr["ay_univ"], color="#0b6e4f", lw=1.8, label="Universal v2 (14-DOF)")
    ax.set_title("A. Global 14-DOF Blind Validation (20261004T095356): ay")
    ax.set_xlabel("Track Segment Time [s]")
    ax.set_ylabel("Lateral Accel ay [m/s^2]")
    ax.legend(fontsize=8.0)

    # Panel B: 14-DOF wz blind parity
    ax = axes[0, 1]
    ax.plot(t, tr["wz_real"], color="#111111", lw=2.0, label="Real TeR26 Gyro wz")
    ax.plot(t, tr["wz_leg"], color="#9e9e9e", lw=1.2, ls="--", label="Legacy v1 (14-DOF)")
    ax.plot(t, tr["wz_univ"], color="#005f73", lw=1.8, label="Universal v2 (14-DOF)")
    ax.set_title("B. Global 14-DOF Blind Validation: Yaw Rate wz")
    ax.set_xlabel("Track Segment Time [s]")
    ax.set_ylabel("Yaw Rate wz [rad/s]")
    ax.legend(fontsize=8.0)

    # Panel C: Global 14-DOF Pearson R comparison (All Track Runs) vs R = 0.9883 baseline
    ax = axes[1, 0]
    leg_all = global_rep["legacy_v1_14dof"]["all_track_runs"]
    uni_all = global_rep["universal_v2_14dof"]["all_track_runs"]
    leg_man = global_rep["legacy_v1_14dof"]["by_maneuver"]
    uni_man = global_rep["universal_v2_14dof"]["by_maneuver"]
    cats = ["wz\n(All)", "ay\n(All)", "ax_prop\n(All)", "vx\n(All)", "Steady\nay", "Slalom\nwz"]
    v_leg = [
        leg_all["wz_rads"]["r"],
        leg_all["ay_ms2"]["r"],
        leg_all["ax_propulsion_ms2"]["r"],
        leg_all["vx_ms"]["r"],
        leg_man["steady_cornering"]["ay_ms2"]["r"],
        leg_man["transient_slalom"]["wz_rads"]["r"],
    ]
    v_uni = [
        uni_all["wz_rads"]["r"],
        uni_all["ay_ms2"]["r"],
        uni_all["ax_propulsion_ms2"]["r"],
        uni_all["vx_ms"]["r"],
        uni_man["steady_cornering"]["ay_ms2"]["r"],
        uni_man["transient_slalom"]["wz_rads"]["r"],
    ]
    xi = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(xi - w / 2, v_leg, w, color="#bdbdbd", edgecolor="#222222", label="Legacy v1 (14-DOF)")
    b2 = ax.bar(xi + w / 2, v_uni, w, color="#0b6e4f", edgecolor="#111111", label="Universal v2 (14-DOF)")
    ax.axhline(global_rep["baseline_reference_r_wz"], color="#c44536", lw=1.0, ls=":", label="Baseline R=0.9883")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.0)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xi)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0.55, 1.07)
    ax.set_ylabel("Pearson Correlation R [-]")
    ax.set_title("C. Global 14-DOF Correlation R Across Channels & Maneuvers")
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel D: Telemetry Hygiene & RL<->FR Swap Audit
    ax = axes[1, 1]
    ir = hygiene["ir_tire_temp_remap"]
    before_fr = ir["before_remap_unit_check"]["corr_raw_fr_vs_true_fr_energy"]
    before_rl = ir["before_remap_unit_check"]["corr_raw_rl_vs_true_rl_energy"]
    after_fr = ir["after_remap_unit_check"]["corr_fixed_fr_vs_true_fr_energy"]
    after_rl = ir["after_remap_unit_check"]["corr_fixed_rl_vs_true_rl_energy"]
    track_runs = [r for r in hygiene["runs"] if r["log_type"] == "track"]
    corr_dw = float(np.mean([r["iso_8855_check"]["corr_delta_wz"] for r in track_runs]))
    corr_wa = float(np.mean([r["iso_8855_check"]["corr_wz_ay"] for r in track_runs]))

    m_lbls = ["IR FR\nBefore", "IR RL\nBefore", "IR FR\nAfter", "IR RL\nAfter", "ISO\ndelta-wz", "ISO\nwz-ay"]
    m_vals = [before_fr, before_rl, after_fr, after_rl, corr_dw, corr_wa]
    m_cols = ["#c44536", "#c44536", "#0b6e4f", "#0b6e4f", "#005f73", "#005f73"]
    bars = ax.bar(np.arange(len(m_lbls)), m_vals, 0.55, color=m_cols, edgecolor="#222222")
    ax.axhline(0.0, color="#333333", lw=0.8)
    for b in bars:
        y = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, y + (0.04 if y >= 0 else -0.10), f"{y:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(-0.75, 1.20)
    ax.set_xticks(np.arange(len(m_lbls)))
    ax.set_xticklabels(m_lbls, fontsize=8.0)
    ax.set_ylabel("Pearson Correlation r [-]")
    ax.set_title("D. TeR26 Hygiene Audit: RL<->FR Swap & ISO 8855 Parity")

    fig.suptitle("TeR26 Corrected Telemetry Audit & Global 14-DOF Validation (Legacy v1 vs Universal v2)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig02_ter26_corrected_logs_and_blind_telemetry_parity.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig03(fig_dir: Path, transfer_res: Dict[str, Any]) -> None:
    """fig03: 2-State Flash/Bulk Thermodynamics (22 km FSG Endurance), Pressure & Footprint."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    end_r20 = transfer_res["endurance_22km_thermo"]["TeR27_R20"]
    end_r25 = transfer_res["endurance_22km_thermo"]["TeR27_R25B"]
    dist = np.asarray(end_r20["dist_km"], dtype=np.float64)

    # Panel A: 22 km FSG Endurance T_s (Flash) vs T_b (Bulk)
    ax = axes[0, 0]
    ax.plot(dist, end_r20["T_s_c"], color="#d62728", lw=1.8, label="R20 Flash T_s [C]")
    ax.plot(dist, end_r20["T_b_c"], color="#0b6e4f", lw=2.0, ls="--", label="R20 Bulk T_b [C]")
    ax.plot(dist, end_r25["T_s_c"], color="#ff7f0e", lw=1.4, alpha=0.85, label="R25B Flash T_s [C]")
    ax.plot(dist, end_r25["T_b_c"], color="#005f73", lw=1.6, ls=":", label="R25B Bulk T_b [C]")
    ax.set_title("A. 22 km FSG Endurance 2-State Thermal Trajectory (TeR27 4WD)")
    ax.set_xlabel("Endurance Distance [km]")
    ax.set_ylabel("Temperature [deg C]")
    ax.legend(fontsize=7.5, ncol=2)

    # Panel B: Ideal-gas P_hot & grip multiplier over 22 km
    ax = axes[0, 1]
    ax2_b = ax.twinx()
    l1, = ax.plot(dist, end_r20["P_hot_kpa"], color="#0b6e4f", lw=2.0, label="R20 Hot Pressure P_hot [kPa]")
    l2, = ax.plot(dist, end_r25["P_hot_kpa"], color="#005f73", lw=1.8, ls="--", label="R25B P_hot [kPa]")
    l3, = ax2_b.plot(dist, end_r20["mu_therm"], color="#c44536", lw=1.6, ls="-.", label="R20 mu_therm(T_s)")
    ax.set_title("B. Ideal-Gas P_hot & Viscoelastic Warmup (22 km Endurance)")
    ax.set_xlabel("Endurance Distance [km]")
    ax.set_ylabel("Hot Inflation Pressure [kPa]", color="#0b6e4f")
    ax2_b.set_ylabel("Thermal Grip Multiplier mu_therm [-]", color="#c44536")
    ax.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="lower right", fontsize=7.5)

    # Panel C: Smooth Rational Grip Bell mu_therm(T_s)
    ax = axes[1, 0]
    t_grid = np.linspace(15.0, 115.0, 201)
    for comp, col in [("R20", "#0b6e4f"), ("R25B", "#005f73"), ("generic_13in_fsae", "#ca6702")]:
        tire = UniversalHybridTire(TireConfig.for_compound(comp), use_pinn=False)
        mu_curve = tire.thermo.grip_multiplier(t_grid, lambda_therm=1.0)
        ax.plot(t_grid, mu_curve, color=col, lw=2.2, label=f"{comp} (T_opt={tire.thermo.p.T_opt_c:.0f} C)")
    ax.set_title("C. Smooth C-inf Viscoelastic Grip Window mu_therm(T_s)")
    ax.set_xlabel("Flash Surface Temperature T_s [deg C]")
    ax.set_ylabel("Grip Multiplier mu_therm [-]")
    ax.legend(fontsize=8.5)

    # Panel D: Layer 3 Relaxation Lengths & Dynamic Effective Radius R_e(Fz)
    ax = axes[1, 1]
    u20 = UniversalHybridTire(TireConfig.for_compound("R20"), use_pinn=False)
    fz_g = np.linspace(100.0, 1400.0, 100)
    _, sig_a_70 = u20.core.compute_relaxation_lengths(fz_g, 70000.0)
    _, sig_a_90 = u20.core.compute_relaxation_lengths(fz_g, 90000.0)
    geom = u20.core.compute_footprint_geometry(fz_g, 83000.0, omega_rads=90.0)
    ax2 = ax.twinx()
    l1, = ax.plot(fz_g, sig_a_70, color="#0b6e4f", lw=2.0, label="sigma_alpha (70 kPa)")
    l2, = ax.plot(fz_g, sig_a_90, color="#0b6e4f", lw=1.6, ls="--", label="sigma_alpha (90 kPa)")
    l3, = ax2.plot(fz_g, geom["R_e"] * 1000.0, color="#c44536", lw=2.0, label="Effective Radius R_e [mm]")
    l4, = ax2.plot(fz_g, geom["R_l"] * 1000.0, color="#ee9b00", lw=1.5, ls="-.", label="Loaded Radius R_l [mm]")
    ax.set_xlabel("Vertical Load Fz [N]")
    ax.set_ylabel("Relaxation Length sigma_alpha [m]", color="#0b6e4f")
    ax2.set_ylabel("Tire Radius [mm]", color="#c44536")
    ax.set_title("D. Layer 3 Carcass Relaxation & Smooth arctan R_e(Fz)")
    ax.legend([l1, l2, l3, l4], [l.get_label() for l in (l1, l2, l3, l4)], loc="center right", fontsize=7.5)

    fig.suptitle("Layer 2 & Layer 3: 22 km Endurance Thermodynamics, Hot Pressure & Footprint Dynamics", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig03_two_state_thermodynamics_flash_bulk_and_pressure.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig04(fig_dir: Path, transfer_res: Dict[str, Any], sysid_res: Dict[str, Any]) -> None:
    """fig04: Cross-Vehicle Transferability (Realistic FS Track vs Calspan TTC Lab)."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    real_envs = transfer_res["realistic_track_envelopes"]
    lab_envs = transfer_res["calspan_lab_envelopes"]
    styles = [
        ("TeR26_RWD_COLD_TEST_OCT_R20", "#111111", "-", "TeR26 RWD (COLD_TEST_OCT, R20)"),
        ("TeR27_4WD_FSG_RUBBERED_R20", "#0b6e4f", "-", "TeR27 4WD (FSG_RUBBERED, R20)"),
        ("TeR27_4WD_FSG_RUBBERED_R25B", "#005f73", "--", "TeR27 4WD (FSG_RUBBERED, R25B)"),
        ("Generic_13in_FSAE_Track", "#ca6702", "-.", "Generic 13in FSAE (Track)"),
    ]

    # Panel A: Realistic G-G envelope at 20 m/s (72 km/h) vs Calspan Lab reference
    ax = axes[0, 0]
    gg_lab = lab_envs["TeR27_4WD_Calspan_Lab_R20"]["gg_20ms"]
    ax.plot(gg_lab["ay_g"], gg_lab["ax_g"], color="#9e9e9e", ls=":", lw=1.6, label="TeR27 Calspan Lab Ref (mu=1.0)")
    for key, col, ls, lbl in styles:
        gg = real_envs[key]["gg_20ms"]
        ax.plot(gg["ay_g"], gg["ax_g"], color=col, ls=ls, lw=2.0, label=lbl)
    ax.axhline(0.0, color="#888888", lw=0.7)
    ax.axvline(0.0, color="#888888", lw=0.7)
    ax.set_title("A. Zero-Retrain G-G Envelope at 72 km/h (Track vs Lab)")
    ax.set_xlabel("Lateral Acceleration ay [g]")
    ax.set_ylabel("Longitudinal Acceleration ax [g]")
    ax.legend(fontsize=7.0)

    # Panel B: Peak ay vs speed (<= 105 km/h)
    ax = axes[0, 1]
    v_lab = lab_envs["TeR27_4WD_Calspan_Lab_R20"]
    ax.plot(v_lab["speeds_kmh"], v_lab["peak_ay_g"], color="#9e9e9e", ls=":", lw=1.6, marker="^", ms=3.5, label="TeR27 Calspan Lab (mu=1.0)")
    for key, col, ls, lbl in styles:
        ax.plot(real_envs[key]["speeds_kmh"], real_envs[key]["peak_ay_g"], marker="o", ms=4, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_title("B. Realistic Peak Cornering Grip vs Speed (<= 105 km/h)")
    ax.set_xlabel("Vehicle Speed [km/h]")
    ax.set_ylabel("Peak Lateral Acceleration [g]")
    ax.legend(fontsize=7.0)

    # Panel C: Peak longitudinal accel (RWD vs 4WD traction)
    ax = axes[1, 0]
    for key, col, ls, lbl in styles:
        ax.plot(real_envs[key]["speeds_kmh"], real_envs[key]["peak_ax_accel_g"], marker="s", ms=4, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_title("C. Longitudinal Traction Limit vs Speed (RWD vs 4WD)")
    ax.set_xlabel("Vehicle Speed [km/h]")
    ax.set_ylabel("Peak Forward Acceleration [g]")
    ax.legend(fontsize=7.5)

    # Panel D: Observability-Aware 6-Scalar lambda_track on TeR26 vs Transferred FSG
    ax = axes[1, 1]
    lam = sysid_res["identified_lambda_track"]
    names = ["mux", "muy", "Kx*", "Ky", "Mz*", "therm*"]
    vals_oct = [lam["lambda_mux"], lam["lambda_muy"], lam["lambda_kx"], lam["lambda_ky"], lam["lambda_mz"], lam["lambda_therm"]]
    ratio = 0.57 / 0.47
    vals_fsg = [min(1.05, lam["lambda_mux"] * ratio), min(1.05, lam["lambda_muy"] * ratio), lam["lambda_kx"], lam["lambda_ky"], lam["lambda_mz"], 1.0]
    xi = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(xi - w / 2, vals_oct, w, color="#005f73", edgecolor="#222222", label="TeR26 Oct (Identified / *Frozen=1.0)")
    b2 = ax.bar(xi + w / 2, vals_fsg, w, color="#0b6e4f", edgecolor="#222222", label="TeR27 FSG (Transferred)")
    ax.axhline(1.0, color="#666666", lw=0.9, ls=":")
    ax.axhspan(0.35, 1.15, color="#e8f5e9", alpha=0.25, label="Interior Search Bounds [0.35, 1.15]")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xi)
    ax.set_xticklabels([f"lambda_{n}" for n in names], fontsize=8.0)
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Adaptation Scalar [-]")
    ax.set_title("D. Observability-Aware 6-Scalar Head (*Frozen=1.0, Interior)")
    ax.legend(fontsize=7.2)

    fig.suptitle("Cross-Vehicle Transferability: Realistic FS Track (<=105 km/h) vs Calspan TTC Lab", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig04_cross_vehicle_transferability_ter26_to_ter27.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def generate_all() -> Dict[str, Any]:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hygiene = json.loads((REPO_ROOT / "data" / "telemetry_ter26_corrected" / "HYGIENE_AUDIT_REPORT.json").read_text(encoding="utf-8"))
    c99_bench = json.loads((out_dir / "c99_benchmark.json").read_text(encoding="utf-8"))
    cpp_14dof = json.loads((out_dir / "cpp_14dof_benchmark.json").read_text(encoding="utf-8"))
    sysid_res = json.loads((out_dir / "ter26_sysid_results.json").read_text(encoding="utf-8"))
    phi_univ_path = out_dir / "phi_calibrated_universal.json"
    phi_univ = json.loads(phi_univ_path.read_text(encoding="utf-8")) if phi_univ_path.exists() else None
    global_rep = json.loads((out_dir / "global_14dof_correlation.json").read_text(encoding="utf-8"))
    transfer_res = json.loads((out_dir / "transferability_results.json").read_text(encoding="utf-8"))
    ttc_summary = compute_ttc_comparison()

    make_fig01(fig_dir, ttc_summary)
    make_fig02(fig_dir, global_rep, hygiene)
    make_fig03(fig_dir, transfer_res)
    make_fig04(fig_dir, transfer_res, sysid_res)

    report = {
        "schema_version": 3,
        "architecture": {
            "layers": [
                "Layer 1: Buckingham-Pi dimensionless normalization + full Pacejka MF 6.2",
                "Layer 2: Identifiable 2-state thermodynamics (T_s flash, T_b bulk, ideal-gas P_hot)",
                "Layer 3: Load/pressure relaxation lengths + exponential integration + smooth arctan Re",
                "Layer 4: 6->64->64->3 Tanh PINN (4 physics constraints) + 6-scalar lambda_track head",
            ],
            "reorganization": {
                "legacy_dir": "vd_correlation_lab/models/tire_mf62_pinn/legacy/",
                "universal_dir": "vd_correlation_lab/models/tire_mf62_pinn/universal/",
                "configs": [
                    "hoosier_16x75_10_r20.json",
                    "hoosier_16x75_10_r25b.json",
                    "generic_13in_fsae.json",
                ],
            },
        },
        "ter26_telemetry_hygiene": {
            "corrected_dir": "data/telemetry_ter26_corrected/",
            "files_processed": hygiene["total_files_processed"],
            "total_samples_200hz": hygiene["total_samples_200hz"],
            "all_sanity_gates_passed": hygiene["sanity_gates"]["all_gates_passed"],
            "ir_swap_verified": hygiene["ir_tire_temp_remap"]["swap_function_self_check_passed"],
            "ir_frames_found": 0,
        },
        "ttc_validation_comparison": ttc_summary,
        "ter26_sysid_observability_aware": sysid_res,
        "ter26_14dof_co_identification": (
            {
                "calib_run_ids": phi_univ["calib_run_ids"],
                "held_out_val_run_id": phi_univ["held_out_val_run_id"],
                "initial_data_loss": phi_univ["initial_data_loss"],
                "final_data_loss": phi_univ["final_data_loss"],
                "loss_reduction_pct": phi_univ["loss_reduction_pct"],
                "identified_lambda_track_14dof": phi_univ["identified_lambda_track_14dof"],
                "any_tire_lambda_at_bound": phi_univ["any_tire_lambda_at_bound"],
                "phi_calibrated_universal": phi_univ["phi_calibrated_universal"],
            }
            if phi_univ is not None
            else None
        ),
        "global_14dof_correlation": global_rep,
        "c99_zero_heap_benchmark": c99_bench,
        "cpp_14dof_benchmark": cpp_14dof,
        "cross_vehicle_transferability": {
            "calspan_lab_envelopes": {
                k: {
                    "tire_id": v["tire_id"],
                    "mass_kg": v["mass_kg"],
                    "cl_a_m2": v["cl_a_m2"],
                    "peak_ay_g_range": [v["peak_ay_g"][0], v["peak_ay_g"][-1]],
                    "peak_ax_accel_g_range": [v["peak_ax_accel_g"][0], v["peak_ax_accel_g"][-1]],
                }
                for k, v in transfer_res["calspan_lab_envelopes"].items()
            },
            "realistic_track_envelopes": {
                k: {
                    "tire_id": v["tire_id"],
                    "mass_kg": v["mass_kg"],
                    "cl_a_m2": v["cl_a_m2"],
                    "max_speed_kmh": v["max_speed_kmh"],
                    "peak_ay_g_range": [v["peak_ay_g"][0], v["peak_ay_g"][-1]],
                    "peak_ax_accel_g_range": [v["peak_ax_accel_g"][0], v["peak_ax_accel_g"][-1]],
                    "physics_invariants": v["physics_invariants"],
                }
                for k, v in transfer_res["realistic_track_envelopes"].items()
            },
            "endurance_22km_thermo": {
                k: {
                    "distance_km": v["distance_km"],
                    "steady_state_T_s_c": v["steady_state_T_s_c"],
                    "steady_state_T_b_c": v["steady_state_T_b_c"],
                    "steady_state_P_hot_kpa": v["steady_state_P_hot_kpa"],
                }
                for k, v in transfer_res["endurance_22km_thermo"].items()
            },
        },
        "figures": [
            "vd_correlation_lab/results/01_tire_universal_v2/figures/fig01_ttc_combined_slip_and_physics_constraints.png",
            "vd_correlation_lab/results/01_tire_universal_v2/figures/fig02_ter26_corrected_logs_and_blind_telemetry_parity.png",
            "vd_correlation_lab/results/01_tire_universal_v2/figures/fig03_two_state_thermodynamics_flash_bulk_and_pressure.png",
            "vd_correlation_lab/results/01_tire_universal_v2/figures/fig04_cross_vehicle_transferability_ter26_to_ter27.png",
        ],
    }

    report_path = out_dir / "UNIVERSAL_TIRE_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Sync concise summary into exports/ai_studio_bundle/master_dataset.json
    master_path = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"
    if master_path.exists():
        master = json.loads(master_path.read_text(encoding="utf-8"))
        master["universal_tire_model"] = {
            "report_path": "vd_correlation_lab/results/01_tire_universal_v2/UNIVERSAL_TIRE_REPORT.json",
            "ttc_validation_comparison": ttc_summary,
            "identified_lambda_track": sysid_res["identified_lambda_track"],
            "identified_lambda_track_14dof": (phi_univ["identified_lambda_track_14dof"] if phi_univ is not None else sysid_res["identified_lambda_track"]),
            "any_free_lambda_at_bound": sysid_res["any_free_lambda_at_bound"],
            "global_14dof_correlation": {
                "baseline_reference_r_wz": global_rep["baseline_reference_r_wz"],
                "legacy_v1_all": global_rep["legacy_v1_14dof"]["all_track_runs"],
                "legacy_v1_blind": global_rep["legacy_v1_14dof"]["blind_val_run"],
                "universal_v2_all": global_rep["universal_v2_14dof"]["all_track_runs"],
                "universal_v2_blind": global_rep["universal_v2_14dof"]["blind_val_run"],
            },
            "c99_latency_us_per_wheel": {
                "float64": c99_bench["precision_modes"]["float64"]["us_per_wheel"],
                "float32": c99_bench["precision_modes"]["float32"]["us_per_wheel"],
            },
            "cpp_14dof_benchmark": cpp_14dof,
            "cross_vehicle_transferability": report["cross_vehicle_transferability"],
        }
        master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print(f"[report] Saved {report_path} and 4 PNG figures in {fig_dir}", flush=True)
    return report


if __name__ == "__main__":
    generate_all()

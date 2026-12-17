#!/usr/bin/env python3
"""
Master Report, 4x 300 DPI White-Background Publication Plots, and master_dataset.json
Synchronization for the TeR27 Joint Setup & Trajectory Optimizer.

Outputs:
  - outputs/joint_setup_optimizer/JOINT_SETUP_OPTIMIZER_REPORT.json
  - exports/ai_studio_bundle/master_dataset.json["joint_setup_optimizer"]
  - outputs/joint_setup_optimizer/figures/fig01..fig04.png

Pure ASCII only. Background strictly #FFFFFF.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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
            "legend.framealpha": 0.94,
            "legend.facecolor": "#FFFFFF",
        }
    )


def make_fig01(fig_dir: Path, ev_data: Dict[str, Any]) -> None:
    """fig01: Baseline vs Optimized Setup Lap Times, FSG Points, Key Setups, and 40-State Audit."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    fsg_rub = ev_data["FSG_RUBBERED"]
    cold_oct = ev_data["COLD_TEST_OCT"]

    # Panel A: Normalized / Percentage Time Improvement & Absolute Event Times
    ax = axes[0, 0]
    ev_labels = ["Skidpad\n(FSG)", "Autocross\n(FSG)", "Endurance Lap\n(FSG)", "Skidpad\n(Oct Cold)", "Autocross\n(Oct Cold)"]
    t_base = [
        fsg_rub["skidpad"]["baseline"]["t_lap_s"],
        fsg_rub["autocross"]["baseline"]["t_lap_s"],
        fsg_rub["endurance"]["baseline"]["t_lap_s"],
        cold_oct["skidpad"]["baseline"]["t_lap_s"],
        cold_oct["autocross"]["baseline"]["t_lap_s"],
    ]
    t_opt = [
        fsg_rub["skidpad"]["optimized"]["t_lap_s"],
        fsg_rub["autocross"]["optimized"]["t_lap_s"],
        fsg_rub["endurance"]["optimized"]["t_lap_s"],
        cold_oct["skidpad"]["optimized"]["t_lap_s"],
        cold_oct["autocross"]["optimized"]["t_lap_s"],
    ]
    pct_gain = [100.0 * (b - o) / max(b, 1e-6) for b, o in zip(t_base, t_opt)]
    dt_abs = [o - b for b, o in zip(t_base, t_opt)]
    xi = np.arange(len(ev_labels))
    bars = ax.bar(xi, pct_gain, 0.55, color="#0b6e4f", edgecolor="#111111")
    for b, dt in zip(bars, dt_abs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.08,
            f"-{b.get_height():.2f}%\n({dt:+.2f}s)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.set_xticks(xi)
    ax.set_xticklabels(ev_labels, fontsize=8.0)
    ax.set_ylim(0.0, max(pct_gain) * 1.32 + 0.4)
    ax.set_ylabel("Event Time Reduction [%]")
    ax.set_title("A. Joint Setup + Trajectory Time Gain vs Baseline Setup")

    # Panel B: Official FSG Dynamic Points Gained (FSG_RUBBERED)
    ax = axes[0, 1]
    sc = fsg_rub["fsg_score_comparison"]
    p_cats = ["Skidpad\n(75)", "Autocross\n(100)", "Endurance\n+Eff (350)", "TOTAL\nDYN GAIN"]
    p_vals = [
        sc["skidpad"]["delta_pts"],
        sc["autocross"]["delta_pts"],
        sc["endurance_and_efficiency"]["delta_end_plus_eff_pts"],
        sc["total_dynamic_gain_pts"],
    ]
    cols = ["#005f73", "#0a9396", "#0b6e4f", "#c44536"]
    bars = ax.bar(np.arange(len(p_cats)), p_vals, 0.52, color=cols, edgecolor="#111111")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"+{b.get_height():.2f} pts", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(p_cats)))
    ax.set_xticklabels(p_cats, fontsize=8.5)
    ax.set_ylim(0.0, max(p_vals) * 1.25 + 2.0)
    ax.set_ylabel("FSG Championship Points Gained [pts]")
    ax.set_title("B. Official FSG Points Gain (Optimized vs Baseline Setup)")

    # Panel C: Key Optimized Setup Ratios vs Baseline (= 1.0)
    ax = axes[1, 0]
    sb = fsg_rub["autocross"]["baseline"]["setup_opt"]
    so_auto = fsg_rub["autocross"]["optimized"]["setup_opt"]
    so_end = fsg_rub["endurance"]["optimized"]["setup_opt"]
    keys_show = ["k_heave_f", "k_heave_r", "k_arb_r", "rh_static_f", "P_cold_f", "P_cold_r", "brake_bias_f", "torque_bias_4wd"]
    k_lbls = ["Heave F", "Heave R", "ARB R", "RH F", "P_cold F", "P_cold R", "Brk Bias", "4WD Bias"]
    r_auto = [so_auto[k] / max(abs(sb[k]), 1e-6) for k in keys_show]
    r_end = [so_end[k] / max(abs(sb[k]), 1e-6) for k in keys_show]
    xk = np.arange(len(keys_show))
    w = 0.36
    ax.bar(xk - w / 2, r_auto, w, color="#005f73", edgecolor="#222222", label="Autocross Optimal")
    ax.bar(xk + w / 2, r_end, w, color="#ca6702", edgecolor="#222222", label="Endurance 22km Optimal")
    ax.axhline(1.0, color="#333333", lw=1.0, ls="--", label="Baseline Setup = 1.00")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_lbls, rotation=22, ha="right", fontsize=8.0)
    ax.set_ylabel("Ratio vs Baseline Setup [-]")
    ax.set_title("C. Converged Mechanical & Cold-Pressure Setup Shifts")
    ax.legend(fontsize=7.8)

    # Panel D: Hard Constraint Margins (NLP + 40-State Verification)
    ax = axes[1, 1]
    ev_m = ["Auto\nBase", "Auto\nOpt", "Endur\nBase", "Endur\nOpt"]
    rh_nlp = [
        fsg_rub["autocross"]["baseline"]["min_rh_f_mm"],
        fsg_rub["autocross"]["optimized"]["min_rh_f_mm"],
        fsg_rub["endurance"]["baseline"]["min_rh_f_mm"],
        fsg_rub["endurance"]["optimized"]["min_rh_f_mm"],
    ]
    rh_40 = [
        fsg_rub["autocross"]["baseline"]["verify_40state_14dof"]["min_rh_f_mm_40state"],
        fsg_rub["autocross"]["optimized"]["verify_40state_14dof"]["min_rh_f_mm_40state"],
        fsg_rub["endurance"]["baseline"]["verify_40state_14dof"]["min_rh_f_mm_40state"],
        fsg_rub["endurance"]["optimized"]["verify_40state_14dof"]["min_rh_f_mm_40state"],
    ]
    xm = np.arange(len(ev_m))
    b1 = ax.bar(xm - w / 2, rh_nlp, w, color="#0b6e4f", edgecolor="#222222", label="Collocation NLP min_rh_f [mm]")
    b2 = ax.bar(xm + w / 2, rh_40, w, color="#005f73", edgecolor="#222222", label="40-State 14-DOF Verify [mm]")
    ax.axhline(10.0, color="#c44536", lw=1.4, ls="--", label="Anti-Stall Hard Floor (10.0 mm)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xm)
    ax.set_xticklabels(ev_m, fontsize=8.5)
    ax.set_ylim(0.0, max(max(rh_nlp), max(rh_40)) * 1.22 + 3.0)
    ax.set_ylabel("Minimum Front Ride Height [mm]")
    ax.set_title("D. Diffuser Anti-Stall Clearance Margin (>= 10.0 mm)")
    ax.legend(fontsize=7.5)

    fig.suptitle("TeR27 (280 kg, 40-State 14-DOF): Joint Trajectory & Setup Optimization Summary", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig01_baseline_vs_optimized_setup_laptime_and_fsg_points.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig02(fig_dir: Path, ev_data: Dict[str, Any], traj: Any) -> None:
    """fig02: Autocross Optimal X-Y Trajectory, Speed/ay, Ride Height Anti-Stall, and HV Power."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    pre_b = "FSG_RUBBERED_auto_base_"
    pre_o = "FSG_RUBBERED_auto_opt_"
    s = traj[pre_o + "s_m"]
    xw = traj[pre_o + "x_world"]
    yw = traj[pre_o + "y_world"]
    spd_o = traj[pre_o + "vx_ms"] * 3.6
    spd_b = traj[pre_b + "vx_ms"] * 3.6

    # Panel A: X-Y Track Trajectory colored by speed (km/h)
    ax = axes[0, 0]
    sc = ax.scatter(xw, yw, c=spd_o, cmap="viridis", s=26, zorder=3)
    ax.plot(xw, yw, color="#222222", lw=0.7, alpha=0.5, zorder=2)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Speed [km/h]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(
        f"A. Autocross Optimal Racing Line (t={ev_data['FSG_RUBBERED']['autocross']['optimized']['t_lap_s']:.2f}s, "
        f"min_clear={ev_data['FSG_RUBBERED']['autocross']['optimized']['min_clear_m']:.3f}m)"
    )
    ax.set_xlabel("Track X [m]")
    ax.set_ylabel("Track Y [m]")

    # Panel B: Speed [km/h] & Lateral Accel [g]
    ax = axes[0, 1]
    ax2 = ax.twinx()
    l1, = ax.plot(s, spd_b, color="#9e9e9e", ls="--", lw=1.4, label="Speed Baseline [km/h]")
    l2, = ax.plot(s, spd_o, color="#0b6e4f", lw=2.0, label="Speed Optimized [km/h]")
    l3, = ax2.plot(s, traj[pre_o + "ay_g"], color="#005f73", lw=1.1, alpha=0.75, label="Lateral Accel ay [g]")
    ax.axhline(105.0, color="#c44536", lw=0.9, ls=":", label="105 km/h Track Cap")
    ax.set_title("B. Autocross Speed Profile (<= 105 km/h) & Cornering Load")
    ax.set_xlabel("Track Distance s [m]")
    ax.set_ylabel("Vehicle Speed [km/h]", color="#0b6e4f")
    ax2.set_ylabel("Lateral Acceleration [g]", color="#005f73")
    ax.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="lower right", fontsize=7.5)

    # Panel C: Dynamic Front & Rear Ride Height vs 10.0 mm Anti-Stall Floor
    ax = axes[1, 0]
    ax.plot(s, traj[pre_b + "rh_f_mm"], color="#9e9e9e", ls="--", lw=1.3, label="Front RH Baseline [mm]")
    ax.plot(s, traj[pre_o + "rh_f_mm"], color="#0b6e4f", lw=2.0, label="Front RH Optimized [mm]")
    ax.plot(s, traj[pre_o + "rh_r_mm"], color="#005f73", ls="-.", lw=1.5, label="Rear RH Optimized [mm]")
    ax.axhline(10.0, color="#c44536", lw=1.6, ls="--", label="Anti-Stall Hard Limit (10.0 mm)")
    ax.set_title("C. Dynamic Ride Heights Along Lap (Zero Diffuser Stall)")
    ax.set_xlabel("Track Distance s [m]")
    ax.set_ylabel("Ride Height [mm]")
    ax.set_ylim(5.0, max(float(np.max(traj[pre_o + "rh_r_mm"])), 40.0) + 4.0)
    ax.legend(fontsize=7.5)

    # Panel D: HV DC Power (<= 80 kW, >= -25 kW) & Torque Vectoring Mz
    ax = axes[1, 1]
    ax2_p = ax.twinx()
    p_hv = traj[pre_o + "p_hv_kw"]
    l1, = ax.plot(s, p_hv, color="#0b6e4f", lw=1.8, label="HV Net Power [kW]")
    ax.axhline(80.0, color="#c44536", lw=1.0, ls=":", label="+80 kW FSG Limit")
    ax.axhline(-25.0, color="#ca6702", lw=1.0, ls=":", label="-25 kW Regen Limit")
    l2, = ax2_p.plot(s, traj[pre_o + "mz_tv_knm"] * 1000.0, color="#005f73", lw=1.2, alpha=0.8, label="4WD TV Yaw Moment [Nm]")
    ax.set_title("D. 80 kW HV Envelope, Regen Braking & 4WD Torque Vectoring")
    ax.set_xlabel("Track Distance s [m]")
    ax.set_ylabel("HV Battery Power [kW]", color="#0b6e4f")
    ax2_p.set_ylabel("TV Yaw Moment Mz [Nm]", color="#005f73")
    ax.legend([l1, l2], [l.get_label() for l in (l1, l2)], loc="upper right", fontsize=7.5)

    fig.suptitle("Autocross (1.05 km FSG): Optimal Trajectory, Diffuser Ground Effect & 4WD Actuation", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig02_autocross_optimal_trajectory_and_diffuser_rh_margin.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig03(fig_dir: Path, ev_data: Dict[str, Any]) -> None:
    """fig03: 22 km Endurance Flash/Bulk Temperatures, Hot Pressures, Grip Bell & Energy <= 3.50 kWh."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    end_b = ev_data["FSG_RUBBERED"]["endurance"]["baseline"]["endurance_22km"]
    end_o = ev_data["FSG_RUBBERED"]["endurance"]["optimized"]["endurance_22km"]
    tb_tr = end_b["trace"]
    to_tr = end_o["trace"]
    dist_b = np.asarray(tb_tr["dist_km"], dtype=np.float64)
    dist_o = np.asarray(to_tr["dist_km"], dtype=np.float64)

    # Panel A: 2-State T_s & T_b across 22 km with 11 km Driver Change
    ax = axes[0, 0]
    ax.plot(dist_o, to_tr["ts_f_c"], color="#d62728", lw=1.8, label="Opt T_s Front (Flash) [C]")
    ax.plot(dist_o, to_tr["ts_r_c"], color="#ff7f0e", lw=1.6, ls="--", label="Opt T_s Rear (Flash) [C]")
    ax.plot(dist_o, to_tr["tb_f_c"], color="#0b6e4f", lw=1.8, label="Opt T_b Front (Bulk) [C]")
    ax.plot(dist_o, to_tr["tb_r_c"], color="#005f73", lw=1.6, ls=":", label="Opt T_b Rear (Bulk) [C]")
    ax.axvline(11.0, color="#555555", lw=1.0, ls="-.", label="Driver Change (180 s Pause)")
    ax.axhline(55.0, color="#2ca02c", lw=0.9, ls=":", label="Hoosier R20 T_opt = 55 C")
    ax.set_title("A. 22 km Endurance 2-State Tire Temps (11 km Cooldown)")
    ax.set_xlabel("Race Distance [km]")
    ax.set_ylabel("Temperature [deg C]")
    ax.legend(fontsize=7.2, ncol=2)

    # Panel B: Ideal-Gas P_hot vs Cold Pressure Tuning
    ax = axes[0, 1]
    pc_o = ev_data["FSG_RUBBERED"]["endurance"]["optimized"]["setup_opt"]
    pc_b = ev_data["FSG_RUBBERED"]["endurance"]["baseline"]["setup_opt"]
    ax.plot(dist_b, tb_tr["p_hot_f_kpa"], color="#9e9e9e", ls="--", lw=1.4, label=f"Base P_hot F (P_cold={pc_b['P_cold_f']:.1f} kPa)")
    ax.plot(dist_o, to_tr["p_hot_f_kpa"], color="#0b6e4f", lw=2.0, label=f"Opt P_hot F (P_cold={pc_o['P_cold_f']:.1f} kPa)")
    ax.plot(dist_o, to_tr["p_hot_r_kpa"], color="#005f73", lw=1.8, ls="-.", label=f"Opt P_hot R (P_cold={pc_o['P_cold_r']:.1f} kPa)")
    ax.axhspan(78.0, 86.0, color="#e8f5e9", alpha=0.45, label="Hoosier Optimal Hot Window (~83 kPa)")
    ax.axvline(11.0, color="#555555", lw=1.0, ls="-.")
    ax.set_title("B. Cold-to-Hot Pressure Evolution (Optimized P_cold)")
    ax.set_xlabel("Race Distance [km]")
    ax.set_ylabel("Hot Inflation Pressure [kPa]")
    ax.legend(fontsize=7.5)

    # Panel C: Viscoelastic Grip Window mu_therm(T_s) over 22 km
    ax = axes[1, 0]
    ax.plot(dist_b, tb_tr["mu_therm_f"], color="#9e9e9e", ls="--", lw=1.4, label="Baseline Front mu_therm")
    ax.plot(dist_o, to_tr["mu_therm_f"], color="#0b6e4f", lw=2.0, label="Optimized Front mu_therm")
    ax.plot(dist_o, to_tr["mu_therm_r"], color="#005f73", ls="-.", lw=1.8, label="Optimized Rear mu_therm")
    ax.axvline(11.0, color="#555555", lw=1.0, ls="-.")
    ax.set_title("C. Viscoelastic Thermal Grip Retention Across 22 km")
    ax.set_xlabel("Race Distance [km]")
    ax.set_ylabel("Thermal Grip Multiplier mu_therm [-]")
    ax.legend(fontsize=8.0)

    # Panel D: Cumulative HV Energy (<= 3.50 kWh hard budget)
    ax = axes[1, 1]
    ax.plot(dist_b, tb_tr["e_cum_kwh"], color="#9e9e9e", ls="--", lw=1.6, label=f"Baseline ({end_b['e_net_22km_kwh']:.3f} kWh)")
    ax.plot(dist_o, to_tr["e_cum_kwh"], color="#0b6e4f", lw=2.2, label=f"Optimized ({end_o['e_net_22km_kwh']:.3f} kWh)")
    ax.axhline(3.50, color="#c44536", lw=1.6, ls="--", label="Endurance Hard Energy Budget (3.50 kWh)")
    ax.set_title("D. 22 km Endurance Net HV Energy Consumption")
    ax.set_xlabel("Race Distance [km]")
    ax.set_ylabel("Cumulative Net HV Energy [kWh]")
    ax.set_ylim(0.0, 4.1)
    ax.legend(fontsize=8.0)

    fig.suptitle("Endurance 22 km (with 11 km Driver Change): Cold Pressure, Thermal Window & Energy <= 3.50 kWh", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig03_endurance_22km_cold_pressure_and_thermal_window.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig04(fig_dir: Path, sens_rep: Dict[str, Any]) -> None:
    """fig04: Design Event Tornado Sensitivities (dt/dp & dPoints_FSG/dp) + FD Verification."""
    _apply_white_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    rows = list(reversed(sens_rep["tornado_table"]))  # largest at top for horizontal barh
    labels = [r["label"] for r in rows]
    y_pos = np.arange(len(rows))

    # Panel A: Horizontal Tornado Chart - Total FSG Points Impact
    ax = axes[0, 0]
    pts_tot = [r["dpts_total_fsg"] for r in rows]
    cols = ["#0b6e4f" if v >= 0 else "#c44536" for v in pts_tot]
    bars = ax.barh(y_pos, pts_tot, 0.62, color=cols, edgecolor="#111111")
    ax.axvline(0.0, color="#222222", lw=0.9)
    for b, val in zip(bars, pts_tot):
        offs = 0.08 if val >= 0 else -0.08
        ha = "left" if val >= 0 else "right"
        ax.text(val + offs, b.get_y() + b.get_height() / 2, f"{val:+.2f}", va="center", ha=ha, fontsize=7.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Total FSG Dynamic Championship Points [pts]")
    ax.set_title("A. Design Event Tornado Sensitivity (FSG Dynamic Points)")

    # Panel B: Stacked Event Breakdown
    ax = axes[0, 1]
    p_sk = np.array([r["dpts_skidpad"] for r in rows])
    p_au = np.array([r["dpts_autocross"] for r in rows])
    p_en = np.array([r["dpts_endurance"] for r in rows])
    p_ef = np.array([r["dpts_efficiency"] for r in rows])
    h = 0.19
    ax.barh(y_pos + 1.5 * h, p_sk, h, color="#005f73", label="Skidpad")
    ax.barh(y_pos + 0.5 * h, p_au, h, color="#0a9396", label="Autocross")
    ax.barh(y_pos - 0.5 * h, p_en, h, color="#0b6e4f", label="Endurance")
    ax.barh(y_pos - 1.5 * h, p_ef, h, color="#ca6702", label="Efficiency")
    ax.axvline(0.0, color="#222222", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Per-Discipline Point Gain [pts]")
    ax.set_title("B. FSG Points Breakdown Across All 4 Dynamic Events")
    ax.legend(fontsize=7.5)

    # Panel C: Lagrange-Multiplier vs Central Finite-Difference Parity
    ax = axes[1, 0]
    fdc = sens_rep["fd_verification"]
    f_lbls = [f"{c['event'][:4]}.{c['param'][:8]}" for c in fdc]
    rel_errs = [max(c["rel_err"], 1e-7) for c in fdc]
    xf = np.arange(len(fdc))
    ax.bar(xf, rel_errs, 0.55, color="#005f73", edgecolor="#111111")
    ax.axhline(1e-3, color="#c44536", lw=1.4, ls="--", label="Verification Gate (1.0e-3)")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 5e-3)
    ax.set_xticks(xf)
    ax.set_xticklabels(f_lbls, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("Relative Error |dual - FD| / |FD|")
    ax.set_title("C. Exact IPOPT Lagrange Multiplier vs Central FD Audit")
    ax.legend(fontsize=8.0)

    # Panel D: Lap-Time Gains in Autocross vs 22 km Endurance Time
    ax = axes[1, 1]
    dt_au = [-r["dt_autocross_s"] for r in rows]
    dt_en = [-r["dt_endurance_22km_s"] for r in rows]
    # Scale Autocross x10 to share visual axis cleanly with 22 km Endurance time gain
    ax.barh(y_pos + 0.18, [v * 10.0 for v in dt_au], 0.34, color="#005f73", edgecolor="#222222", label="10 x Autocross Lap Gain [0.1 s]")
    ax.barh(y_pos - 0.18, dt_en, 0.34, color="#0b6e4f", edgecolor="#222222", label="Endurance 22 km Time Gain [s]")
    ax.axvline(0.0, color="#222222", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Time Saved (> 0 = Faster) [s]")
    ax.set_title("D. Physical Time Saved per Perturbation (Autocross & Endurance)")
    ax.legend(fontsize=7.5)

    fig.suptitle("Formula Student Design Event Sensitivity Analysis (dt/dp & Official FSG Points)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig04_design_event_tornado_sensitivities_dt_dp.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def generate_setup_optimizer_report() -> Dict[str, Any]:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ev_data = json.loads((out_dir / "event_optimization_results.json").read_text(encoding="utf-8"))
    sens_rep = json.loads((out_dir / "design_event_sensitivities.json").read_text(encoding="utf-8"))
    traj = np.load(out_dir / "trajectories.npz")

    make_fig01(fig_dir, ev_data)
    make_fig02(fig_dir, ev_data, traj)
    make_fig03(fig_dir, ev_data)
    make_fig04(fig_dir, sens_rep)

    report = {
        "schema_version": 1,
        "vehicle": "TeR27 4WD (280.0 kg, G=12.5, ClA=4.68 m^2, CdA=1.50 m^2, 56.9% anti-dive, 41.2% anti-squat)",
        "tire_model": "UniversalHybridTire v2 (R20 16x7.5-10, 2-state thermo + ideal-gas P_hot + 2x64 PINN)",
        "method": "CasADi + IPOPT Direct Collocation + Envelope-Theorem Lagrange Multipliers + 40-state 14-DOF verification",
        "event_results": ev_data,
        "design_event_sensitivities": sens_rep,
        "figures": [
            "vd_correlation_lab/results/04_setup_and_fsg_optimization/figures/fig01_baseline_vs_optimized_setup_laptime_and_fsg_points.png",
            "vd_correlation_lab/results/04_setup_and_fsg_optimization/figures/fig02_autocross_optimal_trajectory_and_diffuser_rh_margin.png",
            "vd_correlation_lab/results/04_setup_and_fsg_optimization/figures/fig03_endurance_22km_cold_pressure_and_thermal_window.png",
            "vd_correlation_lab/results/04_setup_and_fsg_optimization/figures/fig04_design_event_tornado_sensitivities_dt_dp.png",
        ],
    }

    report_path = out_dir / "JOINT_SETUP_OPTIMIZER_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Sync concise TeRminal block into exports/ai_studio_bundle/master_dataset.json
    master_path = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"
    if master_path.exists():
        master = json.loads(master_path.read_text(encoding="utf-8"))
        fsg = ev_data["FSG_RUBBERED"]
        master["joint_setup_optimizer"] = {
            "report_path": "vd_correlation_lab/results/04_setup_and_fsg_optimization/JOINT_SETUP_OPTIMIZER_REPORT.json",
            "fsg_rubbered_summary": {
                "skidpad_baseline_s": fsg["skidpad"]["baseline"]["t_lap_s"],
                "skidpad_optimized_s": fsg["skidpad"]["optimized"]["t_lap_s"],
                "autocross_baseline_s": fsg["autocross"]["baseline"]["t_lap_s"],
                "autocross_optimized_s": fsg["autocross"]["optimized"]["t_lap_s"],
                "endurance_lap_baseline_s": fsg["endurance"]["baseline"]["t_lap_s"],
                "endurance_lap_optimized_s": fsg["endurance"]["optimized"]["t_lap_s"],
                "endurance_22km_kwh": fsg["endurance"]["optimized"]["endurance_22km"]["e_net_22km_kwh"],
                "total_fsg_dynamic_gain_pts": fsg["fsg_score_comparison"]["total_dynamic_gain_pts"],
            },
            "optimal_setups_fsg": {
                "skidpad": fsg["skidpad"]["optimized"]["setup_opt"],
                "autocross": fsg["autocross"]["optimized"]["setup_opt"],
                "endurance": fsg["endurance"]["optimized"]["setup_opt"],
            },
            "tornado_table": sens_rep["tornado_table"],
            "figures": report["figures"],
        }
        master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print(f"[report] Saved {report_path}, 4 PNG figures, and synced master_dataset.json", flush=True)
    return report


if __name__ == "__main__":
    generate_setup_optimizer_report()

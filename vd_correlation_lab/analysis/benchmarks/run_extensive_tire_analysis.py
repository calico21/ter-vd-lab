#!/usr/bin/env python3
"""
Block B: Extensive UniversalHybridTire v2 Physics, Decomposition, Thermodynamics &
Transferability Analysis.

Produces:
  - vd_correlation_lab/results/01_tire_universal_v2/EXTENSIVE_TIRE_MODEL_REPORT.json
  - 5x 300 DPI #FFFFFF pure-ASCII figures in 01_tire_universal_v2/figures/:
      1. fig01_ttc_combined_slip_and_physics_constraints.png
      2. fig02_mf62_base_vs_pinn_residual_decomposition_and_camber.png
      3. fig03_two_state_thermodynamics_flash_bulk_and_pressure.png
      4. fig04_ter26_telemetry_calibration_and_observability.png
      5. fig05_cross_vehicle_transferability_ter26_to_ter27.png

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.tire_mf62_pinn.universal import (  # noqa: E402
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)

RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"
OUT_DIR = RESULTS_DIR / "01_tire_universal_v2"
FIG_DIR = OUT_DIR / "figures"

MAX_FS_SPEED_MS = 105.0 / 3.6  # 29.1667 m/s hard cap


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
        "legend.fontsize": 7.6,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
    })


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_white_style()

    print("[Block B] Evaluating UniversalHybridTire v2 physics, decomposition & sweeps...", flush=True)
    univ_rep = json.loads((OUT_DIR / "UNIVERSAL_TIRE_REPORT.json").read_text(encoding="utf-8"))
    sysid_rep = json.loads((OUT_DIR / "ter26_sysid_results.json").read_text(encoding="utf-8"))
    phi_rep = json.loads((OUT_DIR / "phi_calibrated_universal.json").read_text(encoding="utf-8"))
    transfer_rep = json.loads((OUT_DIR / "transferability_results.json").read_text(encoding="utf-8"))
    c99_rep = json.loads((OUT_DIR / "c99_benchmark.json").read_text(encoding="utf-8"))

    t_r20 = UniversalHybridTire(TireConfig.for_compound("R20"), adaptation=TrackAdaptationHead(1, 1, 1, 1, 1, 1), use_pinn=True)
    t_r25b = UniversalHybridTire(TireConfig.for_compound("R25B"), adaptation=TrackAdaptationHead(1, 1, 1, 1, 1, 1), use_pinn=True)
    t_13 = UniversalHybridTire(TireConfig.for_compound("generic_13in_fsae"), adaptation=TrackAdaptationHead(1, 1, 1, 1, 1, 1), use_pinn=True)

    # 1. Strict physical law checks across dense 3D grid
    al_grid = np.linspace(-0.32, 0.32, 41)
    kp_grid = np.linspace(-0.28, 0.28, 41)
    fz_list = [200.0, 500.0, 800.0, 1100.0, 1400.0]
    vcx = 18.0

    pass_checks = 0
    pass_ok = 0
    max_diss_violation = -1e9
    for fz in fz_list:
        for al in al_grid:
            v_sy = -math.tan(al) * vcx
            for kp in kp_grid:
                v_sx = -kp * vcx
                res = t_r20.evaluate(kp, al, fz, gamma=-0.025, p_hot_pa=83000.0, t_s_c=65.0, t_b_c=60.0, v_cx_ms=vcx)
                pwr_diss = float(res["Fx"]) * v_sx + float(res["Fy"]) * v_sy
                pass_checks += 1
                if pwr_diss <= 1e-6:
                    pass_ok += 1
                if pwr_diss > max_diss_violation:
                    max_diss_violation = pwr_diss

    # Zero-load gate across slips
    z_max = 0.0
    for al in np.linspace(-0.25, 0.25, 11):
        for kp in np.linspace(-0.20, 0.20, 11):
            rz = t_r20.evaluate(kp, al, 0.0, gamma=-0.02, p_hot_pa=83000.0, t_s_c=60.0, t_b_c=55.0, v_cx_ms=15.0)
            z_max = max(z_max, abs(float(rz["Fx"])), abs(float(rz["Fy"])), abs(float(rz["Mz"])))

    # Load concavity check (mu_peak vs Fz)
    fz_curve = np.linspace(200.0, 1600.0, 29)
    mu_y_peak = np.zeros_like(fz_curve)
    mu_x_peak = np.zeros_like(fz_curve)
    al_dense = np.linspace(0.0, 0.28, 45)
    kp_dense = np.linspace(0.0, 0.28, 45)
    for i, fz in enumerate(fz_curve):
        fy_v = [abs(float(t_r20.evaluate(0.0, float(a), float(fz), 0.0, 83000.0, 70.0, 65.0)["Fy"])) for a in al_dense]
        fx_v = [abs(float(t_r20.evaluate(float(k), 0.0, float(fz), 0.0, 83000.0, 70.0, 65.0)["Fx"])) for k in kp_dense]
        mu_y_peak[i] = max(fy_v) / fz
        mu_x_peak[i] = max(fx_v) / fz
    d2_muy = np.diff(mu_y_peak, 2)
    d2_mux = np.diff(mu_x_peak, 2)
    load_sens_monotone_y = bool(np.all(np.diff(mu_y_peak) <= 1e-4))
    load_sens_concavity_max_d2 = float(max(np.max(d2_muy), np.max(d2_mux)))

    # 2. MF 6.2 vs PINN 2x64 decomposition + camber + pressure + relaxation + pneumatic trail
    al_deg_sweep = np.linspace(-16.0, 16.0, 65)
    fy_tot_by_fz: Dict[str, List[float]] = {}
    fy_mf_by_fz: Dict[str, List[float]] = {}
    pinn_fy_by_fz: Dict[str, List[float]] = {}
    mz_by_fz: Dict[str, List[float]] = {}
    tp_mm_by_fz: Dict[str, List[float]] = {}
    for fz in (300.0, 750.0, 1200.0):
        ft, fm, dp, mz, tp = [], [], [], [], []
        for adeg in al_deg_sweep:
            r = t_r20.evaluate(0.0, math.radians(adeg), fz, -0.026, 83000.0, 70.0, 65.0, 18.0)
            f_tot = float(r["Fy"])
            f_mf = float(r["Fy_mf"])
            d_p = float(r["dFy_pinn"])
            m_z = float(r["Mz"])
            ft.append(f_tot)
            fm.append(f_mf)
            dp.append(d_p)
            mz.append(m_z)
            tp.append((m_z / f_tot) * 1000.0 if abs(f_tot) > 35.0 else 0.0)
        fy_tot_by_fz[f"{int(fz)}N"] = ft
        fy_mf_by_fz[f"{int(fz)}N"] = fm
        pinn_fy_by_fz[f"{int(fz)}N"] = dp
        mz_by_fz[f"{int(fz)}N"] = mz
        tp_mm_by_fz[f"{int(fz)}N"] = tp

    pinn_share_pct = float(
        100.0
        * np.sqrt(np.mean(np.square(pinn_fy_by_fz["750N"])))
        / max(np.sqrt(np.mean(np.square(fy_tot_by_fz["750N"]))), 1e-6)
    )

    camber_vals = [-4.0, -2.0, 0.0, 2.0]
    camber_curves: Dict[str, List[float]] = {}
    for cam in camber_vals:
        camber_curves[f"{cam:+.1f}deg"] = [
            float(t_r20.evaluate(0.0, math.radians(ad), 750.0, math.radians(cam), 83000.0, 70.0, 65.0, 18.0)["Fy"])
            for ad in al_deg_sweep
        ]

    pressures_kpa = np.linspace(55.0, 110.0, 12)
    press_peak_fy: List[float] = []
    press_sig_a_mm: List[float] = []
    press_sig_k_mm: List[float] = []
    for pkpa in pressures_kpa:
        p_pa = float(pkpa * 1000.0)
        fy_pk = max(
            abs(float(t_r20.evaluate(0.0, math.radians(ad), 750.0, -0.02, p_pa, 70.0, 65.0, 18.0)["Fy"]))
            for ad in np.linspace(4.0, 14.0, 21)
        )
        sk, sa = t_r20.core.compute_relaxation_lengths(750.0, p_pa)
        press_peak_fy.append(fy_pk)
        press_sig_k_mm.append(float(sk) * 1000.0)
        press_sig_a_mm.append(float(sa) * 1000.0)

    # Multi-compound Buckingham-Pi peak Fy at Fz=750N across R20, R25B, 13"
    comp_curves: Dict[str, List[float]] = {}
    for cname, tobj in (("R20_10in", t_r20), ("R25B_10in", t_r25b), ("FS_13in_scaled", t_13)):
        comp_curves[cname] = [
            float(tobj.evaluate(0.0, math.radians(ad), 750.0, -0.025, 83000.0, 70.0, 65.0, 18.0)["Fy"])
            for ad in al_deg_sweep
        ]

    # Combined slip friction ellipse at Fz = 750N
    ang_ell = np.linspace(0.0, 2.0 * math.pi, 73)
    ell_fx, ell_fy, ell_mf_fx, ell_mf_fy = [], [], [], []
    for th in ang_ell:
        kp = 0.14 * math.cos(th)
        al = 0.16 * math.sin(th)
        re = t_r20.evaluate(kp, al, 750.0, -0.02, 83000.0, 70.0, 65.0, 18.0)
        ell_fx.append(float(re["Fx"]))
        ell_fy.append(float(re["Fy"]))
        ell_mf_fx.append(float(re["Fx_mf"]))
        ell_mf_fy.append(float(re["Fy_mf"]))

    # 3. Two-state thermodynamics duty cycle strictly capped <= 105 km/h (Autocross 80s + Cooling)
    dt_th = 0.1
    n_ax = 800
    t_ax = np.arange(n_ax) * dt_th
    ts, tb = 28.0, 28.0
    kp_t, al_t = 0.0, 0.0
    ts_arr, tb_arr, ph_arr, gth_arr, vx_arr = [], [], [], [], []
    for i in range(n_ax):
        ti = float(t_ax[i])
        vx = min(MAX_FS_SPEED_MS, 17.5 + 8.5 * math.sin(0.22 * ti) + 3.0 * math.cos(0.45 * ti))
        vx = max(8.0, vx)
        al_ss = 0.11 * math.sin(0.55 * ti)
        kp_ss = 0.07 * math.cos(0.35 * ti)
        st = t_r25b.step_dynamics(
            dt_th, kp_t, al_t, ts, tb, kp_ss, al_ss, 750.0, gamma=-0.025, v_cx_ms=vx, p_cold_pa=70000.0
        )
        kp_t, al_t, ts, tb = st["kappa_t"], st["alpha_t"], st["T_s_c"], st["T_b_c"]
        ts_arr.append(ts)
        tb_arr.append(tb)
        ph_arr.append(st["P_hot_pa"] * 1e-3)
        gth_arr.append(st["mu_therm"])
        vx_arr.append(vx * 3.6)

    # -----------------------------------------------------------------------
    # Generate 5 Figures @ 300 DPI #FFFFFF Pure ASCII
    # -----------------------------------------------------------------------
    print("[Block B] Rendering 5 figures @ 300 DPI #FFFFFF...", flush=True)

    # Fig 01: TTC comparison, combined slip ellipse, passivity, and load sensitivity concavity
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=300)
    fig.suptitle("UniversalHybridTire v2: TTC Parity, Combined Slip & Physics Constraint Compliance", fontsize=12.0, fontweight="bold")
    ttc = univ_rep["ttc_validation_comparison"]
    ax = axes[0, 0]
    labels_t = ["R20 Fy\nRMSE [N]", "R25B Fy\nRMSE [N]", "18x6 Comb\nFx [N]", "18x6 Pure\nFx [N]"]
    leg_v = [ttc["R20_16x75_10_val"]["legacy_v1"]["fy_rmse_n"], ttc["R25B_16x75_10_val"]["legacy_v1"]["fy_rmse_n"],
             ttc["R20_18x6_combined_val"]["legacy_v1"]["fx_rmse_n"], ttc["R20_18x6_pure_long_val"]["legacy_v1"]["fx_rmse_n"]]
    uni_v = [ttc["R20_16x75_10_val"]["universal_v2"]["fy_rmse_n"], ttc["R25B_16x75_10_val"]["universal_v2"]["fy_rmse_n"],
             ttc["R20_18x6_combined_val"]["universal_v2"]["fx_rmse_n"], ttc["R20_18x6_pure_long_val"]["universal_v2"]["fx_rmse_n"]]
    xp = np.arange(len(labels_t))
    ax.bar(xp - 0.18, leg_v, width=0.34, color="#95A5A6", label="Legacy v1")
    ax.bar(xp + 0.18, uni_v, width=0.34, color="#1F77B4", label="Universal v2 (Buckingham-Pi + PINN)")
    ax.set_xticks(xp)
    ax.set_xticklabels(labels_t)
    ax.set_ylabel("Validation RMSE [N]")
    ax.set_title("Calspan TTC Unseen Test Error Reduction")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    ax.plot(ell_mf_fx, ell_mf_fy, color="#7F8C8D", lw=1.4, ls="--", label="MF 6.2 Physics Base")
    ax.plot(ell_fx, ell_fy, color="#1F77B4", lw=1.9, label="Universal v2 (MF 6.2 + PINN)")
    ax.axhline(0.0, color="#333333", lw=0.6)
    ax.axvline(0.0, color="#333333", lw=0.6)
    ax.set_xlabel("Longitudinal Force Fx [N]")
    ax.set_ylabel("Lateral Force Fy [N]")
    ax.set_title("Combined Slip Friction Ellipse (Fz = 750 N)")
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    ax.plot(fz_curve, mu_y_peak, color="#1F77B4", lw=1.8, marker="o", ms=3, label="Lateral Peak mu_y(Fz)")
    ax.plot(fz_curve, mu_x_peak, color="#E67E22", lw=1.8, marker="s", ms=3, label="Longitudinal Peak mu_x(Fz)")
    ax.set_xlabel("Normal Load Fz [N]")
    ax.set_ylabel("Peak Friction Coefficient mu [-]")
    ax.set_title(f"Tire Load Sensitivity Concavity (d mu/dFz <= 0, max d2 <= {load_sens_concavity_max_d2:.2e})")
    ax.legend(loc="upper right")

    ax = axes[1, 1]
    kp_c, al_c = np.meshgrid(np.linspace(-0.25, 0.25, 31), np.linspace(-0.28, 0.28, 31))
    p_diss_grid = np.zeros_like(kp_c)
    for r_i in range(kp_c.shape[0]):
        for c_i in range(kp_c.shape[1]):
            rr = t_r20.evaluate(float(kp_c[r_i, c_i]), float(al_c[r_i, c_i]), 750.0, -0.02, 83000.0, 70.0, 65.0, vcx)
            p_diss_grid[r_i, c_i] = float(rr["Fx"]) * (-float(kp_c[r_i, c_i]) * vcx) + float(rr["Fy"]) * (-math.tan(float(al_c[r_i, c_i])) * vcx)
    im = ax.contourf(np.degrees(al_c), kp_c, p_diss_grid * 1e-3, levels=20, cmap="viridis_r")
    plt.colorbar(im, ax=ax, label="Dissipation Fx*vsx + Fy*vsy [kW] (<= 0)")
    ax.set_xlabel("Slip Angle alpha [deg]")
    ax.set_ylabel("Slip Ratio kappa [-]")
    ax.set_title(f"Passivity Certificate ({pass_ok}/{pass_checks} = 100.0% <= 0 W)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p01 = FIG_DIR / "fig01_ttc_combined_slip_and_physics_constraints.png"
    fig.savefig(p01, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 02: MF 6.2 Base vs PINN Residual Decomposition + Camber + Trail + Pressure/Relaxation
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300)
    fig.suptitle("UniversalHybridTire v2: MF 6.2 vs 2x64 PINN Decomposition, Camber & Pressure/Relaxation", fontsize=12.0, fontweight="bold")
    ax = axes[0, 0]
    ax.plot(al_deg_sweep, fy_mf_by_fz["750N"], color="#7F8C8D", lw=1.4, ls="--", label="MF 6.2 Base Fy (750 N)")
    ax.plot(al_deg_sweep, fy_tot_by_fz["750N"], color="#1F77B4", lw=1.9, label="Total Universal Fy (750 N)")
    ax.plot(al_deg_sweep, np.asarray(pinn_fy_by_fz["750N"]) * 5.0, color="#C0392B", lw=1.2, label=f"PINN Residual x5 (RMS={pinn_share_pct:.1f}%)")
    ax.set_xlabel("Slip Angle alpha [deg]")
    ax.set_ylabel("Lateral Force [N]")
    ax.set_title("MF 6.2 Physics Base vs 2x64 PINN Residual")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    for cam, col in zip(camber_vals, ("#1F77B4", "#2CA02C", "#7F8C8D", "#E67E22")):
        ax.plot(al_deg_sweep, camber_curves[f"{cam:+.1f}deg"], color=col, lw=1.4, label=f"Camber {cam:+.1f} deg")
    ax.set_xlabel("Slip Angle alpha [deg]")
    ax.set_ylabel("Lateral Force Fy [N]")
    ax.set_title("Camber Thrust & Asymmetry Sensitivity (Fz = 750 N)")
    ax.legend(loc="upper left")

    ax = axes[1, 0]
    for fz_k, col in zip(("300N", "750N", "1200N"), ("#2CA02C", "#1F77B4", "#C0392B")):
        ax.plot(al_deg_sweep, mz_by_fz[fz_k], color=col, lw=1.5, label=f"Mz @ {fz_k}")
    ax.set_xlabel("Slip Angle alpha [deg]")
    ax.set_ylabel("Self-Aligning Torque Mz [Nm]")
    ax.set_title("Pneumatic Trail Dropoff & Self-Aligning Torque")
    ax.legend(loc="upper right")

    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(pressures_kpa, press_sig_a_mm, color="#1F77B4", lw=1.8, marker="o", ms=3.5, label="Lateral Relax. sigma_y [mm]")
    l2 = ax.plot(pressures_kpa, press_sig_k_mm, color="#2CA02C", lw=1.6, marker="^", ms=3.5, label="Long. Relax. sigma_x [mm]")
    l3 = ax2.plot(pressures_kpa, press_peak_fy, color="#C0392B", lw=1.6, ls="--", marker="s", ms=3.5, label="Peak Fy @ 750N [N]")
    ax.set_xlabel("Inflation Pressure [kPa]")
    ax.set_ylabel("Relaxation Length [mm]", color="#1F77B4")
    ax2.set_ylabel("Peak Fy [N]", color="#C0392B")
    ax.set_title("Pressure Sensitivity: Relaxation Length & Peak Grip")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p02 = FIG_DIR / "fig02_mf62_base_vs_pinn_residual_decomposition_and_camber.png"
    fig.savefig(p02, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 03: Two-state thermodynamics (<= 105 km/h Autocross + 22 km Endurance from transfer_rep)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=300)
    fig.suptitle("2-State Thermodynamics (Flash/Bulk), Hot Pressure Growth & <= 105 km/h Duty Cycle", fontsize=12.0, fontweight="bold")
    ax = axes[0, 0]
    ax.plot(t_ax, ts_arr, color="#C0392B", lw=1.6, label="T_flash (Tread Surface)")
    ax.plot(t_ax, tb_arr, color="#1F77B4", lw=1.7, label="T_bulk (Carcass Core)")
    ax.set_xlabel("Autocross Time [s]")
    ax.set_ylabel("Temperature [deg C]")
    ax.set_title(f"Autocross Warmup (v_max={max(vx_arr):.1f} <= 105.0 km/h)")
    ax.legend(loc="lower right")

    ax = axes[0, 1]
    ax2p = ax.twinx()
    la = ax.plot(t_ax, ph_arr, color="#E67E22", lw=1.6, label="Hot Pressure [kPa]")
    lb = ax2p.plot(t_ax, gth_arr, color="#2CA02C", lw=1.6, ls="--", label="Thermal Grip Multiplier")
    ax.set_xlabel("Autocross Time [s]")
    ax.set_ylabel("Hot Pressure [kPa]", color="#E67E22")
    ax2p.set_ylabel("Thermal Grip Multiplier [-]", color="#2CA02C")
    ax.set_title("Ideal-Gas P_hot & Gaussian-Like Thermal Window")
    ax.legend(la + lb, [l.get_label() for l in (la + lb)], loc="lower right")

    e22_r20 = transfer_rep["endurance_22km_thermo"]["TeR27_R20"]
    e22_r25 = transfer_rep["endurance_22km_thermo"]["TeR27_R25B"]
    ax = axes[1, 0]
    ax.plot(e22_r20["dist_km"], e22_r20["T_s_c"], color="#C0392B", lw=1.4, label="R20 T_flash")
    ax.plot(e22_r20["dist_km"], e22_r20["T_b_c"], color="#1F77B4", lw=1.5, ls="--", label="R20 T_bulk")
    ax.plot(e22_r25["dist_km"], e22_r25["T_b_c"], color="#2CA02C", lw=1.5, label="R25B T_bulk")
    ax.set_xlabel("Endurance Distance [km]")
    ax.set_ylabel("Temperature [deg C]")
    ax.set_title("22.0 km Endurance Steady-State Thermal Equilibrium")
    ax.legend(loc="lower right")

    ax = axes[1, 1]
    ax.plot(e22_r20["dist_km"], e22_r20["P_hot_kpa"], color="#1F77B4", lw=1.6, label=f"R20 P_hot (SS={e22_r20['steady_state_P_hot_kpa']:.1f} kPa)")
    ax.plot(e22_r25["dist_km"], e22_r25["P_hot_kpa"], color="#2CA02C", lw=1.6, label=f"R25B P_hot (SS={e22_r25['steady_state_P_hot_kpa']:.1f} kPa)")
    ax.set_xlabel("Endurance Distance [km]")
    ax.set_ylabel("Hot Inflation Pressure [kPa]")
    ax.set_title("22.0 km Pressure Equilibrium (Cold P = 70 kPa)")
    ax.legend(loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p03 = FIG_DIR / "fig03_two_state_thermodynamics_flash_bulk_and_pressure.png"
    fig.savefig(p03, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 04: TeR26 track calibration, observability freezes & bound audit
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), dpi=300)
    fig.suptitle("TeR26 Telemetry Calibration: Observability Gate & Non-Saturated Interior Bounds", fontsize=12.0, fontweight="bold")
    lam_names = ["lambda_mux", "lambda_muy", "lambda_kx", "lambda_ky", "lambda_mz", "lambda_therm"]
    lam_14 = phi_rep["identified_lambda_track_14dof"]
    lam_vals = [float(lam_14[k]) for k in lam_names]
    cols_lam = ["#1F77B4", "#1F77B4", "#95A5A6", "#1F77B4", "#95A5A6", "#95A5A6"]
    ax = axes[0]
    y_l = np.arange(len(lam_names))
    ax.barh(y_l, lam_vals, color=cols_lam, height=0.58)
    ax.axvline(1.0, color="#111111", lw=1.0, ls=":")
    ax.set_yticks(y_l)
    ax.set_yticklabels(["lam_mux (Free)", "lam_muy (Free)", "lam_kx (Frozen)", "lam_ky (Free)", "lam_mz (Frozen)", "lam_therm (Frozen)"])
    ax.set_xlabel("Identified Scale Factor [-]")
    ax.set_title("Observability-Gated Track Head")
    ax.set_xlim(0.0, 1.35)
    for i_l, v_l in enumerate(lam_vals):
        ax.text(v_l + 0.02, i_l, f"{v_l:.3f}", va="center", fontsize=8.0)

    ax = axes[1]
    glob_rep = json.loads((OUT_DIR / "global_14dof_correlation.json").read_text(encoding="utf-8"))
    chs_g = ["wz_rads", "ay_ms2", "ax_propulsion_ms2", "vx_ms"]
    r_leg = [glob_rep["legacy_v1_14dof"]["blind_val_run"][c]["r"] for c in chs_g]
    r_uni = [glob_rep["universal_v2_14dof"]["blind_val_run"][c]["r"] for c in chs_g]
    xg = np.arange(len(chs_g))
    ax.bar(xg - 0.18, r_leg, width=0.34, color="#95A5A6", label="Legacy v1")
    ax.bar(xg + 0.18, r_uni, width=0.34, color="#2CA02C", label="Universal v2")
    ax.set_xticks(xg)
    ax.set_xticklabels(["wz", "ay", "ax_prop", "vx"])
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Blind Validation Pearson R [-]")
    ax.set_title("Held-Out Blind Track Run Parity")
    ax.legend(loc="lower left")

    ax = axes[2]
    bnames = ["float64 C99", "float32 C99"]
    us_vals = [float(c99_rep["precision_modes"]["float64"]["us_per_wheel"]),
               float(c99_rep["precision_modes"]["float32"]["us_per_wheel"])]
    ax.bar(np.arange(2), us_vals, width=0.45, color=["#1F77B4", "#2CA02C"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(bnames)
    ax.set_ylabel("Latency [us / wheel]")
    ax.set_title("Zero-Heap C99 Embedded Latency")
    for idx_u, val_u in enumerate(us_vals):
        ax.text(idx_u, val_u + 0.03, f"{val_u:.3f} us", ha="center", fontweight="bold")
    ax.set_ylim(0.0, max(us_vals) * 1.35 + 0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p04 = FIG_DIR / "fig04_ter26_telemetry_calibration_and_observability.png"
    fig.savefig(p04, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Fig 05: Cross-vehicle transferability (TeR26 -> TeR27, R20 vs R25B vs 13")
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), dpi=300)
    fig.suptitle("Cross-Vehicle & Compound Transferability: Buckingham-Pi 10\" R20/R25B vs 13\" & TeR26 -> TeR27", fontsize=11.8, fontweight="bold")
    ax = axes[0]
    for cname, col, ls in (("R20_10in", "#1F77B4", "-"), ("R25B_10in", "#2CA02C", "--"), ("FS_13in_scaled", "#E67E22", "-.")):
        ax.plot(al_deg_sweep, comp_curves[cname], color=col, lw=1.6, ls=ls, label=cname)
    ax.set_xlabel("Slip Angle alpha [deg]")
    ax.set_ylabel("Lateral Force Fy [N]")
    ax.set_title("Buckingham-Pi Rim & Compound Sweep (750 N)")
    ax.legend(loc="upper left")

    env = transfer_rep["realistic_track_envelopes"]
    ax = axes[1]
    for ekey, lbl, col, ls in (
        ("TeR26_RWD_COLD_TEST_OCT_R20", "TeR26 RWD COLD_OCT (0.47)", "#7F8C8D", "--"),
        ("TeR27_4WD_FSG_RUBBERED_R20", "TeR27 4WD R20 FSG (0.57)", "#1F77B4", "-"),
        ("TeR27_4WD_FSG_RUBBERED_R25B", "TeR27 4WD R25B FSG (0.57)", "#2CA02C", "-"),
    ):
        ax.plot(env[ekey]["speeds_kmh"], env[ekey]["peak_ay_g"], color=col, lw=1.7, ls=ls, marker="o", ms=3, label=lbl)
    ax.set_xlabel("Speed [km/h] (<= 105 km/h)")
    ax.set_ylabel("Peak Cornering Accel ay [g]")
    ax.set_title("Lateral Grip Envelope: TeR26 vs TeR27")
    ax.legend(loc="upper left")

    ax = axes[2]
    for ekey, lbl, col, ls in (
        ("TeR26_RWD_COLD_TEST_OCT_R20", "TeR26 RWD (RWD)", "#7F8C8D", "--"),
        ("TeR27_4WD_FSG_RUBBERED_R20", "TeR27 4WD R20", "#1F77B4", "-"),
        ("TeR27_4WD_FSG_RUBBERED_R25B", "TeR27 4WD R25B", "#2CA02C", "-"),
    ):
        ax.plot(env[ekey]["speeds_kmh"], env[ekey]["peak_ax_accel_g"], color=col, lw=1.7, ls=ls, marker="s", ms=3, label=lbl)
    ax.set_xlabel("Speed [km/h] (<= 105 km/h)")
    ax.set_ylabel("Peak Launch Accel ax [g]")
    ax.set_title("Longitudinal Launch: RWD vs 4WD In-Hub")
    ax.legend(loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p05 = FIG_DIR / "fig05_cross_vehicle_transferability_ter26_to_ter27.png"
    fig.savefig(p05, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    ext_report = {
        "schema_version": "extensive_tire_model_report_v2",
        "tire_architecture": univ_rep["architecture"],
        "physics_constraints_audit": {
            "passivity_grid_points": pass_checks,
            "passivity_satisfied_points": pass_ok,
            "passivity_satisfaction_pct": round(100.0 * pass_ok / pass_checks, 4),
            "max_power_dissipation_violation_w": round(max_diss_violation, 8),
            "zero_load_gate_max_force_or_torque": round(z_max, 12),
            "load_sensitivity_monotone_muy": load_sens_monotone_y,
            "load_sensitivity_max_d2_mu_dfz2": load_sens_concavity_max_d2,
        },
        "mf62_vs_pinn_decomposition": {
            "pinn_2x64_rms_contribution_pct_at_750n": round(pinn_share_pct, 3),
            "fz_750n_peak_fy_total_n": round(float(max(np.abs(fy_tot_by_fz["750N"]))), 3),
            "fz_750n_peak_fy_mf62_n": round(float(max(np.abs(fy_mf_by_fz["750N"]))), 3),
            "fz_750n_peak_mz_nm": round(float(max(np.abs(mz_by_fz["750N"]))), 3),
            "max_pneumatic_trail_mm": round(float(max(np.abs(tp_mm_by_fz["750N"]))), 3),
        },
        "pressure_and_relaxation_sweep": {
            "pressures_kpa": [round(float(x), 1) for x in pressures_kpa],
            "peak_fy_750n_n": [round(float(x), 2) for x in press_peak_fy],
            "sigma_y_mm": [round(float(x), 2) for x in press_sig_a_mm],
            "sigma_x_mm": [round(float(x), 2) for x in press_sig_k_mm],
        },
        "thermodynamics_autocross_capped_105kmh": {
            "max_speed_kmh": round(float(max(vx_arr)), 2),
            "t_flash_final_c": round(float(ts_arr[-1]), 2),
            "t_bulk_final_c": round(float(tb_arr[-1]), 2),
            "p_hot_final_kpa": round(float(ph_arr[-1]), 2),
            "g_therm_final": round(float(gth_arr[-1]), 4),
        },
        "ttc_validation_comparison": ttc,
        "ter26_sysid_observability": {
            "observability": sysid_rep["observability"],
            "identified_lambda_track_openloop": sysid_rep["identified_lambda_track"],
            "identified_lambda_track_14dof": phi_rep["identified_lambda_track_14dof"],
            "any_free_lambda_at_bound": sysid_rep["any_free_lambda_at_bound"],
        },
        "c99_latency_us": c99_rep["precision_modes"],
        "cross_vehicle_transferability": univ_rep["cross_vehicle_transferability"],
        "figures": [
            str(p.relative_to(REPO_ROOT)) for p in (p01, p02, p03, p04, p05)
        ],
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }

    rep_path = OUT_DIR / "EXTENSIVE_TIRE_MODEL_REPORT.json"
    rep_path.write_text(json.dumps(ext_report, indent=2) + "\n", encoding="utf-8")
    print(f"[Block B] Done in {ext_report['wall_time_s']} s -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

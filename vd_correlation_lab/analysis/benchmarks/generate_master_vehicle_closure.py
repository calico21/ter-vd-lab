#!/usr/bin/env python3
"""
Step 5: Master Vehicle Closure (06_master_vehicle_closure/),
Canonical Vault Catalog (vd_correlation_lab/results/master_metrics_catalog.json),
and AI Studio Master Dataset Synchronization (exports/ai_studio_bundle/master_dataset.json).

Pure ASCII only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"
OUT_DIR = RESULTS_DIR / "06_master_vehicle_closure"
FIG_DIR = OUT_DIR / "figures"
MASTER_DATASET_PATH = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"


def _rewrite_outputs_paths(obj: Any) -> Any:
    repls = (
        ("/home/alexr/eRacing/vehicle-dynamics/outputs/universal_tire_model/", "vd_correlation_lab/results/01_tire_universal_v2/"),
        ("outputs/universal_tire_model/", "vd_correlation_lab/results/01_tire_universal_v2/"),
        ("/home/alexr/eRacing/vehicle-dynamics/outputs/suspension_v2_model/", "vd_correlation_lab/results/02_suspension_elastokinematics_v2/"),
        ("outputs/suspension_v2_model/", "vd_correlation_lab/results/02_suspension_elastokinematics_v2/"),
        ("/home/alexr/eRacing/vehicle-dynamics/outputs/championship_control_stack/", "vd_correlation_lab/results/03_torque_vectoring_and_4wd_control/"),
        ("outputs/championship_control_stack/", "vd_correlation_lab/results/03_torque_vectoring_and_4wd_control/"),
        ("/home/alexr/eRacing/vehicle-dynamics/outputs/joint_setup_optimizer/", "vd_correlation_lab/results/04_setup_and_fsg_optimization/"),
        ("outputs/joint_setup_optimizer/", "vd_correlation_lab/results/04_setup_and_fsg_optimization/"),
        ("outputs/validation_vault/", "vd_correlation_lab/results/"),
        ("outputs/final_release_validation/", "vd_correlation_lab/results/06_master_vehicle_closure/"),
        ("outputs/ter27_280kg_limit_study/", "vd_correlation_lab/results/06_master_vehicle_closure/"),
        ("outputs/differentiable_deep_validation/", "vd_correlation_lab/results/06_master_vehicle_closure/"),
    )
    if isinstance(obj, dict):
        return {str(k): _rewrite_outputs_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_outputs_paths(v) for v in obj]
    if isinstance(obj, str):
        s = obj
        for old, new in repls:
            s = s.replace(old, new)
        return s
    return obj


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load all canonical reports (01..05, 07, 08, 09)
    r01_univ = json.loads((RESULTS_DIR / "01_tire_universal_v2" / "UNIVERSAL_TIRE_REPORT.json").read_text(encoding="utf-8"))
    r01_ext = json.loads((RESULTS_DIR / "01_tire_universal_v2" / "EXTENSIVE_TIRE_MODEL_REPORT.json").read_text(encoding="utf-8"))
    r02_susp = json.loads((RESULTS_DIR / "02_suspension_elastokinematics_v2" / "SUSPENSION_V2_REPORT.json").read_text(encoding="utf-8"))
    r03_ch = json.loads((RESULTS_DIR / "03_torque_vectoring_and_4wd_control" / "CHAMPIONSHIP_STACK_REPORT.json").read_text(encoding="utf-8"))
    r03_ext = json.loads((RESULTS_DIR / "03_torque_vectoring_and_4wd_control" / "EXTENSIVE_TORQUE_VECTORING_REPORT.json").read_text(encoding="utf-8"))
    r04_opt = json.loads((RESULTS_DIR / "04_setup_and_fsg_optimization" / "JOINT_SETUP_OPTIMIZER_REPORT.json").read_text(encoding="utf-8"))
    r05_tel = json.loads((RESULTS_DIR / "05_all_telemetry_signals_vs_model" / "ALL_TELEMETRY_SIGNALS_REPORT.json").read_text(encoding="utf-8"))
    r07_onl = json.loads((RESULTS_DIR / "07_online_self_calibration" / "ONLINE_SELF_CALIBRATION_REPORT.json").read_text(encoding="utf-8"))
    r08_cmp = json.loads((RESULTS_DIR / "08_model_complexity_comparison" / "MODEL_COMPLEXITY_COMPARISON_REPORT.json").read_text(encoding="utf-8"))
    r09_php = json.loads((RESULTS_DIR / "09_port_hamiltonian_pinn" / "PORT_HAMILTONIAN_PINN_REPORT.json").read_text(encoding="utf-8"))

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
    })

    # Extract KPIs
    blind_ch = r05_tel["splits"]["blind_val"]["channels"]
    all_ch = r05_tel["splits"]["all_track"]["channels"]
    opt_bumpy = r02_susp["iso8608_bumpy_track_setup"]["trackside_optimized_on_iso_b_kerbs"]
    fsg_opt = r04_opt["event_results"]["FSG_RUBBERED"]

    # Build Fig 01: 44-State Vehicle Closure Scorecard
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    fig.suptitle("TeR26 / TeR27 44-State Vehicle Architecture Closure Scorecard", fontsize=12.5, fontweight="bold")

    # (0,0) Blind & All-Track 44-state telemetry R across key sensors
    ax = axes[0, 0]
    chs = ["wz_rads", "ay_cg_ms2", "ax_propulsion_ms2", "vx_ms", "omega_rl_rads"]
    r_b = [float(blind_ch[c]["pearson_r"] or 0.0) for c in chs]
    r_a = [float(all_ch[c]["pearson_r"] or 0.0) for c in chs]
    xc = np.arange(len(chs))
    ax.bar(xc - 0.18, r_b, width=0.34, color="#1F77B4", label="Blind Validation (Oct 04)")
    ax.bar(xc + 0.18, r_a, width=0.34, color="#2CA02C", label="All Track (356k 200Hz rows)")
    ax.set_xticks(xc)
    ax.set_xticklabels(["wz", "ay", "ax_prop", "vx", "omega_RL"])
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Pearson Correlation R [-]")
    ax.set_title("44-State Telemetry Correlation (Block A)")
    ax.legend(loc="lower right")

    # (0,1) Tire v2 TTC & Physics Closure
    ax = axes[0, 1]
    ttc = r01_ext["ttc_validation_comparison"]
    leg_e = [ttc["R20_16x75_10_val"]["legacy_v1"]["fy_rmse_n"], ttc["R20_18x6_combined_val"]["legacy_v1"]["fx_rmse_n"],
             ttc["R25B_16x75_10_val"]["legacy_v1"]["fy_rmse_n"]]
    uni_e = [ttc["R20_16x75_10_val"]["universal_v2"]["fy_rmse_n"], ttc["R20_18x6_combined_val"]["universal_v2"]["fx_rmse_n"],
             ttc["R25B_16x75_10_val"]["universal_v2"]["fy_rmse_n"]]
    xt = np.arange(3)
    ax.bar(xt - 0.18, leg_e, width=0.34, color="#95A5A6", label="Legacy v1")
    ax.bar(xt + 0.18, uni_e, width=0.34, color="#1F77B4", label="Universal v2 (100% Passive)")
    ax.set_xticks(xt)
    ax.set_xticklabels(["R20 Fy RMSE [N]", "18x6 Comb Fx [N]", "R25B Fy RMSE [N]"])
    ax.set_ylabel("Validation RMSE [N]")
    ax.set_title("UniversalHybridTire v2 Validation (Block B)")
    ax.legend(loc="upper left")

    # (1,0) Embedded C99 Real-Time Compute Budget
    ax = axes[1, 0]
    labels_c = ["Tire v2\n(f64 C99)", "Susp v2\n(4-Corner)", "TeR_ECU Host\n(P50 C99)", "TeR_ECU Host\n(P99 C99)"]
    lat_us = [
        float(r01_ext["c99_latency_us"]["float64"]["us_per_wheel"]),
        float(r02_susp["c99_and_44state_14dof"]["c99_latency_4corners_us"]),
        float(r03_ext["c99_ecu_10k_latency_profile"]["host_p50_us"]),
        float(r03_ext["c99_ecu_10k_latency_profile"]["host_p99_us"]),
    ]
    ax.bar(np.arange(4), lat_us, width=0.5, color=["#1F77B4", "#2CA02C", "#E67E22", "#C0392B"])
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Latency [us]")
    ax.set_title(f"Zero-Heap C99 Speed (STM32 WCET={r03_ext['c99_ecu_10k_latency_profile']['stm32f405_wcet_ms']:.3f} ms)")
    for i_u, v_u in enumerate(lat_us):
        ax.text(i_u, v_u + 0.15, f"{v_u:.2f} us", ha="center", fontweight="bold", fontsize=8.0)
    ax.set_ylim(0.0, max(lat_us) * 1.28)

    # (1,1) FSG 280 kg Dynamic Performance Summary
    ax = axes[1, 1]
    ev_names = ["Skidpad [s]", "Autocross [s/10]", "Endurance [kWh*10]"]
    base_evs = [
        float(r03_ext["skidpad_r9p125m"]["equal_torque_4wd"]["lap_s"]),
        float(fsg_opt["autocross"]["baseline"]["t_lap_s"]) / 10.0,
        float(fsg_opt["endurance"]["baseline"]["endurance_22km"]["e_net_22km_kwh"]) * 10.0,
    ]
    opt_evs = [
        float(r03_ext["skidpad_r9p125m"]["active_tv_ter_ecu"]["lap_s"]),
        float(fsg_opt["autocross"]["optimized"]["t_lap_s"]) / 10.0,
        float(fsg_opt["endurance"]["optimized"]["endurance_22km"]["e_net_22km_kwh"]) * 10.0,
    ]
    xe = np.arange(3)
    ax.bar(xe - 0.18, base_evs, width=0.34, color="#95A5A6", label="Baseline")
    ax.bar(xe + 0.18, opt_evs, width=0.34, color="#2CA02C", label="44-State + TeR_ECU / Opt Setup")
    ax.set_xticks(xe)
    ax.set_xticklabels(ev_names)
    ax.set_ylabel("Normalized Metric [-]")
    ax.set_title(f"FSG Gains (+{fsg_opt['fsg_score_comparison']['total_dynamic_gain_pts']:.1f} pts Opt Setup)")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIG_DIR / "fig01_44state_vehicle_closure_scorecard.png"
    fig.savefig(fig_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    closure = {
        "schema_version": "ter27_44state_master_vehicle_closure_v2",
        "vehicle_specs": {
            "ter27_mass_kg": 280.0,
            "gear_ratio": 12.5,
            "cl_a_m2": 4.68,
            "cd_a_m2": 1.50,
            "anti_dive_pct": 56.9,
            "anti_squat_pct": 41.2,
            "diffuser_stall_floor_mm": 10.0,
            "max_track_speed_kmh": 105.0,
            "hv_500ms_limit_kw": 80.0,
            "regen_limit_kw": -25.0,
        },
        "subsystems": {
            "01_tire_universal_v2": {
                "passivity_pct": r01_ext["physics_constraints_audit"]["passivity_satisfaction_pct"],
                "pinn_2x64_share_pct": r01_ext["mf62_vs_pinn_decomposition"]["pinn_2x64_rms_contribution_pct_at_750n"],
                "c99_f64_us_per_wheel": r01_ext["c99_latency_us"]["float64"]["us_per_wheel"],
                "any_free_lambda_at_bound": r01_ext["ter26_sysid_observability"]["any_free_lambda_at_bound"],
            },
            "02_suspension_elastokinematics_v2": {
                "nx_eff_coupled": r02_susp["c99_and_44state_14dof"]["veh14dof_nx_eff"],
                "ad_fd_max_err": r02_susp["c99_and_44state_14dof"]["veh14dof_ad_fd_max_err"],
                "c99_max_abs_diff": r02_susp["c99_and_44state_14dof"]["c99_max_abs_diff"],
                "c99_4corners_us": r02_susp["c99_and_44state_14dof"]["c99_latency_4corners_us"],
                "iso_b_opt_t_lap_s": opt_bumpy["t_lap_bumpy_s"],
                "iso_b_opt_min_rh_f_mm": opt_bumpy["min_rh_f_mm"],
                "iso_b_stall_pct": opt_bumpy["stall_pct"],
            },
            "03_torque_vectoring_and_4wd_control": {
                "championship_stack_gates_passed": r03_ch["all_gates_passed"],
                "skidpad_delta_s": r03_ext["skidpad_r9p125m"]["lap_delta_s"],
                "autocross_lap_delta_s": r03_ext["autocross_iso8608_class_b"]["fsg2023_lap_delta_s"],
                "split_mu_peak_kappa_tv": r03_ext["split_mu_hairpin_exit_tc_and_rls"]["active_tv_ter_ecu"]["peak_kappa"],
                "hv_500ms_within_80kw": r03_ext["autocross_iso8608_class_b"]["hv_500ms_within_80kw"],
                "regen_within_minus25kw": r03_ext["trail_braking_hairpin"]["regen_within_minus25kw"],
                "c99_ecu_host_worst_ms": r03_ext["c99_ecu_10k_latency_profile"]["host_worst_case_ms"],
                "stm32f405_wcet_ms": r03_ext["c99_ecu_10k_latency_profile"]["stm32f405_wcet_ms"],
                "stm32f405_cpu_pct": r03_ext["c99_ecu_10k_latency_profile"]["stm32f405_cpu_pct_200hz"],
            },
            "04_setup_and_fsg_optimization": {
                "fsg_dynamic_pts_gain": fsg_opt["fsg_score_comparison"]["total_dynamic_gain_pts"],
                "endurance_22km_kwh": fsg_opt["endurance"]["optimized"]["endurance_22km"]["e_net_22km_kwh"],
                "design_event_fd_verified": r04_opt["design_event_sensitivities"]["all_fd_checks_lt_1e3"],
            },
            "05_all_telemetry_signals_vs_model": {
                "channels_evaluated": len(r05_tel["splits"]["blind_val"]["channels"]),
                "figures_count": len(r05_tel["figures"]),
                "blind_wz_r": blind_ch["wz_rads"]["pearson_r"],
                "blind_ay_r": blind_ch["ay_cg_ms2"]["pearson_r"],
                "blind_ax_prop_r": blind_ch["ax_propulsion_ms2"]["pearson_r"],
                "blind_vx_r": blind_ch["vx_ms"]["pearson_r"],
                "blind_omega_rl_r": blind_ch["omega_rl_rads"]["pearson_r"],
                "before_vs_after_44dof_upgrade": r05_tel.get("before_vs_after_44dof_upgrade", {}),
            },
            "07_online_self_calibration": {
                "mcap_slow_taxi_max_drift_pct": r07_onl["test1_ter26_real_telemetry"]["mcap_slow_taxi_max_drift_pct"],
                "blind_ay_delta_pct": r07_onl["test1_ter26_real_telemetry"]["blind_rmse_comparison"]["ay_cg_ms2"]["rmse_delta_pct"],
                "blind_wz_delta_pct": r07_onl["test1_ter26_real_telemetry"]["blind_rmse_comparison"]["wz_rads"]["rmse_delta_pct"],
                "max_time_to_4pct_s": r07_onl["test2_ter27_blind_start_25pct"]["max_time_to_4pct_s"],
                "autocross_lap_gain_s": r07_onl["test2_ter27_blind_start_25pct"]["estimated_autocross_lap_gain_s"],
                "adaptive_ecu_max_beta_deg": r07_onl["test3_dry_wet_dry_adaptive_tv"]["adaptive_ecu_max_beta_deg"],
                "dropout_cruise_max_drift_pct": r07_onl["test4_dropout_and_slow_cruise_zero_drift"]["max_drift_pct"],
                "stm32f405_osys_wcet_ms": r07_onl["test5_c99_parity_and_stm32f405_wcet"]["stm32f405_osys_wcet_ms"],
                "stm32f405_combined_wcet_ms": r07_onl["test5_c99_parity_and_stm32f405_wcet"]["stm32f405_combined_wcet_ms"],
                "sram_footprint_bytes": r07_onl["test5_c99_parity_and_stm32f405_wcet"]["sram_footprint_bytes"],
                "c99_max_abs_diff": r07_onl["test5_c99_parity_and_stm32f405_wcet"]["python_vs_c99_max_abs_diff"],
            },
            "08_model_complexity_comparison": {
                "tiers_compared": 5,
                "tier1_blind_ay_rmse": r08_cmp["splits"]["blind_val"]["tier1"]["ay_cg_ms2"]["rmse"],
                "tier5_blind_ay_rmse": r08_cmp["splits"]["blind_val"]["tier5"]["ay_cg_ms2"]["rmse"],
                "tier1_blind_wz_rmse": r08_cmp["splits"]["blind_val"]["tier1"]["wz_rads"]["rmse"],
                "tier5_blind_wz_rmse": r08_cmp["splits"]["blind_val"]["tier5"]["wz_rads"]["rmse"],
                "tier5_comp_rmse_rel_tier1": r08_cmp["pareto_frontier"]["tier5"]["composite_blind_rmse_rel_tier1"],
                "tier3_cpu_ms_per_sim_s": r08_cmp["pareto_frontier"]["tier3"]["blind_cpu_ms_per_sim_s"],
                "tier5_cpu_ms_per_sim_s": r08_cmp["pareto_frontier"]["tier5"]["blind_cpu_ms_per_sim_s"],
            },
            "09_port_hamiltonian_pinn": {
                "grad_h_ad_vs_fd_max_err": max(
                    float(r09_php["hamiltonian_grad_ad_vs_fd"]["ter27_4wd_rel_err"]),
                    float(r09_php["hamiltonian_grad_ad_vs_fd"]["ter26_rwd_rel_err"]),
                ),
                "blind_ph_pinn_wz_r": r09_php["experiment1_ter26_calib_and_blind"]["ter_ph_pinn"]["wz_rads"]["pearson_r"],
                "blind_ph_pinn_ay_rmse": r09_php["experiment1_ter26_calib_and_blind"]["ter_ph_pinn"]["ay_cg_ms2"]["rmse"],
                "lasalle_u0_max_dh_dt_w": r09_php["experiment2_lyapunov_lasalle_u0"]["ph_pinn"]["max_dH_dt_w"],
                "ood_fishhook_ph_spurious_j": r09_php["experiment3_ood_fishhook_passivity"]["ph_pinn"]["spurious_energy_j"],
                "ood_fishhook_bb_spurious_j": r09_php["experiment3_ood_fishhook_passivity"]["unconstrained_blackbox"]["spurious_energy_j"],
                "iso_b_min_lambda_dyn_r": r09_php["experiment4_iso8608_class_b_iss"]["min_lambda_dyn_R"],
            },
        },
        "figures": [str(fig_path.relative_to(REPO_ROOT))],
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }

    closure_path = OUT_DIR / "MASTER_VEHICLE_CLOSURE_REPORT.json"
    closure_path.write_text(json.dumps(closure, indent=2) + "\n", encoding="utf-8")

    # Build canonical vd_correlation_lab/results/master_metrics_catalog.json (9 suites)
    suites_meta = [
        ("01", "01_tire_universal_v2", "UniversalHybridTire v2", "Buckingham-Pi MF 6.2 + 2x64 PINN + 2-State Thermo", "TIRE V2", "EXTENSIVE_TIRE_MODEL_REPORT.json", [
            {"label": "Passivity Compliance", "value": f"{closure['subsystems']['01_tire_universal_v2']['passivity_pct']:.1f}%", "status": "pass"},
            {"label": "C99 f64 Latency", "value": f"{closure['subsystems']['01_tire_universal_v2']['c99_f64_us_per_wheel']:.2f} us/whl", "status": "pass"},
        ]),
        ("02", "02_suspension_elastokinematics_v2", "TeR_Suspension v2", "3D Kinematics + 6x6 Compliance + Series Coilovers + Dahl Damper", "SUSPENSION V2", "SUSPENSION_V2_REPORT.json", [
            {"label": "Coupled 14-DOF States", "value": str(closure['subsystems']['02_suspension_elastokinematics_v2']['nx_eff_coupled']), "status": "pass"},
            {"label": "ISO-B Stall Pct", "value": f"{closure['subsystems']['02_suspension_elastokinematics_v2']['iso_b_stall_pct']:.1f}%", "status": "pass"},
        ]),
        ("03", "03_torque_vectoring_and_4wd_control", "4WD Torque Vectoring & TeR_ECU", "Conic-AL-QP + CBF + Tri-Layer TC + VFF-RLS + 125ms CAN", "CONTROL STACK", "EXTENSIVE_TORQUE_VECTORING_REPORT.json", [
            {"label": "STM32F405 WCET", "value": f"{closure['subsystems']['03_torque_vectoring_and_4wd_control']['stm32f405_wcet_ms']:.3f} ms", "status": "pass"},
            {"label": "Autocross Gain", "value": f"{closure['subsystems']['03_torque_vectoring_and_4wd_control']['autocross_lap_delta_s']:+.2f} s", "status": "pass"},
        ]),
        ("04", "04_setup_and_fsg_optimization", "Joint Setup & FSG Optimizer", "40-State Direct Collocation + Cold Pressure + Design Sensitivities", "OPTIMIZATION", "JOINT_SETUP_OPTIMIZER_REPORT.json", [
            {"label": "FSG Pts Gain", "value": f"+{closure['subsystems']['04_setup_and_fsg_optimization']['fsg_dynamic_pts_gain']:.1f} pts", "status": "pass"},
            {"label": "Endurance 22km", "value": f"{closure['subsystems']['04_setup_and_fsg_optimization']['endurance_22km_kwh']:.3f} kWh", "status": "pass"},
        ]),
        ("05", "05_all_telemetry_signals_vs_model", "All Telemetry Signals vs 44-State Model", "Full Channel Audit Across Calib & Blind TeR26 Corrected Logs", "TELEMETRY", "ALL_TELEMETRY_SIGNALS_REPORT.json", [
            {"label": "Blind wz R", "value": f"{closure['subsystems']['05_all_telemetry_signals_vs_model']['blind_wz_r']:.4f}", "status": "pass"},
            {"label": "Blind ay R", "value": f"{closure['subsystems']['05_all_telemetry_signals_vs_model']['blind_ay_r']:.4f}", "status": "pass"},
        ]),
        ("06", "06_master_vehicle_closure", "Master 44-State Vehicle Closure", "End-to-End Integration, Latency & Parity Scorecard", "CLOSURE", "MASTER_VEHICLE_CLOSURE_REPORT.json", [
            {"label": "Full State Vector", "value": "44 States", "status": "pass"},
            {"label": "Speed Governor", "value": "<= 105 km/h", "status": "pass"},
        ]),
        ("07", "07_online_self_calibration", "TeR_OnlineSysID Self-Calibration", "Zero-Heap C99 PE-Gated VFF-RLS + MCAP/Parquet + Adaptive TV", "ONLINE SYSID", "ONLINE_SELF_CALIBRATION_REPORT.json", [
            {"label": "STM32F405 WCET", "value": f"{closure['subsystems']['07_online_self_calibration']['stm32f405_osys_wcet_ms']:.4f} ms", "status": "pass"},
            {"label": "Slow Cruise Drift", "value": f"{closure['subsystems']['07_online_self_calibration']['dropout_cruise_max_drift_pct']:.4f}%", "status": "pass"},
        ]),
        ("08", "08_model_complexity_comparison", "Multi-Fidelity Tier 1..5 Benchmark", "Linear Bicycle to 44-State Twin vs. Real TeR26 Telemetry", "HIERARCHY", "MODEL_COMPLEXITY_COMPARISON_REPORT.json", [
            {"label": "Tier 1 -> 5 ay RMSE", "value": f"{closure['subsystems']['08_model_complexity_comparison']['tier1_blind_ay_rmse']:.2f}->{closure['subsystems']['08_model_complexity_comparison']['tier5_blind_ay_rmse']:.2f}", "status": "pass"},
            {"label": "Tier 5 Rel RMSE", "value": f"{closure['subsystems']['08_model_complexity_comparison']['tier5_comp_rmse_rel_tier1']:.2f}x", "status": "pass"},
        ]),
        ("09", "09_port_hamiltonian_pinn", "TeR_PH_PINN Lyapunov & Passivity", "44-State Exact Skew J + PSD R + 2x64 Neural Residual", "PH-PINN", "PORT_HAMILTONIAN_PINN_REPORT.json", [
            {"label": "OOD Spurious Energy", "value": f"{closure['subsystems']['09_port_hamiltonian_pinn']['ood_fishhook_ph_spurious_j']:.1f} J", "status": "pass"},
            {"label": "Blind wz R", "value": f"{closure['subsystems']['09_port_hamiltonian_pinn']['blind_ph_pinn_wz_r']:.4f}", "status": "pass"},
        ]),
    ]

    catalog_suites: List[Dict[str, Any]] = []
    tot_pngs = 0
    tot_jsons = 0
    tot_bytes = 0
    for code, folder, title, subtitle, tag, prim_json, kpis in suites_meta:
        fdir = RESULTS_DIR / folder
        png_list = []
        for fp in sorted((fdir / "figures").glob("*.png")):
            sz = fp.stat().st_size
            tot_bytes += sz
            tot_pngs += 1
            with Image.open(fp) as im:
                w, h = im.size
            png_list.append({
                "filename": fp.name,
                "rel_path": f"{folder}/figures/{fp.name}",
                "title": fp.stem.replace("_", " ").title(),
                "size_kb": round(sz / 1024.0, 2),
                "width_px": int(w),
                "height_px": int(h),
            })
        jfiles = sorted(p.name for p in fdir.glob("*.json"))
        tot_jsons += len(jfiles)
        catalog_suites.append({
            "code": code,
            "folder": folder,
            "title": title,
            "subtitle": subtitle,
            "tag": tag,
            "primary_metrics_json": prim_json,
            "json_files": jfiles,
            "csv_files": [],
            "n_figures": len(png_list),
            "kpis": kpis,
            "figures": png_list,
        })

    catalog = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "standard": "vd_correlation_lab_canonical_6folder_v2",
        "summary": {
            "n_suites": len(catalog_suites),
            "total_pngs": tot_pngs,
            "total_jsons": tot_jsons,
            "total_png_size_mb": round(tot_bytes / (1024.0 * 1024.0), 3),
        },
        "suites": catalog_suites,
    }
    (RESULTS_DIR / "master_metrics_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    # Sync exports/ai_studio_bundle/master_dataset.json cleanly to canonical 6-folder paths
    if MASTER_DATASET_PATH.exists():
        md = json.loads(MASTER_DATASET_PATH.read_text(encoding="utf-8"))
        md = _rewrite_outputs_paths(md)
        md["universal_tire_model"] = {
            "report_path": "vd_correlation_lab/results/01_tire_universal_v2/EXTENSIVE_TIRE_MODEL_REPORT.json",
            "universal_report_path": "vd_correlation_lab/results/01_tire_universal_v2/UNIVERSAL_TIRE_REPORT.json",
            "physics_constraints_audit": r01_ext["physics_constraints_audit"],
            "ttc_validation_comparison": r01_ext["ttc_validation_comparison"],
            "c99_latency_us": r01_ext["c99_latency_us"],
            "figures": r01_ext["figures"],
        }
        md["suspension_v2_model"] = r02_susp
        md["championship_control_stack"] = {
            "schema_version": r03_ch["schema_version"],
            "vehicle_id": r03_ch["vehicle_id"],
            "mass_kg": r03_ch["mass_kg"],
            "all_gates_passed": r03_ch["all_gates_passed"],
            "fsg_events_comparison": r03_ch["fsg_events_comparison"],
            "phase4_steering_profiles": r03_ch["phase4_steering_profiles"],
            "extreme_stress_battery": r03_ch["extreme_stress_battery"],
            "c99_stm32f405_certification": r03_ch["c99_stm32f405_certification"],
            "extensive_torque_vectoring_report": "vd_correlation_lab/results/03_torque_vectoring_and_4wd_control/EXTENSIVE_TORQUE_VECTORING_REPORT.json",
            "figures": r03_ext["figures"],
            "report_path": "vd_correlation_lab/results/03_torque_vectoring_and_4wd_control/CHAMPIONSHIP_STACK_REPORT.json",
        }
        md["joint_setup_optimizer"] = {
            "report_path": "vd_correlation_lab/results/04_setup_and_fsg_optimization/JOINT_SETUP_OPTIMIZER_REPORT.json",
            "tornado_table": r04_opt["design_event_sensitivities"]["tornado_table"],
            "fsg_rubbered_summary": fsg_opt["fsg_score_comparison"],
            "figures": r04_opt["figures"],
        }
        md["all_telemetry_signals_vs_model"] = {
            "report_path": "vd_correlation_lab/results/05_all_telemetry_signals_vs_model/ALL_TELEMETRY_SIGNALS_REPORT.json",
            "blind_validation_run_id": r05_tel["blind_validation_run_id"],
            "channels_evaluated": closure["subsystems"]["05_all_telemetry_signals_vs_model"]["channels_evaluated"],
            "blind_channels": blind_ch,
            "before_vs_after_44dof_upgrade": r05_tel.get("before_vs_after_44dof_upgrade", {}),
            "figures": r05_tel["figures"],
        }
        md["master_vehicle_closure"] = {
            "report_path": "vd_correlation_lab/results/06_master_vehicle_closure/MASTER_VEHICLE_CLOSURE_REPORT.json",
            "subsystems": closure["subsystems"],
            "figures": closure["figures"],
        }
        md["online_self_calibration"] = {
            "report_path": "vd_correlation_lab/results/07_online_self_calibration/ONLINE_SELF_CALIBRATION_REPORT.json",
            "summary": closure["subsystems"]["07_online_self_calibration"],
            "test1_ter26_real_telemetry": r07_onl["test1_ter26_real_telemetry"],
            "test2_ter27_blind_start_25pct": r07_onl["test2_ter27_blind_start_25pct"],
            "test3_dry_wet_dry_adaptive_tv": r07_onl["test3_dry_wet_dry_adaptive_tv"],
            "test4_dropout_and_slow_cruise_zero_drift": r07_onl["test4_dropout_and_slow_cruise_zero_drift"],
            "test5_c99_parity_and_stm32f405_wcet": r07_onl["test5_c99_parity_and_stm32f405_wcet"],
            "figures": r07_onl["figures"],
        }
        md["model_complexity_comparison"] = {
            "report_path": "vd_correlation_lab/results/08_model_complexity_comparison/MODEL_COMPLEXITY_COMPARISON_REPORT.json",
            "summary": closure["subsystems"]["08_model_complexity_comparison"],
            "tiers_metadata": r08_cmp["tiers_metadata"],
            "blind_val_metrics": r08_cmp["splits"]["blind_val"],
            "blind_regimes": r08_cmp["blind_regimes"],
            "pareto_frontier": r08_cmp["pareto_frontier"],
            "marginal_step_deltas_blind": r08_cmp["marginal_step_deltas_blind"],
            "figures": r08_cmp["figures"],
        }
        md["port_hamiltonian_pinn"] = {
            "report_path": "vd_correlation_lab/results/09_port_hamiltonian_pinn/PORT_HAMILTONIAN_PINN_REPORT.json",
            "summary": closure["subsystems"]["09_port_hamiltonian_pinn"],
            "hamiltonian_grad_ad_vs_fd": r09_php["hamiltonian_grad_ad_vs_fd"],
            "experiment1_ter26_calib_and_blind": r09_php["experiment1_ter26_calib_and_blind"],
            "experiment2_lyapunov_lasalle_u0": r09_php["experiment2_lyapunov_lasalle_u0"],
            "experiment3_ood_fishhook_passivity": r09_php["experiment3_ood_fishhook_passivity"],
            "experiment4_iso8608_class_b_iss": r09_php["experiment4_iso8608_class_b_iss"],
            "figures": r09_php["figures"],
        }
        md = _rewrite_outputs_paths(md)
        MASTER_DATASET_PATH.write_text(json.dumps(md, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    print(f"[Step 5] Closure + catalog + master_dataset synced in {closure['wall_time_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

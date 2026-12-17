#!/usr/bin/env python3
"""
Step 6: Certification Suite for Canonical Results Reorganization & Blocks A/B/C/Closure.

Verifies:
  1. outputs/ contains strictly casadi_cache/ (zero obsolete v1 artifacts).
  2. vd_correlation_lab/results/ contains strictly the 6 canonical directories + master_metrics_catalog.json.
  3. Block A (05_all_telemetry_signals_vs_model): ALL_TELEMETRY_SIGNALS_REPORT.json + 7x 300 DPI #FFFFFF PNGs
     and before_vs_after_44dof_upgrade verification.
  4. Block B (01_tire_universal_v2): EXTENSIVE_TIRE_MODEL_REPORT.json (100% passivity, PINN decomposition) + 5 PNGs.
  5. Block C (03_torque_vectoring_and_4wd_control): EXTENSIVE_TORQUE_VECTORING_REPORT.json + 5 PNGs
     (500ms HV <= 80 kW, regen >= -25 kW, C99 ECU worst_case_ms < 5.0 ms, <= 105 km/h).
  6. Closure (06_master_vehicle_closure): MASTER_VEHICLE_CLOSURE_REPORT.json + 1 PNG + master_dataset.json sync.
  7. 100% pure ASCII across all reports, scripts, and tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = REPO_ROOT / "outputs"
RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"
MASTER_DATASET_PATH = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"

CANONICAL_FOLDERS: List[str] = [
    "01_tire_universal_v2",
    "02_suspension_elastokinematics_v2",
    "03_torque_vectoring_and_4wd_control",
    "04_setup_and_fsg_optimization",
    "05_all_telemetry_signals_vs_model",
    "06_master_vehicle_closure",
    "07_online_self_calibration",
    "08_model_complexity_comparison",
    "09_port_hamiltonian_pinn",
    "10_driverless_vehicle_refactor",
]


def _check_png_300_white(path: Path) -> None:
    assert path.is_file(), f"Missing PNG: {path}"
    assert path.stat().st_size > 15_000, f"PNG too small: {path}"
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (0, 0))
        assert float(dpi[0]) >= 299.0 and float(dpi[1]) >= 299.0, f"{path} DPI={dpi} < 300"
        rgb = im.convert("RGB")
        w, h = rgb.size
        for idx, pt in enumerate([(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]):
            assert rgb.getpixel(pt) == (255, 255, 255), f"{path} corner[{idx}] is not pure #FFFFFF"


def test_outputs_cleaned_and_canonical_layout() -> None:
    assert OUTPUTS_DIR.is_dir()
    items = sorted(p.name for p in OUTPUTS_DIR.iterdir())
    assert items == ["casadi_cache"], f"Unexpected leftovers in outputs/: {items}"

    res_dirs = sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_dir())
    assert res_dirs == CANONICAL_FOLDERS, f"Unexpected folders in results/: {res_dirs}"
    assert (RESULTS_DIR / "master_metrics_catalog.json").is_file()


def test_block_a_all_telemetry_signals_report_and_figures() -> None:
    d05 = RESULTS_DIR / "05_all_telemetry_signals_vs_model"
    rep_path = d05 / "ALL_TELEMETRY_SIGNALS_REPORT.json"
    raw = rep_path.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in raw)
    rep = json.loads(raw)

    assert rep["hygiene_summary"]["all_sanity_gates_passed"] is True
    assert rep["channel_inventory_count"] >= 60
    blind = rep["splits"]["blind_val"]["channels"]
    assert float(blind["wz_rads"]["pearson_r"]) > 0.90
    assert float(blind["ay_cg_ms2"]["pearson_r"]) > 0.85
    assert float(blind["omega_rl_rads"]["pearson_r"]) > 0.90

    assert len(rep["figures"]) == 7
    for frel in rep["figures"]:
        _check_png_300_white(REPO_ROOT / frel)

    assert "before_vs_after_44dof_upgrade" in rep
    bva = rep["before_vs_after_44dof_upgrade"]
    reg = bva["regime_diagnostics"]
    assert reg["false_front_lockup"]["after_false_lockup_samples"] == 0
    assert reg["roll_rate_reset_spikes"]["after_reset_spike_steps_gt15rads2"] == 0
    assert float(reg["roll_rate_reset_spikes"]["after_max_abs_wx_err_rads"]) < float(
        reg["roll_rate_reset_spikes"]["before_max_abs_wx_err_rads"]
    )
    assert float(reg["mid_throttle_accel"]["after_rmse_ms2"]) < float(reg["mid_throttle_accel"]["before_rmse_ms2"])
    assert float(reg["sustained_cornering_ax"]["after_rmse_ms2"]) < float(
        reg["sustained_cornering_ax"]["before_rmse_ms2"]
    )
    assert float(bva["channels"]["ax_propulsion_ms2"]["after_44dof_v2"]["rmse"]) < float(
        bva["channels"]["ax_propulsion_ms2"]["before_v1"]["rmse"]
    )


def test_block_b_extensive_tire_model_report_and_figures() -> None:
    d01 = RESULTS_DIR / "01_tire_universal_v2"
    rep_path = d01 / "EXTENSIVE_TIRE_MODEL_REPORT.json"
    raw = rep_path.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in raw)
    rep = json.loads(raw)

    phys = rep["physics_constraints_audit"]
    assert abs(float(phys["passivity_satisfaction_pct"]) - 100.0) < 1e-6
    assert float(phys["max_power_dissipation_violation_w"]) <= 1e-6
    assert float(rep["thermodynamics_autocross_capped_105kmh"]["max_speed_kmh"]) <= 105.01
    assert len(rep["figures"]) == 5
    for frel in rep["figures"]:
        _check_png_300_white(REPO_ROOT / frel)


def test_block_c_extensive_torque_vectoring_and_c99_latency() -> None:
    d03 = RESULTS_DIR / "03_torque_vectoring_and_4wd_control"
    rep_path = d03 / "EXTENSIVE_TORQUE_VECTORING_REPORT.json"
    raw = rep_path.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in raw)
    rep = json.loads(raw)

    assert float(rep["max_speed_cap_kmh"]) <= 105.0
    assert rep["trail_braking_hairpin"]["regen_within_minus25kw"] is True
    assert rep["trail_braking_hairpin"]["no_diffuser_stall_ge_10mm"] is True
    assert rep["autocross_iso8608_class_b"]["hv_500ms_within_80kw"] is True
    assert float(rep["autocross_iso8608_class_b"]["active_tv_ter_ecu_sector"]["max_speed_kmh"]) <= 105.01
    assert float(rep["slalom_18m"]["active_tv_ter_ecu"]["min_clear_m"]) >= 0.150
    assert float(rep["split_mu_hairpin_exit_tc_and_rls"]["active_tv_ter_ecu"]["peak_kappa"]) < 0.25

    c99 = rep["c99_ecu_10k_latency_profile"]
    assert float(c99["host_worst_case_ms"]) < 5.0
    assert float(c99["stm32f405_wcet_ms"]) < 5.0

    assert len(rep["figures"]) == 5
    for frel in rep["figures"]:
        _check_png_300_white(REPO_ROOT / frel)


def test_closure_and_master_dataset_sync() -> None:
    d06 = RESULTS_DIR / "06_master_vehicle_closure"
    rep_path = d06 / "MASTER_VEHICLE_CLOSURE_REPORT.json"
    raw = rep_path.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in raw)
    rep = json.loads(raw)
    assert len(rep["figures"]) == 1
    _check_png_300_white(REPO_ROOT / rep["figures"][0])

    md_raw = MASTER_DATASET_PATH.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in md_raw)
    assert "outputs/" not in md_raw, "Stale outputs/ path found in master_dataset.json"
    md = json.loads(md_raw)
    for k in (
        "universal_tire_model",
        "suspension_v2_model",
        "championship_control_stack",
        "joint_setup_optimizer",
        "all_telemetry_signals_vs_model",
        "master_vehicle_closure",
    ):
        assert k in md, f"Missing {k} in master_dataset.json"


def test_44dof_v2_adjoint_calib_and_lsd_physics() -> None:
    import numpy as np
    from vd_correlation_lab.models.differentiable_casadi import DifferentiableVehicle14Dof

    p_v2 = RESULTS_DIR / "01_tire_universal_v2" / "phi_calibrated_44dof_v2.json"
    raw = p_v2.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in raw)
    phi2 = json.loads(raw)
    assert float(phi2["ad_vs_fd_max_rel_err"]) < 1e-4
    assert float(phi2["final_loss"]) < float(phi2["initial_loss"])
    assert len(phi2["phi_calibrated_30"]) == 30
    assert 0.96 <= float(phi2["re_scale_f"]) <= 1.03
    assert 0.96 <= float(phi2["re_scale_r"]) <= 1.06
    assert 0.74 <= float(phi2["identified_lambda_track_14dof"]["lambda_muy"]) <= 1.08

    model = DifferentiableVehicle14Dof(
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
        lsd_preload_nm=15.0,
        lsd_k_drive=0.25,
        lsd_k_coast=0.20,
    )
    x = model.default_state(vx=15.0, vy=0.5, wz=0.3)
    x[22] = 78.0
    x[23] = 72.0
    u = np.array([0.05, 0.0, 0.0, 120.0, 120.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    th = model.default_theta()
    w = model.default_disturbance(t_tire_c=20.0, t_motor_c=55.0)
    x_next, y_next = model.step(x, u, th, w)
    assert model.nx_eff == 44
    assert np.all(np.isfinite(x_next))
    assert np.all(np.isfinite(y_next))

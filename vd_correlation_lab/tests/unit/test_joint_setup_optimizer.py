"""
Unit and Integration Tests for Joint Minimum-Time Setup, Cold-Pressure & Trajectory Optimizer
and FSG Design Event Sensitivity Engine (TeR27 40-State 14-DOF + UniversalHybridTire v2).

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from vd_correlation_lab.optimization.joint_setup_trajectory_optimizer import (
    SETUP_KEYS,
    verify_setup_on_40state_14dof,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_event_optimization_convergence_constraints_and_improvements() -> None:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization"
    ev_path = out_dir / "event_optimization_results.json"
    assert ev_path.is_file()
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))

    for regime in ("FSG_RUBBERED", "COLD_TEST_OCT"):
        reg = ev_data[regime]
        for ev_name in ("skidpad", "autocross", "endurance"):
            base = reg[ev_name]["baseline"]
            opt = reg[ev_name]["optimized"]
            assert base["converged"] is True, f"{regime} {ev_name} baseline did not converge"
            assert opt["converged"] is True, f"{regime} {ev_name} optimized did not converge"
            assert opt["t_lap_s"] < base["t_lap_s"], f"{regime} {ev_name} optimal did not improve lap time"

            # Hard physical constraints
            assert opt["min_rh_f_mm"] >= 10.0 - 1e-3, f"{regime} {ev_name} violated 10mm anti-stall"
            assert opt["min_clear_m"] >= 0.150 - 1e-3, f"{regime} {ev_name} violated 0.150m cone margin"
            assert opt["max_hv_kw"] <= 80.0 + 0.2
            assert opt["max_regen_kw"] <= 25.0 + 0.2
            assert opt["max_speed_kmh"] <= 105.5
            for k in SETUP_KEYS:
                assert k in opt["setup_opt"] and math.isfinite(opt["setup_opt"][k])

        # Endurance 22 km <= 3.50 kWh budget
        e22 = reg["endurance"]["optimized"]["endurance_22km"]
        assert e22["e_net_22km_kwh"] <= 3.50 + 1e-3
        assert reg["fsg_score_comparison"]["total_dynamic_gain_pts"] > 0.0


def test_design_event_sensitivities_fd_parity_and_40state_check() -> None:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization"
    sens_path = out_dir / "design_event_sensitivities.json"
    assert sens_path.is_file()
    sens = json.loads(sens_path.read_text(encoding="utf-8"))

    assert sens["all_fd_checks_lt_1e3"] is True
    for chk in sens["fd_verification"]:
        assert chk["passed_lt_1e3"] is True and chk["rel_err"] < 1e-3
    assert len(sens["tornado_table"]) == 8

    # Live 40-state DifferentiableVehicle14Dof check on Autocross optimal setup
    ev_data = json.loads((out_dir / "event_optimization_results.json").read_text(encoding="utf-8"))
    auto_opt_setup = ev_data["FSG_RUBBERED"]["autocross"]["optimized"]["setup_opt"]
    ver = verify_setup_on_40state_14dof(auto_opt_setup, grip_profile="FSG_RUBBERED", t_init_c=38.0, include_braking=True)
    assert ver["nx_eff"] == 40
    assert ver["states_finite"] is True
    assert ver["min_rh_f_mm_40state"] >= 10.0


def test_setup_optimizer_report_figures_master_sync_and_ascii() -> None:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization"
    rep_path = out_dir / "JOINT_SETUP_OPTIMIZER_REPORT.json"
    assert rep_path.is_file()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    for fig_rel in rep["figures"]:
        fp = REPO_ROOT / fig_rel
        assert fp.is_file() and fp.stat().st_size > 10000

    master = json.loads((REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json").read_text(encoding="utf-8"))
    assert "joint_setup_optimizer" in master
    assert len(master["joint_setup_optimizer"]["tornado_table"]) == 8

    for py_rel in (
        "vd_correlation_lab/optimization/joint_setup_trajectory_optimizer.py",
        "vd_correlation_lab/optimization/fsg_event_optimizers.py",
        "vd_correlation_lab/optimization/design_event_sensitivity.py",
        "vd_correlation_lab/analysis/benchmarks/generate_setup_optimizer_report.py",
        "vd_correlation_lab/tests/unit/test_joint_setup_optimizer.py",
    ):
        raw = (REPO_ROOT / py_rel).read_bytes()
        assert all(b <= 127 for b in raw), f"Non-ASCII byte found in {py_rel}"

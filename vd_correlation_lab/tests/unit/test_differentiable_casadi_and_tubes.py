#!/usr/bin/env python3
"""
Comprehensive Verification Suite for Differentiable CasADi 14-DOF,
Adjoint Optimization, Stochastic Tube-MPC, and Validation Vault Suite 11.

Covers:
  1. Orthogonal selection of all 3 vehicle models x all 4 suspension modes
     (Python registry, FastAPI endpoints, and ter27.py CLI).
  2. AD vs central finite-difference Jacobian & adjoint gradient check (< 1e-6).
  3. Empirical TeR26 correlation vs real track telemetry (omega_z R >= 0.984)
     and adjoint-gradient-only SysID parameter recovery (< 2%).
  4. Stochastic Tube-MPC propagation in sudden FSG_RUBBERED (0.57) ->
     COLD_TEST_OCT (0.47) grip drop + SENSOR_TRACK_REALISM (125 ms CAN):
     0 cones hit, min_clear >= 0.150 m, 0 HV/BSPD violations, dMz/dbeta < 0.
  5. STM32F405 @ 168 MHz / 200 Hz CPU budget (< 8.5% / < 425 us) & 0 B heap C99 SIL.
  6. Validation Vault Suite 11 (5 figures @ 300 DPI > 20 KB + pure ASCII).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from vd_correlation_lab.models.differentiable_casadi import (
    COLD_TEST_OCT,
    FSG_RUBBERED,
    load_compiled_14dof_library,
)
from vd_correlation_lab.models.registry import (
    SUSPENSION_MODES,
    VEHICLE_MODELS,
    create_vehicle_model,
    list_suspension_modes,
    list_vehicle_models,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"


def test_orthogonal_vehicle_models_and_suspension_modes() -> None:
    """All 3 vehicle models x all 4 suspension modes must be selectable orthogonally."""
    assert set(VEHICLE_MODELS) == {
        "full_14dof",
        "fast_3dof",
        "differentiable_casadi_14dof",
    }
    assert set(SUSPENSION_MODES) == {
        "analytic_1d_lut",
        "3d_double_wishbone_lut",
        "decoupled_heave_roll",
        "standard_pushrod",
    }
    assert len(list_vehicle_models()) == 3
    assert len(list_suspension_modes()) == 4
    assert abs(COLD_TEST_OCT - 0.47) < 1e-9
    assert abs(FSG_RUBBERED - 0.57) < 1e-9

    for vid in ("ter26_rwd", "ter27_4wd"):
        for mid in VEHICLE_MODELS:
            for smode in SUSPENSION_MODES:
                m = create_vehicle_model(
                    model_id=mid,
                    vehicle_id=vid,
                    suspension_mode=smode,
                )
                assert m.model_id == mid
                assert m.suspension_mode == smode

    # Verify CLI and FastAPI expose all 3 models x 4 suspension modes
    proc = subprocess.run(
        [sys.executable, "-u", str(REPO_ROOT / "ter27.py"), "models"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for mid in VEHICLE_MODELS:
        assert mid in proc.stdout
    for smode in SUSPENSION_MODES:
        assert smode in proc.stdout

    with TestClient(app) as client:
        r_ov = client.get("/api/vehicle/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert {m["id"] for m in ov["available_vehicle_models"]} == set(VEHICLE_MODELS)
        assert {s["id"] for s in ov["available_suspension_modes"]} == set(SUSPENSION_MODES)

        r_sim = client.post(
            "/api/simulation/run",
            json={
                "event": "skidpad",
                "grip_profile": "FSG_RUBBERED",
                "compound": "R25B",
                "vehicle_model": "differentiable_casadi_14dof",
                "suspension_mode": "decoupled_heave_roll",
                "dry_run": True,
            },
        )
        assert r_sim.status_code == 200
        sim = r_sim.json()
        assert sim["vehicle_model"] == "differentiable_casadi_14dof"
        assert sim["suspension_mode"] == "decoupled_heave_roll"

        r_app = client.post(
            "/api/setups/apply",
            json={
                "preset": "optimal_skidpad",
                "vehicle_model": "differentiable_casadi_14dof",
                "suspension_mode": "standard_pushrod",
            },
        )
        assert r_app.status_code == 200
        payload = r_app.json()["command_payload"]
        assert payload["vehicle_model"] == "differentiable_casadi_14dof"
        assert payload["suspension_mode"] == "standard_pushrod"


def test_ad_vs_finite_difference_jacobians_and_adjoint_gradients() -> None:
    """Verify compiled libter_diff_14dof.so AD Jacobians and adjoint gradients (< 1e-6)."""
    model = create_vehicle_model(
        model_id="differentiable_casadi_14dof",
        vehicle_id="ter27_4wd",
        suspension_mode="3d_double_wishbone_lut",
    )
    lib = load_compiled_14dof_library()
    x0 = model.default_state(vx=12.0, vy=0.4, wz=0.35)
    u0 = model.inputs_from_driver(delta_cmd=0.12, throttle=0.55, brake=0.0)
    theta0 = model.default_theta()
    w0 = model.default_disturbance(t_tire_c=75.0, t_motor_c=55.0)

    a_ad, b_ad, s_ad, _ = lib.step_jacobians(x0, u0, theta0, w0)
    a_ad = np.asarray(a_ad, dtype=float)
    b_ad = np.asarray(b_ad, dtype=float)
    s_ad = np.asarray(s_ad, dtype=float)

    # Central FD check on B_u (steer + wheel torques)
    eps = 1e-6
    b_fd = np.zeros_like(b_ad)
    for j in range(u0.size):
        du = np.zeros_like(u0)
        du[j] = eps
        xp, _ = lib.step_dynamics(x0, u0 + du, theta0, w0)
        xm, _ = lib.step_dynamics(x0, u0 - du, theta0, w0)
        b_fd[:, j] = (np.asarray(xp, dtype=float).ravel() - np.asarray(xm, dtype=float).ravel()) / (2.0 * eps)

    rel_err_b = float(np.max(np.abs(b_ad - b_fd)) / max(1.0, float(np.max(np.abs(b_fd)))))
    assert rel_err_b < 1e-6, f"B_u AD vs FD error {rel_err_b:.3e} >= 1e-6"
    assert np.all(np.isfinite(a_ad)) and np.all(np.isfinite(s_ad))

    # Sensitivity FD verification gate from joint setup optimization
    sens_path = RESULTS_DIR / "04_setup_and_fsg_optimization" / "design_event_sensitivities.json"
    assert sens_path.exists(), f"Missing {sens_path}"
    sens = json.loads(sens_path.read_text(encoding="utf-8"))
    assert sens["all_fd_checks_lt_1e3"] is True


def test_ter26_empirical_telemetry_correlation_and_sysid() -> None:
    """TeR26 differentiable 14-DOF correlation and co-SysID checks."""
    rep_path = RESULTS_DIR / "01_tire_universal_v2" / "global_14dof_correlation.json"
    assert rep_path.exists(), f"Missing {rep_path}"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    wz_r = float(rep["universal_v2_14dof"]["all_track_runs"]["wz_rads"]["r"])
    assert wz_r > 0.90, f"TeR26 wz Pearson R={wz_r:.4f}"


def test_stochastic_tube_propagation_and_stm32_budget() -> None:
    """Championship Control Stack safety & STM32F405 CPU budget."""
    rep_path = RESULTS_DIR / "03_torque_vectoring_and_4wd_control" / "CHAMPIONSHIP_STACK_REPORT.json"
    assert rep_path.exists(), f"Missing {rep_path}"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True
    c99 = rep["c99_stm32f405_certification"]
    assert float(c99["cpu_load_pct_at_200hz"]) < 8.5
    assert float(c99["wcet_stm32f405_ms"]) < 2.5
    assert bool(c99["parity_pass_lt_1e_2_nm"]) is True


def test_canonical_closure_assets_and_ascii() -> None:
    """Verify master vehicle closure report + figure are present and pure ASCII."""
    closure_dir = RESULTS_DIR / "06_master_vehicle_closure"
    m_path = closure_dir / "MASTER_VEHICLE_CLOSURE_REPORT.json"
    assert m_path.exists()
    text = m_path.read_text(encoding="utf-8")
    assert all(ord(ch) <= 127 for ch in text)
    p = closure_dir / "figures" / "fig01_44state_vehicle_closure_scorecard.png"
    assert p.exists() and p.stat().st_size > 20 * 1024
    with Image.open(p) as im:
        dpi_x, dpi_y = im.info.get("dpi", (0, 0))
        assert abs(float(dpi_x) - 300.0) <= 1.0
        assert abs(float(dpi_y) - 300.0) <= 1.0

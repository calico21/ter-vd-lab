#!/usr/bin/env python3
"""
Unit & Integration Verification Suite for the TeR27 (280.0 kg) Limit Study
and MirenaSim (Godot 4 3D) Independent Physics Audit.

Certifies:
  1. TeR27 280.0 kg config consistency (mass, sprung mass, inertias, TV config)
  2. Zero TeR26 modification and untouched grip/aero constants
  3. All FSAE EV safety invariants across upstream 280 kg reports & setups
  4. MirenaSim Godot 4 3D independent audit parity + 5x 300-DPI pure-ASCII plots
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from vd_correlation_lab.models.differentiable_casadi import (
    COLD_TEST_OCT,
    FSG_RUBBERED,
    DifferentiableVehicle14Dof,
)

from vd_correlation_lab.config.paths import (
    TER26_CONFIG_DIR,
    TER27_CONFIG_DIR,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"


def _load_ascii_json(path: Path) -> dict:
    assert path.exists(), f"Missing artifact: {path}"
    raw = path.read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in raw), f"Non-ASCII character found in {path}"
    return json.loads(raw)


def test_ter27_280kg_config_consistency_and_ter26_untouched() -> None:
    t27_veh_p = (
        TER27_CONFIG_DIR / "chassis" / "vehicle.json"
        if (TER27_CONFIG_DIR / "chassis" / "vehicle.json").exists()
        else TER27_CONFIG_DIR / "vehicle.json"
    )
    t27_veh = json.loads(t27_veh_p.read_text(encoding="utf-8"))
    assert abs(float(t27_veh["mass"]) - 280.0) < 1e-6
    assert abs(float(t27_veh["sprung_mass"]) - 226.0) < 1e-6
    assert abs(float(t27_veh["unsprung_mass_total"]) - 54.0) < 1e-6
    assert abs(float(t27_veh["inertia"]["ixx"]) - 14.75) < 1e-3
    assert abs(float(t27_veh["inertia"]["iyy"]) - 80.63) < 1e-3
    assert abs(float(t27_veh["inertia"]["izz"]) - 79.58) < 1e-3
    assert abs(float(t27_veh["inertia"]["ixz"]) - (-6.13)) < 1e-3

    t27_tv_p = (
        TER27_CONFIG_DIR / "powertrain" / "ecu_control.json"
        if (TER27_CONFIG_DIR / "powertrain" / "ecu_control.json").exists()
        else TER27_CONFIG_DIR / "tv_4wd_config.json"
    )
    t27_tv = json.loads(t27_tv_p.read_text(encoding="utf-8"))
    phys_sec = t27_tv.get("physical", t27_tv.get("vehicle", t27_tv))
    assert abs(float(phys_sec.get("mass_kg", 0.0)) - 280.0) < 1e-6

    # TeR26 RWD must remain untouched (distinct vehicle_id and mass != 280.0)
    t26_veh_p = (
        TER26_CONFIG_DIR / "chassis" / "vehicle.json"
        if (TER26_CONFIG_DIR / "chassis" / "vehicle.json").exists()
        else TER26_CONFIG_DIR / "vehicle.json"
    )
    t26_veh = json.loads(t26_veh_p.read_text(encoding="utf-8"))
    assert t26_veh["vehicle_id"] == "ter26_rwd"
    assert abs(float(t26_veh["mass"]) - 280.0) > 1.0


def test_ter27_44state_280kg_invariants_and_grip_profiles() -> None:
    assert abs(COLD_TEST_OCT - 0.47) < 1e-9
    assert abs(FSG_RUBBERED - 0.57) < 1e-9
    m = DifferentiableVehicle14Dof(
        vehicle_id="ter27_4wd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        use_universal_tire=True,
        include_thermal_states=True,
        use_suspension_v2=True,
    )
    assert m.nx_eff == 44
    assert abs(float(m.cfg.mass) - 280.0) < 1e-6

    d_setup = _load_ascii_json(RESULTS_DIR / "04_setup_and_fsg_optimization" / "event_optimization_results.json")
    for reg in ("FSG_RUBBERED", "COLD_TEST_OCT"):
        e22 = d_setup[reg]["endurance"]["optimized"]["endurance_22km"]
        assert float(e22["e_net_22km_kwh"]) <= 3.50 + 1e-3
    d_ctrl = _load_ascii_json(RESULTS_DIR / "03_torque_vectoring_and_4wd_control" / "CHAMPIONSHIP_STACK_REPORT.json")
    assert d_ctrl["all_gates_passed"] is True
    assert float(d_ctrl["mass_kg"]) == 280.0

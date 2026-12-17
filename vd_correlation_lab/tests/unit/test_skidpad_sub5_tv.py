#!/usr/bin/env python3
"""
Unit & Verification Tests for TeR27 Skidpad Dedicated TV (SKIDPAD_MAX_ATTACK_V2)
and Canonical Folder 03 Skidpad / Torque Vectoring Artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from vd_correlation_lab.config.paths import RESULTS_DIR
from vd_correlation_lab.control.skidpad.skidpad_tv_controller import SkidpadMaxAttackController

TV_RESULTS_DIR: Path = RESULTS_DIR / "03_torque_vectoring_and_4wd_control"

REQUIRED_V2_TELEMETRY_KEYS: List[str] = [
    "mz_req_nm",
    "fx_4",
    "t_motor_4",
    "p_dc_kw",
    "is_crossover",
    "r_ref",
    "mz_ff",
    "mz_fb_p",
    "mz_fb_i",
    "mz_fb_d",
    "mz_beta_damp",
    "mz_crossover",
    "mz_total",
    "mz_sat_flag",
    "torque_fight_kw",
    "wheel_mu_util",
    "T_cmd",
    "T_actual",
    "P_dc_kw",
    "dMz_dbeta",
]


def test_skidpad_max_attack_v2_controller_hv_crossover_and_telemetry() -> None:
    ctrl = SkidpadMaxAttackController()
    fz = np.array([380.0, 1050.0, 440.0, 1280.0])

    # Steady left turn
    out_ss = ctrl.step(
        fx_req=600.0,
        delta_rad=0.18,
        vx_ms=10.2,
        vy_ms=-0.12,
        wz_rads=1.18,
        ay_meas=11.4,
        fz_4=fz,
        mu_avg=1.30,
        dt=0.005,
    )
    for key in REQUIRED_V2_TELEMETRY_KEYS:
        assert key in out_ss, f"Missing SKIDPAD_MAX_ATTACK_V2 telemetry key: {key}"

    assert -25.0 <= float(out_ss["p_dc_kw"]) <= 80.0
    assert abs(float(out_ss["P_dc_kw"]) - float(out_ss["p_dc_kw"])) < 1e-6
    assert out_ss["is_crossover"] is False
    # Outer > Inner in steady turn
    assert out_ss["t_motor_4"][3] > out_ss["t_motor_4"][2] > 0.0
    assert float(out_ss["torque_fight_kw"]) >= 0.0
    assert float(out_ss["dMz_dbeta"]) < 0.0, f"Unstable dMz_dbeta={out_ss['dMz_dbeta']} (must be < 0)"
    assert len(out_ss["wheel_mu_util"]) == 4
    assert len(out_ss["T_cmd"]) == 4
    assert len(out_ss["T_actual"]) == 4

    # Crossover steering reversal at Skidpad speed (< 14.5 m/s)
    out_cr = ctrl.step(
        fx_req=250.0,
        delta_rad=0.12,
        vx_ms=10.5,
        vy_ms=0.05,
        wz_rads=0.80,
        ay_meas=-8.0,
        fz_4=fz,
        mu_avg=1.30,
        dt=0.005,
    )
    assert out_cr["is_crossover"] is True
    assert -25.0 <= float(out_cr["p_dc_kw"]) <= 80.0
    for key in REQUIRED_V2_TELEMETRY_KEYS:
        assert key in out_cr, f"Missing V2 telemetry key in crossover: {key}"


def test_canonical_tv_skidpad_and_parity_artifacts() -> None:
    rep_path = TV_RESULTS_DIR / "CHAMPIONSHIP_STACK_REPORT.json"
    assert rep_path.exists(), f"Missing {rep_path}"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    skid = rep["fsg_events_comparison"]["skidpad"]
    assert float(skid["championship_stack_s"]) < float(skid["baseline_280kg_s"])
    assert int(skid["cones"]) == 0
    assert float(skid["min_clear_m"]) >= 0.150

    parity_path = TV_RESULTS_DIR / "godot_skidpad_parity_trace.json"
    assert parity_path.exists(), f"Missing {parity_path}"
    pdata = json.loads(parity_path.read_text(encoding="utf-8"))
    assert len(pdata.get("hist", {}).get("X", [])) > 100

    for fp in sorted((TV_RESULTS_DIR / "figures").glob("*.png")):
        assert fp.stat().st_size > 20_000
        with Image.open(fp) as im:
            dpi_x, dpi_y = im.info.get("dpi", (0, 0))
            assert abs(float(dpi_x) - 300.0) <= 1.5 and abs(float(dpi_y) - 300.0) <= 1.5

#!/usr/bin/env python3
"""
Deep Validation & Canonical Results Compliance Suite.

Certifies live canonical v2 reports in vd_correlation_lab/results/:
  1. Universal Tire v2 (01_tire_universal_v2)
  2. Suspension v2 (02_suspension_elastokinematics_v2)
  3. Championship 4WD TV Control Stack (03_torque_vectoring_and_4wd_control)
  4. Joint Setup & FSG Optimizer (04_setup_and_fsg_optimization)
  5. Pure ASCII and 300 DPI compliance across all canonical figures
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"


def _load_json(rel_path: str) -> dict:
    p = RESULTS_DIR / rel_path
    assert p.exists(), f"Missing report: {p}"
    raw = p.read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in raw), f"Non-ASCII character found in {p}"
    return json.loads(raw)


def test_canonical_tire_and_suspension_reports() -> None:
    d_tire = _load_json("01_tire_universal_v2/UNIVERSAL_TIRE_REPORT.json")
    assert d_tire["ter26_telemetry_hygiene"]["all_sanity_gates_passed"] is True
    assert d_tire["ter26_sysid_observability_aware"]["any_free_lambda_at_bound"] is False

    d_susp = _load_json("02_suspension_elastokinematics_v2/SUSPENSION_V2_REPORT.json")
    assert d_susp["vehicle_id"] == "ter27_4wd"
    assert d_susp["nonlinear_damper_4way"]["strictly_monotonic"] is True


def test_canonical_control_stack_and_setup_optimizer() -> None:
    d_ctrl = _load_json("03_torque_vectoring_and_4wd_control/CHAMPIONSHIP_STACK_REPORT.json")
    assert d_ctrl["all_gates_passed"] is True
    assert float(d_ctrl["mass_kg"]) == 280.0

    d_setup = _load_json("04_setup_and_fsg_optimization/JOINT_SETUP_OPTIMIZER_REPORT.json")
    assert d_setup["design_event_sensitivities"]["all_fd_checks_lt_1e3"] is True


def test_all_canonical_figures_300dpi_and_ascii() -> None:
    for folder in (
        "01_tire_universal_v2",
        "02_suspension_elastokinematics_v2",
        "03_torque_vectoring_and_4wd_control",
        "04_setup_and_fsg_optimization",
    ):
        fig_dir = RESULTS_DIR / folder / "figures"
        pngs = sorted(fig_dir.glob("*.png"))
        assert len(pngs) >= 4, f"Expected >= 4 PNGs in {fig_dir}, found {len(pngs)}"
        for fp in pngs:
            assert fp.stat().st_size > 20_000, f"Plot too small: {fp}"
            with Image.open(fp) as im:
                dpi = im.info.get("dpi", (0, 0))
                assert dpi[0] >= 299 and dpi[1] >= 299, f"Plot {fp} DPI={dpi} < 300"

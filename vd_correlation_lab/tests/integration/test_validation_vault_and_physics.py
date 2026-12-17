#!/usr/bin/env python3
"""
Phase 5 Quality Gate Pytest Suite:
  - 3D Double-Wishbone Loop Closure & TeR_Suspension v2 Kinematics
  - TeR26 Corrected CAN Telemetry Hygiene & Sanity Gates
  - C99 SIL Codegen accuracy & host latency bounds
  - Canonical Results Vault (01..06) PNG existence, > 20 KB size, exact 300 DPI metadata, and JSON metrics
  - Strict pure-ASCII (zero emojis) enforcement across curated scripts and docs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest
from PIL import Image

from vd_correlation_lab.models.suspension.v2 import TeRSuspensionV2

REPO_ROOT = Path(__file__).resolve().parents[3]
LAB_DIR = REPO_ROOT / "vd_correlation_lab"
VAULT_ROOT = LAB_DIR / "results"

EXPECTED_VAULT_FOLDERS: List[str] = [
    "01_tire_universal_v2",
    "02_suspension_elastokinematics_v2",
    "03_torque_vectoring_and_4wd_control",
    "04_setup_and_fsg_optimization",
    "05_all_telemetry_signals_vs_model",
    "06_master_vehicle_closure",
    "07_online_self_calibration",
    "08_model_complexity_comparison",
    "09_port_hamiltonian_pinn",
]


def test_3d_double_wishbone_closure_and_bspline_accuracy() -> None:
    for vid in ("ter26_rwd", "ter27_4wd"):
        s = TeRSuspensionV2.from_vehicle(vid)
        assert float(s.kinematics.front.max_closure_err_m) < 1e-6
        assert float(s.kinematics.rear.max_closure_err_m) < 1e-6


def test_ter26_telemetry_sanity_gates() -> None:
    audit_path = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "HYGIENE_AUDIT_REPORT.json"
    assert audit_path.exists(), f"Missing {audit_path}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    sg = audit["sanity_gates"]
    assert sg["all_gates_passed"] is True
    assert sg["gates"]["iso8855_wz_ay_positive"]["passed"] is True
    assert audit["ir_tire_temp_remap"]["swap_function_self_check_passed"] is True


def test_sil_c99_accuracy_and_latency() -> None:
    c_src = LAB_DIR / "codegen" / "ter27_casadi_eval.c"
    h_src = LAB_DIR / "codegen" / "ter27_casadi_eval.h"
    assert c_src.exists() and c_src.stat().st_size > 10_000, f"Missing/empty {c_src}"
    assert h_src.exists() and h_src.stat().st_size > 200, f"Missing/empty {h_src}"

    m_path = VAULT_ROOT / "03_torque_vectoring_and_4wd_control" / "c99_sil_stm32_metrics.json"
    assert m_path.exists(), f"Missing {m_path}"
    data = json.loads(m_path.read_text(encoding="utf-8"))

    sil = data["c99_sil"]
    assert sil["accuracy"]["pass"] is True
    assert float(sil["accuracy"]["torque_max_abs_err"]) < 1e-6
    assert float(sil["accuracy"]["kappa_max_abs_err"]) < 1e-6

    lat_torque = sil["host_latency_us"]["ter27_eval_torque"]
    lat_kappa = sil["host_latency_us"]["ter27_eval_kappa"]
    assert float(lat_torque["mean_us"]) < 50.0
    assert float(lat_torque["p99_us"]) < 150.0
    assert float(lat_kappa["mean_us"]) < 50.0
    assert float(lat_kappa["p99_us"]) < 50.0
    stm32_cpu = float(sil["stm32f405_168mhz_model"]["fpu_f32"]["cpu_load_pct"])
    assert stm32_cpu < 8.0, f"STM32F405 FPU CPU load {stm32_cpu:.2f}% >= 8.0% gate"
    assert data["overall_pass"] is True


@pytest.mark.parametrize("folder_name", EXPECTED_VAULT_FOLDERS)
def test_vault_folder_pngs_and_json_metrics(folder_name: str) -> None:
    folder = VAULT_ROOT / folder_name
    assert folder.is_dir(), f"Missing canonical results folder: {folder}"

    jsons = sorted(folder.glob("*.json"))
    assert len(jsons) >= 1, f"No JSON metrics file in {folder_name}"
    for jpath in jsons:
        parsed = json.loads(jpath.read_text(encoding="utf-8"))
        assert isinstance(parsed, (dict, list)) and len(parsed) > 0, f"Empty/invalid JSON: {jpath}"

    fig_dir = folder / "figures"
    pngs = sorted(fig_dir.glob("*.png")) if fig_dir.is_dir() else []
    assert len(pngs) >= 1, f"Expected >= 1 PNG in {folder_name}/figures, found {len(pngs)}"
    for png in pngs:
        size_bytes = png.stat().st_size
        assert size_bytes > 20 * 1024, f"{png} too small: {size_bytes} bytes (must be > 20 KB)"
        with Image.open(png) as im:
            assert "dpi" in im.info, f"Missing DPI metadata in {png}"
            dpi_x, dpi_y = im.info["dpi"]
            assert abs(float(dpi_x) - 300.0) <= 1.0, f"{png} dpi_x={dpi_x} != 300"
            assert abs(float(dpi_y) - 300.0) <= 1.0, f"{png} dpi_y={dpi_y} != 300"


def test_vault_index_catalog_and_canonical_pngs() -> None:
    catalog_path = VAULT_ROOT / "master_metrics_catalog.json"
    assert catalog_path.exists() and catalog_path.stat().st_size > 500, f"Missing/empty {catalog_path}"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    disk_pngs: List[str] = []
    for folder_name in EXPECTED_VAULT_FOLDERS:
        for png in sorted((VAULT_ROOT / folder_name / "figures").glob("*.png")):
            disk_pngs.append(f"{folder_name}/figures/{png.name}")

    catalog_pngs = [
        fig["rel_path"]
        for suite in catalog["suites"]
        for fig in suite["figures"]
    ]
    assert catalog["summary"]["n_suites"] == len(EXPECTED_VAULT_FOLDERS)
    assert catalog["summary"]["total_pngs"] == len(disk_pngs)
    assert set(catalog_pngs) == set(disk_pngs)


def test_pure_ascii_zero_emojis_in_curated_files() -> None:
    files_to_check = [
        LAB_DIR / "analysis" / "visualization" / "plot_style.py",
        LAB_DIR / "tests" / "integration" / "test_validation_vault_and_physics.py",
        LAB_DIR / "tests" / "unit" / "test_skidpad_sub5_tv.py",
        LAB_DIR / "tests" / "unit" / "test_dil_sensor_realism.py",
        LAB_DIR / "control" / "skidpad" / "skidpad_tv_controller.py",
        LAB_DIR / "control" / "sensors_ekf" / "sensor_realism_profile.py",
        LAB_DIR / "analysis" / "benchmarks" / "run_dil_sensor_stress_suite.py",
        REPO_ROOT / "tests" / "test_ter27_skidpad_tv.gd",
        REPO_ROOT / "tests" / "test_ter27_dil_telemetry.gd",
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "architecture" / "architecture.md",
    ]
    for path in files_to_check:
        assert path.exists(), f"Missing file for ASCII check: {path}"
        text = path.read_text(encoding="utf-8")
        non_ascii = [(idx + 1, ch, ord(ch)) for idx, ch in enumerate(text) if ord(ch) > 127]
        assert len(non_ascii) == 0, f"Non-ASCII characters found in {path}: {non_ascii[:10]}"

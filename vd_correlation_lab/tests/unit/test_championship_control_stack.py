#!/usr/bin/env python3
"""
Unit & Integration Certification Suite for the TeR27 (280.0 kg) Championship Control Stack.

Covers all 4 modules and exported artifacts:
  1. Unified 200 Hz Conic-AL-QP Torque Allocator (conic_allocator.py)
  2. 125 ms CAN Delay Compensator + Hybrid 10-State IEKF+PINN + Dual VFF-RLS (sensorless_estimator.py)
  3. 3-Layer Concentric TC (MTTE/DOB + Smooth ISM) + Online PMP/A-ECMS + 2WD Deactivation (traction_and_energy.py)
  4. Strict C99 STM32F405 Core (c99_stm32/) compilation, SRAM/WCET budget, 10k-cycle stress, ctypes parity
  5. Benchmark report, 4 white-background 300 DPI figures, and master_dataset.json sync
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vd_correlation_lab.control.championship_stack.conic_allocator import (
    ConicAllocatorInput,
    ConicAllocatorParams,
    ConicTorqueAllocator,
    compute_hessian_condition_number,
    project_soc_friction_ellipse,
    run_self_verification as conic_self_verify,
)
from vd_correlation_lab.control.championship_stack.sensorless_estimator import (
    COLD_TEST_OCT,
    FSG_RUBBERED,
    EstimatorConfig,
    EstimatorMeasurement,
    SensorlessEstimator,
    run_self_verification as estimator_self_verify,
    verify_can_phase_margin_restoration,
)
from vd_correlation_lab.control.championship_stack.traction_and_energy import (
    AxleDeactivationInput,
    DynamicAxleDeactivator,
    TeR27TractionEnergyParams,
    TriLayerTCInput,
    TriLayerTractionController,
    run_self_verification as traction_self_verify,
    simulate_22km_endurance_pmp,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
C99_DIR = REPO_ROOT / "vd_correlation_lab" / "control" / "championship_stack" / "c99_stm32"
REPORT_PATH = REPO_ROOT / "vd_correlation_lab" / "results" / "03_torque_vectoring_and_4wd_control" / "CHAMPIONSHIP_STACK_REPORT.json"
FIG_DIR = REPO_ROOT / "vd_correlation_lab" / "results" / "03_torque_vectoring_and_4wd_control" / "figures"
MASTER_DATASET_PATH = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"


def test_locked_grip_guardrails_and_pure_ascii() -> None:
    assert abs(COLD_TEST_OCT - 0.47) < 1e-12
    assert abs(FSG_RUBBERED - 0.57) < 1e-12
    stack_dir = REPO_ROOT / "vd_correlation_lab" / "control" / "championship_stack"
    for p in list(stack_dir.glob("*.py")) + list(C99_DIR.glob("*.[ch]")):
        raw = p.read_bytes()
        non_ascii = [b for b in raw if b > 127]
        assert len(non_ascii) == 0, f"Non-ASCII bytes found in {p}"


def test_conic_allocator_soc_kappa_pitch_cbf_bspd_power_and_kkt() -> None:
    # Exact SOC friction ellipse projection
    fx_p, fy_p, fx_cap = project_soc_friction_ellipse(
        np.array([1800.0]), np.array([1200.0]), np.array([1500.0])
    )
    assert math.hypot(float(fx_p[0]), float(fy_p[0])) <= 1500.0 + 1e-6
    assert float(fx_cap[0]) >= 0.0

    # Condition number helper
    kappa_id = compute_hessian_condition_number(np.eye(4))
    assert abs(kappa_id - 1.0) < 1e-6

    # Full multi-regime self-verification
    res = conic_self_verify()
    assert res["max_kappa_H"] < 1000.0
    assert res["fast_path_hit_rate_pct"] >= 50.0
    assert res["bspd_trips"] == 0
    assert res["power_500ms_violations"] == 0
    assert res["max_p_dc_avg_500ms_kw"] <= 80.0
    assert res["min_p_dc_regen_kw"] >= -25.0
    assert res["min_rh_f_hard_brake_mm"] >= 9.999
    assert res["max_disabled_wheel_nm"] == 0.0
    assert res["rmse_f32_vs_f64_nm"] < 1e-2


def test_conic_allocator_thermal_rebalancing_75c_125c() -> None:
    omega = np.full(4, 22.0 / 0.2032)
    fz = np.array([760.0, 760.0, 920.0, 920.0])
    alloc = ConicTorqueAllocator(ConicAllocatorParams(use_float32=True))
    res_bal = alloc.step(ConicAllocatorInput(
        fx_req_n=2800.0, mz_req_nm=0.0, vx_ms=22.0, vy_ms=0.0, r_rads=0.0,
        delta_rad=0.0, delta_dot_rads=0.0, omega_4_rads=omega,
        fz_4_n=fz, fy_4_n=np.zeros(4), mu_4=np.full(4, 1.55),
        temp_motor_4_c=np.array([75.0, 75.0, 75.0, 75.0]),
    ))
    alloc.reset()
    res_imb = alloc.step(ConicAllocatorInput(
        fx_req_n=2800.0, mz_req_nm=0.0, vx_ms=22.0, vy_ms=0.0, r_rads=0.0,
        delta_rad=0.0, delta_dot_rads=0.0, omega_4_rads=omega,
        fz_4_n=fz, fy_4_n=np.zeros(4), mu_4=np.full(4, 1.55),
        temp_motor_4_c=np.array([75.0, 75.0, 125.0, 125.0]),
    ))
    front_bal = float(np.sum(res_bal.t_wheel_4_nm[:2]) / np.sum(res_bal.t_wheel_4_nm))
    front_imb = float(np.sum(res_imb.t_wheel_4_nm[:2]) / np.sum(res_imb.t_wheel_4_nm))
    assert front_imb > front_bal
    assert res_imb.kappa_H < 1000.0


def test_sensorless_estimator_can_delay_4wheel_slip_and_cramer_rao() -> None:
    phase = verify_can_phase_margin_restoration(freqs_hz=(2.0, 2.5, 3.0), delay_steps=25)["frequencies"]
    assert phase["2.0Hz"]["phase_margin_restored_deg"] >= 85.0
    assert phase["2.5Hz"]["phase_margin_restored_deg"] >= 105.0
    assert phase["3.0Hz"]["phase_margin_restored_deg"] >= 125.0

    ver = estimator_self_verify()
    slip = ver["sensorless_4w_slip"]
    assert slip["vx_rmse_ms"] < 0.25
    assert slip["beta_rmse_deg"] < 1.0
    assert slip["slip_detected_ticks"] > 50
    assert slip["bias_ax_frozen_ticks"] > 50
    assert slip["zupt_ticks"] > 10

    rls = ver["vff_rls_cramer_rao"]
    assert rls["low_u_fric_mu_frozen"] is True
    assert rls["sigma_mu_inflated_low_u"] > rls["sigma_mu_start"]
    assert rls["mu_abs_err"] < 0.03
    assert rls["converge_time_s"] <= 0.30


def test_trilayer_tc_pmp_endurance_and_2wd_deactivation() -> None:
    ver = traction_self_verify()
    tc = ver["tc_mtte_ism"]
    assert tc["peak_kappa_low_mu_patch"] < 0.20
    assert tc["ism_sign_flips_patch"] == 0
    assert tc["four_wheel_slip_flag_triggered"] is True

    pmp = ver["endurance_22km_pmp"]
    assert pmp["e_net_22km_kwh"] <= 3.50
    assert pmp["p_dc_max_kw"] <= 80.0 + 1e-6
    assert pmp["p_dc_min_kw"] >= -25.0 - 1e-6
    assert pmp["n_100m_updates"] >= 200

    deact = ver["axle_deactivation_2wd"]
    assert deact["savings_min_w"] >= 127.0
    assert deact["savings_max_w"] <= 374.0
    assert deact["hysteresis_hold_at_188nm"] is True
    assert deact["instant_4wd_on_mz"] is True

    # Direct 22 km PMP comparison with 2WD deactivation enabled
    sim_2wd = simulate_22km_endurance_pmp(enable_2wd_deactivation=True)
    assert sim_2wd["e_net_22km_kwh"] <= 3.50


def test_c99_stm32_compile_budget_stress_and_ctypes_parity() -> None:
    bench_bin = C99_DIR / "bench_stm32_budget"
    so_path = C99_DIR / "libter27_championship_ctrl.so"

    res_b = subprocess.run(
        [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
            str(C99_DIR / "ter27_championship_ctrl.c"),
            str(C99_DIR / "bench_stm32_budget.c"),
            "-o", str(bench_bin), "-lm",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_b.returncode == 0, res_b.stderr
    assert res_b.stderr.strip() == ""

    res_s = subprocess.run(
        [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC",
            str(C99_DIR / "ter27_championship_ctrl.c"),
            "-o", str(so_path), "-lm",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_s.returncode == 0, res_s.stderr
    assert res_s.stderr.strip() == ""

    run_b = subprocess.run([str(bench_bin)], capture_output=True, text=True, check=True)
    assert "STATUS: PASS" in run_b.stdout
    assert "NaNs/Infs              : 0" in run_b.stdout
    assert "BSPD Trips             : 0" in run_b.stdout
    assert "500ms >80kW Violations : 0" in run_b.stdout

    # ctypes parity check against Python float64 reference
    lib = ctypes.CDLL(str(so_path))
    f4 = ctypes.c_float * 4
    lib.ter27_parity_reset.argtypes = []
    lib.ter27_parity_step_alloc.argtypes = [
        ctypes.c_float, ctypes.c_float, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float,
        f4, f4, f4, f4, f4,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint8, f4,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    alloc_f64 = ConicTorqueAllocator(ConicAllocatorParams(use_float32=False))
    alloc_f64.reset()
    lib.ter27_parity_reset()

    errs = []
    for k in range(60):
        vx = 12.0 + 0.15 * k
        omega = np.full(4, vx / 0.2032)
        fz = np.array([620.0, 620.0, 860.0, 860.0])
        fy = np.zeros(4)
        mu = np.full(4, 1.50)
        temp = np.full(4, 70.0)
        py_r = alloc_f64.step(ConicAllocatorInput(
            fx_req_n=3600.0, mz_req_nm=120.0, vx_ms=vx, vy_ms=0.0, r_rads=0.0,
            delta_rad=0.02, delta_dot_rads=0.0, omega_4_rads=omega,
            fz_4_n=fz, fy_4_n=fy, mu_4=mu, temp_motor_4_c=temp,
        ))
        t_out = f4()
        p_dc, p_avg, rh_f, kap = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        fp, bt, pv = ctypes.c_uint8(), ctypes.c_uint8(), ctypes.c_uint8()
        lib.ter27_parity_step_alloc(
            3600.0, 120.0, 1, vx, 0.0, 0.0, 0.02, 0.0,
            f4(*[float(v) for v in omega]), f4(*[float(v) for v in fz]),
            f4(*[float(v) for v in fy]), f4(*[float(v) for v in mu]),
            f4(*[float(v) for v in temp]),
            540.0, 0.0, 0.0, 0.0, 0x0F, t_out,
            ctypes.byref(p_dc), ctypes.byref(p_avg), ctypes.byref(rh_f),
            ctypes.byref(kap), ctypes.byref(fp), ctypes.byref(bt), ctypes.byref(pv),
        )
        t_c = np.array([t_out[i] for i in range(4)], dtype=float)
        errs.extend((t_c - py_r.t_wheel_4_nm).tolist())
    rmse = math.sqrt(float(np.mean(np.square(errs))))
    assert rmse < 1e-2


def test_championship_artifacts_figures_and_master_dataset_sync() -> None:
    assert REPORT_PATH.exists(), "Run benchmark_championship_stack.py first"
    raw = REPORT_PATH.read_bytes()
    assert all(b <= 127 for b in raw), "Report must be 100% pure ASCII"
    rep = json.loads(raw.decode("ascii"))
    assert rep["all_gates_passed"] is True
    assert rep["c99_stm32f405_certification"]["sram_total_kb"] <= 68.0
    assert rep["c99_stm32f405_certification"]["wcet_stm32f405_ms"] <= 2.19
    assert rep["c99_stm32f405_certification"]["parity_c99_f32_vs_python_f64_rmse_nm"] < 1e-2
    assert rep["fsg_events_comparison"]["endurance_22km"]["championship_e_net_kwh"] <= 3.50

    expected_figs = [
        "fig01_can_delay_phase_and_estimator_parity.png",
        "fig02_unified_conic_allocator_pitch_and_cbf.png",
        "fig03_trilayer_mtte_ism_acceleration_and_thermal.png",
        "fig04_endurance_22km_pmp_aecms_and_2wd_deactivation.png",
    ]
    for fn in expected_figs:
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 20_000, f"Missing or empty figure {p}"

    assert MASTER_DATASET_PATH.exists()
    master = json.loads(MASTER_DATASET_PATH.read_text(encoding="utf-8"))
    for key in (
        "schema_version", "locked_grip_profiles", "models_catalog",
        "scenario_matrix", "ter27_280kg_limit_study", "ter26_empirical_validation",
        "championship_control_stack",
    ):
        assert key in master, f"Missing key {key} in master_dataset.json"
    assert master["championship_control_stack"]["all_gates_passed"] is True

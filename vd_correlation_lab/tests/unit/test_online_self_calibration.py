#!/usr/bin/env python3
"""
Unit and integration tests for TeR_OnlineSysID (200 Hz zero-heap self-calibration):
  1. Layer 1 telemetry ingestion (.mcap ROS 2 bags + .parquet) & slow-MCAP freeze
  2. Layer 2 PE excitation gating, unobservable freezes, and steer saturation masking
  3. Strict C99 libter_online_sysid.so vs Python parity (< 1e-8), SRAM, WCET & ECU coupling
  4. Layer 3 Fisher window selector & canonical 07_online_self_calibration report gates

Pure ASCII only.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image
import pytest

from vd_correlation_lab.estimation.online_sysid import (
    C99OnlineSysID,
    NUM_PARAMS,
    OnlineSysIdConfig,
    PARAM_NAMES,
    TeROnlineSysID,
    discover_telemetry_sources,
    load_mcap_stream,
    load_parquet_stream,
    select_top_fisher_windows,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
LAB_DIR = REPO_ROOT / "vd_correlation_lab"
REPORT_PATH = LAB_DIR / "results" / "07_online_self_calibration" / "ONLINE_SELF_CALIBRATION_REPORT.json"
CTRL_SO_PATH = LAB_DIR / "control" / "championship_stack" / "c99_stm32" / "libter27_championship_ctrl.so"


def test_mcap_and_parquet_ingestion_and_slow_mcap_freeze() -> None:
    sources = discover_telemetry_sources(REPO_ROOT)
    assert len(sources["mcap"]) == 4, f"Expected 4 .mcap bags, found {len(sources['mcap'])}"
    assert len(sources["parquet"]) >= 1, "Expected corrected TeR26 parquet source"

    mcap_path = sources["mcap"][0]
    mcap_stream = load_mcap_stream(mcap_path, dt=0.005)
    assert mcap_stream.n_steps > 500
    assert mcap_stream.sensor_flags["has_pushrod_pots"] is False
    assert mcap_stream.sensor_flags["has_brake_pressure"] is False
    assert mcap_stream.sensor_flags["has_ir_tire_temp"] is False
    assert "/sensors/imu" in mcap_stream.topics_discovered

    # Low-speed autonomous .mcap bag must produce zero parameter drift
    cfg_mcap = OnlineSysIdConfig.for_vehicle("ter26_rwd")
    sys_mcap = TeROnlineSysID(cfg_mcap)
    th0 = sys_mcap.state.theta_hat.copy()
    rep_mcap = sys_mcap.replay_stream(mcap_stream)
    drift_pct = float(np.max(np.abs(rep_mcap["theta_final"] - th0) / np.maximum(np.abs(th0), 1e-6)) * 100.0)
    assert drift_pct < 0.05, f"Slow MCAP drifted by {drift_pct:.4f}%"

    pq_path = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"
    pq_stream = load_parquet_stream(pq_path, run_id="20261004T093600.310Z", dt=0.005)
    assert pq_stream.n_steps > 5000
    assert np.any(pq_stream.vx_ms > 10.0)


def test_pe_gates_unobservable_freezes_and_saturation_mask() -> None:
    cfg = OnlineSysIdConfig.for_vehicle("ter26_rwd")
    sys = TeROnlineSysID(cfg)
    th0 = sys.state.theta_hat.copy()

    # 1. Slow cruise (vx=5.5 m/s) + missing pushrods / brake pressure: all gates closed
    for k in range(300):
        out = sys.step_dict(
            t_s=k * 0.005,
            vx_ms=5.5,
            vy_ms=0.0,
            wz_rads=0.0,
            ax_ms2=0.02,
            ay_ms2=0.05,
            az_ms2=9.81,
            delta_rad=0.01,
            throttle=0.10,
            brake=0.0,
            omega_rl_rads=27.0,
            omega_rr_rads=27.0,
            has_front_wheel_speed=False,
            has_brake_pressure=False,
            has_pushrod_pots=False,
            has_ir_tire_temp=False,
            has_steering_angle=True,
            steer_saturated=False,
            valid_active=True,
        )
        assert int(np.sum(out.pe_gates)) == 0
    assert np.allclose(sys.state.theta_hat, th0, atol=1e-12)

    # 2. High lateral g WITH steering saturation -> mu (0) & ca (1) must stay frozen,
    #    and unobservable lambda_cla (2) & brake_gain (5) must also stay frozen.
    for k in range(200):
        out = sys.step_dict(
            t_s=1.5 + k * 0.005,
            vx_ms=14.0,
            vy_ms=-0.35,
            wz_rads=1.1,
            ax_ms2=0.0,
            ay_ms2=15.0,
            az_ms2=9.81,
            delta_rad=0.12,
            throttle=0.45,
            brake=0.0,
            omega_rl_rads=69.5,
            omega_rr_rads=70.5,
            has_front_wheel_speed=False,
            has_brake_pressure=False,
            has_pushrod_pots=False,
            has_ir_tire_temp=False,
            has_steering_angle=True,
            steer_saturated=True,
            valid_active=True,
        )
        assert out.pe_gates[0] == 0 and out.pe_gates[1] == 0
        assert out.pe_gates[2] == 0 and out.pe_gates[5] == 0
    assert abs(sys.state.theta_hat[0] - th0[0]) < 1e-12
    assert abs(sys.state.theta_hat[1] - th0[1]) < 1e-12
    assert abs(sys.state.theta_hat[2] - th0[2]) < 1e-12
    assert abs(sys.state.theta_hat[5] - th0[5]) < 1e-12


def test_c99_parity_sram_and_ecu_coupling() -> None:
    cfg = OnlineSysIdConfig.for_vehicle("ter27_4wd", init_params=[0.90, 0.78, 0.80, 1.02, 1.02, 0.85, 0.80, 0.82])
    py_sys = TeROnlineSysID(cfg)
    c_sys = C99OnlineSysID(is_ter27_4wd=True, init_params=cfg.init_params)

    assert c_sys.state_bytes + c_sys.cfg_bytes <= 2048

    max_diff = 0.0
    max_flops = 0
    for k in range(500):
        t_s = k * 0.005
        vx = 10.0 + 6.0 * np.sin(0.9 * t_s)
        delta = 0.08 * np.sin(1.4 * t_s)
        ay = 9.0 * np.sin(1.4 * t_s)
        wz = ay / max(vx, 3.0)
        ax = 4.5 * np.cos(0.9 * t_s)
        thr = max(0.0, 0.55 * np.cos(0.9 * t_s))
        brk = max(0.0, -0.50 * np.cos(0.9 * t_s))
        p_brk = brk * 55.0
        omega = vx / 0.2032
        kw: Dict[str, Any] = dict(
            t_s=t_s,
            vx_ms=float(vx),
            vy_ms=float(-0.02 * ay),
            wz_rads=float(wz),
            ax_ms2=float(ax),
            ay_ms2=float(ay),
            az_ms2=9.81,
            delta_rad=float(delta),
            throttle=float(thr),
            brake=float(brk),
            p_brake_bar=float(p_brk),
            omega_fl_rads=float(omega * 1.005),
            omega_fr_rads=float(omega * 0.995),
            omega_rl_rads=float(omega * (1.02 if thr > 0.1 else 0.99)),
            omega_rr_rads=float(omega * (1.02 if thr > 0.1 else 0.99)),
            t_axle_cmd_nm=float(thr * 450.0),
            pushrod_f_m=0.002 + 0.001 * (vx / 15.0) ** 2,
            pushrod_r_m=0.002 + 0.001 * (vx / 15.0) ** 2,
            t_tire_c=35.0,
            has_front_wheel_speed=True,
            has_brake_pressure=True,
            has_pushrod_pots=True,
            has_ir_tire_temp=False,
            has_steering_angle=True,
            steer_saturated=False,
            valid_active=True,
        )
        po = py_sys.step_dict(**kw)
        co = c_sys.step_dict(**kw)
        diff = float(np.max(np.abs(po.theta_hat - np.array(list(co.theta_hat), dtype=np.float64))))
        max_diff = max(max_diff, diff)
        max_flops = max(max_flops, int(co.flops_step))

    assert max_diff < 1e-8, f"Python vs C99 parity drift {max_diff:.3e} >= 1e-8"
    assert max_flops > 0 and max_flops < 600

    # Verify ter27_apply_online_sysid is exported and runnable in libter27_championship_ctrl.so
    assert CTRL_SO_PATH.exists(), f"Missing {CTRL_SO_PATH}"
    ctrl_lib = ctypes.CDLL(str(CTRL_SO_PATH))
    p_buf = ctypes.create_string_buffer(2048)
    ctrl_lib.ter27_params_init_default.argtypes = [ctypes.c_void_p]
    ctrl_lib.ter27_params_init_default.restype = None
    ctrl_lib.ter27_apply_online_sysid.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    ctrl_lib.ter27_apply_online_sysid.restype = None
    ctrl_lib.ter27_params_init_default(p_buf)
    ctrl_lib.ter27_apply_online_sysid(p_buf, 0.92, 0.98, 1.01, 1.02, 1.15)


def test_fisher_window_selector_and_report_gates() -> None:
    pq_path = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"
    stream = load_parquet_stream(pq_path, run_id="20261004T093600.310Z", dt=0.005)
    sys26 = TeROnlineSysID(OnlineSysIdConfig.for_vehicle("ter26_rwd"))
    rep_s = sys26.replay_stream(stream)
    windows = select_top_fisher_windows(stream, rep_s["fisher_trace"], win_len_steps=1000, top_k=3)
    assert len(windows) >= 1
    assert windows[0]["fisher_gain"] > 0.0

    assert REPORT_PATH.exists(), f"Missing canonical report {REPORT_PATH}"
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    t1 = rep["test1_ter26_real_telemetry"]
    assert len(t1["mcap_bags"]) == 4
    assert float(t1["mcap_slow_taxi_max_drift_pct"]) < 0.05
    obs = t1["observability_audit"]
    assert float(obs["lambda_cla_hat_drift"]) < 1e-12
    assert float(obs["brake_gain_hat_drift"]) < 1e-12
    assert int(obs["sat_gate_leak_steps"]) == 0
    assert float(t1["blind_rmse_comparison"]["ay_cg_ms2"]["rmse_delta_pct"]) < 0.0
    assert float(t1["blind_rmse_comparison"]["wz_rads"]["rmse_delta_pct"]) < 0.0

    t2 = rep["test2_ter27_blind_start_25pct"]
    assert t2["all_under_15s"] is True
    assert float(t2["max_time_to_4pct_s"]) < 15.0
    assert float(t2["sector_distance_gain_pct"]) > 0.0

    t3 = rep["test3_dry_wet_dry_adaptive_tv"]
    assert float(t3["adaptive_ecu_max_beta_deg"]) < 5.0
    assert float(t3["adaptive_ecu_peak_kappa"]) < 0.12
    assert float(t3["wet_mu_min_hat"]) < 0.78
    assert float(t3["dry_recovery_mu_hat"]) > 1.25

    t4 = rep["test4_dropout_and_slow_cruise_zero_drift"]
    assert t4["passed_under_0p5pct"] is True
    assert float(t4["max_drift_pct"]) < 0.5

    t5 = rep["test5_c99_parity_and_stm32f405_wcet"]
    assert float(t5["python_vs_c99_max_abs_diff"]) < 1e-8
    assert int(t5["sram_footprint_bytes"]) <= 2048
    assert float(t5["stm32f405_osys_wcet_ms"]) < 0.15
    assert float(t5["stm32f405_combined_wcet_ms"]) < 0.40

    assert len(rep["figures"]) == 6
    for rel in rep["figures"]:
        fpath = REPO_ROOT / rel
        assert fpath.exists() and fpath.stat().st_size > 20 * 1024
        with Image.open(fpath) as im:
            dx, dy = im.info["dpi"]
            assert abs(float(dx) - 300.0) <= 1.0
            assert abs(float(dy) - 300.0) <= 1.0


def test_online_sysid_sources_pure_ascii() -> None:
    targets = list((LAB_DIR / "estimation" / "online_sysid").rglob("*"))
    targets.append(LAB_DIR / "analysis" / "benchmarks" / "run_online_self_calibration_benchmark.py")
    targets.append(Path(__file__).resolve())
    for p in targets:
        if p.is_file() and p.suffix in {".py", ".c", ".h"}:
            txt = p.read_text(encoding="utf-8")
            bad = [(i, ord(ch)) for i, ch in enumerate(txt) if ord(ch) > 127]
            assert not bad, f"Non-ASCII in {p}: {bad[:5]}"

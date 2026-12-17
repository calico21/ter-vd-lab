#!/usr/bin/env python3
"""
Layer 3: Zero-Touch Post-Run Auto-Refinement Pipeline (auto_trackside_sysid.py).

Ingests either a ROS 2 .mcap rosbag or a .parquet log via TelemetryStreamAdapter,
extracts peak Fisher-Information dynamic windows, runs real-time 200 Hz TeR_OnlineSysID
warm-start (and optional 44-state adjoint refinement), and enforces a strict hold-out
cross-validation gate before accepting and saving a newly calibrated profile.

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vd_correlation_lab.estimation.online_sysid.online_self_calibrator import (
    NUM_PARAMS,
    PARAM_NAMES,
    OnlineSysIdConfig,
    TeROnlineSysID,
)
from vd_correlation_lab.estimation.online_sysid.telemetry_stream_adapter import (
    TelemetryStream,
    load_telemetry_stream,
)


def select_top_fisher_windows(
    stream: TelemetryStream,
    fisher_trace: np.ndarray,
    win_len_steps: int = 200,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Select non-overlapping windows with highest cumulative Fisher information gain."""
    n = stream.n_steps
    w_len = max(20, min(int(win_len_steps), max(n // 2, 20)))
    dfish = np.maximum(np.diff(fisher_trace, prepend=fisher_trace[0]), 0.0)
    score = np.where(stream.valid_active, dfish, 0.0)
    if n <= w_len:
        return [{"idx_start": 0, "idx_end": n, "t_start_s": float(stream.t_s[0]), "fisher_gain": float(np.sum(score))}]

    csum = np.concatenate([[0.0], np.cumsum(score)])
    win_scores = csum[w_len:] - csum[:-w_len]
    order = np.argsort(win_scores)[::-1]
    chosen: List[int] = []
    out: List[Dict[str, Any]] = []
    for idx0 in order:
        idx0_i = int(idx0)
        if any(abs(idx0_i - p) < w_len for p in chosen):
            continue
        chosen.append(idx0_i)
        out.append({
            "idx_start": idx0_i,
            "idx_end": idx0_i + w_len,
            "t_start_s": round(float(stream.t_s[idx0_i]), 3),
            "fisher_gain": round(float(win_scores[idx0_i]), 4),
        })
        if len(out) >= top_k:
            break
    return out


def _evaluate_kinematic_residual_rmse(
    stream: TelemetryStream,
    theta_8: np.ndarray,
    cfg: OnlineSysIdConfig,
    idx_start: int,
    idx_end: int,
) -> float:
    """
    Hold-out objective scoring predicted longitudinal/lateral dynamics + wheel speed parity.
    Returns scalar normalized composite RMSE across active non-saturated hold-out samples.
    """
    sl = slice(idx_start, idx_end)
    act = stream.valid_active[sl] & (~stream.steer_saturated[sl]) & (stream.vx_ms[sl] > 4.5)
    if int(np.sum(act)) < 25:
        act = stream.vx_ms[sl] > 1.5
    if int(np.sum(act)) < 5:
        return 1e6

    mu_hat, l_ca, l_cla, ref, rer, brk_g, drg_s, ped_g = [float(theta_8[j]) for j in range(NUM_PARAMS)]
    vx = stream.vx_ms[sl][act]
    vy = stream.vy_ms[sl][act]
    wz = stream.wz_rads[sl][act]
    ax = stream.ax_ms2[sl][act]
    ay = stream.ay_ms2[sl][act]
    delta = stream.delta_rad[sl][act]
    om_rl = stream.omega_rl_rads[sl][act]
    om_rr = stream.omega_rr_rads[sl][act]
    t_ax = stream.t_axle_cmd_nm[sl][act]
    thr = stream.throttle[sl][act]
    brk = stream.brake[sl][act]

    v_safe = np.maximum(vx, 2.0)
    af = delta - np.arctan2(vy + cfg.lf_m * wz, v_safe)
    ar = -np.arctan2(vy - cfg.lr_m * wz, v_safe)
    fz_aero = 0.5 * cfg.air_density_kgm3 * cfg.cla_nom_m2 * l_cla * (vx * vx)
    fz_ratio = 1.0 + fz_aero / (cfg.mass_kg * cfg.gravity_ms2)

    fy_lin = (l_ca * (cfg.c_alpha_f_nom_nrad * af + cfg.c_alpha_r_nom_nrad * ar) * fz_ratio) / cfg.mass_kg
    ay_cap = np.maximum(mu_hat * cfg.gravity_ms2 * fz_ratio, 2.0)
    ay_pred = ay_cap * np.tanh(fy_lin / ay_cap)
    rmse_ay = float(np.sqrt(np.mean((ay_pred - ay) ** 2))) / 3.0

    # Wheel speed parity (rear)
    r_r = cfg.r_wheel_nom_m * rer
    v_wheel_r = 0.5 * (om_rl + om_rr) * r_r
    low_slip = (np.abs(t_ax) < 25.0) & (np.abs(ax) < 2.0) & (vx > 5.0)
    if int(np.sum(low_slip)) >= 10:
        rmse_vw = float(np.sqrt(np.mean((v_wheel_r[low_slip] - vx[low_slip]) ** 2))) / 0.5
    else:
        rmse_vw = float(np.sqrt(np.mean((v_wheel_r - vx) ** 2))) / 1.5

    # Straight drive + coast longitudinal parity
    f_drag = drg_s * (0.5 * cfg.air_density_kgm3 * cfg.cda_nom_m2 * (vx * vx) + cfg.f_roll_nom_n)
    f_drv = np.where(thr > 0.10, ped_g * (t_ax / r_r), t_ax / r_r)
    ax_pred = (f_drv - f_drag) / cfg.mass_kg
    non_brk = (brk < 0.02) & (stream.p_brake_bar[sl][act] < 1.0)
    if int(np.sum(non_brk)) >= 10:
        rmse_ax = float(np.sqrt(np.mean((ax_pred[non_brk] - ax[non_brk]) ** 2))) / 1.5
    else:
        rmse_ax = 0.0

    return float(0.45 * rmse_ay + 0.35 * rmse_vw + 0.20 * rmse_ax)


def run_auto_trackside_pipeline(
    source_path: Path,
    vehicle_id: str = "ter27_4wd",
    run_id: Optional[str] = None,
    out_dir: Optional[Path] = None,
    init_params: Optional[List[float]] = None,
    run_adjoint: bool = False,
) -> Dict[str, Any]:
    """
    Zero-touch post-run calibration pipeline with strict hold-out CV gate.

    Splits ingested stream chronologically 70% train / 30% holdout, calibrates at 200 Hz
    with TeR_OnlineSysID (and optionally runs adjoint 44-DOF refinement), and accepts
    new parameters only when hold-out composite RMSE strictly improves.
    """
    t0 = time.perf_counter()
    stream = load_telemetry_stream(source_path, run_id=run_id, dt=0.005)
    cfg = OnlineSysIdConfig.for_vehicle(vehicle_id, init_params=init_params)
    sysid = TeROnlineSysID(cfg)

    n_split = max(100, int(round(0.70 * stream.n_steps)))
    n_split = min(n_split, max(stream.n_steps - 50, 50))
    theta_prior = sysid.state.theta_hat.copy()

    # 1. Online pass over training portion (70%)
    fisher_trace = np.zeros(n_split, dtype=np.float64)
    for k in range(n_split):
        out = sysid.step_frame(stream.frame(k))
        fisher_trace[k] = out.fisher_trace
    theta_cal = sysid.state.theta_hat.copy()

    # 2. Extract peak Fisher Information windows on training split
    train_sub = TelemetryStream(
        source_path=stream.source_path,
        source_kind=stream.source_kind,
        run_id=stream.run_id,
        dt_s=stream.dt_s,
        n_steps=n_split,
        topics_discovered=stream.topics_discovered,
        sensor_flags=stream.sensor_flags,
        t_s=stream.t_s[:n_split],
        vx_ms=stream.vx_ms[:n_split],
        vy_ms=stream.vy_ms[:n_split],
        wz_rads=stream.wz_rads[:n_split],
        ax_ms2=stream.ax_ms2[:n_split],
        ay_ms2=stream.ay_ms2[:n_split],
        az_ms2=stream.az_ms2[:n_split],
        delta_rad=stream.delta_rad[:n_split],
        throttle=stream.throttle[:n_split],
        brake=stream.brake[:n_split],
        p_brake_bar=stream.p_brake_bar[:n_split],
        omega_fl_rads=stream.omega_fl_rads[:n_split],
        omega_fr_rads=stream.omega_fr_rads[:n_split],
        omega_rl_rads=stream.omega_rl_rads[:n_split],
        omega_rr_rads=stream.omega_rr_rads[:n_split],
        t_axle_cmd_nm=stream.t_axle_cmd_nm[:n_split],
        pushrod_f_m=stream.pushrod_f_m[:n_split],
        pushrod_r_m=stream.pushrod_r_m[:n_split],
        t_tire_c=stream.t_tire_c[:n_split],
        has_front_wheel_speed=stream.has_front_wheel_speed[:n_split],
        has_brake_pressure=stream.has_brake_pressure[:n_split],
        has_pushrod_pots=stream.has_pushrod_pots[:n_split],
        has_ir_tire_temp=stream.has_ir_tire_temp[:n_split],
        has_steering_angle=stream.has_steering_angle[:n_split],
        steer_saturated=stream.steer_saturated[:n_split],
        valid_active=stream.valid_active[:n_split],
    )
    fisher_windows = select_top_fisher_windows(train_sub, fisher_trace, win_len_steps=240, top_k=6)

    # Optional heavyweight 44-DOF adjoint step only when explicitly requested on parquet runs
    adjoint_executed = False
    if run_adjoint and stream.source_kind == "parquet":
        from vd_correlation_lab.calibration.ter26_44dof_adjoint_sysid import run_44dof_physics_co_sysid

        run_44dof_physics_co_sysid(corrected_parquet=source_path, out_dir=out_dir, maxiter=15)
        adjoint_executed = True

    # 3. Strict hold-out cross-validation gate on remaining 30%
    rmse_prior = _evaluate_kinematic_residual_rmse(stream, theta_prior, cfg, n_split, stream.n_steps)
    rmse_cal = _evaluate_kinematic_residual_rmse(stream, theta_cal, cfg, n_split, stream.n_steps)
    accepted = bool(math.isfinite(rmse_cal) and (rmse_cal < rmse_prior))
    final_theta = theta_cal if accepted else theta_prior

    result = {
        "schema_version": "ter_auto_trackside_sysid_v1",
        "source_path": str(source_path),
        "source_kind": stream.source_kind,
        "run_id": stream.run_id,
        "vehicle_id": vehicle_id,
        "sensor_flags": stream.sensor_flags,
        "n_steps_total": int(stream.n_steps),
        "n_steps_train": int(n_split),
        "n_steps_holdout": int(stream.n_steps - n_split),
        "fisher_windows": fisher_windows,
        "adjoint_executed": adjoint_executed,
        "holdout_rmse_prior": round(rmse_prior, 6),
        "holdout_rmse_calibrated": round(rmse_cal, 6),
        "holdout_improvement_pct": round((rmse_prior - rmse_cal) / max(rmse_prior, 1e-9) * 100.0, 3),
        "cv_gate_accepted": accepted,
        "pe_gate_counts": {PARAM_NAMES[j]: int(sysid.state.pe_gate_counts[j]) for j in range(NUM_PARAMS)},
        "prior_params": {PARAM_NAMES[j]: round(float(theta_prior[j]), 6) for j in range(NUM_PARAMS)},
        "calibrated_params": {PARAM_NAMES[j]: round(float(final_theta[j]), 6) for j in range(NUM_PARAMS)},
        "wall_time_s": round(time.perf_counter() - t0, 3),
    }

    if accepted and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{stream.run_id}_autocalibrated.json"
        out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        result["saved_profile_path"] = str(out_path)

    return result

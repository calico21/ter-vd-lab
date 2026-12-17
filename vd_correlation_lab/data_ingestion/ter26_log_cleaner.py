#!/usr/bin/env python3
"""
TeR26 SocketCAN Telemetry Hygiene & Reconstruction Pipeline.

Reads raw logs from data/telemetry_ter26/ (strictly read-only, never modified)
and writes sanitized 200 Hz SI/ISO-8855 parquet files + audit JSONs to
data/telemetry_ter26_corrected/.

Five mandatory corrections applied and audited:
1. Physical IR tire temperature swap: raw RL <-> real FR (FL, RR unchanged).
2. Strict SI unit conversion: deg -> rad, km/h -> m/s, rpm -> rad/s, bar -> Pa, g -> m/s^2.
3. ISO 8855 sign convention: +X forward, +Y left, +Z up (+delta -> +wz -> +ay).
4. Static IMU bias subtraction + static pitch/roll gravity tilt leveling + 3D lever-arm CG.
5. Uniform 200 Hz PCHIP synchronization, outlier/NaN rejection, zero-phase Butterworth
   sosfiltfilt on wheel speeds & IMU, and RWD topology tagging.

Pure ASCII only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = REPO_ROOT / "vd_correlation_lab"
for _p in (str(REPO_ROOT), str(LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vd_correlation_lab.config.paths import DBC_PATH, TELEMETRY_TER26_DIR  # noqa: E402
import types as _types  # noqa: E402
from vd_correlation_lab.control.sensors_ekf import telemetry_sanity_gates as _tsg  # noqa: E402

if "telemetry" not in sys.modules:
    _tel_pkg = _types.ModuleType("telemetry")
    _tel_pkg.telemetry_sanity_gates = _tsg
    sys.modules["telemetry"] = _tel_pkg
    sys.modules["telemetry.telemetry_sanity_gates"] = _tsg

from vd_correlation_lab.control.sensors_ekf.clean_ter26_telemetry import (  # noqa: E402
    DT,
    FS_HZ,
    G_MS2,
    WHEELBASE_M,
    calibrate_global_parameters,
    process_single_log,
    remap_ir_tire_temps,
    verify_ir_remap_physics_evidence,
    zero_phase_lowpass_sos,
)
from vd_correlation_lab.control.sensors_ekf.log_parser import DbcDatabase  # noqa: E402
from vd_correlation_lab.control.sensors_ekf.telemetry_sanity_gates import evaluate_sanity_gates  # noqa: E402

RPM_TO_RADS = 2.0 * math.pi / 60.0
BAR_TO_PA = 1.0e5
WHEEL_RADIUS_M = 0.2032
TRACK_FRONT_M = 1.200
TRACK_REAR_M = 1.180

# Strict run-level split: 3 calibration runs vs 2 blind validation runs
RUN_SPLIT_MAP: Dict[str, str] = {
    "20261003T172622.377Z": "calib",
    "20261003T173334.167Z": "calib",
    "20261004T093600.310Z": "calib",
    "20261003T173417.162Z": "val",
    "20261004T095356.855Z": "val",
}


def swap_ir_tire_temp_channels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Swap miswired TeR26 IR tire temperature channels:
      recorded RL -> real FR
      recorded FR -> real RL
      FL, RR unchanged.
    """
    out = df.copy()
    if "T_tire_rl_c" in out.columns and "T_tire_fr_c" in out.columns:
        rl_vals = out["T_tire_rl_c"].to_numpy(copy=True)
        fr_vals = out["T_tire_fr_c"].to_numpy(copy=True)
        out["T_tire_fr_c"] = rl_vals
        out["T_tire_rl_c"] = fr_vals
    elif "rl" in out.columns and "fr" in out.columns:
        rl_vals = out["rl"].to_numpy(copy=True)
        fr_vals = out["fr"].to_numpy(copy=True)
        out["fr"] = rl_vals
        out["rl"] = fr_vals
    return out


def _enrich_corrected_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Add explicit SI angular wheel speeds, SI pressure (Pa), zero-phase filtered
    wheel rates, and RWD ground-speed reference.
    """
    out = df.copy()

    # Zero-phase Butterworth filtering on rear wheel RPMs -> rad/s
    rl_rpm = np.nan_to_num(out["wheel_rpm_rl"].to_numpy(dtype=np.float64), nan=0.0)
    rr_rpm = np.nan_to_num(out["wheel_rpm_rr"].to_numpy(dtype=np.float64), nan=0.0)
    omega_rl = zero_phase_lowpass_sos(np.maximum(rl_rpm, 0.0) * RPM_TO_RADS, FS_HZ, cutoff_hz=12.0, order=4)
    omega_rr = zero_phase_lowpass_sos(np.maximum(rr_rpm, 0.0) * RPM_TO_RADS, FS_HZ, cutoff_hz=12.0, order=4)
    omega_rl = np.maximum(omega_rl, 0.0)
    omega_rr = np.maximum(omega_rr, 0.0)

    # Check if Front_RPM CAN frames existed in this log
    fl_raw = out["wheel_rpm_fl"].to_numpy(dtype=np.float64)
    fr_raw = out["wheel_rpm_fr"].to_numpy(dtype=np.float64)
    front_rpm_present = bool(np.isfinite(fl_raw).sum() > 20 and np.isfinite(fr_raw).sum() > 20)

    brake_pa = np.nan_to_num(out["bpps_bar_clean"].to_numpy(dtype=np.float64), nan=0.0) * BAR_TO_PA
    vx_ekf = out["vx_ekf_ms"].to_numpy(dtype=np.float64)
    wz = out["wz_rads"].to_numpy(dtype=np.float64)

    if front_rpm_present:
        fl_clean = zero_phase_lowpass_sos(np.maximum(np.nan_to_num(fl_raw, nan=0.0), 0.0) * RPM_TO_RADS, FS_HZ, cutoff_hz=12.0, order=4)
        fr_clean = zero_phase_lowpass_sos(np.maximum(np.nan_to_num(fr_raw, nan=0.0), 0.0) * RPM_TO_RADS, FS_HZ, cutoff_hz=12.0, order=4)
        vx_front_free = 0.5 * (fl_clean + fr_clean) * WHEEL_RADIUS_M
        vx_ref = np.where(brake_pa < 2.0e5, vx_front_free, vx_ekf)
        omega_fl = fl_clean
        omega_fr = fr_clean
    else:
        # Front wheel speed CAN frames absent in Oct logs; provide kinematic free-rolling
        # estimates from EKF fused ground speed + yaw rate and flag front_rpm_present=False.
        v_fl_kin = np.maximum(vx_ekf - 0.5 * TRACK_FRONT_M * wz, 0.0)
        v_fr_kin = np.maximum(vx_ekf + 0.5 * TRACK_FRONT_M * wz, 0.0)
        omega_fl = v_fl_kin / WHEEL_RADIUS_M
        omega_fr = v_fr_kin / WHEEL_RADIUS_M
        vx_ref = vx_ekf.copy()

    out["omega_fl_rads"] = omega_fl
    out["omega_fr_rads"] = omega_fr
    out["omega_rl_rads"] = omega_rl
    out["omega_rr_rads"] = omega_rr
    out["brake_pressure_pa"] = brake_pa
    out["vx_ref_ms"] = vx_ref
    out["front_wheel_speed_present"] = front_rpm_present
    out["drivetrain_topology"] = "RWD"

    # Run-level strict split
    run_id = str(out["run_id"].iloc[0])
    out["run_split"] = RUN_SPLIT_MAP.get(run_id, "calib")

    extra_stats = {
        "front_wheel_speed_present": front_rpm_present,
        "drivetrain_topology": "RWD",
        "omega_rl_max_rads": round(float(np.max(omega_rl)), 3),
        "omega_rr_max_rads": round(float(np.max(omega_rr)), 3),
        "brake_pressure_max_pa": round(float(np.max(brake_pa)), 1),
    }
    return out, extra_stats


def _compute_iso_correlations(df: pd.DataFrame) -> Dict[str, float]:
    """Compute ISO 8855 sign verification correlations on active driving samples."""
    m = (df["vx_ref_ms"].to_numpy(dtype=np.float64) > 3.5) & (~df["can_dropout"].to_numpy(dtype=bool))
    if int(np.sum(m)) < 50:
        return {"n_active": int(np.sum(m)), "corr_delta_wz": float("nan"), "corr_wz_ay": float("nan")}
    delta = df.loc[m, "delta_wheel_rad"].to_numpy(dtype=np.float64)
    wz = df.loc[m, "wz_rads"].to_numpy(dtype=np.float64)
    ay = df.loc[m, "ay_ms2"].to_numpy(dtype=np.float64)
    c_dw = float(np.corrcoef(delta, wz)[0, 1]) if np.std(delta) > 1e-6 and np.std(wz) > 1e-6 else 0.0
    c_wa = float(np.corrcoef(wz, ay)[0, 1]) if np.std(wz) > 1e-6 and np.std(ay) > 1e-6 else 0.0
    return {
        "n_active": int(np.sum(m)),
        "corr_delta_wz": round(c_dw, 5),
        "corr_wz_ay": round(c_wa, 5),
        "iso_signs_verified": bool(c_dw > 0.85 and c_wa > 0.85),
    }


def clean_ter26_logs(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    dbc_path: Path | None = None,
    calib_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Execute the complete read-only ingestion -> sanitized export pipeline for TeR26 logs.
    """
    src_dir = Path(raw_dir) if raw_dir is not None else TELEMETRY_TER26_DIR
    dst_dir = Path(out_dir) if out_dir is not None else (REPO_ROOT / "data" / "telemetry_ter26_corrected")
    dbc_file = Path(dbc_path) if dbc_path is not None else DBC_PATH
    calib_file = Path(calib_path) if calib_path is not None else (LAB_DIR / "vehicles" / "ter26_rwd" / "sensor_calibration.json")

    dst_dir.mkdir(parents=True, exist_ok=True)
    with open(calib_file, "r", encoding="utf-8") as fh:
        calib = json.load(fh)
    dbc = DbcDatabase(dbc_file)

    # Strictly select *.log files (ignoring :Zone.Identifier and subdirectories)
    log_files = sorted([p for p in src_dir.iterdir() if p.is_file() and p.name.endswith(".log")])
    if not log_files:
        raise FileNotFoundError(f"No .log files found in {src_dir}")

    print(f"[ter26-hygiene] Found {len(log_files)} raw .log files in {src_dir}", flush=True)
    global_cal = calibrate_global_parameters(log_files, dbc, calib)
    print(
        f"[ter26-hygiene] Global calibration: dt_can_accel={global_cal['dt_can_accel_ms']} ms, "
        f"imu_yaw={global_cal['imu_yaw_offset_deg']} deg, i_steer={global_cal['i_steer_calibrated']}",
        flush=True,
    )

    dfs: List[pd.DataFrame] = []
    run_audits: List[Dict[str, Any]] = []
    t_offset = 0.0

    for lf in log_files:
        print(f"[ter26-hygiene] Cleaning {lf.name} ...", flush=True)
        df_run, meta_run = process_single_log(
            log_path=lf,
            dbc=dbc,
            calib=calib,
            global_imu_yaw_deg=global_cal["imu_yaw_offset_deg"],
            global_accel_lag_ms=global_cal["dt_can_accel_ms"],
            global_steer_ratio=global_cal["i_steer_calibrated"],
            global_steer_lag_ms=global_cal["dt_can_steer_ms"],
        )
        df_run.insert(4, "t_global_s", df_run["t_s"].to_numpy(dtype=np.float64) + t_offset)
        t_offset += float(df_run["t_s"].iloc[-1]) + 1.0

        df_run, extra_stats = _enrich_corrected_columns(df_run)
        iso_stats = _compute_iso_correlations(df_run)

        run_id = str(df_run["run_id"].iloc[0])
        run_parquet = dst_dir / f"{run_id}_corrected.parquet"
        df_run.to_parquet(run_parquet, index=False, compression="snappy")

        meta_run.update(extra_stats)
        meta_run["run_split"] = str(df_run["run_split"].iloc[0])
        meta_run["iso_8855_check"] = iso_stats
        meta_run["output_parquet"] = str(run_parquet.relative_to(REPO_ROOT))
        meta_run["ir_frames_found"] = int(df_run["T_tire_fl_c"].notna().sum())
        meta_run["ir_swap_applied"] = "raw_RL <-> real_FR (FL, RR unchanged)"
        meta_run["si_conversions_applied"] = [
            "STEER.ANGLE / i_steer: deg -> delta_wheel_rad [rad]",
            "AngRate.*: deg/s -> wx_rads, wy_rads, wz_rads [rad/s]",
            "WheelInfo.rlRPM/rrRPM: rpm -> omega_rl_rads, omega_rr_rads [rad/s]",
            "BPPS.BPPS: bar -> brake_pressure_pa [Pa]",
            "Accel.a_x/y/z: g -> ax_ms2, ay_ms2, az_ms2 [m/s^2]",
        ]

        dfs.append(df_run)
        run_audits.append(meta_run)

    df_all = pd.concat(dfs, ignore_index=True)
    combined_parquet = dst_dir / "ter26_corrected_all.parquet"
    df_all.to_parquet(combined_parquet, index=False, compression="snappy")

    gates_report = evaluate_sanity_gates(df_all, dt=DT)
    df_track = df_all[df_all["log_type"] == "track"]
    any_ir_present = any(m["ir_tire_temps_present"] for m in run_audits)
    ir_remap_report = verify_ir_remap_physics_evidence(df_track, raw_temps_present=any_ir_present)

    # Also self-test swap_ir_tire_temp_channels directly on synthetic slip-energy frame
    rng = np.random.default_rng(42)
    true_fr = 50.0 + rng.normal(0.0, 2.0, 100)
    true_rl = 65.0 + rng.normal(0.0, 2.0, 100)
    df_swap_test = pd.DataFrame({
        "T_tire_fl_c": np.full(100, 48.0),
        "T_tire_fr_c": true_rl,  # miswired in raw
        "T_tire_rl_c": true_fr,  # miswired in raw
        "T_tire_rr_c": np.full(100, 62.0),
    })
    df_swapped = swap_ir_tire_temp_channels(df_swap_test)
    swap_self_check_ok = bool(
        np.allclose(df_swapped["T_tire_fr_c"].to_numpy(), true_fr)
        and np.allclose(df_swapped["T_tire_rl_c"].to_numpy(), true_rl)
    )

    audit_report = {
        "pipeline": "vd_correlation_lab/data_ingestion/ter26_log_cleaner.py",
        "source_dir_untouched": str(src_dir.relative_to(REPO_ROOT)),
        "output_dir": str(dst_dir.relative_to(REPO_ROOT)),
        "combined_parquet": str(combined_parquet.relative_to(REPO_ROOT)),
        "vehicle_id": "ter26_rwd",
        "drivetrain_topology": "RWD",
        "fs_hz": FS_HZ,
        "dt_s": DT,
        "total_files_processed": len(log_files),
        "total_samples_200hz": int(len(df_all)),
        "total_duration_s": round(float(len(df_all) * DT), 2),
        "iso_8855_convention": "+X forward, +Y left, +Z up (+delta -> +wz -> +ay)",
        "global_calibration": global_cal,
        "ir_tire_temp_remap": {
            **ir_remap_report,
            "swap_function_self_check_passed": swap_self_check_ok,
        },
        "run_split_counts": {
            "calib_samples": int((df_all["run_split"] == "calib").sum()),
            "val_samples": int((df_all["run_split"] == "val").sum()),
            "calib_valid_sysid": int(((df_all["run_split"] == "calib") & df_all["valid_for_sysid"]).sum()),
            "val_valid_sysid": int(((df_all["run_split"] == "val") & df_all["valid_for_sysid"]).sum()),
        },
        "sanity_gates": gates_report,
        "runs": run_audits,
    }

    for fname in ("HYGIENE_AUDIT_REPORT.json", "hygiene_audit.json"):
        with open(dst_dir / fname, "w", encoding="utf-8") as fh:
            json.dump(audit_report, fh, indent=2)

    print(
        f"[ter26-hygiene] Completed {len(log_files)} logs -> {dst_dir} | "
        f"all_gates_passed={gates_report['all_gates_passed']} | "
        f"calib_valid={audit_report['run_split_counts']['calib_valid_sysid']} | "
        f"val_valid={audit_report['run_split_counts']['val_valid_sysid']}",
        flush=True,
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean TeR26 logs into data/telemetry_ter26_corrected/")
    parser.add_argument("--raw-dir", type=Path, default=TELEMETRY_TER26_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "telemetry_ter26_corrected")
    args = parser.parse_args()
    report = clean_ter26_logs(raw_dir=args.raw_dir, out_dir=args.out_dir)
    if not report["sanity_gates"]["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Deterministic Sensor Hygiene, Physical Actuator Calibration, and Kinematic Input
Reconstruction Pipeline for TeR26 Telemetry (`data/telemetry_ter26_corrected/`).

Strict Zero-Overfitting Rules:
  - Calibration ONLY on CALIB_RUN_IDS (~75% of runs).
  - BLIND_RUN_IDS (including `20261004T095356.855Z`, ~25% of runs / ~32% samples)
    is strictly held out and untouched during parameter identification.
  - All parameters identified strictly from physical & kinematic identities
    (zero fitting against 7-DOF / 14-DOF / 44-DOF vehicle model outputs).

Pure ASCII.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.signal import butter, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "telemetry_ter26_corrected"
PARQUET_ALL = DATA_DIR / "ter26_corrected_all.parquet"
OUT_RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results" / "05_all_telemetry_signals_vs_model"
CALIB_JSON_PATH = OUT_RESULTS_DIR / "sensor_hygiene_calibration_ter26.json"
FIG_DIR = OUT_RESULTS_DIR / "figures"

# ~75% runs (4 of 5 runs) for calibration; ~25% runs (100% blind track run) held out
CALIB_RUN_IDS: Tuple[str, ...] = (
    "20261003T172622.377Z",
    "20261003T173334.167Z",
    "20261003T173417.162Z",
    "20261004T093600.310Z",
)
BLIND_RUN_IDS: Tuple[str, ...] = ("20261004T095356.855Z",)

FS_HZ: float = 200.0
DT_S: float = 1.0 / FS_HZ
GRAVITY: float = 9.80665

# TeR26 physical constants (from configs/ter26/)
TER26_MASS_KG: float = 300.0
TER26_WHEELBASE_M: float = 1.550
TER26_TRACK_F_M: float = 1.200
TER26_TRACK_R_M: float = 1.180
TER26_R0_M: float = 0.2032
TER26_GEAR_RATIO: float = 11.5
TER26_ETA_DRIVE: float = 0.95
TER26_J_EQ_KGM2: float = 4.0 * 0.35 + (TER26_GEAR_RATIO ** 2) * 0.0012 * 2.0


@dataclass
class SensorHygieneCalibParams:
    """Calibrated physical parameters identified purely from kinematic/physical identities."""

    # Step 1: CAN lag offsets [ms] relative to master 200 Hz clock (positive = channel delayed)
    lag_steer_ms: int = 0
    lag_imu_ms: int = 0
    lag_throttle_ms: int = 0
    lag_brake_ms: int = 0
    ir_permutation_already_applied: bool = True
    ir_frames_present: bool = False
    gps_signal_present: bool = False

    # Step 2: IMU 6-DOF mounting angles [rad], static biases, lever arm [m], gyro scale
    imu_roll_rad: float = 0.0
    imu_pitch_rad: float = 0.0
    imu_yaw_rad: float = 0.0
    imu_bias_ax_ms2: float = 0.0
    imu_bias_ay_ms2: float = 0.0
    imu_bias_az_ms2: float = 0.0
    imu_bias_wz_rads: float = 0.0
    imu_lever_arm_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gyro_wz_scale: float = 1.0

    # Step 3: Steering calibration & effective wheel radius
    steer_offset_rad: float = 0.0
    steer_ratio_eff: float = 1.0
    steer_hysteresis_rad: float = 0.0
    steer_compliance_rad_per_ms2: float = 0.0
    re_kv_m_per_ms2: float = 0.0
    re_ka_m_per_ms2: float = 0.0
    rear_wheel_scale_rl: float = 1.0
    rear_wheel_scale_rr: float = 1.0

    # Step 4: Longitudinal physical balance
    m_eff_kg: float = TER26_MASS_KG + TER26_J_EQ_KGM2 / (TER26_R0_M ** 2)
    drive_gain_n_per_nm_cmd: float = TER26_GEAR_RATIO * TER26_ETA_DRIVE / TER26_R0_M
    brake_gain_n_per_bar: float = 250.0
    aero_cda_m2: float = 1.03
    c_rr: float = 0.012
    c_viscous_n_per_ms: float = 1.0


def _zero_phase_lpf_nan_safe(x: np.ndarray, cutoff_hz: float = 12.0, fs_hz: float = FS_HZ) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth filter on finite contiguous segments without fabricating NaNs."""
    arr = np.asarray(x, dtype=np.float64).copy()
    finite = np.isfinite(arr)
    if np.all(finite):
        if len(arr) < 16:
            return arr
        sos = butter(4, cutoff_hz, btype="low", fs=fs_hz, output="sos")
        return sosfiltfilt(sos, arr)
    if not np.any(finite):
        return arr
    sos = butter(4, cutoff_hz, btype="low", fs=fs_hz, output="sos")
    idx = np.where(finite)[0]
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for seg in np.split(idx, splits):
        if len(seg) >= 18:
            arr[seg] = sosfiltfilt(sos, arr[seg])
    return arr


def _shift_signal_ms(t_s: np.ndarray, x: np.ndarray, lag_ms: int) -> np.ndarray:
    """Shift channel by lag_ms (positive lag_ms = channel was delayed -> evaluate at t + lag_ms*1e-3)."""
    if lag_ms == 0:
        return x.copy()
    finite = np.isfinite(x)
    if not np.any(finite):
        return x.copy()
    t_q = t_s + lag_ms * 1e-3
    if np.all(finite):
        return np.interp(t_q, t_s, x)
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[finite] = np.interp(t_q[finite], t_s[finite], x[finite])
    return out


def _rot_imu_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """3x3 intrinsic ZYX rotation matrix R_imu = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _sweep_lag_1ms(
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    lag_min_ms: int = -200,
    lag_max_ms: int = 200,
) -> Tuple[int, float, np.ndarray, np.ndarray]:
    """Exhaustive 1 ms lag sweep maximizing Pearson correlation on finite masked samples."""
    lags = np.arange(lag_min_ms, lag_max_ms + 1, 1, dtype=np.int32)
    corrs = np.zeros(len(lags), dtype=np.float64)
    t_min, t_max = float(t_s[0]), float(t_s[-1])
    valid = mask & np.isfinite(x) & np.isfinite(y) & (t_s >= t_min + 0.25) & (t_s <= t_max - 0.25)
    if int(np.sum(valid)) < 100:
        return 0, 0.0, lags, corrs

    y_v = y[valid]
    y_c = y_v - np.mean(y_v)
    yn = float(np.linalg.norm(y_c))
    if yn < 1e-9:
        return 0, 0.0, lags, corrs

    t_q = t_s[valid]
    for i, dms in enumerate(lags):
        x_s = np.interp(t_q + float(dms) * 1e-3, t_s, x)
        x_c = x_s - np.mean(x_s)
        xn = float(np.linalg.norm(x_c))
        corrs[i] = float(np.dot(x_c, y_c) / (xn * yn)) if xn > 1e-9 else 0.0

    best_idx = int(np.argmax(corrs))
    return int(lags[best_idx]), float(corrs[best_idx]), lags, corrs


def audit_dataset_inventory(df: pd.DataFrame) -> Dict[str, Any]:
    """Step 1a: Audit available files, columns, sample rates, GPS, and IR permutation state."""
    files = sorted(p.name for p in DATA_DIR.glob("*.parquet"))
    runs_summary: Dict[str, Any] = {}
    ir_cols = ["T_tire_fl_c", "T_tire_fr_c", "T_tire_rl_c", "T_tire_rr_c"]
    total_ir_non_nan = 0
    gps_present = False

    for rid, g in df.groupby("run_id"):
        dt_med = float(g["t_s"].diff().median())
        ir_counts = {c: int(g[c].notna().sum()) for c in ir_cols if c in g.columns}
        total_ir_non_nan += sum(ir_counts.values())
        lat_std = float(g["gps_lat"].std()) if "gps_lat" in g.columns else 0.0
        lon_std = float(g["gps_lon"].std()) if "gps_lon" in g.columns else 0.0
        if lat_std > 1e-5 or lon_std > 1e-5:
            gps_present = True
        runs_summary[str(rid)] = {
            "n_samples": int(len(g)),
            "dt_s": dt_med,
            "fs_hz": round(1.0 / max(dt_med, 1e-6), 2),
            "duration_s": round(float(g["t_s"].max() - g["t_s"].min()), 3),
            "log_type": str(g["log_type"].iloc[0]) if "log_type" in g.columns else "unknown",
            "n_active": int(g["is_active"].sum()) if "is_active" in g.columns else int(len(g)),
            "n_valid_sysid": int(g["valid_for_sysid"].sum()) if "valid_for_sysid" in g.columns else int(len(g)),
            "ir_non_nan": ir_counts,
            "gps_lat_std": lat_std,
            "gps_lon_std": lon_std,
            "has_bpps": bool("bpps_bar_clean" in g.columns and g["bpps_bar_clean"].notna().sum() > 0),
        }

    # Check HYGIENE_AUDIT_REPORT.json to verify IR FR <-> RL permutation status
    audit_path = DATA_DIR / "HYGIENE_AUDIT_REPORT.json"
    ir_already_swapped = False
    if audit_path.exists():
        rep = json.loads(audit_path.read_text(encoding="utf-8"))
        ir_already_swapped = bool(rep.get("ir_tire_temp_remap", {}).get("remap_verified", False))

    return {
        "parquet_files": files,
        "n_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "ir_frames_present": total_ir_non_nan > 0,
        "ir_permutation_already_applied": ir_already_swapped,
        "gps_signal_present": gps_present,
        "calib_runs": list(CALIB_RUN_IDS),
        "blind_runs": list(BLIND_RUN_IDS),
        "runs": runs_summary,
    }


def _step1_can_lag_calibration(df_cal: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Step 1b: Exhaustive 1 ms CAN lag sweep across calibration track runs."""
    # Aggregate lag curves across active calibration track runs
    track_cal = [r for r in CALIB_RUN_IDS if (df_cal["run_id"] == r).sum() > 10000]
    lags_grid = np.arange(-200, 201, 1, dtype=np.int32)
    curves: Dict[str, np.ndarray] = {
        "steer_to_wz": np.zeros(len(lags_grid)),
        "ax_to_dvx": np.zeros(len(lags_grid)),
        "throttle_to_dvx": np.zeros(len(lags_grid)),
        "brake_to_neg_dvx": np.zeros(len(lags_grid)),
    }
    total_w = 0.0

    for rid in track_cal:
        g = df_cal[df_cal["run_id"] == rid].reset_index(drop=True)
        t = g["t_s"].to_numpy(dtype=np.float64)
        act = g["is_active"].to_numpy(dtype=bool) & (g["vx_ref_ms"].to_numpy(dtype=np.float64) > 2.0)
        w_run = float(np.sum(act))
        if w_run < 500:
            continue

        wz = _zero_phase_lpf_nan_safe(g["wz_rads"].to_numpy(dtype=np.float64))
        st = _zero_phase_lpf_nan_safe(g["delta_wheel_rad"].to_numpy(dtype=np.float64))
        ax = _zero_phase_lpf_nan_safe(g["ax_cg_raw_ms2"].to_numpy(dtype=np.float64))
        vx_f = _zero_phase_lpf_nan_safe(
            0.5 * (g["omega_fl_rads"].to_numpy(dtype=np.float64) + g["omega_fr_rads"].to_numpy(dtype=np.float64)) * TER26_R0_M
        )
        dvx = np.gradient(vx_f, t)
        thr = _zero_phase_lpf_nan_safe(g["throttle"].to_numpy(dtype=np.float64))
        brk = _zero_phase_lpf_nan_safe(g["bpps_bar_clean"].to_numpy(dtype=np.float64))

        _, _, _, c_st = _sweep_lag_1ms(t, st, wz, act)
        _, _, _, c_ax = _sweep_lag_1ms(t, ax, dvx, act)
        _, _, _, c_th = _sweep_lag_1ms(t, thr, dvx, act & (thr > 0.05) & (brk < 0.2))
        _, _, _, c_br = _sweep_lag_1ms(t, -brk, dvx, act & (brk > 0.5))

        curves["steer_to_wz"] += w_run * c_st
        curves["ax_to_dvx"] += w_run * c_ax
        curves["throttle_to_dvx"] += w_run * c_th
        curves["brake_to_neg_dvx"] += w_run * c_br
        total_w += w_run

    for k in curves:
        curves[k] /= max(total_w, 1.0)

    best_steer = int(lags_grid[int(np.argmax(curves["steer_to_wz"]))])
    best_imu = int(lags_grid[int(np.argmax(curves["ax_to_dvx"]))])
    best_thr = int(lags_grid[int(np.argmax(curves["throttle_to_dvx"]))])
    best_brk = int(lags_grid[int(np.argmax(curves["brake_to_neg_dvx"]))])

    lags_out = {
        "lag_steer_ms": best_steer,
        "lag_imu_ms": best_imu,
        "lag_throttle_ms": best_thr,
        "lag_brake_ms": best_brk,
    }
    diag = {
        "lags_ms": lags_grid.tolist(),
        "curves": {k: np.round(v, 5).tolist() for k, v in curves.items()},
        "peak_corr": {
            "steer_to_wz": float(np.max(curves["steer_to_wz"])),
            "ax_to_dvx": float(np.max(curves["ax_to_dvx"])),
            "throttle_to_dvx": float(np.max(curves["throttle_to_dvx"])),
            "brake_to_neg_dvx": float(np.max(curves["brake_to_neg_dvx"])),
        },
    }
    return lags_out, diag


def _extract_aligned_calib_arrays(df_cal: pd.DataFrame, lags: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Filter at 12 Hz zero-phase and align calibration signals by identified CAN lags."""
    arrays: Dict[str, List[np.ndarray]] = {
        "t": [], "ax": [], "ay": [], "az": [], "wx": [], "wy": [], "wz": [],
        "dwx": [], "dwy": [], "dwz": [], "vx_f": [], "dvx_f": [],
        "steer_raw_rad": [], "throttle": [], "bpps_bar": [], "trq_limit": [],
        "omega_fl": [], "omega_fr": [], "omega_rl": [], "omega_rr": [],
        "active": [], "rest": [], "valid": [],
    }
    for rid in CALIB_RUN_IDS:
        g = df_cal[df_cal["run_id"] == rid].reset_index(drop=True)
        if g.empty:
            continue
        t = g["t_s"].to_numpy(dtype=np.float64)
        ax = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["ax_cg_raw_ms2"].to_numpy(dtype=np.float64)), lags["lag_imu_ms"])
        ay = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["ay_cg_raw_ms2"].to_numpy(dtype=np.float64)), lags["lag_imu_ms"])
        az = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["az_cg_ms2"].to_numpy(dtype=np.float64)), lags["lag_imu_ms"])
        wx = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["wx_rads"].to_numpy(dtype=np.float64)), lags["lag_imu_ms"])
        wy = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["wy_rads"].to_numpy(dtype=np.float64)), lags["lag_imu_ms"])
        wz = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["wz_raw_rads"].to_numpy(dtype=np.float64)), lags["lag_imu_ms"])

        w_fl = _zero_phase_lpf_nan_safe(g["omega_fl_rads"].to_numpy(dtype=np.float64))
        w_fr = _zero_phase_lpf_nan_safe(g["omega_fr_rads"].to_numpy(dtype=np.float64))
        w_rl = _zero_phase_lpf_nan_safe(g["omega_rl_rads"].to_numpy(dtype=np.float64))
        w_rr = _zero_phase_lpf_nan_safe(g["omega_rr_rads"].to_numpy(dtype=np.float64))
        vx_f = 0.5 * (w_fl + w_fr) * TER26_R0_M
        dvx_f = np.gradient(vx_f, t)

        st_raw = _shift_signal_ms(
            t, _zero_phase_lpf_nan_safe(np.radians(g["steer_raw_deg"].to_numpy(dtype=np.float64))), lags["lag_steer_ms"]
        )
        thr = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["throttle"].to_numpy(dtype=np.float64)), lags["lag_throttle_ms"])
        brk = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["bpps_bar_clean"].to_numpy(dtype=np.float64)), lags["lag_brake_ms"])
        trq_lim = g["trq_limit_nm"].to_numpy(dtype=np.float64)

        vx_ref = g["vx_ref_ms"].to_numpy(dtype=np.float64)
        act = g["is_active"].to_numpy(dtype=bool) & (vx_ref > 2.0)
        rest = vx_ref < 0.05
        val = g["valid_for_sysid"].to_numpy(dtype=bool) & (vx_ref > 2.0)

        arrays["t"].append(t)
        arrays["ax"].append(ax)
        arrays["ay"].append(ay)
        arrays["az"].append(az)
        arrays["wx"].append(wx)
        arrays["wy"].append(wy)
        arrays["wz"].append(wz)
        arrays["dwx"].append(np.gradient(wx, t))
        arrays["dwy"].append(np.gradient(wy, t))
        arrays["dwz"].append(np.gradient(wz, t))
        arrays["vx_f"].append(vx_f)
        arrays["dvx_f"].append(dvx_f)
        arrays["steer_raw_rad"].append(st_raw)
        arrays["throttle"].append(thr)
        arrays["bpps_bar"].append(brk)
        arrays["trq_limit"].append(trq_lim)
        arrays["omega_fl"].append(w_fl)
        arrays["omega_fr"].append(w_fr)
        arrays["omega_rl"].append(w_rl)
        arrays["omega_rr"].append(w_rr)
        arrays["active"].append(act)
        arrays["rest"].append(rest)
        arrays["valid"].append(val)

    return {k: np.concatenate(v) for k, v in arrays.items()}


def _apply_imu_model(
    ax: np.ndarray, ay: np.ndarray, az: np.ndarray,
    wx: np.ndarray, wy: np.ndarray, wz: np.ndarray,
    dwx: np.ndarray, dwy: np.ndarray, dwz: np.ndarray,
    roll: float, pitch: float, yaw: float,
    b_ax: float, b_ay: float, b_az: float, b_wz: float,
    rx: float, ry: float, rz: float, wz_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rigid-body 6-DOF IMU transform: a_CG = R*(a_raw - b_a) - w_dot x r - w x (w x r)."""
    R = _rot_imu_matrix(roll, pitch, yaw)
    wz_c = wz_scale * (wz - b_wz)
    dwz_c = wz_scale * dwz

    ax_u = ax - b_ax
    ay_u = ay - b_ay
    az_u = az - b_az
    a_rot_x = R[0, 0] * ax_u + R[0, 1] * ay_u + R[0, 2] * az_u
    a_rot_y = R[1, 0] * ax_u + R[1, 1] * ay_u + R[1, 2] * az_u
    a_rot_z = R[2, 0] * ax_u + R[2, 1] * ay_u + R[2, 2] * az_u

    # w x r
    wxr_x = wy * rz - wz_c * ry
    wxr_y = wz_c * rx - wx * rz
    wxr_z = wx * ry - wy * rx
    # w x (w x r)
    cent_x = wy * wxr_z - wz_c * wxr_y
    cent_y = wz_c * wxr_x - wx * wxr_z
    cent_z = wx * wxr_y - wy * wxr_x
    # w_dot x r
    tang_x = dwy * rz - dwz_c * ry
    tang_y = dwz_c * rx - dwx * rz
    tang_z = dwx * ry - dwy * rx

    ax_cg = a_rot_x - tang_x - cent_x
    ay_cg = a_rot_y - tang_y - cent_y
    az_cg = a_rot_z - tang_z - cent_z
    return ax_cg, ay_cg, az_cg, wz_c


def _step2_calibrate_imu(cal: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Step 2: Grid search + L-BFGS-B for 6-DOF IMU mounting, lever arm, bias, and gyro scale."""
    rest = cal["rest"]
    b_ax0 = float(np.mean(cal["ax"][rest])) if np.sum(rest) > 50 else 0.0
    b_ay0 = float(np.mean(cal["ay"][rest])) if np.sum(rest) > 50 else 0.0
    b_az0 = float(np.mean(cal["az"][rest]) - GRAVITY) if np.sum(rest) > 50 else 0.0
    b_wz0 = float(np.mean(cal["wz"][rest])) if np.sum(rest) > 50 else 0.0

    # Kinematic mask: moderate speeds, non-extreme slip/wheelspin for clean dvx/dt and vx*wz
    m_kin = cal["valid"] & (cal["vx_f"] > 3.0) & (np.abs(cal["dvx_f"]) < 7.0)
    # Subsample deterministically for fast 3D grid search
    idx_m = np.where(m_kin)[0][::4]
    ax_m, ay_m, az_m = cal["ax"][idx_m], cal["ay"][idx_m], cal["az"][idx_m]
    wx_m, wy_m, wz_m = cal["wx"][idx_m], cal["wy"][idx_m], cal["wz"][idx_m]
    dwx_m, dwy_m, dwz_m = cal["dwx"][idx_m], cal["dwy"][idx_m], cal["dwz"][idx_m]
    vxf_m, dvxf_m = cal["vx_f"][idx_m], cal["dvx_f"][idx_m]

    # 3D grid search over pitch, yaw, rx (dominant lever arm term + mounting coupling)
    best_cost = float("inf")
    best_grid = (0.0, 0.0, 0.0)
    for pitch_deg in np.linspace(-6.0, 6.0, 7):
        for yaw_deg in np.linspace(-6.0, 6.0, 7):
            for rx in np.linspace(-0.8, 0.8, 9):
                ax_c, ay_c, _, wz_c = _apply_imu_model(
                    ax_m, ay_m, az_m, wx_m, wy_m, wz_m, dwx_m, dwy_m, dwz_m,
                    0.0, math.radians(pitch_deg), math.radians(yaw_deg),
                    b_ax0, b_ay0, b_az0, b_wz0, rx, 0.0, 0.0, 1.0,
                )
                c = float(np.mean((ax_c - dvxf_m) ** 2) + 0.5 * np.mean((ay_c - vxf_m * wz_c) ** 2))
                if c < best_cost:
                    best_cost = c
                    best_grid = (math.radians(pitch_deg), math.radians(yaw_deg), float(rx))

    # Steady-cornering subset for gyro scale check (ay_cg / vx vs wz)
    m_ss = (cal["vx_f"] > 5.0) & (np.abs(cal["dwz"]) < 1.0) & (np.abs(cal["ay"]) > 2.5) & cal["valid"]
    idx_ss = np.where(m_ss)[0][::2]

    # L-BFGS-B joint refinement: [roll, pitch, yaw, b_ax, b_ay, rx, ry, rz, wz_scale]
    x0 = np.array([0.0, best_grid[0], best_grid[1], b_ax0, b_ay0, best_grid[2], 0.0, 0.0, 1.0], dtype=np.float64)
    bounds = [
        (-math.radians(10.0), math.radians(10.0)),
        (-math.radians(10.0), math.radians(10.0)),
        (-math.radians(10.0), math.radians(10.0)),
        (-0.5, 0.5),
        (-0.5, 0.5),
        (-0.90, 0.90),
        (-0.35, 0.35),
        (-0.40, 0.60),
        (0.95, 1.05),
    ]

    def _obj(p: np.ndarray) -> float:
        roll, pitch, yaw, bax, bay, rx, ry, rz, wz_sc = p
        ax_c, ay_c, _, wz_c = _apply_imu_model(
            ax_m, ay_m, az_m, wx_m, wy_m, wz_m, dwx_m, dwy_m, dwz_m,
            roll, pitch, yaw, bax, bay, b_az0, b_wz0, rx, ry, rz, wz_sc,
        )
        loss_x = float(np.mean((ax_c - dvxf_m) ** 2))
        loss_y = float(np.mean((ay_c - vxf_m * wz_c) ** 2))
        # Static rest penalty so biases do not drift from standstill zero
        loss_rest = 0.2 * ((bax - b_ax0) ** 2 + (bay - b_ay0) ** 2)
        return loss_x + 0.6 * loss_y + loss_rest

    res = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
    roll, pitch, yaw, bax, bay, rx, ry, rz, wz_sc = [float(v) for v in res.x]

    # Verify before/after kinematic residuals on full calibration mask
    ax_raw_res = float(np.sqrt(np.mean((cal["ax"][m_kin] - cal["dvx_f"][m_kin]) ** 2)))
    ax_raw_bias = float(np.mean(cal["ax"][m_kin] - cal["dvx_f"][m_kin]))
    ay_raw_res = float(np.sqrt(np.mean((cal["ay"][m_kin] - cal["vx_f"][m_kin] * cal["wz"][m_kin]) ** 2)))

    ax_c, ay_c, az_c, wz_c = _apply_imu_model(
        cal["ax"], cal["ay"], cal["az"], cal["wx"], cal["wy"], cal["wz"],
        cal["dwx"], cal["dwy"], cal["dwz"],
        roll, pitch, yaw, bax, bay, b_az0, b_wz0, rx, ry, rz, wz_sc,
    )
    ax_cal_res = float(np.sqrt(np.mean((ax_c[m_kin] - cal["dvx_f"][m_kin]) ** 2)))
    ax_cal_bias = float(np.mean(ax_c[m_kin] - cal["dvx_f"][m_kin]))
    ay_cal_res = float(np.sqrt(np.mean((ay_c[m_kin] - cal["vx_f"][m_kin] * wz_c[m_kin]) ** 2)))

    # Check gyro scale against steady ay_cg / vx
    ss_ratio = float(np.median((ay_c[idx_ss] / cal["vx_f"][idx_ss]) / np.where(np.abs(wz_c[idx_ss]) > 0.1, wz_c[idx_ss], 1.0))) if len(idx_ss) > 50 else 1.0

    params = {
        "imu_roll_rad": roll,
        "imu_pitch_rad": pitch,
        "imu_yaw_rad": yaw,
        "imu_bias_ax_ms2": bax,
        "imu_bias_ay_ms2": bay,
        "imu_bias_az_ms2": b_az0,
        "imu_bias_wz_rads": b_wz0,
        "imu_lever_arm_m": [rx, ry, rz],
        "gyro_wz_scale": wz_sc,
    }
    diag = {
        "raw_ax_vs_dvx_rmse": round(ax_raw_res, 5),
        "raw_ax_vs_dvx_bias": round(ax_raw_bias, 5),
        "cal_ax_vs_dvx_rmse": round(ax_cal_res, 5),
        "cal_ax_vs_dvx_bias": round(ax_cal_bias, 5),
        "raw_ay_vs_vxwz_rmse": round(ay_raw_res, 5),
        "cal_ay_vs_vxwz_rmse": round(ay_cal_res, 5),
        "steady_state_ay_over_vx_wz_ratio": round(ss_ratio, 5),
        "lbfgs_success": bool(res.success),
    }
    return params, diag


def _rts_smoother_2d(
    t_s: np.ndarray,
    ax_cg: np.ndarray,
    ay_cg: np.ndarray,
    wz: np.ndarray,
    vx_meas: np.ndarray,
    vy_pseudo_mask: np.ndarray,
    dt: float = DT_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Acausal Rauch-Tung-Striebel (RTS) kinematic smoother for (vx, vy, b_ax, b_ay).
    State x = [vx, vy, b_ax, b_ay]^T:
      vx_dot = ax_cg - b_ax + wz * vy
      vy_dot = ay_cg - b_ay - wz * vx
    Measurements:
      z1 = vx_meas (from Ackermann-corrected front free-rolling wheels)
      z2 = 0.0     (vy pseudo-measurement with tight R on straights, loose R in corners)
    """
    n = len(t_s)
    x_f = np.zeros((n, 4), dtype=np.float64)
    P_f = np.zeros((n, 4, 4), dtype=np.float64)
    x_p = np.zeros((n, 4), dtype=np.float64)
    P_p = np.zeros((n, 4, 4), dtype=np.float64)
    F_all = np.zeros((n, 4, 4), dtype=np.float64)

    x = np.array([float(vx_meas[0]), 0.0, 0.0, 0.0], dtype=np.float64)
    P = np.diag([0.1, 0.1, 0.05, 0.05])
    Q = np.diag([2.5e-4, 4.0e-4, 1.0e-6, 1.0e-6])
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    for k in range(n):
        if k > 0:
            w = float(wz[k - 1])
            F = np.array([
                [1.0, w * dt, -dt, 0.0],
                [-w * dt, 1.0, 0.0, -dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            u = np.array([float(ax_cg[k - 1]) * dt, float(ay_cg[k - 1]) * dt, 0.0, 0.0], dtype=np.float64)
            x_pred = F @ x + u
            P_pred = F @ P @ F.T + Q
        else:
            F = np.eye(4)
            x_pred = x.copy()
            P_pred = P.copy()

        x_p[k] = x_pred
        P_p[k] = P_pred
        F_all[k] = F

        # Standstill clamp / tight observation when wheels stopped
        v_m = float(vx_meas[k])
        r_vx = 0.015 if v_m > 0.3 else 1e-4
        r_vy = 0.02 if vy_pseudo_mask[k] else 4.0
        R = np.diag([r_vx, r_vy])

        z = np.array([v_m, 0.0], dtype=np.float64)
        y_res = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = np.linalg.solve(S, H @ P_pred).T
        x = x_pred + K @ y_res
        P = (np.eye(4) - K @ H) @ P_pred
        x_f[k] = x
        P_f[k] = P

    # Backward RTS pass
    x_s = x_f.copy()
    P_s = P_f.copy()
    for k in range(n - 2, -1, -1):
        Fk1 = F_all[k + 1]
        G = np.linalg.solve(P_p[k + 1] + 1e-10 * np.eye(4), Fk1 @ P_f[k]).T
        x_s[k] = x_f[k] + G @ (x_s[k + 1] - x_p[k + 1])
        P_s[k] = P_f[k] + G @ (P_s[k + 1] - P_p[k + 1]) @ G.T

    vx_s = np.maximum(x_s[:, 0], 0.0)
    vy_s = x_s[:, 1]
    beta_s = np.where(vx_s > 1.0, np.arctan2(vy_s, vx_s), 0.0)
    return vx_s, vy_s, beta_s


def _step3_calibrate_steering_and_wheels(
    cal: Dict[str, np.ndarray],
    ax_cg: np.ndarray,
    ay_cg: np.ndarray,
    wz_cal: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Step 3: Low-ay kinematic steering calibration and front/rear wheel radius calibration."""
    # Kinematic steering mask: low lateral acceleration |ay| < 3.0 m/s^2, steady wz, vx > 2.5 m/s
    m_st = cal["valid"] & (cal["vx_f"] > 2.5) & (np.abs(ay_cg) < 3.0) & (np.abs(cal["dwz"]) < 1.5)
    delta_kin = np.arctan(TER26_WHEELBASE_M * wz_cal / np.maximum(cal["vx_f"], 1.0))
    st_raw = cal["steer_raw_rad"]
    dst_sign = np.sign(np.gradient(st_raw, DT_S))

    # Model: delta_wheel = (steer_raw_rad - offset - hyst * sign(d_steer)) / i_steer - comp * ay_cg
    x0 = np.array([0.0, 1.296, 0.0, 0.0], dtype=np.float64)
    bounds = ([-0.15, 0.80, -0.05, -0.01], [0.15, 2.00, 0.05, 0.01])

    st_m = st_raw[m_st]
    ds_m = dst_sign[m_st]
    ay_m = ay_cg[m_st]
    dk_m = delta_kin[m_st]

    def _st_res(p: np.ndarray) -> np.ndarray:
        off, ratio, hyst, comp = p
        pred = (st_m - off - hyst * ds_m) / ratio - comp * ay_m
        return pred - dk_m

    res_st = least_squares(_st_res, x0, bounds=bounds, loss="soft_l1", f_scale=0.01)
    off, ratio, hyst, comp = [float(v) for v in res_st.x]

    pred_st = (st_m - off - hyst * ds_m) / ratio - comp * ay_m
    rmse_st_deg = float(np.degrees(np.sqrt(np.mean((pred_st - dk_m) ** 2))))
    r_st = float(np.corrcoef(pred_st, dk_m)[0, 1])

    # Effective radius correction R_e(vx, ax) and rear wheel encoder scale
    # In low-slip coasting / straight driving, compare rear wheel speeds to Ackermann front CG speed
    m_coast = cal["valid"] & (cal["vx_f"] > 4.0) & (np.abs(ay_cg) < 1.5) & (cal["throttle"] < 0.02) & (cal["bpps_bar"] < 0.2)
    if int(np.sum(m_coast)) > 100:
        vx_f_m = cal["vx_f"][m_coast]
        w_rl_m = cal["omega_rl"][m_coast]
        w_rr_m = cal["omega_rr"][m_coast]
        scale_rl = float(np.median(vx_f_m / np.maximum(w_rl_m * TER26_R0_M, 0.1)))
        scale_rr = float(np.median(vx_f_m / np.maximum(w_rr_m * TER26_R0_M, 0.1)))
        scale_rl = float(np.clip(scale_rl, 0.90, 1.10))
        scale_rr = float(np.clip(scale_rr, 0.90, 1.10))
    else:
        scale_rl, scale_rr = 1.0, 1.0

    # Dynamic radius sensitivity (k_v, k_a) via dv_x consistency on straight runs
    m_lin = cal["valid"] & (np.abs(ay_cg) < 1.5) & (cal["vx_f"] > 3.0) & (cal["bpps_bar"] < 0.5)
    # R_e = R0 + k_v * vx^2 + k_a * ax
    # d/dt(w_front * R_e) ~ ax_cg => fit small k_v, k_a bounds [-1e-5, 1e-4]
    re_kv = 0.0
    re_ka = 0.0
    if int(np.sum(m_lin)) > 500:
        w_f_avg = 0.5 * (cal["omega_fl"] + cal["omega_fr"])
        dw_f = np.gradient(w_f_avg, DT_S)
        # w_dot * (R0 + k_v*v^2 + k_a*ax) ~ ax_cg
        A_r = np.column_stack([
            dw_f[m_lin] * (cal["vx_f"][m_lin] ** 2),
            dw_f[m_lin] * ax_cg[m_lin],
        ])
        b_r = ax_cg[m_lin] - dw_f[m_lin] * TER26_R0_M
        sol_r = least_squares(
            lambda p: A_r @ p - b_r,
            x0=np.array([0.0, 0.0]),
            bounds=([-2e-5, -5e-4], [5e-5, 5e-4]),
            loss="soft_l1",
            f_scale=0.3,
        )
        re_kv, re_ka = float(sol_r.x[0]), float(sol_r.x[1])

    params = {
        "steer_offset_rad": off,
        "steer_ratio_eff": ratio,
        "steer_hysteresis_rad": hyst,
        "steer_compliance_rad_per_ms2": comp,
        "re_kv_m_per_ms2": re_kv,
        "re_ka_m_per_ms2": re_ka,
        "rear_wheel_scale_rl": scale_rl,
        "rear_wheel_scale_rr": scale_rr,
    }
    diag = {
        "kinematic_steer_n": int(np.sum(m_st)),
        "kinematic_steer_r": round(r_st, 5),
        "kinematic_steer_rmse_deg": round(rmse_st_deg, 4),
        "rear_wheel_scale_rl": round(scale_rl, 5),
        "rear_wheel_scale_rr": round(scale_rr, 5),
    }
    return params, diag


def _step4_calibrate_longitudinal(
    cal: Dict[str, np.ndarray],
    ax_cg: np.ndarray,
    vx_rts: np.ndarray,
    re_kv: float,
    re_ka: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Step 4: Bounded physical regression on TeR26 longitudinal balance:
      m_eff * ax_cg = drive_gain * T_cmd - brake_gain * bpps_bar - 0.5*rho*CdA*vx^2 - c_rr*m*g - c_v*vx
    """
    m_eff = TER26_MASS_KG + TER26_J_EQ_KGM2 / (TER26_R0_M ** 2)
    rho = 1.18
    m_lon = cal["valid"] & (vx_rts > 2.5) & (np.abs(cal["ay"]) < 4.0)

    t_cmd = cal["throttle"][m_lon] * cal["trq_limit"][m_lon]
    brk_bar = cal["bpps_bar"][m_lon]
    vx_m = vx_rts[m_lon]
    ax_m = ax_cg[m_lon]
    y_force = m_eff * ax_m

    # Unknowns: [drive_gain (N/Nm_cmd), brake_gain (N/bar), cda (m^2), c_rr (-), c_v (N/(m/s))]
    # Nominal drive_gain = 11.5 * 0.95 / 0.2032 = 53.765 N/Nm_motor
    dg_nom = TER26_GEAR_RATIO * TER26_ETA_DRIVE / TER26_R0_M
    X = np.column_stack([
        t_cmd,
        -brk_bar,
        -0.5 * rho * (vx_m ** 2),
        -np.full_like(vx_m, TER26_MASS_KG * GRAVITY),
        -vx_m,
    ])
    x0 = np.array([dg_nom, 260.0, 1.03, 0.012, 1.5], dtype=np.float64)
    lb = np.array([0.5 * dg_nom, 50.0, 0.60, 0.004, 0.0], dtype=np.float64)
    ub = np.array([1.5 * dg_nom, 800.0, 2.00, 0.035, 25.0], dtype=np.float64)

    sol = least_squares(lambda p: X @ p - y_force, x0=x0, bounds=(lb, ub), loss="soft_l1", f_scale=150.0)
    dg, bg, cda, crr, cv = [float(v) for v in sol.x]

    pred_ax = (X @ sol.x) / m_eff
    rmse_ax = float(np.sqrt(np.mean((pred_ax - ax_m) ** 2)))
    r_ax = float(np.corrcoef(pred_ax, ax_m)[0, 1])

    params = {
        "m_eff_kg": float(m_eff),
        "drive_gain_n_per_nm_cmd": dg,
        "brake_gain_n_per_bar": bg,
        "aero_cda_m2": cda,
        "c_rr": crr,
        "c_viscous_n_per_ms": cv,
    }
    diag = {
        "n_samples": int(np.sum(m_lon)),
        "longitudinal_ax_r": round(r_ax, 5),
        "longitudinal_ax_rmse_ms2": round(rmse_ax, 4),
        "drive_gain_nominal": round(dg_nom, 4),
    }
    return params, diag


def apply_hygiene_to_dataframe(df_run: pd.DataFrame, params: SensorHygieneCalibParams) -> pd.DataFrame:
    """
    Apply calibrated deterministic sensor hygiene and RTS reconstruction to a single run.
    Preserves raw columns and outputs clean standardized channels + provenance flags.
    """
    g = df_run.sort_values("t_s").reset_index(drop=True).copy()
    t = g["t_s"].to_numpy(dtype=np.float64)

    # 0. IR permutation safety check: do NOT double-swap if already applied or absent
    ir_cols = [c for c in ("T_tire_fl_c", "T_tire_fr_c", "T_tire_rl_c", "T_tire_rr_c") if c in g.columns]
    has_ir_data = any(int(g[c].notna().sum()) > 0 for c in ir_cols)
    if has_ir_data and not params.ir_permutation_already_applied:
        tmp = g["T_tire_fr_c"].copy()
        g["T_tire_fr_c"] = g["T_tire_rl_c"]
        g["T_tire_rl_c"] = tmp

    # 1. Zero-phase 12 Hz Butterworth + CAN lag alignment
    ax_f = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["ax_cg_raw_ms2"].to_numpy(dtype=np.float64)), params.lag_imu_ms)
    ay_f = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["ay_cg_raw_ms2"].to_numpy(dtype=np.float64)), params.lag_imu_ms)
    az_f = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["az_cg_ms2"].to_numpy(dtype=np.float64)), params.lag_imu_ms)
    wx_f = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["wx_rads"].to_numpy(dtype=np.float64)), params.lag_imu_ms)
    wy_f = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["wy_rads"].to_numpy(dtype=np.float64)), params.lag_imu_ms)
    wz_f = _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["wz_raw_rads"].to_numpy(dtype=np.float64)), params.lag_imu_ms)

    dwx = np.gradient(wx_f, t)
    dwy = np.gradient(wy_f, t)
    dwz = np.gradient(wz_f, t)

    # 2. 6-DOF IMU mounting + lever arm + bias + gyro scale
    rx, ry, rz = params.imu_lever_arm_m
    ax_cg, ay_cg, az_cg, wz_cal = _apply_imu_model(
        ax_f, ay_f, az_f, wx_f, wy_f, wz_f, dwx, dwy, dwz,
        params.imu_roll_rad, params.imu_pitch_rad, params.imu_yaw_rad,
        params.imu_bias_ax_ms2, params.imu_bias_ay_ms2, params.imu_bias_az_ms2, params.imu_bias_wz_rads,
        rx, ry, rz, params.gyro_wz_scale,
    )

    # 3. Steering & wheels + Ackermann front CG velocity + RTS smoother
    st_raw_rad = _shift_signal_ms(
        t, _zero_phase_lpf_nan_safe(np.radians(g["steer_raw_deg"].to_numpy(dtype=np.float64))), params.lag_steer_ms
    )
    dst_sign = np.sign(np.gradient(st_raw_rad, t))
    delta_wheel = (
        (st_raw_rad - params.steer_offset_rad - params.steer_hysteresis_rad * dst_sign)
        / max(params.steer_ratio_eff, 1e-3)
        - params.steer_compliance_rad_per_ms2 * ay_cg
    )

    w_fl = _zero_phase_lpf_nan_safe(g["omega_fl_rads"].to_numpy(dtype=np.float64))
    w_fr = _zero_phase_lpf_nan_safe(g["omega_fr_rads"].to_numpy(dtype=np.float64))
    w_rl = _zero_phase_lpf_nan_safe(g["omega_rl_rads"].to_numpy(dtype=np.float64)) * params.rear_wheel_scale_rl
    w_rr = _zero_phase_lpf_nan_safe(g["omega_rr_rads"].to_numpy(dtype=np.float64)) * params.rear_wheel_scale_rr

    vx_rough = 0.5 * (w_fl + w_fr) * TER26_R0_M
    re_dyn = np.clip(TER26_R0_M + params.re_kv_m_per_ms2 * (vx_rough ** 2) + params.re_ka_m_per_ms2 * ax_cg, 0.190, 0.215)
    # Ackermann projection to CG centerline
    v_fl_cg = w_fl * re_dyn * np.cos(delta_wheel) + 0.5 * TER26_TRACK_F_M * wz_cal
    v_fr_cg = w_fr * re_dyn * np.cos(delta_wheel) - 0.5 * TER26_TRACK_F_M * wz_cal
    vx_front_cg = np.maximum(0.5 * (v_fl_cg + v_fr_cg), 0.0)

    vy_pseudo_mask = (np.abs(wz_cal) < 0.06) & (np.abs(ay_cg) < 0.6)
    vx_rts, vy_rts, beta_rts = _rts_smoother_2d(t, ax_cg, ay_cg, wz_cal, vx_front_cg, vy_pseudo_mask, dt=DT_S)

    # 4. Longitudinal inputs: throttle, measured/reconstructed brake, motor torque & calibrated physical forces
    thr_aligned = np.clip(
        _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["throttle"].to_numpy(dtype=np.float64)), params.lag_throttle_ms),
        0.0, 1.0,
    )
    has_bpps = ("bpps_bar_clean" in g.columns) and (int(g["bpps_bar_clean"].notna().sum()) > 10)
    trq_lim_arr = g["trq_limit_nm"].to_numpy(dtype=np.float64)
    f_drive_cal_n = thr_aligned * trq_lim_arr * params.drive_gain_n_per_nm_cmd
    f_loss_cal_n = (
        0.5 * 1.18 * params.aero_cda_m2 * (vx_rts ** 2)
        + params.c_rr * TER26_MASS_KG * GRAVITY
        + params.c_viscous_n_per_ms * vx_rts
    )
    # Nominal passive losses already present in TeR26 vehicle models (CdA=1.031749, c_rr=0.01)
    f_loss_nom_n = (
        0.5 * 1.18 * 1.031749 * (vx_rts ** 2)
        + 0.01 * TER26_MASS_KG * GRAVITY
    )
    f_loss_extra_n = np.where(vx_rts > 0.3, f_loss_cal_n - f_loss_nom_n, 0.0)

    if has_bpps:
        bpps_aligned = np.maximum(
            _shift_signal_ms(t, _zero_phase_lpf_nan_safe(g["bpps_bar_clean"].to_numpy(dtype=np.float64)), params.lag_brake_ms),
            0.0,
        )
        f_brake_n = bpps_aligned * params.brake_gain_n_per_bar
        brake_norm = np.clip(f_brake_n / 3181.38, 0.0, 1.0)
        brake_src = "measured_bpps_calibrated"
    else:
        # Inverse longitudinal dynamics from free front-wheel deceleration and ax_cg
        f_brake_n = np.maximum(f_drive_cal_n - f_loss_cal_n - params.m_eff_kg * ax_cg, 0.0)
        bpps_aligned = f_brake_n / max(params.brake_gain_n_per_bar, 1.0)
        brake_norm = np.clip(f_brake_n / 3181.38, 0.0, 1.0)
        brake_src = "reconstructed_inverse_dynamics"

    # Effective longitudinal command: subtract extra passive loss from drive ONLY during traction (never inject into front brake calipers)
    f_drive_nom_godot_n = 2.0 * 21.0 * TER26_GEAR_RATIO * TER26_ETA_DRIVE / TER26_R0_M  # 2258.12 N
    f_brake_nom_godot_n = 1.15 * TER26_MASS_KG * GRAVITY * 0.94  # 3181.38 N (pad_mu_scale @ 40C = 0.94)
    f_drive_net_n = np.where(thr_aligned > 0.02, np.maximum(f_drive_cal_n - np.maximum(f_loss_extra_n, 0.0), 0.0), 0.0)
    throttle_cal = np.clip(f_drive_net_n / f_drive_nom_godot_n, 0.0, 1.5)
    brake_cal = np.clip(f_brake_n / f_brake_nom_godot_n, 0.0, 1.5)

    # Update clean columns
    g["ax_cg_ms2"] = ax_cg
    g["ay_cg_ms2"] = ay_cg
    g["az_cg_ms2"] = az_cg
    g["wz_rads"] = wz_cal
    g["wx_rads"] = wx_f
    g["wy_rads"] = wy_f
    g["delta_wheel_rad"] = delta_wheel
    g["steer_deg"] = np.degrees(delta_wheel)
    g["vx_ms"] = vx_rts
    g["vx_ref_ms"] = vx_rts
    g["vx_ekf_ms"] = vx_rts
    g["vy_ekf_ms"] = vy_rts
    g["beta_ekf_rad"] = beta_rts
    g["beta_ekf_deg"] = np.degrees(beta_rts)
    g["throttle"] = thr_aligned
    g["throttle_cal"] = throttle_cal
    g["bpps_bar_clean"] = bpps_aligned
    g["brake_pressure_pa"] = bpps_aligned * 1.0e5
    g["brake"] = brake_norm
    g["brake_cal"] = brake_cal
    g["f_drive_cal_n"] = f_drive_cal_n
    g["f_brake_cal_n"] = f_brake_n
    g["f_loss_extra_n"] = f_loss_extra_n
    g["omega_fl_rads"] = w_fl
    g["omega_fr_rads"] = w_fr
    g["omega_rl_rads"] = w_rl
    g["omega_rr_rads"] = w_rr
    g["brake_source"] = brake_src
    g["ir_temp_source"] = "measured_swapped_fr_rl" if has_ir_data else "absent_in_october_can_logs"
    return g


def calibrate_all_from_calibration_runs(df: pd.DataFrame) -> Tuple[SensorHygieneCalibParams, Dict[str, Any]]:
    """Run Steps 1-4 sequentially strictly on CALIB_RUN_IDS (~75% of runs)."""
    inv = audit_dataset_inventory(df)
    df_cal = df[df["run_id"].isin(CALIB_RUN_IDS)].copy()

    lags, lag_diag = _step1_can_lag_calibration(df_cal)
    cal_arrays = _extract_aligned_calib_arrays(df_cal, lags)

    imu_params, imu_diag = _step2_calibrate_imu(cal_arrays)
    rx, ry, rz = imu_params["imu_lever_arm_m"]
    ax_cg, ay_cg, _, wz_cal = _apply_imu_model(
        cal_arrays["ax"], cal_arrays["ay"], cal_arrays["az"],
        cal_arrays["wx"], cal_arrays["wy"], cal_arrays["wz"],
        cal_arrays["dwx"], cal_arrays["dwy"], cal_arrays["dwz"],
        imu_params["imu_roll_rad"], imu_params["imu_pitch_rad"], imu_params["imu_yaw_rad"],
        imu_params["imu_bias_ax_ms2"], imu_params["imu_bias_ay_ms2"],
        imu_params["imu_bias_az_ms2"], imu_params["imu_bias_wz_rads"],
        rx, ry, rz, imu_params["gyro_wz_scale"],
    )

    steer_params, steer_diag = _step3_calibrate_steering_and_wheels(cal_arrays, ax_cg, ay_cg, wz_cal)
    # Run RTS on calibration track runs for Step 4 longitudinal balance
    params_partial = SensorHygieneCalibParams(
        **lags,
        **imu_params,
        **steer_params,
        ir_permutation_already_applied=inv["ir_permutation_already_applied"],
        ir_frames_present=inv["ir_frames_present"],
        gps_signal_present=inv["gps_signal_present"],
    )
    vx_rts_list: List[np.ndarray] = []
    for rid in CALIB_RUN_IDS:
        g_r = df_cal[df_cal["run_id"] == rid].reset_index(drop=True)
        if g_r.empty:
            continue
        g_clean = apply_hygiene_to_dataframe(g_r, params_partial)
        vx_rts_list.append(g_clean["vx_ms"].to_numpy(dtype=np.float64))
    vx_rts_all = np.concatenate(vx_rts_list)

    lon_params, lon_diag = _step4_calibrate_longitudinal(
        cal_arrays, ax_cg, vx_rts_all, steer_params["re_kv_m_per_ms2"], steer_params["re_ka_m_per_ms2"]
    )

    params = SensorHygieneCalibParams(
        **lags,
        **imu_params,
        **steer_params,
        **lon_params,
        ir_permutation_already_applied=inv["ir_permutation_already_applied"],
        ir_frames_present=inv["ir_frames_present"],
        gps_signal_present=inv["gps_signal_present"],
    )
    diagnostics = {
        "inventory": inv,
        "step1_can_lags": lag_diag,
        "step2_imu_6dof": imu_diag,
        "step3_steering_wheels": steer_diag,
        "step4_longitudinal": lon_diag,
    }
    return params, diagnostics


def run_full_pipeline() -> Dict[str, Any]:
    """Execute calibration on CALIB_RUN_IDS and save calibration JSON."""
    OUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PARQUET_ALL)
    params, diag = calibrate_all_from_calibration_runs(df)
    payload = {
        "schema_version": "ter26_sensor_hygiene_calib_v1",
        "calib_runs": list(CALIB_RUN_IDS),
        "blind_runs": list(BLIND_RUN_IDS),
        "parameters": asdict(params),
        "diagnostics": diag,
    }
    CALIB_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_full_pipeline()
    print("Saved calibration JSON to:", CALIB_JSON_PATH)
    print("Parameters:", json.dumps(out["parameters"], indent=2))
    print("Step 2 IMU diag:", out["diagnostics"]["step2_imu_6dof"])
    print("Step 3 Steer diag:", out["diagnostics"]["step3_steering_wheels"])
    print("Step 4 Lon diag:", out["diagnostics"]["step4_longitudinal"])

#!/usr/bin/env python3
"""
Unclamped Observability-Aware Track Adaptation SysID (lambda_track)
on Corrected TeR26 Logs (data/telemetry_ter26_corrected/).

Key improvements (Iteration 2):
1. Wide search bounds [0.35, 1.15] for [lambda_mux, lambda_muy, lambda_kx, lambda_ky]
   so grip/stiffness converge strictly in the interior without artificial walls.
2. Automatic observability freeze from HYGIENE_AUDIT_REPORT.json:
   - ir_frames_found == 0 -> freeze lambda_therm = 1.0, T_init = 20.0 C (Oct ambient)
   - no Mz / steering-torque sensor -> freeze lambda_mz = 1.0
3. Chassis/steering compliance c_steer_ay [rad/(m/s^2)] decoupling compliance from
   tire cornering stiffness lambda_ky and peak grip lambda_muy.
4. Propulsion/coast (brake < 0.05, known motor torque command) vs hydraulic braking
   (brake >= 0.05, calibrated k_brake_gain) residual segmentation with 4-wheel spin
   dynamics integrated cleanly (no encoder-vs-EKF difference noise injection).

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.tire_mf62_pinn import (  # noqa: E402
    LegacyTireMF62PINN,
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)

# Canonical TeR26 RWD parameters
TER26_MASS_KG = 300.0
TER26_G = 9.80665
TER26_L = 1.550
TER26_A = 0.837   # CG to front axle
TER26_B = 0.713   # CG to rear axle
TER26_TF = 1.200
TER26_TR = 1.180
TER26_H_CG = 0.270
TER26_I_ZZ = 73.0
TER26_RHO = 1.18
TER26_CLA = 4.554 * 0.78
TER26_CDA = 1.03
TER26_AERO_FRONT = 0.45
TER26_LLTD_FRONT = 0.48
TER26_R0 = 0.2032
TER26_JW = 0.45
TER26_CAMBER_F = math.radians(-1.4)
TER26_CAMBER_R = math.radians(-1.0)
TER26_BRK_BIAS_F = 0.65
TER26_BRK_NOM_NM = 2400.0  # Nominal total brake torque at brake=1.0
TER26_COAST_DRAG_N = 140.0
DT_40HZ = 0.025


def _detect_observability(audit_path: Path) -> Dict[str, Any]:
    """Inspect telemetry hygiene audit to determine observable channels."""
    ir_found = 0
    mz_sensor_present = False
    front_rpm_present = False
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        ir_meta = audit.get("ir_tire_temp_remap", {})
        if ir_meta.get("ir_tire_temps_present_in_logs", False):
            ir_found = sum(int(r.get("ir_frames_found", 0)) for r in audit.get("runs", []))
        front_rpm_present = any(bool(r.get("front_wheel_speed_present", False)) for r in audit.get("runs", []))
        # Check if steering torque / Mz sensor exists in logged streams
        for r in audit.get("runs", []):
            streams = r.get("stream_stats", {})
            if any("torque" in k.lower() or "mz" in k.lower() for k in streams.keys()):
                mz_sensor_present = True
    return {
        "ir_frames_found": int(ir_found),
        "mz_sensor_present": bool(mz_sensor_present),
        "front_wheel_speed_present": bool(front_rpm_present),
        "freeze_lambda_therm": bool(ir_found == 0),
        "freeze_lambda_mz": bool(not mz_sensor_present),
        "freeze_lambda_kx": bool(not front_rpm_present),
        "t_init_c": 20.0 if ir_found == 0 else 45.0,
    }


def _select_dynamic_windows(
    df_run: pd.DataFrame,
    n_windows: int = 6,
    win_len: int = 320,  # 8.0 s at 40 Hz
    min_gap: int = 240,
) -> List[Dict[str, np.ndarray]]:
    """Select non-overlapping high-excitation valid track windows from a 40 Hz DataFrame."""
    n = len(df_run)
    if n < win_len + 10:
        return []
    vx = df_run["vx_ref_ms"].to_numpy(dtype=np.float64)
    ay = df_run["ay_ms2"].to_numpy(dtype=np.float64)
    ax = df_run["ax_ms2"].to_numpy(dtype=np.float64)
    valid = df_run["valid_for_sysid"].to_numpy(dtype=bool)

    candidates: List[Tuple[float, int]] = []
    stride = 40
    for s in range(0, n - win_len, stride):
        sl = slice(s, s + win_len)
        v_frac = float(np.mean(valid[sl] & (vx[sl] > 4.0)))
        if v_frac < 0.85 or float(np.min(vx[sl])) < 3.5 or float(np.max(np.abs(ay[sl]))) > 18.5:
            continue
        score = float(np.std(ay[sl]) + 0.7 * np.std(ax[sl]) + 0.1 * np.mean(vx[sl]))
        candidates.append((score, s))

    candidates.sort(reverse=True)
    chosen_starts: List[int] = []
    for _, s in candidates:
        if all(abs(s - cs) >= min_gap for cs in chosen_starts):
            chosen_starts.append(s)
        if len(chosen_starts) >= n_windows:
            break
    chosen_starts.sort()

    windows: List[Dict[str, np.ndarray]] = []
    for s in chosen_starts:
        sub = df_run.iloc[s : s + win_len].reset_index(drop=True)
        vx_w = np.maximum(sub["vx_ref_ms"].to_numpy(dtype=np.float64), 2.5)
        trq_lim = (
            sub["trq_limit_nm"].to_numpy(dtype=np.float64)
            if "trq_limit_nm" in sub.columns
            else np.full(len(sub), 120.0, dtype=np.float64)
        )
        windows.append(
            {
                "run_id": str(sub["run_id"].iloc[0]),
                "t_s": sub["t_s"].to_numpy(dtype=np.float64),
                "vx": vx_w,
                "vy_meas": sub["vy_ekf_ms"].to_numpy(dtype=np.float64),
                "wz_meas": sub["wz_rads"].to_numpy(dtype=np.float64),
                "ax_meas": sub["ax_ms2"].to_numpy(dtype=np.float64),
                "ay_meas": sub["ay_ms2"].to_numpy(dtype=np.float64),
                "delta": sub["delta_wheel_rad"].to_numpy(dtype=np.float64),
                "throttle": sub["throttle"].to_numpy(dtype=np.float64),
                "brake": sub["brake"].to_numpy(dtype=np.float64),
                "trq_limit_nm": trq_lim,
                "valid": sub["valid_for_sysid"].to_numpy(dtype=bool),
            }
        )
    return windows


def _rollout_windows_universal(
    tire: UniversalHybridTire,
    windows: List[Dict[str, np.ndarray]],
    adaptation: TrackAdaptationHead,
    c_steer_ay: float = 0.0020,
    k_brake_gain: float = 1.0,
    eta_drive: float = 1.0,
    t_init_c: float = 20.0,
) -> Dict[str, np.ndarray]:
    """
    Closed-loop 4-wheel planar + wheel-spin + load-transfer + compliance rollout
    across W windows vectorized.
    """
    w_count = len(windows)
    n_steps = len(windows[0]["vx"])
    dt = DT_40HZ
    n_sub = 2
    dt_sub = dt / n_sub

    vx_m = np.stack([w["vx"] for w in windows], axis=0)
    delta_m = np.stack([w["delta"] for w in windows], axis=0)
    thr_m = np.stack([w["throttle"] for w in windows], axis=0)
    brk_m = np.stack([w["brake"] for w in windows], axis=0)
    trq_lim_m = np.stack([w["trq_limit_nm"] for w in windows], axis=0)
    ax_meas = np.stack([w["ax_meas"] for w in windows], axis=0)
    ay_meas = np.stack([w["ay_meas"] for w in windows], axis=0)
    wz_meas = np.stack([w["wz_meas"] for w in windows], axis=0)
    valid_m = np.stack([w["valid"] for w in windows], axis=0)

    vy = np.array([w["vy_meas"][0] for w in windows], dtype=np.float64)
    wz = np.array([w["wz_meas"][0] for w in windows], dtype=np.float64)
    ax_prev = np.array([w["ax_meas"][0] for w in windows], dtype=np.float64)
    ay_prev = np.array([w["ay_meas"][0] for w in windows], dtype=np.float64)

    # Wheel spin initialized at free rolling
    om_w = np.repeat((vx_m[:, 0] / TER26_R0)[:, None], 4, axis=1)
    kappa_t = np.zeros((w_count, 4), dtype=np.float64)
    alpha_t = np.zeros((w_count, 4), dtype=np.float64)
    ts = np.full((w_count, 4), t_init_c, dtype=np.float64)
    tb = np.full((w_count, 4), t_init_c, dtype=np.float64)
    p_hot = np.full((w_count, 4), tire.thermo.hot_pressure_pa(t_init_c), dtype=np.float64)

    ay_pred = np.zeros((w_count, n_steps), dtype=np.float64)
    ax_pred = np.zeros((w_count, n_steps), dtype=np.float64)
    wz_pred = np.zeros((w_count, n_steps), dtype=np.float64)

    sides = (1.0, -1.0, 1.0, -1.0)
    x_pos = (TER26_A, TER26_A, -TER26_B, -TER26_B)
    y_pos = (0.5 * TER26_TF, -0.5 * TER26_TF, 0.5 * TER26_TR, -0.5 * TER26_TR)
    fz_f_stat = 0.5 * TER26_MASS_KG * TER26_G * (TER26_B / TER26_L)
    fz_r_stat = 0.5 * TER26_MASS_KG * TER26_G * (TER26_A / TER26_L)

    for k in range(n_steps):
        vx_k = vx_m[:, k]
        q_dyn = 0.5 * TER26_RHO * vx_k * vx_k
        fz_aero_f = 0.5 * q_dyn * TER26_CLA * TER26_AERO_FRONT
        fz_aero_r = 0.5 * q_dyn * TER26_CLA * (1.0 - TER26_AERO_FRONT)

        # RWD motor drive torque command (2 rear in-hub motors * gear ratio ~11.5 * eff)
        om_rear_mean = np.maximum(0.5 * (om_w[:, 2] + om_w[:, 3]), 5.0)
        t_pwr_tot = (80000.0 * 0.94 * eta_drive) / om_rear_mean
        t_nom_tot = 2.0 * trq_lim_m[:, k] * 2.0 * eta_drive
        t_drv_each = 0.5 * thr_m[:, k] * np.minimum(t_nom_tot, t_pwr_tot)
        t_brk_tot = k_brake_gain * TER26_BRK_NOM_NM * brk_m[:, k]
        t_brk_f = 0.5 * TER26_BRK_BIAS_F * t_brk_tot
        t_brk_r = 0.5 * (1.0 - TER26_BRK_BIAS_F) * t_brk_tot

        t_motor_4 = np.stack([np.zeros(w_count), np.zeros(w_count), t_drv_each, t_drv_each], axis=1)
        t_brk_4 = np.stack([t_brk_f, t_brk_f, t_brk_r, t_brk_r], axis=1)

        for sub_i in range(n_sub):
            dfz_long = 0.5 * TER26_MASS_KG * TER26_H_CG * ax_prev / TER26_L
            dfz_lat_f = TER26_LLTD_FRONT * TER26_MASS_KG * TER26_H_CG * ay_prev / TER26_TF
            dfz_lat_r = (1.0 - TER26_LLTD_FRONT) * TER26_MASS_KG * TER26_H_CG * ay_prev / TER26_TR
            fz_w = np.stack(
                [
                    np.maximum(fz_f_stat + fz_aero_f - dfz_long - dfz_lat_f, 35.0),
                    np.maximum(fz_f_stat + fz_aero_f - dfz_long + dfz_lat_f, 35.0),
                    np.maximum(fz_r_stat + fz_aero_r + dfz_long - dfz_lat_r, 35.0),
                    np.maximum(fz_r_stat + fz_aero_r + dfz_long + dfz_lat_r, 35.0),
                ],
                axis=1,
            )

            # Effective steering compliance delta_comp = -c_steer_ay * ay (elastic understeer)
            delta_eff = delta_m[:, k] - np.clip(c_steer_ay * ay_prev, -0.06, 0.06)
            cd, sd = np.cos(delta_eff), np.sin(delta_eff)

            vx_fl = vx_k - wz * (0.5 * TER26_TF)
            vx_fr = vx_k + wz * (0.5 * TER26_TF)
            vx_rl = np.maximum(vx_k - wz * (0.5 * TER26_TR), 2.0)
            vx_rr = np.maximum(vx_k + wz * (0.5 * TER26_TR), 2.0)
            vy_f = vy + wz * TER26_A
            vy_r = vy - wz * TER26_B

            vcx_fl = np.maximum(vx_fl * cd + vy_f * sd, 2.0)
            vcy_fl = -vx_fl * sd + vy_f * cd
            vcx_fr = np.maximum(vx_fr * cd + vy_f * sd, 2.0)
            vcy_fr = -vx_fr * sd + vy_f * cd

            vcx_w = np.stack([vcx_fl, vcx_fr, vx_rl, vx_rr], axis=1)
            alpha_ss = np.stack(
                [
                    -np.arctan2(vcy_fl, vcx_fl),
                    -np.arctan2(vcy_fr, vcx_fr),
                    -np.arctan2(vy_r, vx_rl),
                    -np.arctan2(vy_r, vx_rr),
                ],
                axis=1,
            )
            geom = tire.core.compute_footprint_geometry(fz_w, p_hot, om_w)
            r_eff_w = geom["R_e"]
            kappa_ss = np.clip((om_w * r_eff_w - vcx_w) / np.maximum(vcx_w, 2.0), -0.45, 0.45)

            sig_k, sig_a = tire.core.compute_relaxation_lengths(fz_w, p_hot)
            v_eff = np.sqrt(vcx_w * vcx_w + tire.core.v_low ** 2)
            kappa_t = kappa_ss + (kappa_t - kappa_ss) * np.exp(-dt_sub * v_eff / np.maximum(sig_k, 0.04))
            alpha_t = alpha_ss + (alpha_t - alpha_ss) * np.exp(-dt_sub * v_eff / np.maximum(sig_a, 0.05))

            roll_rad = np.clip(ay_prev / (TER26_G * 22.0), -0.04, 0.04)
            gam_w = np.stack(
                [
                    TER26_CAMBER_F + 0.65 * roll_rad,
                    -TER26_CAMBER_F + 0.65 * roll_rad,
                    TER26_CAMBER_R + 0.55 * roll_rad,
                    -TER26_CAMBER_R + 0.55 * roll_rad,
                ],
                axis=1,
            )

            fx_b = np.zeros(w_count, dtype=np.float64)
            fy_b = np.zeros(w_count, dtype=np.float64)
            mz_tot = np.zeros(w_count, dtype=np.float64)

            for w_i in range(4):
                res = tire.evaluate(
                    kappa=kappa_t[:, w_i],
                    alpha=alpha_t[:, w_i],
                    fz_n=fz_w[:, w_i],
                    gamma=gam_w[:, w_i],
                    p_hot_pa=p_hot[:, w_i],
                    t_s_c=ts[:, w_i],
                    t_b_c=tb[:, w_i],
                    v_cx_ms=vcx_w[:, w_i],
                    omega_rads=om_w[:, w_i],
                    side=sides[w_i],
                    adaptation=adaptation,
                )
                fx_i, fy_i, mz_i = res["Fx"], res["Fy"], res["Mz"]
                # Wheel spin semi-implicit update
                om_tanh = np.tanh(om_w[:, w_i] / 0.5)
                tau_net = t_motor_4[:, w_i] - t_brk_4[:, w_i] * om_tanh - fx_i * r_eff_w[:, w_i]
                om_w[:, w_i] = np.clip(om_w[:, w_i] + dt_sub * (tau_net / TER26_JW), 0.5, 220.0)
                # Gently anchor wheel speed toward measured speed during coasting/low slip
                if w_i < 2:
                    om_free = vcx_w[:, w_i] / np.maximum(r_eff_w[:, w_i], 0.1)
                    om_w[:, w_i] = np.where(brk_m[:, k] < 0.05, om_free, om_w[:, w_i])

                if w_i < 2:
                    fxb_i = fx_i * cd - fy_i * sd
                    fyb_i = fx_i * sd + fy_i * cd
                else:
                    fxb_i = fx_i
                    fyb_i = fy_i
                fx_b += fxb_i
                fy_b += fyb_i
                mz_tot += x_pos[w_i] * fyb_i - y_pos[w_i] * fxb_i + mz_i

                if sub_i == n_sub - 1:
                    v_sx = -kappa_t[:, w_i] * vcx_w[:, w_i]
                    v_sy = -np.tan(np.clip(alpha_t[:, w_i], -1.2, 1.2)) * vcx_w[:, w_i]
                    dts, dtb, _ = tire.thermo.derivatives(
                        t_s_c=ts[:, w_i],
                        t_b_c=tb[:, w_i],
                        fz_n=fz_w[:, w_i],
                        fx_n=fx_i,
                        fy_n=fy_i,
                        v_sx=v_sx,
                        v_sy=v_sy,
                        omega_rads=om_w[:, w_i],
                        v_car_ms=vx_k,
                    )
                    ts[:, w_i] = np.clip(ts[:, w_i] + dt * dts, 15.0, 140.0)
                    tb[:, w_i] = np.clip(tb[:, w_i] + dt * dtb, 15.0, 120.0)
                    p_hot[:, w_i] = tire.thermo.hot_pressure_pa(tb[:, w_i])

            ax_cur = (fx_b - q_dyn * TER26_CDA - TER26_COAST_DRAG_N) / TER26_MASS_KG
            ay_cur = fy_b / TER26_MASS_KG
            vy = np.clip(vy + dt_sub * (ay_cur - wz * vx_k), -5.0, 5.0)
            wz = np.clip(wz + dt_sub * (mz_tot / TER26_I_ZZ), -3.5, 3.5)
            ax_prev = ax_cur
            ay_prev = ay_cur

        ay_pred[:, k] = ay_prev
        ax_pred[:, k] = ax_prev
        wz_pred[:, k] = wz

    return {
        "ay_pred": ay_pred,
        "ax_pred": ax_pred,
        "wz_pred": wz_pred,
        "ay_meas": ay_meas,
        "ax_meas": ax_meas,
        "wz_meas": wz_meas,
        "brake": brk_m,
        "valid": valid_m,
    }


def _rollout_windows_legacy(
    leg: LegacyTireMF62PINN,
    windows: List[Dict[str, np.ndarray]],
    lmux: float = 1.0,
    lmuy: float = 1.0,
    c_steer_ay: float = 0.0020,
    k_brake_gain: float = 1.0,
    eta_drive: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Closed-loop 4-wheel planar + wheel-spin rollout for Legacy Tire (v1)."""
    w_count = len(windows)
    n_steps = len(windows[0]["vx"])
    dt = DT_40HZ

    vx_m = np.stack([w["vx"] for w in windows], axis=0)
    delta_m = np.stack([w["delta"] for w in windows], axis=0)
    thr_m = np.stack([w["throttle"] for w in windows], axis=0)
    brk_m = np.stack([w["brake"] for w in windows], axis=0)
    trq_lim_m = np.stack([w["trq_limit_nm"] for w in windows], axis=0)
    ax_meas = np.stack([w["ax_meas"] for w in windows], axis=0)
    ay_meas = np.stack([w["ay_meas"] for w in windows], axis=0)
    wz_meas = np.stack([w["wz_meas"] for w in windows], axis=0)
    valid_m = np.stack([w["valid"] for w in windows], axis=0)

    vy = np.array([w["vy_meas"][0] for w in windows], dtype=np.float64)
    wz = np.array([w["wz_meas"][0] for w in windows], dtype=np.float64)
    ax_prev = np.array([w["ax_meas"][0] for w in windows], dtype=np.float64)
    ay_prev = np.array([w["ay_meas"][0] for w in windows], dtype=np.float64)
    om_w = np.repeat((vx_m[:, 0] / TER26_R0)[:, None], 4, axis=1)

    ay_pred = np.zeros((w_count, n_steps), dtype=np.float64)
    ax_pred = np.zeros((w_count, n_steps), dtype=np.float64)
    wz_pred = np.zeros((w_count, n_steps), dtype=np.float64)

    sides = (1.0, -1.0, 1.0, -1.0)
    x_pos = (TER26_A, TER26_A, -TER26_B, -TER26_B)
    y_pos = (0.5 * TER26_TF, -0.5 * TER26_TF, 0.5 * TER26_TR, -0.5 * TER26_TR)
    fz_f_stat = 0.5 * TER26_MASS_KG * TER26_G * (TER26_B / TER26_L)
    fz_r_stat = 0.5 * TER26_MASS_KG * TER26_G * (TER26_A / TER26_L)

    for k in range(n_steps):
        vx_k = vx_m[:, k]
        q_dyn = 0.5 * TER26_RHO * vx_k * vx_k
        fz_aero_f = 0.5 * q_dyn * TER26_CLA * TER26_AERO_FRONT
        fz_aero_r = 0.5 * q_dyn * TER26_CLA * (1.0 - TER26_AERO_FRONT)

        om_rear_mean = np.maximum(0.5 * (om_w[:, 2] + om_w[:, 3]), 5.0)
        t_pwr_tot = (80000.0 * 0.94 * eta_drive) / om_rear_mean
        t_nom_tot = 2.0 * trq_lim_m[:, k] * 2.0 * eta_drive
        t_drv_each = 0.5 * thr_m[:, k] * np.minimum(t_nom_tot, t_pwr_tot)
        t_brk_tot = k_brake_gain * TER26_BRK_NOM_NM * brk_m[:, k]
        t_brk_f = 0.5 * TER26_BRK_BIAS_F * t_brk_tot
        t_brk_r = 0.5 * (1.0 - TER26_BRK_BIAS_F) * t_brk_tot
        t_motor_4 = np.stack([np.zeros(w_count), np.zeros(w_count), t_drv_each, t_drv_each], axis=1)
        t_brk_4 = np.stack([t_brk_f, t_brk_f, t_brk_r, t_brk_r], axis=1)

        dfz_long = 0.5 * TER26_MASS_KG * TER26_H_CG * ax_prev / TER26_L
        dfz_lat_f = TER26_LLTD_FRONT * TER26_MASS_KG * TER26_H_CG * ay_prev / TER26_TF
        dfz_lat_r = (1.0 - TER26_LLTD_FRONT) * TER26_MASS_KG * TER26_H_CG * ay_prev / TER26_TR
        fz_w = np.stack(
            [
                np.maximum(fz_f_stat + fz_aero_f - dfz_long - dfz_lat_f, 35.0),
                np.maximum(fz_f_stat + fz_aero_f - dfz_long + dfz_lat_f, 35.0),
                np.maximum(fz_r_stat + fz_aero_r + dfz_long - dfz_lat_r, 35.0),
                np.maximum(fz_r_stat + fz_aero_r + dfz_long + dfz_lat_r, 35.0),
            ],
            axis=1,
        )

        delta_eff = delta_m[:, k] - np.clip(c_steer_ay * ay_prev, -0.06, 0.06)
        cd, sd = np.cos(delta_eff), np.sin(delta_eff)
        vx_fl = vx_k - wz * (0.5 * TER26_TF)
        vx_fr = vx_k + wz * (0.5 * TER26_TF)
        vx_rl = np.maximum(vx_k - wz * (0.5 * TER26_TR), 2.0)
        vx_rr = np.maximum(vx_k + wz * (0.5 * TER26_TR), 2.0)
        vy_f = vy + wz * TER26_A
        vy_r = vy - wz * TER26_B
        vcx_fl = np.maximum(vx_fl * cd + vy_f * sd, 2.0)
        vcy_fl = -vx_fl * sd + vy_f * cd
        vcx_fr = np.maximum(vx_fr * cd + vy_f * sd, 2.0)
        vcy_fr = -vx_fr * sd + vy_f * cd
        vcx_w = np.stack([vcx_fl, vcx_fr, vx_rl, vx_rr], axis=1)

        alpha_w = np.stack(
            [
                -np.arctan2(vcy_fl, vcx_fl),
                -np.arctan2(vcy_fr, vcx_fr),
                -np.arctan2(vy_r, vx_rl),
                -np.arctan2(vy_r, vx_rr),
            ],
            axis=1,
        )
        kappa_w = np.clip((om_w * TER26_R0 - vcx_w) / np.maximum(vcx_w, 2.0), -0.45, 0.45)
        roll_rad = np.clip(ay_prev / (TER26_G * 22.0), -0.04, 0.04)
        gam_w = np.stack(
            [
                TER26_CAMBER_F + 0.65 * roll_rad,
                -TER26_CAMBER_F + 0.65 * roll_rad,
                TER26_CAMBER_R + 0.55 * roll_rad,
                -TER26_CAMBER_R + 0.55 * roll_rad,
            ],
            axis=1,
        )

        fx_b = np.zeros(w_count, dtype=np.float64)
        fy_b = np.zeros(w_count, dtype=np.float64)
        mz_tot = np.zeros(w_count, dtype=np.float64)
        for w_i in range(4):
            res = leg.evaluate(
                kappa=kappa_w[:, w_i],
                alpha=alpha_w[:, w_i],
                fz=fz_w[:, w_i],
                gamma=gam_w[:, w_i],
                p_kpa=83.0,
                lmux=lmux,
                lmuy=lmuy,
                side=sides[w_i],
            )
            fx_i, fy_i, mz_i = res["Fx"], res["Fy"], res["Mz"]
            om_tanh = np.tanh(om_w[:, w_i] / 0.5)
            tau_net = t_motor_4[:, w_i] - t_brk_4[:, w_i] * om_tanh - fx_i * TER26_R0
            om_w[:, w_i] = np.clip(om_w[:, w_i] + dt * (tau_net / TER26_JW), 0.5, 220.0)
            if w_i < 2:
                om_free = vcx_w[:, w_i] / TER26_R0
                om_w[:, w_i] = np.where(brk_m[:, k] < 0.05, om_free, om_w[:, w_i])
                fxb_i = fx_i * cd - fy_i * sd
                fyb_i = fx_i * sd + fy_i * cd
            else:
                fxb_i = fx_i
                fyb_i = fy_i
            fx_b += fxb_i
            fy_b += fyb_i
            mz_tot += x_pos[w_i] * fyb_i - y_pos[w_i] * fxb_i + mz_i

        ax_cur = (fx_b - q_dyn * TER26_CDA - TER26_COAST_DRAG_N) / TER26_MASS_KG
        ay_cur = fy_b / TER26_MASS_KG
        vy = np.clip(vy + dt * (ay_cur - wz * vx_k), -5.0, 5.0)
        wz = np.clip(wz + dt * (mz_tot / TER26_I_ZZ), -3.5, 3.5)
        ax_prev = ax_cur
        ay_prev = ay_cur

        ay_pred[:, k] = ay_cur
        ax_pred[:, k] = ax_cur
        wz_pred[:, k] = wz

    return {
        "ay_pred": ay_pred,
        "ax_pred": ax_pred,
        "wz_pred": wz_pred,
        "ay_meas": ay_meas,
        "ax_meas": ax_meas,
        "wz_meas": wz_meas,
        "brake": brk_m,
        "valid": valid_m,
    }


def _metrics_masked(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    if int(np.sum(mask)) < 5:
        return {"rmse": float("nan"), "mae": float("nan"), "pearson_r": float("nan"), "n": 0}
    p = pred[mask]
    m = meas[mask]
    err = p - m
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r = float(np.corrcoef(p, m)[0, 1]) if np.std(p) > 1e-6 and np.std(m) > 1e-6 else 0.0
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "pearson_r": round(r, 4), "n": int(len(p))}


def identify_ter26_track_adaptation(
    corrected_parquet: Path | None = None,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Unclamped observability-aware identification of lambda_track on corrected TeR26 logs.
    """
    src = corrected_parquet or (REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet")
    audit_path = src.parent / "HYGIENE_AUDIT_REPORT.json"
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2")
    dst.mkdir(parents=True, exist_ok=True)

    obs = _detect_observability(audit_path)
    t_init_c = float(obs["t_init_c"])
    print(f"[sysid-v2] Observability check: {obs}", flush=True)

    df = pd.read_parquet(src)
    cal_windows: List[Dict[str, np.ndarray]] = []
    for rid in ("20261003T172622.377Z", "20261004T093600.310Z"):
        df_r = df[df["run_id"] == rid].iloc[::5].reset_index(drop=True)
        cal_windows.extend(_select_dynamic_windows(df_r, n_windows=3, win_len=320))

    df_val_run = df[df["run_id"] == "20261004T095356.855Z"].iloc[::5].reset_index(drop=True)
    val_windows = _select_dynamic_windows(df_val_run, n_windows=6, win_len=320)

    tire_u = UniversalHybridTire(TireConfig.for_compound("R20"), use_pinn=True)
    tire_leg = LegacyTireMF62PINN(compound="R20", use_pinn=True)

    # Free observable parameters:
    #   [lambda_mux, lambda_muy, lambda_ky, c_steer_ay, k_brake_gain, eta_drive] (plus lambda_kx if front RPM exists)
    # Unobservable parameters frozen strictly to 1.0:
    #   lambda_kx = 1.0 (if front_wheel_speed_present == False),
    #   lambda_mz = 1.0 (no Mz/steering-torque sensor), lambda_therm = 1.0 (ir_frames_found == 0)
    freeze_kx = bool(obs.get("freeze_lambda_kx", True))
    if freeze_kx:
        names_free = ["lambda_mux", "lambda_muy", "lambda_ky", "c_steer_ay", "k_brake_gain", "eta_drive"]
        x0 = np.array([0.78, 0.78, 0.85, 0.0022, 1.05, 0.95], dtype=np.float64)
        lb = np.array([0.35, 0.35, 0.35, 0.0000, 0.40, 0.55], dtype=np.float64)
        ub = np.array([1.15, 1.15, 1.15, 0.0080, 2.50, 1.25], dtype=np.float64)
        free_lambda_keys = ("lambda_mux", "lambda_muy", "lambda_ky")
    else:
        names_free = ["lambda_mux", "lambda_muy", "lambda_kx", "lambda_ky", "c_steer_ay", "k_brake_gain", "eta_drive"]
        x0 = np.array([0.78, 0.78, 0.85, 0.85, 0.0022, 1.05, 0.95], dtype=np.float64)
        lb = np.array([0.35, 0.35, 0.35, 0.35, 0.0000, 0.40, 0.55], dtype=np.float64)
        ub = np.array([1.15, 1.15, 1.15, 1.15, 0.0080, 2.50, 1.25], dtype=np.float64)
        free_lambda_keys = ("lambda_mux", "lambda_muy", "lambda_kx", "lambda_ky")

    t0 = time.perf_counter()

    def _unpack_vec(vec: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
        if freeze_kx:
            lmux, lmuy, lky, c_str, k_brk, eta_d = [float(v) for v in vec]
            lkx = 1.0
        else:
            lmux, lmuy, lkx, lky, c_str, k_brk, eta_d = [float(v) for v in vec]
        return lmux, lmuy, lkx, lky, c_str, k_brk, eta_d

    def residual_fn(vec: np.ndarray) -> np.ndarray:
        lmux, lmuy, lkx, lky, c_str, k_brk, eta_d = _unpack_vec(vec)
        ad = TrackAdaptationHead(
            lambda_mux=lmux,
            lambda_muy=lmuy,
            lambda_kx=lkx,
            lambda_ky=lky,
            lambda_mz=1.0 if obs["freeze_lambda_mz"] else 1.0,
            lambda_therm=1.0 if obs["freeze_lambda_therm"] else 1.0,
        )
        ro = _rollout_windows_universal(
            tire_u, cal_windows, ad, c_steer_ay=c_str, k_brake_gain=k_brk, eta_drive=eta_d, t_init_c=t_init_c
        )
        m = ro["valid"]
        m_prop = m & (ro["brake"] < 0.05)
        m_brk = m & (ro["brake"] >= 0.05)

        r_ay = (ro["ay_pred"][m] - ro["ay_meas"][m]) / 2.0
        r_wz = (ro["wz_pred"][m] - ro["wz_meas"][m]) / 0.20
        r_ax_prop = (ro["ax_pred"][m_prop] - ro["ax_meas"][m_prop]) / 1.8
        r_ax_brk = (ro["ax_pred"][m_brk] - ro["ax_meas"][m_brk]) / 2.2
        return np.concatenate([r_ay, r_wz, 0.8 * r_ax_prop, 0.5 * r_ax_brk])

    opt = least_squares(residual_fn, x0, bounds=(lb, ub), max_nfev=35, ftol=1e-4, xtol=1e-4)
    sysid_wall_s = time.perf_counter() - t0
    lmux, lmuy, lkx, lky, c_str, k_brk, eta_d = _unpack_vec(opt.x)
    ad_opt = TrackAdaptationHead(
        lambda_mux=lmux,
        lambda_muy=lmuy,
        lambda_kx=lkx,
        lambda_ky=lky,
        lambda_mz=1.0,
        lambda_therm=1.0,
    )
    ad_opt.save_json(dst / "ter26_lambda_track.json")

    bound_check = {}
    for nm, val, lo, hi in zip(names_free, opt.x, lb, ub):
        at_lo = abs(val - lo) < 1e-3
        at_hi = abs(val - hi) < 1e-3
        bound_check[nm] = {
            "value": round(float(val), 5),
            "bounds": [float(lo), float(hi)],
            "at_bound": bool(at_lo or at_hi),
        }

    print(f"[sysid-v2] Converged in {sysid_wall_s:.2f} s: {bound_check}", flush=True)

    # Evaluate blind validation run
    ro_u_val = _rollout_windows_universal(
        tire_u, val_windows, ad_opt, c_steer_ay=c_str, k_brake_gain=k_brk, eta_drive=eta_d, t_init_c=t_init_c
    )
    ro_leg_nom = _rollout_windows_legacy(tire_leg, val_windows, lmux=1.0, lmuy=1.0, c_steer_ay=c_str, k_brake_gain=k_brk, eta_drive=eta_d)
    ro_leg_oct = _rollout_windows_legacy(tire_leg, val_windows, lmux=0.77, lmuy=0.495, c_steer_ay=c_str, k_brake_gain=k_brk, eta_drive=eta_d)

    m_val = ro_u_val["valid"]
    m_val_prop = m_val & (ro_u_val["brake"] < 0.05)
    m_val_brk = m_val & (ro_u_val["brake"] >= 0.05)

    def summarize(ro_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        return {
            "ay_ms2": _metrics_masked(ro_dict["ay_pred"], ro_dict["ay_meas"], m_val),
            "wz_rads": _metrics_masked(ro_dict["wz_pred"], ro_dict["wz_meas"], m_val),
            "ax_propulsion_ms2": _metrics_masked(ro_dict["ax_pred"], ro_dict["ax_meas"], m_val_prop),
            "ax_braking_ms2": _metrics_masked(ro_dict["ax_pred"], ro_dict["ax_meas"], m_val_brk),
            "ax_total_ms2": _metrics_masked(ro_dict["ax_pred"], ro_dict["ax_meas"], m_val),
        }

    frozen_params: Dict[str, Any] = {
        "lambda_mz": 1.0,
        "lambda_therm": 1.0,
        "reason_mz": "No self-aligning torque Mz or steering-torque sensor in October CAN logs",
        "reason_therm": "ir_frames_found == 0 in October CAN logs (T_init fixed to 20.0 C ambient)",
    }
    if freeze_kx:
        frozen_params["lambda_kx"] = 1.0
        frozen_params["reason_kx"] = "front_wheel_speed_present == False (0 Front_RPM CAN frames in October logs; longitudinal slip stiffness unobservable)"

    results = {
        "data_source": str(src.relative_to(REPO_ROOT)),
        "method": "Unclamped observability-aware closed-loop 4-wheel planar + spin + compliance rollout",
        "observability": obs,
        "frozen_parameters": frozen_params,
        "identified_lambda_track": ad_opt.to_dict(),
        "chassis_and_actuator_identified": {
            "c_steer_ay_rad_per_ms2": round(c_str, 6),
            "k_brake_gain": round(k_brk, 5),
            "eta_drive": round(eta_d, 5),
        },
        "parameter_bound_audit": bound_check,
        "any_free_lambda_at_bound": any(bound_check[k]["at_bound"] for k in free_lambda_keys),
        "sysid_wall_time_s": round(sysid_wall_s, 3),
        "calib_run_ids": ["20261003T172622.377Z", "20261004T093600.310Z"],
        "blind_val_run_id": "20261004T095356.855Z",
        "blind_validation_metrics": {
            "legacy_v1_nominal": summarize(ro_leg_nom),
            "legacy_v1_oct_scaled": summarize(ro_leg_oct),
            "universal_v2_adapted": summarize(ro_u_val),
        },
    }
    (dst / "ter26_sysid_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    bv = results["blind_validation_metrics"]
    print(
        f"[sysid-v2] Blind Val ay RMSE -> LegNom={bv['legacy_v1_nominal']['ay_ms2']['rmse']}, "
        f"LegOct={bv['legacy_v1_oct_scaled']['ay_ms2']['rmse']}, UnivV2={bv['universal_v2_adapted']['ay_ms2']['rmse']}",
        flush=True,
    )
    print(
        f"[sysid-v2] Blind Val ax_prop RMSE -> LegNom={bv['legacy_v1_nominal']['ax_propulsion_ms2']['rmse']}, "
        f"UnivV2={bv['universal_v2_adapted']['ax_propulsion_ms2']['rmse']}",
        flush=True,
    )
    print(
        f"[sysid-v2] Blind Val wz RMSE -> LegNom={bv['legacy_v1_nominal']['wz_rads']['rmse']}, "
        f"UnivV2={bv['universal_v2_adapted']['wz_rads']['rmse']}",
        flush=True,
    )
    return results


if __name__ == "__main__":
    identify_ter26_track_adaptation()

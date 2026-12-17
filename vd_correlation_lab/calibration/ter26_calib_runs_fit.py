#!/usr/bin/env python3
"""
Calibrate TeR26 tire & drivetrain/brake parameters (lambda_mux, lambda_muy, lambda_kya,
f_brk_max_n, coast_drag_n, driveline_viscous_nms, lsd_preload_nm, lsd_ramp_drive)
EXCLUSIVELY on calib_runs against ASM330LHH ax_imu/ay_imu, wz, vx, and omega_RL/RR.
Blind run 20261004T095356.855Z is NEVER loaded.

Pure ASCII.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.config.paths import TER26_CONFIG_DIR  # noqa: E402
TER26_VALIDATED_SPEC_PATH = REPO_ROOT / "src" / "mirena_sim" / "Assets" / "Vehicles" / "TeR26" / "ter26_validated_spec.json"
from vd_correlation_lab.models.vehicle_14dof.ter26_high_fidelity_model import (  # noqa: E402
    TeR26HighFidelityCasADi,
    default_sysid_theta,
    load_ter26_params,
    theta_dict_to_vec,
)
from vd_correlation_lab.telemetry.sensor_hygiene_pipeline import (  # noqa: E402
    BLIND_RUN_IDS,
    CALIB_JSON_PATH,
    CALIB_RUN_IDS,
    PARQUET_ALL,
    SensorHygieneCalibParams,
    apply_hygiene_to_dataframe,
)


def _select_calib_segments(df_100: pd.DataFrame, max_per_run: int = 1200) -> List[pd.DataFrame]:
    """Select active contiguous multi-regime slices exclusively from CALIB_RUN_IDS."""
    segments: List[pd.DataFrame] = []
    for rid in CALIB_RUN_IDS:
        assert rid not in BLIND_RUN_IDS, "Blind run contamination forbidden!"
        g = df_100[df_100["run_id"] == rid].sort_values("t_s").reset_index(drop=True)
        if g.empty:
            continue
        act = g["is_active"].to_numpy(bool) & g["valid_for_sysid"].to_numpy(bool) & (g["vx_ref_ms"].to_numpy() > 2.0)
        idx = np.where(act)[0]
        if len(idx) < 200:
            continue
        if len(idx) <= max_per_run:
            s0, s1 = int(idx[0]), int(idx[-1]) + 1
            segments.append(g.iloc[s0:s1].reset_index(drop=True))
        else:
            win = 600
            ay = np.abs(g["ay_cg_ms2"].to_numpy(np.float64))
            ax = np.abs(g["ax_cg_ms2"].to_numpy(np.float64))
            score = ay + 1.5 * ax
            best_starts: List[int] = []
            cand = []
            for st in range(0, len(g) - win, 150):
                if float(np.mean(act[st : st + win])) > 0.90:
                    cand.append((float(np.mean(score[st : st + win])), st))
            cand.sort(reverse=True)
            for _, st in cand:
                if all(abs(st - prev) >= win for prev in best_starts):
                    best_starts.append(st)
                    if len(best_starts) >= 2:
                        break
            for st in sorted(best_starts):
                segments.append(g.iloc[st : st + win].reset_index(drop=True))
    return segments


def _eval_loss(
    x_opt: np.ndarray,
    model: TeR26HighFidelityCasADi,
    segments: List[pd.DataFrame],
    th_base: np.ndarray,
    lam_base: np.ndarray,
) -> float:
    (
        l_mux, l_muy, l_kya, l_camber,
        f_brk, f_coast, c_visc, thr_gamma,
        lsd_p, lsd_rd, sig_gamma,
    ) = [float(v) for v in x_opt]
    p = model.params
    need_rebuild = (
        abs(p.f_brk_max_n - f_brk) > 1e-6
        or abs(p.f_coast_n - f_coast) > 1e-6
        or abs(p.driveline_viscous_nms - c_visc) > 1e-6
        or abs(p.throttle_gamma - thr_gamma) > 1e-6
        or abs(p.lsd_preload_nm - lsd_p) > 1e-6
        or abs(p.lsd_ramp_drive - lsd_rd) > 1e-6
        or abs(p.sigma_fz_gamma - sig_gamma) > 1e-6
    )
    if need_rebuild:
        p.f_brk_max_n = f_brk
        p.f_coast_n = f_coast
        p.driveline_viscous_nms = c_visc
        p.throttle_gamma = thr_gamma
        p.lsd_preload_nm = lsd_p
        p.lsd_ramp_drive = lsd_rd
        p.sigma_fz_gamma = sig_gamma
        model._build_casadi_functions()

    th_vec = th_base.copy()
    th_vec[0] = l_mux / max(float(lam_base[0]), 1e-4)
    th_vec[1] = l_muy / max(float(lam_base[1]), 1e-4)
    th_vec[2] = l_kya / max(float(lam_base[2]), 1e-4)
    th_vec[3] = l_camber / max(float(lam_base[3]), 1e-4)

    tot_loss = 0.0
    tot_n = 0
    for seg in segments:
        t_s = seg["t_s"].to_numpy(np.float64)
        mask = seg["is_active"].to_numpy(bool) & seg["valid_for_sysid"].to_numpy(bool) & (seg["vx_ref_ms"].to_numpy() > 1.5)
        if int(np.sum(mask)) < 20:
            continue
        t4 = seg[["T_tire_fl_c", "T_tire_fr_c", "T_tire_rl_c", "T_tire_rr_c"]].fillna(55.0).to_numpy(np.float64)
        w4 = seg[["omega_fl_rads", "omega_fr_rads", "omega_rl_rads", "omega_rr_rads"]].fillna(0.0).to_numpy(np.float64)
        sim = model.simulate_trajectory(
            t_s=t_s,
            delta_rad=seg["delta_wheel_rad"].to_numpy(np.float64),
            ax_cmd_drive=np.zeros(len(seg)),
            vx_meas=seg["vx_ref_ms"].to_numpy(np.float64),
            wz_meas=seg["wz_rads"].to_numpy(np.float64),
            t_tire_4=t4,
            theta=th_vec,
            horizon_observer_tau_s=1.5,
            throttle=seg["throttle_cal"].to_numpy(np.float64),
            brake=seg["brake_cal"].to_numpy(np.float64),
            trq_limit_nm=seg["trq_limit_nm"].to_numpy(np.float64),
            omega_init=w4,
        )
        m = mask
        ay_real = seg["ay_ms2"].to_numpy(np.float64)[m]
        ax_real = seg["ax_ms2"].to_numpy(np.float64)[m]
        thr_m = seg["throttle_cal"].to_numpy(np.float64)[m]
        brk_m = seg["brake_cal"].to_numpy(np.float64)[m]

        e_wz = (sim["wz_sim"][m] - seg["wz_rads"].to_numpy(np.float64)[m]) / 0.15
        e_ay = (sim["ay_imu"][m] - ay_real) / 1.50
        e_ax = (sim["ax_imu"][m] - ax_real) / 1.00
        e_vx = (sim["vx_sim"][m] - seg["vx_ms"].to_numpy(np.float64)[m]) / 0.70
        e_wrl = (sim["omega_sim"][m, 2] - seg["omega_rl_rads"].to_numpy(np.float64)[m]) / 4.50
        e_wrr = (sim["omega_sim"][m, 3] - seg["omega_rr_rads"].to_numpy(np.float64)[m]) / 4.50
        dw_sim = sim["omega_sim"][m, 2] - sim["omega_sim"][m, 3]
        dw_real = seg["omega_rl_rads"].to_numpy(np.float64)[m] - seg["omega_rr_rads"].to_numpy(np.float64)[m]
        e_dw = (dw_sim - dw_real) / 2.0

        # Explicit regime weighting:
        # 1) High lateral grip (|ay| > 7 m/s^2) -> ay_IMU, wz
        w_lat = 1.0 + 1.8 * (np.abs(ay_real) > 7.0).astype(np.float64)
        # 2) Hard braking (ax < -4 m/s^2) & low-throttle coasting -> ax_IMU
        w_ax = 1.0 + 2.2 * (ax_real < -4.0).astype(np.float64) + 0.8 * ((thr_m < 0.35) & (brk_m < 0.05)).astype(np.float64)
        # 3) Rear wheel speed split (|omega_RL - omega_RR| > 2 rad/s or high lateral)
        w_dw = 1.0 + 2.0 * ((np.abs(dw_real) > 2.0) | (np.abs(ay_real) > 7.0)).astype(np.float64)

        n_m = int(np.sum(m))
        seg_loss = float(np.sum(
            1.2 * w_lat * (e_wz ** 2)
            + 1.3 * w_lat * (e_ay ** 2)
            + 1.6 * w_ax * (e_ax ** 2)
            + 1.0 * (e_vx ** 2)
            + 0.7 * w_dw * (e_wrl ** 2)
            + 0.7 * w_dw * (e_wrr ** 2)
            + 0.8 * w_dw * (e_dw ** 2)
        ))
        tot_loss += seg_loss
        tot_n += n_m

    return tot_loss / max(tot_n, 1)


def main() -> int:
    t0 = time.time()
    cal = json.loads(CALIB_JSON_PATH.read_text(encoding="utf-8"))
    hp = SensorHygieneCalibParams(**cal["parameters"])

    df_all = pd.read_parquet(PARQUET_ALL)
    df_cal = df_all[df_all["run_id"].isin(CALIB_RUN_IDS)].copy()
    assert not any(r in BLIND_RUN_IDS for r in df_cal["run_id"].unique()), "Blind run leaked!"

    df_100 = pd.concat(
        [apply_hygiene_to_dataframe(g.sort_values("t_s"), hp).iloc[::2] for _, g in df_cal.groupby("run_id")],
        ignore_index=True,
    )
    segments = _select_calib_segments(df_100, max_per_run=1200)
    print(f"[Calib] Loaded {len(segments)} active segments ({sum(len(s) for s in segments)} rows @ 100 Hz) from CALIB_RUN_IDS only.", flush=True)

    p0 = load_ter26_params(TER26_CONFIG_DIR, use_cad_3d=True)
    mdl = TeR26HighFidelityCasADi(params=p0, use_3d_kinematics=True, use_thermal_coupling=True)
    th_base = theta_dict_to_vec(default_sysid_theta(p0))
    lam_base = np.array([p0.lambda_mux_base, p0.lambda_muy_base, p0.lambda_kya_base, p0.lambda_camber_base], dtype=np.float64)

    bounds = [
        (0.68, 0.95),     # lambda_mux
        (0.52, 0.72),     # lambda_muy
        (0.55, 0.85),     # lambda_kya
        (0.70, 1.50),     # lambda_camber
        (3600.0, 4400.0), # f_brk_max_n
        (60.0, 110.0),    # coast_drag_n
        (0.02, 0.08),     # driveline_viscous_nms
        (0.65, 1.05),     # throttle_gamma
        (2.0, 9.0),       # lsd_preload_nm
        (0.04, 0.16),     # lsd_ramp_drive
        (0.0, 0.80),      # sigma_fz_gamma
    ]
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    x_init = np.clip(np.array([
        p0.lambda_mux_base,
        p0.lambda_muy_base,
        p0.lambda_kya_base,
        p0.lambda_camber_base,
        p0.f_brk_max_n,
        p0.f_coast_n,
        p0.driveline_viscous_nms,
        p0.throttle_gamma,
        p0.lsd_preload_nm,
        p0.lsd_ramp_drive,
        p0.sigma_fz_gamma,
    ], dtype=np.float64), lb, ub)

    l0 = _eval_loss(x_init, mdl, segments, th_base, lam_base)
    print(f"[Calib] Baseline loss = {l0:.5f} | x0 = {np.round(x_init, 4).tolist()}", flush=True)

    best_x = x_init.copy()
    best_l = l0
    eval_cnt = 1

    def _obj_u(u: np.ndarray) -> float:
        nonlocal best_x, best_l, eval_cnt
        uc = np.clip(u, 0.0, 1.0)
        x = lb + uc * (ub - lb)
        val = _eval_loss(x, mdl, segments, th_base, lam_base)
        eval_cnt += 1
        if val < best_l:
            best_l = val
            best_x = x.copy()
            print(f"  [eval {eval_cnt:02d}] IMPROVED loss = {best_l:.5f} | x = {np.round(best_x, 4).tolist()}", flush=True)
        return val

    u0 = np.clip((x_init - lb) / (ub - lb), 0.0, 1.0)
    res = minimize(_obj_u, u0, method="Nelder-Mead", options={"maxfev": 65, "xatol": 0.03, "fatol": 1e-3})
    print(f"[Calib] Done in {time.time() - t0:.1f}s | evals={eval_cnt} | success={res.success}", flush=True)
    print(f"[Calib] Best loss: {l0:.5f} -> {best_l:.5f} ({(best_l - l0) / max(l0, 1e-9) * 100.0:+.2f}%)", flush=True)

    names = [
        "lambda_mux", "lambda_muy", "lambda_kya", "lambda_camber",
        "f_brk_max_n", "coast_drag_n", "driveline_viscous_nms", "throttle_gamma",
        "lsd_preload_nm", "lsd_ramp_drive", "sigma_fz_gamma",
    ]
    out_params = {k: round(float(v), 6) for k, v in zip(names, best_x)}
    print("[Calib] Calibrated params:", json.dumps(out_params, indent=2), flush=True)

    if best_l <= l0:
        tires_path = TER26_CONFIG_DIR / "tires.json"
        tires_d = json.loads(tires_path.read_text(encoding="utf-8"))
        tires_d["lambda_mux"] = out_params["lambda_mux"]
        tires_d["lambda_muy"] = out_params["lambda_muy"]
        tires_d["lambda_kya"] = out_params["lambda_kya"]
        tires_d["lambda_camber"] = out_params["lambda_camber"]
        tires_d["tire_relaxation_fz_gamma"] = out_params["sigma_fz_gamma"]
        tires_path.write_text(json.dumps(tires_d, indent=2) + "\n", encoding="utf-8")

        brk_path = TER26_CONFIG_DIR / "brakes.json"
        brk_d = json.loads(brk_path.read_text(encoding="utf-8"))
        brk_d["f_brk_max_n"] = out_params["f_brk_max_n"]
        brk_d["brake_mu"] = round(out_params["f_brk_max_n"] / (p0.mass * p0.gravity), 6)
        brk_path.write_text(json.dumps(brk_d, indent=2) + "\n", encoding="utf-8")

        pt_path = TER26_CONFIG_DIR / "powertrain.json"
        pt_d = json.loads(pt_path.read_text(encoding="utf-8"))
        pt_d["coast_drag_n"] = out_params["coast_drag_n"]
        pt_d["driveline_viscous_nms"] = out_params["driveline_viscous_nms"]
        pt_d["throttle_gamma"] = out_params["throttle_gamma"]
        pt_d["lsd_preload_nm"] = out_params["lsd_preload_nm"]
        pt_d["lsd_ramp_drive"] = out_params["lsd_ramp_drive"]
        pt_path.write_text(json.dumps(pt_d, indent=2) + "\n", encoding="utf-8")

        if TER26_VALIDATED_SPEC_PATH.exists():
            spec_d = json.loads(TER26_VALIDATED_SPEC_PATH.read_text(encoding="utf-8"))
            vp = spec_d.get("sysid_params", {})
            vp["lambda_mux_effective"] = out_params["lambda_mux"]
            vp["lambda_muy_effective"] = out_params["lambda_muy"]
            vp["kya_scale"] = out_params["lambda_kya"]
            vp["camber_scale"] = out_params["lambda_camber"]
            vp["mu_x_scale"] = round(out_params["lambda_mux"] / max(float(vp.get("lambda_mux_base", 0.78)), 1e-4), 6)
            vp["mu_y_scale"] = round(out_params["lambda_muy"] / max(float(vp.get("lambda_muy_base", 0.64)), 1e-4), 6)
            spec_d["sysid_params"] = vp
            TER26_VALIDATED_SPEC_PATH.write_text(json.dumps(spec_d, indent=2) + "\n", encoding="utf-8")
        print("[Calib] Updated ter26_rwd/{tires,brakes,powertrain}.json and ter26_validated_spec.json", flush=True)
    else:
        print("[Calib] Baseline already optimal; keeping current JSONs.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

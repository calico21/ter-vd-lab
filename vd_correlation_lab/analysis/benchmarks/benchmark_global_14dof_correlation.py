#!/usr/bin/env python3
"""
Apples-to-Apples Global 14-DOF Correlation Benchmark:
  Legacy Tire (v1) vs. Universal Hybrid Tire (v2)
against the R = 0.9883 baseline protocol on data/telemetry_ter26_corrected/.

Evaluates the full DifferentiableVehicle14Dof (3D double-wishbone kinematics,
14-DOF chassis + unsprung + wheel spin + carcass relaxation) with the exact
simulate_calibrated_on_run protocol (dt=0.01 s, horizon_reset_s=10.0,
vx_observer_tau_s=2.5), reporting Pearson R, R^2, and RMSE by channel and
by maneuver regime on blind validation run (20261004T095356.855Z) and all track runs.

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import casadi as ca
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.differentiable_casadi.vehicle_14dof_casadi import (  # noqa: E402
    DifferentiableVehicle14Dof,
    OUTPUT_IDX,
    STATE_IDX,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead  # noqa: E402
from vd_correlation_lab.validation.ter26_adjoint_calibration import (  # noqa: E402
    build_imu_obs_function,
    build_smooth_rwd_ctrl_function,
    unpack_phi,
)

ADJOINT_REPORT = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2" / "phi_calibrated_legacy_v1.json"
CORRECTED_PARQUET = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"
LAMBDA_TRACK_JSON = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2" / "ter26_lambda_track.json"


def _chan_metrics(real: np.ndarray, sim: np.ndarray) -> Dict[str, Any]:
    n = len(real)
    if n < 10:
        return {"r": None, "r2": None, "rmse": None, "mae": None, "n": int(n)}
    err = sim - real
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    sr = float(np.std(real))
    ss = float(np.std(sim))
    r = float(np.corrcoef(real, sim)[0, 1]) if (sr > 1e-8 and ss > 1e-8) else 0.0
    ss_tot = float(np.sum((real - np.mean(real)) ** 2))
    r2 = float(1.0 - np.sum(err * err) / max(ss_tot, 1e-12))
    return {
        "r": round(r, 5),
        "r2": round(r2, 5),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "n": int(n),
    }


def _simulate_14dof_run(
    model: DifferentiableVehicle14Dof,
    fn_ctrl: ca.Function,
    fn_obs: ca.Function,
    run: Dict[str, np.ndarray],
    th: np.ndarray,
    act: np.ndarray,
    imu: np.ndarray,
    t_tire_c: float = 20.0,
    horizon_reset_s: float = 10.0,
    vx_observer_tau_s: float = 2.5,
) -> Dict[str, np.ndarray]:
    t_s = run["t_s"]
    vx_r = run["vx_ms"]
    wz_r = run["wz_rads"]
    delta_r = run["delta_rad"]
    thr_r = run["throttle"]
    brk_r = run["brake"]
    n = len(t_s)
    dt = float(model.dt)
    wheel_r = float(model.cfg.wheel_radius)
    w = model.default_disturbance(t_tire_c=t_tire_c, t_motor_c=55.0)

    vx_s = np.zeros(n, dtype=np.float64)
    ax_s = np.zeros(n, dtype=np.float64)
    ay_s = np.zeros(n, dtype=np.float64)
    wz_s = np.zeros(n, dtype=np.float64)
    beta_s = np.zeros(n, dtype=np.float64)

    x = model.default_state(vx=max(float(vx_r[0]), 0.5), vy=0.0, wz=float(wz_r[0]))
    if len(x) > 32:
        x[32:40] = float(t_tire_c)
    last_reset = float(t_s[0])
    alpha_h = (1.0 - math.exp(-dt / vx_observer_tau_s)) if vx_observer_tau_s > 0.0 else 0.0

    for k in range(n):
        if vx_r[k] < 2.0 or (horizon_reset_s > 0.0 and (float(t_s[k]) - last_reset) >= horizon_reset_s):
            x = model.default_state(vx=max(float(vx_r[k]), 0.5), vy=0.0, wz=float(wz_r[k]))
            if len(x) > 32:
                x[32:40] = float(t_tire_c)
            last_reset = float(t_s[k])

        drv_k = np.array([float(delta_r[k]), float(thr_r[k]), float(brk_r[k])], dtype=np.float64)
        u_k = np.asarray(fn_ctrl(x[:32], drv_k, act), dtype=np.float64).ravel()
        x_next, y_next = model.step(x, u_k, th, w)
        obs_k = np.asarray(fn_obs(x_next[:32], y_next, imu), dtype=np.float64).ravel()

        wz_s[k] = obs_k[0]
        ay_s[k] = obs_k[1]
        ax_s[k] = obs_k[2]
        vx_s[k] = obs_k[3]
        beta_s[k] = float(y_next[OUTPUT_IDX["beta"]])

        x = x_next
        if alpha_h > 0.0 and (k + 1 < n):
            v_t = max(float(vx_r[k + 1]), 0.5)
            dv = (v_t - x[STATE_IDX["vx"]]) * alpha_h
            x[STATE_IDX["vx"]] += dv
            x[20:24] += dv / wheel_r

    return {
        "vx_sim": vx_s,
        "ax_sim": ax_s,
        "ay_sim": ay_s,
        "wz_sim": wz_s,
        "beta_sim": beta_s,
    }


def run_global_14dof_benchmark(out_dir: Path | None = None) -> Dict[str, Any]:
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2")
    dst.mkdir(parents=True, exist_ok=True)

    adj_rep = json.loads(ADJOINT_REPORT.read_text(encoding="utf-8"))
    if "phi_calibrated" in adj_rep:
        phi_cal = np.asarray(adj_rep["phi_calibrated"], dtype=np.float64)
    else:
        phi_cal = np.asarray(adj_rep["adjoint_sysid_calibration"]["phi_calibrated"], dtype=np.float64)

    phi_univ_path = dst / "phi_calibrated_universal.json"
    if phi_univ_path.exists():
        phi_u_rep = json.loads(phi_univ_path.read_text(encoding="utf-8"))
        phi_u_19 = np.asarray(phi_u_rep["phi_calibrated_universal"], dtype=np.float64)
        lam_u_dict = phi_u_rep["identified_lambda_track_14dof"]
        ad_for_model = TrackAdaptationHead(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        lmux_u = float(lam_u_dict["lambda_mux"])
        lmuy_u = float(lam_u_dict["lambda_muy"])
        lky_u = float(lam_u_dict["lambda_ky"])
        calib_source_u = "phi_calibrated_universal.json (14-DOF joint adjoint co-SysID on calib split)"
    else:
        ad_opt = TrackAdaptationHead.load_json(LAMBDA_TRACK_JSON)
        phi_u_19 = phi_cal.copy()
        ad_for_model = ad_opt
        lmux_u = float(ad_opt.lambda_mux)
        lmuy_u = float(ad_opt.lambda_muy)
        lky_u = 1.0
        calib_source_u = "ter26_lambda_track.json + Legacy phi_calibrated"

    # Load 100 Hz track runs from sanitized data/telemetry_ter26_corrected/
    df = pd.read_parquet(CORRECTED_PARQUET)
    track_runs: List[Dict[str, Any]] = []
    for rid in ("20261003T172622.377Z", "20261004T093600.310Z", "20261004T095356.855Z"):
        g = df[df["run_id"] == rid].iloc[::2].reset_index(drop=True)  # 200 Hz -> 100 Hz (dt=0.01 s)
        track_runs.append(
            {
                "run_id": rid,
                "split": str(g["run_split"].iloc[0]),
                "t_s": g["t_s"].to_numpy(dtype=np.float64),
                "vx_ms": g["vx_ref_ms"].to_numpy(dtype=np.float64),
                "ax_ms2": g["ax_ms2"].to_numpy(dtype=np.float64),
                "ay_ms2": g["ay_ms2"].to_numpy(dtype=np.float64),
                "wz_rads": g["wz_rads"].to_numpy(dtype=np.float64),
                "alpha_z_rads2": g["alpha_z_rads2"].to_numpy(dtype=np.float64),
                "beta_rad": g["beta_ekf_rad"].to_numpy(dtype=np.float64),
                "delta_rad": g["delta_wheel_rad"].to_numpy(dtype=np.float64),
                "throttle": g["throttle"].to_numpy(dtype=np.float64),
                "brake": g["brake"].to_numpy(dtype=np.float64),
                "is_active": (g["is_active"].to_numpy(dtype=bool)) & (g["valid_for_sysid"].to_numpy(dtype=bool)),
            }
        )

    fn_ctrl = build_smooth_rwd_ctrl_function(0.2032)
    fn_obs = build_imu_obs_function(9.81)

    print("[global-14dof] Building Legacy v1 and Universal v2 14-DOF CasADi models...", flush=True)
    m_leg = DifferentiableVehicle14Dof(
        vehicle_id="ter26_rwd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        grip_profile="COLD_TEST_OCT",
        dt=0.01,
        rk4_substeps=2,
        use_universal_tire=False,
    )
    m_univ = DifferentiableVehicle14Dof(
        vehicle_id="ter26_rwd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        grip_profile="COLD_TEST_OCT",
        dt=0.01,
        rk4_substeps=2,
        use_universal_tire=True,
        include_thermal_states=True,
        universal_adaptation=ad_for_model,
    )

    th_leg, act_leg, imu_leg = unpack_phi(phi_cal, m_leg.default_theta())
    # Universal v2 uses dedicated co-identified chassis/IMU/tire parameters (phi_calibrated_universal)
    th_u, act_u, imu_u = unpack_phi(phi_u_19, m_univ.default_theta())
    th_u[22] = lmux_u
    th_u[23] = lmuy_u
    th_u[24] = lky_u

    def eval_model(model: DifferentiableVehicle14Dof, th: np.ndarray, act: np.ndarray, imu: np.ndarray, t_tire: float, tag: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pools = {k: [] for k in ("vx_r", "vx_s", "ax_r", "ax_s", "ay_r", "ay_s", "wz_r", "wz_s", "beta_r", "beta_s", "brk", "az_r", "mask_val")}
        blind_trace = None
        for run in track_runs:
            sim = _simulate_14dof_run(model, fn_ctrl, fn_obs, run, th, act, imu, t_tire_c=t_tire)
            m = run["is_active"] & (np.abs(sim["vx_sim"] - run["vx_ms"]) < 6.0)
            pools["vx_r"].append(run["vx_ms"][m]); pools["vx_s"].append(sim["vx_sim"][m])
            pools["ax_r"].append(run["ax_ms2"][m]); pools["ax_s"].append(sim["ax_sim"][m])
            pools["ay_r"].append(run["ay_ms2"][m]); pools["ay_s"].append(sim["ay_sim"][m])
            pools["wz_r"].append(run["wz_rads"][m]); pools["wz_s"].append(sim["wz_sim"][m])
            pools["beta_r"].append(run["beta_rad"][m]); pools["beta_s"].append(sim["beta_sim"][m])
            pools["brk"].append(run["brake"][m])
            pools["az_r"].append(run["alpha_z_rads2"][m])
            pools["mask_val"].append(np.full(int(np.sum(m)), run["split"] == "val", dtype=bool))
            if run["run_id"] == "20261004T095356.855Z":
                blind_trace = {
                    "t_s": run["t_s"],
                    "ay_real": run["ay_ms2"],
                    "ay_sim": sim["ay_sim"],
                    "wz_real": run["wz_rads"],
                    "wz_sim": sim["wz_sim"],
                    "ax_real": run["ax_ms2"],
                    "ax_sim": sim["ax_sim"],
                }

        cat = {k: np.concatenate(v) for k, v in pools.items()}
        wall = time.perf_counter() - t0

        def block(mask: np.ndarray) -> Dict[str, Any]:
            m_prop = mask & (cat["brk"] < 0.05)
            return {
                "wz_rads": _chan_metrics(cat["wz_r"][mask], cat["wz_s"][mask]),
                "ay_ms2": _chan_metrics(cat["ay_r"][mask], cat["ay_s"][mask]),
                "ax_propulsion_ms2": _chan_metrics(cat["ax_r"][m_prop], cat["ax_s"][m_prop]),
                "ax_total_ms2": _chan_metrics(cat["ax_r"][mask], cat["ax_s"][mask]),
                "vx_ms": _chan_metrics(cat["vx_r"][mask], cat["vx_s"][mask]),
                "beta_rad": _chan_metrics(cat["beta_r"][mask], cat["beta_s"][mask]),
            }

        m_all = np.ones(len(cat["vx_r"]), dtype=bool)
        m_blind = cat["mask_val"]
        m_ss = m_all & (np.abs(cat["ay_r"]) > 4.0) & (np.abs(cat["az_r"]) < 1.5)
        m_slalom = m_all & (np.abs(cat["az_r"]) >= 1.5)
        m_accel = m_all & (cat["ax_r"] > 1.0) & (cat["brk"] < 0.05)
        m_brake = m_all & ((cat["ax_r"] < -1.5) | (cat["brk"] >= 0.05))

        out = {
            "wall_time_s": round(wall, 2),
            "all_track_runs": block(m_all),
            "blind_val_run": block(m_blind),
            "by_maneuver": {
                "steady_cornering": {
                    "ay_ms2": _chan_metrics(cat["ay_r"][m_ss], cat["ay_s"][m_ss]),
                    "wz_rads": _chan_metrics(cat["wz_r"][m_ss], cat["wz_s"][m_ss]),
                },
                "transient_slalom": {
                    "ay_ms2": _chan_metrics(cat["ay_r"][m_slalom], cat["ay_s"][m_slalom]),
                    "wz_rads": _chan_metrics(cat["wz_r"][m_slalom], cat["wz_s"][m_slalom]),
                },
                "propulsion_accel": {
                    "ax_ms2": _chan_metrics(cat["ax_r"][m_accel], cat["ax_s"][m_accel]),
                    "vx_ms": _chan_metrics(cat["vx_r"][m_accel], cat["vx_s"][m_accel]),
                },
                "braking": {
                    "ax_ms2": _chan_metrics(cat["ax_r"][m_brake], cat["ax_s"][m_brake]),
                    "vx_ms": _chan_metrics(cat["vx_r"][m_brake], cat["vx_s"][m_brake]),
                },
            },
        }
        print(
            f"[global-14dof {tag}] wall={wall:.1f}s | all wz R={out['all_track_runs']['wz_rads']['r']}, "
            f"ay R={out['all_track_runs']['ay_ms2']['r']}, ax_prop R={out['all_track_runs']['ax_propulsion_ms2']['r']}",
            flush=True,
        )
        return out, blind_trace

    res_leg, tr_leg = eval_model(m_leg, th_leg, act_leg, imu_leg, t_tire=55.0, tag="Legacy_v1")
    res_univ, tr_univ = eval_model(m_univ, th_u, act_u, imu_u, t_tire=20.0, tag="Universal_v2")

    # Save representative 25-second blind 14-DOF trace for plotting fig02
    i0, i1 = 12000, 14500
    np.savez_compressed(
        dst / "global_14dof_traces.npz",
        t_s=tr_univ["t_s"][i0:i1] - tr_univ["t_s"][i0],
        ay_real=tr_univ["ay_real"][i0:i1],
        ay_leg=tr_leg["ay_sim"][i0:i1],
        ay_univ=tr_univ["ay_sim"][i0:i1],
        wz_real=tr_univ["wz_real"][i0:i1],
        wz_leg=tr_leg["wz_sim"][i0:i1],
        wz_univ=tr_univ["wz_sim"][i0:i1],
        ax_real=tr_univ["ax_real"][i0:i1],
        ax_leg=tr_leg["ax_sim"][i0:i1],
        ax_univ=tr_univ["ax_sim"][i0:i1],
    )

    report = {
        "protocol": "DifferentiableVehicle14Dof (ter26_rwd, 3D double wishbone, dt=0.01s, horizon_reset_s=10s, vx_tau=2.5s)",
        "baseline_reference_r_wz": 0.98832,
        "legacy_v1_calibration": "ter26_adjoint_calibration_report.json (phi_calibrated untouched)",
        "universal_v2_calibration": calib_source_u,
        "legacy_v1_14dof": res_leg,
        "universal_v2_14dof": res_univ,
    }
    (dst / "global_14dof_correlation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_global_14dof_benchmark()

#!/usr/bin/env python3
"""
Out-of-Sample Blind Validation Benchmark (3 Stages: Raw -> Sensor Hygiene ->
Sensor Hygiene + Calibrated Actuators) and 0.5 s Pure Open-Loop Horizon
Evaluation on TeR26 (`20261004T095356.855Z`).

Pure ASCII.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.config.paths import GODOT_BIN, MIRENA_SIM_DIR  # noqa: E402
from vd_correlation_lab.models.vehicle_hierarchy import (  # noqa: E402
    VehicleHierarchyParams,
    build_vehicle_model,
)
from vd_correlation_lab.telemetry.sensor_hygiene_pipeline import (  # noqa: E402
    BLIND_RUN_IDS,
    CALIB_JSON_PATH,
    CALIB_RUN_IDS,
    FIG_DIR,
    OUT_RESULTS_DIR,
    PARQUET_ALL,
    SensorHygieneCalibParams,
    apply_hygiene_to_dataframe,
)

RUNNER_RES_PATH = "res://Scenes/Vehicle/tests/_ter26_replay_runner.gd"
OPENLOOP_RES_PATH = "res://Scenes/Vehicle/tests/_ter26_openloop_windows.gd"
BENCH_JSON_PATH = OUT_RESULTS_DIR / "TER26_HYGIENE_BLIND_BENCHMARK.json"


def _setup_white_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E6EA",
        "grid.linewidth": 0.6,
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
    })


def _metrics(real: np.ndarray, sim: np.ndarray) -> Dict[str, Any]:
    fin = np.isfinite(real) & np.isfinite(sim)
    r_v = real[fin]
    s_v = sim[fin]
    if len(r_v) < 20:
        return {"n": int(len(r_v)), "r": None, "r2": None, "rmse": None, "mae": None, "bias": None}
    err = s_v - r_v
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    sr, ss = float(np.std(r_v)), float(np.std(s_v))
    pr = float(np.corrcoef(r_v, s_v)[0, 1]) if (sr > 1e-9 and ss > 1e-9) else 0.0
    ss_tot = float(np.sum((r_v - np.mean(r_v)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / max(ss_tot, 1e-12))
    return {
        "n": int(len(r_v)),
        "r": round(pr, 5),
        "r2": round(r2, 5),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "bias": round(bias, 5),
    }


def _run_godot_model(
    df_100hz: pd.DataFrame,
    vehicle_model: str,
    calibrated_actuators: bool,
    mu_scale: float = 0.495282,
) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_csv = Path(tmpdir) / "in.csv"
        out_csv = Path(tmpdir) / "out.csv"
        cols = [
            "t_s", "delta_wheel_rad", "throttle", "brake", "trq_limit_nm",
            "vx_ref_ms", "wz_rads", "omega_rl_rads", "omega_rr_rads",
        ]
        if calibrated_actuators:
            cols.extend(["throttle_cal", "brake_cal"])
        df_100hz[cols].to_csv(in_csv, index=False)
        cmd = [
            str(GODOT_BIN), "--headless", "--path", str(MIRENA_SIM_DIR),
            "--script", RUNNER_RES_PATH, "--",
            "--input", str(in_csv),
            "--out", str(out_csv),
            "--vehicle_model", vehicle_model,
            "--tire_model", "pacejka_mf62",
            "--compound", "hoosier_16x7.5_10_r20",
            "--mu_scale", str(mu_scale),
            "--vx_observer_tau", "1.5",
            "--standstill_vx", "1.0",
            "--dt_sample", "0.01",
            "--substeps", "4",
            "--calibrated_actuators", "1" if calibrated_actuators else "0",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_csv.exists():
            raise RuntimeError(f"Godot runner failed ({vehicle_model}): {proc.stderr[-500:]}")
        return pd.read_csv(out_csv)


def _prepare_44dof_df(df_100: pd.DataFrame, calibrated_actuators: bool) -> pd.DataFrame:
    g = df_100.copy()
    if calibrated_actuators:
        # Map calibrated wheel forces (N) into 44-DOF normalized commands (2293.8 N drive, 3300 N brake)
        g["throttle"] = np.clip(g["throttle_cal"].to_numpy() * (2258.12 / 2293.8), 0.0, 1.0)
        g["brake"] = np.clip(g["brake_cal"].to_numpy() * (3181.38 / 3300.0), 0.0, 1.0)
    return g


def _run_44dof_model(df_100hz: pd.DataFrame, calibrated_actuators: bool = False) -> Dict[str, np.ndarray]:
    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    m5 = build_vehicle_model("tier5", params=vp, dt=0.01, rk4_substeps=2)
    return m5.simulate_telemetry_window(
        _prepare_44dof_df(df_100hz, calibrated_actuators),
        horizon_reset_s=0.0, standstill_vx_ms=1.0, vx_observer_tau_s=1.5, t_tire_c=20.0,
    )


def _select_openloop_windows(df_200: pd.DataFrame, win_len: int = 100) -> List[Tuple[str, int]]:
    """Select M=48 diverse non-overlapping 0.50 s windows (12 high-ay, 12 heavy brake, 12 chicane, 12 accel)."""
    n = len(df_200)
    act = df_200["is_active"].to_numpy(bool) & df_200["valid_for_sysid"].to_numpy(bool) & (df_200["vx_ms"].to_numpy() > 5.0)
    ay = np.abs(df_200["ay_cg_ms2"].to_numpy())
    ax = df_200["ax_cg_ms2"].to_numpy()
    dwz = np.abs(np.gradient(df_200["wz_rads"].to_numpy(), 0.005))

    def _pick_top(score: np.ndarray, k_target: int, used: np.ndarray) -> List[int]:
        idxs: List[int] = []
        order = np.argsort(-score)
        for i in order:
            if i + win_len >= n or i < 5:
                continue
            if not np.all(act[i : i + win_len]):
                continue
            if np.any(used[max(0, i - 40) : min(n, i + win_len + 40)]):
                continue
            idxs.append(int(i))
            used[i : i + win_len] = True
            if len(idxs) >= k_target:
                break
        return idxs

    used = np.zeros(n, dtype=bool)
    selected: List[Tuple[str, int]] = []
    for cat, sc in [
        ("high_ay", np.where(act, ay, -1.0)),
        ("heavy_brake", np.where(act, -ax, -99.0)),
        ("chicane", np.where(act, dwz, -1.0)),
        ("accel", np.where(act, ax, -99.0)),
    ]:
        for idx in _pick_top(sc, 12, used):
            selected.append((cat, idx))
    return selected


def _integrate_xy(vx: np.ndarray, vy: np.ndarray, wz: np.ndarray, dt: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    n = len(vx)
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    psi = 0.0
    for k in range(1, n):
        psi += float(wz[k - 1]) * dt
        x[k] = x[k - 1] + (float(vx[k - 1]) * math.cos(psi) - float(vy[k - 1]) * math.sin(psi)) * dt
        y[k] = y[k - 1] + (float(vx[k - 1]) * math.sin(psi) + float(vy[k - 1]) * math.cos(psi)) * dt
    return x, y


def _evaluate_openloop_horizon(df_clean_200: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run M=48 pure open-loop 0.50 s (100 steps @ 200 Hz) horizon tests across all 4 models."""
    windows = _select_openloop_windows(df_clean_200, win_len=100)
    m_win = len(windows)
    print(f"[Open-Loop 0.5s] Selected {m_win} windows from blind run.", flush=True)

    # Build flat CSV for Godot open-loop runner
    rows_list: List[Dict[str, Any]] = []
    ref_trajs: List[Dict[str, np.ndarray]] = []
    for wid, (cat, i0) in enumerate(windows):
        sl = df_clean_200.iloc[i0 : i0 + 100].reset_index(drop=True)
        vx_r = sl["vx_ms"].to_numpy(dtype=np.float64)
        vy_r = sl["vy_ekf_ms"].to_numpy(dtype=np.float64)
        wz_r = sl["wz_rads"].to_numpy(dtype=np.float64)
        beta_r = np.degrees(np.arctan2(vy_r, np.maximum(vx_r, 0.5)))
        xr, yr = _integrate_xy(vx_r, vy_r, wz_r, dt=0.005)
        ref_trajs.append({
            "cat": cat, "wz": wz_r, "vx": vx_r, "vy": vy_r, "beta": beta_r, "x": xr, "y": yr,
            "delta": sl["delta_wheel_rad"].to_numpy(),
            "thr_44": np.clip(sl["throttle_cal"].to_numpy() * (2258.12 / 2293.8), 0.0, 1.0),
            "brk_44": np.clip(sl["brake_cal"].to_numpy() * (3181.38 / 3300.0), 0.0, 1.0),
        })
        for sidx in range(100):
            rows_list.append({
                "win_id": wid,
                "step_idx": sidx,
                "vx_init": float(vx_r[0]),
                "vy_init": float(vy_r[0]),
                "wz_init": float(wz_r[0]),
                "delta_wheel_rad": float(sl["delta_wheel_rad"].iloc[sidx]),
                "throttle_cal": float(sl["throttle_cal"].iloc[sidx]),
                "brake_cal": float(sl["brake_cal"].iloc[sidx]),
            })
    df_win_in = pd.DataFrame(rows_list)

    eval_steps = {"0.10s": 19, "0.25s": 49, "0.50s": 99}
    horizon_summary: Dict[str, Any] = {"n_windows": m_win, "models": {}}
    plot_curves: Dict[str, Dict[str, np.ndarray]] = {}

    def _score_trajectories(sim_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        err_wz = np.zeros((m_win, 100))
        err_beta = np.zeros((m_win, 100))
        err_vx = np.zeros((m_win, 100))
        err_pos = np.zeros((m_win, 100))
        for wid, (wz_s, vx_s, vy_s) in enumerate(sim_list):
            ref = ref_trajs[wid]
            beta_s = np.degrees(np.arctan2(vy_s, np.maximum(vx_s, 0.5)))
            xs, ys = _integrate_xy(vx_s, vy_s, wz_s, dt=0.005)
            err_wz[wid] = wz_s - ref["wz"]
            err_beta[wid] = beta_s - ref["beta"]
            err_vx[wid] = vx_s - ref["vx"]
            err_pos[wid] = np.hypot(xs - ref["x"], ys - ref["y"])

        rmse_t = {
            "wz_rads": np.sqrt(np.mean(err_wz ** 2, axis=0)),
            "beta_deg": np.sqrt(np.mean(err_beta ** 2, axis=0)),
            "vx_ms": np.sqrt(np.mean(err_vx ** 2, axis=0)),
            "pos_err_m": np.sqrt(np.mean(err_pos ** 2, axis=0)),
        }
        res_dict: Dict[str, Any] = {}
        for t_lbl, idx in eval_steps.items():
            res_dict[t_lbl] = {k: round(float(v[idx]), 5) for k, v in rmse_t.items()}
        return res_dict, rmse_t

    for m_id in ("planar_7dof", "rigidbody_modular", "native_14dof"):
        print(f"[Open-Loop 0.5s] Evaluating {m_id}...", flush=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            ic = Path(tmpdir) / "win_in.csv"
            oc = Path(tmpdir) / "win_out.csv"
            df_win_in.to_csv(ic, index=False)
            cmd = [
                str(GODOT_BIN), "--headless", "--path", str(MIRENA_SIM_DIR),
                "--script", OPENLOOP_RES_PATH, "--",
                "--input", str(ic), "--out", str(oc),
                "--vehicle_model", m_id,
                "--tire_model", "pacejka_mf62",
                "--compound", "hoosier_16x7.5_10_r20",
                "--mu_scale", "0.495282",
                "--dt", "0.005",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not oc.exists():
                raise RuntimeError(f"Open-loop runner failed ({m_id}): {proc.stderr[-400:]}")
            df_out = pd.read_csv(oc)
        sim_list = []
        for wid in range(m_win):
            sub = df_out[df_out["win_id"] == wid].sort_values("step_idx")
            sim_list.append((sub["wz_rads"].to_numpy(), sub["vx_ms"].to_numpy(), sub["vy_ms"].to_numpy()))
        res_d, curves_d = _score_trajectories(sim_list)
        horizon_summary["models"][m_id] = res_d
        plot_curves[m_id] = curves_d

    # 44-DOF CasADi at dt=0.005 s (pure open-loop)
    print("[Open-Loop 0.5s] Evaluating 44dof_casadi...", flush=True)
    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    m5 = build_vehicle_model("tier5", params=vp, dt=0.005, rk4_substeps=1)
    sim_list_44 = []
    sample_xy_pair: Dict[str, Any] = {}
    for wid, ref in enumerate(ref_trajs):
        x = m5.default_state(vx=max(float(ref["vx"][0]), 0.5), vy=float(ref["vy"][0]), wz=float(ref["wz"][0]), t_tire_c=20.0)
        wz_s = np.zeros(100)
        vx_s = np.zeros(100)
        vy_s = np.zeros(100)
        for sidx in range(100):
            drv = np.array([float(ref["delta"][sidx]), float(ref["thr_44"][sidx]), float(ref["brk_44"][sidx])], dtype=np.float64)
            x, y = m5.step(x, drv)
            wz_s[sidx] = y["wz_obs"]
            vx_s[sidx] = y["vx_ms"]
            vy_s[sidx] = y["vy_ms"]
        sim_list_44.append((wz_s, vx_s, vy_s))
        if wid == 0:
            xs, ys = _integrate_xy(vx_s, vy_s, wz_s, dt=0.005)
            sample_xy_pair = {"xr": ref["x"], "yr": ref["y"], "xs44": xs, "ys44": ys}

    res_44, curves_44 = _score_trajectories(sim_list_44)
    horizon_summary["models"]["44dof_casadi"] = res_44
    plot_curves["44dof_casadi"] = curves_44
    return horizon_summary, {"curves": plot_curves, "sample_xy": sample_xy_pair}


def _update_figures(bench: Dict[str, Any], ol_plot: Dict[str, Any]) -> None:
    _setup_white_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Updated 3-stage Blind Model Accuracy Jump
    models = ["planar_7dof", "rigidbody_modular", "native_14dof", "44dof_casadi"]
    labels = ["7-DOF", "RigidBody", "14-DOF", "44-DOF"]
    ax_b = [bench[m]["before"]["ax_cg_ms2"]["rmse"] for m in models]
    ax_s = [bench[m]["hygiene_sensors"]["ax_cg_ms2"]["rmse"] for m in models]
    ax_f = [bench[m]["after_full"]["ax_cg_ms2"]["rmse"] for m in models]

    vx_bias_b = [abs(bench[m]["before"]["vx_ms"]["bias"]) for m in models]
    vx_bias_s = [abs(bench[m]["hygiene_sensors"]["vx_ms"]["bias"]) for m in models]
    vx_bias_f = [abs(bench[m]["after_full"]["vx_ms"]["bias"]) for m in models]

    wz_r2_b = [bench[m]["before"]["wz_rads"]["r2"] for m in models]
    wz_r2_s = [bench[m]["hygiene_sensors"]["wz_rads"]["r2"] for m in models]
    wz_r2_f = [bench[m]["after_full"]["wz_rads"]["r2"] for m in models]

    x_pos = np.arange(len(models))
    w_b = 0.26
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
    for ax_i, (vb, vs, vf, title, yl) in zip(axes, [
        (ax_b, ax_s, ax_f, "A. Blind ax_CG RMSE [m/s^2]", "RMSE [m/s^2]"),
        (vx_bias_b, vx_bias_s, vx_bias_f, "B. Blind |vx| Bias [m/s]", "|Bias| [m/s]"),
        (wz_r2_b, wz_r2_s, wz_r2_f, "C. Blind Yaw Rate wz R^2", "R^2 [-]"),
    ]):
        ax_i.bar(x_pos - w_b, vb, width=w_b, color="#C0392B", label="1. Raw")
        ax_i.bar(x_pos, vs, width=w_b, color="#E67E22", label="2. Sensor Hygiene")
        ax_i.bar(x_pos + w_b, vf, width=w_b, color="#1F77B4", label="3. + Calib Actuators")
        ax_i.set_xticks(x_pos)
        ax_i.set_xticklabels(labels)
        ax_i.set_title(title)
        ax_i.set_ylabel(yl)
        ax_i.legend()
    axes[2].set_ylim(0.85, 1.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ed_ter27_hygiene_blind_model_accuracy_jump.png", dpi=300)
    plt.close(fig)

    # 2. Open-Loop 0.5 s Horizon Plot
    t_h = np.arange(1, 101, dtype=np.float64) * 0.005
    curves = ol_plot["curves"]
    colors = {"planar_7dof": "#2CA02C", "rigidbody_modular": "#E67E22", "native_14dof": "#9B59B6", "44dof_casadi": "#1F77B4"}
    names = {"planar_7dof": "7-DOF", "rigidbody_modular": "RigidBody", "native_14dof": "14-DOF", "44dof_casadi": "44-DOF"}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=300)
    for ax_i, (ch, title, yl) in zip(axes.flat, [
        ("wz_rads", "A. Open-Loop Yaw Rate RMSE (M=48 windows)", "RMSE [rad/s]"),
        ("beta_deg", "B. Open-Loop Sideslip beta RMSE", "RMSE [deg]"),
        ("vx_ms", "C. Open-Loop Speed vx RMSE", "RMSE [m/s]"),
        ("pos_err_m", "D. Open-Loop Cartesian Position Error", "RMSE [m]"),
    ]):
        for m_id in models:
            ax_i.plot(t_h, curves[m_id][ch], lw=1.7, color=colors[m_id], label=names[m_id])
        ax_i.set_title(title)
        ax_i.set_xlabel("Prediction Horizon [s]")
        ax_i.set_ylabel(yl)
        ax_i.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ed_ter27_hygiene_openloop_horizon_05s.png", dpi=300)
    plt.close(fig)


def main() -> int:
    calib_payload = json.loads(CALIB_JSON_PATH.read_text(encoding="utf-8"))
    params = SensorHygieneCalibParams(**calib_payload["parameters"])

    df_all = pd.read_parquet(PARQUET_ALL)
    blind_id = BLIND_RUN_IDS[0]
    df_blind_200 = df_all[df_all["run_id"] == blind_id].sort_values("t_s").reset_index(drop=True)
    df_clean_200 = apply_hygiene_to_dataframe(df_blind_200, params)
    df_clean_100 = df_clean_200.iloc[::2].reset_index(drop=True)

    mask_clean = (
        df_clean_100["is_active"].to_numpy(dtype=bool)
        & df_clean_100["valid_for_sysid"].to_numpy(dtype=bool)
        & (df_clean_100["vx_ref_ms"].to_numpy(dtype=np.float64) > 1.5)
    )

    # Load prior before/hygiene_sensors metrics if present so we don't duplicate 6 slow runs
    prev = json.loads(BENCH_JSON_PATH.read_text(encoding="utf-8")) if BENCH_JSON_PATH.exists() else {}
    prev_models = prev.get("models", {})

    channels = ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms", "omega_rl_rads", "omega_rr_rads")
    bench: Dict[str, Any] = {}

    for m_id in ("planar_7dof", "rigidbody_modular", "native_14dof"):
        print(f"[Blind 3-Stage] Running {m_id} Stage 3 (Calibrated Actuators)...", flush=True)
        sim_full = _run_godot_model(df_clean_100, m_id, calibrated_actuators=True)
        pm = prev_models.get(m_id, {})
        bench[m_id] = {
            "before": pm.get("before", {}),
            "hygiene_sensors": pm.get("hygiene_sensors", pm.get("after", {})),
            "after_full": {ch: _metrics(df_clean_100[ch].to_numpy()[mask_clean], sim_full[ch].to_numpy()[mask_clean]) for ch in channels},
        }

    print("[Blind 3-Stage] Running 44dof_casadi Stage 3 (Calibrated Actuators)...", flush=True)
    sim44_full = _run_44dof_model(df_clean_100, calibrated_actuators=True)
    ch44 = ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms", "omega_fl_rads", "omega_fr_rads", "omega_rl_rads", "omega_rr_rads")
    pm44 = prev_models.get("44dof_casadi", {})
    bench["44dof_casadi"] = {
        "before": pm44.get("before", {}),
        "hygiene_sensors": pm44.get("hygiene_sensors", pm44.get("after", {})),
        "after_full": {ch: _metrics(df_clean_100[ch].to_numpy()[mask_clean], np.asarray(sim44_full[ch])[mask_clean]) for ch in ch44},
    }

    ol_summary, ol_plot = _evaluate_openloop_horizon(df_clean_200)
    _update_figures(bench, ol_plot)

    out_payload = {
        "schema_version": "ter26_hygiene_blind_benchmark_v2",
        "calib_runs": list(CALIB_RUN_IDS),
        "blind_runs": list(BLIND_RUN_IDS),
        "n_blind_active": int(np.sum(mask_clean)),
        "models": bench,
        "openloop_horizon_05s": ol_summary,
        "figures": [
            "ed_ter27_hygiene_imu_kinematic_closure.png",
            "ed_ter27_hygiene_can_lag_and_steering_map.png",
            "ed_ter27_hygiene_longitudinal_torque_brake_recon.png",
            "ed_ter27_hygiene_blind_model_accuracy_jump.png",
            "ed_ter27_hygiene_openloop_horizon_05s.png",
        ],
    }
    BENCH_JSON_PATH.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print("Saved v2 benchmark JSON:", BENCH_JSON_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

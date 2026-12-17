#!/usr/bin/env python3
"""
Blind Validation Evaluation (20261004T095356.855Z) for TeR26 Physics & Parity Upgrade.
Compares Before (saved baseline in TER26_HYGIENE_BLIND_BENCHMARK.json) vs After
(Godot native_14dof, rigidbody_modular, planar_7dof, and CasADi 13-state TeR26HighFidelityCasADi),
saves Before vs After JSON, and generates the 300 DPI temporal validation plot.

Pure ASCII.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.vehicle_14dof.ter26_high_fidelity_model import (  # noqa: E402
    TeR26HighFidelityCasADi,
)
from vd_correlation_lab.telemetry.run_hygiene_blind_benchmark import (  # noqa: E402
    BENCH_JSON_PATH,
    _metrics,
    _run_godot_model,
    _setup_white_style,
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

OUT_COMPARISON_JSON = OUT_RESULTS_DIR / "TER26_PARITY_UPGRADE_BEFORE_VS_AFTER.json"
OUT_PLOT_PNG = FIG_DIR / "fig01_all_signals_time_overlay_blind_validation.png"
CHANNELS = ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms", "omega_rl_rads", "omega_rr_rads")


def _plot_blind_timeseries(
    df_100: pd.DataFrame,
    mask: np.ndarray,
    sim_godot: pd.DataFrame,
    sim_casadi: Dict[str, np.ndarray],
) -> None:
    _setup_white_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Pick a high-dynamic 20 s contiguous active window inside the blind run
    t_s = df_100["t_s"].to_numpy(dtype=np.float64)
    ay_abs = np.abs(df_100["ay_cg_ms2"].to_numpy(dtype=np.float64))
    win = 2000  # 20.0 s at 100 Hz
    best_i = 0
    best_sc = -1.0
    for st in range(0, max(1, len(df_100) - win), 250):
        if float(np.mean(mask[st : st + win])) > 0.85:
            sc = float(np.mean(ay_abs[st : st + win]))
            if sc > best_sc:
                best_sc = sc
                best_i = st
    sl = slice(best_i, min(best_i + win, len(df_100)))
    tt = t_s[sl] - t_s[best_i]

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 9.0), dpi=300, sharex=True)
    specs = [
        (axes[0, 0], "wz_rads", "Yaw Rate wz [rad/s]", df_100["wz_rads"].to_numpy()[sl], sim_godot["wz_rads"].to_numpy()[sl], sim_casadi["wz_sim"][sl]),
        (axes[0, 1], "ay_imu_ms2", "Lateral Accel ay_IMU (ASM330LHH) [m/s^2]", df_100["ay_ms2"].to_numpy()[sl], sim_godot["ay_imu_ms2"].to_numpy()[sl], sim_casadi["ay_imu"][sl]),
        (axes[1, 0], "ax_imu_ms2", "Longitudinal Accel ax_IMU (ASM330LHH) [m/s^2]", df_100["ax_ms2"].to_numpy()[sl], sim_godot["ax_imu_ms2"].to_numpy()[sl], sim_casadi["ax_imu"][sl]),
        (axes[1, 1], "vx_ms", "Longitudinal Speed vx [m/s]", df_100["vx_ms"].to_numpy()[sl], sim_godot["vx_ms"].to_numpy()[sl], sim_casadi["vx_sim"][sl]),
        (axes[2, 0], "omega_rl_rads", "Rear Left Wheel Speed omega_RL [rad/s]", df_100["omega_rl_rads"].to_numpy()[sl], sim_godot["omega_rl_rads"].to_numpy()[sl], sim_casadi["omega_sim"][sl, 2]),
        (axes[2, 1], "omega_rr_rads", "Rear Right Wheel Speed omega_RR [rad/s]", df_100["omega_rr_rads"].to_numpy()[sl], sim_godot["omega_rr_rads"].to_numpy()[sl], sim_casadi["omega_sim"][sl, 3]),
    ]
    for ax_i, _ch, title, y_real, y_g, y_c in specs:
        ax_i.plot(tt, y_real, color="#111111", lw=1.45, label="Blind Telemetry")
        ax_i.plot(tt, y_g, color="#1F77B4", lw=1.20, ls="-", alpha=0.90, label="Godot 14-DOF (LSD+re+PINN)")
        ax_i.plot(tt, y_c, color="#E67E22", lw=1.15, ls="--", alpha=0.90, label="CasADi 13-State (RK4)")
        ax_i.set_title(title)
        ax_i.legend(loc="upper right")
    axes[2, 0].set_xlabel("Time in Window [s]")
    axes[2, 1].set_xlabel("Time in Window [s]")
    fig.suptitle("TeR26 Blind Validation (20261004T095356.855Z): Godot 14-DOF vs CasADi 13-State vs Telemetry", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_PLOT_PNG, dpi=300)
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    cal = json.loads(CALIB_JSON_PATH.read_text(encoding="utf-8"))
    hp = SensorHygieneCalibParams(**cal["parameters"])

    df_all = pd.read_parquet(PARQUET_ALL)
    blind_id = BLIND_RUN_IDS[0]
    df_blind_200 = df_all[df_all["run_id"] == blind_id].sort_values("t_s").reset_index(drop=True)
    df_clean_100 = apply_hygiene_to_dataframe(df_blind_200, hp).iloc[::2].reset_index(drop=True)
    mask = (
        df_clean_100["is_active"].to_numpy(dtype=bool)
        & df_clean_100["valid_for_sysid"].to_numpy(dtype=bool)
        & (df_clean_100["vx_ref_ms"].to_numpy(dtype=np.float64) > 1.5)
    )
    print(f"[Blind Eval] Run={blind_id} | rows_100hz={len(df_clean_100)} | n_active={int(np.sum(mask))}", flush=True)

    prev = json.loads(BENCH_JSON_PATH.read_text(encoding="utf-8")) if BENCH_JSON_PATH.exists() else {}
    prev_models = prev.get("models", {})

    after_metrics: Dict[str, Dict[str, Any]] = {}
    godot_sims: Dict[str, pd.DataFrame] = {}

    for m_id in ("native_14dof", "rigidbody_modular", "planar_7dof"):
        print(f"[Blind Eval] Running Godot {m_id}...", flush=True)
        sim_g = _run_godot_model(df_clean_100, m_id, calibrated_actuators=True, mu_scale=-1.0)
        godot_sims[m_id] = sim_g
        m_dict = {ch: _metrics(df_clean_100[ch].to_numpy(np.float64)[mask], sim_g[ch].to_numpy(np.float64)[mask]) for ch in CHANNELS}
        m_dict["ax_imu_vs_raw"] = _metrics(df_clean_100["ax_ms2"].to_numpy(np.float64)[mask], sim_g["ax_imu_ms2"].to_numpy(np.float64)[mask])
        m_dict["ay_imu_vs_raw"] = _metrics(df_clean_100["ay_ms2"].to_numpy(np.float64)[mask], sim_g["ay_imu_ms2"].to_numpy(np.float64)[mask])
        after_metrics[m_id] = m_dict

    print("[Blind Eval] Running CasADi 13-state TeR26HighFidelityCasADi...", flush=True)
    mdl = TeR26HighFidelityCasADi(use_3d_kinematics=True, use_thermal_coupling=True)
    t4 = df_clean_100[["T_tire_fl_c", "T_tire_fr_c", "T_tire_rl_c", "T_tire_rr_c"]].fillna(55.0).to_numpy(dtype=np.float64)
    w4 = df_clean_100[["omega_fl_rads", "omega_fr_rads", "omega_rl_rads", "omega_rr_rads"]].fillna(0.0).to_numpy(dtype=np.float64)
    sim_c = mdl.simulate_trajectory(
        t_s=df_clean_100["t_s"].to_numpy(dtype=np.float64),
        delta_rad=df_clean_100["delta_wheel_rad"].to_numpy(dtype=np.float64),
        ax_cmd_drive=np.zeros(len(df_clean_100)),
        vx_meas=df_clean_100["vx_ref_ms"].to_numpy(dtype=np.float64),
        wz_meas=df_clean_100["wz_rads"].to_numpy(dtype=np.float64),
        t_tire_4=t4,
        horizon_observer_tau_s=1.5,
        throttle=df_clean_100["throttle_cal"].to_numpy(dtype=np.float64),
        brake=df_clean_100["brake_cal"].to_numpy(dtype=np.float64),
        trq_limit_nm=df_clean_100["trq_limit_nm"].to_numpy(dtype=np.float64),
        omega_init=w4,
    )
    after_metrics["ter26_casadi_13dof"] = {
        "wz_rads": _metrics(df_clean_100["wz_rads"].to_numpy(np.float64)[mask], sim_c["wz_sim"][mask]),
        "ay_cg_ms2": _metrics(df_clean_100["ay_cg_ms2"].to_numpy(np.float64)[mask], sim_c["ay_sim"][mask]),
        "ax_cg_ms2": _metrics(df_clean_100["ax_cg_ms2"].to_numpy(np.float64)[mask], sim_c["ax_sim"][mask]),
        "vx_ms": _metrics(df_clean_100["vx_ms"].to_numpy(np.float64)[mask], sim_c["vx_sim"][mask]),
        "omega_rl_rads": _metrics(df_clean_100["omega_rl_rads"].to_numpy(np.float64)[mask], sim_c["omega_sim"][mask, 2]),
        "omega_rr_rads": _metrics(df_clean_100["omega_rr_rads"].to_numpy(np.float64)[mask], sim_c["omega_sim"][mask, 3]),
        "ax_imu_vs_raw": _metrics(df_clean_100["ax_ms2"].to_numpy(np.float64)[mask], sim_c["ax_imu"][mask]),
        "ay_imu_vs_raw": _metrics(df_clean_100["ay_ms2"].to_numpy(np.float64)[mask], sim_c["ay_imu"][mask]),
    }

    # Godot vs CasADi direct parity on blind run
    parity = {
        "wz_rads": _metrics(sim_c["wz_sim"][mask], godot_sims["native_14dof"]["wz_rads"].to_numpy(np.float64)[mask]),
        "ay_cg_ms2": _metrics(sim_c["ay_sim"][mask], godot_sims["native_14dof"]["ay_cg_ms2"].to_numpy(np.float64)[mask]),
        "ax_cg_ms2": _metrics(sim_c["ax_sim"][mask], godot_sims["native_14dof"]["ax_cg_ms2"].to_numpy(np.float64)[mask]),
        "ax_imu_ms2": _metrics(sim_c["ax_imu"][mask], godot_sims["native_14dof"]["ax_imu_ms2"].to_numpy(np.float64)[mask]),
        "ay_imu_ms2": _metrics(sim_c["ay_imu"][mask], godot_sims["native_14dof"]["ay_imu_ms2"].to_numpy(np.float64)[mask]),
        "vx_ms": _metrics(sim_c["vx_sim"][mask], godot_sims["native_14dof"]["vx_ms"].to_numpy(np.float64)[mask]),
        "omega_rl_rads": _metrics(sim_c["omega_sim"][mask, 2], godot_sims["native_14dof"]["omega_rl_rads"].to_numpy(np.float64)[mask]),
        "omega_rr_rads": _metrics(sim_c["omega_sim"][mask, 3], godot_sims["native_14dof"]["omega_rr_rads"].to_numpy(np.float64)[mask]),
    }

    _plot_blind_timeseries(df_clean_100, mask, godot_sims["native_14dof"], sim_c)

    comparison = {
        "schema_version": "ter26_parity_upgrade_before_vs_after_v1",
        "calib_runs": list(CALIB_RUN_IDS),
        "blind_run": blind_id,
        "n_blind_active": int(np.sum(mask)),
        "before_after": {},
        "ter26_casadi_13dof": after_metrics["ter26_casadi_13dof"],
        "godot_vs_casadi_parity": parity,
        "temporal_plot": str(OUT_PLOT_PNG.relative_to(REPO_ROOT)),
    }
    for m_id in ("planar_7dof", "rigidbody_modular", "native_14dof"):
        b_all = prev_models.get(m_id, {}).get("after_full", {})
        comparison["before_after"][m_id] = {
            "before": b_all,
            "after": after_metrics[m_id],
        }

    OUT_COMPARISON_JSON.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"[Blind Eval] Saved {OUT_COMPARISON_JSON} and {OUT_PLOT_PNG} in {time.time() - t0:.1f}s", flush=True)

    # Print concise summary table
    for m_id in ("native_14dof", "rigidbody_modular", "planar_7dof", "ter26_casadi_13dof"):
        print(f"\n=== {m_id} ===", flush=True)
        for ch in CHANNELS + ("ax_imu_vs_raw", "ay_imu_vs_raw"):
            v = after_metrics[m_id][ch]
            b = prev_models.get(m_id, {}).get("after_full", {}).get(ch)
            if b:
                print(
                    f"  {ch:14s}: R={b['r']:.4f}->{v['r']:.4f} | R2={b['r2']:.4f}->{v['r2']:.4f} | "
                    f"RMSE={b['rmse']:.4f}->{v['rmse']:.4f} | MAE={b['mae']:.4f}->{v['mae']:.4f} | bias={b['bias']:+.4f}->{v['bias']:+.4f}",
                    flush=True,
                )
            else:
                print(
                    f"  {ch:14s}: R={v['r']:.4f} | R2={v['r2']:.4f} | RMSE={v['rmse']:.4f} | MAE={v['mae']:.4f} | bias={v['bias']:+.4f}",
                    flush=True,
                )
    print("\n=== Godot native_14dof vs CasADi 13-State Parity ===", flush=True)
    for ch, v in parity.items():
        print(f"  {ch:14s}: R={v['r']:.4f} | R2={v['r2']:.4f} | RMSE={v['rmse']:.4f} | bias={v['bias']:+.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

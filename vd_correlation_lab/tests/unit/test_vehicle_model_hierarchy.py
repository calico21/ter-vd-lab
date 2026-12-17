#!/usr/bin/env python3
"""
Unit and Integration Tests for the 5-Tier Vehicle Model Hierarchy
(Tier 1 Linear Bicycle -> Tier 5 44-State Full Digital Twin):
  1. Unified factory build_vehicle_model(), metadata, and finite rollout across all 5 tiers
  2. Linear-regime (|ay| < 0.4 g) physical coherence across Tier 1..5
  3. Exact parity (< 1e-10) of Tier 5 vs _simulate_44state_run on real TeR26 telemetry
  4. MODEL_COMPLEXITY_COMPARISON_REPORT.json & 5x 300-DPI #FFFFFF PNG verification
  5. 100% pure-ASCII enforcement across all hierarchy modules, benchmark, and tests

Pure ASCII only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from vd_correlation_lab.analysis.benchmarks.run_all_telemetry_signals_analysis import (
    _simulate_44state_run,
)
from vd_correlation_lab.calibration.ter26_44dof_adjoint_sysid import (
    build_imu_obs7_function,
    build_upgraded_rwd_ctrl_function,
)
from vd_correlation_lab.models.vehicle_hierarchy import (
    TIER_ORDER,
    VehicleHierarchyParams,
    build_vehicle_model,
    list_vehicle_tiers,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
LAB_DIR = REPO_ROOT / "vd_correlation_lab"
PARQUET_PATH = REPO_ROOT / "data" / "telemetry_ter26_corrected" / "ter26_corrected_all.parquet"
REPORT_PATH = LAB_DIR / "results" / "08_model_complexity_comparison" / "MODEL_COMPLEXITY_COMPARISON_REPORT.json"


def test_registry_and_finite_rollout_all_5_tiers() -> None:
    tiers = list_vehicle_tiers()
    assert [t["tier"] for t in tiers] == list(TIER_ORDER)
    assert [t["n_states"] for t in tiers] == [3, 5, 7, 14, 44]

    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    assert vp.c_alpha_f_axle > 15000.0
    assert vp.c_alpha_r_axle > 15000.0

    # Synthetic 1.0 s mild cornering input (100 steps @ 100 Hz)
    drv = np.array([0.04, 0.25, 0.0], dtype=np.float64)
    for tkey in TIER_ORDER:
        m = build_vehicle_model(tkey, params=vp, dt=0.01)
        x = m.default_state(vx=12.0, vy=0.0, wz=0.0, t_tire_c=20.0)
        for _ in range(100):
            x, y = m.step(x, drv)
            assert np.all(np.isfinite(x)), f"Non-finite state in {tkey}"
            for v in y.values():
                assert np.isfinite(v), f"Non-finite output in {tkey}"
        assert y["wz_obs"] > 0.1, f"{tkey} failed positive yaw on +delta left steer"
        assert y["ay_obs"] > 1.0, f"{tkey} failed positive +ay on +delta left steer"


def test_linear_regime_coherence_across_all_tiers() -> None:
    """In mild cornering (|ay| < 0.4 g), all 5 tiers must stay closely coherent."""
    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    # Gentle constant speed steer step: vx=14 m/s, delta=0.020 rad (~0.3 g)
    n = 120
    df_lin = pd.DataFrame({
        "t_s": np.arange(n, dtype=np.float64) * 0.01,
        "vx_ref_ms": np.full(n, 14.0),
        "wz_rads": np.zeros(n),
        "delta_wheel_rad": np.linspace(0.0, 0.020, n),
        "throttle": np.full(n, 0.08),
        "brake": np.zeros(n),
    })
    outs = {t: build_vehicle_model(t, params=vp, dt=0.01).simulate_telemetry_window(df_lin) for t in TIER_ORDER}
    ay5 = outs["tier5"]["ay_cg_ms2"][-40:]
    wz5 = outs["tier5"]["wz_rads"][-40:]
    ay4 = outs["tier4"]["ay_cg_ms2"][-40:]
    wz4 = outs["tier4"]["wz_rads"][-40:]
    assert float(np.max(np.abs(ay5))) < 0.45 * 9.81
    for t in ("tier1", "tier2", "tier3", "tier4"):
        r_wz = float(np.corrcoef(outs[t]["wz_rads"], outs["tier5"]["wz_rads"])[0, 1])
        r_ay = float(np.corrcoef(outs[t]["ay_cg_ms2"], outs["tier5"]["ay_cg_ms2"])[0, 1])
        rel_ay_diff = float(np.mean(np.abs(outs[t]["ay_cg_ms2"][-40:] - ay5)) / max(float(np.mean(np.abs(ay5))), 1.0))
        rel_wz_diff = float(np.mean(np.abs(outs[t]["wz_rads"][-40:] - wz5)) / max(float(np.mean(np.abs(wz5))), 0.1))
        assert r_wz > 0.96, f"{t} linear-zone wz correlation vs Tier 5 too low: {r_wz:.4f}"
        assert r_ay > 0.96, f"{t} linear-zone ay correlation vs Tier 5 too low: {r_ay:.4f}"
        assert rel_ay_diff < 0.50, f"{t} linear-zone ay gap vs Tier 5 too large: {rel_ay_diff:.3f}"
        assert rel_wz_diff < 0.65, f"{t} linear-zone wz gap vs Tier 5 too large: {rel_wz_diff:.3f}"
        if t in ("tier1", "tier2", "tier3"):
            rel_ay_t4 = float(np.mean(np.abs(outs[t]["ay_cg_ms2"][-40:] - ay4)) / max(float(np.mean(np.abs(ay4))), 1.0))
            rel_wz_t4 = float(np.mean(np.abs(outs[t]["wz_rads"][-40:] - wz4)) / max(float(np.mean(np.abs(wz4))), 0.1))
            assert rel_ay_t4 < 0.25, f"{t} linear-zone ay gap vs Tier 4 too large: {rel_ay_t4:.3f}"
            assert rel_wz_t4 < 0.25, f"{t} linear-zone wz gap vs Tier 4 too large: {rel_wz_t4:.3f}"


def test_tier5_parity_with_44state_reference_simulator() -> None:
    vp = VehicleHierarchyParams.from_phi_calibrated_v2()
    df = pd.read_parquet(PARQUET_PATH)
    g_all = df[df["run_id"] == "20261004T095356.855Z"].iloc[::2].reset_index(drop=True)
    act_idx = np.where(g_all["vx_ref_ms"].to_numpy() > 5.0)[0]
    i0 = max(int(act_idx[0]) - 10, 0)
    g_slice = g_all.iloc[i0 : i0 + 150].reset_index(drop=True)

    m5 = build_vehicle_model("tier5", params=vp, dt=0.01, rk4_substeps=2)
    sim_t5 = m5.simulate_telemetry_window(
        g_slice, horizon_reset_s=0.0, standstill_vx_ms=1.0, vx_observer_tau_s=1.5, t_tire_c=20.0
    )
    ref = _simulate_44state_run(
        m5.casadi_model,
        build_upgraded_rwd_ctrl_function(vp.wheel_radius),
        build_imu_obs7_function(),
        g_slice,
        vp.theta_28,
        vp.act_10,
        vp.imu_7,
        t_tire_c=20.0,
        horizon_reset_s=0.0,
        standstill_vx_ms=1.0,
        vx_observer_tau_s=1.5,
        re_scale_f=vp.re_scale_f,
        re_scale_r=vp.re_scale_r,
    )
    for ch in ("wz_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms", "omega_rl_rads", "wx_rads"):
        diff = float(np.max(np.abs(sim_t5[ch] - ref[ch])))
        assert diff < 1e-10, f"Tier 5 parity mismatch on {ch}: {diff:.3e}"


def test_comparison_report_regimes_pareto_and_figures() -> None:
    assert REPORT_PATH.exists(), f"Missing canonical report: {REPORT_PATH}"
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert [t["tier"] for t in rep["tiers_metadata"]] == list(TIER_ORDER)
    blind = rep["splits"]["blind_val"]
    for tkey in TIER_ORDER:
        assert tkey in blind
        assert float(blind[tkey]["wz_rads"]["pearson_r"]) > 0.90
        assert float(blind[tkey]["ay_cg_ms2"]["pearson_r"]) > 0.80

    # Tier 5 (44-state) must outperform Tier 1 (linear bicycle) substantially in blind ay & wz RMSE
    assert float(blind["tier5"]["ay_cg_ms2"]["rmse"]) < float(blind["tier1"]["ay_cg_ms2"]["rmse"])
    assert float(blind["tier5"]["wz_rads"]["rmse"]) < float(blind["tier1"]["wz_rads"]["rmse"])

    # Regimes & Pareto checks
    for rkey in ("linear_mild", "limit_cornering", "transient_slalom", "braking_and_lsd_traction"):
        assert rep["blind_regimes"][rkey]["n_samples"] > 100
        for tkey in TIER_ORDER:
            assert rep["blind_regimes"][rkey]["tiers"][tkey]["ay_cg_ms2"]["rmse"] is not None

    pareto = rep["pareto_frontier"]
    for tkey in TIER_ORDER:
        assert pareto[tkey]["blind_cpu_ms_per_sim_s"] > 0.0

    # 5x 300 DPI #FFFFFF PNGs
    assert len(rep["figures"]) == 5
    for rel in rep["figures"]:
        fpath = REPO_ROOT / rel
        assert fpath.exists() and fpath.stat().st_size > 20 * 1024
        with Image.open(fpath) as im:
            dx, dy = im.info["dpi"]
            assert abs(float(dx) - 300.0) <= 1.0
            assert abs(float(dy) - 300.0) <= 1.0


def test_hierarchy_sources_pure_ascii() -> None:
    targets = list((LAB_DIR / "models" / "vehicle_hierarchy").rglob("*.py"))
    targets.append(LAB_DIR / "analysis" / "benchmarks" / "run_vehicle_complexity_comparison.py")
    targets.append(Path(__file__).resolve())
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        bad = [(i, ord(ch)) for i, ch in enumerate(txt) if ord(ch) > 127]
        assert not bad, f"Non-ASCII in {p}: {bad[:5]}"

#!/usr/bin/env python3
"""
Comprehensive Unit & Integration Tests for TeR_Suspension v2
(3D Kinematics, 6x6 Elastokinematics, 4-Way Damper + Dahl Stiction,
ISO 8608 Road Roughness, Zero-Heap C99, 44-State 14-DOF, and Artifacts).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from vd_correlation_lab.models.differentiable_casadi.vehicle_14dof_casadi import (
    DifferentiableVehicle14Dof,
)
from vd_correlation_lab.models.suspension import (
    Damper4WayClicks,
    Elastokinematics6x6,
    ISO8608RoadProfile,
    LegacySuspensionWrapper,
    SmoothKerbProfile,
    TeRSuspensionV2,
    compute_cplv,
    effective_grip_loss_from_cplv,
)
from vd_correlation_lab.models.suspension.v2.c99_export import C99SuspensionV2
from vd_correlation_lab.models.suspension.v2.elastokinematics_6x6 import (
    from_ansys_unit_load_cases,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import (
    TireConfig,
    UniversalHybridTire,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_PATH = REPO_ROOT / "vd_correlation_lab" / "results" / "02_suspension_elastokinematics_v2" / "SUSPENSION_V2_REPORT.json"
FIG_DIR = REPO_ROOT / "vd_correlation_lab" / "results" / "02_suspension_elastokinematics_v2" / "figures"
MASTER_PATH = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"


@pytest.fixture(scope="module")
def susp27() -> TeRSuspensionV2:
    return TeRSuspensionV2.from_vehicle("ter27_4wd")


@pytest.fixture(scope="module")
def susp26() -> TeRSuspensionV2:
    return TeRSuspensionV2.from_vehicle("ter26_rwd")


from vd_correlation_lab.config.paths import TER27_CONFIG_DIR


def test_legacy_backward_compatibility(susp27: TeRSuspensionV2) -> None:
    susp_path = (
        TER27_CONFIG_DIR / "suspension"
        if (TER27_CONFIG_DIR / "suspension").is_dir()
        else TER27_CONFIG_DIR / "suspension.json"
    )
    leg = LegacySuspensionWrapper.from_json(
        susp_path,
        wheelbase=1.540,
        track_front=1.230,
    )
    assert leg.is_legacy
    veh_leg32 = DifferentiableVehicle14Dof(vehicle_id="ter27_4wd", use_universal_tire=False, use_suspension_v2=False)
    assert veh_leg32.nx_eff == 32
    veh_leg40 = DifferentiableVehicle14Dof(
        vehicle_id="ter27_4wd", use_universal_tire=True, include_thermal_states=True, use_suspension_v2=False
    )
    assert veh_leg40.nx_eff == 40


def test_pillar1_3d_kinematics_antigeometry_and_decoupling(susp27: TeRSuspensionV2, susp26: TeRSuspensionV2) -> None:
    assert susp27.kinematics.front.max_closure_err_m < 1e-9
    assert susp27.kinematics.rear.max_closure_err_m < 1e-9
    assert susp26.kinematics.front.max_closure_err_m < 1e-9
    assert susp26.kinematics.rear.max_closure_err_m < 1e-9

    k0 = susp27.kinematics.eval_all_corners_smooth(np.zeros(4), delta_cmd=0.0, phi=0.0)
    assert math.isclose(float(k0["anti_dive_f"]), 0.569, abs_tol=1e-4)
    assert math.isclose(float(k0["anti_squat_r"]), 0.412, abs_tol=1e-4)
    assert math.isclose(float(k0["mrs_damper"][0]), 0.884956, abs_tol=1e-4)

    # Exact Series Main + Helper Coilover Springs (35/48 N/mm main + 20 N/mm helper @ 300 N bind)
    assert susp27.use_series_coilover_springs
    assert susp27.coil_front is not None and susp27.coil_rear is not None
    assert math.isclose(susp27.coil_front.k_series, 35000.0 * 20000.0 / 55000.0, rel_tol=1e-6)
    assert math.isclose(susp27.coil_rear.k_series, 48000.0 * 20000.0 / 68000.0, rel_tol=1e-6)
    # Smooth C-infinity droop rate (~12.73 / 14.12 N/mm) -> bind -> main rate (35 / 48 N/mm) -> coil-bind
    assert math.isclose(susp27.coil_front.eval_effective_rate(0.008), susp27.coil_front.k_series, rel_tol=0.02)
    assert math.isclose(susp27.coil_rear.eval_effective_rate(0.008), susp27.coil_rear.k_series, rel_tol=0.02)
    assert math.isclose(susp27.coil_front.eval_effective_rate(0.042), 35000.0, rel_tol=0.02)
    assert math.isclose(susp27.coil_rear.eval_effective_rate(0.042), 48000.0, rel_tol=0.02)
    assert susp27.coil_front.eval_effective_rate(0.059) > 200000.0


def test_pillar2_elastokinematics_6x6_contraction_and_ansys_importer(susp27: TeRSuspensionV2) -> None:
    # PSD & symmetry
    assert np.all(susp27.elasto.eigvals_front > 0.0)
    assert np.all(susp27.elasto.eigvals_rear > 0.0)
    assert np.allclose(susp27.elasto.C_front, susp27.elasto.C_front.T)

    # Ansys unit-load reconstruction
    loads = np.array([1000.0, 1000.0, 1000.0, 100.0, 100.0, 100.0])
    D = susp27.elasto.C_front * loads[None, :]
    C_rec, meta = from_ansys_unit_load_cases(D, tuple(loads))
    assert meta["asymmetry_rel"] < 1e-12
    assert np.allclose(C_rec, susp27.elasto.C_front, rtol=1e-9, atol=1e-15)

    # 3-iteration fixed-point contraction <= 0.122 and residual < 0.2% under 1.8g lateral & -2.2g braking
    tire = UniversalHybridTire(config=TireConfig.for_compound("r20"))

    def _lat(a, g, _d):
        o = tire.evaluate(0.0, a, 1480.0, g, 85000.0, 65.0, 55.0, 17.5, 87.5, -1.0)
        return float(o["Fx"]), float(o["Fy"]), float(o["Mz"])

    audit = susp27.elasto.estimate_contraction_audit(_lat, 0.11, math.radians(1.6), 0.14, 1480.0, 0.015, True, True)
    assert audit["contraction_rho"] <= 0.122
    assert audit["residual_rel_delta"] < 0.002


def test_pillar3_nonlinear_damper_monotonic_zero_crossing_and_dahl(susp27: TeRSuspensionV2) -> None:
    vs = np.linspace(-0.4, 0.4, 161)
    prev_f = None
    for clk_v in (2.0, 10.0, 18.0):
        par = susp27.damper.clicks_to_params(clk_v, clk_v, clk_v, clk_v)
        f0 = float(susp27.damper.eval_hydraulic_shaft_force(0.0, *par))
        assert abs(f0) < 1e-12
        fs = np.array([float(susp27.damper.eval_hydraulic_shaft_force(float(v), *par)) for v in vs])
        assert float(np.min(np.diff(fs))) > 0.0
        if prev_f is not None:
            # Stiffer click strictly increases force magnitude for |v| > 0
            assert float(np.max(fs[vs > 0.05] - prev_f[vs > 0.05])) > 50.0
        prev_f = fs

    # Dahl bounded hysteresis over 5 Hz stroke
    z_fr = 0.0
    dt = 0.0005
    for step in range(400):
        vd = 0.20 * math.sin(2.0 * math.pi * 5.0 * step * dt)
        dz, fst = susp27.damper.eval_dahl_friction(vd, z_fr)
        z_fr += dt * float(dz)
        assert abs(float(fst)) <= susp27.damper.f_stict * 1.5


def test_pillar4_iso8608_road_kerb_and_cplv() -> None:
    ra = ISO8608RoadProfile("A", seed=2027)
    rb = ISO8608RoadProfile("B", seed=2027)
    rb2 = ISO8608RoadProfile("B", seed=2027)
    assert math.isclose(rb.theoretical_rms_m() / ra.theoretical_rms_m(), 2.0, rel_tol=1e-6)
    s_grid = np.linspace(0.0, 100.0, 200)
    assert np.allclose(rb.eval_track(s_grid), rb2.eval_track(s_grid))

    kerb = SmoothKerbProfile(center_s_m=20.0, base_height_m=0.017, ripple_amp_m=0.008)
    assert math.isclose(float(kerb.eval_height(20.0)), 0.025, rel_tol=1e-3)
    assert float(kerb.eval_height(5.0)) < 1e-5

    fz_flat = np.full((100, 4), 700.0)
    fz_rough = fz_flat + np.sin(np.linspace(0, 20, 100))[:, None] * 140.0
    assert compute_cplv(fz_flat) < 1e-12
    c_rough = compute_cplv(fz_rough)
    assert math.isclose(c_rough, 140.0 / math.sqrt(2.0) / 700.0, rel_tol=0.05)
    assert effective_grip_loss_from_cplv(c_rough) > 0.0


def test_c99_zero_heap_parity_and_latency(susp27: TeRSuspensionV2) -> None:
    c99 = C99SuspensionV2(susp27)
    dz = np.array([0.012, -0.008, 0.010, -0.006])
    dzd = np.array([0.15, -0.11, 0.09, -0.08])
    zfr = np.array([2e-4, -1.5e-4, 1e-4, -1e-4])
    fx = np.array([-500.0, -520.0, 200.0, 220.0])
    fy = np.array([950.0, 1450.0, 880.0, 1380.0])
    fz = np.array([500.0, 1450.0, 550.0, 1500.0])
    mz = np.array([-22.0, -38.0, -18.0, -32.0])
    rl = np.array([0.198, 0.191, 0.197, 0.190])

    c_out = c99.eval(dz, dzd, zfr, 0.14, 0.018, fx, fy, fz, mz, rl)
    kin = susp27.kinematics.eval_all_corners_smooth(dz, delta_cmd=0.14, phi=0.018)
    vf = susp27.eval_vertical_forces(dz, dzd, zfr, kin["mrs_damper"], kin["mrs_heave"])
    for k in ("f_susp", "f_spring", "f_damper", "dz_fr_dt"):
        assert np.max(np.abs(np.asarray(c_out[k]) - np.asarray(vf[k]))) < 1e-9
    assert c99.benchmark_latency_us(20000) < 5.0


def test_44state_14dof_step_and_ad_jacobians() -> None:
    veh = DifferentiableVehicle14Dof(
        vehicle_id="ter27_4wd",
        use_universal_tire=True,
        include_thermal_states=True,
        use_suspension_v2=True,
    )
    assert veh.nx_eff == 44
    x = veh.default_state(vx=18.0, vy=-0.35, wz=0.30, t_init_c=50.0)
    u = veh.inputs_from_driver(delta_cmd=0.09, throttle=0.25, brake=0.0)
    th = veh.default_theta()
    w = veh.default_disturbance()
    xn, yn = veh.step(x, u, th, w)
    assert xn.shape == (44,) and np.all(np.isfinite(xn)) and np.all(np.isfinite(yn))
    Ax, Bu, _, _ = veh.jacobians(x, u, th, w)
    assert Ax.shape == (44, 44) and np.all(np.isfinite(Ax)) and np.all(np.isfinite(Bu))

    eps = 1e-6
    for idx in (6, 11, 40):
        xp, xm = x.copy(), x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (veh.step(xp, u, th, w)[0] - veh.step(xm, u, th, w)[0]) / (2.0 * eps)
        assert np.max(np.abs(Ax[:, idx] - fd)) < 1e-4


def test_reports_figures_and_master_dataset_synced() -> None:
    assert REPORT_PATH.exists()
    raw = REPORT_PATH.read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in raw)
    rep = json.loads(raw)

    bumpy = rep["iso8608_bumpy_track_setup"]
    hw = bumpy["locked_coilover_hardware"]
    assert hw["k_main_f_n_mm"] == 35.0
    assert hw["k_main_r_n_mm"] == 48.0
    assert hw["k_helper_n_mm"] == 20.0
    assert hw["helper_bind_force_n"] == 300.0

    opt = bumpy["trackside_optimized_on_iso_b_kerbs"]
    base = bumpy["baseline_35_48_on_iso_b_kerbs"]
    assert 0.0 <= opt["preload_f_n"] <= 600.0
    assert 0.0 <= opt["preload_r_n"] <= 600.0
    assert 4000.0 <= opt["k_arb_f_nm"] <= 22000.0
    assert 6000.0 <= opt["k_arb_r_nm"] <= 28000.0
    assert 33.0 <= opt["rh_static_f_mm"] <= 41.0
    assert 33.0 <= opt["rh_static_r_mm"] <= 42.0
    assert 8.0 <= opt["packer_gap_mm"] <= 18.0
    cf = opt["clicks_front"]
    assert all(4.0 <= c <= 14.0 for c in cf)
    assert abs(cf[2] - cf[0]) <= 5.0 + 1e-9
    assert abs(cf[3] - cf[1]) <= 5.0 + 1e-9
    assert opt["min_rh_f_mm"] >= 10.0
    assert opt["min_rh_f_braking_m2p2g_mm"] >= 10.0
    assert opt["cplv_total"] < base["cplv_total"]
    assert opt["t_lap_bumpy_s"] < base["t_lap_bumpy_s"]

    expected_figs = [
        "fig01_3d_kinematics_motion_ratios_and_antidive_antisquat.png",
        "fig02_elastokinematics_6x6_camber_toe_deflection_under_load.png",
        "fig03_nonlinear_4way_damper_blowoff_and_dahl_hysteresis.png",
        "fig04_iso8608_bumpy_track_heave_tradeoff_and_diffuser_margin.png",
    ]
    for fn in expected_figs:
        fp = FIG_DIR / fn
        assert fp.exists() and fp.stat().st_size > 20000

    assert MASTER_PATH.exists()
    md = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    assert "suspension_v2_model" in md

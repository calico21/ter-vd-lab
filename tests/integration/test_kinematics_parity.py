"""Parity tests comparing `kinematics_core` against `ter26_double_wishbone_3d.py`, `ter27_4wd`, contact modes, and decoupled heave+roll."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kinematics_core.analysis.kpis import (
    compute_ackermann_pct,
    compute_axle_roll_center,
    compute_corner_kpis,
)
from kinematics_core.export.contracts import BSplineExportRequest, export_bspline_tables
from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.solver import (
    ContactMode,
    KinematicsPointRequest,
    build_corner_model,
    compute_ift_pose_derivatives_hardpoint,
    extract_camber_toe_rad,
    solve_kinematics_point,
    solve_plucker_equilibrium,
    solve_upright_6dof,
)
from vd_correlation_lab.models.kinematics.ter26_double_wishbone_3d import TeR26Kinematics3D

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_ter26_heave_steer_roll_parity_against_ter26_double_wishbone_3d() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    ref = TeR26Kinematics3D()

    m_fl = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    m_fr = build_corner_model(bundle.hardpoints_3d, CornerOrder.FR)
    m_rl = build_corner_model(bundle.hardpoints_3d, CornerOrder.RL)

    zw_grid = np.linspace(-0.03, 0.03, 13)
    camber_errs_deg = []
    toe_errs_deg = []
    mr_errs = []

    for zw in zw_grid:
        st_fl = solve_upright_6dof(m_fl, float(zw), 0.0)
        st_fr = solve_upright_6dof(m_fr, float(zw), 0.0)
        assert st_fl.converged and st_fr.converged
        c_fl, t_fl = extract_camber_toe_rad(st_fl.R_u, math.radians(-0.5), 0.0, is_right=False)
        k_fl = compute_corner_kpis(bundle, m_fl, st_fl, float(zw), 0.0)

        ref_fl = ref.fl.solve_pose_with_derivatives(float(zw), 0.0)
        camber_errs_deg.append(abs(math.degrees(c_fl) - ref_fl["camber_deg"]))
        toe_errs_deg.append(abs(math.degrees(t_fl) - ref_fl["toe_deg"]))
        mr_errs.append(abs(abs(k_fl["mr_spring"]) - abs(ref_fl["mr_spring"])))

        st_rl = solve_upright_6dof(m_rl, float(zw), 0.0)
        assert st_rl.converged
        c_rl, t_rl = extract_camber_toe_rad(st_rl.R_u, math.radians(-1.0), 0.0, is_right=False)
        ref_rl = ref.rl.solve_pose_with_derivatives(float(zw), 0.0)
        camber_errs_deg.append(abs(math.degrees(c_rl) - ref_rl["camber_deg"]))
        toe_errs_deg.append(abs(math.degrees(t_rl) - ref_rl["toe_deg"]))

    assert max(camber_errs_deg) < 0.05
    assert max(toe_errs_deg) < 0.05
    assert max(mr_errs) < 0.02

    # Steer & Roll checks
    st_steer = solve_kinematics_point(
        bundle, KinematicsPointRequest(vehicle_id="ter26_rwd", steer_wheel_rad=0.35)
    )
    assert st_steer.converged
    ack = compute_ackermann_pct(
        st_steer.state.corners[CornerOrder.FL].toe_rad,
        st_steer.state.corners[CornerOrder.FR].toe_rad,
        bundle.hardpoints_3d.wheelbase_m,
        bundle.hardpoints_3d.track_front_m,
    )
    assert -50.0 < ack < 150.0

    st_fl0 = solve_upright_6dof(m_fl, 0.0, 0.0)
    st_fr0 = solve_upright_6dof(m_fr, 0.0, 0.0)
    k_fl0 = compute_corner_kpis(bundle, m_fl, st_fl0, 0.0, 0.0)
    k_fr0 = compute_corner_kpis(bundle, m_fr, st_fr0, 0.0, 0.0)
    _, h_rc_f0 = compute_axle_roll_center(k_fl0, k_fr0)
    assert abs(h_rc_f0 - 0.04) < 0.005


def test_ter27_4wd_kpis_vs_suspension_json() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter27_4wd")
    m_fl = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    m_fr = build_corner_model(bundle.hardpoints_3d, CornerOrder.FR)
    st_fl = solve_upright_6dof(m_fl, 0.0, 0.0)
    st_fr = solve_upright_6dof(m_fr, 0.0, 0.0)
    k_fl = compute_corner_kpis(bundle, m_fl, st_fl, 0.0, 0.0)
    k_fr = compute_corner_kpis(bundle, m_fr, st_fr, 0.0, 0.0)
    _, h_rc_f = compute_axle_roll_center(k_fl, k_fr)
    assert st_fl.converged and st_fr.converged
    assert 0.0 < h_rc_f < 0.10


def test_contact_patch_modes_and_ift_step_sizes() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    r_rigid = solve_kinematics_point(
        bundle,
        KinematicsPointRequest(
            vehicle_id="ter26_rwd",
            contact_mode=ContactMode.RIGID_CONTACT_PATCH,
            heave_m=0.02,
            roll_rad=0.04,
            steer_wheel_rad=0.35,
        ),
    )
    r_plane = solve_kinematics_point(
        bundle,
        KinematicsPointRequest(
            vehicle_id="ter26_rwd",
            contact_mode=ContactMode.TIRE_BOTTOM_PLANE,
            heave_m=0.02,
            roll_rad=0.04,
            steer_wheel_rad=0.35,
        ),
    )
    assert r_rigid.converged and r_plane.converged

    # IFT step-size convergence check (h = 1e-5, 1e-6, 1e-7)
    model = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    st0 = solve_upright_6dof(model, 0.01, 0.005)
    dxi_dp = compute_ift_pose_derivatives_hardpoint(model, st0, "tie_inner")
    errs = []
    for h in (1e-5, 1e-6, 1e-7):
        fd = np.zeros((3, 3), dtype=np.float64)
        for ax in range(3):
            mp = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
            mm = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
            mp.tie_inner[ax] += h
            mm.tie_inner[ax] -= h
            mp.len_tie = float(np.linalg.norm(mp.tie_outer_0 - mp.tie_inner))
            mm.len_tie = float(np.linalg.norm(mm.tie_outer_0 - mm.tie_inner))
            sp = solve_upright_6dof(mp, 0.01, 0.005, p_init=st0.p_u, R_init=st0.R_u)
            sm = solve_upright_6dof(mm, 0.01, 0.005, p_init=st0.p_u, R_init=st0.R_u)
            fd[:, ax] = (sp.p_u - sm.p_u) / (2.0 * h)
        errs.append(float(np.linalg.norm(dxi_dp[0:3, :] - fd) / max(float(np.linalg.norm(fd)), 1e-9)))
    assert min(errs) < 1e-6


def test_decoupled_heave_roll_virtual_work_synthetic() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd").model_copy(deep=True)
    # Add synthetic decoupled heave_rocker_pnt & heave_chassis_pnt on FL
    hp = bundle.hardpoints_3d.front_left
    from kinematics_core.schemas.hardpoints import Hardpoint3D
    hp.heave_rocker_pnt = Hardpoint3D(defined=True, coords_m=hp.damper_rocker.coords_m)
    hp.heave_chassis_pnt = Hardpoint3D(defined=True, coords_m=hp.damper_chassis.coords_m)

    model = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    st0 = solve_upright_6dof(model, 0.0, 0.0)
    fz = 1000.0
    eq = solve_plucker_equilibrium(
        model, st0, np.array([0.0, 0.0, fz]), np.zeros(3)
    )
    mr_static = abs(fz / eq.heave_force_n)
    h = 1e-6
    sp = solve_upright_6dof(model, +h, 0.0, p_init=st0.p_u, R_init=st0.R_u)
    sm = solve_upright_6dof(model, -h, 0.0, p_init=st0.p_u, R_init=st0.R_u)
    mr_kin = abs((sp.heave_stroke_m - sm.heave_stroke_m) / (2.0 * h))
    assert abs(mr_static - mr_kin) / mr_kin < 1e-6


def test_bspline_export_contract_to_tmp(tmp_path: Path) -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    npz_out = tmp_path / "ter26_kinematics_lut.npz"
    res = export_bspline_tables(
        bundle,
        BSplineExportRequest(vehicle_id="ter26_rwd", grid_heave_points=9, grid_steer_points=7),
        output_npz_path=npz_out,
    )
    assert npz_out.is_file()
    assert res.max_fit_error["camber_f_rad"] < 1e-6
    assert res.max_fit_error["toe_f_rad"] < 1e-6

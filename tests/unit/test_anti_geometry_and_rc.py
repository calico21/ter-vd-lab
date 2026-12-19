"""Exact analytical tests for ISO 8855 anti-geometry (virtual work) and Y-Z Roll Center."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from kinematics_core.analysis.kpis import compute_axle_roll_center, compute_corner_kpis
from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.schemas.hardpoints import AxleHardpoints3D, Hardpoint3D
from kinematics_core.solver.contracts import KinematicsPointRequest, solve_kinematics_point
from kinematics_core.solver.upright_6dof import build_corner_model, solve_upright_6dof

REPO_ROOT = Path(__file__).resolve().parents[2]
TER26_DIR = REPO_ROOT / "vehicles" / "ter26_rwd"


def _hp(x: float, y: float, z: float, source: str = "synthetic") -> Hardpoint3D:
    return Hardpoint3D(defined=True, coords_m=(x, y, z), source=source)


def _line_intersection_2d(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
) -> Tuple[float, float]:
    """Direct intersection of 2D lines (p1->p2) and (p3->p4)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    assert abs(denom) > 1e-12, "Parallel lines"
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return px, py


def _build_side_view_svic_bundle(
    is_front: bool,
    svic_dx: float,
    svic_z: float,
    in_wheel_drive: bool = False,
    outboard_brakes: bool = True,
    drive_split_front: float = 0.0,
    brake_bias_front: float = 0.65,
    wheel_radius: float = 0.25,
    y_wc: float = 0.60,
):
    """Build a synthetic double-wishbone corner whose side-view instant center is exact.

    When both wishbones lie in parallel planes passing through the line (x_ic, z_ic)
    parallel to Y, pure side-view rotation around the Y axis through (x_ic, z_ic) is exact
    at z_w = 0:
      - Contact patch (0, y_wc, 0) has vx_cp / vz_cp = +(z_ic - 0) / (0 - x_ic) = -z_ic / x_ic
      - Wheel center (0, y_wc, R_w) has vx_wc / vz_wc = (z_ic - R_w) / (0 - x_ic)
    """
    bundle = load_vehicle_ssot(TER26_DIR).model_copy(deep=True)
    bundle.brakes.brake_bias_front = brake_bias_front  # type: ignore[attr-defined]
    bundle.brakes.outboard_brakes_front = outboard_brakes  # type: ignore[attr-defined]
    bundle.brakes.outboard_brakes_rear = outboard_brakes  # type: ignore[attr-defined]
    bundle.powertrain.front_torque_split = drive_split_front  # type: ignore[attr-defined]
    bundle.powertrain.front_drive_torque_ratio = drive_split_front  # type: ignore[attr-defined]
    bundle.powertrain.in_wheel_drive_front = in_wheel_drive  # type: ignore[attr-defined]
    bundle.powertrain.in_wheel_drive_rear = in_wheel_drive  # type: ignore[attr-defined]

    # Wishbone planes pass through SVIC = (svic_dx, *, svic_z) and the ball joints at x = 0.
    # Use constant wishbone length in Y so camber/scrub don't contaminate the side-view pivot.
    y_in = 0.25
    y_bj = 0.55
    x_ic, z_ic = svic_dx, svic_z

    z_lbj = 0.14
    z_ubj = 0.36
    # Slope dz/dx from ball joint (0, z_bj) to SVIC (x_ic, z_ic)
    m_l = (z_ic - z_lbj) / (x_ic - 0.0)
    m_u = (z_ic - z_ubj) / (x_ic - 0.0)

    # Place inner pivots along lines through (0, z_bj) with slope m in X-Z, offset symmetrically in X
    dx_piv = 0.18
    axle = AxleHardpoints3D(
        defined=True,
        wheel_center=_hp(0.0, y_wc, wheel_radius),
        contact_patch=_hp(0.0, y_wc, 0.0),
        lbj=_hp(0.0, y_bj, z_lbj),
        ubj=_hp(0.0, y_bj, z_ubj),
        lca_front=_hp(+dx_piv, y_in, z_lbj + m_l * dx_piv),
        lca_rear=_hp(-dx_piv, y_in, z_lbj - m_l * dx_piv),
        uca_front=_hp(+dx_piv, y_in, z_ubj + m_u * dx_piv),
        uca_rear=_hp(-dx_piv, y_in, z_ubj - m_u * dx_piv),
        # Tie rod with real steering arm (x = +0.10) pointing toward SVIC in X-Z so omega_z == 0
        tie_inner=_hp(0.10 + dx_piv, y_in, 0.25 + ((z_ic - 0.25) / (x_ic - 0.10)) * dx_piv),
        tie_outer=_hp(0.10, y_bj, 0.25),
    )

    if is_front:
        bundle.hardpoints_3d.front_left = axle
        corner = CornerOrder.FL
    else:
        bundle.hardpoints_3d.rear_left = axle
        corner = CornerOrder.RL

    return bundle, corner


def test_front_anti_dive_exact_svic():
    """Front SVIC at (-1.0, +0.20) wrt CP -> anti_dive = 100 * brake_bias_f * (wb / h_cg) * 0.20."""
    brake_bias_f = 0.70
    drive_split_f = 0.35
    bundle, corner = _build_side_view_svic_bundle(
        is_front=True,
        svic_dx=-1.0,
        svic_z=0.20,
        in_wheel_drive=True,
        outboard_brakes=True,
        drive_split_front=drive_split_f,
        brake_bias_front=brake_bias_f,
    )
    model = build_corner_model(bundle.hardpoints_3d, corner)
    state = solve_upright_6dof(model, 0.0, 0.0)
    assert state.converged
    kpi = compute_corner_kpis(bundle, model, state, 0.0, 0.0)

    wb = float(bundle.hardpoints_3d.wheelbase_m)
    h_cg = float(bundle.vehicle.cg_height)
    expected_ad = 100.0 * brake_bias_f * (wb / h_cg) * 0.20
    expected_al_f = 100.0 * drive_split_f * (wb / h_cg) * 0.20

    assert math.isclose(kpi["anti_dive_pct"], expected_ad, abs_tol=1e-4)
    assert math.isclose(kpi["anti_lift_pct"], expected_al_f, abs_tol=1e-4)

    # Verify svsa_front in contracts.py points directly toward (-1.0, y, +0.20) from contact_patch
    res = solve_kinematics_point(bundle, KinematicsPointRequest(vehicle_id=bundle.manifest.vehicle_id))
    svsa_fl = res.state.auxiliary_geometry["svsa_front"]["FL"]
    cp_fl = res.state.corners[CornerOrder.FL].contact_patch_m
    slope_overlay = (svsa_fl[2] - cp_fl[2]) / (cp_fl[0] - svsa_fl[0])
    assert res.state.auxiliary_geometry["svsa_front"]["ref_point"] == "contact_patch"
    assert math.isclose(slope_overlay, 0.20, abs_tol=1e-4)


def test_rear_anti_squat_inwheel_vs_inboard_and_anti_lift():
    """Rear SVIC at (+1.0, +0.20) wrt CP: compare in-wheel (v_cp) vs inboard (v_wc) and anti-lift."""
    brake_bias_f = 0.65
    drive_split_f = 0.30
    wheel_radius = 0.25

    b_inwheel, corner = _build_side_view_svic_bundle(
        is_front=False,
        svic_dx=+1.0,
        svic_z=0.20,
        in_wheel_drive=True,
        outboard_brakes=True,
        drive_split_front=drive_split_f,
        brake_bias_front=brake_bias_f,
        wheel_radius=wheel_radius,
    )
    m_iw = build_corner_model(b_inwheel.hardpoints_3d, corner)
    st_iw = solve_upright_6dof(m_iw, 0.0, 0.0)
    kpi_iw = compute_corner_kpis(b_inwheel, m_iw, st_iw, 0.0, 0.0)

    wb = float(b_inwheel.hardpoints_3d.wheelbase_m)
    h_cg = float(b_inwheel.vehicle.cg_height)

    expected_as_iw = 100.0 * (1.0 - drive_split_f) * (wb / h_cg) * 0.20
    expected_al_r = 100.0 * (1.0 - brake_bias_f) * (wb / h_cg) * 0.20

    assert kpi_iw["anti_squat_pct"] > 0.0
    assert kpi_iw["anti_lift_pct"] > 0.0
    assert math.isclose(kpi_iw["anti_squat_pct"], expected_as_iw, abs_tol=1e-4)
    assert math.isclose(kpi_iw["anti_lift_pct"], expected_al_r, abs_tol=1e-4)

    # Inboard diff (halfshafts): reference is wheel_center (z = 0.25 > svic_z = 0.20)
    # tan_sv_wc = -(vx_wc / vz_wc) = (z_ic - R_w) / x_ic = (0.20 - 0.25) / 1.0 = -0.05
    b_inboard, corner = _build_side_view_svic_bundle(
        is_front=False,
        svic_dx=+1.0,
        svic_z=0.20,
        in_wheel_drive=False,
        outboard_brakes=True,
        drive_split_front=drive_split_f,
        brake_bias_front=brake_bias_f,
        wheel_radius=wheel_radius,
    )
    m_ib = build_corner_model(b_inboard.hardpoints_3d, corner)
    st_ib = solve_upright_6dof(m_ib, 0.0, 0.0)
    kpi_ib = compute_corner_kpis(b_inboard, m_ib, st_ib, 0.0, 0.0)

    expected_as_ib = 100.0 * (1.0 - drive_split_f) * (wb / h_cg) * (0.20 - wheel_radius)
    assert math.isclose(kpi_ib["anti_squat_pct"], expected_as_ib, abs_tol=1e-4)
    # Outboard rear brakes still use v_cp -> identical positive anti-lift
    assert math.isclose(kpi_ib["anti_lift_pct"], expected_al_r, abs_tol=1e-4)


def test_symmetric_double_wishbone_roll_center_yz():
    """Verify compute_axle_roll_center matches direct Y-Z wishbone line intersection (< 1e-4 m)."""
    bundle = load_vehicle_ssot(TER26_DIR).model_copy(deep=True)
    y_wc = 0.60
    lca_in = (0.20, 0.14)
    lca_out = (0.55, 0.12)
    uca_in = (0.22, 0.30)
    uca_out = (0.53, 0.34)
    tie_in = (0.21, 0.22)
    tie_out = (0.54, 0.23)

    # Pure planar Y-Z double wishbone (symmetric in X around 0)
    fl = AxleHardpoints3D(
        defined=True,
        wheel_center=_hp(0.0, y_wc, 0.22),
        contact_patch=_hp(0.0, y_wc, 0.0),
        lbj=_hp(0.0, lca_out[0], lca_out[1]),
        ubj=_hp(0.0, uca_out[0], uca_out[1]),
        lca_front=_hp(+0.18, lca_in[0], lca_in[1]),
        lca_rear=_hp(-0.18, lca_in[0], lca_in[1]),
        uca_front=_hp(+0.18, uca_in[0], uca_in[1]),
        uca_rear=_hp(-0.18, uca_in[0], uca_in[1]),
        tie_inner=_hp(0.10, tie_in[0], tie_in[1]),
        tie_outer=_hp(0.10, tie_out[0], tie_out[1]),
    )
    bundle.hardpoints_3d.front_left = fl

    m_fl = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    m_fr = build_corner_model(bundle.hardpoints_3d, CornerOrder.FR)
    st_fl = solve_upright_6dof(m_fl, 0.0, 0.0)
    st_fr = solve_upright_6dof(m_fr, 0.0, 0.0)
    assert st_fl.converged and st_fr.converged

    k_fl = compute_corner_kpis(bundle, m_fl, st_fl, 0.0, 0.0)
    k_fr = compute_corner_kpis(bundle, m_fr, st_fr, 0.0, 0.0)
    y_rc, z_rc = compute_axle_roll_center(k_fl, k_fr)

    # Analytical Y-Z Instant Center from wishbone extensions
    ic_l = _line_intersection_2d(lca_in, lca_out, uca_in, uca_out)
    # Intersect line (CP_L -> IC_L) with centerline y = 0
    _, z_rc_exact = _line_intersection_2d((y_wc, 0.0), ic_l, (0.0, -1.0), (0.0, 1.0))

    assert math.isclose(y_rc, 0.0, abs_tol=1e-4)
    assert math.isclose(z_rc, z_rc_exact, abs_tol=1e-4)


def test_ter27_inwheel_vs_ter26_inboard_and_svic_real():
    """ter27_4wd (in-wheel motors -> v_cp) has positive anti-squat/anti-lift; ter26_rwd uses v_wc."""
    b27 = load_vehicle_ssot(REPO_ROOT / "vehicles" / "ter27_4wd")
    r27 = solve_kinematics_point(b27, KinematicsPointRequest(vehicle_id="ter27_4wd"))
    aux27 = r27.state.auxiliary_geometry

    assert aux27["svsa_front"]["drv_ref_point"] == "contact_patch"
    assert aux27["svsa_rear"]["drv_ref_point"] == "contact_patch"
    assert aux27["anti_squat_rear_pct"] > 0.0
    assert math.isclose(aux27["anti_squat_rear_pct"], 39.8387, abs_tol=0.1)
    assert aux27["anti_lift_front_pct"] > 0.0
    assert math.isclose(aux27["anti_lift_front_pct"], 25.7963, abs_tol=0.1)
    assert aux27["svsa_front"]["svic_real_m"] is not None
    assert aux27["svsa_rear"]["svic_real_m"] is not None

    b26 = load_vehicle_ssot(TER26_DIR)
    r26 = solve_kinematics_point(b26, KinematicsPointRequest(vehicle_id="ter26_rwd"))
    aux26 = r26.state.auxiliary_geometry

    assert aux26["svsa_front"]["drv_ref_point"] == "wheel_center"
    assert aux26["svsa_rear"]["drv_ref_point"] == "wheel_center"
    assert math.isclose(aux26["anti_squat_rear_pct"], -53.3354, abs_tol=0.1)
    assert aux26["svsa_front"]["svic_real_m"] is not None
    assert aux26["svsa_rear"]["svic_real_m"] is not None


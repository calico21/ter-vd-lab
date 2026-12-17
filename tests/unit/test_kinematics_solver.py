"""Physical and mathematical invariant tests for `kinematics_core.solver`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.solver import (
    KinematicsModelLevel,
    KinematicsPointRequest,
    build_corner_model,
    compute_ift_pose_derivatives_hardpoint,
    solve_kinematics_point,
    solve_link_forces,
    solve_plucker_equilibrium,
    solve_upright_6dof,
)

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


@pytest.mark.parametrize("vehicle_id", ["ter26_rwd", "ter27_4wd"])
@pytest.mark.parametrize("heave_m", [-0.025, 0.0, 0.025])
@pytest.mark.parametrize("roll_rad", [-0.02, 0.0, 0.02])
def test_6dof_closure_residual_under_1e11(
    vehicle_id: str, heave_m: float, roll_rad: float
) -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / vehicle_id)
    res = solve_kinematics_point(
        bundle,
        KinematicsPointRequest(
            vehicle_id=vehicle_id,
            heave_m=heave_m,
            roll_rad=roll_rad,
            steer_wheel_rad=0.2,
        ),
    )
    assert res.converged is True
    assert res.max_residual_m < 1e-11


@pytest.mark.parametrize("vehicle_id", ["ter26_rwd", "ter27_4wd"])
def test_left_right_mirror_symmetry(vehicle_id: str) -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / vehicle_id)
    res = solve_kinematics_point(
        bundle,
        KinematicsPointRequest(vehicle_id=vehicle_id, heave_m=0.015),
    )
    fl = res.state.corners[CornerOrder.FL]
    fr = res.state.corners[CornerOrder.FR]
    rl = res.state.corners[CornerOrder.RL]
    rr = res.state.corners[CornerOrder.RR]

    assert abs(fl.camber_rad - fr.camber_rad) < 1e-9
    assert abs(fl.toe_rad - fr.toe_rad) < 1e-9
    assert abs(rl.camber_rad - rr.camber_rad) < 1e-9
    assert abs(rl.toe_rad - rr.toe_rad) < 1e-9
    assert abs(fl.wheel_center_m[1] + fr.wheel_center_m[1]) < 1e-9
    assert abs(fl.wheel_center_m[2] - fr.wheel_center_m[2]) < 1e-9


@pytest.mark.parametrize("vehicle_id", ["ter26_rwd", "ter27_4wd"])
@pytest.mark.parametrize("corner", [CornerOrder.FL, CornerOrder.RL])
def test_plucker_equilibrium_and_virtual_work(vehicle_id: str, corner: CornerOrder) -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / vehicle_id)
    model = build_corner_model(bundle.hardpoints_3d, corner)
    st0 = solve_upright_6dof(model, 0.0, 0.0)
    assert st0.converged

    # 1. Plucker static equilibrium with general 3D load
    fz = 1000.0
    eq = solve_plucker_equilibrium(
        model,
        st0,
        np.array([150.0, 800.0, fz], dtype=np.float64),
        np.array([12.0, -25.0, 18.0], dtype=np.float64),
    )
    assert eq.equilibrium_residual < 1e-9
    assert math.isfinite(eq.condition_number_kappa)
    assert eq.condition_number_kappa < 1e6

    # 2. Virtual work key test: F_z / F_spring == ds_spring / dz_w (pure vertical load)
    eq_z = solve_plucker_equilibrium(
        model,
        st0,
        np.array([0.0, 0.0, fz], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )
    assert eq_z.equilibrium_residual < 1e-9
    mr_static = abs(fz / eq_z.spring_force_n)

    h = 1e-6
    st_p = solve_upright_6dof(model, +h, 0.0, p_init=st0.p_u, R_init=st0.R_u)
    st_m = solve_upright_6dof(model, -h, 0.0, p_init=st0.p_u, R_init=st0.R_u)
    assert st_p.spring_stroke_m is not None and st_m.spring_stroke_m is not None
    mr_kin = abs((st_p.spring_stroke_m - st_m.spring_stroke_m) / (2.0 * h))

    rel_err = abs(mr_static - mr_kin) / max(mr_kin, 1e-9)
    assert rel_err < 1e-6, f"{vehicle_id} {corner.value}: MR static={mr_static:.8f} vs kin={mr_kin:.8f}"


@pytest.mark.parametrize("vehicle_id", ["ter26_rwd", "ter27_4wd"])
def test_ift_hardpoint_derivatives_match_finite_diff(vehicle_id: str) -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / vehicle_id)
    model = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    st0 = solve_upright_6dof(model, 0.01, 0.005)
    assert st0.converged

    dxi_dp = compute_ift_pose_derivatives_hardpoint(model, st0, "tie_inner")
    h = 1e-6
    fd = np.zeros((3, 3), dtype=np.float64)
    for axis in range(3):
        m_p = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
        m_m = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
        m_p.tie_inner[axis] += h
        m_m.tie_inner[axis] -= h
        m_p.len_tie = float(np.linalg.norm(m_p.tie_outer_0 - m_p.tie_inner))
        m_m.len_tie = float(np.linalg.norm(m_m.tie_outer_0 - m_m.tie_inner))
        st_p = solve_upright_6dof(m_p, 0.01, 0.005, p_init=st0.p_u, R_init=st0.R_u)
        st_m = solve_upright_6dof(m_m, 0.01, 0.005, p_init=st0.p_u, R_init=st0.R_u)
        fd[:, axis] = (st_p.p_u - st_m.p_u) / (2.0 * h)

    rel_err = np.linalg.norm(dxi_dp[0:3, :] - fd) / max(float(np.linalg.norm(fd)), 1e-9)
    assert rel_err < 1e-5


def test_elastokinematic_rejects_rigid_only_and_coupled_returns_501_contract() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    with pytest.raises(ValueError, match="rigid_only"):
        solve_kinematics_point(
            bundle,
            KinematicsPointRequest(
                vehicle_id="ter26_rwd",
                model_level=KinematicsModelLevel.ELASTOKINEMATIC,
            ),
        )
    with pytest.raises(NotImplementedError):
        solve_link_forces(
            bundle,
            KinematicsPointRequest(
                vehicle_id="ter26_rwd",
                model_level=KinematicsModelLevel.COUPLED_DYNAMIC,
            ),
        )

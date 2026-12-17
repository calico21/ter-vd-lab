"""Unit tests for `kinematics_core.optimizer.target_solver`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.optimizer.constraints_eval import evaluate_condition
from kinematics_core.optimizer.target_solver import solve_targets
from kinematics_core.schemas.targets import (
    ConditionSpec,
    FreeVariableSpec,
    ReferenceGeometry,
    ReferenceGeometryType,
    TargetSolveRequest,
)
from kinematics_core.solver import KinematicsPointRequest, solve_kinematics_point

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_plane_plus_anti_dive_kpi_and_6dof_closure() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    uca_f0 = bundle.hardpoints_3d.front_left.uca_front.coords_m
    plane_ref = ReferenceGeometry(
        id="bulkhead_plane",
        type=ReferenceGeometryType.PLANE,
        definition={"point": list(uca_f0), "normal": [0.1, 1.0, 0.0]},
    )

    res = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(corner="front_axle", hardpoint="uca_front", axes=["x", "y", "z"]),
                FreeVariableSpec(corner="front_axle", hardpoint="uca_rear", axes=["x", "y", "z"]),
            ],
            conditions=[
                ConditionSpec(id="ad", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=45.0),
                ConditionSpec(id="pl_f", kind="geometry", metric="on_plane", corner="FL", hardpoints_involved=["uca_front"], operator="==", target=0.0, reference_id="bulkhead_plane"),
                ConditionSpec(id="pl_r", kind="geometry", metric="on_plane", corner="FL", hardpoints_involved=["uca_rear"], operator="==", target=0.0, reference_id="bulkhead_plane"),
            ],
            reference_geometries=[plane_ref],
        ),
    )
    assert res.feasible is True
    assert res.converged is True
    c_ad = next(c for c in res.condition_results if c.id == "ad")
    c_plf = next(c for c in res.condition_results if c.id == "pl_f")
    c_plr = next(c for c in res.condition_results if c.id == "pl_r")
    assert abs(c_ad.residual) < 1e-4
    assert abs(c_plf.residual) < 1e-9
    assert abs(c_plr.residual) < 1e-9

    # Check L<->R symmetry & 6-DOF closure < 1e-11 m with solved hardpoints
    hp_new = bundle.hardpoints_3d.model_copy(deep=True)
    hp_new.front_left.uca_front.coords_m = res.solved_hardpoints_m["front_left.uca_front"]
    hp_new.front_left.uca_rear.coords_m = res.solved_hardpoints_m["front_left.uca_rear"]
    pt = solve_kinematics_point(
        bundle,
        KinematicsPointRequest(vehicle_id="ter26_rwd", hardpoints_override=hp_new, heave_m=0.015),
    )
    assert pt.converged is True
    assert pt.max_residual_m < 1e-11
    assert abs(pt.state.corners[CornerOrder.FL].camber_rad - pt.state.corners[CornerOrder.FR].camber_rad) < 1e-9


def test_coplanar_four_points() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    res = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(corner="front_axle", hardpoint="uca_front", axes=["z"]),
            ],
            conditions=[
                ConditionSpec(
                    id="cop",
                    kind="geometry",
                    metric="coplanar",
                    corner="FL",
                    hardpoints_involved=["uca_front", "uca_rear", "lca_front", "lca_rear"],
                    operator="==",
                    target=0.0,
                )
            ],
        ),
    )
    assert res.feasible is True
    assert abs(res.condition_results[0].actual) < 1e-9


def test_multi_objective_simultaneous_kpis() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    res = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(corner="front_axle", hardpoint="uca_front", axes=["x", "z"]),
                FreeVariableSpec(corner="front_axle", hardpoint="uca_rear", axes=["x", "z"]),
                FreeVariableSpec(corner="front_axle", hardpoint="lca_front", axes=["z"]),
                FreeVariableSpec(corner="front_axle", hardpoint="tie_inner", axes=["z"]),
            ],
            conditions=[
                ConditionSpec(id="ad", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=44.0),
                ConditionSpec(id="rc", kind="kpi", metric="h_rc_m", corner="FL", operator="==", target=0.042),
                ConditionSpec(id="bs", kind="kpi", metric="bump_steer_deg_per_m", corner="FL", operator="==", target=0.0),
            ],
        ),
    )
    assert res.feasible is True
    for cr in res.condition_results:
        assert cr.passed is True


def test_controlled_infeasibility_returns_slacks_and_diagnosis() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    res = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(
                    corner="front_axle",
                    hardpoint="uca_front",
                    axes=["z"],
                    bounds_mm={"z": (-2.0, 2.0)},
                )
            ],
            conditions=[
                ConditionSpec(id="impossible_ad", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=95.0),
            ],
        ),
    )
    assert res.feasible is False
    assert res.condition_results[0].slack > 1.0
    assert len(res.conflict_diagnosis) >= 1
    assert "impossible_ad" in res.conflict_diagnosis[0]


def test_on_cylinder_and_on_line() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    wc = bundle.hardpoints_3d.front_left.wheel_center.coords_m
    tie_in = bundle.hardpoints_3d.front_left.tie_inner.coords_m
    rim_cyl = ReferenceGeometry(
        id="rim_10in",
        type=ReferenceGeometryType.CYLINDER,
        definition={"axis_origin": list(wc), "axis_dir": [0.0, 1.0, 0.0], "radius_m": 0.11},
    )
    shim_line = ReferenceGeometry(
        id="shim_axis",
        type=ReferenceGeometryType.LINE,
        definition={"origin": list(tie_in), "direction": [0.0, 0.0, 1.0]},
    )

    res = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(corner="front_axle", hardpoint="lbj", axes=["x", "z"]),
                FreeVariableSpec(corner="front_axle", hardpoint="tie_inner", axes=["x", "y", "z"]),
            ],
            conditions=[
                ConditionSpec(id="in_rim", kind="geometry", metric="inside_cylinder", corner="FL", hardpoints_involved=["lbj"], operator="<=", target=0.0, reference_id="rim_10in"),
                ConditionSpec(id="on_shim", kind="geometry", metric="on_line", corner="FL", hardpoints_involved=["tie_inner"], operator="==", target=0.0, reference_id="shim_axis"),
            ],
            reference_geometries=[rim_cyl, shim_line],
        ),
    )
    assert res.feasible is True
    assert res.condition_results[0].passed is True
    assert res.condition_results[1].actual < 1e-8


def test_trace_iso_curve_on_plane() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    uca_f = bundle.hardpoints_3d.front_left.uca_front.coords_m
    plane_ref = ReferenceGeometry(
        id="plane_y",
        type=ReferenceGeometryType.PLANE,
        definition={"point": list(uca_f), "normal": [0.0, 1.0, 0.0]},
    )

    res = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(
                    corner="front_axle",
                    hardpoint="uca_front",
                    fixed_manifold="plane",
                    manifold_ref_id="plane_y",
                )
            ],
            conditions=[
                ConditionSpec(id="ad", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=45.0),
            ],
            reference_geometries=[plane_ref],
            trace_iso_curve=True,
            iso_curve_points=15,
        ),
    )
    assert res.feasible is True
    assert len(res.iso_curve_points) >= 5

    # Verify every point on the iso-curve satisfies anti_dive == 45% and stays on plane
    cond_ad = ConditionSpec(id="ad", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=45.0)
    cond_pl = ConditionSpec(id="pl", kind="geometry", metric="on_plane", corner="FL", hardpoints_involved=["uca_front"], operator="==", target=0.0, reference_id="plane_y")
    for pt_map in res.iso_curve_points:
        b_pt = bundle.model_copy(deep=True)
        b_pt.hardpoints_3d.front_left.uca_front.coords_m = pt_map["front_left.uca_front"]
        ad_val, _ = evaluate_condition(b_pt, cond_ad, {"plane_y": plane_ref})
        pl_val, _ = evaluate_condition(b_pt, cond_pl, {"plane_y": plane_ref})
        assert abs(ad_val - 45.0) < 0.05
        assert abs(pl_val) < 1e-6

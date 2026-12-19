"""Phase 3 numerical unit tests: multi-pose IFT/FD, IPOPT, NSGA-II, hybrid, and shim advisor."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.optimizer.multi_pose import MultiPoseEvaluator, var_key
from kinematics_core.optimizer.nlp_ipopt import solve_nlp_ipopt
from kinematics_core.optimizer.pareto_nsga2 import _deb_dominates, run_pareto_nsga2
from kinematics_core.optimizer.phase3_runner import run_phase3_optimization
from kinematics_core.schemas.optimization import (
    ConstraintSpec,
    DesignVariableSpec,
    ObjectiveSpec,
    OptimizationJobCreate,
    OptimizationSolverConfig,
    OptimizationSolverMode,
)
from kinematics_core.schemas.packaging import (
    BallJointConeConstraint,
    CylinderEnvelopeConstraint,
    HalfspacePolytopeConstraint,
    PackagingConstraintsSchema,
    SegmentClearanceConstraint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TER27_DIR = REPO_ROOT / "vehicles" / "ter27_4wd"


def _ter27_design_vars(bundle):
    fl = bundle.hardpoints_3d.front_left
    return [
        DesignVariableSpec(
            axle="front_left",
            hardpoint="lca_front",
            axis="z",
            lower_bound_m=fl.lca_front.coords_m[2] - 0.015,
            upper_bound_m=fl.lca_front.coords_m[2] + 0.015,
        ),
        DesignVariableSpec(
            axle="front_left",
            hardpoint="uca_front",
            axis="z",
            lower_bound_m=fl.uca_front.coords_m[2] - 0.015,
            upper_bound_m=fl.uca_front.coords_m[2] + 0.015,
        ),
        DesignVariableSpec(
            axle="front_left",
            hardpoint="tie_inner",
            axis="z",
            lower_bound_m=fl.tie_inner.coords_m[2] - 0.015,
            upper_bound_m=fl.tie_inner.coords_m[2] + 0.015,
        ),
    ]


def _synthetic_packaging(bundle) -> PackagingConstraintsSchema:
    fl = bundle.hardpoints_3d.front_left
    z_lca = fl.lca_front.coords_m[2]
    wc = fl.wheel_center.coords_m
    return PackagingConstraintsSchema(
        defined=True,
        halfspace_polytopes=[
            HalfspacePolytopeConstraint(
                id="lca_z_floor",
                hardpoint="lca_front",
                A=[[0.0, 0.0, -1.0]],
                b=[-(z_lca - 0.008)],  # keep lca_front.z >= z_lca - 8 mm
            )
        ],
        cylinder_envelopes=[
            CylinderEnvelopeConstraint(
                id="rim_10in_keepin",
                target="lbj",
                axis_origin_m=(wc[0], wc[1], wc[2]),
                axis_dir=(0.0, 1.0, 0.0),
                radius_min_m=0.0,
                radius_max_m=0.145,
                axial_min_m=-0.12,
                axial_max_m=0.12,
                keep_inside=True,
            )
        ],
        segment_clearances=[
            SegmentClearanceConstraint(
                id="lca_vs_tie",
                link_a=("lca_front", "lbj"),
                link_b=("tie_inner", "tie_outer"),
                radius_a_m=0.010,
                radius_b_m=0.008,
                min_clearance_m=0.005,
            )
        ],
        ball_joint_cones=[
            BallJointConeConstraint(
                id="lbj_cone",
                joint_hardpoint="lbj",
                clevis_nominal_dir=(0.0, 1.0, 0.0),
                max_angle_deg=35.0,
            )
        ],
    )


def test_gradient_validation_vs_central_fd():
    """Verify MultiPoseEvaluator Jacobians match independent central-FD on ter27_4wd (R20)."""
    bundle = load_vehicle_ssot(TER27_DIR)
    assert bundle.manifest.tire_variant.value == "R20"
    dvs = _ter27_design_vars(bundle)
    objs = [
        ObjectiveSpec(metric="anti_dive_pct", direction="maximize", weight=1.0),
        ObjectiveSpec(metric="bump_steer_deg_per_m", direction="minimize", weight=0.5),
    ]
    cons = [ConstraintSpec(name="sigma_min_jacobian", kind="jacobian_sigma_min", lower=1e-3)]
    ev = MultiPoseEvaluator(
        bundle,
        dvs,
        objs,
        cons,
        poses_grid={"heave_pts": 3, "heave_max_m": 0.015},
        packaging_override=_synthetic_packaging(bundle),
    )

    x_mid = ev.x0 + 0.002 * np.array([1.0, -1.0, 0.5])
    _, grad_f, jac_g = ev.evaluate_with_jacobian(x_mid, eps_rel=1e-4)

    # Independent FD check with a different step size
    h = 2e-5
    grad_ref = np.zeros_like(grad_f)
    jac_ref = np.zeros_like(jac_g)
    for i in range(ev.n_vars):
        xp, xm = x_mid.copy(), x_mid.copy()
        xp[i] += h
        xm[i] -= h
        rp = ev.evaluate(xp, use_cache=False)
        rm = ev.evaluate(xm, use_cache=False)
        grad_ref[i] = (rp.scalar_objective - rm.scalar_objective) / (2.0 * h)
        jac_ref[:, i] = (rp.g_values - rm.g_values) / (2.0 * h)

    max_err_f = float(np.max(np.abs(grad_f - grad_ref)))
    max_err_g = float(np.max(np.abs(jac_g - jac_ref)))
    assert max_err_f < 1e-2, f"grad_f mismatch: {max_err_f}"
    assert max_err_g < 5e-2, f"jac_g mismatch: {max_err_g}"


def test_nlp_ipopt_constrained_ter27_r20():
    """Real CasADi/IPOPT solve on ter27_4wd (R20) with synthetic packaging envelopes."""
    bundle = load_vehicle_ssot(TER27_DIR)
    assert bundle.manifest.tire_variant.value == "R20"
    assert getattr(bundle.powertrain, "in_wheel_motors", False) is True

    dvs = _ter27_design_vars(bundle)
    objs = [
        ObjectiveSpec(metric="anti_dive_pct", direction="maximize", weight=1.0),
        ObjectiveSpec(metric="bump_steer_deg_per_m", direction="minimize", weight=0.5),
    ]
    cons = [ConstraintSpec(name="sigma_min_jacobian", kind="jacobian_sigma_min", lower=1e-3)]
    ev = MultiPoseEvaluator(
        bundle,
        dvs,
        objs,
        cons,
        poses_grid={"heave_pts": 3, "heave_max_m": 0.015},
        packaging_override=_synthetic_packaging(bundle),
    )

    rep = solve_nlp_ipopt(ev, max_iters=40)
    assert rep.candidate.synthetic_preview is False
    assert rep.eval_result.all_converged
    assert rep.eval_result.max_residual_m < 1e-8
    assert rep.primal_violation < 1e-3
    assert rep.return_status in (
        "Solve_Succeeded",
        "Solved_To_Acceptable_Level",
        "Maximum_Iterations_Exceeded",
    )
    assert len(rep.candidate.active_constraints) >= 4
    print(
        f"\n[IPOPT ter27_4wd] status={rep.return_status} iters={rep.iterations} "
        f"elapsed={rep.elapsed_s:.2f}s primal_viol={rep.primal_violation:.2e} "
        f"res_6dof={rep.eval_result.max_residual_m:.2e} "
        f"active={[ (a.name, round(a.lambda_value, 4)) for a in rep.candidate.active_constraints if a.is_active ]}"
    )


def test_pareto_nsga2_deterministic_and_nondominated():
    """NSGA-II with fixed seed is strictly deterministic and returns a non-dominated front."""
    bundle = load_vehicle_ssot(TER27_DIR)
    dvs = _ter27_design_vars(bundle)
    objs = [
        ObjectiveSpec(metric="anti_dive_pct", direction="maximize", weight=1.0),
        ObjectiveSpec(metric="bump_steer_deg_per_m", direction="minimize", weight=1.0),
    ]
    ev1 = MultiPoseEvaluator(bundle, dvs, objs, [], poses_grid={"heave_pts": 3, "heave_max_m": 0.015})
    r1 = run_pareto_nsga2(ev1, population_size=12, generations=4, seed=123)

    ev2 = MultiPoseEvaluator(bundle, dvs, objs, [], poses_grid={"heave_pts": 3, "heave_max_m": 0.015})
    r2 = run_pareto_nsga2(ev2, population_size=12, generations=4, seed=123)

    assert len(r1.candidates) >= 1
    assert [c.variables for c in r1.candidates] == [c.variables for c in r2.candidates]
    assert [c.objectives for c in r1.candidates] == [c.objectives for c in r2.candidates]
    # No point on front 1 dominates another point on front 1
    for i, a in enumerate(r1.individuals):
        for j, b in enumerate(r1.individuals):
            if i != j:
                assert not _deb_dominates(a, b)
    print(f"\n[NSGA-II ter27_4wd] front={len(r1.candidates)} hv={r1.hypervolume_2d} elapsed={r1.elapsed_s:.2f}s")


def test_hybrid_and_shim_advisor():
    """Verify hybrid_pareto_then_ipopt and shim_advisor execute cleanly on ter27_4wd."""
    bundle = load_vehicle_ssot(TER27_DIR)
    dvs = _ter27_design_vars(bundle)
    objs = [
        ObjectiveSpec(metric="anti_dive_pct", direction="maximize", weight=1.0),
        ObjectiveSpec(metric="bump_steer_deg_per_m", direction="minimize", weight=0.5),
    ]
    req_hybrid = OptimizationJobCreate(
        vehicle_id="ter27_4wd",
        label="Hybrid test",
        design_variables=dvs,
        objectives=objs,
        solver_config=OptimizationSolverConfig(
            mode=OptimizationSolverMode.HYBRID_PARETO_THEN_IPOPT,
            poses_grid={"heave_pts": 3, "heave_max_m": 0.015},
            seed=7,
            max_iters=20,
        ),
    )
    h_sum = run_phase3_optimization(
        bundle, req_hybrid, population_size=10, generations=2, hybrid_k_seeds=1
    )
    assert len(h_sum.candidates) >= 1
    assert all(not c.synthetic_preview for c in h_sum.candidates)
    # ter27_4wd packaging_constraints.json has defined=false -> must be reported!
    assert len(h_sum.undefined_packaging) >= 1

    req_shim = OptimizationJobCreate(
        vehicle_id="ter27_4wd",
        label="Shim test",
        design_variables=dvs,
        objectives=objs,
        solver_config=OptimizationSolverConfig(
            mode=OptimizationSolverMode.SHIM_ADVISOR,
            poses_grid={"heave_pts": 3, "heave_max_m": 0.015, "shim_step_m": 0.001},
            seed=7,
            max_iters=20,
        ),
    )
    s_sum = run_phase3_optimization(bundle, req_shim)
    disc = s_sum.candidates[0]
    assert disc.candidate_id == "shim_discrete_01"
    # Verify every discrete variable delta is an exact multiple of 1.0 mm
    fl = bundle.hardpoints_3d.front_left
    for dv in dvs:
        base_v = getattr(fl, dv.hardpoint).coords_m[{"x": 0, "y": 1, "z": 2}[dv.axis]]
        delta_mm = (disc.variables[var_key(dv)] - base_v) * 1000.0
        rem = abs(delta_mm - round(delta_mm))
        assert rem < 1e-4 or abs(disc.variables[var_key(dv)] - dv.lower_bound_m) < 1e-6 or abs(disc.variables[var_key(dv)] - dv.upper_bound_m) < 1e-6

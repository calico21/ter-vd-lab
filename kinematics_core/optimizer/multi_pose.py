"""Multi-pose kinematic + packaging evaluator with IFT/central-FD Jacobians for Phase 3."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from kinematics_core.analysis.kpis import (
    compute_ackermann_pct,
    compute_axle_roll_center,
    compute_corner_kpis,
)
from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.optimizer.packaging_eval import (
    PackagingEvalItem,
    evaluate_packaging_constraints,
)
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.optimization import (
    ConstraintSpec,
    DesignVariableSpec,
    ObjectiveSpec,
)
from kinematics_core.schemas.packaging import PackagingConstraintsSchema
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.solver.upright_6dof import (
    UprightSolveState,
    build_corner_model,
    solve_upright_6dof,
)

# Documentation of differentiation strategy per metric:
# - Linear geometric constraints (halfspace_polytope): exact analytical / IFT
# - Upright poses & 1st-order velocity ratios (h_rc_m, anti_dive_pct, anti_squat_pct,
#   anti_lift_pct, scrub_radius_m, mechanical_trail_m, camber_deg, toe_deg, kpi_deg, caster_deg):
#   upright_6dof.compute_ift_pose_derivatives_u provides exact IFT pose derivatives wrt z_w;
#   outer sensitivity wrt hardpoint design variables p uses central finite differences (FD)
#   on converged IFT-backed KPIs.
DIFFERENTIATION_METHOD: Dict[str, str] = {
    "halfspace_polytope": "analytical_exact",
    "cylinder_envelope": "smooth_fd_central",
    "sphere_keepout": "smooth_fd_central",
    "segment_clearance": "smooth_fd_central",
    "ball_joint_cone": "smooth_fd_central",
    "anti_dive_pct": "ift_pose_plus_fd_outer",
    "anti_lift_pct": "ift_pose_plus_fd_outer",
    "anti_squat_pct": "ift_pose_plus_fd_outer",
    "h_rc_m": "ift_pose_plus_fd_outer",
    "camber_gain_deg_per_m": "ift_pose_plus_fd_outer",
    "bump_steer_deg_per_m": "ift_pose_plus_fd_outer",
    "camber_deg": "fd_central",
    "toe_deg": "fd_central",
    "caster_deg": "fd_central",
    "kpi_deg": "fd_central",
    "scrub_radius_m": "fd_central",
    "mechanical_trail_m": "fd_central",
    "ackermann_pct": "fd_central",
    "mr_spring": "fd_central",
    "mr_arb": "fd_central",
    "mr_heave": "fd_central",
    "sigma_min_jacobian": "fd_central",
}

DEFAULT_OBJECTIVE_SCALES: Dict[str, float] = {
    "anti_dive_pct": 10.0,
    "anti_dive_front_pct": 10.0,
    "anti_lift_pct": 10.0,
    "anti_lift_front_pct": 10.0,
    "anti_lift_rear_pct": 10.0,
    "anti_squat_pct": 10.0,
    "anti_squat_rear_pct": 10.0,
    "h_rc_m": 0.01,
    "h_rc_front_m": 0.01,
    "h_rc_rear_m": 0.01,
    "rc_lat_offset_m": 0.01,
    "camber_deg": 0.5,
    "camber_gain_deg_per_m": 5.0,
    "bump_steer_deg_per_m": 2.0,
    "caster_deg": 1.0,
    "kpi_deg": 1.0,
    "scrub_radius_m": 0.005,
    "mechanical_trail_m": 0.005,
    "ackermann_pct": 10.0,
    "mr_spring": 0.1,
    "mr_arb": 0.1,
    "mr_heave": 0.1,
}

_AXIS_IDX = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class PosePoint:
    heave_m: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    steer_rad: float = 0.0
    contact_mode: str = "rigid_contact_patch"


def build_pose_grid(poses_grid: Dict[str, Any]) -> List[PosePoint]:
    """Build a deterministic list of PosePoints from `solver_config.poses_grid`."""
    if not poses_grid:
        return [PosePoint(heave_m=-0.02), PosePoint(heave_m=0.0), PosePoint(heave_m=0.02)]

    explicit = poses_grid.get("poses")
    if isinstance(explicit, list) and explicit:
        return [
            PosePoint(
                heave_m=float(p.get("heave_m", 0.0)),
                roll_rad=float(p.get("roll_rad", 0.0)),
                pitch_rad=float(p.get("pitch_rad", 0.0)),
                steer_rad=float(p.get("steer_rad", 0.0)),
                contact_mode=str(p.get("contact_mode", "rigid_contact_patch")),
            )
            for p in explicit
        ]

    heave_pts = max(1, min(9, int(poses_grid.get("heave_pts", 3))))
    steer_pts = max(1, min(5, int(poses_grid.get("steer_pts", 1))))
    heave_max = float(poses_grid.get("heave_max_m", 0.02))
    steer_max = float(poses_grid.get("steer_max_rad", 0.15))
    mode = str(poses_grid.get("contact_mode", "rigid_contact_patch"))

    # Keep the grid compact when UI passes large defaults (e.g. 9x9)
    heaves = [0.0] if heave_pts == 1 else list(np.linspace(-heave_max, heave_max, min(heave_pts, 5)))
    steers = [0.0] if steer_pts == 1 else list(np.linspace(-steer_max, steer_max, min(steer_pts, 3)))
    if 0.0 not in heaves:
        heaves.append(0.0)
        heaves.sort()
    poses: List[PosePoint] = []
    for h in heaves:
        poses.append(PosePoint(heave_m=float(h), steer_rad=0.0, contact_mode=mode))
    for s in steers:
        if abs(s) > 1e-6:
            poses.append(PosePoint(heave_m=0.0, steer_rad=float(s), contact_mode=mode))
    return poses


def var_key(spec: DesignVariableSpec) -> str:
    return f"{spec.axle}.{spec.hardpoint}.{spec.axis}"


def get_initial_variables(
    bundle: VehicleSSOTBundle,
    design_variables: Sequence[DesignVariableSpec],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (x0, lb, ub) in ISO 8855 meters for the design variables."""
    hp = bundle.hardpoints_3d
    x0 = np.zeros(len(design_variables), dtype=np.float64)
    lb = np.zeros(len(design_variables), dtype=np.float64)
    ub = np.zeros(len(design_variables), dtype=np.float64)
    for i, dv in enumerate(design_variables):
        axle_obj = getattr(hp, dv.axle, None)
        hp_obj = getattr(axle_obj, dv.hardpoint, None) if axle_obj else None
        if hp_obj is None or not hp_obj.defined or hp_obj.coords_m is None:
            raise ValueError(f"Design variable '{var_key(dv)}' is undefined in SSOT.")
        x0[i] = float(hp_obj.coords_m[_AXIS_IDX[dv.axis]])
        lb[i] = float(dv.lower_bound_m)
        ub[i] = float(dv.upper_bound_m)
    return x0, lb, ub


def apply_variables(
    bundle: VehicleSSOTBundle,
    design_variables: Sequence[DesignVariableSpec],
    x: NDArray[np.float64],
) -> VehicleSSOTBundle:
    """Return a deep-copied bundle with design variable vector `x` applied."""
    b_mod = bundle.model_copy(deep=True)
    hp = b_mod.hardpoints_3d
    for i, dv in enumerate(design_variables):
        axle_obj = getattr(hp, dv.axle)
        hp_obj = getattr(axle_obj, dv.hardpoint)
        coords = list(hp_obj.coords_m)
        coords[_AXIS_IDX[dv.axis]] = float(x[i])
        hp_obj.coords_m = tuple(coords)  # type: ignore[assignment]
    return b_mod


@dataclass
class MultiPoseEvalResult:
    feasible: bool
    all_converged: bool
    max_residual_m: float
    min_sigma_min: float
    kpis: Dict[str, float]
    objectives_raw: Dict[str, float]
    objectives_min: NDArray[np.float64]     # all converted to minimize & scaled
    scalar_objective: float
    g_values: NDArray[np.float64]           # <= 0 feasible
    constraint_items: List[PackagingEvalItem] = field(default_factory=list)
    undefined_packaging: List[str] = field(default_factory=list)
    violation_sum: float = 0.0
    reason: Optional[str] = None


class MultiPoseEvaluator:
    """Evaluates kinematic KPIs, constraints, and Jacobians across a multi-pose grid."""

    def __init__(
        self,
        bundle: VehicleSSOTBundle,
        design_variables: Sequence[DesignVariableSpec],
        objectives: Sequence[ObjectiveSpec],
        constraints: Sequence[ConstraintSpec],
        poses_grid: Optional[Dict[str, Any]] = None,
        packaging_override: Optional[PackagingConstraintsSchema] = None,
        robustness_k_sigma: float = 0.0,
        sigma_min_floor: float = 1e-3,
        reg_weight: float = 1e-4,
    ) -> None:
        self.base_bundle = bundle
        self.design_variables = list(design_variables)
        self.objectives = list(objectives)
        self.constraints = list(constraints)
        self.poses = build_pose_grid(poses_grid or {})
        self.pkg = packaging_override if packaging_override is not None else bundle.packaging_constraints
        self.robustness_k_sigma = float(robustness_k_sigma)
        self.sigma_min_floor = float(sigma_min_floor)
        self.reg_weight = float(reg_weight)

        self.x0, self.lb, self.ub = get_initial_variables(bundle, self.design_variables)
        self.var_scale = np.maximum(self.ub - self.lb, 1e-4)

        # Determine which axles are touched by design variables / objectives / constraints
        dv_axles = {"front" if "front" in dv.axle else "rear" for dv in self.design_variables}
        if not dv_axles:
            dv_axles = {"front"}
        self.active_axles = sorted(dv_axles)
        self.primary_axle = "front" if "front" in self.active_axles else "rear"
        self.primary_corner = CornerOrder.FL if self.primary_axle == "front" else CornerOrder.RL

        # Extract rack gain (m of rack travel per rad of road wheel steer)
        steering_ratio = float(bundle.steering.steering_ratio or 1.0)
        pinion_r = bundle.steering.pinion_radius_m
        self.rack_gain = float(pinion_r * steering_ratio) if pinion_r else 0.03 * steering_ratio

        # Cache last eval to avoid redundant evaluations inside CasADi callbacks
        self._last_x: Optional[NDArray[np.float64]] = None
        self._last_eval: Optional[MultiPoseEvalResult] = None

    @property
    def n_vars(self) -> int:
        return len(self.design_variables)

    @property
    def n_obj(self) -> int:
        return max(1, len(self.objectives))

    def _corner_inputs(self, bundle: VehicleSSOTBundle, corner: CornerOrder, pose: PosePoint) -> Tuple[float, float]:
        is_front = corner in (CornerOrder.FL, CornerOrder.FR)
        is_right = corner in (CornerOrder.FR, CornerOrder.RR)
        wb = float(bundle.hardpoints_3d.wheelbase_m)
        track = float(bundle.hardpoints_3d.track_front_m if is_front else bundle.hardpoints_3d.track_rear_m)
        y_sgn = -1.0 if is_right else 1.0
        x_sgn = 0.5 if is_front else -0.5
        z_w = pose.heave_m + y_sgn * 0.5 * track * math.sin(pose.roll_rad) - x_sgn * wb * math.sin(pose.pitch_rad)
        d_rack = (pose.steer_rad * self.rack_gain) if is_front else 0.0
        return z_w, d_rack

    def _solve_all_poses(self, bundle: VehicleSSOTBundle) -> Tuple[bool, float, float, Dict[CornerOrder, List[UprightSolveState]], Dict[str, float]]:
        all_conv = True
        max_res = 0.0
        min_sigma = 1e9
        states_by_corner: Dict[CornerOrder, List[UprightSolveState]] = {}
        kpi_accum: Dict[str, List[float]] = {}

        # Always evaluate primary axle (and both axles if needed by objectives/constraints)
        axles_needed = set(self.active_axles)
        for obj in self.objectives:
            if "rear" in obj.metric or "squat" in obj.metric:
                axles_needed.add("rear")
            if "front" in obj.metric or "dive" in obj.metric or "ackermann" in obj.metric:
                axles_needed.add("front")

        corners: List[CornerOrder] = []
        if "front" in axles_needed:
            corners.extend([CornerOrder.FL, CornerOrder.FR])
        if "rear" in axles_needed:
            corners.extend([CornerOrder.RL, CornerOrder.RR])

        for corner in corners:
            states_by_corner[corner] = []

        for pose in self.poses:
            pose_kpis: Dict[CornerOrder, Dict[str, float]] = {}
            pose_toes: Dict[CornerOrder, float] = {}
            for corner in corners:
                model = build_corner_model(bundle.hardpoints_3d, corner)
                z_w, d_rack = self._corner_inputs(bundle, corner, pose)
                st = solve_upright_6dof(model, z_w, d_rack, z_target_mode=pose.contact_mode)
                states_by_corner[corner].append(st)
                if not st.converged:
                    all_conv = False
                    max_res = max(max_res, st.residual_inf_m)
                    min_sigma = min(min_sigma, st.sigma_min)
                    continue
                max_res = max(max_res, st.residual_inf_m)
                min_sigma = min(min_sigma, st.sigma_min)
                k = compute_corner_kpis(bundle, model, st, z_w, d_rack)
                pose_kpis[corner] = k
                pose_toes[corner] = k["toe_rad"]

            # Front axle aggregates
            if CornerOrder.FL in pose_kpis and CornerOrder.FR in pose_kpis:
                kfl, kfr = pose_kpis[CornerOrder.FL], pose_kpis[CornerOrder.FR]
                _, h_rc_f = compute_axle_roll_center(kfl, kfr)
                kpi_accum.setdefault("h_rc_front_m", []).append(h_rc_f)
                kpi_accum.setdefault("anti_dive_pct", []).append(0.5 * (kfl["anti_dive_pct"] + kfr["anti_dive_pct"]))
                kpi_accum.setdefault("anti_dive_front_pct", []).append(0.5 * (kfl["anti_dive_pct"] + kfr["anti_dive_pct"]))
                kpi_accum.setdefault("anti_lift_front_pct", []).append(0.5 * (kfl["anti_lift_pct"] + kfr["anti_lift_pct"]))
                kpi_accum.setdefault("camber_deg", []).append(math.degrees(kfl["camber_rad"]))
                kpi_accum.setdefault("camber_gain_deg_per_m", []).append(math.degrees(kfl["camber_gain_rad_per_m"]))
                kpi_accum.setdefault("toe_deg", []).append(math.degrees(kfl["toe_rad"]))
                kpi_accum.setdefault("bump_steer_deg_per_m", []).append(math.degrees(kfl["bump_steer_rad_per_m"]))
                kpi_accum.setdefault("kpi_deg", []).append(math.degrees(kfl["kpi_rad"]))
                kpi_accum.setdefault("caster_deg", []).append(math.degrees(kfl["caster_rad"]))
                kpi_accum.setdefault("scrub_radius_m", []).append(kfl["scrub_radius_m"])
                kpi_accum.setdefault("mechanical_trail_m", []).append(kfl["mechanical_trail_m"])
                kpi_accum.setdefault("mr_spring", []).append(kfl["mr_spring"])
                if self.primary_axle == "front":
                    kpi_accum.setdefault("h_rc_m", []).append(h_rc_f)
                    kpi_accum.setdefault("anti_lift_pct", []).append(0.5 * (kfl["anti_lift_pct"] + kfr["anti_lift_pct"]))
                if abs(pose.steer_rad) > 1e-6:
                    ack = compute_ackermann_pct(
                        pose_toes[CornerOrder.FL],
                        pose_toes[CornerOrder.FR],
                        float(bundle.hardpoints_3d.wheelbase_m),
                        float(bundle.hardpoints_3d.track_front_m),
                    )
                    kpi_accum.setdefault("ackermann_pct", []).append(ack)

            # Rear axle aggregates
            if CornerOrder.RL in pose_kpis and CornerOrder.RR in pose_kpis:
                krl, krr = pose_kpis[CornerOrder.RL], pose_kpis[CornerOrder.RR]
                _, h_rc_r = compute_axle_roll_center(krl, krr)
                kpi_accum.setdefault("h_rc_rear_m", []).append(h_rc_r)
                kpi_accum.setdefault("anti_squat_pct", []).append(0.5 * (krl["anti_squat_pct"] + krr["anti_squat_pct"]))
                kpi_accum.setdefault("anti_squat_rear_pct", []).append(0.5 * (krl["anti_squat_pct"] + krr["anti_squat_pct"]))
                kpi_accum.setdefault("anti_lift_rear_pct", []).append(0.5 * (krl["anti_lift_pct"] + krr["anti_lift_pct"]))
                if self.primary_axle == "rear":
                    kpi_accum.setdefault("h_rc_m", []).append(h_rc_r)
                    kpi_accum.setdefault("anti_lift_pct", []).append(0.5 * (krl["anti_lift_pct"] + krr["anti_lift_pct"]))
                    kpi_accum.setdefault("camber_gain_deg_per_m", []).append(math.degrees(krl["camber_gain_rad_per_m"]))
                    kpi_accum.setdefault("bump_steer_deg_per_m", []).append(math.degrees(krl["bump_steer_rad_per_m"]))
                    kpi_accum.setdefault("scrub_radius_m", []).append(krl["scrub_radius_m"])
                    kpi_accum.setdefault("mechanical_trail_m", []).append(krl["mechanical_trail_m"])
                    kpi_accum.setdefault("mr_spring", []).append(krl["mr_spring"])

        kpis: Dict[str, float] = {}
        for k, vals in kpi_accum.items():
            if not vals:
                continue
            # Use RMS across poses for bump_steer_deg_per_m when minimizing scatter; else mean
            if k == "bump_steer_deg_per_m":
                kpis[k] = float(np.sqrt(np.mean(np.square(vals))))
            else:
                kpis[k] = float(np.mean(vals))
        kpis["sigma_min_jacobian"] = float(min_sigma if min_sigma < 1e8 else 0.0)
        kpis["mr_arb"] = kpis.get("mr_spring", 0.0)
        kpis["mr_heave"] = kpis.get("mr_spring", 0.0)
        return all_conv, max_res, float(min_sigma if min_sigma < 1e8 else 0.0), states_by_corner, kpis

    def evaluate(self, x: NDArray[np.float64], use_cache: bool = True) -> MultiPoseEvalResult:
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if use_cache and self._last_x is not None and self._last_eval is not None:
            if np.array_equal(x_arr, self._last_x):
                return self._last_eval

        bundle = apply_variables(self.base_bundle, self.design_variables, x_arr)
        try:
            all_conv, max_res, min_sigma, states_by_corner, kpis = self._solve_all_poses(bundle)
        except Exception as exc:
            res = MultiPoseEvalResult(
                feasible=False,
                all_converged=False,
                max_residual_m=1.0,
                min_sigma_min=0.0,
                kpis={},
                objectives_raw={},
                objectives_min=np.full(self.n_obj, 1e6, dtype=np.float64),
                scalar_objective=1e6,
                g_values=np.full(max(1, len(self.constraints)), 10.0, dtype=np.float64),
                violation_sum=100.0,
                reason=str(exc),
            )
            return res

        # Evaluate objectives
        obj_raw: Dict[str, float] = {}
        obj_min_list: List[float] = []
        scalar = 0.0
        for obj in self.objectives:
            val = float(kpis.get(obj.metric, 0.0))
            obj_raw[obj.metric] = val
            scale = DEFAULT_OBJECTIVE_SCALES.get(obj.metric, 1.0)
            if obj.target is not None:
                # Target-tracking quadratic loss normalized by scale
                loss = ((val - obj.target) / scale) ** 2
                obj_min_list.append(abs(val - obj.target))
                scalar += obj.weight * loss
            elif obj.direction == "maximize":
                obj_min_list.append(-val)
                scalar += obj.weight * (-val / scale)
            else:
                obj_min_list.append(val)
                scalar += obj.weight * (val / scale)

        if not obj_min_list:
            obj_min_list = [0.0]

        # Small Tikhonov regularization around x0 for NLP well-conditioning
        dx_norm = (x_arr - self.x0) / self.var_scale
        scalar += self.reg_weight * float(np.dot(dx_norm, dx_norm))

        # Build inequality constraints g(x) <= 0
        c_items: List[PackagingEvalItem] = []

        # 1. Explicit singularity floor
        sigma_limit = self.sigma_min_floor
        for c in self.constraints:
            if c.kind == "jacobian_sigma_min" and c.lower is not None:
                sigma_limit = max(sigma_limit, float(c.lower))
        c_items.append(
            PackagingEvalItem(
                name="jacobian_sigma_min",
                kind="jacobian_sigma_min",
                value=min_sigma,
                limit=sigma_limit,
                margin=(sigma_limit - min_sigma) / max(sigma_limit, 1e-4),
                scale=max(sigma_limit, 1e-4),
            )
        )

        # 2. User KPI bounds
        for c in self.constraints:
            if c.kind == "kpi_bound" and c.name in kpis:
                val = float(kpis[c.name])
                sc = DEFAULT_OBJECTIVE_SCALES.get(c.name, 1.0)
                if c.lower is not None:
                    c_items.append(
                        PackagingEvalItem(
                            name=f"{c.name}_lb",
                            kind="kpi_bound",
                            value=val,
                            limit=float(c.lower),
                            margin=(float(c.lower) - val) / sc,
                            scale=sc,
                        )
                    )
                if c.upper is not None:
                    c_items.append(
                        PackagingEvalItem(
                            name=f"{c.name}_ub",
                            kind="kpi_bound",
                            value=val,
                            limit=float(c.upper),
                            margin=(val - float(c.upper)) / sc,
                            scale=sc,
                        )
                    )

        # 3. Smooth packaging constraints across all poses
        pkg_res = evaluate_packaging_constraints(
            self.pkg,
            bundle.hardpoints_3d,
            pose_states=states_by_corner,
            corner=self.primary_corner,
            robustness_k_sigma=self.robustness_k_sigma,
        )
        c_items.extend(pkg_res.items)

        g_vals = np.array([it.margin for it in c_items], dtype=np.float64)
        viol_sum = float(np.sum(np.maximum(g_vals, 0.0)))
        if not all_conv:
            viol_sum += 100.0 + max_res * 1000.0
        feasible = bool(all_conv and np.all(g_vals <= 1e-6))

        res = MultiPoseEvalResult(
            feasible=feasible,
            all_converged=all_conv,
            max_residual_m=max_res,
            min_sigma_min=min_sigma,
            kpis=kpis,
            objectives_raw=obj_raw,
            objectives_min=np.asarray(obj_min_list, dtype=np.float64),
            scalar_objective=float(scalar),
            g_values=g_vals,
            constraint_items=c_items,
            undefined_packaging=pkg_res.undefined_constraints,
            violation_sum=viol_sum,
            reason=None if all_conv else "pose_non_convergence",
        )
        self._last_x = x_arr.copy()
        self._last_eval = res
        return res

    def evaluate_with_jacobian(
        self,
        x: NDArray[np.float64],
        eps_rel: float = 1e-4,
    ) -> Tuple[MultiPoseEvalResult, NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate scalar objective, constraints g(x), and central-FD Jacobians (df/dx, dg/dx)."""
        base = self.evaluate(x, use_cache=True)
        n = self.n_vars
        m = len(base.g_values)
        grad_f = np.zeros(n, dtype=np.float64)
        jac_g = np.zeros((m, n), dtype=np.float64)

        for i in range(n):
            h = max(1e-6, eps_rel * float(self.var_scale[i]))
            x_p = np.asarray(x, dtype=np.float64).copy()
            x_m = np.asarray(x, dtype=np.float64).copy()
            x_p[i] = min(float(self.ub[i]), float(x[i]) + h)
            x_m[i] = max(float(self.lb[i]), float(x[i]) - h)
            dh = float(x_p[i] - x_m[i])
            if dh < 1e-12:
                continue
            r_p = self.evaluate(x_p, use_cache=False)
            r_m = self.evaluate(x_m, use_cache=False)
            grad_f[i] = (r_p.scalar_objective - r_m.scalar_objective) / dh
            if len(r_p.g_values) == m and len(r_m.g_values) == m:
                jac_g[:, i] = (r_p.g_values - r_m.g_values) / dh

        # Restore cache at x
        self._last_x = np.asarray(x, dtype=np.float64).copy()
        self._last_eval = base
        return base, grad_f, jac_g

"""Smooth packaging constraint evaluator for Phase 3 multi-pose optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.packaging import (
    BallJointConeConstraint,
    CylinderEnvelopeConstraint,
    HalfspacePolytopeConstraint,
    PackagingConstraintsSchema,
    SegmentClearanceConstraint,
    SphereKeepoutConstraint,
)
from kinematics_core.solver.geometry import normalize
from kinematics_core.solver.upright_6dof import UprightSolveState

_SMOOTH_EPS = 1e-6


def _smooth_norm(v: NDArray[np.float64], eps: float = _SMOOTH_EPS) -> float:
    return math.sqrt(float(np.dot(v, v)) + eps * eps)


def _smooth_segment_distance(
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
    p4: NDArray[np.float64],
    eps: float = _SMOOTH_EPS,
) -> float:
    """Smooth minimum Euclidean distance between segments [p1, p2] and [p3, p4]."""
    u = p2 - p1
    v = p4 - p3
    w = p1 - p3
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    s_n, s_d = 0.0, denom
    t_n, t_d = 0.0, denom
    if denom < 1e-12:
        s_n, s_d = 0.0, 1.0
        t_n, t_d = e, c
    else:
        s_n = b * e - c * d
        t_n = a * e - b * d
        if s_n < 0.0:
            s_n = 0.0
            t_n, t_d = e, c
        elif s_n > s_d:
            s_n = s_d
            t_n, t_d = e + b, c
    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n, s_d = -d, a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n, s_d = (-d + b), a
    sc = 0.0 if abs(s_n) < 1e-12 else s_n / max(abs(s_d), 1e-15) * (1.0 if s_d >= 0 else -1.0)
    tc = 0.0 if abs(t_n) < 1e-12 else t_n / max(abs(t_d), 1e-15) * (1.0 if t_d >= 0 else -1.0)
    diff = w + sc * u - tc * v
    return _smooth_norm(diff, eps=eps)


def _lookup_point(
    hp_schema: Hardpoints3DSchema,
    name: str,
    corner: CornerOrder = CornerOrder.FL,
    state: Optional[UprightSolveState] = None,
) -> Optional[NDArray[np.float64]]:
    """Resolve a hardpoint name in either the static chassis frame or a solved upright pose."""
    if state is not None:
        pose_map = {
            "lbj": state.lbj,
            "ubj": state.ubj,
            "tie_outer": state.tie_outer,
            "wheel_center": state.wheel_center,
            "contact_patch": state.contact_patch,
        }
        if name in pose_map:
            return np.asarray(pose_map[name], dtype=np.float64)
        if name == "pushrod_wishbone" and state.pr_wb is not None:
            return np.asarray(state.pr_wb, dtype=np.float64)
        if name == "pushrod_rocker" and state.pr_rck is not None:
            return np.asarray(state.pr_rck, dtype=np.float64)

    is_front = corner in (CornerOrder.FL, CornerOrder.FR)
    is_right = corner in (CornerOrder.FR, CornerOrder.RR)
    axle = hp_schema.front_left if is_front else hp_schema.rear_left
    hp = getattr(axle, name, None)
    if hp is None or not hp.defined or hp.coords_m is None:
        return None
    y_sgn = -1.0 if is_right else 1.0
    return np.array([float(hp.coords_m[0]), y_sgn * float(hp.coords_m[1]), float(hp.coords_m[2])], dtype=np.float64)


def _get_tolerance_margin(
    pkg: PackagingConstraintsSchema,
    target_name: str,
    k_sigma: float,
) -> float:
    if k_sigma <= 0.0:
        return 0.0
    for tol in pkg.manufacturing_tolerances:
        if tol.hardpoint == target_name:
            sigma_max = max(float(tol.sigma_xyz_m[0]), float(tol.sigma_xyz_m[1]), float(tol.sigma_xyz_m[2]))
            return k_sigma * sigma_max
    return 0.0


@dataclass
class PackagingEvalItem:
    """Single inequality constraint g(p) <= 0 (feasible when margin <= 0)."""

    name: str
    kind: str
    value: float          # physical value (e.g. clearance [m], angle [deg], polytope residual [m])
    limit: float          # limit in same unit
    margin: float         # normalized violation: <= 0 means feasible
    scale: float = 1.0


@dataclass
class PackagingEvalResult:
    items: List[PackagingEvalItem] = field(default_factory=list)
    undefined_constraints: List[str] = field(default_factory=list)

    @property
    def g_values(self) -> NDArray[np.float64]:
        if not self.items:
            return np.zeros(0, dtype=np.float64)
        return np.array([it.margin for it in self.items], dtype=np.float64)

    @property
    def max_violation(self) -> float:
        if not self.items:
            return 0.0
        return max(0.0, *(it.margin for it in self.items))


def collect_undefined_packaging(pkg: PackagingConstraintsSchema) -> List[str]:
    """Explicitly list any packaging entities marked undefined (`defined: false`)."""
    undef: List[str] = []
    if not pkg.defined:
        undef.append("packaging_constraints.defined=false")
    if not pkg.sdf_mesh_ref.defined:
        undef.append("sdf_mesh_ref.defined=false")
    return undef


def evaluate_packaging_constraints(
    pkg: PackagingConstraintsSchema,
    hp_schema: Hardpoints3DSchema,
    pose_states: Optional[Dict[CornerOrder, List[UprightSolveState]]] = None,
    corner: CornerOrder = CornerOrder.FL,
    robustness_k_sigma: float = 0.0,
) -> PackagingEvalResult:
    """Evaluate all defined packaging constraints smoothly (g <= 0 feasible).

    Any entity marked `defined: false` is skipped and explicitly reported in
    `undefined_constraints` without inventing CAD geometry.
    """
    result = PackagingEvalResult()
    if not pkg.defined:
        result.undefined_constraints.append("packaging_constraints (defined=false)")
        return result

    if not pkg.sdf_mesh_ref.defined:
        result.undefined_constraints.append("sdf_mesh_ref (defined=false)")

    states = (pose_states or {}).get(corner, [])
    states_iter: List[Optional[UprightSolveState]] = list(states) if states else [None]

    # 1. Halfspace polytopes: A * p - b <= 0 (with optional robustness margin)
    for poly in pkg.halfspace_polytopes:
        p = _lookup_point(hp_schema, poly.hardpoint, corner)
        if p is None:
            result.undefined_constraints.append(f"halfspace:{poly.id} ({poly.hardpoint} undefined)")
            continue
        A = np.asarray(poly.A, dtype=np.float64)
        b = np.asarray(poly.b, dtype=np.float64)
        margin_tol = _get_tolerance_margin(pkg, poly.hardpoint, robustness_k_sigma)
        row_norms = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        residuals = A @ p - b + margin_tol * row_norms
        worst = float(np.max(residuals))
        result.items.append(
            PackagingEvalItem(
                name=f"halfspace:{poly.id}",
                kind="halfspace_polytope",
                value=worst,
                limit=0.0,
                margin=worst / 0.01,
                scale=0.01,
            )
        )

    # 2. Cylinder / frustum envelopes (10" rim barrel, brake caliper, in-wheel motor)
    for cyl in pkg.cylinder_envelopes:
        worst_margin = -1e9
        worst_val = 0.0
        found = False
        ax0 = np.asarray(cyl.axis_origin_m, dtype=np.float64)
        axd = normalize(np.asarray(cyl.axis_dir, dtype=np.float64))
        tol_m = _get_tolerance_margin(pkg, cyl.target, robustness_k_sigma)
        for st in states_iter:
            p = _lookup_point(hp_schema, cyl.target, corner, st)
            if p is None:
                continue
            found = True
            rel = p - ax0
            s_ax = float(np.dot(rel, axd))
            perp = rel - s_ax * axd
            r = _smooth_norm(perp)
            if cyl.radius_end_m is not None and abs(cyl.axial_max_m - cyl.axial_min_m) > 1e-9:
                t_ax = max(0.0, min(1.0, (s_ax - cyl.axial_min_m) / (cyl.axial_max_m - cyl.axial_min_m)))
                r_max = cyl.radius_max_m + t_ax * (cyl.radius_end_m - cyl.radius_max_m)
            else:
                r_max = cyl.radius_max_m
            if cyl.keep_inside:
                # feasible when r <= r_max - tol and r >= r_min + tol and axial within [min, max]
                v_rad = max(r - (r_max - tol_m), (cyl.radius_min_m + tol_m) - r)
                v_ax = max(cyl.axial_min_m - s_ax + tol_m, s_ax - cyl.axial_max_m + tol_m)
                val = max(v_rad, v_ax)
            else:
                # keep-out: feasible when r >= r_max + tol
                val = (r_max + tol_m) - r
            margin = val / 0.01
            if margin > worst_margin:
                worst_margin = margin
                worst_val = val
        if not found:
            result.undefined_constraints.append(f"cylinder:{cyl.id} ({cyl.target} undefined)")
            continue
        result.items.append(
            PackagingEvalItem(
                name=f"cylinder:{cyl.id}",
                kind="cylinder_envelope",
                value=worst_val,
                limit=0.0,
                margin=worst_margin,
                scale=0.01,
            )
        )

    # 3. Sphere keepouts: r >= radius_m + tol -> (radius_m + tol) - r <= 0
    for sph in pkg.sphere_keepouts:
        c = np.asarray(sph.center_m, dtype=np.float64)
        tol_m = _get_tolerance_margin(pkg, sph.target, robustness_k_sigma)
        worst_margin = -1e9
        worst_dist = 0.0
        found = False
        for st in states_iter:
            p = _lookup_point(hp_schema, sph.target, corner, st)
            if p is None:
                continue
            found = True
            d = _smooth_norm(p - c)
            val = (sph.radius_m + tol_m) - d
            margin = val / 0.01
            if margin > worst_margin:
                worst_margin = margin
                worst_dist = d
        if not found:
            result.undefined_constraints.append(f"sphere:{sph.id} ({sph.target} undefined)")
            continue
        result.items.append(
            PackagingEvalItem(
                name=f"sphere:{sph.id}",
                kind="sphere_keepout",
                value=worst_dist,
                limit=sph.radius_m + tol_m,
                margin=worst_margin,
                scale=0.01,
            )
        )

    # 4. Segment clearances across all poses: dist - (r_a + r_b) >= min_clearance + tol
    for sc in pkg.segment_clearances:
        worst_margin = -1e9
        worst_clr = 1e9
        found = False
        for st in states_iter:
            p1 = _lookup_point(hp_schema, sc.link_a[0], corner, st)
            p2 = _lookup_point(hp_schema, sc.link_a[1], corner, st)
            p3 = _lookup_point(hp_schema, sc.link_b[0], corner, st)
            p4 = _lookup_point(hp_schema, sc.link_b[1], corner, st)
            if any(pt is None for pt in (p1, p2, p3, p4)):
                continue
            found = True
            d = _smooth_segment_distance(p1, p2, p3, p4)  # type: ignore[arg-type]
            clr = d - (sc.radius_a_m + sc.radius_b_m)
            val = sc.min_clearance_m - clr
            margin = val / 0.005
            if margin > worst_margin:
                worst_margin = margin
                worst_clr = clr
        if not found:
            result.undefined_constraints.append(f"segment_clearance:{sc.id}")
            continue
        result.items.append(
            PackagingEvalItem(
                name=f"segment_clearance:{sc.id}",
                kind="segment_clearance",
                value=worst_clr,
                limit=sc.min_clearance_m,
                margin=worst_margin,
                scale=0.005,
            )
        )

    # 5. Ball joint cones: misalignment angle <= max_angle_deg
    for bj in pkg.ball_joint_cones:
        v_nom = normalize(np.asarray(bj.clevis_nominal_dir, dtype=np.float64))
        worst_margin = -1e9
        worst_ang = 0.0
        found = False
        # Pair joint_hardpoint with its associated anchor (e.g. lbj -> lca_front/rear midpoint)
        pair_map = {
            "lbj": ("lca_front", "lca_rear"),
            "ubj": ("uca_front", "uca_rear"),
            "tie_outer": ("tie_inner",),
        }
        anchors = pair_map.get(bj.joint_hardpoint, ())
        for st in states_iter:
            p_j = _lookup_point(hp_schema, bj.joint_hardpoint, corner, st)
            if p_j is None or not anchors:
                continue
            pts = [_lookup_point(hp_schema, a, corner, st) for a in anchors]
            if any(pt is None for pt in pts):
                continue
            p_a = np.mean(np.stack(pts, axis=0), axis=0)  # type: ignore[arg-type]
            v = p_j - p_a
            nv = _smooth_norm(v)
            cos_ang = max(-1.0 + 1e-9, min(1.0 - 1e-9, float(np.dot(v, v_nom)) / nv))
            ang_deg = math.degrees(math.acos(cos_ang))
            found = True
            margin = (ang_deg - bj.max_angle_deg) / 5.0
            if margin > worst_margin:
                worst_margin = margin
                worst_ang = ang_deg
        if not found:
            result.undefined_constraints.append(f"ball_joint_cone:{bj.id}")
            continue
        result.items.append(
            PackagingEvalItem(
                name=f"ball_joint_cone:{bj.id}",
                kind="ball_joint_cone",
                value=worst_ang,
                limit=bj.max_angle_deg,
                margin=worst_margin,
                scale=5.0,
            )
        )

    return result

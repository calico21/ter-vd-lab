"""Evaluators and analytical/IFT Jacobians for KPI, Plucker, and geometric conditions."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from kinematics_core.analysis.kpis import (
    compute_ackermann_pct,
    compute_axle_roll_center,
    compute_corner_kpis,
)
from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.schemas.targets import (
    ConditionSpec,
    ReferenceGeometry,
    TargetMetricMetadata,
)
from kinematics_core.solver.contracts import (
    ContactMode,
    KinematicsPointRequest,
    solve_kinematics_point,
)
from kinematics_core.solver.geometry import normalize
from kinematics_core.solver.plucker import solve_plucker_equilibrium
from kinematics_core.solver.upright_6dof import (
    build_corner_model,
    solve_upright_6dof,
)

TARGET_METRICS_CATALOG: List[TargetMetricMetadata] = [
    TargetMetricMetadata(
        metric="anti_dive_pct", kind="kpi", unit="%",
        description="Front braking anti-dive percentage.", typical_range=(0.0, 100.0),
        external_params=["cg_height", "wheelbase_m", "brake_bias_front"],
    ),
    TargetMetricMetadata(
        metric="anti_lift_pct", kind="kpi", unit="%",
        description="Rear braking anti-lift percentage.", typical_range=(0.0, 100.0),
        external_params=["cg_height", "wheelbase_m", "brake_bias_front"],
    ),
    TargetMetricMetadata(
        metric="anti_squat_pct", kind="kpi", unit="%",
        description="Rear acceleration anti-squat percentage.", typical_range=(0.0, 100.0),
        external_params=["cg_height", "wheelbase_m", "drivetrain_layout"],
    ),
    TargetMetricMetadata(
        metric="h_rc_m", kind="kpi", unit="m",
        description="Axle roll center height above ground plane.", typical_range=(-0.05, 0.15),
    ),
    TargetMetricMetadata(
        metric="rc_lat_offset_m", kind="kpi", unit="m",
        description="Axle roll center lateral offset (ISO +Y left).", typical_range=(-0.2, 0.2),
    ),
    TargetMetricMetadata(
        metric="camber_deg", kind="kpi", unit="deg",
        description="Wheel camber angle (negative = top inward).", typical_range=(-5.0, 2.0),
        requires_pose_context=True,
    ),
    TargetMetricMetadata(
        metric="camber_gain_deg_per_m", kind="kpi", unit="deg/m",
        description="Camber change per meter of wheel bump.", typical_range=(-60.0, 10.0),
    ),
    TargetMetricMetadata(
        metric="camber_gain_roll_deg_per_deg", kind="kpi", unit="deg/deg",
        description="Outer wheel camber change per degree of chassis roll.", typical_range=(-1.5, 0.5),
    ),
    TargetMetricMetadata(
        metric="toe_deg", kind="kpi", unit="deg",
        description="Wheel toe angle (positive = toe-in).", typical_range=(-3.0, 3.0),
        requires_pose_context=True,
    ),
    TargetMetricMetadata(
        metric="bump_steer_deg_per_m", kind="kpi", unit="deg/m",
        description="Toe change per meter of wheel bump.", typical_range=(-20.0, 20.0),
    ),
    TargetMetricMetadata(
        metric="caster_deg", kind="kpi", unit="deg",
        description="Kingpin caster angle (positive = top rearward).", typical_range=(0.0, 12.0),
    ),
    TargetMetricMetadata(
        metric="kpi_deg", kind="kpi", unit="deg",
        description="Kingpin inclination angle (positive = top inward).", typical_range=(0.0, 18.0),
    ),
    TargetMetricMetadata(
        metric="scrub_radius_m", kind="kpi", unit="m",
        description="Scrub radius at ground plane.", typical_range=(-0.03, 0.06),
    ),
    TargetMetricMetadata(
        metric="mechanical_trail_m", kind="kpi", unit="m",
        description="Mechanical trail at ground plane.", typical_range=(-0.01, 0.05),
    ),
    TargetMetricMetadata(
        metric="ackermann_pct", kind="kpi", unit="%",
        description="Front Ackermann percentage at given steer_rad.", typical_range=(-50.0, 150.0),
        requires_pose_context=True,
    ),
    TargetMetricMetadata(
        metric="mr_spring", kind="kpi", unit="m/m",
        description="Instantaneous spring/damper motion ratio ds/dz_w.", typical_range=(0.4, 1.5),
    ),
    TargetMetricMetadata(
        metric="mr_arb", kind="kpi", unit="m/m",
        description="Instantaneous ARB motion ratio.", typical_range=(0.2, 1.5),
    ),
    TargetMetricMetadata(
        metric="mr_heave", kind="kpi", unit="m/m",
        description="Instantaneous decoupled heave motion ratio.", typical_range=(0.4, 1.5),
    ),
    TargetMetricMetadata(
        metric="svsa_length_m", kind="kpi", unit="m",
        description="Side-view swing arm horizontal length.", typical_range=(0.3, 5.0),
    ),
    TargetMetricMetadata(
        metric="svsa_height_m", kind="kpi", unit="m",
        description="Side-view swing arm instant center height.", typical_range=(-0.2, 0.8),
    ),
    TargetMetricMetadata(
        metric="roll_axis_inclination_deg", kind="kpi", unit="deg",
        description="Roll axis inclination angle from front to rear RC.", typical_range=(-5.0, 5.0),
    ),
    TargetMetricMetadata(
        metric="link_force_n", kind="plucker", unit="N",
        description="Axial force in specified link (+ tension / - compression).",
        requires_pose_context=True,
    ),
    TargetMetricMetadata(
        metric="kappa_a", kind="plucker", unit="-",
        description="Condition number of 6x6 Plucker equilibrium matrix.",
        requires_pose_context=True,
    ),
    TargetMetricMetadata(
        metric="on_plane", kind="geometry", unit="m",
        description="Signed distance of hardpoint to reference plane.",
        requires_reference_geometry=True,
    ),
    TargetMetricMetadata(
        metric="coplanar", kind="geometry", unit="m",
        description="Normalized scalar triple product of 4 hardpoints.",
    ),
    TargetMetricMetadata(
        metric="on_line", kind="geometry", unit="m",
        description="Perpendicular distance of hardpoint to reference line.",
        requires_reference_geometry=True,
    ),
    TargetMetricMetadata(
        metric="on_cylinder", kind="geometry", unit="m",
        description="Radial distance residual (r - R) to reference cylinder.",
        requires_reference_geometry=True,
    ),
    TargetMetricMetadata(
        metric="inside_cylinder", kind="geometry", unit="m",
        description="Signed radial clearance (r - R <= 0) inside reference cylinder.",
        requires_reference_geometry=True,
    ),
    TargetMetricMetadata(
        metric="distance", kind="geometry", unit="m",
        description="Euclidean distance between two hardpoints.",
    ),
    TargetMetricMetadata(
        metric="halfspace", kind="geometry", unit="m",
        description="Max(A*p - b) linear polytope margin (<= 0 feasible).",
    ),
    TargetMetricMetadata(
        metric="box", kind="geometry", unit="m",
        description="Max violation against axis-aligned box bounds.",
    ),
    TargetMetricMetadata(
        metric="segment_clearance", kind="geometry", unit="m",
        description="Minimum 3D clearance between two link segments minus radii.",
    ),
    TargetMetricMetadata(
        metric="ball_joint_cone", kind="geometry", unit="deg",
        description="Misalignment angle of link relative to nominal clevis axis.",
    ),
]

DEFAULT_SCALES: Dict[str, float] = {
    "anti_dive_pct": 10.0,
    "anti_lift_pct": 10.0,
    "anti_squat_pct": 10.0,
    "h_rc_m": 0.01,
    "rc_lat_offset_m": 0.01,
    "camber_deg": 0.5,
    "camber_gain_deg_per_m": 5.0,
    "camber_gain_roll_deg_per_deg": 0.2,
    "toe_deg": 0.5,
    "bump_steer_deg_per_m": 2.0,
    "caster_deg": 1.0,
    "kpi_deg": 1.0,
    "scrub_radius_m": 0.005,
    "mechanical_trail_m": 0.005,
    "ackermann_pct": 10.0,
    "mr_spring": 0.1,
    "mr_arb": 0.1,
    "mr_heave": 0.1,
    "svsa_length_m": 0.5,
    "svsa_height_m": 0.1,
    "roll_axis_inclination_deg": 1.0,
    "link_force_n": 500.0,
    "kappa_a": 10.0,
    "on_plane": 0.001,
    "coplanar": 0.001,
    "on_line": 0.001,
    "on_cylinder": 0.001,
    "inside_cylinder": 0.001,
    "distance": 0.005,
    "halfspace": 0.001,
    "box": 0.001,
    "segment_clearance": 0.002,
    "ball_joint_cone": 2.0,
}


def get_hardpoint_coords(
    hp_schema: Hardpoints3DSchema,
    corner_or_axle: str,
    hp_name: str,
) -> NDArray[np.float64]:
    """Return 3D coordinates in ISO 8855 meters for a hardpoint on FL/FR/RL/RR."""
    is_front = corner_or_axle in ("FL", "FR", "front_axle", "front_left")
    is_right = corner_or_axle in ("FR", "RR")
    axle = hp_schema.front_left if is_front else hp_schema.rear_left
    hp = getattr(axle, hp_name, None)
    if hp is None or not hp.defined or hp.coords_m is None:
        raise ValueError(f"Hardpoint '{hp_name}' on '{corner_or_axle}' is not defined.")
    c = hp.coords_m
    y_sgn = -1.0 if is_right else 1.0
    return np.array([float(c[0]), y_sgn * float(c[1]), float(c[2])], dtype=np.float64)


def parse_plane(defn: Dict[str, Any]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (point_on_plane, unit_normal) from {point, normal}, {p1, p2, p3}, or {a, b, c, d}."""
    if "point" in defn and "normal" in defn:
        p0 = np.asarray(defn["point"], dtype=np.float64)
        n = normalize(np.asarray(defn["normal"], dtype=np.float64))
        return p0, n
    if "p1" in defn and "p2" in defn and "p3" in defn:
        p1 = np.asarray(defn["p1"], dtype=np.float64)
        p2 = np.asarray(defn["p2"], dtype=np.float64)
        p3 = np.asarray(defn["p3"], dtype=np.float64)
        n = normalize(np.cross(p2 - p1, p3 - p1))
        return p1, n
    if all(k in defn for k in ("a", "b", "c", "d")):
        abc = np.array([defn["a"], defn["b"], defn["c"]], dtype=np.float64)
        norm_abc = float(np.linalg.norm(abc))
        n = abc / max(norm_abc, 1e-15)
        d = float(defn["d"]) / max(norm_abc, 1e-15)
        p0 = -d * n
        return p0, n
    raise ValueError(f"Invalid plane definition: {defn}")


def _segment_distance(
    p1: NDArray[np.float64], p2: NDArray[np.float64],
    p3: NDArray[np.float64], p4: NDArray[np.float64],
) -> float:
    """Exact minimum Euclidean distance between segments [p1, p2] and [p3, p4]."""
    u = p2 - p1
    v = p4 - p3
    w = p1 - p3
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    sc, sN, sD = 0.0, 0.0, D
    tc, tN, tD = 0.0, 0.0, D
    if D < 1e-12:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN, tD = e, c
        elif sN > sD:
            sN = sD
            tN, tD = e + b, c
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN, sD = -d, a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN, sD = (-d + b), a
    sc = 0.0 if abs(sN) < 1e-12 else sN / sD
    tc = 0.0 if abs(tN) < 1e-12 else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def _resolve_corner(corner_str: Optional[str]) -> CornerOrder:
    if corner_str in ("FL", "front_axle", None):
        return CornerOrder.FL
    if corner_str == "FR":
        return CornerOrder.FR
    if corner_str in ("RL", "rear_axle"):
        return CornerOrder.RL
    return CornerOrder.RR


def evaluate_condition(
    bundle: VehicleSSOTBundle,
    cond: ConditionSpec,
    refs: Dict[str, ReferenceGeometry],
) -> Tuple[float, float]:
    """Evaluate a single ConditionSpec, returning (actual_value, min_upright_sigma_min)."""
    ctx = cond.pose_context
    hp_schema = bundle.hardpoints_3d

    if cond.kind == "geometry":
        m = cond.metric
        c_str = cond.corner or "FL"
        if m == "on_plane":
            ref = refs[cond.reference_id]  # type: ignore[index]
            p0, n = parse_plane(ref.definition)
            p = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            return float(np.dot(n, p - p0)), 1.0
        if m == "coplanar":
            pts = [get_hardpoint_coords(hp_schema, c_str, h) for h in cond.hardpoints_involved]
            v1, v2, v3 = pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]
            cross = np.cross(v2, v3)
            denom = max(float(np.linalg.norm(cross)), 1e-12)
            return float(np.dot(v1, cross)) / denom, 1.0
        if m == "on_line":
            ref = refs[cond.reference_id]  # type: ignore[index]
            o = np.asarray(ref.definition["origin"], dtype=np.float64)
            d = normalize(np.asarray(ref.definition["direction"], dtype=np.float64))
            p = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            rel = p - o
            perp = rel - float(np.dot(rel, d)) * d
            return float(np.linalg.norm(perp)), 1.0
        if m in ("on_cylinder", "inside_cylinder"):
            ref = refs[cond.reference_id]  # type: ignore[index]
            ax0 = np.asarray(ref.definition["axis_origin"], dtype=np.float64)
            axd = normalize(np.asarray(ref.definition["axis_dir"], dtype=np.float64))
            rad = float(ref.definition["radius_m"])
            p = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            rel = p - ax0
            perp = rel - float(np.dot(rel, axd)) * axd
            return float(np.linalg.norm(perp)) - rad, 1.0
        if m in ("distance", "fixed_length"):
            p1 = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            p2 = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[1])
            return float(np.linalg.norm(p2 - p1)), 1.0
        if m == "halfspace":
            p = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            A = np.asarray(cond.params["A"], dtype=np.float64)
            b = np.asarray(cond.params["b"], dtype=np.float64)
            return float(np.max(A @ p - b)), 1.0
        if m == "box":
            p = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            bmin = np.asarray(cond.params["min_m"], dtype=np.float64)
            bmax = np.asarray(cond.params["max_m"], dtype=np.float64)
            return float(max(np.max(bmin - p), np.max(p - bmax))), 1.0
        if m == "segment_clearance":
            la = cond.params["link_a"]
            lb = cond.params["link_b"]
            p1 = get_hardpoint_coords(hp_schema, c_str, la[0])
            p2 = get_hardpoint_coords(hp_schema, c_str, la[1])
            p3 = get_hardpoint_coords(hp_schema, c_str, lb[0])
            p4 = get_hardpoint_coords(hp_schema, c_str, lb[1])
            ra = float(cond.params.get("radius_a_m", 0.0))
            rb = float(cond.params.get("radius_b_m", 0.0))
            return _segment_distance(p1, p2, p3, p4) - (ra + rb), 1.0
        if m == "ball_joint_cone":
            p1 = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[0])
            p2 = get_hardpoint_coords(hp_schema, c_str, cond.hardpoints_involved[1])
            v_link = normalize(p2 - p1)
            v_nom = normalize(np.asarray(cond.params["clevis_nominal_dir"], dtype=np.float64))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v_link, v_nom))))))
            return ang, 1.0
        raise ValueError(f"Unsupported geometry metric: {m}")

    # Physical KPIs or Plucker
    corner = _resolve_corner(cond.corner)
    is_front = corner in (CornerOrder.FL, CornerOrder.FR)
    model_l = build_corner_model(hp_schema, CornerOrder.FL if is_front else CornerOrder.RL)
    model_r = build_corner_model(hp_schema, CornerOrder.FR if is_front else CornerOrder.RR)

    if cond.kind == "plucker":
        st = solve_upright_6dof(
            model_l, ctx.heave_m, 0.0, z_target_mode=ctx.contact_mode
        )
        f_ext = np.asarray(ctx.ext_force_n or (0.0, 0.0, 1000.0), dtype=np.float64)
        m_ext = np.asarray(ctx.ext_moment_nm or (0.0, 0.0, 0.0), dtype=np.float64)
        eq = solve_plucker_equilibrium(model_l, st, f_ext, m_ext)
        if cond.metric == "kappa_a":
            return eq.condition_number_kappa, st.sigma_min
        if cond.metric == "link_force_n":
            link_name = str(cond.params.get("link", "pushrod"))
            return float(eq.axial_forces_n[link_name]), st.sigma_min
        raise ValueError(f"Unsupported plucker metric: {cond.metric}")

    # KPI evaluation
    m = cond.metric
    if m == "ackermann_pct":
        pt = solve_kinematics_point(
            bundle,
            KinematicsPointRequest(
                vehicle_id=bundle.manifest.vehicle_id,
                heave_m=ctx.heave_m,
                roll_rad=ctx.roll_rad,
                pitch_rad=ctx.pitch_rad,
                steer_wheel_rad=ctx.steer_rad * bundle.steering.steering_ratio,
                contact_mode=ContactMode(ctx.contact_mode),
            ),
        )
        fl = pt.state.corners[CornerOrder.FL]
        fr = pt.state.corners[CornerOrder.FR]
        ack = compute_ackermann_pct(
            fl.toe_rad, fr.toe_rad, hp_schema.wheelbase_m, hp_schema.track_front_m
        )
        return ack, min(fl.sigma_min or 1.0, fr.sigma_min or 1.0)

    if m == "roll_axis_inclination_deg":
        k_fl = compute_corner_kpis(bundle, model_l, solve_upright_6dof(model_l, 0.0, 0.0), 0.0, 0.0)
        k_fr = compute_corner_kpis(bundle, model_r, solve_upright_6dof(model_r, 0.0, 0.0), 0.0, 0.0)
        m_rl = build_corner_model(hp_schema, CornerOrder.RL)
        m_rr = build_corner_model(hp_schema, CornerOrder.RR)
        k_rl = compute_corner_kpis(bundle, m_rl, solve_upright_6dof(m_rl, 0.0, 0.0), 0.0, 0.0)
        k_rr = compute_corner_kpis(bundle, m_rr, solve_upright_6dof(m_rr, 0.0, 0.0), 0.0, 0.0)
        _, z_rc_f = compute_axle_roll_center(k_fl, k_fr)
        _, z_rc_r = compute_axle_roll_center(k_rl, k_rr)
        return math.degrees(math.atan2(z_rc_r - z_rc_f, hp_schema.wheelbase_m)), 1.0

    # Single-axle / single-corner solve
    st_l = solve_upright_6dof(model_l, ctx.heave_m, 0.0, z_target_mode=ctx.contact_mode)
    st_r = solve_upright_6dof(model_r, ctx.heave_m, 0.0, z_target_mode=ctx.contact_mode)
    k_l = compute_corner_kpis(bundle, model_l, st_l, ctx.heave_m, 0.0)
    k_r = compute_corner_kpis(bundle, model_r, st_r, ctx.heave_m, 0.0)
    sigma_min = min(st_l.sigma_min, st_r.sigma_min)

    if m in ("h_rc_m", "rc_lat_offset_m"):
        y_rc, z_rc = compute_axle_roll_center(k_l, k_r)
        return (z_rc if m == "h_rc_m" else y_rc), sigma_min
    if m == "camber_gain_roll_deg_per_deg":
        half_t = 0.5 * (hp_schema.track_front_m if is_front else hp_schema.track_rear_m)
        eps_r = 1e-3
        st_p = solve_upright_6dof(model_l, ctx.heave_m - half_t * eps_r, 0.0)
        st_m = solve_upright_6dof(model_l, ctx.heave_m + half_t * eps_r, 0.0)
        kp = compute_corner_kpis(bundle, model_l, st_p, ctx.heave_m - half_t * eps_r, 0.0)
        km = compute_corner_kpis(bundle, model_l, st_m, ctx.heave_m + half_t * eps_r, 0.0)
        return (kp["camber_rad"] - km["camber_rad"]) / (2.0 * eps_r), sigma_min
    if m in ("svsa_length_m", "svsa_height_m"):
        slope = k_l["vx_over_vz"]
        # Wheel center side-view instant center radius estimate
        wb_half = 0.5 * hp_schema.wheelbase_m
        z_wc = float(st_l.wheel_center[2])
        sv_len = wb_half if abs(slope) < 1e-6 else abs(z_wc / slope)
        sv_h = z_wc + slope * sv_len
        return (sv_len if m == "svsa_length_m" else sv_h), sigma_min

    deg_map = {
        "camber_deg": math.degrees(k_l["camber_rad"]),
        "camber_gain_deg_per_m": math.degrees(k_l["camber_gain_rad_per_m"]),
        "toe_deg": math.degrees(k_l["toe_rad"]),
        "bump_steer_deg_per_m": math.degrees(k_l["bump_steer_rad_per_m"]),
        "caster_deg": math.degrees(k_l["caster_rad"]),
        "kpi_deg": math.degrees(k_l["kpi_rad"]),
    }
    if m in deg_map:
        return deg_map[m], sigma_min
    if m in k_l:
        return float(k_l[m]), sigma_min
    if m == "mr_arb":
        return float(k_l["mr_spring"]), sigma_min
    if m == "mr_heave":
        return float(k_l["mr_spring"]), sigma_min

    raise ValueError(f"Unsupported KPI metric: {m}")

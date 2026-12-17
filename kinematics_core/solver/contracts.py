"""Typed contracts and execution entrypoints for 6-DOF upright, pushrod-rocker, and Plucker 6x6 solver."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.frames.conventions import CANONICAL_CORNERS, CornerOrder
from kinematics_core.schemas.compliance import ComplianceMode
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.solver.geometry import normalize
from kinematics_core.solver.plucker import solve_plucker_equilibrium
from kinematics_core.solver.upright_6dof import (
    CornerModel3D,
    UprightSolveState,
    build_corner_model,
    compute_ift_pose_derivatives_u,
    solve_upright_6dof,
)

Vec3 = Tuple[float, float, float]


class KinematicsModelLevel(str, Enum):
    RIGID = "rigid"
    ELASTOKINEMATIC = "elastokinematic"
    COUPLED_DYNAMIC = "coupled_dynamic"


class ContactMode(str, Enum):
    WHEEL_CENTER = "wheel_center"
    RIGID_CONTACT_PATCH = "rigid_contact_patch"
    TIRE_BOTTOM_PLANE = "tire_bottom_plane"


class CornerPose(BaseModel):
    """Solved 3D pose and key points for one corner in ISO 8855 (m, rad)."""

    model_config = ConfigDict(extra="forbid")

    corner: CornerOrder
    wheel_travel_m: float
    steer_rack_m: float
    camber_rad: float
    toe_rad: float
    wheel_center_m: Vec3
    contact_patch_m: Vec3
    lbj_m: Vec3
    ubj_m: Vec3
    tie_outer_m: Vec3
    pushrod_wishbone_m: Optional[Vec3] = None
    pushrod_rocker_m: Optional[Vec3] = None
    rocker_angle_rad: Optional[float] = None
    spring_stroke_m: Optional[float] = None
    heave_stroke_m: Optional[float] = None
    roll_stroke_m: Optional[float] = None
    wheel_axis_dir: Optional[Vec3] = None
    kingpin_axis_dir: Optional[Vec3] = None
    lca_front_m: Optional[Vec3] = None
    lca_rear_m: Optional[Vec3] = None
    uca_front_m: Optional[Vec3] = None
    uca_rear_m: Optional[Vec3] = None
    tie_inner_m: Optional[Vec3] = None
    rocker_pivot_m: Optional[Vec3] = None
    rocker_axis_p1_m: Optional[Vec3] = None
    damper_rocker_m: Optional[Vec3] = None
    damper_chassis_m: Optional[Vec3] = None
    arb_link_rocker_m: Optional[Vec3] = None
    arb_arm_tip_m: Optional[Vec3] = None
    arb_chassis_piv_m: Optional[Vec3] = None
    closure_residual_m: float = Field(ge=0.0)
    converged: bool = True
    sigma_min: Optional[float] = None
    kappa_j: Optional[float] = None
    reason: Optional[str] = None


class VehicleKinematicState(BaseModel):
    """Full 4-corner solved kinematic state."""

    model_config = ConfigDict(extra="forbid")

    heave_m: float
    roll_rad: float
    pitch_rad: float
    steer_wheel_rad: float
    corners: Dict[CornerOrder, CornerPose]
    auxiliary_geometry: Dict[str, Any] = Field(default_factory=dict)


class KinematicsPointRequest(BaseModel):
    """Single-point 3D kinematic solve request."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    contact_mode: ContactMode = ContactMode.RIGID_CONTACT_PATCH
    heave_m: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    steer_wheel_rad: float = 0.0
    hardpoints_override: Optional[Hardpoints3DSchema] = None
    tire_forces_n: Optional[Dict[CornerOrder, Tuple[float, float, float]]] = None
    tire_moments_nm: Optional[Dict[CornerOrder, Tuple[float, float, float]]] = None


class KinematicsPointResult(BaseModel):
    """Single-point 3D kinematic solve response."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    model_level: KinematicsModelLevel
    state: VehicleKinematicState
    converged: bool
    iterations: int
    max_residual_m: float = Field(ge=0.0)


class LinkForcesResult(BaseModel):
    """6x6 Plucker internal link axial forces (+ tension / - compression) and rocker reactions."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    corner: CornerOrder
    axial_forces_n: Dict[str, float]
    unit_vectors: Dict[str, Vec3] = Field(default_factory=dict)
    spring_force_n: float
    heave_force_n: float = 0.0
    rocker_reaction_n: Vec3
    rocker_moment_nm: Vec3
    equilibrium_residual: float = Field(ge=0.0)
    condition_number_kappa: float = Field(gt=0.0)


class KinematicsSolverProtocol(Protocol):
    """Protocol for Phase 1 exact 3D Newton-Raphson + Plucker solver."""

    def solve_point(
        self, bundle: VehicleSSOTBundle, request: KinematicsPointRequest
    ) -> KinematicsPointResult: ...

    def solve_forces(
        self, bundle: VehicleSSOTBundle, request: KinematicsPointRequest
    ) -> List[LinkForcesResult]: ...


def _static_wheel_spin_outward(
    static_camber_rad: float,
    static_toe_rad: float,
    is_right: bool,
) -> np.ndarray:
    """Outward-pointing wheel spin axis unit vector in ISO 8855."""
    # Vehicle convention: camber < 0 top inward -> outward axis tilts +z (-sin(camber))
    # Toe > 0 toe-in -> front (+x) points inward -> outward axis has +x component (+sin(toe))
    y_sgn = -1.0 if is_right else 1.0
    sx = math.sin(static_toe_rad)
    sy = y_sgn * math.cos(static_toe_rad) * math.cos(static_camber_rad)
    sz = -math.sin(static_camber_rad)
    return normalize(np.array([sx, sy, sz], dtype=np.float64))


def extract_camber_toe_rad(
    R_u: np.ndarray,
    static_camber_rad: float,
    static_toe_rad: float,
    is_right: bool,
) -> Tuple[float, float]:
    """Extract vehicle-convention (camber_rad, toe_rad) from upright rotation matrix R_u."""
    s0 = _static_wheel_spin_outward(static_camber_rad, static_toe_rad, is_right)
    s = normalize(R_u @ s0)
    camber_rad = -math.asin(max(-1.0, min(1.0, float(s[2]))))
    y_sgn = -1.0 if is_right else 1.0
    toe_rad = math.atan2(float(s[0]), y_sgn * float(s[1]))
    return camber_rad, toe_rad


def _static_angles_for_corner(bundle: VehicleSSOTBundle, is_front: bool) -> Tuple[float, float]:
    susp = bundle.suspension.model_dump()
    if is_front:
        c_deg = float(susp.get("static_camber_front_deg", 0.0))
        t_deg = float(susp.get("toe_front_deg", susp.get("static_toe_front_deg", 0.0)))
    else:
        c_deg = float(susp.get("static_camber_rear_deg", 0.0))
        t_deg = float(susp.get("toe_rear_deg", susp.get("static_toe_rear_deg", 0.0)))
    return math.radians(c_deg), math.radians(t_deg)


def _compute_corner_inputs(
    bundle: VehicleSSOTBundle,
    corner: CornerOrder,
    heave_m: float,
    roll_rad: float,
    pitch_rad: float,
    steer_wheel_rad: float,
    front_rack_gain_rad_per_m: float,
) -> Tuple[float, float]:
    is_front = corner in (CornerOrder.FL, CornerOrder.FR)
    is_right = corner in (CornerOrder.FR, CornerOrder.RR)
    half_wb = 0.5 * bundle.hardpoints_3d.wheelbase_m
    half_track = 0.5 * (
        bundle.hardpoints_3d.track_front_m if is_front else bundle.hardpoints_3d.track_rear_m
    )

    # Heave > 0 = bump; roll > 0 = right down (right bump, left droop); pitch > 0 = nose down (front bump)
    z_pitch = (half_wb if is_front else -half_wb) * math.sin(pitch_rad)
    z_roll = (half_track if is_right else -half_track) * math.sin(roll_rad)
    z_w = heave_m + z_pitch + z_roll

    d_rack = 0.0
    if is_front and abs(steer_wheel_rad) > 0.0:
        delta_road_rad = steer_wheel_rad / bundle.steering.steering_ratio
        d_rack = delta_road_rad / front_rack_gain_rad_per_m
    return z_w, d_rack


def _front_rack_gain_rad_per_m(
    bundle: VehicleSSOTBundle, hp_schema: Optional[Hardpoints3DSchema] = None
) -> float:
    """Exact static steering sensitivity d(toe_FL)/d(d_rack) via IFT."""
    model_fl = build_corner_model(hp_schema or bundle.hardpoints_3d, CornerOrder.FL)
    st0 = solve_upright_6dof(model_fl, 0.0, 0.0)
    _, dxi_ddrack = compute_ift_pose_derivatives_u(model_fl, st0)
    # Angular velocity d(theta)/d(d_rack) = dxi_ddrack[3:6]; yaw is z-component (+z = left turn)
    # For FL: +z rotation turns front (+x) toward left (+y), which is negative toe_FL.
    # Road steer left > 0 corresponds to d(theta_z)/d(d_rack).
    gain = float(dxi_ddrack[5])
    if abs(gain) < 1e-6:
        raise ValueError("Degenerate steering rack kinematics: d(steer)/d(d_rack) ~ 0")
    return gain


def _to_vec3(arr: Optional[np.ndarray]) -> Optional[Vec3]:
    if arr is None:
        return None
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def solve_kinematics_point(
    bundle: VehicleSSOTBundle, request: KinematicsPointRequest
) -> KinematicsPointResult:
    """Solve 6-DOF upright + pushrod-rocker closure for all 4 corners."""
    if request.model_level == KinematicsModelLevel.COUPLED_DYNAMIC:
        raise NotImplementedError("Fase 2: coupled_dynamic pendiente de integrar con CasADi/MF6.2")
    if request.model_level == KinematicsModelLevel.ELASTOKINEMATIC:
        if bundle.compliance.mode != ComplianceMode.ELASTOKINEMATIC:
            raise ValueError(
                "Elastokinematic mode requested, but compliance.json has mode='rigid_only'."
            )

    hp_schema = request.hardpoints_override or bundle.hardpoints_3d
    rack_gain = (
        _front_rack_gain_rad_per_m(bundle, hp_schema)
        if abs(request.steer_wheel_rad) > 0.0
        else 1.0
    )
    corners_out: Dict[CornerOrder, CornerPose] = {}
    all_converged = True
    max_iters = 0
    max_res = 0.0

    for corner in CANONICAL_CORNERS:
        is_front = corner in (CornerOrder.FL, CornerOrder.FR)
        is_right = corner in (CornerOrder.FR, CornerOrder.RR)
        model: CornerModel3D = build_corner_model(hp_schema, corner)
        z_w, d_rack = _compute_corner_inputs(
            bundle,
            corner,
            request.heave_m,
            request.roll_rad,
            request.pitch_rad,
            request.steer_wheel_rad,
            rack_gain,
        )
        st: UprightSolveState = solve_upright_6dof(
            model, z_w, d_rack, z_target_mode=request.contact_mode.value
        )
        c0, t0 = _static_angles_for_corner(bundle, is_front)
        camber_rad, toe_rad = extract_camber_toe_rad(st.R_u, c0, t0, is_right)
        s_out = normalize(st.R_u @ _static_wheel_spin_outward(c0, t0, is_right))
        kp_dir = normalize(st.ubj - st.lbj)

        if request.model_level == KinematicsModelLevel.ELASTOKINEMATIC:
            f_ext = (
                np.array(request.tire_forces_n[corner], dtype=np.float64)
                if request.tire_forces_n and corner in request.tire_forces_n
                else np.zeros(3, dtype=np.float64)
            )
            m_ext = (
                np.array(request.tire_moments_nm[corner], dtype=np.float64)
                if request.tire_moments_nm and corner in request.tire_moments_nm
                else np.zeros(3, dtype=np.float64)
            )
            c_mat = np.array(
                (bundle.compliance.front if is_front else bundle.compliance.rear).matrix_6x6,
                dtype=np.float64,
            )
            deflection = c_mat @ np.concatenate([f_ext, m_ext])
            camber_rad += float(deflection[3]) * (-1.0 if not is_right else 1.0)
            toe_rad += float(deflection[5]) * (-1.0 if not is_right else 1.0)

        all_converged = all_converged and st.converged
        max_iters = max(max_iters, st.iterations)
        max_res = max(max_res, st.residual_inf_m)

        corners_out[corner] = CornerPose(
            corner=corner,
            wheel_travel_m=z_w,
            steer_rack_m=d_rack,
            camber_rad=camber_rad,
            toe_rad=toe_rad,
            wheel_center_m=_to_vec3(st.wheel_center),  # type: ignore[arg-type]
            contact_patch_m=_to_vec3(st.contact_patch),  # type: ignore[arg-type]
            lbj_m=_to_vec3(st.lbj),  # type: ignore[arg-type]
            ubj_m=_to_vec3(st.ubj),  # type: ignore[arg-type]
            tie_outer_m=_to_vec3(st.tie_outer),  # type: ignore[arg-type]
            pushrod_wishbone_m=_to_vec3(st.pr_wb),
            pushrod_rocker_m=_to_vec3(st.pr_rck),
            rocker_angle_rad=st.rocker_angle_rad,
            spring_stroke_m=st.spring_stroke_m,
            heave_stroke_m=st.heave_stroke_m,
            roll_stroke_m=st.roll_stroke_m,
            wheel_axis_dir=_to_vec3(s_out),
            kingpin_axis_dir=_to_vec3(kp_dir),
            lca_front_m=_to_vec3(model.lca_front),
            lca_rear_m=_to_vec3(model.lca_rear),
            uca_front_m=_to_vec3(model.uca_front),
            uca_rear_m=_to_vec3(model.uca_rear),
            tie_inner_m=_to_vec3(st.tie_inner_shifted),
            rocker_pivot_m=_to_vec3(model.rck_piv),
            rocker_axis_p1_m=_to_vec3(model.rck_axi),
            damper_rocker_m=_to_vec3(st.dm_rck),
            damper_chassis_m=_to_vec3(model.dm_chas),
            arb_link_rocker_m=_to_vec3(st.arb_rck),
            arb_arm_tip_m=_to_vec3(model.arb_tip_0),
            arb_chassis_piv_m=_to_vec3(model.arb_piv),
            closure_residual_m=st.residual_inf_m,
            converged=st.converged,
            sigma_min=st.sigma_min,
            kappa_j=st.kappa_j,
            reason=st.reason,
        )

    aux_geom = {
        "frame": "iso_8855",
        "contact_mode": request.contact_mode.value,
        "wheelbase_m": hp_schema.wheelbase_m,
        "track_front_m": hp_schema.track_front_m,
        "track_rear_m": hp_schema.track_rear_m,
    }

    return KinematicsPointResult(
        vehicle_id=bundle.manifest.vehicle_id,
        model_level=request.model_level,
        state=VehicleKinematicState(
            heave_m=request.heave_m,
            roll_rad=request.roll_rad,
            pitch_rad=request.pitch_rad,
            steer_wheel_rad=request.steer_wheel_rad,
            corners=corners_out,
            auxiliary_geometry=aux_geom,
        ),
        converged=all_converged,
        iterations=max_iters,
        max_residual_m=max_res,
    )


def solve_link_forces(
    bundle: VehicleSSOTBundle, request: KinematicsPointRequest
) -> List[LinkForcesResult]:
    """Solve 6x6 Plucker internal link force equilibrium and rocker bearing reactions."""
    if request.model_level == KinematicsModelLevel.COUPLED_DYNAMIC:
        raise NotImplementedError("Fase 2: coupled_dynamic pendiente de integrar con CasADi/MF6.2")

    hp_schema = request.hardpoints_override or bundle.hardpoints_3d
    rack_gain = (
        _front_rack_gain_rad_per_m(bundle, hp_schema)
        if abs(request.steer_wheel_rad) > 0.0
        else 1.0
    )
    results: List[LinkForcesResult] = []

    for corner in CANONICAL_CORNERS:
        model = build_corner_model(hp_schema, corner)
        z_w, d_rack = _compute_corner_inputs(
            bundle,
            corner,
            request.heave_m,
            request.roll_rad,
            request.pitch_rad,
            request.steer_wheel_rad,
            rack_gain,
        )
        st = solve_upright_6dof(
            model, z_w, d_rack, z_target_mode=request.contact_mode.value
        )
        f_ext = (
            np.array(request.tire_forces_n[corner], dtype=np.float64)
            if request.tire_forces_n and corner in request.tire_forces_n
            else np.zeros(3, dtype=np.float64)
        )
        m_ext = (
            np.array(request.tire_moments_nm[corner], dtype=np.float64)
            if request.tire_moments_nm and corner in request.tire_moments_nm
            else np.zeros(3, dtype=np.float64)
        )
        eq = solve_plucker_equilibrium(model, st, f_ext, m_ext)
        results.append(
            LinkForcesResult(
                vehicle_id=bundle.manifest.vehicle_id,
                corner=corner,
                axial_forces_n=eq.axial_forces_n,
                unit_vectors=eq.unit_vectors,
                spring_force_n=eq.spring_force_n,
                heave_force_n=eq.heave_force_n,
                rocker_reaction_n=eq.rocker_reaction_n,
                rocker_moment_nm=eq.rocker_moment_nm,
                equilibrium_residual=eq.equilibrium_residual,
                condition_number_kappa=eq.condition_number_kappa,
            )
        )

    return results

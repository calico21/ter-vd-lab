"""Typed contracts for 6-DOF upright, pushrod-rocker, heave+roll, and Plucker 6x6 solver."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Protocol, Tuple

from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.subsystems import VehicleSSOTBundle

Vec3 = Tuple[float, float, float]


class KinematicsModelLevel(str, Enum):
    RIGID = "rigid"
    ELASTOKINEMATIC = "elastokinematic"
    COUPLED_DYNAMIC = "coupled_dynamic"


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
    closure_residual_m: float = Field(ge=0.0)


class VehicleKinematicState(BaseModel):
    """Full 4-corner solved kinematic state."""

    model_config = ConfigDict(extra="forbid")

    heave_m: float
    roll_rad: float
    pitch_rad: float
    steer_wheel_rad: float
    corners: Dict[CornerOrder, CornerPose]


class KinematicsPointRequest(BaseModel):
    """Single-point 3D kinematic solve request."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    heave_m: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    steer_wheel_rad: float = 0.0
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


class LinkForcesResult(BaseModel):
    """6x6 Plucker internal link axial forces and rocker reactions."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    corner: CornerOrder
    axial_forces_n: Dict[str, float]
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


def solve_kinematics_point(
    bundle: VehicleSSOTBundle, request: KinematicsPointRequest
) -> KinematicsPointResult:
    """Solve 6-DOF upright + pushrod-rocker + decoupled heave/roll closure."""
    raise NotImplementedError("Fase 1: pendiente de implementar solver geométrico exacto")


def solve_link_forces(
    bundle: VehicleSSOTBundle, request: KinematicsPointRequest
) -> List[LinkForcesResult]:
    """Solve 6x6 Plucker internal link force equilibrium and condition number kappa(A)."""
    raise NotImplementedError("Fase 1: pendiente de implementar solver geométrico exacto")

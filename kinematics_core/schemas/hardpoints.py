"""3D Double-Wishbone + Pushrod/Pullrod/Decoupled Hardpoints Schema (ISO 8855, meters)."""

from __future__ import annotations

from enum import Enum
from typing import Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kinematics_core.frames.conventions import FrameId
from kinematics_core.schemas.provenance import Provenance


Point3DM = Tuple[float, float, float]


class SymmetryRule(str, Enum):
    MIRROR_Y = "mirror_y"   # Y_R = -Y_L in ISO 8855 (+Y left)
    EXPLICIT = "explicit"   # Left and right points defined independently


class ActuationTopology(str, Enum):
    PUSHROD_COILOVER = "pushrod_coilover"
    PULLROD_COILOVER = "pullrod_coilover"
    DECOUPLED_HEAVE_ROLL = "decoupled_heave_roll"
    UNSPECIFIED = "unspecified"


class Hardpoint3D(BaseModel):
    """Single 3D hardpoint in ISO 8855 meters; `defined=False` allows honest null coordinates."""

    model_config = ConfigDict(extra="forbid")

    defined: bool = True
    coords_m: Optional[Point3DM] = Field(
        default=None,
        description="Coordinates [x, y, z] in meters, ISO 8855 (+X fwd, +Y left, +Z up).",
    )
    provenance: Provenance = Provenance.CAD_NOMINAL
    source: Optional[str] = None

    @model_validator(mode="after")
    def _check_defined_consistency(self) -> "Hardpoint3D":
        if self.defined and self.coords_m is None:
            raise ValueError("Hardpoint with defined=True must provide coords_m")
        if not self.defined and self.coords_m is not None:
            raise ValueError("Hardpoint with defined=False must have coords_m=None")
        return self


class AxleHardpoints3D(BaseModel):
    """Hardpoints for one axle (left reference side; right mirrored unless EXPLICIT)."""

    model_config = ConfigDict(extra="forbid")

    defined: bool = False
    actuation_topology: ActuationTopology = ActuationTopology.UNSPECIFIED
    pushrod_attachment: Optional[str] = Field(
        default=None,
        description="Attachment body/link (e.g. 'lower_wishbone', 'upper_wishbone', 'upright').",
    )

    # Double-wishbone + upright + steering
    lca_front: Optional[Hardpoint3D] = None
    lca_rear: Optional[Hardpoint3D] = None
    lbj: Optional[Hardpoint3D] = None
    uca_front: Optional[Hardpoint3D] = None
    uca_rear: Optional[Hardpoint3D] = None
    ubj: Optional[Hardpoint3D] = None
    tie_inner: Optional[Hardpoint3D] = None
    tie_outer: Optional[Hardpoint3D] = None
    wheel_center: Optional[Hardpoint3D] = None
    contact_patch: Optional[Hardpoint3D] = None

    # Actuation: pushrod/pullrod -> rocker -> coilover / decoupled heave+roll + ARB
    pushrod_wishbone: Optional[Hardpoint3D] = None
    pushrod_rocker: Optional[Hardpoint3D] = None
    rocker_pivot: Optional[Hardpoint3D] = None
    rocker_axis_p1: Optional[Hardpoint3D] = None
    damper_rocker: Optional[Hardpoint3D] = None
    damper_chassis: Optional[Hardpoint3D] = None
    arb_link_rocker: Optional[Hardpoint3D] = None
    arb_arm_tip: Optional[Hardpoint3D] = None
    arb_chassis_piv: Optional[Hardpoint3D] = None

    # Decoupled heave + roll optional points
    heave_rocker_pnt: Optional[Hardpoint3D] = None
    heave_chassis_pnt: Optional[Hardpoint3D] = None
    roll_rocker_pnt: Optional[Hardpoint3D] = None
    roll_chassis_pnt: Optional[Hardpoint3D] = None

    # Optional explicit right-side overrides when symmetry_rule == EXPLICIT
    right_overrides_m: Dict[str, Point3DM] = Field(default_factory=dict)


class Hardpoints3DSchema(BaseModel):
    """Complete `hardpoints_3d.json` schema in ISO 8855 meters."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    frame: FrameId = FrameId.ISO_8855
    origin_description: str = "front_axle_ground_centerline"
    units: str = Field(default="m", pattern=r"^m$")
    symmetry_rule: SymmetryRule = SymmetryRule.MIRROR_Y
    wheelbase_m: float = Field(gt=0.5, lt=4.0)
    track_front_m: float = Field(gt=0.5, lt=2.5)
    track_rear_m: float = Field(gt=0.5, lt=2.5)
    nominal_wheel_radius_m: float = Field(gt=0.1, lt=0.6)
    front_left: AxleHardpoints3D = Field(default_factory=AxleHardpoints3D)
    rear_left: AxleHardpoints3D = Field(default_factory=AxleHardpoints3D)
    notes: Optional[str] = None

"""Packaging & manufacturing constraints schema (`packaging_constraints.json`)."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.schemas.provenance import Provenance

Vec3 = Tuple[float, float, float]


class ToleranceClass(str, Enum):
    CNC = "cnc"
    INSERT = "insert"
    WELDED = "welded"


class HalfspacePolytopeConstraint(BaseModel):
    """Linear polytope A * p <= b in ISO 8855 meters for a target hardpoint."""

    model_config = ConfigDict(extra="forbid")

    id: str
    hardpoint: str
    A: List[List[float]]
    b: List[float]
    provenance: Provenance = Provenance.CAD_NOMINAL
    notes: Optional[str] = None


class CylinderEnvelopeConstraint(BaseModel):
    """Cylindrical or frustum keep-in/keep-out envelope (e.g. 10-inch rim barrel, brake caliper)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    target: str
    axis_origin_m: Vec3
    axis_dir: Vec3
    radius_min_m: float = Field(ge=0.0)
    radius_max_m: float = Field(gt=0.0)
    radius_end_m: Optional[float] = Field(default=None, gt=0.0, description="Optional frustum end radius.")
    axial_min_m: float
    axial_max_m: float
    keep_inside: bool = True
    provenance: Provenance = Provenance.CAD_NOMINAL


class SphereKeepoutConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    target: str
    center_m: Vec3
    radius_m: float = Field(gt=0.0)
    provenance: Provenance = Provenance.CAD_NOMINAL


class SdfMeshRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    defined: bool = False
    mesh_path: Optional[str] = None
    sdf_grid_path: Optional[str] = None
    provenance: Provenance = Provenance.CAD_NOMINAL


class SegmentClearanceConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    link_a: Tuple[str, str]
    link_b: Tuple[str, str]
    radius_a_m: float = Field(ge=0.0)
    radius_b_m: float = Field(ge=0.0)
    min_clearance_m: float = Field(ge=0.0)
    provenance: Provenance = Provenance.CAD_NOMINAL


class BallJointConeConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    joint_hardpoint: str
    clevis_nominal_dir: Vec3
    max_angle_deg: float = Field(gt=0.0, le=90.0)
    provenance: Provenance = Provenance.CAD_NOMINAL


class SymmetryLinkConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    hardpoints: List[str]
    plane: str = "y_mirror"
    provenance: Provenance = Provenance.CAD_NOMINAL


class CoplanarityGroupConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    hardpoints: List[str]
    tolerance_m: float = Field(default=1e-4, ge=0.0)
    provenance: Provenance = Provenance.CAD_NOMINAL


class ManufacturingToleranceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hardpoint: str
    sigma_xyz_m: Vec3 = (0.0005, 0.0005, 0.0005)
    tolerance_class: ToleranceClass = ToleranceClass.CNC
    provenance: Provenance = Provenance.ESTIMATED


class PackagingConstraintsSchema(BaseModel):
    """Complete `packaging_constraints.json` SSOT schema."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    defined: bool = False
    halfspace_polytopes: List[HalfspacePolytopeConstraint] = Field(default_factory=list)
    cylinder_envelopes: List[CylinderEnvelopeConstraint] = Field(default_factory=list)
    sphere_keepouts: List[SphereKeepoutConstraint] = Field(default_factory=list)
    sdf_mesh_ref: SdfMeshRef = Field(default_factory=SdfMeshRef)
    segment_clearances: List[SegmentClearanceConstraint] = Field(default_factory=list)
    ball_joint_cones: List[BallJointConeConstraint] = Field(default_factory=list)
    symmetry_links: List[SymmetryLinkConstraint] = Field(default_factory=list)
    coplanarity_groups: List[CoplanarityGroupConstraint] = Field(default_factory=list)
    manufacturing_tolerances: List[ManufacturingToleranceSpec] = Field(default_factory=list)
    notes: Optional[str] = None

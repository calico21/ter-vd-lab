"""Pydantic v2 schemas for Target / Constraint Inverse Kinematics & Geometry Solver."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.provenance import Provenance

Vec3 = Tuple[float, float, float]


class ReferenceGeometryType(str, Enum):
    PLANE = "plane"
    LINE = "line"
    CYLINDER = "cylinder"


class ReferenceGeometry(BaseModel):
    """Named geometric reference entity (plane, line, or cylinder) in ISO 8855 (m)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: Optional[str] = None
    type: ReferenceGeometryType
    definition: Dict[str, Any] = Field(
        description=(
            "Plane: {point, normal} or {p1, p2, p3} or {a, b, c, d}; "
            "Line: {origin, direction}; Cylinder: {axis_origin, axis_dir, radius_m}."
        )
    )
    provenance: Provenance = Provenance.CAD_NOMINAL


class FreeVariableSpec(BaseModel):
    """Free design variable (hardpoint + allowed axes + bounds in mm relative to nominal)."""

    model_config = ConfigDict(extra="forbid")

    corner: Literal["FL", "FR", "RL", "RR", "front_axle", "rear_axle"] = "front_axle"
    hardpoint: str
    axes: List[Literal["x", "y", "z"]] = Field(default_factory=lambda: ["x", "y", "z"])
    symmetry_mirror_y: bool = True
    bounds_mm: Dict[Literal["x", "y", "z"], Tuple[float, float]] = Field(default_factory=dict)
    step_weight: float = Field(default=1.0, gt=0.0)
    fixed_manifold: Optional[Literal["plane", "line"]] = None
    manifold_ref_id: Optional[str] = None


class PoseContext(BaseModel):
    """Pose & load context at which a condition is evaluated."""

    model_config = ConfigDict(extra="forbid")

    heave_m: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    steer_rad: float = 0.0
    contact_mode: Literal["wheel_center", "rigid_contact_patch", "tire_bottom_plane"] = (
        "rigid_contact_patch"
    )
    ext_force_n: Optional[Vec3] = None
    ext_moment_nm: Optional[Vec3] = None


class ConditionSpec(BaseModel):
    """Physical KPI, geometric membership, or Plucker load condition."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: Optional[str] = None
    kind: Literal["kpi", "geometry", "plucker"]
    metric: str
    corner: Optional[Literal["FL", "FR", "RL", "RR", "front_axle", "rear_axle"]] = "FL"
    hardpoints_involved: List[str] = Field(default_factory=list)
    operator: Literal["==", "<=", ">=", "between"] = "=="
    target: Union[float, Tuple[float, float]] = 0.0
    scale: Optional[float] = Field(default=None, gt=0.0)
    hard: bool = True
    weight: float = Field(default=1.0, ge=0.0)
    pose_context: PoseContext = Field(default_factory=PoseContext)
    reference_id: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class TargetSolveRequest(BaseModel):
    """Request payload for inverse hardpoint / target constraint solving."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    hardpoints_override: Optional[Hardpoints3DSchema] = None
    free_variables: List[FreeVariableSpec]
    conditions: List[ConditionSpec]
    mode: Literal["min_perturbation", "best_compromise_lsq", "feasibility_restoration"] = (
        "min_perturbation"
    )
    multi_start: int = Field(default=1, ge=1, le=16)
    max_iters: int = Field(default=200, ge=10, le=2000)
    tol: float = Field(default=1e-8, gt=0.0, le=1e-2)
    reference_geometries: List[ReferenceGeometry] = Field(default_factory=list)
    trace_iso_curve: bool = False
    iso_curve_points: int = Field(default=31, ge=5, le=101)
    compute_sensitivity: bool = False


class ConditionEvaluationResult(BaseModel):
    """Per-condition evaluation result after solving."""

    model_config = ConfigDict(extra="forbid")

    id: str
    metric: str
    operator: str
    actual: float
    target: Union[float, Tuple[float, float]]
    residual: float
    normalized_residual: float
    slack: float = 0.0
    lagrange_multiplier: float = 0.0
    active: bool = False
    passed: bool = False


class TargetSolveResponse(BaseModel):
    """Complete result from `target_solver` including conflict diagnosis and iso-curve."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    converged: bool
    feasible: bool
    dof_free: int
    num_equalities: int
    dof_surplus: int
    rank_status: Literal["underdetermined", "square", "overdetermined", "rank_deficient"]
    solve_time_ms: float
    iterations: int
    solver_backend: str
    min_upright_sigma_min: float = 0.0
    original_hardpoints_m: Dict[str, Vec3]
    solved_hardpoints_m: Dict[str, Vec3]
    deltas_mm: Dict[str, Vec3]
    condition_results: List[ConditionEvaluationResult]
    conflict_diagnosis: List[str] = Field(default_factory=list)
    sensitivity_dp_dtarget: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    iso_curve_points: List[Dict[str, Vec3]] = Field(default_factory=list)
    updated_kpis: Dict[str, Dict[str, float]] = Field(default_factory=dict)


class TargetMetricMetadata(BaseModel):
    """Self-describing metadata for `/api/v1/kinematics/target-metrics`."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    kind: Literal["kpi", "geometry", "plucker"]
    unit: str
    description: str
    typical_range: Optional[Tuple[float, float]] = None
    requires_pose_context: bool = False
    requires_reference_geometry: bool = False
    external_params: List[str] = Field(default_factory=list)

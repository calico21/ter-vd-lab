"""Pydantic v2 schemas for Vehicle SSOT, provenance, hardpoints, and compliance."""

from kinematics_core.schemas.compliance import ComplianceMode, ComplianceSchema, CornerCompliance6x6
from kinematics_core.schemas.hardpoints import (
    ActuationTopology,
    AxleHardpoints3D,
    Hardpoint3D,
    Hardpoints3DSchema,
    SymmetryRule,
)
from kinematics_core.schemas.manifest import (
    DrivetrainLayout,
    TireVariant,
    VehicleManifest,
    VehicleStatus,
)
from kinematics_core.schemas.optimization import (
    ActiveConstraintStatus,
    ConstraintSpec,
    DesignVariableSpec,
    ObjectiveSpec,
    OptimizationCandidate,
    OptimizationJobCreate,
    OptimizationJobRecord,
    OptimizationJobStatus,
    OptimizationSolverConfig,
    OptimizationSolverMode,
)
from kinematics_core.schemas.packaging import (
    BallJointConeConstraint,
    CoplanarityGroupConstraint,
    CylinderEnvelopeConstraint,
    HalfspacePolytopeConstraint,
    ManufacturingToleranceSpec,
    PackagingConstraintsSchema,
    SdfMeshRef,
    SegmentClearanceConstraint,
    SphereKeepoutConstraint,
    SymmetryLinkConstraint,
    ToleranceClass,
)
from kinematics_core.schemas.provenance import Provenance, ProvenanceTag
from kinematics_core.schemas.revisions import (
    HardpointDelta,
    RevisionDiffResponse,
    VehicleRevisionCreate,
    VehicleRevisionRecord,
)
from kinematics_core.schemas.targets import (
    ConditionEvaluationResult,
    ConditionSpec,
    FreeVariableSpec,
    PoseContext,
    ReferenceGeometry,
    ReferenceGeometryType,
    TargetMetricMetadata,
    TargetSolveRequest,
    TargetSolveResponse,
)
from kinematics_core.schemas.subsystems import (
    AeroSchema,
    BrakesSchema,
    PowertrainSchema,
    SensorCalibrationSchema,
    SteeringSchema,
    SuspensionSchema,
    TiresSchema,
    VehicleCoreSchema,
    VehicleSSOTBundle,
)

__all__ = [
    "ActuationTopology",
    "AeroSchema",
    "AxleHardpoints3D",
    "BrakesSchema",
    "ComplianceMode",
    "ComplianceSchema",
    "CornerCompliance6x6",
    "DrivetrainLayout",
    "Hardpoint3D",
    "Hardpoints3DSchema",
    "PowertrainSchema",
    "Provenance",
    "ProvenanceTag",
    "SensorCalibrationSchema",
    "SteeringSchema",
    "SuspensionSchema",
    "SymmetryRule",
    "TireVariant",
    "TiresSchema",
    "VehicleCoreSchema",
    "VehicleManifest",
    "VehicleSSOTBundle",
    "VehicleStatus",
]

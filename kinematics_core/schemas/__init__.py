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
from kinematics_core.schemas.provenance import Provenance, ProvenanceTag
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

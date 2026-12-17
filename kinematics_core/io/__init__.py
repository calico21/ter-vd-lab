"""SSOT vehicle loaders and external CAD / OptimumKinematics import contracts."""

from kinematics_core.io.ssot_loader import (
    REQUIRED_SSOT_FILES,
    compute_vehicle_sha256,
    list_vehicle_ids,
    load_vehicle_ssot,
)
from kinematics_core.io.cad_import import import_optimum_kinematics_table

__all__ = [
    "REQUIRED_SSOT_FILES",
    "compute_vehicle_sha256",
    "import_optimum_kinematics_table",
    "list_vehicle_ids",
    "load_vehicle_ssot",
]

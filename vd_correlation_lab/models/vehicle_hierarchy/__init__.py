"""Modular 5-tier vehicle dynamics hierarchy (Tier 1 -> Tier 5)."""

from vd_correlation_lab.models.vehicle_hierarchy.base import (
    BaseVehicleModel,
    TierMetadata,
    VehicleHierarchyParams,
    apply_imu_obs_3d,
    compute_rwd_torques_np,
    eval_mf62_steady_np,
)
from vd_correlation_lab.models.vehicle_hierarchy.registry import (
    TIER_ORDER,
    TIER_REGISTRY,
    build_vehicle_model,
    list_vehicle_tiers,
    normalize_tier_name,
)
from vd_correlation_lab.models.vehicle_hierarchy.tier1_linear_bicycle import Tier1LinearBicycle
from vd_correlation_lab.models.vehicle_hierarchy.tier2_nonlinear_bicycle_qss import Tier2NonlinearBicycleQSS
from vd_correlation_lab.models.vehicle_hierarchy.tier3_planar_4wheel_7dof import Tier3Planar4Wheel7Dof
from vd_correlation_lab.models.vehicle_hierarchy.tier4_full_14dof_linear_susp import Tier4Full14DofLinearSusp
from vd_correlation_lab.models.vehicle_hierarchy.tier5_coupled_44state_twin import Tier5Coupled44StateTwin

__all__ = [
    "BaseVehicleModel",
    "TIER_ORDER",
    "TIER_REGISTRY",
    "Tier1LinearBicycle",
    "Tier2NonlinearBicycleQSS",
    "Tier3Planar4Wheel7Dof",
    "Tier4Full14DofLinearSusp",
    "Tier5Coupled44StateTwin",
    "TierMetadata",
    "VehicleHierarchyParams",
    "apply_imu_obs_3d",
    "build_vehicle_model",
    "compute_rwd_torques_np",
    "eval_mf62_steady_np",
    "list_vehicle_tiers",
    "normalize_tier_name",
]

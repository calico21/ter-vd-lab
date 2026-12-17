#!/usr/bin/env python3
"""
Unified Registry and Factory for the 5-Tier Vehicle Model Hierarchy.

Pure ASCII only.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional, Type

from vd_correlation_lab.models.vehicle_hierarchy.base import (
    BaseVehicleModel,
    TierMetadata,
    VehicleHierarchyParams,
)
from vd_correlation_lab.models.vehicle_hierarchy.tier1_linear_bicycle import Tier1LinearBicycle
from vd_correlation_lab.models.vehicle_hierarchy.tier2_nonlinear_bicycle_qss import Tier2NonlinearBicycleQSS
from vd_correlation_lab.models.vehicle_hierarchy.tier3_planar_4wheel_7dof import Tier3Planar4Wheel7Dof
from vd_correlation_lab.models.vehicle_hierarchy.tier4_full_14dof_linear_susp import Tier4Full14DofLinearSusp
from vd_correlation_lab.models.vehicle_hierarchy.tier5_coupled_44state_twin import Tier5Coupled44StateTwin


TIER_ORDER = ("tier1", "tier2", "tier3", "tier4", "tier5")

TIER_REGISTRY: Dict[str, Type[BaseVehicleModel]] = {
    "tier1": Tier1LinearBicycle,
    "tier2": Tier2NonlinearBicycleQSS,
    "tier3": Tier3Planar4Wheel7Dof,
    "tier4": Tier4Full14DofLinearSusp,
    "tier5": Tier5Coupled44StateTwin,
}

_ALIASES: Dict[str, str] = {
    "1": "tier1",
    "tier_1": "tier1",
    "linear_bicycle": "tier1",
    "2": "tier2",
    "tier_2": "tier2",
    "nonlinear_bicycle": "tier2",
    "3": "tier3",
    "tier_3": "tier3",
    "planar_7dof": "tier3",
    "4": "tier4",
    "tier_4": "tier4",
    "14dof": "tier4",
    "5": "tier5",
    "tier_5": "tier5",
    "44state": "tier5",
}


def normalize_tier_name(tier: str) -> str:
    key = str(tier).strip().lower()
    key = _ALIASES.get(key, key)
    if key not in TIER_REGISTRY:
        raise ValueError(f"Unknown vehicle tier '{tier}'. Valid options: {list(TIER_ORDER)}")
    return key


def build_vehicle_model(
    tier: str,
    params: Optional[VehicleHierarchyParams | Dict[str, Any]] = None,
    dt: float = 0.01,
    rk4_substeps: int = 2,
) -> BaseVehicleModel:
    """
    Instantiate any model tier (tier1..tier5) with consistent TeR26 calibration.

    Args:
        tier: Tier identifier ("tier1".."tier5" or alias).
        params: Optional VehicleHierarchyParams or override dict passed to
                VehicleHierarchyParams.from_phi_calibrated_v2(overrides=params).
        dt: Simulation timestep [s].
        rk4_substeps: Number of RK4 integration substeps per step.
    """
    tkey = normalize_tier_name(tier)
    cls = TIER_REGISTRY[tkey]
    if params is None:
        vparams = VehicleHierarchyParams.from_phi_calibrated_v2()
    elif isinstance(params, dict):
        vparams = VehicleHierarchyParams.from_phi_calibrated_v2(overrides=params)
    else:
        vparams = params
    return cls(params=vparams, dt=dt, rk4_substeps=rk4_substeps)


def list_vehicle_tiers() -> List[Dict[str, Any]]:
    """Return structured metadata list ordered from Tier 1 to Tier 5."""
    out: List[Dict[str, Any]] = []
    for tkey in TIER_ORDER:
        meta: TierMetadata = TIER_REGISTRY[tkey].metadata
        out.append(asdict(meta))
    return out

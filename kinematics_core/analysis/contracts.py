"""Typed contracts for Kinematic KPIs, Jacobian sensitivity, and Monte Carlo."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field


class KinematicKPIs(BaseModel):
    """Standard suspension kinematic KPIs in SI units (m, rad, dimensionless)."""

    model_config = ConfigDict(extra="forbid")

    camber_rad: float
    camber_gain_rad_per_m: float
    toe_rad: float
    bump_steer_rad_per_m: float
    ackermann_pct: float
    kpi_rad: float
    caster_rad: float
    scrub_radius_m: float
    mechanical_trail_m: float
    roll_center_height_m: float
    roll_center_lateral_migration_m: float
    svsa_length_m: float
    anti_dive_pct: float
    anti_lift_pct: float
    anti_squat_pct: float
    motion_ratio_spring: float
    motion_ratio_heave: float
    motion_ratio_arb: float
    lltd_geometric: float
    lltd_elastic: float


class SensitivityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    target_kpi: str
    perturbation_m: float = Field(default=1e-4, gt=0.0, le=1e-2)


class SensitivityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    target_kpi: str
    jacobian_by_hardpoint: Dict[str, List[float]]


class MonteCarloRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    num_samples: int = Field(default=500, ge=10, le=10000)
    sigma_hardpoint_m: float = Field(default=0.0005, gt=0.0, le=0.01)
    seed: int = 42


class MonteCarloResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    num_samples: int
    kpi_mean: Dict[str, float]
    kpi_std: Dict[str, float]
    kpi_p05: Dict[str, float]
    kpi_p95: Dict[str, float]


def run_sensitivity(request: SensitivityRequest) -> SensitivityResult:
    """Compute Jacobian sensitivity of KPIs w.r.t. 3D hardpoints."""
    raise NotImplementedError("Fase 1: pendiente de implementar solver geométrico exacto")


def run_montecarlo(request: MonteCarloRequest) -> MonteCarloResult:
    """Run Monte Carlo manufacturing tolerance analysis on 3D hardpoints."""
    raise NotImplementedError("Fase 1: pendiente de implementar solver geométrico exacto")

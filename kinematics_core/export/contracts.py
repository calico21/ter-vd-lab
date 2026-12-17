"""Contracts for C2 B-Spline CasADi and Godot kinematic lookup table export."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field


class BSplineExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    degree: int = Field(default=3, ge=3, le=5)
    grid_heave_points: int = Field(default=41, ge=5)
    grid_steer_points: int = Field(default=21, ge=5)


class BSplineExportContract(BaseModel):
    """C2 B-Spline representation compatible with CasADi `bspline` and Godot LUTs."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    degree: int
    knots_heave_m: List[float]
    knots_steer_rad: List[float]
    coefficients: Dict[str, List[float]]
    max_fit_error: Dict[str, float]


def export_bspline_tables(request: BSplineExportRequest) -> BSplineExportContract:
    """Generate C2 B-spline tables for CasADi OCP and Godot runtime."""
    raise NotImplementedError("Fase 1: pendiente de implementar solver geométrico exacto")

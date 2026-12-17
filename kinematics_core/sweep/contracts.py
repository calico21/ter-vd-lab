"""Typed contracts for 1D/2D kinematic sweeps and telemetry replay."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.solver.contracts import KinematicsModelLevel


class SweepMode(str, Enum):
    HEAVE = "heave"
    ROLL = "roll"
    PITCH = "pitch"
    STEER = "steer"
    HEAVE_X_ROLL = "heave_x_roll"
    HEAVE_X_STEER = "heave_x_steer"
    TELEMETRY_REPLAY = "telemetry_replay"


class Sweep1DRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    mode: SweepMode
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    min_val: float
    max_val: float
    num_points: int = Field(ge=3, le=1001, default=41)


class Sweep2DRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    mode: SweepMode
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    axis1_min: float
    axis1_max: float
    axis1_points: int = Field(ge=3, le=201, default=21)
    axis2_min: float
    axis2_max: float
    axis2_points: int = Field(ge=3, le=201, default=21)


class TelemetryReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    telemetry_source_id: str
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    max_samples: Optional[int] = Field(default=None, ge=1)


class SweepResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    mode: SweepMode
    model_level: KinematicsModelLevel
    axes: Dict[str, List[float]]
    channels: Dict[str, List[float]]


def run_sweep(
    request: Sweep1DRequest | Sweep2DRequest | TelemetryReplayRequest,
) -> SweepResult:
    """Execute 1D/2D kinematic sweep or telemetry replay."""
    raise NotImplementedError("Fase 1: pendiente de implementar solver geométrico exacto")

"""Vehicle manifest schema (SSOT identity, release status, and tire variant)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class VehicleStatus(str, Enum):
    DRAFT = "draft"
    VALIDATED = "validated"
    FROZEN_RELEASE = "frozen_release"


class DrivetrainLayout(str, Enum):
    RWD_2WD = "rwd_2wd"
    AWD_4WD = "awd_4wd"
    FWD_2WD = "fwd_2wd"


class TireVariant(str, Enum):
    """Explicit Hoosier / TTC tire variant; mixing variants is forbidden."""

    R20 = "R20"
    R25B = "R25B"


class VehicleManifest(BaseModel):
    """Root metadata file `manifest.json` for every vehicle under `vehicles/<id>/`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    vehicle_id: str = Field(min_length=2, pattern=r"^[a-z0-9_]+$")
    display_name: str = Field(min_length=1)
    status: VehicleStatus
    drivetrain_layout: DrivetrainLayout
    tire_variant: TireVariant
    godot_export_enabled: bool = False
    notes: Optional[str] = None

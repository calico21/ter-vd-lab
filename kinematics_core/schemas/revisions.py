"""Immutable vehicle revision and structured diff schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class VehicleRevisionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    author: str = "vd_engineer"
    label: str = Field(min_length=1)
    notes: Optional[str] = None


class VehicleRevisionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision_id: str = Field(pattern=r"^rev_\d{4}$")
    parent_revision_id: Optional[str] = None
    created_at_iso: str
    author: str
    label: str
    notes: Optional[str] = None
    sha256: str
    status: str
    summary_kpis: Dict[str, float] = Field(default_factory=dict)
    payload_files: Dict[str, Any] = Field(default_factory=dict)


class HardpointDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    axle: str
    hardpoint: str
    coords_a_m: Optional[Tuple[float, float, float]] = None
    coords_b_m: Optional[Tuple[float, float, float]] = None
    delta_mm: Optional[Tuple[float, float, float]] = None
    norm_delta_mm: Optional[float] = None


class RevisionDiffResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    rev_a: str
    rev_b: str
    hardpoint_deltas: List[HardpointDelta] = Field(default_factory=list)
    changed_fields: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

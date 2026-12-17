"""SSOT Vehicles router (`/api/v1/vehicles`)."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.core.config import settings
from kinematics_core.io.ssot_loader import (
    compute_vehicle_sha256,
    list_vehicle_ids,
    load_vehicle_ssot,
)
from kinematics_core.schemas.manifest import VehicleManifest

router = APIRouter(prefix="/vehicles", tags=["vehicles"])


class VehicleSummary(BaseModel):
    vehicle_id: str
    manifest: VehicleManifest
    sha256: str


class VehicleDetailResponse(BaseModel):
    vehicle_id: str
    sha256: str
    ssot: Dict[str, Any]


@router.get("", response_model=List[VehicleSummary])
def get_vehicles() -> List[VehicleSummary]:
    """List all SSOT vehicles under `VEHICLES_DIR`."""
    out: List[VehicleSummary] = []
    for vid in list_vehicle_ids(settings.vehicles_dir, include_templates=False):
        vdir = settings.vehicles_dir / vid
        bundle = load_vehicle_ssot(vdir)
        out.append(
            VehicleSummary(
                vehicle_id=vid,
                manifest=bundle.manifest,
                sha256=compute_vehicle_sha256(vdir),
            )
        )
    return out


@router.get("/{vehicle_id}", response_model=VehicleDetailResponse)
def get_vehicle_detail(vehicle_id: str) -> VehicleDetailResponse:
    """Return validated SSOT bundle and SHA-256 hash for a single vehicle."""
    vdir = settings.vehicles_dir / vehicle_id
    if not vdir.is_dir():
        raise HTTPException(status_code=404, detail=f"Vehicle '{vehicle_id}' not found")
    try:
        bundle = load_vehicle_ssot(vdir)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return VehicleDetailResponse(
        vehicle_id=vehicle_id,
        sha256=compute_vehicle_sha256(vdir),
        ssot=bundle.model_dump(mode="json"),
    )

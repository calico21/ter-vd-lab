"""SSOT Vehicles, Revisions, Hardpoints, Packaging Constraints & Setups router (`/api/v1/vehicles`)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from api.core.config import settings
from api.storage.vehicle_store import FrozenVehicleError, VehicleStore
from kinematics_core.io.ssot_loader import (
    compute_vehicle_sha256,
    list_vehicle_ids,
    load_vehicle_ssot,
)
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.manifest import VehicleManifest, VehicleStatus
from kinematics_core.schemas.packaging import PackagingConstraintsSchema
from kinematics_core.schemas.revisions import (
    RevisionDiffResponse,
    VehicleRevisionCreate,
    VehicleRevisionRecord,
)

router = APIRouter(prefix="/vehicles", tags=["vehicles"])


def _store() -> VehicleStore:
    return VehicleStore(settings.vehicles_dir)


class VehicleSummary(BaseModel):
    vehicle_id: str
    manifest: VehicleManifest
    sha256: str


class VehicleDetailResponse(BaseModel):
    vehicle_id: str
    sha256: str
    ssot: Dict[str, Any]


class VehicleCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str = Field(min_length=2, pattern=r"^[a-z0-9_]+$")
    source_vehicle_id: str = "_template"
    display_name: Optional[str] = None
    status: VehicleStatus = VehicleStatus.DRAFT


class VehiclePatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Optional[str] = None
    status: Optional[VehicleStatus] = None
    godot_export_enabled: Optional[bool] = None
    notes: Optional[str] = None


class SetupEntry(BaseModel):
    setup_id: str
    data: Dict[str, Any]


class SetupCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    setup_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    data: Dict[str, Any]


@router.get("", response_model=List[VehicleSummary], operation_id="listVehicles")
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


@router.post("", response_model=VehicleManifest, status_code=201, operation_id="createVehicle")
def post_vehicle(request: VehicleCreateRequest) -> VehicleManifest:
    """Create or clone a new SSOT vehicle from `_template` or an existing vehicle."""
    try:
        return _store().create_or_clone(
            vehicle_id=request.vehicle_id,
            source_vehicle_id=request.source_vehicle_id,
            display_name=request.display_name,
            status=request.status,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{vehicle_id}", response_model=VehicleDetailResponse, operation_id="getVehicle")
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


@router.patch("/{vehicle_id}", response_model=VehicleManifest, operation_id="patchVehicle")
def patch_vehicle(vehicle_id: str, request: VehiclePatchRequest) -> VehicleManifest:
    """Update vehicle manifest fields (blocked with HTTP 409 if `frozen_release`)."""
    try:
        return _store().patch_manifest(
            vehicle_id,
            request.model_dump(mode="json", exclude_none=True),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{vehicle_id}/revisions", response_model=List[VehicleRevisionRecord], operation_id="listRevisions")
def get_revisions(vehicle_id: str) -> List[VehicleRevisionRecord]:
    try:
        return _store().list_revisions(vehicle_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{vehicle_id}/revisions", response_model=VehicleRevisionRecord, status_code=201, operation_id="createRevision")
def post_revision(vehicle_id: str, request: VehicleRevisionCreate) -> VehicleRevisionRecord:
    try:
        return _store().create_revision(vehicle_id, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{vehicle_id}/revisions/diff", response_model=RevisionDiffResponse, operation_id="diffRevisions")
def get_revision_diff(
    vehicle_id: str,
    rev_a: str = Query(...),
    rev_b: str = Query(...),
) -> RevisionDiffResponse:
    try:
        return _store().diff_revisions(vehicle_id, rev_a, rev_b)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{vehicle_id}/hardpoints", response_model=Hardpoints3DSchema, operation_id="getHardpoints")
def get_hardpoints(vehicle_id: str) -> Hardpoints3DSchema:
    try:
        return _store().get_hardpoints(vehicle_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/{vehicle_id}/hardpoints", response_model=Hardpoints3DSchema, operation_id="putHardpoints")
def put_hardpoints(vehicle_id: str, request: Hardpoints3DSchema) -> Hardpoints3DSchema:
    try:
        return _store().put_hardpoints(vehicle_id, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{vehicle_id}/constraints", response_model=PackagingConstraintsSchema, operation_id="getConstraints")
def get_constraints(vehicle_id: str) -> PackagingConstraintsSchema:
    try:
        return _store().get_constraints(vehicle_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/{vehicle_id}/constraints", response_model=PackagingConstraintsSchema, operation_id="putConstraints")
def put_constraints(
    vehicle_id: str, request: PackagingConstraintsSchema
) -> PackagingConstraintsSchema:
    try:
        return _store().put_constraints(vehicle_id, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{vehicle_id}/setups", response_model=List[SetupEntry], operation_id="listVehicleSetups")
def list_vehicle_setups(vehicle_id: str) -> List[SetupEntry]:
    try:
        return [SetupEntry(**item) for item in _store().list_setups(vehicle_id)]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{vehicle_id}/setups", response_model=SetupEntry, status_code=201, operation_id="createVehicleSetup")
def create_vehicle_setup(vehicle_id: str, request: SetupCreateRequest) -> SetupEntry:
    try:
        return SetupEntry(**_store().put_setup(vehicle_id, request.setup_id, request.data))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{vehicle_id}/setups/{setup_id}", response_model=SetupEntry, operation_id="getVehicleSetup")
def get_vehicle_setup(vehicle_id: str, setup_id: str) -> SetupEntry:
    try:
        return SetupEntry(**_store().get_setup(vehicle_id, setup_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/{vehicle_id}/setups/{setup_id}", response_model=SetupEntry, operation_id="putVehicleSetup")
def put_vehicle_setup(
    vehicle_id: str, setup_id: str, data: Dict[str, Any]
) -> SetupEntry:
    try:
        return SetupEntry(**_store().put_setup(vehicle_id, setup_id, data))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/{vehicle_id}/setups/{setup_id}", status_code=204, operation_id="deleteVehicleSetup")
def delete_vehicle_setup(vehicle_id: str, setup_id: str) -> None:
    try:
        _store().delete_setup(vehicle_id, setup_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

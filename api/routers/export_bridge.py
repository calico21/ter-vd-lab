"""Controlled Godot export bridge router (`/api/v1/export/promote`)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from api.core.config import settings

router = APIRouter(prefix="/export", tags=["export"])


class ExportPromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    dry_run: bool = True
    allow_draft: bool = False


class ExportPromoteResponse(BaseModel):
    vehicle_id: str
    dry_run: bool
    applied: bool
    target_dir: str
    files: List[str]
    manifest: Dict[str, Any]


@router.post("/promote", response_model=ExportPromoteResponse)
def post_export_promote(request: ExportPromoteRequest) -> ExportPromoteResponse:
    """Validate and preview/promote a vehicle SSOT to `GODOT_REPO_PATH`."""
    from scripts.export_to_godot import export_vehicle_to_godot

    try:
        result = export_vehicle_to_godot(
            vehicle_id=request.vehicle_id,
            vehicles_dir=settings.vehicles_dir,
            godot_repo_path=settings.godot_repo_path,
            apply=not request.dry_run,
            allow_draft=request.allow_draft,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ExportPromoteResponse(**result)

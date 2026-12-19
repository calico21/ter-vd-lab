"""Constrained Kinematic Optimization Jobs router (`/api/v1/optimizations`)."""

from __future__ import annotations

import json
import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from api.core.config import settings
from api.services.optimization_runner import optimization_runner
from api.storage.job_store import JobStore
from api.storage.vehicle_store import FrozenVehicleError, VehicleRevisionCreate, VehicleStore
from kinematics_core.schemas.optimization import (
    OptimizationJobCreate,
    OptimizationJobRecord,
    OptimizationJobStatus,
)

router = APIRouter(prefix="/optimizations", tags=["optimizations"])


def _job_store() -> JobStore:
    return JobStore(settings.lab_index_db)


def _vehicle_store() -> VehicleStore:
    return VehicleStore(settings.vehicles_dir)


class PromoteCandidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    create_revision: bool = True


@router.get("", response_model=List[OptimizationJobRecord], operation_id="listOptimizationJobs")
def list_optimizations(
    vehicle_id: Optional[str] = Query(default=None),
    status: Optional[OptimizationJobStatus] = Query(default=None),
    tag: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> List[OptimizationJobRecord]:
    return _job_store().list_jobs(
        vehicle_id=vehicle_id,
        status=status,
        tag=tag,
        limit=limit,
        offset=offset,
    )


@router.post("", response_model=OptimizationJobRecord, status_code=201, operation_id="createOptimizationJob")
def create_optimization(request: OptimizationJobCreate) -> OptimizationJobRecord:
    """Enqueue and execute a real Phase 3 optimization job (SQLite-persisted)."""
    vdir = settings.vehicles_dir / request.vehicle_id
    if not vdir.is_dir():
        raise HTTPException(status_code=404, detail=f"Vehicle '{request.vehicle_id}' not found")
    if not request.design_variables:
        raise HTTPException(status_code=422, detail="At least one design variable is required")
    if not request.objectives:
        raise HTTPException(status_code=422, detail="At least one objective is required")

    job = _job_store().create_job(
        request,
        status=OptimizationJobStatus.QUEUED,
        message=f"Queued {request.solver_config.mode.value} job",
    )
    optimization_runner.submit(job.job_id, request, settings.lab_index_db, settings.vehicles_dir)
    return _job_store().get_job(job.job_id)


@router.get("/{job_id}", response_model=OptimizationJobRecord, operation_id="getOptimizationJob")
def get_optimization(job_id: str) -> OptimizationJobRecord:
    try:
        return _job_store().get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/events", operation_id="streamOptimizationEvents")
def stream_optimization_events(job_id: str) -> StreamingResponse:
    """SSE endpoint emitting job status/progress snapshots until terminal state."""
    store = _job_store()
    try:
        job = store.get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _gen():
        terminal = {
            OptimizationJobStatus.COMPLETED,
            OptimizationJobStatus.FAILED,
            OptimizationJobStatus.CANCELLED,
            OptimizationJobStatus.NOT_IMPLEMENTED,
        }
        cur = job
        for _ in range(60):
            payload = json.dumps(
                {
                    "job_id": cur.job_id,
                    "status": cur.status.value,
                    "progress_pct": cur.progress_pct,
                    "message": cur.message,
                    "num_candidates": len(cur.candidates),
                }
            )
            yield f"event: status\ndata: {payload}\n\n"
            if cur.status in terminal:
                break
            time.sleep(0.25)
            cur = store.get_job(job_id)

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.post("/{job_id}/cancel", response_model=OptimizationJobRecord, operation_id="cancelOptimizationJob")
def cancel_optimization(job_id: str) -> OptimizationJobRecord:
    optimization_runner.request_cancel(job_id)
    try:
        return _job_store().cancel_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{job_id}/promote", response_model=dict, operation_id="promoteOptimizationCandidate")
def promote_optimization_candidate(job_id: str, request: PromoteCandidateRequest) -> dict:
    """Apply an optimization candidate's variables to the target vehicle's hardpoints/revision."""
    try:
        job = _job_store().get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    cand = next((c for c in job.candidates if c.candidate_id == request.candidate_id), None)
    if cand is None:
        raise HTTPException(
            status_code=404,
            detail=f"Candidate '{request.candidate_id}' not found in job '{job_id}'",
        )

    vstore = _vehicle_store()
    revision_id: Optional[str] = None
    try:
        hp = vstore.get_hardpoints(job.vehicle_id).model_copy(deep=True)
        for var_key_str, val in cand.variables.items():
            # var_key format: "<axle>.<hardpoint>.<axis>" e.g. "front_left.tie_inner.z"
            parts = var_key_str.split(".")
            if len(parts) == 3:
                axle_name, hp_name, axis_name = parts
                axle_obj = getattr(hp, axle_name, None)
                hp_obj = getattr(axle_obj, hp_name, None) if axle_obj else None
                if hp_obj and hp_obj.defined and hp_obj.coords_m is not None:
                    coords = list(hp_obj.coords_m)
                    ax_idx = {"x": 0, "y": 1, "z": 2}[axis_name]
                    coords[ax_idx] = float(val)
                    hp_obj.coords_m = tuple(coords)  # type: ignore[assignment]
        vstore.put_hardpoints(job.vehicle_id, hp)
        if request.create_revision:
            rev = vstore.create_revision(
                job.vehicle_id,
                VehicleRevisionCreate(
                    label=f"Promoted {cand.candidate_id} from {job_id}",
                    notes=f"Promoted optimization candidate {cand.candidate_id} ({job.mode or 'phase3'})",
                ),
            )
            revision_id = rev.revision_id
    except FrozenVehicleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "job_id": job_id,
        "vehicle_id": job.vehicle_id,
        "candidate_id": cand.candidate_id,
        "revision_id": revision_id,
        "promoted": True,
    }

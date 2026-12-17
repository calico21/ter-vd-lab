"""3D Kinematics & Plucker Solver router (`/api/v1/kinematics/...`).

Phase 0 infrastructure: validates inputs with Pydantic v2 and returns structured
HTTP 501 Not Implemented until Phase 1 implements the exact 3D Newton-Raphson solver.
"""

from __future__ import annotations

from typing import NoReturn

from fastapi import APIRouter, HTTPException

from api.core.config import settings
from kinematics_core.analysis.contracts import (
    MonteCarloRequest,
    MonteCarloResult,
    SensitivityRequest,
    SensitivityResult,
    run_montecarlo,
    run_sensitivity,
)
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.solver.contracts import (
    KinematicsPointRequest,
    KinematicsPointResult,
    LinkForcesResult,
    solve_kinematics_point,
    solve_link_forces,
)
from kinematics_core.sweep.contracts import (
    Sweep1DRequest,
    Sweep2DRequest,
    SweepResult,
    run_sweep,
)

router = APIRouter(prefix="/kinematics", tags=["kinematics"])


def _raise_501(endpoint: str, exc: NotImplementedError) -> NoReturn:
    raise HTTPException(
        status_code=501,
        detail={
            "status": "not_implemented",
            "phase": "phase_1_pending",
            "endpoint": endpoint,
            "message": str(exc),
        },
    )


def _load_or_404(vehicle_id: str):
    vdir = settings.vehicles_dir / vehicle_id
    if not vdir.is_dir():
        raise HTTPException(status_code=404, detail=f"Vehicle '{vehicle_id}' not found")
    return load_vehicle_ssot(vdir)


@router.post("/solve-point", response_model=KinematicsPointResult)
def post_solve_point(request: KinematicsPointRequest) -> KinematicsPointResult:
    bundle = _load_or_404(request.vehicle_id)
    try:
        return solve_kinematics_point(bundle, request)
    except NotImplementedError as exc:
        _raise_501("/api/v1/kinematics/solve-point", exc)


@router.post("/sweep", response_model=SweepResult)
def post_sweep(request: Sweep1DRequest | Sweep2DRequest) -> SweepResult:
    _load_or_404(request.vehicle_id)
    try:
        return run_sweep(request)
    except NotImplementedError as exc:
        _raise_501("/api/v1/kinematics/sweep", exc)


@router.post("/forces", response_model=list[LinkForcesResult])
def post_forces(request: KinematicsPointRequest) -> list[LinkForcesResult]:
    bundle = _load_or_404(request.vehicle_id)
    try:
        return solve_link_forces(bundle, request)
    except NotImplementedError as exc:
        _raise_501("/api/v1/kinematics/forces", exc)


@router.post("/sensitivity", response_model=SensitivityResult)
def post_sensitivity(request: SensitivityRequest) -> SensitivityResult:
    _load_or_404(request.vehicle_id)
    try:
        return run_sensitivity(request)
    except NotImplementedError as exc:
        _raise_501("/api/v1/kinematics/sensitivity", exc)


@router.post("/montecarlo", response_model=MonteCarloResult)
def post_montecarlo(request: MonteCarloRequest) -> MonteCarloResult:
    _load_or_404(request.vehicle_id)
    try:
        return run_montecarlo(request)
    except NotImplementedError as exc:
        _raise_501("/api/v1/kinematics/montecarlo", exc)

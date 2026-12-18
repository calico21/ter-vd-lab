"""3D Kinematics & Plucker Solver router (`/api/v1/kinematics/...`) with SHA-256 caching."""

from __future__ import annotations

import time
from typing import Any, Callable, NoReturn

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.core.cache import compute_cache_key, get_cached_json, set_cached_json
from api.core.config import settings
from kinematics_core.analysis.contracts import (
    MonteCarloRequest,
    SensitivityRequest,
    run_montecarlo,
    run_sensitivity,
)
from kinematics_core.io.ssot_loader import compute_vehicle_sha256, load_vehicle_ssot
from kinematics_core.optimizer.constraints_eval import TARGET_METRICS_CATALOG
from kinematics_core.optimizer.target_solver import solve_targets
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.schemas.targets import (
    TargetMetricMetadata,
    TargetSolveRequest,
    TargetSolveResponse,
)
from kinematics_core.solver.contracts import (
    KinematicsPointRequest,
    solve_kinematics_point,
    solve_link_forces,
)
from kinematics_core.sweep.contracts import (
    Sweep1DRequest,
    Sweep2DRequest,
    TelemetryReplayRequest,
    run_sweep,
)

router = APIRouter(prefix="/kinematics", tags=["kinematics"])


class KinematicsEndpointResponse(BaseModel):
    vehicle_id: str
    model_level: str
    schema_version: str
    cache_hit: bool
    solve_time_ms: float
    max_residual_m: float
    result: Any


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


def _load_bundle(vehicle_id: str) -> tuple[VehicleSSOTBundle, str]:
    vdir = settings.vehicles_dir / vehicle_id
    if not vdir.is_dir():
        raise HTTPException(status_code=404, detail=f"Vehicle '{vehicle_id}' not found")
    try:
        return load_vehicle_ssot(vdir), compute_vehicle_sha256(vdir)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _execute_cached(
    namespace: str,
    endpoint: str,
    request_obj: BaseModel,
    vehicle_id: str,
    model_level: str,
    solver_fn: Callable[[VehicleSSOTBundle], tuple[Any, float]],
) -> KinematicsEndpointResponse:
    bundle, v_sha = _load_bundle(vehicle_id)
    cache_key = compute_cache_key(namespace, v_sha, request_obj.model_dump(mode="json"))
    cached = get_cached_json(cache_key)
    if cached is not None:
        return KinematicsEndpointResponse(
            vehicle_id=vehicle_id,
            model_level=model_level,
            schema_version=bundle.manifest.schema_version,
            cache_hit=True,
            solve_time_ms=0.0,
            max_residual_m=float(cached.get("max_residual_m", 0.0)),
            result=cached["result"],
        )

    t0 = time.perf_counter()
    try:
        result_obj, max_res = solver_fn(bundle)
    except NotImplementedError as exc:
        _raise_501(endpoint, exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if isinstance(result_obj, list):
        serialized = [item.model_dump(mode="json") for item in result_obj]
    else:
        serialized = result_obj.model_dump(mode="json")

    set_cached_json(cache_key, {"max_residual_m": max_res, "result": serialized})
    return KinematicsEndpointResponse(
        vehicle_id=vehicle_id,
        model_level=model_level,
        schema_version=bundle.manifest.schema_version,
        cache_hit=False,
        solve_time_ms=round(dt_ms, 3),
        max_residual_m=max_res,
        result=serialized,
    )


@router.post("/solve-point", response_model=KinematicsEndpointResponse)
def post_solve_point(request: KinematicsPointRequest) -> KinematicsEndpointResponse:
    def _run(bundle: VehicleSSOTBundle):
        res = solve_kinematics_point(bundle, request)
        return res, res.max_residual_m

    return _execute_cached(
        "solve_point_v2",
        "/api/v1/kinematics/solve-point",
        request,
        request.vehicle_id,
        request.model_level.value,
        _run,
    )


@router.post("/sweep", response_model=KinematicsEndpointResponse)
def post_sweep(
    request: Sweep1DRequest | Sweep2DRequest | TelemetryReplayRequest,
) -> KinematicsEndpointResponse:
    def _run(bundle: VehicleSSOTBundle):
        res = run_sweep(bundle, request)
        return res, res.max_residual_m

    return _execute_cached(
        "sweep",
        "/api/v1/kinematics/sweep",
        request,
        request.vehicle_id,
        request.model_level.value,
        _run,
    )


@router.post("/forces", response_model=KinematicsEndpointResponse)
def post_forces(request: KinematicsPointRequest) -> KinematicsEndpointResponse:
    def _run(bundle: VehicleSSOTBundle):
        res = solve_link_forces(bundle, request)
        max_res = max((r.equilibrium_residual for r in res), default=0.0)
        return res, max_res

    return _execute_cached(
        "forces",
        "/api/v1/kinematics/forces",
        request,
        request.vehicle_id,
        request.model_level.value,
        _run,
    )


@router.post("/sensitivity", response_model=KinematicsEndpointResponse)
def post_sensitivity(request: SensitivityRequest) -> KinematicsEndpointResponse:
    def _run(bundle: VehicleSSOTBundle):
        res = run_sensitivity(bundle, request)
        return res, 0.0

    return _execute_cached(
        "sensitivity",
        "/api/v1/kinematics/sensitivity",
        request,
        request.vehicle_id,
        "rigid",
        _run,
    )


@router.post("/montecarlo", response_model=KinematicsEndpointResponse)
def post_montecarlo(request: MonteCarloRequest) -> KinematicsEndpointResponse:
    def _run(bundle: VehicleSSOTBundle):
        res = run_montecarlo(bundle, request)
        return res, 0.0

    return _execute_cached(
        "montecarlo",
        "/api/v1/kinematics/montecarlo",
        request,
        request.vehicle_id,
        "rigid",
        _run,
    )


@router.get("/target-metrics", response_model=list[TargetMetricMetadata], operation_id="listTargetMetrics")
def get_target_metrics() -> list[TargetMetricMetadata]:
    """Return self-describing catalog of all physical KPI, Plucker, and geometric target metrics."""
    return TARGET_METRICS_CATALOG


@router.post("/solve-targets", response_model=KinematicsEndpointResponse, operation_id="solveKinematicsTargets")
def post_solve_targets(request: TargetSolveRequest) -> KinematicsEndpointResponse:
    """Inverse hardpoint & geometric constraint solver (cached when multi_start == 1)."""
    def _run(bundle: VehicleSSOTBundle):
        res = solve_targets(bundle, request)
        max_res = max((abs(c.residual) for c in res.condition_results), default=0.0)
        return res, max_res

    if request.multi_start > 1:
        bundle, _ = _load_bundle(request.vehicle_id)
        try:
            res, max_res = _run(bundle)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return KinematicsEndpointResponse(
            vehicle_id=request.vehicle_id,
            model_level=request.mode,
            schema_version=bundle.manifest.schema_version,
            cache_hit=False,
            solve_time_ms=res.solve_time_ms,
            max_residual_m=max_res,
            result=res.model_dump(mode="json"),
        )

    return _execute_cached(
        "solve_targets",
        "/api/v1/kinematics/solve-targets",
        request,
        request.vehicle_id,
        request.mode,
        _run,
    )


@router.post("/trace-iso-curve", response_model=KinematicsEndpointResponse, operation_id="traceIsoCurve")
def post_trace_iso_curve(request: TargetSolveRequest) -> KinematicsEndpointResponse:
    """Solve target constraints and trace a 3D iso-solution curve in nullspace."""
    req_iso = request.model_copy(update={"trace_iso_curve": True})
    return post_solve_targets(req_iso)

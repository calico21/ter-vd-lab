"""Live UDP Telemetry & WebSocket router (`/api/v1/live/...`)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect

from api.schemas.live import (
    LapCompareResponse,
    LapData,
    LapSummary,
    LiveRecordingRequest,
    LiveSessionStatus,
    LiveTelemetryPacket,
)
from api.services.live_telemetry import live_telemetry_service

router = APIRouter(prefix="/live", tags=["live"])


@router.get("/status", response_model=LiveSessionStatus, operation_id="getLiveStatus")
def get_live_status() -> LiveSessionStatus:
    return live_telemetry_service.get_status()


@router.get("/latest", response_model=Optional[LiveTelemetryPacket], operation_id="getLiveLatest")
def get_live_latest() -> Optional[LiveTelemetryPacket]:
    return live_telemetry_service.get_latest()


@router.get("/buffer", response_model=List[LiveTelemetryPacket], operation_id="getLiveBuffer")
def get_live_buffer(
    seconds: float = Query(default=10.0, gt=0.0, le=120.0),
    max_points: int = Query(default=600, ge=10, le=6000),
) -> List[LiveTelemetryPacket]:
    return live_telemetry_service.get_buffer(seconds=seconds, max_points=max_points)


@router.get("/laps", response_model=List[LapSummary], operation_id="listLiveLaps")
def list_live_laps() -> List[LapSummary]:
    return live_telemetry_service.list_laps()


@router.get("/laps/compare", response_model=LapCompareResponse, operation_id="compareLiveLaps")
def compare_live_laps(
    lap_a: int = Query(...),
    lap_b: int = Query(...),
) -> LapCompareResponse:
    try:
        return live_telemetry_service.compare_laps(lap_a, lap_b)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/laps/{lap_number}", response_model=LapData, operation_id="getLiveLap")
def get_live_lap(lap_number: int) -> LapData:
    try:
        return live_telemetry_service.get_lap(lap_number)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/lap-reset", response_model=Optional[LapSummary], operation_id="resetLiveLap")
def post_live_lap_reset() -> Optional[LapSummary]:
    return live_telemetry_service.force_lap_reset()


@router.post("/recording", response_model=LiveSessionStatus, operation_id="setLiveRecording")
def post_live_recording(request: LiveRecordingRequest) -> LiveSessionStatus:
    live_telemetry_service.set_recording(request.enabled, request.label)
    return live_telemetry_service.get_status()


@router.post("/clear", response_model=LiveSessionStatus, operation_id="clearLiveBuffer")
def post_live_clear() -> LiveSessionStatus:
    live_telemetry_service.clear()
    return live_telemetry_service.get_status()


@router.post("/kinematics-pose", response_model=Dict[str, Any], operation_id="resolveLiveKinematicsPose")
def post_live_kinematics_pose() -> Dict[str, Any]:
    try:
        return live_telemetry_service.resolve_latest_kinematics()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.websocket("/ws")
async def websocket_live_stream(
    websocket: WebSocket,
    hz: float = Query(default=30.0, ge=1.0, le=60.0),
) -> None:
    """Stream latest telemetry packet at 1..60 Hz plus lap_completed & status events."""
    await websocket.accept()
    interval = 1.0 / hz
    last_seq_sent: Optional[int] = None
    try:
        while True:
            latest = live_telemetry_service.get_latest()
            if latest is not None and latest.seq != last_seq_sent:
                last_seq_sent = latest.seq
                await websocket.send_json({"type": "frame", "data": latest.model_dump(mode="json")})

            for lap_ev in live_telemetry_service.pop_lap_events():
                await websocket.send_json({"type": "lap_completed", "data": lap_ev.model_dump(mode="json")})

            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        return

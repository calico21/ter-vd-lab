"""FastAPI lifespan hooks managing the UDP telemetry bridge and live telemetry service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from api.core.config import settings
from api.services.live_telemetry import live_telemetry_service
from api.services.udp_bridge import telemetry_bridge


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await telemetry_bridge.start()
    if settings.live_autostart:
        try:
            await live_telemetry_service.start()
        except OSError:
            pass
    try:
        yield
    finally:
        await live_telemetry_service.stop()
        await telemetry_bridge.stop()

"""FastAPI application factory wiring middleware, lifecycle, and versioned `/api/v1` routers."""

from __future__ import annotations

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute

from api import __version__
from api.core.config import settings
from api.core.lifecycle import lifespan
from api.routers import (
    export_bridge,
    health,
    kinematics,
    live,
    models_catalog,
    optimizations,
    sessions,
    setups,
    simulation,
    telemetry_ws,
    tires,
    trackside,
    vault,
    vehicle,
    vehicles,
    whatif,
)


def _alias_without_api_prefix(source: APIRouter) -> APIRouter:
    """Clone routes from a legacy `/api/...` router without the `/api` prefix."""
    cloned = APIRouter(tags=list(source.tags))
    for route in source.routes:
        if isinstance(route, APIRoute):
            path = route.path
            if path.startswith("/api/"):
                path = path[4:]
            elif path == "/api":
                path = "/"
            cloned.add_api_route(
                path=path,
                endpoint=route.endpoint,
                methods=list(route.methods or ["GET"]),
                response_model=route.response_model,
                name=route.name,
                summary=route.summary,
                description=route.description,
                status_code=route.status_code,
            )
    return cloned


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.title,
        version=__version__,
        description=settings.description,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allow_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Versioned /api/v1 surface
    v1 = APIRouter(prefix="/api/v1")
    v1.include_router(_alias_without_api_prefix(health.router))
    v1.include_router(vehicles.router)
    v1.include_router(kinematics.router)
    v1.include_router(optimizations.router)
    v1.include_router(live.router)
    v1.include_router(_alias_without_api_prefix(setups.router))
    v1.include_router(export_bridge.router)

    # Correlation Lab routers under /api/v1/correlation
    correlation_v1 = APIRouter(prefix="/correlation", tags=["correlation"])
    for mod in (vault, tires, sessions, trackside, whatif, simulation, models_catalog):
        correlation_v1.include_router(_alias_without_api_prefix(mod.router))
    v1.include_router(correlation_v1)

    app.include_router(v1)

    # Backward-compatible root /api/... routes & WebSocket stream
    app.include_router(health.router)
    app.include_router(telemetry_ws.router)
    app.include_router(vehicle.router)
    app.include_router(models_catalog.router)
    app.include_router(sessions.router)
    app.include_router(tires.router)
    app.include_router(setups.router)
    app.include_router(simulation.router)
    app.include_router(vault.router)
    app.include_router(trackside.router)
    app.include_router(whatif.router)

    return app

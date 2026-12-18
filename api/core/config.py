"""Centralized configuration and filesystem paths for the TeR Vehicle Dynamics API."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from pydantic import BaseModel, Field

API_DIR: Path = Path(__file__).resolve().parent.parent
REPO_ROOT: Path = API_DIR.parent


def _load_dotenv_if_present(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.is_file():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


_DOTENV_VALUES = _load_dotenv_if_present(REPO_ROOT / ".env")


def _env(key: str, default: str) -> str:
    return os.environ.get(key, _DOTENV_VALUES.get(key, default)).strip()


def _resolve_rel(raw: str) -> Path:
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()


class ApiSettings(BaseModel):
    """Application settings resolved from environment / `.env` with relative defaults."""

    title: str = "TeR Vehicle Dynamics & 3D Kinematics API"
    description: str = (
        "Versioned FastAPI backend (/api/v1) for SSOT vehicles, 3D kinematics solver "
        "contracts, SHA-256 caching, Godot UDP bridge, and Correlation Lab."
    )
    vehicles_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("VEHICLES_DIR", "./vehicles")))
    godot_repo_path: Path = Field(default_factory=lambda: _resolve_rel(_env("GODOT_REPO_PATH", "../vehicle-dynamics")))
    datasets_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("DATASETS_DIR", "../datasets")))
    vd_lab_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("VD_LAB_DIR", "./vd_correlation_lab")))
    exports_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("EXPORTS_DIR", "./exports")))
    cache_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("CACHE_DIR", "./outputs/cache")))
    dil_sessions_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("DIL_SESSIONS_DIR", "./outputs/dil_sessions")))
    live_sessions_dir: Path = Field(default_factory=lambda: _resolve_rel(_env("LIVE_SESSIONS_DIR", "./outputs/live_sessions")))
    lab_index_db: Path = Field(default_factory=lambda: _resolve_rel(_env("LAB_INDEX_DB", "./outputs/lab_index.db")))
    live_udp_host: str = Field(default_factory=lambda: _env("LIVE_UDP_HOST", "127.0.0.1"))
    live_udp_port: int = Field(default_factory=lambda: int(_env("LIVE_UDP_PORT", "9876")))
    live_autostart: bool = Field(
        default_factory=lambda: _env(
            "LIVE_AUTOSTART",
            "false" if os.environ.get("PYTEST_CURRENT_TEST") else "true",
        ).lower()
        == "true"
    )
    live_ring_buffer_size: int = Field(default_factory=lambda: int(_env("LIVE_RING_BUFFER_SIZE", "6000")))
    legacy_udp_bridge_enabled: bool = Field(
        default_factory=lambda: _env("LEGACY_UDP_BRIDGE_ENABLED", "false").lower() == "true"
    )
    cors_allow_origins: Tuple[str, ...] = Field(
        default_factory=lambda: tuple(
            o.strip()
            for o in _env(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
            ).split(",")
            if o.strip()
        )
    )
    udp_telemetry_host: str = "127.0.0.1"
    udp_telemetry_port: int = Field(default_factory=lambda: int(_env("LEGACY_UDP_TELEMETRY_PORT", "9878")))
    udp_command_host: str = "127.0.0.1"
    udp_command_port: int = 9877
    udp_live_timeout_s: float = 1.5
    ws_stream_hz: float = 60.0


settings = ApiSettings()

# Backward-compatible module-level constants for existing routers/services
API_TITLE: str = settings.title
API_DESCRIPTION: str = settings.description
PYTHON_BIN: str = _env("PYTHON_BIN", sys.executable)

UDP_TELEMETRY_HOST: str = settings.udp_telemetry_host
UDP_TELEMETRY_PORT: int = settings.udp_telemetry_port
UDP_COMMAND_HOST: str = settings.udp_command_host
UDP_COMMAND_PORT: int = settings.udp_command_port
UDP_LIVE_TIMEOUT_S: float = settings.udp_live_timeout_s
WS_STREAM_HZ: float = settings.ws_stream_hz

VEHICLE_CONFIG_DIR: Path = settings.vehicles_dir / "ter27_4wd"
SETUPS_DIR: Path = VEHICLE_CONFIG_DIR / "setups"
DIL_SESSIONS_DIR: Path = settings.dil_sessions_dir
VALIDATION_VAULT_DIR: Path = settings.vd_lab_dir / "results"
VAULT_CATALOG_PATH: Path = VALIDATION_VAULT_DIR / "master_metrics_catalog.json"
SKIDPAD_PARITY_PATH: Path = (
    VALIDATION_VAULT_DIR / "03_torque_vectoring_and_4wd_control" / "godot_skidpad_parity_trace.json"
)
SETUP_REPORT_PATH: Path = (
    VALIDATION_VAULT_DIR
    / "04_setup_and_fsg_optimization"
    / "trackside_setup_optimization_report.json"
)

SOLVE_DYNAMIC_SCRIPT: Path = (
    settings.vd_lab_dir / "optimization" / "lap_time_sim" / "solve_dynamic_events_casadi.py"
)
SOLVE_FULL_LAP_SCRIPT: Path = (
    settings.vd_lab_dir / "optimization" / "lap_time_sim" / "solve_full_lap_ocp.py"
)

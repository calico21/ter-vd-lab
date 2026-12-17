"""Loader and SHA-256 fingerprint utilities for `vehicles/<vehicle_id>/` SSOT."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from kinematics_core.schemas.subsystems import VehicleSSOTBundle

REQUIRED_SSOT_FILES: tuple[str, ...] = (
    "manifest.json",
    "hardpoints_3d.json",
    "vehicle.json",
    "suspension.json",
    "steering.json",
    "tires.json",
    "brakes.json",
    "powertrain.json",
    "aero.json",
    "compliance.json",
    "sensor_calibration.json",
)


def list_vehicle_ids(vehicles_dir: Path, *, include_templates: bool = False) -> List[str]:
    """Return sorted vehicle_ids found under `vehicles_dir`."""
    if not vehicles_dir.is_dir():
        return []
    ids: List[str] = []
    for entry in sorted(vehicles_dir.iterdir()):
        if not entry.is_dir():
            continue
        if not include_templates and entry.name.startswith("_"):
            continue
        if (entry / "manifest.json").is_file():
            ids.append(entry.name)
    return ids


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_vehicle_ssot(vehicle_dir: Path) -> VehicleSSOTBundle:
    """Load and strictly validate a complete vehicle SSOT directory."""
    if not vehicle_dir.is_dir():
        raise FileNotFoundError(f"Vehicle SSOT directory does not exist: {vehicle_dir}")

    missing = [fname for fname in REQUIRED_SSOT_FILES if not (vehicle_dir / fname).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Vehicle SSOT '{vehicle_dir.name}' is missing required files: {missing}"
        )

    pkg_path = vehicle_dir / "packaging_constraints.json"
    pkg_data = _read_json(pkg_path) if pkg_path.is_file() else {}

    return VehicleSSOTBundle(
        manifest=_read_json(vehicle_dir / "manifest.json"),
        hardpoints_3d=_read_json(vehicle_dir / "hardpoints_3d.json"),
        vehicle=_read_json(vehicle_dir / "vehicle.json"),
        suspension=_read_json(vehicle_dir / "suspension.json"),
        steering=_read_json(vehicle_dir / "steering.json"),
        tires=_read_json(vehicle_dir / "tires.json"),
        brakes=_read_json(vehicle_dir / "brakes.json"),
        powertrain=_read_json(vehicle_dir / "powertrain.json"),
        aero=_read_json(vehicle_dir / "aero.json"),
        compliance=_read_json(vehicle_dir / "compliance.json"),
        sensor_calibration=_read_json(vehicle_dir / "sensor_calibration.json"),
        packaging_constraints=pkg_data,
    )


def compute_vehicle_sha256(vehicle_dir: Path) -> str:
    """Compute a deterministic SHA-256 hash over all SSOT JSON files of a vehicle."""
    h = hashlib.sha256()
    for fname in sorted(REQUIRED_SSOT_FILES):
        fpath = vehicle_dir / fname
        if fpath.is_file():
            h.update(fname.encode("utf-8"))
            h.update(b"\0")
            h.update(fpath.read_bytes())
            h.update(b"\0")
    return h.hexdigest()

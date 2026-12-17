#!/usr/bin/env python3
"""Controlled SSOT-to-Godot export bridge (`ter-vd-lab` -> `../vehicle-dynamics`).

Reads strictly from `ter-vd-lab/vehicles/<vehicle_id>/`, validates Pydantic v2
schemas, filters only Godot runtime files, writes atomically, and emits
`export_manifest.json` with per-file SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

LAB_ROOT = Path(__file__).resolve().parents[1]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.schemas.manifest import VehicleStatus

# Explicit allow-list of runtime files & directories consumed by Godot's VehicleConfig.gd
RUNTIME_FILES: tuple[str, ...] = (
    "vehicle.json",
    "suspension.json",
    "tires.json",
    "brakes.json",
    "powertrain.json",
    "aero.json",
    "tv_4wd_config.json",
)
RUNTIME_DIRS: tuple[str, ...] = (
    "setups",
    "setup_presets",
    "tv_maps",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_commit_hash(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "uncommitted"


def _collect_export_payload(
    src_dir: Path,
    vehicle_id: str,
    allow_draft: bool,
) -> tuple[Dict[str, bytes], str]:
    bundle = load_vehicle_ssot(src_dir)

    if bundle.manifest.status == VehicleStatus.DRAFT and not allow_draft:
        raise ValueError(
            f"Refusing to export '{vehicle_id}': status is 'draft' (pass --allow-draft to override)."
        )
    if not bundle.manifest.godot_export_enabled and not allow_draft:
        raise ValueError(
            f"Refusing to export '{vehicle_id}': godot_export_enabled is false."
        )

    files_bytes: Dict[str, bytes] = {}
    for fname in RUNTIME_FILES:
        fpath = src_dir / fname
        if fpath.is_file():
            files_bytes[fname] = fpath.read_bytes()

    for dname in RUNTIME_DIRS:
        dpath = src_dir / dname
        if dpath.is_dir():
            for child in sorted(dpath.rglob("*")):
                if child.is_file():
                    rel = child.relative_to(src_dir).as_posix()
                    files_bytes[rel] = child.read_bytes()

    # Self-contained sensor hygiene calibration inside Godot vehicle dir
    if bundle.sensor_calibration.calibration_present and bundle.sensor_calibration.channels:
        calib_name = f"sensor_hygiene_calibration_{vehicle_id.split('_')[0]}.json"
        files_bytes[calib_name] = (
            json.dumps(bundle.sensor_calibration.channels, indent=2) + "\n"
        ).encode("utf-8")
        if "vehicle.json" in files_bytes:
            veh_data = json.loads(files_bytes["vehicle.json"].decode("utf-8"))
            veh_data["sensor_hygiene_calibration_file"] = (
                f"res://Scenes/Vehicle/Config/vehicles/{vehicle_id}/{calib_name}"
            )
            files_bytes["vehicle.json"] = (json.dumps(veh_data, indent=2) + "\n").encode("utf-8")

    return files_bytes, bundle.manifest.status.value


def export_vehicle_to_godot(
    *,
    vehicle_id: str,
    vehicles_dir: Optional[Path] = None,
    godot_repo_path: Optional[Path] = None,
    target_dir: Optional[Path] = None,
    apply: bool = False,
    allow_draft: bool = False,
) -> Dict[str, Any]:
    """Validate and export a single SSOT vehicle to Godot runtime config directory."""
    v_root = (vehicles_dir or (LAB_ROOT / "vehicles")).resolve()
    src_dir = v_root / vehicle_id
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Vehicle SSOT directory not found: {src_dir}")

    if target_dir is not None:
        dest_dir = target_dir.resolve()
    else:
        g_repo = (
            godot_repo_path
            or Path(os.environ.get("GODOT_REPO_PATH", str(LAB_ROOT.parent / "vehicle-dynamics")))
        ).resolve()
        dest_dir = g_repo / "src" / "mirena_sim" / "Scenes" / "Vehicle" / "Config" / "vehicles" / vehicle_id

    files_bytes, status_val = _collect_export_payload(src_dir, vehicle_id, allow_draft=allow_draft)

    manifest_data: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "vehicle_id": vehicle_id,
        "source_status": status_val,
        "source_git_commit": _git_commit_hash(LAB_ROOT),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": not apply,
        "files": {
            rel: {"sha256": _sha256_bytes(raw), "bytes": len(raw)}
            for rel, raw in sorted(files_bytes.items())
        },
    }

    if apply:
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"export_{vehicle_id}_", dir=str(dest_dir.parent)) as tmp_str:
            tmp_dir = Path(tmp_str)
            for rel, raw in files_bytes.items():
                out_file = tmp_dir / rel
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(raw)
            (tmp_dir / "export_manifest.json").write_text(
                json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8"
            )
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            shutil.move(str(tmp_dir), str(dest_dir))

    return {
        "vehicle_id": vehicle_id,
        "dry_run": not apply,
        "applied": apply,
        "target_dir": str(dest_dir),
        "files": sorted(files_bytes.keys()),
        "manifest": manifest_data,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export validated SSOT vehicle to Godot.")
    parser.add_argument("--vehicle", required=True, help="Vehicle ID (e.g. ter26_rwd, ter27_4wd)")
    parser.add_argument("--vehicles-dir", type=Path, default=LAB_ROOT / "vehicles")
    parser.add_argument("--target-dir", type=Path, default=None, help="Optional override target directory")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing (default)")
    parser.add_argument("--apply", action="store_true", help="Write validated runtime files to Godot")
    parser.add_argument("--allow-draft", action="store_true", help="Allow exporting draft vehicles")
    args = parser.parse_args()

    apply_flag = bool(args.apply and not args.dry_run)
    try:
        res = export_vehicle_to_godot(
            vehicle_id=args.vehicle,
            vehicles_dir=args.vehicles_dir,
            target_dir=args.target_dir,
            apply=apply_flag,
            allow_draft=args.allow_draft,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mode = "APPLIED" if res["applied"] else "DRY-RUN"
    print(f"[{mode}] {res['vehicle_id']} -> {res['target_dir']} ({len(res['files'])} files)")
    for f in res["files"]:
        sha = res["manifest"]["files"][f]["sha256"][:12]
        print(f"  - {f} ({sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

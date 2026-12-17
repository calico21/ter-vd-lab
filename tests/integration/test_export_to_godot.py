"""Integration tests for `scripts/export_to_godot.py` using isolated `tmp_path`."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from scripts.export_to_godot import export_vehicle_to_godot

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_export_blocks_draft_by_default(tmp_path: Path) -> None:
    vdir = tmp_path / "vehicles"
    shutil.copytree(VEHICLES_DIR / "_template", vdir / "ter28_draft")

    manifest = json.loads((vdir / "ter28_draft" / "manifest.json").read_text(encoding="utf-8"))
    manifest["vehicle_id"] = "ter28_draft"
    manifest["status"] = "draft"
    (vdir / "ter28_draft" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    veh = json.loads((vdir / "ter28_draft" / "vehicle.json").read_text(encoding="utf-8"))
    veh["vehicle_id"] = "ter28_draft"
    (vdir / "ter28_draft" / "vehicle.json").write_text(json.dumps(veh), encoding="utf-8")

    with pytest.raises(ValueError, match="status is 'draft'"):
        export_vehicle_to_godot(
            vehicle_id="ter28_draft",
            vehicles_dir=vdir,
            target_dir=tmp_path / "out_godot",
            apply=True,
        )


def test_export_dry_run_and_apply_with_sha256_manifest(tmp_path: Path) -> None:
    target = tmp_path / "godot_vehicles" / "ter26_rwd"

    dry = export_vehicle_to_godot(
        vehicle_id="ter26_rwd",
        vehicles_dir=VEHICLES_DIR,
        target_dir=target,
        apply=False,
    )
    assert dry["dry_run"] is True
    assert dry["applied"] is False
    assert not target.exists()

    applied = export_vehicle_to_godot(
        vehicle_id="ter26_rwd",
        vehicles_dir=VEHICLES_DIR,
        target_dir=target,
        apply=True,
    )
    assert applied["applied"] is True
    assert target.is_dir()

    # SSOT-only files must NOT be exported to Godot
    assert not (target / "manifest.json").exists()
    assert not (target / "hardpoints_3d.json").exists()
    assert not (target / "compliance.json").exists()

    # Runtime files + export_manifest.json must exist and match SHA-256
    manifest_file = target / "export_manifest.json"
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["vehicle_id"] == "ter26_rwd"
    assert "vehicle.json" in manifest["files"]

    for rel, info in manifest["files"].items():
        fpath = target / rel
        assert fpath.is_file()
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == info["sha256"]

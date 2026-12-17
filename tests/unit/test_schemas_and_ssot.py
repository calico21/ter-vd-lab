"""Unit tests for Vehicle SSOT schemas, tire variant strictness, and real vehicles."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from kinematics_core.io.ssot_loader import list_vehicle_ids, load_vehicle_ssot
from kinematics_core.schemas.compliance import ComplianceMode
from kinematics_core.schemas.manifest import TireVariant, VehicleStatus

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_all_ssot_vehicles_and_template_validate() -> None:
    ids = list_vehicle_ids(VEHICLES_DIR, include_templates=True)
    assert "ter26_rwd" in ids
    assert "ter27_4wd" in ids
    assert "_template" in ids

    for vid in ids:
        bundle = load_vehicle_ssot(VEHICLES_DIR / vid)
        assert bundle.compliance.mode == ComplianceMode.RIGID_ONLY
        if vid in ("ter26_rwd", "ter27_4wd"):
            assert bundle.manifest.status == VehicleStatus.VALIDATED
            assert bundle.hardpoints_3d.front_left.defined is True
            assert bundle.hardpoints_3d.rear_left.defined is True


def test_rejects_r20_r25b_mix(tmp_path: Path) -> None:
    vdir = tmp_path / "ter_mix"
    shutil.copytree(VEHICLES_DIR / "_template", vdir)

    manifest = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    manifest["vehicle_id"] = "ter_mix"
    manifest["tire_variant"] = TireVariant.R25B.value
    (vdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    veh = json.loads((vdir / "vehicle.json").read_text(encoding="utf-8"))
    veh["vehicle_id"] = "ter_mix"
    (vdir / "vehicle.json").write_text(json.dumps(veh), encoding="utf-8")

    # tires.json still declares R20 -> must raise ValidationError
    with pytest.raises(ValidationError, match="Strict tire variant mismatch"):
        load_vehicle_ssot(vdir)


def test_rejects_invalid_hardpoint_defined_without_coords(tmp_path: Path) -> None:
    vdir = tmp_path / "ter_bad_hp"
    shutil.copytree(VEHICLES_DIR / "_template", vdir)

    hp = json.loads((vdir / "hardpoints_3d.json").read_text(encoding="utf-8"))
    hp["front_left"]["lca_front"] = {
        "defined": True,
        "coords_m": None,
        "provenance": "cad_nominal",
    }
    (vdir / "hardpoints_3d.json").write_text(json.dumps(hp), encoding="utf-8")

    with pytest.raises(ValidationError, match="defined=True must provide coords_m"):
        load_vehicle_ssot(vdir)

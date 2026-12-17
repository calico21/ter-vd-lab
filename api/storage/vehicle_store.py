"""Atomic filesystem store for SSOT vehicles, immutable revisions, setups, and constraints."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from kinematics_core.io.ssot_loader import (
    REQUIRED_SSOT_FILES,
    compute_vehicle_sha256,
    load_vehicle_ssot,
)
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.manifest import VehicleManifest, VehicleStatus
from kinematics_core.schemas.packaging import PackagingConstraintsSchema
from kinematics_core.schemas.revisions import (
    HardpointDelta,
    RevisionDiffResponse,
    VehicleRevisionCreate,
    VehicleRevisionRecord,
)


class FrozenVehicleError(Exception):
    """Raised when attempting to mutate a `frozen_release` vehicle (HTTP 409)."""


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class VehicleStore:
    """Manages SSOT vehicle directories, immutable revisions, setups, and packaging constraints."""

    def __init__(self, vehicles_dir: Path) -> None:
        self.vehicles_dir = vehicles_dir.resolve()

    def _vdir(self, vehicle_id: str) -> Path:
        vdir = (self.vehicles_dir / vehicle_id).resolve()
        if not vdir.is_dir():
            raise FileNotFoundError(f"Vehicle '{vehicle_id}' not found")
        return vdir

    def _ensure_not_frozen(self, vdir: Path) -> VehicleManifest:
        bundle = load_vehicle_ssot(vdir)
        if bundle.manifest.status == VehicleStatus.FROZEN_RELEASE:
            raise FrozenVehicleError(
                f"Vehicle '{bundle.manifest.vehicle_id}' is frozen_release; clone it to a draft to edit."
            )
        return bundle.manifest

    def create_or_clone(
        self,
        *,
        vehicle_id: str,
        source_vehicle_id: str = "_template",
        display_name: Optional[str] = None,
        status: VehicleStatus = VehicleStatus.DRAFT,
    ) -> VehicleManifest:
        dst = self.vehicles_dir / vehicle_id
        if dst.exists():
            raise ValueError(f"Vehicle '{vehicle_id}' already exists")
        src = self._vdir(source_vehicle_id)

        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("revisions"))
        manifest_data = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
        manifest_data["vehicle_id"] = vehicle_id
        manifest_data["display_name"] = display_name or vehicle_id
        manifest_data["status"] = status.value
        manifest_data["godot_export_enabled"] = False
        atomic_write_json(dst / "manifest.json", manifest_data)

        veh_data = json.loads((dst / "vehicle.json").read_text(encoding="utf-8"))
        veh_data["vehicle_id"] = vehicle_id
        veh_data["display_name"] = display_name or vehicle_id
        atomic_write_json(dst / "vehicle.json", veh_data)

        bundle = load_vehicle_ssot(dst)
        return bundle.manifest

    def patch_manifest(self, vehicle_id: str, patch: Dict[str, Any]) -> VehicleManifest:
        vdir = self._vdir(vehicle_id)
        self._ensure_not_frozen(vdir)
        data = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
        for k, v in patch.items():
            if v is not None and k != "vehicle_id":
                data[k] = v
        manifest = VehicleManifest(**data)
        atomic_write_json(vdir / "manifest.json", manifest.model_dump(mode="json"))
        return manifest

    def get_hardpoints(self, vehicle_id: str) -> Hardpoints3DSchema:
        vdir = self._vdir(vehicle_id)
        return load_vehicle_ssot(vdir).hardpoints_3d

    def put_hardpoints(self, vehicle_id: str, hp: Hardpoints3DSchema) -> Hardpoints3DSchema:
        vdir = self._vdir(vehicle_id)
        self._ensure_not_frozen(vdir)
        atomic_write_json(vdir / "hardpoints_3d.json", hp.model_dump(mode="json"))
        load_vehicle_ssot(vdir)
        return hp

    def get_constraints(self, vehicle_id: str) -> PackagingConstraintsSchema:
        vdir = self._vdir(vehicle_id)
        return load_vehicle_ssot(vdir).packaging_constraints

    def put_constraints(
        self, vehicle_id: str, constraints: PackagingConstraintsSchema
    ) -> PackagingConstraintsSchema:
        vdir = self._vdir(vehicle_id)
        self._ensure_not_frozen(vdir)
        atomic_write_json(vdir / "packaging_constraints.json", constraints.model_dump(mode="json"))
        return constraints

    # --- Immutable Revisions ---
    def _revisions_dir(self, vdir: Path) -> Path:
        return vdir / "revisions"

    def list_revisions(self, vehicle_id: str) -> List[VehicleRevisionRecord]:
        vdir = self._vdir(vehicle_id)
        rdir = self._revisions_dir(vdir)
        if not rdir.is_dir():
            return []
        records: List[VehicleRevisionRecord] = []
        for f in sorted(rdir.glob("rev_*.json")):
            records.append(VehicleRevisionRecord(**json.loads(f.read_text(encoding="utf-8"))))
        return records

    def create_revision(
        self, vehicle_id: str, req: VehicleRevisionCreate
    ) -> VehicleRevisionRecord:
        vdir = self._vdir(vehicle_id)
        bundle = load_vehicle_ssot(vdir)
        existing = self.list_revisions(vehicle_id)
        next_idx = len(existing) + 1
        rev_id = f"rev_{next_idx:04d}"
        parent_id = existing[-1].revision_id if existing else None

        payload_files: Dict[str, Any] = {}
        for fname in (*REQUIRED_SSOT_FILES, "packaging_constraints.json"):
            fpath = vdir / fname
            if fpath.is_file():
                payload_files[fname] = json.loads(fpath.read_text(encoding="utf-8"))

        rec = VehicleRevisionRecord(
            revision_id=rev_id,
            parent_revision_id=parent_id,
            created_at_iso=datetime.now(timezone.utc).isoformat(),
            author=req.author,
            label=req.label,
            notes=req.notes,
            sha256=compute_vehicle_sha256(vdir),
            status=bundle.manifest.status.value,
            summary_kpis={},
            payload_files=payload_files,
        )
        rdir = self._revisions_dir(vdir)
        rdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(rdir / f"{rev_id}.json", rec.model_dump(mode="json"))
        return rec

    def diff_revisions(self, vehicle_id: str, rev_a: str, rev_b: str) -> RevisionDiffResponse:
        vdir = self._vdir(vehicle_id)
        rdir = self._revisions_dir(vdir)
        pa = rdir / f"{rev_a}.json"
        pb = rdir / f"{rev_b}.json"
        if not pa.is_file() or not pb.is_file():
            raise FileNotFoundError(f"Revision '{rev_a}' or '{rev_b}' not found")

        rec_a = VehicleRevisionRecord(**json.loads(pa.read_text(encoding="utf-8")))
        rec_b = VehicleRevisionRecord(**json.loads(pb.read_text(encoding="utf-8")))

        hp_a = rec_a.payload_files.get("hardpoints_3d.json", {})
        hp_b = rec_b.payload_files.get("hardpoints_3d.json", {})
        deltas: List[HardpointDelta] = []

        for axle in ("front_left", "rear_left"):
            ax_a = hp_a.get(axle, {})
            ax_b = hp_b.get(axle, {})
            keys = sorted(set(ax_a.keys()) | set(ax_b.keys()))
            for k in keys:
                va = ax_a.get(k)
                vb = ax_b.get(k)
                if not (isinstance(va, dict) or isinstance(vb, dict)):
                    continue
                ca = va.get("coords_m") if isinstance(va, dict) else None
                cb = vb.get("coords_m") if isinstance(vb, dict) else None
                if ca != cb:
                    d_mm = None
                    norm_mm = None
                    if ca is not None and cb is not None:
                        dx = (cb[0] - ca[0]) * 1000.0
                        dy = (cb[1] - ca[1]) * 1000.0
                        dz = (cb[2] - ca[2]) * 1000.0
                        d_mm = (round(dx, 4), round(dy, 4), round(dz, 4))
                        norm_mm = round(math.sqrt(dx * dx + dy * dy + dz * dz), 4)
                    deltas.append(
                        HardpointDelta(
                            axle=axle,
                            hardpoint=k,
                            coords_a_m=tuple(ca) if ca else None,
                            coords_b_m=tuple(cb) if cb else None,
                            delta_mm=d_mm,
                            norm_delta_mm=norm_mm,
                        )
                    )

        changed_fields: Dict[str, Dict[str, Any]] = {}
        for fname in sorted(set(rec_a.payload_files.keys()) | set(rec_b.payload_files.keys())):
            fa = rec_a.payload_files.get(fname)
            fb = rec_b.payload_files.get(fname)
            if fa != fb:
                changed_fields[fname] = {"changed": True}

        return RevisionDiffResponse(
            vehicle_id=vehicle_id,
            rev_a=rev_a,
            rev_b=rev_b,
            hardpoint_deltas=deltas,
            changed_fields=changed_fields,
        )

    # --- Setups CRUD ---
    def list_setups(self, vehicle_id: str) -> List[Dict[str, Any]]:
        vdir = self._vdir(vehicle_id)
        sdir = vdir / "setups"
        if not sdir.is_dir():
            return []
        out = []
        for f in sorted(sdir.glob("*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            out.append({"setup_id": f.stem, "data": data})
        return out

    def get_setup(self, vehicle_id: str, setup_id: str) -> Dict[str, Any]:
        vdir = self._vdir(vehicle_id)
        fpath = vdir / "setups" / f"{setup_id}.json"
        if not fpath.is_file():
            raise FileNotFoundError(f"Setup '{setup_id}' not found")
        return {"setup_id": setup_id, "data": json.loads(fpath.read_text(encoding="utf-8"))}

    def put_setup(self, vehicle_id: str, setup_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        vdir = self._vdir(vehicle_id)
        self._ensure_not_frozen(vdir)
        sdir = vdir / "setups"
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(sdir / f"{setup_id}.json", data)
        return {"setup_id": setup_id, "data": data}

    def delete_setup(self, vehicle_id: str, setup_id: str) -> None:
        vdir = self._vdir(vehicle_id)
        self._ensure_not_frozen(vdir)
        fpath = vdir / "setups" / f"{setup_id}.json"
        if not fpath.is_file():
            raise FileNotFoundError(f"Setup '{setup_id}' not found")
        fpath.unlink()

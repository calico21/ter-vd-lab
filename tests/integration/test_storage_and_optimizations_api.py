"""Integration tests for vehicle storage, revisions, setups CRUD, and SQLite optimizations API."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from api.core.config import settings
from api.main import app
from api.storage.job_store import JobStore
from kinematics_core.schemas.optimization import (
    OptimizationCandidate,
    OptimizationJobCreate,
    OptimizationJobStatus,
)

LAB_ROOT = Path(__file__).resolve().parents[2]
REAL_VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_full_storage_revisions_setups_and_optimizations_flow(tmp_path: Path, monkeypatch) -> None:
    v_dir = tmp_path / "vehicles"
    v_dir.mkdir()
    shutil.copytree(REAL_VEHICLES_DIR / "_template", v_dir / "_template")
    shutil.copytree(REAL_VEHICLES_DIR / "ter27_4wd", v_dir / "ter27_4wd")
    db_path = tmp_path / "lab_index.db"

    monkeypatch.setattr(settings, "vehicles_dir", v_dir)
    monkeypatch.setattr(settings, "lab_index_db", db_path)

    client = TestClient(app)

    # 1. Clone ter27_4wd -> ter28_draft
    r_clone = client.post(
        "/api/v1/vehicles",
        json={"vehicle_id": "ter28_draft", "source_vehicle_id": "ter27_4wd", "display_name": "TeR28 Draft"},
    )
    assert r_clone.status_code == 201

    # 2. Create rev_0001, edit hardpoints, create rev_0002, diff
    r_rev1 = client.post("/api/v1/vehicles/ter28_draft/revisions", json={"label": "Init"})
    assert r_rev1.status_code == 201

    hp = client.get("/api/v1/vehicles/ter28_draft/hardpoints").json()
    hp["front_left"]["tie_inner"]["coords_m"][2] += 0.003
    r_put_hp = client.put("/api/v1/vehicles/ter28_draft/hardpoints", json=hp)
    assert r_put_hp.status_code == 200

    r_rev2 = client.post("/api/v1/vehicles/ter28_draft/revisions", json={"label": "Tie +3mm"})
    assert r_rev2.status_code == 201

    r_diff = client.get("/api/v1/vehicles/ter28_draft/revisions/diff?rev_a=rev_0001&rev_b=rev_0002")
    assert r_diff.status_code == 200
    assert abs(r_diff.json()["hardpoint_deltas"][0]["delta_mm"][2] - 3.0) < 1e-3

    # 3. Setups CRUD
    r_setup = client.post(
        "/api/v1/vehicles/ter28_draft/setups",
        json={"setup_id": "skidpad_v2", "data": {"spring_front": 40000}},
    )
    assert r_setup.status_code == 201
    assert client.get("/api/v1/vehicles/ter28_draft/setups/skidpad_v2").status_code == 200
    assert client.delete("/api/v1/vehicles/ter28_draft/setups/skidpad_v2").status_code == 204

    # 4. Constraints PUT/GET
    c_data = client.get("/api/v1/vehicles/ter28_draft/constraints").json()
    c_data["defined"] = True
    assert client.put("/api/v1/vehicles/ter28_draft/constraints", json=c_data).status_code == 200

    # 5. Optimization jobs SQLite CRUD + promote
    r_opt = client.post(
        "/api/v1/optimizations",
        json={
            "vehicle_id": "ter28_draft",
            "label": "Test opt",
            "tags": ["unit"],
            "design_variables": [
                {"axle": "front_left", "hardpoint": "tie_inner", "axis": "z", "lower_bound_m": 0.13, "upper_bound_m": 0.16}
            ],
            "objectives": [{"metric": "bump_steer", "direction": "minimize"}],
        },
    )
    assert r_opt.status_code == 201
    job_id = r_opt.json()["job_id"]
    assert r_opt.json()["status"] in (
        OptimizationJobStatus.QUEUED.value,
        OptimizationJobStatus.RUNNING.value,
        OptimizationJobStatus.COMPLETED.value,
    )

    # Attach candidate directly via JobStore to test promote
    jstore = JobStore(db_path)
    jstore.add_candidates(
        job_id,
        [
            OptimizationCandidate(
                candidate_id="cand_test",
                variables={"front_left.tie_inner.z": 0.151},
                kpis={"bump_steer": 0.01},
                objectives={"bump_steer": 0.01},
                feasible=True,
                synthetic_preview=True,
            )
        ],
    )
    r_prom = client.post(f"/api/v1/optimizations/{job_id}/promote", json={"candidate_id": "cand_test"})
    assert r_prom.status_code == 200
    hp_after = client.get("/api/v1/vehicles/ter28_draft/hardpoints").json()
    assert abs(hp_after["front_left"]["tie_inner"]["coords_m"][2] - 0.151) < 1e-9

    r_cancel = client.post(f"/api/v1/optimizations/{job_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == OptimizationJobStatus.CANCELLED.value

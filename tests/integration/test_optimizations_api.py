"""Integration tests for Phase 3 `/api/v1/optimizations` + SQLite persistence + promote."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from api.core.app_factory import create_app
from api.core.config import settings
from api.storage.job_store import JobStore
from kinematics_core.io.ssot_loader import load_vehicle_ssot


def _make_payload(vehicle_id: str, mode: str = "nlp_ift_ipopt"):
    bundle = load_vehicle_ssot(settings.vehicles_dir / vehicle_id)
    fl = bundle.hardpoints_3d.front_left
    return {
        "vehicle_id": vehicle_id,
        "label": f"API test {mode}",
        "tags": [mode, "pytest"],
        "design_variables": [
            {
                "axle": "front_left",
                "hardpoint": "lca_front",
                "axis": "z",
                "lower_bound_m": fl.lca_front.coords_m[2] - 0.01,
                "upper_bound_m": fl.lca_front.coords_m[2] + 0.01,
            },
            {
                "axle": "front_left",
                "hardpoint": "tie_inner",
                "axis": "z",
                "lower_bound_m": fl.tie_inner.coords_m[2] - 0.01,
                "upper_bound_m": fl.tie_inner.coords_m[2] + 0.01,
            },
        ],
        "objectives": [
            {"metric": "anti_dive_pct", "direction": "maximize", "weight": 1.0},
            {"metric": "bump_steer_deg_per_m", "direction": "minimize", "weight": 0.5},
        ],
        "constraints": [
            {"name": "sigma_min_jacobian", "kind": "jacobian_sigma_min", "lower": 0.001}
        ],
        "solver_config": {
            "mode": mode,
            "poses_grid": {"heave_pts": 3, "heave_max_m": 0.015},
            "seed": 42,
            "max_iters": 15,
        },
    }


def test_optimizations_submit_poll_persist_cancel_and_promote(tmp_path: Path, monkeypatch):
    # Use isolated SQLite DB and temporary clone of ter27_4wd so real SSOT is never mutated
    tmp_db = tmp_path / "lab_index_test.db"
    tmp_vehicles = tmp_path / "vehicles"
    shutil.copytree(settings.vehicles_dir / "ter27_4wd", tmp_vehicles / "ter27_clone")
    # Patch clone vehicle_id in both manifest.json and vehicle.json
    for fname in ("manifest.json", "vehicle.json"):
        fp = tmp_vehicles / "ter27_clone" / fname
        fp.write_text(
            fp.read_text(encoding="utf-8").replace('"ter27_4wd"', '"ter27_clone"'),
            encoding="utf-8",
        )

    monkeypatch.setattr(settings, "lab_index_db", tmp_db)
    monkeypatch.setattr(settings, "vehicles_dir", tmp_vehicles)

    app = create_app()
    with TestClient(app) as client:
        # 1. Submit IPOPT job
        r = client.post("/api/v1/optimizations", json=_make_payload("ter27_clone", "nlp_ift_ipopt"))
        assert r.status_code == 201, r.text
        job_id = r.json()["job_id"]

        # 2. Poll until completed
        status = r.json()["status"]
        detail = r.json()
        for _ in range(120):
            gr = client.get(f"/api/v1/optimizations/{job_id}")
            assert gr.status_code == 200
            detail = gr.json()
            status = detail["status"]
            if status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)

        assert status == "completed", detail
        assert detail["synthetic_preview"] is False
        assert len(detail["candidates"]) >= 1
        assert len(detail["undefined_packaging_constraints"]) >= 1
        cand_id = detail["candidates"][0]["candidate_id"]

        # 3. Promote candidate onto temporary clone creating a new revision
        pr = client.post(
            f"/api/v1/optimizations/{job_id}/promote",
            json={"candidate_id": cand_id, "create_revision": True},
        )
        assert pr.status_code == 200, pr.text
        assert pr.json()["promoted"] is True
        assert pr.json()["revision_id"] is not None
        # Validate promoted clone passes SSOT validation
        load_vehicle_ssot(tmp_vehicles / "ter27_clone")

        # 4. Submit & cancel an NSGA-II job
        r2 = client.post("/api/v1/optimizations", json=_make_payload("ter27_clone", "pareto_nsga2"))
        assert r2.status_code == 201
        job2_id = r2.json()["job_id"]
        cr = client.post(f"/api/v1/optimizations/{job2_id}/cancel")
        assert cr.status_code == 200
        assert cr.json()["status"] == "cancelled"

    # 5. Persistence after re-initializing JobStore
    store_reload = JobStore(tmp_db)
    reloaded = store_reload.get_job(job_id)
    assert reloaded.status.value == "completed"
    assert len(reloaded.candidates) >= 1

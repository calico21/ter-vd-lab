"""Integration tests for versioned FastAPI `/api/v1` contract."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_v1_health_and_vehicles() -> None:
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_list = client.get("/api/v1/vehicles")
    assert r_list.status_code == 200
    ids = [item["vehicle_id"] for item in r_list.json()]
    assert "ter26_rwd" in ids
    assert "ter27_4wd" in ids

    r_detail = client.get("/api/v1/vehicles/ter26_rwd")
    assert r_detail.status_code == 200
    body = r_detail.json()
    assert body["vehicle_id"] == "ter26_rwd"
    assert len(body["sha256"]) == 64


def test_v1_kinematics_returns_structured_501_and_422() -> None:
    # Invalid payload -> 422
    r_bad = client.post("/api/v1/kinematics/solve-point", json={})
    assert r_bad.status_code == 422

    # Valid payload -> structured 501 (Phase 1 pending)
    r_501 = client.post(
        "/api/v1/kinematics/solve-point",
        json={"vehicle_id": "ter27_4wd", "heave_m": 0.01},
    )
    assert r_501.status_code == 501
    detail = r_501.json()["detail"]
    assert detail["status"] == "not_implemented"
    assert detail["phase"] == "phase_1_pending"
    assert detail["endpoint"] == "/api/v1/kinematics/solve-point"


def test_v1_export_promote_dry_run() -> None:
    r = client.post("/api/v1/export/promote", json={"vehicle_id": "ter26_rwd"})
    assert r.status_code == 200
    data = r.json()
    assert data["dry_run"] is True
    assert data["applied"] is False
    assert "vehicle.json" in data["files"]

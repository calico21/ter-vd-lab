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


def test_v1_kinematics_endpoints_200_cache_422_and_501() -> None:
    # 1. Invalid payload -> 422
    r_bad = client.post("/api/v1/kinematics/solve-point", json={})
    assert r_bad.status_code == 422

    # 2. Missing hardpoints (_template) -> 422
    r_tmpl = client.post(
        "/api/v1/kinematics/solve-point",
        json={"vehicle_id": "_template", "heave_m": 0.0},
    )
    assert r_tmpl.status_code == 422

    # 3. coupled_dynamic -> 501
    r_501 = client.post(
        "/api/v1/kinematics/solve-point",
        json={"vehicle_id": "ter27_4wd", "model_level": "coupled_dynamic"},
    )
    assert r_501.status_code == 501

    # 4. solve-point -> 200 + cache_hit on repeat
    payload_pt = {"vehicle_id": "ter27_4wd", "heave_m": 0.012, "roll_rad": 0.005}
    r_pt1 = client.post("/api/v1/kinematics/solve-point", json=payload_pt)
    assert r_pt1.status_code == 200
    assert r_pt1.json()["max_residual_m"] < 1e-11
    r_pt2 = client.post("/api/v1/kinematics/solve-point", json=payload_pt)
    assert r_pt2.status_code == 200
    assert r_pt2.json()["cache_hit"] is True

    # 5. sweep -> 200
    r_sw = client.post(
        "/api/v1/kinematics/sweep",
        json={
            "vehicle_id": "ter26_rwd",
            "mode": "heave",
            "min_val": -0.02,
            "max_val": 0.02,
            "num_points": 5,
        },
    )
    assert r_sw.status_code == 200
    assert r_sw.json()["result"]["converged_all"] is True

    # 6. forces -> 200
    r_frc = client.post(
        "/api/v1/kinematics/forces",
        json={"vehicle_id": "ter26_rwd", "heave_m": 0.0},
    )
    assert r_frc.status_code == 200
    assert len(r_frc.json()["result"]) == 4

    # 7. sensitivity -> 200
    r_sens = client.post(
        "/api/v1/kinematics/sensitivity",
        json={"vehicle_id": "ter26_rwd", "target_kpi": "bump_steer_rad_per_m"},
    )
    assert r_sens.status_code == 200
    assert len(r_sens.json()["result"]["ranked_hardpoints"]) > 0

    # 8. montecarlo -> 200
    r_mc = client.post(
        "/api/v1/kinematics/montecarlo",
        json={"vehicle_id": "ter26_rwd", "num_samples": 20, "seed": 7},
    )
    assert r_mc.status_code == 200
    assert r_mc.json()["result"]["convergence_rate"] == 1.0


def test_v1_export_promote_dry_run() -> None:
    r = client.post("/api/v1/export/promote", json={"vehicle_id": "ter26_rwd"})
    assert r.status_code == 200
    data = r.json()
    assert data["dry_run"] is True
    assert data["applied"] is False
    assert "vehicle.json" in data["files"]

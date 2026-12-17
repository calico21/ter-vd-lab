"""Integration tests for `/api/v1/kinematics/target-metrics` and `/solve-targets`."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_target_metrics_catalog_and_solve_targets_api() -> None:
    r_cat = client.get("/api/v1/kinematics/target-metrics")
    assert r_cat.status_code == 200
    metrics = [m["metric"] for m in r_cat.json()]
    assert "anti_dive_pct" in metrics
    assert "on_plane" in metrics
    assert "coplanar" in metrics
    assert "link_force_n" in metrics

    payload = {
        "vehicle_id": "ter26_rwd",
        "free_variables": [
            {"corner": "front_axle", "hardpoint": "uca_front", "axes": ["x", "z"]},
        ],
        "conditions": [
            {"id": "ad", "kind": "kpi", "metric": "anti_dive_pct", "corner": "FL", "operator": "==", "target": 44.0},
        ],
    }
    r1 = client.post("/api/v1/kinematics/solve-targets", json=payload)
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["result"]["feasible"] is True
    assert abs(body1["result"]["condition_results"][0]["residual"]) < 1e-3

    # Second identical call hits SHA-256 cache
    r2 = client.post("/api/v1/kinematics/solve-targets", json=payload)
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True

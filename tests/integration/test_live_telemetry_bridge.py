"""Integration tests for UDP Live Telemetry Bridge, Lap Segmenter, Recorder, and WebSocket."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from api.services.live_telemetry import live_telemetry_service


def test_live_udp_loopback_lap_segmentation_recording_and_ws(tmp_path: Path) -> None:
    live_telemetry_service.clear()

    async def _send_udp_sequence() -> None:
        port = await live_telemetry_service.start(host="127.0.0.1", port=0)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Lap 1: 5 packets (with seq gap 2 -> 4 to test packets_dropped)
            for idx, seq in enumerate((1, 2, 4, 5, 6)):
                pkt = {
                    "schema_version": 1,
                    "t_sim_s": idx * 0.1,
                    "seq": seq,
                    "vehicle_id": "ter27_4wd",
                    "setup_name": "skidpad",
                    "lap_number": 1,
                    "lap_time_s": idx * 0.1,
                    "dist_m": idx * 5.0,
                    "vx": 15.0 + idx,
                    "ay": 9.81,
                    "ax": -2.0,
                    "p_dc_kw": 25.0,
                    "delta_z_m": [0.01, -0.01, 0.005, -0.005],
                    "steer_rad": 0.12,
                }
                sock.sendto(json.dumps(pkt).encode("utf-8"), ("127.0.0.1", port))
                await asyncio.sleep(0.005)

            # Lap 2: 5 packets (faster) -> triggers Lap 1 completion
            for idx in range(5):
                pkt = {
                    "schema_version": 1,
                    "t_sim_s": 0.5 + idx * 0.08,
                    "seq": 7 + idx,
                    "vehicle_id": "ter27_4wd",
                    "setup_name": "skidpad",
                    "lap_number": 2,
                    "lap_time_s": idx * 0.08,
                    "dist_m": idx * 5.0,
                    "vx": 17.0 + idx,
                    "ay": 11.5,
                    "ax": -3.0,
                    "p_dc_kw": 28.0,
                    "delta_z_m": [0.01, -0.01, 0.005, -0.005],
                    "steer_rad": 0.14,
                }
                sock.sendto(json.dumps(pkt).encode("utf-8"), ("127.0.0.1", port))
                await asyncio.sleep(0.005)

            await asyncio.sleep(0.05)
        finally:
            sock.close()
            await live_telemetry_service.stop()

    asyncio.run(_send_udp_sequence())

    client = TestClient(app)
    status = client.get("/api/v1/live/status").json()
    assert status["packets_received"] == 10
    assert status["packets_dropped"] == 1
    assert status["active_vehicle_id"] == "ter27_4wd"

    # Force freeze Lap 2
    assert client.post("/api/v1/live/lap-reset").status_code == 200
    laps = client.get("/api/v1/live/laps").json()
    assert len(laps) == 2
    assert laps[1]["best_lap"] is True

    cmp_res = client.get("/api/v1/live/laps/compare?lap_a=1&lap_b=2")
    assert cmp_res.status_code == 200
    assert len(cmp_res.json()["delta_t_s"]) > 0

    # Recording in tmp_path
    rec_path = live_telemetry_service.set_recording(True, label="test", sessions_dir=tmp_path)
    assert rec_path is not None
    live_telemetry_service.ingest_packet({"schema_version": 1, "seq": 12, "t_sim_s": 1.0})
    live_telemetry_service.set_recording(False)
    assert Path(rec_path).is_file()
    assert len(Path(rec_path).read_text(encoding="utf-8").splitlines()) == 1

    # WebSocket stream
    with client.websocket_connect("/api/v1/live/ws?hz=30") as ws:
        msg = ws.receive_json()
        assert msg["type"] in ("frame", "lap_completed")

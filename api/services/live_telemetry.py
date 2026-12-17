"""Asyncio UDP Live Telemetry receiver, circular ring buffer, lap segmenter, and recorder."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from api.core.config import settings
from api.schemas.live import (
    LapCompareResponse,
    LapData,
    LapSummary,
    LiveSessionStatus,
    LiveTelemetryPacket,
)
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.solver.contracts import KinematicsPointRequest, solve_kinematics_point


class _LiveUdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, service: "LiveTelemetryService") -> None:
        self._service = service

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        try:
            raw = json.loads(data.decode("utf-8"))
            if isinstance(raw, dict):
                self._service.ingest_packet(raw)
        except Exception:
            pass

    def error_received(self, exc: Exception) -> None:
        pass


class LiveTelemetryService:
    """Manages UDP ingestion, ring buffer, automatic lap segmentation, and JSONL recording."""

    def __init__(self, max_laps: int = 50) -> None:
        self._transport: Optional[asyncio.DatagramTransport] = None
        self.bind_host: str = settings.live_udp_host
        self.bind_port: int = settings.live_udp_port
        self._buffer: Deque[LiveTelemetryPacket] = deque(maxlen=settings.live_ring_buffer_size)
        self._rx_times: Deque[float] = deque(maxlen=256)

        self.packets_received: int = 0
        self.packets_dropped: int = 0
        self._last_seq: Optional[int] = None
        self._last_rx_mono: Optional[float] = None

        self._max_laps = max_laps
        self._current_lap_packets: List[LiveTelemetryPacket] = []
        self._completed_laps: Dict[int, LapData] = {}
        self._completed_lap_events: Deque[LapSummary] = deque(maxlen=32)

        self.recording_enabled: bool = False
        self.recording_path: Optional[Path] = None
        self._recording_fh: Any = None

    async def start(self, host: Optional[str] = None, port: Optional[int] = None) -> int:
        if self._transport is not None:
            return self.bind_port
        h = host or self.bind_host
        p = self.bind_port if port is None else port
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _LiveUdpProtocol(self),
            local_addr=(h, p),
        )
        self._transport = transport
        sock = transport.get_extra_info("socket")
        if sock is not None:
            self.bind_host, self.bind_port = sock.getsockname()[:2]
        return self.bind_port

    async def stop(self) -> None:
        self.set_recording(False)
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    def clear(self) -> None:
        self._buffer.clear()
        self._rx_times.clear()
        self.packets_received = 0
        self.packets_dropped = 0
        self._last_seq = None
        self._last_rx_mono = None
        self._current_lap_packets.clear()
        self._completed_laps.clear()
        self._completed_lap_events.clear()

    def set_recording(self, enabled: bool, label: Optional[str] = None, sessions_dir: Optional[Path] = None) -> Optional[str]:
        if not enabled:
            self.recording_enabled = False
            if self._recording_fh is not None:
                self._recording_fh.close()
                self._recording_fh = None
            return str(self.recording_path) if self.recording_path else None

        root = (sessions_dir or settings.live_sessions_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        tag = f"_{label}" if label else ""
        self.recording_path = root / f"live_session_{ts}{tag}.jsonl"
        self._recording_fh = self.recording_path.open("a", encoding="utf-8")
        self.recording_enabled = True
        return str(self.recording_path)

    def ingest_packet(self, raw: Dict[str, Any]) -> LiveTelemetryPacket:
        pkt = LiveTelemetryPacket.model_validate(raw)
        now = time.monotonic()
        self._last_rx_mono = now
        self._rx_times.append(now)
        self.packets_received += 1

        if self._last_seq is not None and pkt.seq > self._last_seq + 1:
            self.packets_dropped += pkt.seq - self._last_seq - 1
        self._last_seq = pkt.seq

        self._buffer.append(pkt)

        # Segment laps on lap_number change or t_sim_s reset
        if self._current_lap_packets:
            prev = self._current_lap_packets[-1]
            if pkt.lap_number != prev.lap_number or pkt.t_sim_s + 0.5 < prev.t_sim_s:
                self._freeze_current_lap()
        self._current_lap_packets.append(pkt)

        if self.recording_enabled and self._recording_fh is not None:
            self._recording_fh.write(pkt.model_dump_json() + "\n")
            self._recording_fh.flush()

        return pkt

    def _freeze_current_lap(self) -> Optional[LapData]:
        pkts = self._current_lap_packets
        if len(pkts) < 2:
            self._current_lap_packets = []
            return None

        lap_num = pkts[0].lap_number
        t_arr = [p.lap_time_s for p in pkts]
        lap_time_s = max(t_arr[-1] - t_arr[0], pkts[-1].lap_time_s, 0.0)
        dist_arr = [p.dist_m for p in pkts]
        distance_m = max(dist_arr[-1] - dist_arr[0], 0.0)
        vx_arr = [math.hypot(p.vx, p.vy) for p in pkts]
        ay_g = [p.ay / 9.81 for p in pkts]
        ax_g = [p.ax / 9.81 for p in pkts]

        # Energy kWh via trapezoidal integration of p_dc_kw over t_sim_s
        energy_kwh = 0.0
        for i in range(1, len(pkts)):
            dt = max(pkts[i].t_sim_s - pkts[i - 1].t_sim_s, 0.0)
            p_avg = 0.5 * (pkts[i].p_dc_kw + pkts[i - 1].p_dc_kw)
            energy_kwh += (p_avg * dt) / 3600.0

        stall_pct = 100.0 * sum(1 for p in pkts if p.front_stalled) / len(pkts)
        front_sat_pct = 100.0 * sum(1 for p in pkts if max(abs(p.alpha_rad[0]), abs(p.alpha_rad[1])) > 0.14) / len(pkts)
        rear_sat_pct = 100.0 * sum(1 for p in pkts if max(abs(p.alpha_rad[2]), abs(p.alpha_rad[3])) > 0.14) / len(pkts)

        summary = LapSummary(
            lap_number=lap_num,
            lap_time_s=round(lap_time_s, 4),
            sample_count=len(pkts),
            distance_m=round(distance_m, 3),
            v_max_ms=round(max(vx_arr), 3),
            peak_ay_g=round(max(abs(v) for v in ay_g), 3),
            peak_brake_g=round(max((-v for v in ax_g), default=0.0), 3),
            energy_kwh=round(energy_kwh, 5),
            diffuser_stall_pct=round(stall_pct, 2),
            front_sat_pct=round(front_sat_pct, 2),
            rear_sat_pct=round(rear_sat_pct, 2),
            cones_hit=max(p.cones_hit for p in pkts),
            best_lap=False,
            synthetic_preview=False,
        )
        lap_data = LapData(
            summary=summary,
            dist_m=dist_arr,
            t_s=t_arr,
            vx_ms=vx_arr,
            ay_g=ay_g,
            ax_g=ax_g,
            steer_rad=[p.steer_rad for p in pkts],
            throttle=[p.throttle for p in pkts],
            brake=[p.brake for p in pkts],
            pos_x=[p.pos_ros[0] for p in pkts],
            pos_y=[p.pos_ros[1] for p in pkts],
            delta_z_m=[list(p.delta_z_m) for p in pkts],
        )

        if len(self._completed_laps) >= self._max_laps:
            oldest = min(self._completed_laps.keys())
            self._completed_laps.pop(oldest, None)

        self._completed_laps[lap_num] = lap_data
        self._refresh_best_lap()
        self._completed_lap_events.append(self._completed_laps[lap_num].summary)
        self._current_lap_packets = []
        return lap_data

    def _refresh_best_lap(self) -> None:
        if not self._completed_laps:
            return
        best_num = min(
            self._completed_laps.keys(),
            key=lambda k: self._completed_laps[k].summary.lap_time_s,
        )
        for k, ld in self._completed_laps.items():
            ld.summary.best_lap = (k == best_num)

    def force_lap_reset(self) -> Optional[LapSummary]:
        ld = self._freeze_current_lap()
        return ld.summary if ld else None

    def pop_lap_events(self) -> List[LapSummary]:
        out = list(self._completed_lap_events)
        self._completed_lap_events.clear()
        return out

    def get_status(self) -> LiveSessionStatus:
        age = (time.monotonic() - self._last_rx_mono) if self._last_rx_mono is not None else None
        connected = age is not None and age <= 2.0
        eff_hz = 0.0
        if len(self._rx_times) >= 2:
            span = self._rx_times[-1] - self._rx_times[0]
            if span > 1e-6:
                eff_hz = round((len(self._rx_times) - 1) / span, 2)

        latest = self._buffer[-1] if self._buffer else None
        return LiveSessionStatus(
            listening=self._transport is not None,
            connected=connected,
            bind_host=self.bind_host,
            bind_port=self.bind_port,
            packets_received=self.packets_received,
            packets_dropped=self.packets_dropped,
            last_packet_age_s=round(age, 3) if age is not None else None,
            effective_hz=eff_hz,
            active_vehicle_id=latest.vehicle_id if latest else None,
            active_setup_name=latest.setup_name if latest else None,
            export_sha256=latest.export_sha256 if latest else None,
            active_track=latest.track_name if latest else None,
            current_lap=latest.lap_number if latest else 1,
            recording_enabled=self.recording_enabled,
            recording_path=str(self.recording_path) if self.recording_path else None,
        )

    def get_latest(self) -> Optional[LiveTelemetryPacket]:
        return self._buffer[-1] if self._buffer else None

    def get_buffer(self, seconds: float = 10.0, max_points: int = 600) -> List[LiveTelemetryPacket]:
        if not self._buffer:
            return []
        t_end = self._buffer[-1].t_sim_s
        t_start = t_end - seconds
        filtered = [p for p in self._buffer if p.t_sim_s >= t_start]
        if len(filtered) <= max_points:
            return filtered
        step = max(1, len(filtered) // max_points)
        return filtered[::step][:max_points]

    def list_laps(self) -> List[LapSummary]:
        return [self._completed_laps[k].summary for k in sorted(self._completed_laps.keys())]

    def get_lap(self, lap_number: int) -> LapData:
        if lap_number not in self._completed_laps:
            raise KeyError(f"Lap {lap_number} not found")
        return self._completed_laps[lap_number]

    def compare_laps(self, lap_a: int, lap_b: int, num_points: int = 200) -> LapCompareResponse:
        la = self.get_lap(lap_a)
        lb = self.get_lap(lap_b)
        d_min = max(la.dist_m[0], lb.dist_m[0])
        d_max = min(la.dist_m[-1], lb.dist_m[-1])
        if d_max <= d_min:
            d_grid = np.array(la.dist_m, dtype=np.float64)
        else:
            d_grid = np.linspace(d_min, d_max, num_points)

        t_a = np.interp(d_grid, la.dist_m, la.t_s) - la.t_s[0]
        t_b = np.interp(d_grid, lb.dist_m, lb.t_s) - lb.t_s[0]
        vx_a = np.interp(d_grid, la.dist_m, la.vx_ms)
        vx_b = np.interp(d_grid, lb.dist_m, lb.vx_ms)
        ay_a = np.interp(d_grid, la.dist_m, la.ay_g)
        ay_b = np.interp(d_grid, lb.dist_m, lb.ay_g)

        return LapCompareResponse(
            lap_a=lap_a,
            lap_b=lap_b,
            dist_m=[round(float(v), 3) for v in d_grid],
            delta_t_s=[round(float(v), 5) for v in (t_b - t_a)],
            vx_a_ms=[round(float(v), 3) for v in vx_a],
            vx_b_ms=[round(float(v), 3) for v in vx_b],
            ay_a_g=[round(float(v), 3) for v in ay_a],
            ay_b_g=[round(float(v), 3) for v in ay_b],
        )

    def resolve_latest_kinematics(self) -> Dict[str, Any]:
        pkt = self.get_latest()
        if pkt is None:
            raise ValueError("No live telemetry packet received yet.")
        vdir = settings.vehicles_dir / pkt.vehicle_id
        bundle = load_vehicle_ssot(vdir)
        heave = 0.5 * (pkt.z_front_m + pkt.z_rear_m)
        res = solve_kinematics_point(
            bundle,
            KinematicsPointRequest(
                vehicle_id=pkt.vehicle_id,
                heave_m=heave,
                roll_rad=pkt.roll_rad,
                pitch_rad=pkt.pitch_rad,
                steer_wheel_rad=pkt.steer_rad * bundle.steering.steering_ratio,
            ),
        )
        return res.model_dump(mode="json")


live_telemetry_service = LiveTelemetryService()

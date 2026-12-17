"""Pydantic v2 schemas for Live UDP Telemetry, Lap Segmentation, and WebSocket streaming."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class LiveTelemetryPacket(BaseModel):
    """Schema v1 UDP telemetry packet from Godot (`TelemetryUdpSender.gd`)."""

    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    t_sim_s: float = 0.0
    seq: int = 0
    vehicle_id: str = "ter27_4wd"
    setup_name: str = "default"
    export_sha256: Optional[str] = None
    track_name: str = "unknown"
    drive_mode: str = "unknown"

    lap_number: int = 1
    lap_time_s: float = 0.0
    dist_m: float = 0.0
    pos_ros: Tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0
    cones_hit: int = 0

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    steer_rad: float = 0.0

    # 4 corners [FL, FR, RL, RR]
    delta_z_m: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    wheel_steer_rad: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    camber_rad: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    fz_n: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    fx_n: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    fy_n: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    mz_nm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    kappa: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    alpha_rad: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    omega_rads: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    t_tire_c: List[float] = Field(default_factory=lambda: [55.0, 55.0, 55.0, 55.0])
    t_disc_c: List[float] = Field(default_factory=lambda: [40.0, 40.0, 40.0, 40.0])
    t_drive_nm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    t_regen_nm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    t_mech_nm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])

    z_front_m: float = 0.0
    z_rear_m: float = 0.0
    front_stalled: bool = False
    p_dc_kw: float = 0.0
    v_dc_v: float = 540.0
    soc: float = 0.95
    mz_req_nm: float = 0.0
    wz_ref_rads: float = 0.0
    tc_active: bool = False
    abs_active: bool = False
    mu_hat: float = 1.5


class LiveSessionStatus(BaseModel):
    listening: bool
    connected: bool
    bind_host: str
    bind_port: int
    packets_received: int
    packets_dropped: int
    last_packet_age_s: Optional[float] = None
    effective_hz: float = 0.0
    active_vehicle_id: Optional[str] = None
    active_setup_name: Optional[str] = None
    export_sha256: Optional[str] = None
    active_track: Optional[str] = None
    current_lap: int = 1
    recording_enabled: bool = False
    recording_path: Optional[str] = None


class LapSummary(BaseModel):
    lap_number: int
    lap_time_s: float
    sample_count: int
    distance_m: float
    v_max_ms: float
    peak_ay_g: float
    peak_brake_g: float
    energy_kwh: float
    diffuser_stall_pct: float
    front_sat_pct: float
    rear_sat_pct: float
    cones_hit: int
    best_lap: bool = False
    synthetic_preview: bool = False


class LapData(BaseModel):
    summary: LapSummary
    dist_m: List[float]
    t_s: List[float]
    vx_ms: List[float]
    ay_g: List[float]
    ax_g: List[float]
    steer_rad: List[float]
    throttle: List[float]
    brake: List[float]
    pos_x: List[float]
    pos_y: List[float]
    delta_z_m: List[List[float]]


class LapCompareResponse(BaseModel):
    lap_a: int
    lap_b: int
    dist_m: List[float]
    delta_t_s: List[float]
    vx_a_ms: List[float]
    vx_b_ms: List[float]
    ay_a_g: List[float]
    ay_b_g: List[float]


class LiveRecordingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    label: Optional[str] = None

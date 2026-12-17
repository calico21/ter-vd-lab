#!/usr/bin/env python3
"""
Layer 1: Universal Telemetry Stream Adapter (.mcap ROS 2 + .parquet).

Features:
  - Auto-discovers .mcap rosbags and .parquet logs across data/ and rosbags/.
  - Fast indexed binary MCAP + ROS 2 CDR decoder (uncompressed and zstd chunks),
    filtering heavy perception PointCloud2 chunks so 200-750 MB bags parse in < 2 s.
  - Causal resampling (zero-order causal hold, zero future lookahead) onto a uniform
    200 Hz (dt = 0.005 s) stream mapped to OnlineTelemetryFrame.
  - Explicit per-sample sensor availability and saturation masks so TeR_OnlineSysID
    automatically freezes non-observable parameters on TeR26 (missing pushrod pots,
    linear brake pressure transducer, front wheel encoders on MCAP, IR frames, or
    saturated steering |steer_deg| >= 20.5 deg).

Pure ASCII only.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import zstandard as _zstd
except Exception:  # pragma: no cover
    _zstd = None


TARGET_MCAP_TOPICS: Tuple[str, ...] = (
    "/sensors/imu",
    "/sensors/lidar/imu",
    "/sensors/imu/odom",
    "/sensors/wheel_speeds",
    "/control",
    "/state/car",
)


@dataclass(frozen=True)
class OnlineTelemetryFrame:
    """Single 200 Hz sample passed to TeROnlineSysID."""

    t_s: float
    vx_ms: float
    vy_ms: float
    wz_rads: float
    ax_ms2: float
    ay_ms2: float
    az_ms2: float
    delta_rad: float
    throttle: float
    brake: float
    p_brake_bar: float
    omega_fl_rads: float
    omega_fr_rads: float
    omega_rl_rads: float
    omega_rr_rads: float
    t_axle_cmd_nm: float
    pushrod_f_m: float
    pushrod_r_m: float
    t_tire_c: float
    has_front_wheel_speed: bool
    has_brake_pressure: bool
    has_pushrod_pots: bool
    has_ir_tire_temp: bool
    has_steering_angle: bool
    steer_saturated: bool
    valid_active: bool = True


@dataclass
class TelemetryStream:
    """Vectorized 200 Hz telemetry container supporting batch and per-frame replay."""

    source_path: str
    source_kind: str
    run_id: str
    dt_s: float
    n_steps: int
    topics_discovered: List[str]
    sensor_flags: Dict[str, bool]

    t_s: np.ndarray
    vx_ms: np.ndarray
    vy_ms: np.ndarray
    wz_rads: np.ndarray
    ax_ms2: np.ndarray
    ay_ms2: np.ndarray
    az_ms2: np.ndarray
    delta_rad: np.ndarray
    throttle: np.ndarray
    brake: np.ndarray
    p_brake_bar: np.ndarray
    omega_fl_rads: np.ndarray
    omega_fr_rads: np.ndarray
    omega_rl_rads: np.ndarray
    omega_rr_rads: np.ndarray
    t_axle_cmd_nm: np.ndarray
    pushrod_f_m: np.ndarray
    pushrod_r_m: np.ndarray
    t_tire_c: np.ndarray
    has_front_wheel_speed: np.ndarray
    has_brake_pressure: np.ndarray
    has_pushrod_pots: np.ndarray
    has_ir_tire_temp: np.ndarray
    has_steering_angle: np.ndarray
    steer_saturated: np.ndarray
    valid_active: np.ndarray

    def frame(self, k: int) -> OnlineTelemetryFrame:
        return OnlineTelemetryFrame(
            t_s=float(self.t_s[k]),
            vx_ms=float(self.vx_ms[k]),
            vy_ms=float(self.vy_ms[k]),
            wz_rads=float(self.wz_rads[k]),
            ax_ms2=float(self.ax_ms2[k]),
            ay_ms2=float(self.ay_ms2[k]),
            az_ms2=float(self.az_ms2[k]),
            delta_rad=float(self.delta_rad[k]),
            throttle=float(self.throttle[k]),
            brake=float(self.brake[k]),
            p_brake_bar=float(self.p_brake_bar[k]),
            omega_fl_rads=float(self.omega_fl_rads[k]),
            omega_fr_rads=float(self.omega_fr_rads[k]),
            omega_rl_rads=float(self.omega_rl_rads[k]),
            omega_rr_rads=float(self.omega_rr_rads[k]),
            t_axle_cmd_nm=float(self.t_axle_cmd_nm[k]),
            pushrod_f_m=float(self.pushrod_f_m[k]),
            pushrod_r_m=float(self.pushrod_r_m[k]),
            t_tire_c=float(self.t_tire_c[k]),
            has_front_wheel_speed=bool(self.has_front_wheel_speed[k]),
            has_brake_pressure=bool(self.has_brake_pressure[k]),
            has_pushrod_pots=bool(self.has_pushrod_pots[k]),
            has_ir_tire_temp=bool(self.has_ir_tire_temp[k]),
            has_steering_angle=bool(self.has_steering_angle[k]),
            steer_saturated=bool(self.steer_saturated[k]),
            valid_active=bool(self.valid_active[k]),
        )

    def iter_frames(self, step: int = 1) -> Iterator[OnlineTelemetryFrame]:
        for k in range(0, self.n_steps, max(1, int(step))):
            yield self.frame(k)


def discover_telemetry_sources(repo_root: Optional[Path] = None) -> Dict[str, List[Path]]:
    """Scan workspace data/, rosbags/, and root for .mcap and .parquet telemetry logs."""
    root = repo_root or Path(__file__).resolve().parents[3]
    scan_dirs = [
        root / "data",
        root / "data" / "telemetry_ter26" / "mcap",
        root / "data" / "telemetry_ter26_corrected",
        root / "rosbags",
        root,
    ]
    mcaps: List[Path] = []
    parquets: List[Path] = []
    seen_m: set[Path] = set()
    seen_p: set[Path] = set()
    for base in scan_dirs:
        if not base.exists():
            continue
        it = base.glob("*") if base == root else base.rglob("*")
        for p in it:
            if not p.is_file():
                continue
            name = p.name
            if ":Zone.Identifier" in name:
                continue
            rp = p.resolve()
            if p.suffix.lower() == ".mcap" and rp not in seen_m:
                seen_m.add(rp)
                mcaps.append(p)
            elif p.suffix.lower() == ".parquet" and rp not in seen_p:
                seen_p.add(rp)
                parquets.append(p)
    mcaps.sort()
    parquets.sort()
    return {"mcap": mcaps, "parquet": parquets}


def _causal_resample(t_src: np.ndarray, v_src: np.ndarray, t_grid: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Zero-order causal hold onto uniform t_grid (zero future lookahead)."""
    if len(t_src) == 0:
        return np.full(len(t_grid), float(default), dtype=np.float64)
    order = np.argsort(t_src, kind="mergesort")
    ts = t_src[order]
    vs = v_src[order]
    idx = np.searchsorted(ts, t_grid, side="right") - 1
    out = np.where(idx >= 0, vs[np.maximum(idx, 0)], float(default))
    return np.asarray(out, dtype=np.float64)


def _decode_cdr_header_skip(b: bytes) -> Tuple[float, int]:
    """Read std_msgs/Header stamp (s) and aligned offset immediately following frame_id."""
    sec, nsec, flen = struct.unpack_from("<iII", b, 0)
    return float(sec) + float(nsec) * 1e-9, 12 + int(flen)


def _parse_mcap_channels_and_chunks(f: Any) -> Tuple[Dict[int, Tuple[str, str]], List[Tuple[int, int, set[int]]]]:
    """Read MCAP summary Section for channels, schema names, and ChunkIndex offsets."""
    f.seek(0, 2)
    fsize = f.tell()
    if fsize < 45:
        raise ValueError("Invalid MCAP file (too small)")
    f.seek(-37, 2)
    op = f.read(1)[0]
    _ = struct.unpack("<Q", f.read(8))[0]
    if op != 0x02:
        raise ValueError("MCAP Footer record missing")
    sum_start, sum_off_start, _ = struct.unpack("<QQI", f.read(20))
    if sum_start == 0:
        raise ValueError("MCAP missing summary section")
    end = sum_off_start if sum_off_start > 0 else (fsize - 37)

    f.seek(sum_start)
    schemas: Dict[int, str] = {}
    channels: Dict[int, Tuple[str, str]] = {}
    chunk_idx: List[Tuple[int, int, set[int]]] = []
    while f.tell() < end:
        rec_op = f.read(1)[0]
        rec_len = struct.unpack("<Q", f.read(8))[0]
        data = f.read(rec_len)
        if rec_op == 0x03:  # Schema
            sid = struct.unpack_from("<H", data, 0)[0]
            nlen = struct.unpack_from("<I", data, 2)[0]
            schemas[sid] = data[6:6 + nlen].decode("utf-8", "replace")
        elif rec_op == 0x04:  # Channel
            cid, sid = struct.unpack_from("<HH", data, 0)
            tlen = struct.unpack_from("<I", data, 4)[0]
            topic = data[8:8 + tlen].decode("utf-8", "replace")
            channels[cid] = (topic, schemas.get(sid, "unknown"))
        elif rec_op == 0x08:  # ChunkIndex
            _, _, cs, cl = struct.unpack_from("<QQQQ", data, 0)
            mlen = struct.unpack_from("<I", data, 32)[0]
            cids = {struct.unpack_from("<H", data, mp)[0] for mp in range(36, 36 + mlen, 10)}
            chunk_idx.append((int(cs), int(cl), cids))
    return channels, chunk_idx


def _decompress_chunk(raw_data: bytes, compression: str) -> bytes:
    if not compression:
        return raw_data
    if compression == "zstd":
        if _zstd is None:
            raise RuntimeError("zstandard is required to read zstd-compressed MCAP chunks")
        return _zstd.ZstdDecompressor().decompress(raw_data)
    raise RuntimeError(f"Unsupported MCAP compression: {compression}")


def _decode_mcap_topics(
    mcap_path: Path,
    wanted_topics: Sequence[str] = TARGET_MCAP_TOPICS,
) -> Tuple[List[str], Dict[str, List[Tuple[float, Tuple[float, ...]]]]]:
    """Decode only targeted vehicle-dynamics topics from an MCAP bag cleanly and quickly."""
    topic_set = set(wanted_topics)
    decoded: Dict[str, List[Tuple[float, Tuple[float, ...]]]] = {t: [] for t in wanted_topics}

    with mcap_path.open("rb") as f:
        magic = f.read(8)
        if not magic.startswith(b"\x89MCAP0"):
            raise ValueError(f"Not a valid MCAP file: {mcap_path}")
        channels, chunk_idx = _parse_mcap_channels_and_chunks(f)
        all_topics = sorted({top for top, _ in channels.values()})
        want_cids = {cid: top for cid, (top, _) in channels.items() if top in topic_set}

        for cs, _, cids in chunk_idx:
            if not (cids & set(want_cids.keys())):
                continue
            f.seek(cs + 9)
            f.read(28)  # start_time, end_time, uncompressed_size, uncompressed_crc
            nlen = struct.unpack("<I", f.read(4))[0]
            comp = f.read(nlen).decode("utf-8", "replace")
            dlen = struct.unpack("<Q", f.read(8))[0]
            raw = _decompress_chunk(f.read(dlen), comp)

            pos = 0
            n_raw = len(raw)
            while pos < n_raw:
                rop = raw[pos]
                mrlen = struct.unpack_from("<Q", raw, pos + 1)[0]
                mdata = raw[pos + 9:pos + 9 + mrlen]
                pos += 9 + mrlen
                if rop != 0x05:
                    continue
                cid, _, ltime, _ = struct.unpack_from("<HIQQ", mdata, 0)
                top = want_cids.get(cid)
                if top is None:
                    continue
                b = mdata[26:]  # skip 22-byte MCAP header + 4-byte ROS 2 CDR encapsulation
                t_stamp, off = _decode_cdr_header_skip(b)
                t_msg = t_stamp if t_stamp > 1e6 else (float(ltime) * 1e-9)

                if top in ("/sensors/imu", "/sensors/lidar/imu"):
                    o8 = (off + 7) & ~7
                    wx, wy, wz = struct.unpack_from("<3d", b, o8 + 104)
                    ax, ay, az = struct.unpack_from("<3d", b, o8 + 200)
                    decoded[top].append((t_msg, (wz, ax, ay, az, wx, wy)))
                elif top == "/sensors/wheel_speeds":
                    o4 = (off + 3) & ~3
                    rl_rpm, rr_rpm = struct.unpack_from("<ff", b, o4)
                    decoded[top].append((t_msg, (float(rl_rpm), float(rr_rpm))))
                elif top == "/control":
                    o8 = (off + 7) & ~7
                    gas, steer_angle = struct.unpack_from("<dd", b, o8)
                    decoded[top].append((t_msg, (float(gas), float(steer_angle))))
                elif top == "/state/car":
                    o8 = (off + 7) & ~7
                    cflen = struct.unpack_from("<I", b, o8 + 24)[0]
                    o_uv = (o8 + 28 + cflen + 7) & ~7
                    u_vx, v_vy, om_wz = struct.unpack_from("<3d", b, o_uv)
                    decoded[top].append((t_msg, (float(u_vx), float(v_vy), float(om_wz))))
                elif top == "/sensors/imu/odom":
                    o4 = (off + 3) & ~3
                    cflen = struct.unpack_from("<I", b, o4)[0]
                    o_pose = (o4 + 4 + cflen + 7) & ~7
                    # PoseWithCovariance(7d + 36d = 344B), Twist starts at o_pose + 344
                    o_tw = o_pose + 344
                    if o_tw + 48 <= len(b):
                        vx_o, vy_o, _ = struct.unpack_from("<3d", b, o_tw)
                        _, _, wz_o = struct.unpack_from("<3d", b, o_tw + 24)
                        decoded[top].append((t_msg, (float(vx_o), float(vy_o), float(wz_o))))

    return all_topics, decoded


def load_mcap_stream(
    mcap_path: Path,
    dt: float = 0.005,
    wheel_r: float = 0.2032,
    g_ratio: float = 11.5,
    steer_sat_deg: float = 20.5,
) -> TelemetryStream:
    """Load and causally resample a ROS 2 .mcap rosbag to 200 Hz OnlineTelemetryFrame arrays."""
    topics, decoded = _decode_mcap_topics(mcap_path)
    imu_rows = decoded["/sensors/imu"] or decoded["/sensors/lidar/imu"]
    ws_rows = decoded["/sensors/wheel_speeds"]
    ctl_rows = decoded["/control"]
    car_rows = decoded["/state/car"] or decoded["/sensors/imu/odom"]
    if not imu_rows:
        raise ValueError(f"No IMU records decoded from {mcap_path}")

    t_all = [r[0] for rows in (imu_rows, ws_rows, ctl_rows, car_rows) if rows for r in rows]
    t0 = min(t_all)
    t1 = max(t_all)
    t_grid = np.arange(0.0, max(t1 - t0, dt), dt, dtype=np.float64)
    n = len(t_grid)

    t_imu = np.array([r[0] - t0 for r in imu_rows], dtype=np.float64)
    imu_v = np.array([r[1] for r in imu_rows], dtype=np.float64)
    wz = _causal_resample(t_imu, imu_v[:, 0], t_grid)
    ax = _causal_resample(t_imu, imu_v[:, 1], t_grid)
    ay = _causal_resample(t_imu, imu_v[:, 2], t_grid)
    az = _causal_resample(t_imu, imu_v[:, 3], t_grid)

    rpm_to_rads = 2.0 * math.pi / 60.0
    if ws_rows:
        t_ws = np.array([r[0] - t0 for r in ws_rows], dtype=np.float64)
        ws_v = np.array([r[1] for r in ws_rows], dtype=np.float64)
        om_rl = np.maximum(_causal_resample(t_ws, ws_v[:, 0], t_grid) * rpm_to_rads, 0.0)
        om_rr = np.maximum(_causal_resample(t_ws, ws_v[:, 1], t_grid) * rpm_to_rads, 0.0)
    else:
        om_rl = np.zeros(n, dtype=np.float64)
        om_rr = np.zeros(n, dtype=np.float64)

    if car_rows:
        t_car = np.array([r[0] - t0 for r in car_rows], dtype=np.float64)
        car_v = np.array([r[1] for r in car_rows], dtype=np.float64)
        vx = np.maximum(_causal_resample(t_car, car_v[:, 0], t_grid), 0.0)
        vy = _causal_resample(t_car, car_v[:, 1], t_grid)
    else:
        vx = 0.5 * (om_rl + om_rr) * wheel_r
        vy = np.zeros(n, dtype=np.float64)

    has_steer = bool(ctl_rows)
    if ctl_rows:
        t_ctl = np.array([r[0] - t0 for r in ctl_rows], dtype=np.float64)
        ctl_v = np.array([r[1] for r in ctl_rows], dtype=np.float64)
        gas = _causal_resample(t_ctl, ctl_v[:, 0], t_grid)
        delta_rad = _causal_resample(t_ctl, ctl_v[:, 1], t_grid)
        thr = np.clip(gas, 0.0, 1.0)
        brk = np.clip(-gas, 0.0, 1.0)
    else:
        thr = np.zeros(n, dtype=np.float64)
        brk = np.zeros(n, dtype=np.float64)
        delta_rad = np.zeros(n, dtype=np.float64)

    om_fl = np.zeros(n, dtype=np.float64)
    om_fr = np.zeros(n, dtype=np.float64)
    t_nom_tot = 2.0 * 21.0 * g_ratio * 0.96
    t_axle = thr * t_nom_tot - brk * 2800.0 * wheel_r
    steer_sat = np.abs(np.degrees(delta_rad)) >= steer_sat_deg

    return TelemetryStream(
        source_path=str(mcap_path),
        source_kind="mcap",
        run_id=mcap_path.stem,
        dt_s=float(dt),
        n_steps=n,
        topics_discovered=topics,
        sensor_flags={
            "has_front_wheel_speed": False,
            "has_brake_pressure": False,
            "has_pushrod_pots": False,
            "has_ir_tire_temp": False,
            "has_steering_angle": has_steer,
        },
        t_s=t_grid,
        vx_ms=vx,
        vy_ms=vy,
        wz_rads=wz,
        ax_ms2=ax,
        ay_ms2=ay,
        az_ms2=az,
        delta_rad=delta_rad,
        throttle=thr,
        brake=brk,
        p_brake_bar=np.zeros(n, dtype=np.float64),
        omega_fl_rads=om_fl,
        omega_fr_rads=om_fr,
        omega_rl_rads=om_rl,
        omega_rr_rads=om_rr,
        t_axle_cmd_nm=t_axle,
        pushrod_f_m=np.zeros(n, dtype=np.float64),
        pushrod_r_m=np.zeros(n, dtype=np.float64),
        t_tire_c=np.full(n, 20.0, dtype=np.float64),
        has_front_wheel_speed=np.zeros(n, dtype=bool),
        has_brake_pressure=np.zeros(n, dtype=bool),
        has_pushrod_pots=np.zeros(n, dtype=bool),
        has_ir_tire_temp=np.zeros(n, dtype=bool),
        has_steering_angle=np.full(n, has_steer, dtype=bool),
        steer_saturated=steer_sat,
        valid_active=(vx > 0.2),
    )


def load_parquet_stream(
    parquet_path: Path,
    run_id: Optional[str] = None,
    dt: float = 0.005,
    wheel_r: float = 0.2032,
    g_ratio: float = 11.5,
    steer_sat_deg: float = 20.5,
) -> TelemetryStream:
    """Load TeR26 corrected parquet run at 200 Hz with explicit observability masks."""
    df = pd.read_parquet(parquet_path)
    if run_id is not None:
        df = df[df["run_id"] == run_id]
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise ValueError(f"Empty parquet slice for run_id={run_id} in {parquet_path}")

    t_s = df["t_s"].to_numpy(dtype=np.float64)
    if len(t_s) > 1:
        dt_est = float(np.median(np.diff(t_s)))
    else:
        dt_est = float(dt)

    vx = df["vx_ref_ms"].to_numpy(dtype=np.float64)
    vy = df["vy_ekf_ms"].to_numpy(dtype=np.float64) if "vy_ekf_ms" in df else np.zeros(n)
    wz = df["wz_rads"].to_numpy(dtype=np.float64)
    ax = df["ax_cg_ms2"].to_numpy(dtype=np.float64)
    ay = df["ay_cg_ms2"].to_numpy(dtype=np.float64)
    az = df["az_cg_ms2"].to_numpy(dtype=np.float64) if "az_cg_ms2" in df else np.full(n, 9.81)
    delta_rad = df["delta_wheel_rad"].to_numpy(dtype=np.float64)
    steer_deg = df["steer_deg"].to_numpy(dtype=np.float64) if "steer_deg" in df else np.degrees(delta_rad) * 4.5
    thr = df["throttle"].to_numpy(dtype=np.float64)
    brk = df["brake"].to_numpy(dtype=np.float64)
    p_brk = df["bpps_bar_clean"].to_numpy(dtype=np.float64) if "bpps_bar_clean" in df else np.zeros(n)

    has_fl = "omega_fl_rads" in df and float(df["omega_fl_rads"].std()) > 0.1
    om_fl = df["omega_fl_rads"].to_numpy(dtype=np.float64) if has_fl else np.zeros(n)
    om_fr = df["omega_fr_rads"].to_numpy(dtype=np.float64) if "omega_fr_rads" in df else om_fl.copy()
    om_rl = df["omega_rl_rads"].to_numpy(dtype=np.float64)
    om_rr = df["omega_rr_rads"].to_numpy(dtype=np.float64)

    t_nom_tot = 2.0 * 21.0 * g_ratio * 0.96
    t_axle = thr * t_nom_tot - brk * 2800.0 * wheel_r

    has_pushrod = "pushrod_f_m" in df and "pushrod_r_m" in df and float(df["pushrod_f_m"].std()) > 1e-6
    pr_f = df["pushrod_f_m"].to_numpy(dtype=np.float64) if has_pushrod else np.zeros(n)
    pr_r = df["pushrod_r_m"].to_numpy(dtype=np.float64) if has_pushrod else np.zeros(n)

    # TeR26 logs carry default placeholder T_tire_rl_c = 20.0 C (ir_frames_found == 0) and binary/proxy brake
    has_ir = "T_tire_rl_c" in df and float(df["T_tire_rl_c"].std()) > 0.25
    t_tire = df["T_tire_rl_c"].to_numpy(dtype=np.float64) if "T_tire_rl_c" in df else np.full(n, 20.0)
    has_brk_p = "has_linear_brake_pressure" in df and bool(df["has_linear_brake_pressure"].any())

    steer_sat = np.abs(steer_deg) >= steer_sat_deg
    valid_act = (
        df["is_active"].to_numpy(dtype=bool) & df["valid_for_sysid"].to_numpy(dtype=bool)
        if ("is_active" in df and "valid_for_sysid" in df)
        else (vx > 1.0)
    )

    return TelemetryStream(
        source_path=str(parquet_path),
        source_kind="parquet",
        run_id=str(run_id or "all_runs"),
        dt_s=dt_est,
        n_steps=n,
        topics_discovered=sorted(df.columns.tolist()),
        sensor_flags={
            "has_front_wheel_speed": bool(has_fl),
            "has_brake_pressure": bool(has_brk_p),
            "has_pushrod_pots": bool(has_pushrod),
            "has_ir_tire_temp": bool(has_ir),
            "has_steering_angle": True,
        },
        t_s=t_s,
        vx_ms=vx,
        vy_ms=vy,
        wz_rads=wz,
        ax_ms2=ax,
        ay_ms2=ay,
        az_ms2=az,
        delta_rad=delta_rad,
        throttle=thr,
        brake=brk,
        p_brake_bar=p_brk,
        omega_fl_rads=om_fl,
        omega_fr_rads=om_fr,
        omega_rl_rads=om_rl,
        omega_rr_rads=om_rr,
        t_axle_cmd_nm=t_axle,
        pushrod_f_m=pr_f,
        pushrod_r_m=pr_r,
        t_tire_c=t_tire,
        has_front_wheel_speed=np.full(n, has_fl, dtype=bool),
        has_brake_pressure=np.full(n, has_brk_p, dtype=bool),
        has_pushrod_pots=np.full(n, has_pushrod, dtype=bool),
        has_ir_tire_temp=np.full(n, has_ir, dtype=bool),
        has_steering_angle=np.ones(n, dtype=bool),
        steer_saturated=steer_sat,
        valid_active=valid_act,
    )


def load_telemetry_stream(path: Path, run_id: Optional[str] = None, dt: float = 0.005) -> TelemetryStream:
    """Unified dispatcher loading either ROS 2 .mcap or .parquet into a 200 Hz TelemetryStream."""
    sfx = path.suffix.lower()
    if sfx == ".mcap":
        return load_mcap_stream(path, dt=dt)
    if sfx == ".parquet":
        return load_parquet_stream(path, run_id=run_id, dt=dt)
    raise ValueError(f"Unsupported telemetry format '{sfx}' for {path}")

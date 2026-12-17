#!/usr/bin/env python3
"""Export OpenAPI 3.1 schema and real-solver snapshot bundle for Google AI Studio."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

LAB_ROOT = Path(__file__).resolve().parents[1]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from api.main import app
from kinematics_core.analysis.contracts import (
    MonteCarloRequest,
    SensitivityRequest,
    run_montecarlo,
    run_sensitivity,
)
from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.io.ssot_loader import compute_vehicle_sha256, load_vehicle_ssot
from kinematics_core.optimizer.constraints_eval import TARGET_METRICS_CATALOG
from kinematics_core.optimizer.target_solver import solve_targets
from kinematics_core.schemas.targets import (
    ConditionSpec,
    FreeVariableSpec,
    ReferenceGeometry,
    ReferenceGeometryType,
    TargetSolveRequest,
)
from kinematics_core.schemas.optimization import (
    ActiveConstraintStatus,
    ConstraintSpec,
    DesignVariableSpec,
    ObjectiveSpec,
    OptimizationCandidate,
    OptimizationJobCreate,
    OptimizationJobRecord,
    OptimizationJobStatus,
)
from kinematics_core.solver.contracts import (
    KinematicsPointRequest,
    solve_kinematics_point,
    solve_link_forces,
)
from kinematics_core.sweep.contracts import (
    Sweep1DRequest,
    Sweep2DRequest,
    SweepMode,
    run_sweep,
)


def _build_target_solver_samples(vdir_26: Path) -> Dict[str, Any]:
    bundle = load_vehicle_ssot(vdir_26)
    uca_f = bundle.hardpoints_3d.front_left.uca_front.coords_m
    plane_ref = ReferenceGeometry(
        id="chassis_bulkhead_plane",
        label="Inclined Chassis Plane (Y=0.245)",
        type=ReferenceGeometryType.PLANE,
        definition={"point": list(uca_f), "normal": [0.0, 1.0, 0.0]},
    )

    # Sample 1: Move uca_front & uca_rear for anti_dive_pct == 45% + on_plane
    res_ad = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(corner="front_axle", hardpoint="uca_front", axes=["x", "y", "z"]),
                FreeVariableSpec(corner="front_axle", hardpoint="uca_rear", axes=["x", "y", "z"]),
            ],
            conditions=[
                ConditionSpec(id="ad_45", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=45.0),
                ConditionSpec(id="pl_f", kind="geometry", metric="on_plane", corner="FL", hardpoints_involved=["uca_front"], operator="==", target=0.0, reference_id="chassis_bulkhead_plane"),
                ConditionSpec(id="pl_r", kind="geometry", metric="on_plane", corner="FL", hardpoints_involved=["uca_rear"], operator="==", target=0.0, reference_id="chassis_bulkhead_plane"),
            ],
            reference_geometries=[plane_ref],
        ),
    )

    # Sample 2: Iso-curve on plane (1 point on plane = 2 DOF, 1 equality = 1 DOF surplus)
    res_iso = solve_targets(
        bundle,
        TargetSolveRequest(
            vehicle_id="ter26_rwd",
            free_variables=[
                FreeVariableSpec(
                    corner="front_axle",
                    hardpoint="uca_front",
                    fixed_manifold="plane",
                    manifold_ref_id="chassis_bulkhead_plane",
                )
            ],
            conditions=[
                ConditionSpec(id="ad_45", kind="kpi", metric="anti_dive_pct", corner="FL", operator="==", target=45.0),
            ],
            reference_geometries=[plane_ref],
            trace_iso_curve=True,
            iso_curve_points=25,
        ),
    )

    return {
        "anti_dive_on_plane": res_ad.model_dump(mode="json"),
        "anti_dive_iso_curve": res_iso.model_dump(mode="json"),
    }


def _build_live_sample() -> Dict[str, Any]:
    import math
    n_pts = 120
    dist = [round(i * (300.0 / (n_pts - 1)), 2) for i in range(n_pts)]
    lap1_t = [round(i * (22.4 / (n_pts - 1)), 4) for i in range(n_pts)]
    lap2_t = [round(i * (21.9 / (n_pts - 1)), 4) for i in range(n_pts)]
    vx1 = [round(18.0 + 7.0 * math.sin(2.0 * math.pi * i / n_pts), 3) for i in range(n_pts)]
    vx2 = [round(18.5 + 7.2 * math.sin(2.0 * math.pi * i / n_pts), 3) for i in range(n_pts)]
    ay1 = [round(1.35 * math.sin(4.0 * math.pi * i / n_pts), 3) for i in range(n_pts)]
    ay2 = [round(1.42 * math.sin(4.0 * math.pi * i / n_pts), 3) for i in range(n_pts)]
    pos_x = [round(45.0 * math.cos(2.0 * math.pi * i / n_pts), 2) for i in range(n_pts)]
    pos_y = [round(25.0 * math.sin(2.0 * math.pi * i / n_pts), 2) for i in range(n_pts)]

    return {
        "synthetic_preview": True,
        "status": {
            "listening": True,
            "connected": True,
            "bind_host": "127.0.0.1",
            "bind_port": 9876,
            "packets_received": 240,
            "packets_dropped": 0,
            "last_packet_age_s": 0.016,
            "effective_hz": 60.0,
            "active_vehicle_id": "ter27_4wd",
            "active_setup_name": "skidpad",
            "active_track": "FSG Autocross (Preview)",
            "current_lap": 2,
            "recording_enabled": False,
        },
        "laps": [
            {
                "summary": {
                    "lap_number": 1, "lap_time_s": 22.4, "sample_count": n_pts, "distance_m": 300.0,
                    "v_max_ms": 25.0, "peak_ay_g": 1.35, "peak_brake_g": 1.28, "energy_kwh": 0.142,
                    "diffuser_stall_pct": 4.2, "front_sat_pct": 8.3, "rear_sat_pct": 5.0,
                    "cones_hit": 0, "best_lap": False, "synthetic_preview": True,
                },
                "dist_m": dist, "t_s": lap1_t, "vx_ms": vx1, "ay_g": ay1,
                "pos_x": pos_x, "pos_y": pos_y,
            },
            {
                "summary": {
                    "lap_number": 2, "lap_time_s": 21.9, "sample_count": n_pts, "distance_m": 300.0,
                    "v_max_ms": 25.7, "peak_ay_g": 1.42, "peak_brake_g": 1.34, "energy_kwh": 0.145,
                    "diffuser_stall_pct": 2.5, "front_sat_pct": 6.7, "rear_sat_pct": 4.1,
                    "cones_hit": 0, "best_lap": True, "synthetic_preview": True,
                },
                "dist_m": dist, "t_s": lap2_t, "vx_ms": vx2, "ay_g": ay2,
                "pos_x": pos_x, "pos_y": pos_y,
            },
        ],
        "lap_compare": {
            "lap_a": 1, "lap_b": 2, "dist_m": dist,
            "delta_t_s": [round(b - a, 4) for a, b in zip(lap1_t, lap2_t)],
            "vx_a_ms": vx1, "vx_b_ms": vx2, "ay_a_g": ay1, "ay_b_g": ay2,
        },
        "latest": {
            "schema_version": 1, "t_sim_s": 44.3, "seq": 240, "vehicle_id": "ter27_4wd",
            "setup_name": "skidpad", "lap_number": 2, "lap_time_s": 21.9, "dist_m": 300.0,
            "vx": 24.5, "ay": 12.2, "throttle": 0.88, "brake": 0.0, "steer_rad": 0.14,
            "delta_z_m": [0.008, 0.014, 0.006, 0.012], "fz_n": [720.0, 1180.0, 810.0, 1290.0],
        },
    }


def main() -> int:
    out_dir = LAB_ROOT / "exports" / "ai_studio_contract"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. OpenAPI 3.1 JSON
    openapi_schema = app.openapi()
    openapi_path = out_dir / "openapi.json"
    openapi_path.write_text(json.dumps(openapi_schema, indent=2) + "\n", encoding="utf-8")

    # 2. Real solver snapshot bundle (< 2 MB)
    vehicles_dir = LAB_ROOT / "vehicles"
    vehicles_payload: Dict[str, Any] = {}
    kinematics_payload: Dict[str, Any] = {}

    for vid in ("_template", "ter26_rwd", "ter27_4wd"):
        vdir = vehicles_dir / vid
        bundle = load_vehicle_ssot(vdir)
        sha = compute_vehicle_sha256(vdir)
        vehicles_payload[vid] = {
            "vehicle_id": vid,
            "sha256": sha,
            "manifest": bundle.manifest.model_dump(mode="json"),
            "hardpoints_3d": bundle.hardpoints_3d.model_dump(mode="json"),
            "packaging_constraints": bundle.packaging_constraints.model_dump(mode="json"),
            "sample_revision": {
                "revision_id": "rev_0001",
                "parent_revision_id": None,
                "created_at_iso": datetime.now(timezone.utc).isoformat(),
                "author": "export_ai_studio_contract",
                "label": "Initial SSOT baseline",
                "sha256": sha,
                "status": bundle.manifest.status.value,
            },
        }

        if vid == "_template":
            continue

        pt_static = solve_kinematics_point(
            bundle, KinematicsPointRequest(vehicle_id=vid, heave_m=0.0, roll_rad=0.0, steer_wheel_rad=0.0)
        )
        pt_corner = solve_kinematics_point(
            bundle, KinematicsPointRequest(vehicle_id=vid, heave_m=0.015, roll_rad=0.02, steer_wheel_rad=0.35)
        )
        sw_heave = run_sweep(
            bundle, Sweep1DRequest(vehicle_id=vid, mode=SweepMode.HEAVE, min_val=-0.03, max_val=0.03, num_points=25)
        )
        sw_roll = run_sweep(
            bundle, Sweep1DRequest(vehicle_id=vid, mode=SweepMode.ROLL, min_val=-0.04, max_val=0.04, num_points=21)
        )
        sw_steer = run_sweep(
            bundle, Sweep1DRequest(vehicle_id=vid, mode=SweepMode.STEER, min_val=-0.5, max_val=0.5, num_points=21)
        )
        sw_2d = run_sweep(
            bundle,
            Sweep2DRequest(
                vehicle_id=vid,
                mode=SweepMode.HEAVE_X_STEER,
                axis1_min=-0.025,
                axis1_max=0.025,
                axis1_points=9,
                axis2_min=-0.4,
                axis2_max=0.4,
                axis2_points=9,
            ),
        )
        forces_cornering = solve_link_forces(
            bundle,
            KinematicsPointRequest(
                vehicle_id=vid,
                heave_m=0.01,
                roll_rad=0.02,
                steer_wheel_rad=0.25,
                tire_forces_n={
                    CornerOrder.FL: (0.0, 1200.0, 950.0),
                    CornerOrder.FR: (0.0, 1800.0, 1450.0),
                    CornerOrder.RL: (0.0, 1100.0, 900.0),
                    CornerOrder.RR: (0.0, 1700.0, 1400.0),
                },
            ),
        )
        forces_braking = solve_link_forces(
            bundle,
            KinematicsPointRequest(
                vehicle_id=vid,
                heave_m=0.012,
                pitch_rad=0.015,
                tire_forces_n={
                    CornerOrder.FL: (-1600.0, 0.0, 1300.0),
                    CornerOrder.FR: (-1600.0, 0.0, 1300.0),
                    CornerOrder.RL: (-700.0, 0.0, 650.0),
                    CornerOrder.RR: (-700.0, 0.0, 650.0),
                },
            ),
        )
        sens = run_sensitivity(
            bundle, SensitivityRequest(vehicle_id=vid, target_kpi="bump_steer_rad_per_m", axle="front")
        )
        mc = run_montecarlo(
            bundle, MonteCarloRequest(vehicle_id=vid, num_samples=300, seed=42)
        )

        kinematics_payload[vid] = {
            "solve_point_static": pt_static.model_dump(mode="json"),
            "solve_point_cornering": pt_corner.model_dump(mode="json"),
            "sweep_heave": sw_heave.model_dump(mode="json"),
            "sweep_roll": sw_roll.model_dump(mode="json"),
            "sweep_steer": sw_steer.model_dump(mode="json"),
            "sweep_heave_x_steer_9x9": sw_2d.model_dump(mode="json"),
            "forces_1p5g_cornering": [f.model_dump(mode="json") for f in forces_cornering],
            "forces_1p2g_braking": [f.model_dump(mode="json") for f in forces_braking],
            "sensitivity_bump_steer": sens.model_dump(mode="json"),
            "montecarlo_300": mc.model_dump(mode="json"),
        }

    # 3. Synthetic preview optimization job (explicitly flagged)
    now_iso = datetime.now(timezone.utc).isoformat()
    sample_job = OptimizationJobRecord(
        job_id="opt_preview_0001",
        vehicle_id="ter27_4wd",
        label="Front Bump Steer & Camber Gain Pareto (Preview)",
        tags=["preview", "pareto", "front_axle"],
        status=OptimizationJobStatus.COMPLETED,
        created_at_iso=now_iso,
        updated_at_iso=now_iso,
        progress_pct=100.0,
        message="Synthetic preview job for AI Studio UI layout.",
        request=OptimizationJobCreate(
            vehicle_id="ter27_4wd",
            label="Front Bump Steer & Camber Gain Pareto (Preview)",
            design_variables=[
                DesignVariableSpec(
                    axle="front_left", hardpoint="tie_inner", axis="z",
                    lower_bound_m=0.130, upper_bound_m=0.165,
                ),
                DesignVariableSpec(
                    axle="front_left", hardpoint="uca_front", axis="z",
                    lower_bound_m=0.250, upper_bound_m=0.285,
                ),
            ],
            objectives=[
                ObjectiveSpec(metric="bump_steer_rms_deg", direction="minimize", weight=1.0),
                ObjectiveSpec(metric="camber_gain_deg_per_m", direction="maximize", weight=0.8),
            ],
            constraints=[
                ConstraintSpec(name="min_rim_clearance_m", kind="packaging", lower=0.004),
            ],
        ),
        candidates=[
            OptimizationCandidate(
                candidate_id="cand_01",
                variables={"front_left.tie_inner.z": 0.1462, "front_left.uca_front.z": 0.2685},
                kpis={"bump_steer_rms_deg": 0.04, "camber_gain_deg_per_m": -21.5, "h_rc_front_m": 0.022},
                objectives={"bump_steer_rms_deg": 0.04, "camber_gain_deg_per_m": -21.5},
                feasible=True,
                active_constraints=[
                    ActiveConstraintStatus(name="min_rim_clearance_m", value=0.0042, limit=0.004, lambda_value=0.0, is_active=False)
                ],
                pareto_rank=1,
                synthetic_preview=True,
            ),
            OptimizationCandidate(
                candidate_id="cand_02",
                variables={"front_left.tie_inner.z": 0.1480, "front_left.uca_front.z": 0.2730},
                kpis={"bump_steer_rms_deg": 0.02, "camber_gain_deg_per_m": -24.1, "h_rc_front_m": 0.025},
                objectives={"bump_steer_rms_deg": 0.02, "camber_gain_deg_per_m": -24.1},
                feasible=True,
                active_constraints=[
                    ActiveConstraintStatus(name="min_rim_clearance_m", value=0.0040, limit=0.004, lambda_value=14.2, is_active=True)
                ],
                pareto_rank=1,
                synthetic_preview=True,
            ),
        ],
    )

    bundle_out = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_iso,
        "vehicles": vehicles_payload,
        "kinematics": kinematics_payload,
        "optimization_jobs_preview": [sample_job.model_dump(mode="json")],
        "target_metrics_catalog": [m.model_dump(mode="json") for m in TARGET_METRICS_CATALOG],
        "target_solver_samples": _build_target_solver_samples(vehicles_dir / "ter26_rwd"),
        "live_sample": _build_live_sample(),
    }
    bundle_path = out_dir / "mock_snapshot_bundle.json"
    bundle_path.write_text(json.dumps(bundle_out, separators=(",", ":")) + "\n", encoding="utf-8")

    readme_path = out_dir / "README_AI_STUDIO.md"
    readme_path.write_text(
        "# Google AI Studio Contract Bundle\n\n"
        "- `openapi.json`: Full FastAPI OpenAPI 3.1 contract (`/api/v1/...`, including `/api/v1/live/...`).\n"
        "- `mock_snapshot_bundle.json`: Real `kinematics_core` solver outputs for `ter26_rwd` and `ter27_4wd`; optimization Pareto candidates and `live_sample` laps carry `\"synthetic_preview\": true`.\n\n"
        "## Environment Variables & Windows <-> WSL2 Networking\n"
        "- `VITE_USE_MOCK=true` (preview offline with `mock_snapshot_bundle.json`)\n"
        "- `VITE_API_BASE_URL=http://localhost:8000` (REST API)\n"
        "- `VITE_WS_URL=ws://localhost:8000/api/v1/live/ws` (WebSocket stream; Vite proxy forwards `/api` with `ws: true`)\n\n"
        "## WebSocket `/api/v1/live/ws` Message Format\n"
        "- `{\"type\": \"frame\", \"data\": LiveTelemetryPacket}` (30-60 Hz throttled)\n"
        "- `{\"type\": \"lap_completed\", \"data\": LapSummary}`\n\n"
        "## Integration Rule\n"
        "- Zero physical or kinematic math in TypeScript/React/Three.js.\n",
        encoding="utf-8",
    )

    print(f"openapi.json: {openapi_path.stat().st_size / 1024:.1f} KB")
    print(f"mock_snapshot_bundle.json: {bundle_path.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

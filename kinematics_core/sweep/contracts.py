"""1D/2D kinematic sweeps and telemetry replay with continuation warm-start."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.analysis.kpis import (
    compute_ackermann_pct,
    compute_axle_roll_center,
    compute_corner_kpis,
)
from kinematics_core.frames.conventions import CANONICAL_CORNERS, CornerOrder
from kinematics_core.schemas.compliance import ComplianceMode
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.solver.contracts import (
    ContactMode,
    KinematicsModelLevel,
    _compute_corner_inputs,
    _front_rack_gain_rad_per_m,
    _static_angles_for_corner,
    extract_camber_toe_rad,
)
from kinematics_core.solver.upright_6dof import (
    UprightSolveState,
    build_corner_model,
    solve_upright_6dof,
)


class SweepMode(str, Enum):
    HEAVE = "heave"
    ROLL = "roll"
    PITCH = "pitch"
    STEER = "steer"
    HEAVE_X_ROLL = "heave_x_roll"
    HEAVE_X_STEER = "heave_x_steer"
    TELEMETRY_REPLAY = "telemetry_replay"


class Sweep1DRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    mode: SweepMode
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    contact_mode: ContactMode = ContactMode.RIGID_CONTACT_PATCH
    hardpoints_override: Optional[Hardpoints3DSchema] = None
    min_val: float
    max_val: float
    num_points: int = Field(ge=3, le=1001, default=41)


class Sweep2DRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    mode: SweepMode
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    contact_mode: ContactMode = ContactMode.RIGID_CONTACT_PATCH
    hardpoints_override: Optional[Hardpoints3DSchema] = None
    axis1_min: float
    axis1_max: float
    axis1_points: int = Field(ge=3, le=201, default=21)
    axis2_min: float
    axis2_max: float
    axis2_points: int = Field(ge=3, le=201, default=21)


class TelemetryReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    telemetry_source_id: str = "inline"
    model_level: KinematicsModelLevel = KinematicsModelLevel.RIGID
    heave_samples_m: Optional[Dict[CornerOrder, List[float]]] = None
    steer_wheel_samples_rad: Optional[List[float]] = None
    max_samples: Optional[int] = Field(default=None, ge=1)


class SweepResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    mode: SweepMode
    model_level: KinematicsModelLevel
    axes: Dict[str, List[float]]
    channels: Dict[str, List[float]]
    converged_all: bool = True
    max_residual_m: float = 0.0


def _solve_and_record_point(
    bundle: VehicleSSOTBundle,
    models: Dict[CornerOrder, object],
    heave_m: float,
    roll_rad: float,
    pitch_rad: float,
    steer_wheel_rad: float,
    rack_gain: float,
    warm_states: Dict[CornerOrder, UprightSolveState],
    channels: Dict[str, List[float]],
    z_override: Optional[Dict[CornerOrder, float]] = None,
) -> tuple[bool, float]:
    all_conv = True
    max_res = 0.0
    kpis_by_corner: Dict[CornerOrder, Dict[str, float]] = {}

    for corner in CANONICAL_CORNERS:
        m = models[corner]  # type: ignore[assignment]
        z_w, d_rack = _compute_corner_inputs(
            bundle, corner, heave_m, roll_rad, pitch_rad, steer_wheel_rad, rack_gain
        )
        if z_override is not None and corner in z_override:
            z_w = z_override[corner]

        prev = warm_states.get(corner)
        st = solve_upright_6dof(
            m,
            z_w,
            d_rack,
            p_init=prev.p_u if prev and prev.converged else None,
            R_init=prev.R_u if prev and prev.converged else None,
            theta_rck_ref=(prev.rocker_angle_rad or 0.0) if prev and prev.converged else 0.0,
        )
        if st.converged:
            warm_states[corner] = st
        all_conv = all_conv and st.converged
        max_res = max(max_res, st.residual_inf_m)

        is_front = corner in (CornerOrder.FL, CornerOrder.FR)
        is_right = corner in (CornerOrder.FR, CornerOrder.RR)
        c0, t0 = _static_angles_for_corner(bundle, is_front)
        camber_rad, toe_rad = extract_camber_toe_rad(st.R_u, c0, t0, is_right)

        cname = corner.value.lower()
        channels.setdefault(f"camber_{cname}_rad", []).append(camber_rad)
        channels.setdefault(f"toe_{cname}_rad", []).append(toe_rad)
        channels.setdefault(f"spring_stroke_{cname}_m", []).append(st.spring_stroke_m or 0.0)
        channels.setdefault(f"rocker_{cname}_rad", []).append(st.rocker_angle_rad or 0.0)
        channels.setdefault(f"converged_{cname}", []).append(1.0 if st.converged else 0.0)

        if st.converged:
            k = compute_corner_kpis(bundle, m, st, z_w, d_rack)
            kpis_by_corner[corner] = k
            channels.setdefault(f"mr_spring_{cname}", []).append(k["mr_spring"])
        else:
            channels.setdefault(f"mr_spring_{cname}", []).append(0.0)

    if CornerOrder.FL in kpis_by_corner and CornerOrder.FR in kpis_by_corner:
        _, h_rc_f = compute_axle_roll_center(kpis_by_corner[CornerOrder.FL], kpis_by_corner[CornerOrder.FR])
        ack_pct = compute_ackermann_pct(
            kpis_by_corner[CornerOrder.FL]["toe_rad"],
            kpis_by_corner[CornerOrder.FR]["toe_rad"],
            bundle.hardpoints_3d.wheelbase_m,
            bundle.hardpoints_3d.track_front_m,
        )
    else:
        h_rc_f, ack_pct = 0.0, 0.0

    if CornerOrder.RL in kpis_by_corner and CornerOrder.RR in kpis_by_corner:
        _, h_rc_r = compute_axle_roll_center(kpis_by_corner[CornerOrder.RL], kpis_by_corner[CornerOrder.RR])
    else:
        h_rc_r = 0.0

    channels.setdefault("h_rc_front_m", []).append(h_rc_f)
    channels.setdefault("h_rc_rear_m", []).append(h_rc_r)
    channels.setdefault("ackermann_pct", []).append(ack_pct)
    return all_conv, max_res


def _ordered_indices_from_zero(vals: np.ndarray) -> List[int]:
    """Order 1D grid indices from closest to 0 outward (+ then -) for continuation stability."""
    pos_idx = sorted([i for i, v in enumerate(vals) if v >= 0.0], key=lambda i: vals[i])
    neg_idx = sorted([i for i, v in enumerate(vals) if v < 0.0], key=lambda i: -vals[i])
    return pos_idx + neg_idx


def run_sweep(
    bundle: VehicleSSOTBundle,
    request: Sweep1DRequest | Sweep2DRequest | TelemetryReplayRequest,
) -> SweepResult:
    """Execute 1D/2D kinematic sweep or telemetry replay."""
    if request.model_level == KinematicsModelLevel.COUPLED_DYNAMIC:
        raise NotImplementedError("Fase 2: coupled_dynamic pendiente de integrar con CasADi/MF6.2")
    if request.model_level == KinematicsModelLevel.ELASTOKINEMATIC:
        if bundle.compliance.mode != ComplianceMode.ELASTOKINEMATIC:
            raise ValueError("Elastokinematic mode requested, but compliance.json has mode='rigid_only'.")

    hp_schema = getattr(request, "hardpoints_override", None) or bundle.hardpoints_3d
    models = {c: build_corner_model(hp_schema, c) for c in CANONICAL_CORNERS}
    rack_gain = _front_rack_gain_rad_per_m(bundle, hp_schema)

    if isinstance(request, Sweep1DRequest):
        grid = np.linspace(request.min_val, request.max_val, request.num_points)
        order = _ordered_indices_from_zero(grid)
        temp_channels: Dict[int, Dict[str, float]] = {}
        warm: Dict[CornerOrder, UprightSolveState] = {}
        all_conv = True
        max_res = 0.0

        # Split pos and neg branches starting from 0
        pos_idx = [i for i in order if grid[i] >= 0.0]
        neg_idx = [i for i in order if grid[i] < 0.0]
        for branch in (pos_idx, neg_idx):
            branch_warm: Dict[CornerOrder, UprightSolveState] = {}
            for idx in branch:
                val = float(grid[idx])
                h = val if request.mode == SweepMode.HEAVE else 0.0
                r = val if request.mode == SweepMode.ROLL else 0.0
                p = val if request.mode == SweepMode.PITCH else 0.0
                s = val if request.mode == SweepMode.STEER else 0.0
                ch_pt: Dict[str, List[float]] = {}
                ok, res = _solve_and_record_point(
                    bundle, models, h, r, p, s, rack_gain, branch_warm, ch_pt
                )
                all_conv = all_conv and ok
                max_res = max(max_res, res)
                temp_channels[idx] = {k: v[0] for k, v in ch_pt.items()}

        channels: Dict[str, List[float]] = {}
        for k in temp_channels[0].keys():
            channels[k] = [temp_channels[i][k] for i in range(len(grid))]

        return SweepResult(
            vehicle_id=bundle.manifest.vehicle_id,
            mode=request.mode,
            model_level=request.model_level,
            axes={request.mode.value: [float(x) for x in grid]},
            channels=channels,
            converged_all=all_conv,
            max_residual_m=max_res,
        )

    if isinstance(request, Sweep2DRequest):
        g1 = np.linspace(request.axis1_min, request.axis1_max, request.axis1_points)
        g2 = np.linspace(request.axis2_min, request.axis2_max, request.axis2_points)
        channels = {}
        all_conv = True
        max_res = 0.0
        for v1 in g1:
            warm_row: Dict[CornerOrder, UprightSolveState] = {}
            for v2 in g2:
                h = float(v1)
                r = float(v2) if request.mode == SweepMode.HEAVE_X_ROLL else 0.0
                s = float(v2) if request.mode == SweepMode.HEAVE_X_STEER else 0.0
                ok, res = _solve_and_record_point(
                    bundle, models, h, r, 0.0, s, rack_gain, warm_row, channels
                )
                all_conv = all_conv and ok
                max_res = max(max_res, res)

        return SweepResult(
            vehicle_id=bundle.manifest.vehicle_id,
            mode=request.mode,
            model_level=request.model_level,
            axes={"axis1": [float(x) for x in g1], "axis2": [float(x) for x in g2]},
            channels=channels,
            converged_all=all_conv,
            max_residual_m=max_res,
        )

    # TelemetryReplayRequest
    if not request.heave_samples_m or not request.steer_wheel_samples_rad:
        raise ValueError("telemetry_replay requires heave_samples_m and steer_wheel_samples_rad")
    n_samples = len(request.steer_wheel_samples_rad)
    if request.max_samples is not None:
        n_samples = min(n_samples, request.max_samples)
    channels = {}
    warm = {}
    all_conv = True
    max_res = 0.0
    for i in range(n_samples):
        z_ov = {c: float(request.heave_samples_m[c][i]) for c in CANONICAL_CORNERS}
        s_val = float(request.steer_wheel_samples_rad[i])
        ok, res = _solve_and_record_point(
            bundle, models, 0.0, 0.0, 0.0, s_val, rack_gain, warm, channels, z_override=z_ov
        )
        all_conv = all_conv and ok
        max_res = max(max_res, res)

    return SweepResult(
        vehicle_id=bundle.manifest.vehicle_id,
        mode=SweepMode.TELEMETRY_REPLAY,
        model_level=request.model_level,
        axes={"sample_index": [float(i) for i in range(n_samples)]},
        channels=channels,
        converged_all=all_conv,
        max_residual_m=max_res,
    )

"""Exact 3D Kinematic KPIs computed from converged SE(3) poses and IFT derivatives."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.manifest import DrivetrainLayout
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.solver.contracts import extract_camber_toe_rad
from kinematics_core.solver.geometry import normalize
from kinematics_core.solver.upright_6dof import (
    CornerModel3D,
    UprightSolveState,
    build_corner_model,
    compute_ift_pose_derivatives_u,
    solve_upright_6dof,
)


def compute_corner_kpis(
    bundle: VehicleSSOTBundle,
    model: CornerModel3D,
    state: UprightSolveState,
    z_w: float,
    d_rack: float,
) -> Dict[str, float]:
    """Compute exact single-corner kinematic KPIs at a converged UprightSolveState."""
    is_front = model.is_front
    is_right = model.is_right
    susp = bundle.suspension.model_dump()
    c0 = math.radians(float(susp.get("static_camber_front_deg" if is_front else "static_camber_rear_deg", 0.0)))
    t0 = math.radians(float(susp.get("toe_front_deg" if is_front else "toe_rear_deg", 0.0)))
    camber_rad, toe_rad = extract_camber_toe_rad(state.R_u, c0, t0, is_right)

    # Kingpin axis (LBJ -> UBJ)
    kp_vec = state.ubj - state.lbj
    kp_hat = normalize(kp_vec)
    # Kingpin intersection with ground plane z = contact_patch[2]
    z_cp = float(state.contact_patch[2])
    t_gnd = (z_cp - float(state.lbj[2])) / (float(kp_hat[2]) if abs(float(kp_hat[2])) > 1e-9 else 1e-9)
    kp_ground = state.lbj + t_gnd * kp_hat

    # KPI (frontal plane angle of kingpin, inward top > 0) and Caster (side view, rearward top > 0)
    y_inward_sgn = -1.0 if not is_right else 1.0  # Left: inward is -y; Right: inward is +y
    kpi_rad = math.atan2(y_inward_sgn * float(kp_hat[1]), float(kp_hat[2]))
    caster_rad = math.atan2(-float(kp_hat[0]), float(kp_hat[2]))

    # Scrub radius (>0 when kingpin ground intercept is inboard of contact patch)
    # Left (y>0): inboard is y_kp < y_cp -> y_cp - y_kp > 0
    # Right (y<0): inboard is y_kp > y_cp -> y_kp - y_cp > 0
    y_out_sgn = -1.0 if is_right else 1.0
    scrub_radius_m = y_out_sgn * (float(state.contact_patch[1]) - float(kp_ground[1]))

    # Mechanical trail (>0 when kingpin ground intercept is ahead of contact patch)
    mechanical_trail_m = float(kp_ground[0]) - float(state.contact_patch[0])

    # Spindle length: perpendicular distance from wheel_center to kingpin axis
    wc_rel = state.wheel_center - state.lbj
    spindle_vec = wc_rel - float(np.dot(wc_rel, kp_hat)) * kp_hat
    spindle_length_m = float(np.linalg.norm(spindle_vec))

    # Exact IFT derivatives wrt z_w
    dxi_dzw, _ = compute_ift_pose_derivatives_u(model, state)
    # Instantaneous velocity of contact_patch and wheel_center wrt z_w
    v_cp = dxi_dzw[0:3] + np.cross(dxi_dzw[3:6], state.contact_patch - state.wheel_center)
    v_wc = dxi_dzw[0:3]

    # Camber gain and bump steer from R_u perturbation or exact angular velocity
    # Outward spin axis s = R_u @ s0 -> ds/dzw = dtheta/dzw x s
    eps = 1e-6
    st_p = solve_upright_6dof(model, z_w + eps, d_rack, p_init=state.p_u, R_init=state.R_u)
    st_m = solve_upright_6dof(model, z_w - eps, d_rack, p_init=state.p_u, R_init=state.R_u)
    c_p, t_p = extract_camber_toe_rad(st_p.R_u, c0, t0, is_right)
    c_m, t_m = extract_camber_toe_rad(st_m.R_u, c0, t0, is_right)
    camber_gain_rad_per_m = (c_p - c_m) / (2.0 * eps)
    bump_steer_rad_per_m = (t_p - t_m) / (2.0 * eps)

    # Motion ratio (ds_spring / dz_w)
    mr_spring = 0.0
    if st_p.spring_stroke_m is not None and st_m.spring_stroke_m is not None:
        mr_spring = (st_p.spring_stroke_m - st_m.spring_stroke_m) / (2.0 * eps)

    # Instantaneous Center in Y-Z plane (perpendicular to contact patch velocity v_cp_yz)
    # v_cp = [vx, vy, vz]; line through cp perpendicular to [vy, vz] -> n_yz = [vz, -vy]
    # Wait: IC_yz satisfies (cp_y - ic_y)*vz - (cp_z - ic_z)*vy = 0 -> slopes dy/dz = vy/vz
    # Actually, from contact patch velocity [vy, vz], the IC lies along the normal to [vy, vz]:
    # In Y-Z plane, if wheel moves up (vz=1) and inward (vy_out < 0), IC is inboard!
    vy_cp, vz_cp = float(v_cp[1]), float(v_cp[2])
    # Side-view velocity [vx, vz] for SVSA
    vx_wc, vz_wc = float(v_wc[0]), float(v_wc[2])

    # Track variation from static
    track_var_m = y_out_sgn * (float(state.contact_patch[1]) - float(model.contact_patch_0[1]))
    wb_var_m = float(state.wheel_center[0]) - float(model.wheel_center_0[0])

    # Anti-geometry via virtual work in ISO 8855 (+x forward, +z up):
    # - Reference point is contact_patch (v_cp) when longitudinal reaction torque acts on
    #   the upright (outboard brakes / in-wheel motors).
    # - Reference point is wheel_center (v_wc) when reaction torque acts on the chassis
    #   (inboard brakes / chassis-mounted differential with halfshafts).
    # - For a wheel moving upward (vz > 0):
    #     Front SVIC behind & above ref -> vx_ref / vz_ref > 0 -> tan_sv_f = +(vx_ref / vz_ref)
    #     Rear  SVIC ahead  & above ref -> vx_ref / vz_ref < 0 -> tan_sv_r = -(vx_ref / vz_ref)
    vx_cp, vz_cp = float(v_cp[0]), float(v_cp[2])
    slope_cp = vx_cp / vz_cp if abs(vz_cp) > 1e-9 else 0.0
    slope_wc = vx_wc / vz_wc if abs(vz_wc) > 1e-9 else 0.0

    h_cg = float(bundle.vehicle.cg_height)
    wb = float(bundle.hardpoints_3d.wheelbase_m)
    inv_h_cg = wb / max(h_cg, 1e-6)

    brakes = bundle.brakes.model_dump()
    powertrain = bundle.powertrain.model_dump()
    brake_bias_f = float(brakes.get("brake_bias_front", 0.65))

    raw_drive_split = powertrain.get(
        "front_torque_split",
        powertrain.get("front_drive_torque_ratio"),
    )
    if raw_drive_split is not None:
        drive_bias_f = float(raw_drive_split)
    elif bundle.manifest.drivetrain_layout == DrivetrainLayout.AWD_4WD:
        drive_bias_f = 0.5
    elif bundle.manifest.drivetrain_layout == DrivetrainLayout.FWD_2WD:
        drive_bias_f = 1.0
    else:
        drive_bias_f = 0.0

    outboard_brakes_f = True if brakes.get("outboard_brakes_front") is None else bool(brakes.get("outboard_brakes_front"))
    outboard_brakes_r = True if brakes.get("outboard_brakes_rear") is None else bool(brakes.get("outboard_brakes_rear"))
    default_in_wheel = bool(powertrain.get("in_wheel_motors") or False)
    in_wheel_drive_f = (
        default_in_wheel
        if powertrain.get("in_wheel_drive_front") is None
        else bool(powertrain.get("in_wheel_drive_front"))
    )
    in_wheel_drive_r = (
        default_in_wheel
        if powertrain.get("in_wheel_drive_rear") is None
        else bool(powertrain.get("in_wheel_drive_rear"))
    )

    # Real Side-View Instant Center (SVIC) of the rigid upright in X-Z plane (ISO 8855):
    # v_x = vx_wc + omega_y * (z - z_wc) = 0  =>  z_ic = z_wc - vx_wc / omega_y
    # v_z = vz_wc - omega_y * (x - x_wc) = 0  =>  x_ic = x_wc + vz_wc / omega_y
    omega_y = float(dxi_dzw[4])
    if abs(omega_y) > 1e-6:
        svic_real_x_m = float(state.wheel_center[0]) + vz_wc / omega_y
        svic_real_z_m = float(state.wheel_center[2]) - vx_wc / omega_y
        svic_real_valid = 1.0
    else:
        svic_real_x_m = float("nan")
        svic_real_z_m = float("nan")
        svic_real_valid = 0.0

    if is_front:
        slope_brk = slope_cp if outboard_brakes_f else slope_wc
        slope_drv = slope_cp if in_wheel_drive_f else slope_wc
        tan_sv_brk_f = slope_brk
        tan_sv_drv_f = slope_drv
        anti_dive_pct = 100.0 * brake_bias_f * inv_h_cg * tan_sv_brk_f
        anti_lift_pct = 100.0 * drive_bias_f * inv_h_cg * tan_sv_drv_f
        anti_squat_pct = 0.0
        vx_over_vz_brk = slope_brk
        vx_over_vz_drv = slope_drv
    else:
        slope_brk = slope_cp if outboard_brakes_r else slope_wc
        slope_drv = slope_cp if in_wheel_drive_r else slope_wc
        tan_sv_brk_r = -slope_brk
        tan_sv_drv_r = -slope_drv
        anti_dive_pct = 0.0
        anti_squat_pct = 100.0 * (1.0 - drive_bias_f) * inv_h_cg * tan_sv_drv_r
        anti_lift_pct = 100.0 * (1.0 - brake_bias_f) * inv_h_cg * tan_sv_brk_r
        vx_over_vz_brk = slope_brk
        vx_over_vz_drv = slope_drv

    return {
        "camber_rad": camber_rad,
        "camber_gain_rad_per_m": camber_gain_rad_per_m,
        "toe_rad": toe_rad,
        "bump_steer_rad_per_m": bump_steer_rad_per_m,
        "kpi_rad": kpi_rad,
        "caster_rad": caster_rad,
        "scrub_radius_m": scrub_radius_m,
        "mechanical_trail_m": mechanical_trail_m,
        "spindle_length_m": spindle_length_m,
        "mr_spring": mr_spring,
        "track_variation_m": track_var_m,
        "wheelbase_variation_m": wb_var_m,
        "anti_dive_pct": anti_dive_pct,
        "anti_squat_pct": anti_squat_pct,
        "anti_lift_pct": anti_lift_pct,
        "vy_over_vz": vy_cp / vz_cp if abs(vz_cp) > 1e-9 else 0.0,
        "vx_over_vz": vx_over_vz_brk,
        "vx_over_vz_cp": slope_cp,
        "vx_over_vz_wc": slope_wc,
        "vx_over_vz_brake": vx_over_vz_brk,
        "vx_over_vz_drive": vx_over_vz_drv,
        "brk_ref_is_cp": 1.0 if (outboard_brakes_f if is_front else outboard_brakes_r) else 0.0,
        "drv_ref_is_cp": 1.0 if (in_wheel_drive_f if is_front else in_wheel_drive_r) else 0.0,
        "svic_real_x_m": svic_real_x_m,
        "svic_real_z_m": svic_real_z_m,
        "svic_real_valid": svic_real_valid,
        "cp_y": float(state.contact_patch[1]),
        "cp_z": float(state.contact_patch[2]),
    }


def compute_axle_roll_center(
    left_kpi: Dict[str, float],
    right_kpi: Dict[str, float],
) -> Tuple[float, float]:
    """Compute Roll Center (y_rc_m, z_rc_m) from left/right contact patch velocity normals in Y-Z plane.

    For instantaneous rotation about IC (y_IC, z_IC) around +x (ISO 8855):
        v_y = -omega_x * (z_cp - z_IC),  v_z = +omega_x * (y_cp - y_IC)
        s = v_y / v_z = (z_IC - z_cp) / (y_cp - y_IC)
    The line through CP and IC is therefore:
        s * y + z = z_cp + s * y_cp
    Intersecting the left and right lines gives (y_rc, z_rc).
    """
    s_l = left_kpi["vy_over_vz"]
    s_r = right_kpi["vy_over_vz"]
    y_l, z_l = left_kpi["cp_y"], left_kpi["cp_z"]
    y_r, z_r = right_kpi["cp_y"], right_kpi["cp_z"]
    denom = s_l - s_r
    if abs(denom) < 1e-9:
        return 0.0, 0.5 * (z_l + z_r)
    y_rc = ((z_l + s_l * y_l) - (z_r + s_r * y_r)) / denom
    z_rc = (z_l + s_l * y_l) - s_l * y_rc
    return float(y_rc), float(z_rc)


def compute_ackermann_pct(
    toe_fl_rad: float,
    toe_fr_rad: float,
    wheelbase_m: float,
    track_front_m: float,
) -> float:
    """Compute Ackermann % from left/right front steer angles (vehicle toe convention)."""
    # For a left turn: toe_fl_rad < 0 (turned left), toe_fr_rad > 0 (turned left)
    # Left wheel steer angle (positive left) = -toe_fl_rad; Right wheel steer angle (positive left) = toe_fr_rad
    delta_l = -toe_fl_rad
    delta_r = toe_fr_rad
    delta_avg = 0.5 * (delta_l + delta_r)
    if abs(delta_avg) < 1e-5:
        return 0.0
    # Inner wheel is L if delta_avg > 0, else R
    if delta_avg > 0:
        delta_in, delta_out = delta_l, delta_r
    else:
        delta_in, delta_out = abs(delta_r), abs(delta_l)
    # Ideal Ackermann difference: delta_in_ideal - delta_out_ideal
    # Using mean steer angle R = L / tan(|delta_avg|)
    R = wheelbase_m / max(abs(math.tan(delta_avg)), 1e-6)
    ideal_in = math.atan2(wheelbase_m, max(R - 0.5 * track_front_m, 1e-4))
    ideal_out = math.atan2(wheelbase_m, R + 0.5 * track_front_m)
    ideal_diff = ideal_in - ideal_out
    if abs(ideal_diff) < 1e-7:
        return 0.0
    return 100.0 * (delta_in - delta_out) / ideal_diff

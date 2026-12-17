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

    # Anti-dive / anti-squat via side-view swing arm angle tan(theta_sv) = -vx_wc / vz_wc (front) or +vx_wc / vz_wc (rear)
    h_cg = float(bundle.vehicle.cg_height)
    wb = float(bundle.hardpoints_3d.wheelbase_m)
    brakes = bundle.brakes.model_dump()
    brake_bias_f = float(brakes.get("brake_bias_front", 0.65))
    drive_bias_f = 0.5 if bundle.manifest.drivetrain_layout == DrivetrainLayout.AWD_4WD else 0.0

    # Front anti-dive: under braking (Fx < 0), wheel moves up (+vz) and rearward (-vx) -> slope dvx/dvz < 0
    tan_sv_f = -(vx_wc / vz_wc) if (is_front and abs(vz_wc) > 1e-9) else 0.0
    tan_sv_r = (vx_wc / vz_wc) if (not is_front and abs(vz_wc) > 1e-9) else 0.0
    anti_dive_pct = 100.0 * brake_bias_f * (wb / max(h_cg, 1e-6)) * tan_sv_f if is_front else 0.0
    anti_squat_pct = (
        100.0 * (1.0 - drive_bias_f) * (wb / max(h_cg, 1e-6)) * tan_sv_r if not is_front else 0.0
    )
    anti_lift_pct = 100.0 * (1.0 - brake_bias_f) * (wb / max(h_cg, 1e-6)) * tan_sv_r if not is_front else 0.0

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
        "vx_over_vz": vx_wc / vz_wc if abs(vz_wc) > 1e-9 else 0.0,
        "cp_y": float(state.contact_patch[1]),
        "cp_z": float(state.contact_patch[2]),
    }


def compute_axle_roll_center(
    left_kpi: Dict[str, float],
    right_kpi: Dict[str, float],
) -> Tuple[float, float]:
    """Compute Roll Center (y_rc_m, z_rc_m) from left/right contact patch velocity normals in Y-Z plane."""
    # Contact patch moves in direction (vy_over_vz, 1). Line from CP to IC has direction (-1, vy_over_vz)?
    # Wait: perpendicular to [vy, vz] = [vy_over_vz, 1] is [1, -vy_over_vz]!
    # So line from (y_L, z_L) in direction (1, -s_L): z - z_L = -s_L * (y - y_L)
    # Line from (y_R, z_R) in direction (1, -s_R): z - z_R = -s_R * (y - y_R)
    # Wait: for left wheel (y_L > 0) moving up (+z), if IC is inboard (y_IC < y_L, z_IC > z_L),
    # then contact patch moves OUTWARD (vy_L > 0) if z_IC < z_L, or INWARD (vy_L < 0) if z_IC > z_L!
    # Check: rotation around IC (y_IC, z_IC): v_y = -omega * (z_cp - z_IC), v_z = +omega * (y_cp - y_IC).
    # For y_cp > y_IC and v_z > 0 -> omega > 0. Then v_y = -omega * (z_cp - z_IC).
    # If z_IC > z_cp, v_y > 0 (outward)! If z_IC < z_cp, v_y < 0 (inward).
    # Ratio: v_y / v_z = -(z_cp - z_IC) / (y_cp - y_IC) = (z_IC - z_cp) / (y_cp - y_IC).
    # Therefore: z_IC - z_cp = (v_y / v_z) * (y_cp - y_IC) -> z_IC = z_cp - s * (y_IC - y_cp)!
    # Wait: let's check sign! (z_IC - z_cp) = s * (y_cp - y_IC) = -s * (y_IC - y_cp).
    # At y_IC = 0 (symmetric): z_IC = z_cp + s_L * y_cp!
    #Wait: if z_IC > 0 and y_cp > 0, then s_L = (z_IC - z_cp) / y_cp > 0, so v_y / v_z > 0 (outward)!
    # And for right (y_R < 0): z_IC - z_R = s_R * (y_R - y_IC), at y_IC = 0: z_IC = z_R + s_R * y_R.
    # For symmetric right: s_R = -s_L and y_R = -y_L, so s_R * y_R = s_L * y_L -> exact match!
    # Now wait: Roll Center is intersection of line (CP_L -> IC_L) and (CP_R -> IC_R)!
    # Wait: IC_L lies at (y_IC_L, z_IC_L) on the line z - z_L = -s_L * (y - y_L), which ALREADY passes through CP_L and IC_L!
    # Wait: if the line from CP_L to IC_L has equation z - z_L = -s_L * (y - y_L), then at y=0, z_RC = z_L + s_L * y_L!
    # Let's solve the 2x2 intersection of:
    #   s_L * y + z = z_L + s_L * y_L
    #   s_R * y + z = z_R + s_R * y_R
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

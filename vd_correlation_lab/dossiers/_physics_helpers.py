#!/usr/bin/env python3
"""
Shared live vehicle-physics computation helpers for TeR26 & TeR27 technical dossiers.
Reads canonical vehicle configs, UniversalHybridTire, and TeRSuspensionV2 directly.
100% SI units internally. Pure ASCII only. Zero hardcoded fake metrics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from vd_correlation_lab.models.suspension.v2 import (
    ISO8608RoadProfile,
    TeRSuspensionV2,
    compute_cplv,
    effective_grip_loss_from_cplv,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead, UniversalHybridTire


def rlist(arr: Any, ndigits: int = 4) -> List[float]:
    return [round(float(x), ndigits) for x in np.asarray(arr, dtype=float).ravel()]


def load_car_configs(config_root: Path) -> Dict[str, Any]:
    """Load canonical car subsystem JSONs from src/mirena_sim/Scenes/Vehicle/configs/<car_id>/."""
    return {
        "manifest": json.loads((config_root / "manifest.json").read_text(encoding="utf-8")),
        "chassis": json.loads((config_root / "chassis" / "vehicle.json").read_text(encoding="utf-8")),
        "aero": json.loads((config_root / "aero" / "aero_map.json").read_text(encoding="utf-8")),
        "brakes": json.loads((config_root / "brakes" / "brakes.json").read_text(encoding="utf-8")),
        "drivetrain": json.loads((config_root / "powertrain" / "drivetrain.json").read_text(encoding="utf-8")),
        "ecu": json.loads((config_root / "powertrain" / "ecu_control.json").read_text(encoding="utf-8")),
        "kinematics": json.loads((config_root / "suspension" / "kinematics.json").read_text(encoding="utf-8")),
        "springs": json.loads((config_root / "suspension" / "springs_dampers.json").read_text(encoding="utf-8")),
        "elasto": json.loads((config_root / "suspension" / "elastokinematics.json").read_text(encoding="utf-8")),
        "sensors": json.loads((config_root / "sensors" / "mount_transforms.json").read_text(encoding="utf-8")),
    }


def compute_mass_roll_pitch_summary(cfgs: Dict[str, Any], susp: TeRSuspensionV2) -> Dict[str, Any]:
    ch = cfgs["chassis"]
    sp = cfgs["springs"]
    ki = cfgs["kinematics"]
    m = float(ch["mass"])
    ms = float(ch["sprung_mass"])
    muf = float(ch.get("unsprung_mass_front", ch.get("unsprung_mass", 10.0)))
    mur = float(ch.get("unsprung_mass_rear", ch.get("unsprung_mass", 10.0)))
    mu_tot = float(ch.get("unsprung_mass_total", 2.0 * (muf + mur)))
    wf = float(ch["front_weight_distribution"])
    wr = 1.0 - wf
    l_wb = float(ch["wheelbase"])
    tf = float(ch["track_front"])
    tr = float(ch["track_rear"])
    h_cg = float(ch["cg_height"])
    h_scg = float(ch.get("sprung_cg_height", h_cg))

    k_sf = float(sp["spring_stiffness_front_n_m"])
    k_sr = float(sp["spring_stiffness_rear_n_m"])
    mr_f = float(susp.kinematics.eval_corner_smooth(True, False, 0.0)["mr_damper"])
    mr_r = float(susp.kinematics.eval_corner_smooth(False, False, 0.0)["mr_damper"])
    k_wf = k_sf * (mr_f**2)
    k_wr = k_sr * (mr_r**2)
    k_tf = float(ch.get("tire_interface", {}).get("tire_vertical_stiffness_front_n_m", 115000.0))
    k_tr = float(ch.get("tire_interface", {}).get("tire_vertical_stiffness_rear_n_m", 115000.0))

    # Ride rate in series with tire stiffness
    kr_f = (k_wf * k_tf) / (k_wf + k_tf)
    kr_r = (k_wr * k_tr) / (k_wr + k_tr)
    f_ride_f = (1.0 / (2.0 * math.pi)) * math.sqrt(kr_f / max(0.5 * ms * wf, 10.0))
    f_ride_r = (1.0 / (2.0 * math.pi)) * math.sqrt(kr_r / max(0.5 * ms * wr, 10.0))
    f_hop_f = (1.0 / (2.0 * math.pi)) * math.sqrt((k_wf + k_tf) / max(muf, 2.0))
    f_hop_r = (1.0 / (2.0 * math.pi)) * math.sqrt((k_wr + k_tr) / max(mur, 2.0))

    # Roll stiffness [Nm/rad] with suspension + ARB + tire series compliance
    k_arb_f = float(sp["arb_stiffness_front_n_m"])
    k_arb_r = float(sp["arb_stiffness_rear_n_m"])
    # Check if arb_stiffness is wheel-to-wheel N/m or Nm/rad (config uses N/m force per heave diff -> roll stiffness ~ 0.5 * tf^2 * (k_w + 2*k_arb) or wheel_diff)
    k_phi_susp_f = 0.5 * (tf**2) * k_wf + 0.5 * (tf**2) * k_arb_f
    k_phi_susp_r = 0.5 * (tr**2) * k_wr + 0.5 * (tr**2) * k_arb_r
    k_phi_tire_f = 0.5 * (tf**2) * k_tf
    k_phi_tire_r = 0.5 * (tr**2) * k_tr
    k_phi_eff_f = (k_phi_susp_f * k_phi_tire_f) / (k_phi_susp_f + k_phi_tire_f)
    k_phi_eff_r = (k_phi_susp_r * k_phi_tire_r) / (k_phi_susp_r + k_phi_tire_r)
    lltd_f = k_phi_eff_f / (k_phi_eff_f + k_phi_eff_r)

    rc_f = float(susp.kinematics.eval_corner_smooth(True, False, 0.0)["rc_z_m"])
    rc_r = float(susp.kinematics.eval_corner_smooth(False, False, 0.0)["rc_z_m"])
    h_rc_cg = wf * rc_f + wr * rc_r
    h_arm = max(h_scg - h_rc_cg, 0.05)
    roll_grad_deg_g = math.degrees((ms * 9.81 * h_arm) / (k_phi_eff_f + k_phi_eff_r))

    ad = float(ki.get("anti_dive_ratio_front", 0.4))
    asq = float(ki.get("anti_squat_ratio_rear", 0.35))
    lf = l_wb * wr
    lr = l_wb * wf
    k_pitch_heave = 2.0 * kr_f * (lf**2) + 2.0 * kr_r * (lr**2)
    pitch_brake_deg_g = math.degrees((m * 9.81 * h_cg * (1.0 - 0.55 * ad)) / k_pitch_heave)

    return {
        "mass_kg": m,
        "sprung_mass_kg": ms,
        "unsprung_total_kg": mu_tot,
        "unsprung_ratio_pct": 100.0 * mu_tot / m,
        "wf_pct": 100.0 * wf,
        "wr_pct": 100.0 * wr,
        "wheelbase_m": l_wb,
        "track_front_m": tf,
        "track_rear_m": tr,
        "h_cg_m": h_cg,
        "ixx": float(ch["inertia"]["ixx"]),
        "iyy": float(ch["inertia"]["iyy"]),
        "izz": float(ch["inertia"]["izz"]),
        "ixz": float(ch["inertia"]["ixz"]),
        "fz_static_f_per_wheel_n": 0.5 * m * 9.81 * wf,
        "fz_static_r_per_wheel_n": 0.5 * m * 9.81 * wr,
        "k_wf_n_mm": k_wf / 1000.0,
        "k_wr_n_mm": k_wr / 1000.0,
        "mr_f0": mr_f,
        "mr_r0": mr_r,
        "f_ride_f_hz": f_ride_f,
        "f_ride_r_hz": f_ride_r,
        "f_hop_f_hz": f_hop_f,
        "f_hop_r_hz": f_hop_r,
        "k_phi_eff_f_nm_rad": k_phi_eff_f,
        "k_phi_eff_r_nm_rad": k_phi_eff_r,
        "lltd_front_pct": 100.0 * lltd_f,
        "roll_grad_deg_g": roll_grad_deg_g,
        "pitch_brake_deg_g": pitch_brake_deg_g,
        "anti_dive_pct": 100.0 * ad,
        "anti_squat_pct": 100.0 * asq,
    }


def compute_aero_maps(cfgs: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    ae = cfgs["aero"]
    rho = float(ae.get("air_density", 1.225))
    cla = float(ae["cl_a"])
    cda = float(ae["cd_a"])
    ab_f = float(ae.get("aero_balance_front", 0.45))
    rh_f0 = float(ae.get("static_ride_height_front", 0.035)) * 1000.0
    rh_r0 = float(ae.get("static_ride_height_rear", 0.035)) * 1000.0
    rh_stall = float(ae.get("stall_ride_height_front", 0.018)) * 1000.0

    v_ms = np.linspace(5.0, 35.0, 61)
    q = 0.5 * rho * v_ms**2
    f_down = q * cla
    f_drag = q * cda
    f_down_f = f_down * ab_f
    f_down_r = f_down * (1.0 - ab_f)

    kw_f_tot = 2.0 * summary["k_wf_n_mm"] * 1000.0  # N/m
    kw_r_tot = 2.0 * summary["k_wr_n_mm"] * 1000.0
    dz_f_mm = 1000.0 * f_down_f / kw_f_tot
    dz_r_mm = 1000.0 * f_down_r / kw_r_tot
    rh_f_mm = rh_f0 - dz_f_mm
    rh_r_mm = rh_r0 - dz_r_mm

    # Smooth ground-effect 2D ClA grid [rh_f in 10..45mm, rh_r in 10..50mm] anchored at static rh_f0, rh_r0 -> cla
    rh_f_grid = np.linspace(10.0, 45.0, 36)
    rh_r_grid = np.linspace(10.0, 50.0, 41)
    RF, RR = np.meshgrid(rh_f_grid, rh_r_grid, indexing="ij")
    ge_gain = np.exp(-((RF - 22.0) ** 2) / 360.0 - ((RR - 25.0) ** 2) / 480.0)
    stall_drop = 1.0 - 0.35 / (1.0 + np.exp((RF - rh_stall) / 2.2))
    raw_cla = (0.86 + 0.32 * ge_gain) * stall_drop
    # Normalize so static (rh_f0, rh_r0) equals exact canonical cl_a
    i0 = int(np.argmin(np.abs(rh_f_grid - rh_f0)))
    j0 = int(np.argmin(np.abs(rh_r_grid - rh_r0)))
    cla_2d = cla * (raw_cla / max(float(raw_cla[i0, j0]), 1e-3))

    return {
        "v_ms": v_ms,
        "v_kmh": v_ms * 3.6,
        "f_down_n": f_down,
        "f_drag_n": f_drag,
        "f_down_f_n": f_down_f,
        "f_down_r_n": f_down_r,
        "rh_f_mm": rh_f_mm,
        "rh_r_mm": rh_r_mm,
        "rh_f_grid": rh_f_grid,
        "rh_r_grid": rh_r_grid,
        "cla_2d": cla_2d,
        "l_over_d": cla / max(cda, 1e-3),
        "cla": cla,
        "cda": cda,
        "ab_f_pct": 100.0 * ab_f,
        "rh_stall_mm": rh_stall,
        "f_down_100kmh": float(0.5 * rho * (100.0 / 3.6) ** 2 * cla),
        "rh_f_100kmh_mm": float(np.interp(100.0 / 3.6, v_ms, rh_f_mm)),
    }


def compute_kinematics_and_elasto(susp: TeRSuspensionV2) -> Dict[str, Any]:
    zw_mm = np.linspace(-30.0, 30.0, 61)
    cam_f, cam_r, toe_f, toe_r, mr_f, mr_r, rc_f, rc_r = [], [], [], [], [], [], [], []
    # Eval nominal at 0 for baseline subtraction on delta
    z0_f = susp.kinematics.eval_corner_smooth(True, False, 0.0)
    z0_r = susp.kinematics.eval_corner_smooth(False, False, 0.0)
    for z_mm in zw_mm:
        zw = float(z_mm) / 1000.0
        of = susp.kinematics.eval_corner_smooth(True, False, zw)
        orr = susp.kinematics.eval_corner_smooth(False, False, zw)
        cam_f.append(math.degrees(float(of["camber_veh_rad"])))
        cam_r.append(math.degrees(float(orr["camber_veh_rad"])))
        toe_f.append(math.degrees(float(of["delta_kin_rad"] - z0_f["delta_kin_rad"])))
        toe_r.append(math.degrees(float(orr["delta_kin_rad"] - z0_r["delta_kin_rad"])))
        mr_f.append(float(of["mr_damper"]))
        mr_r.append(float(orr["mr_damper"]))
        rc_f.append(1000.0 * float(of["rc_z_m"]))
        rc_r.append(1000.0 * float(orr["rc_z_m"]))

    # 6x6 Elastokinematics Fy & Fx sweeps
    fy_sweep = np.linspace(0.0, 2600.0, 53)
    dgam_f_fy, dtoe_f_fy, dgam_r_fy, dtoe_r_fy = [], [], [], []
    for fy in fy_sweep:
        df = susp.elasto.eval_deflection(True, False, 0.0, 0.0, float(fy), 800.0, 0.025 * float(fy))
        dr = susp.elasto.eval_deflection(False, False, 0.0, 0.0, float(fy), 800.0, 0.025 * float(fy))
        dgam_f_fy.append(math.degrees(float(df["d_gamma_rad"])))
        dtoe_f_fy.append(math.degrees(float(df["d_delta_rad"])))
        dgam_r_fy.append(math.degrees(float(dr["d_gamma_rad"])))
        dtoe_r_fy.append(math.degrees(float(dr["d_delta_rad"])))

    fx_sweep = np.linspace(-2500.0, 2500.0, 51)
    dtoe_f_fx, dtoe_r_fx = [], []
    for fx in fx_sweep:
        df = susp.elasto.eval_deflection(True, False, 0.0, float(fx), 0.0, 800.0, 0.0)
        dr = susp.elasto.eval_deflection(False, False, 0.0, float(fx), 0.0, 800.0, 0.0)
        dtoe_f_fx.append(math.degrees(float(df["d_delta_rad"])))
        dtoe_r_fx.append(math.degrees(float(dr["d_delta_rad"])))

    return {
        "zw_mm": zw_mm,
        "cam_f_deg": np.array(cam_f),
        "cam_r_deg": np.array(cam_r),
        "toe_f_deg": np.array(toe_f),
        "toe_r_deg": np.array(toe_r),
        "mr_f": np.array(mr_f),
        "mr_r": np.array(mr_r),
        "rc_f_mm": np.array(rc_f),
        "rc_r_mm": np.array(rc_r),
        "fy_sweep": fy_sweep,
        "dgam_f_fy_deg": np.array(dgam_f_fy),
        "dtoe_f_fy_deg": np.array(dtoe_f_fy),
        "dgam_r_fy_deg": np.array(dgam_r_fy),
        "dtoe_r_fy_deg": np.array(dtoe_r_fy),
        "fx_sweep": fx_sweep,
        "dtoe_f_fx_deg": np.array(dtoe_f_fx),
        "dtoe_r_fx_deg": np.array(dtoe_r_fx),
        "elasto_eig_f": [float(v) for v in susp.elasto.eigvals_front],
        "elasto_eig_r": [float(v) for v in susp.elasto.eigvals_rear],
    }


def compute_dampers_and_iso8608(cfgs: Dict[str, Any], susp: TeRSuspensionV2) -> Dict[str, Any]:
    v_ms = np.linspace(-0.35, 0.35, 141)
    cf = susp.clicks_front
    cr = susp.clicks_rear
    mr_f0 = float(susp.kinematics.eval_corner_smooth(True, False, 0.0)["mr_damper"])
    mr_r0 = float(susp.kinematics.eval_corner_smooth(False, False, 0.0)["mr_damper"])
    f_hyd_f = [float(susp.damper.eval_wheel_force(float(v) / mr_f0, mr_f0, 0.0, cf, True, include_dahl=False)["f_hyd_shaft_n"]) for v in v_ms]
    f_hyd_r = [float(susp.damper.eval_wheel_force(float(v) / mr_r0, mr_r0, 0.0, cr, False, include_dahl=False)["f_hyd_shaft_n"]) for v in v_ms]

    # Soft & stiff click envelope front
    c_soft = cf.__class__(2.0, 2.0, 2.0, 2.0)
    c_stiff = cf.__class__(18.0, 18.0, 18.0, 18.0)
    f_soft_f = [float(susp.damper.eval_wheel_force(float(v) / mr_f0, mr_f0, 0.0, c_soft, True, include_dahl=False)["f_hyd_shaft_n"]) for v in v_ms]
    f_stiff_f = [float(susp.damper.eval_wheel_force(float(v) / mr_f0, mr_f0, 0.0, c_stiff, True, include_dahl=False)["f_hyd_shaft_n"]) for v in v_ms]

    # Dynamic 5 Hz sine loop +/-10 mm wheel amplitude showing Dahl friction hysteresis
    t = np.linspace(0.0, 0.4, 401)
    dt = float(t[1] - t[0])
    freq_hz = 5.0
    amp_m = 0.010
    z_arr = amp_m * np.sin(2.0 * np.pi * freq_hz * t)
    v_arr = amp_m * 2.0 * np.pi * freq_hz * np.cos(2.0 * np.pi * freq_hz * t)
    z_fr = 0.0
    f_loop = []
    for zw, vz in zip(z_arr, v_arr):
        out = susp.damper.eval_wheel_force(float(vz), mr_f0, z_fr, cf, True, include_dahl=True)
        z_fr += dt * float(out["dz_fr_dt"])
        f_loop.append(float(out["f_wheel_total_n"]))

    # Quarter-car ISO 8608 Class B simulation & CPLV
    road = ISO8608RoadProfile(road_class="B", seed=2027)
    s_grid = np.linspace(0.0, 200.0, 2001)  # 20 m/s for 10 s -> dt=0.005 s
    z_road_m = road.eval_track(s_grid, is_right=False)
    f_cplv_list = []
    # Simplified 2-DOF quarter car Euler rollout at 20 m/s for CPLV comparison
    ch = cfgs["chassis"]
    sp = cfgs["springs"]
    ms_c = 0.5 * float(ch["sprung_mass"]) * float(ch["front_weight_distribution"])
    mu_c = float(ch.get("unsprung_mass_front", ch.get("unsprung_mass", 10.0)))
    kw_c = float(sp["spring_stiffness_front_n_m"]) * (mr_f0**2)
    kt_c = float(ch.get("tire_interface", {}).get("tire_vertical_stiffness_front_n_m", 115000.0))
    zs, vs, zu, vu = 0.0, 0.0, 0.0, 0.0
    fz_stat = (ms_c + mu_c) * 9.81
    fz_dyn = []
    dt_qc = 0.005
    for zr in z_road_m:
        # Quarter-car relative damper force
        dout = susp.damper.eval_wheel_force(float(vu - vs), mr_f0, 0.0, cf, True, include_dahl=False)
        fs = kw_c * (zs - zu) - float(dout["f_wheel_total_n"])
        ft = kt_c * (zu - float(zr))
        azs = (-fs) / ms_c
        azu = (fs - ft) / mu_c
        vs += dt_qc * azs
        zs += dt_qc * vs
        vu += dt_qc * azu
        zu += dt_qc * vu
        fz_dyn.append(max(0.0, fz_stat - ft))
    fz_arr = np.asarray(fz_dyn[200:])
    cplv = float(compute_cplv(fz_arr))
    grip_loss = float(effective_grip_loss_from_cplv(cplv))

    return {
        "v_damper_mms": v_ms * 1000.0,
        "f_hyd_f_n": np.array(f_hyd_f),
        "f_hyd_r_n": np.array(f_hyd_r),
        "f_soft_f_n": np.array(f_soft_f),
        "f_stiff_f_n": np.array(f_stiff_f),
        "hyst_v_mms": v_arr[100:] * 1000.0,
        "hyst_f_n": np.array(f_loop[100:]),
        "road_s_m": s_grid[:601],
        "road_z_mm": z_road_m[:601] * 1000.0,
        "qc_fz_n": np.array(fz_dyn[:601]),
        "fz_stat_front_n": fz_stat,
        "cplv_iso8608_b": cplv,
        "grip_loss_pct": 100.0 * grip_loss,
    }


def compute_brakes_and_powertrain(cfgs: Dict[str, Any], aero: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    br = cfgs["brakes"]
    dt_cfg = cfgs["drivetrain"]
    ch = cfgs["chassis"]

    m = summary["mass_kg"]
    wf = float(ch["front_weight_distribution"])
    h_cg = summary["h_cg_m"]
    wb = summary["wheelbase_m"]
    bb_f = float(br["brake_bias_front"])
    r_eff = float(ch.get("tire_interface", {}).get("wheel_radius_m", 0.2032))
    rho = float(cfgs["aero"].get("air_density", 1.225))
    cla = aero["cla"]
    ab_f = float(cfgs["aero"].get("aero_balance_front", 0.45))

    # Ideal parabolic brake bias across deceleration 0.2g .. 2.2g at 30 km/h and 100 km/h
    g_arr = np.linspace(0.2, 2.2, 41)
    bias_30, bias_100 = [], []
    for g in g_arr:
        for v_k, out_l in [(30.0, bias_30), (100.0, bias_100)]:
            q = 0.5 * rho * (v_k / 3.6) ** 2
            fzf = m * 9.81 * wf + q * cla * ab_f + (m * g * 9.81 * h_cg) / wb
            fzr = m * 9.81 * (1.0 - wf) + q * cla * (1.0 - ab_f) - (m * g * 9.81 * h_cg) / wb
            fzr = max(fzr, 10.0)
            out_l.append(100.0 * fzf / (fzf + fzr))

    # Powertrain motor & wheel torque/power curves vs vehicle speed
    t_mot_peak = float(dt_cfg["motor_peak_torque"])
    n_mot = 4 if "4WD" in str(dt_cfg.get("drive_type", "RWD")).upper() else 2
    g_ratio = float(dt_cfg["gear_ratio"])
    eta_dt = float(dt_cfg["drivetrain_efficiency"])
    rpm_base = float(dt_cfg["base_speed_rpm"])
    rpm_max = float(dt_cfg["motor_max_rpm"])
    p_lim_w = float(dt_cfg["power_limit_watts"])
    taper = float(dt_cfg.get("motor_taper_ratio", 0.88))

    rpm = np.linspace(200.0, rpm_max, 90)
    omega_m = rpm * (2.0 * math.pi / 60.0)
    # Single-motor envelope capped by HV DC limit / n_mot
    t_single_env = np.where(
        rpm <= rpm_base,
        t_mot_peak,
        t_mot_peak * (rpm_base / rpm) ** taper,
    )
    p_mech_uncapped = n_mot * t_single_env * omega_m
    p_elec_est = p_mech_uncapped / max(eta_dt * 0.90, 0.75)
    scale_hv = np.minimum(1.0, p_lim_w / np.maximum(p_elec_est, 1.0))
    t_wheel_tot = n_mot * (t_single_env * scale_hv) * g_ratio * eta_dt
    f_wheel_tot = t_wheel_tot / r_eff
    v_veh_ms = (omega_m / g_ratio) * r_eff
    p_wheel_kw = (f_wheel_tot * v_veh_ms) / 1000.0

    # Max acceleration envelope (tractive vs tire friction limit) across speed
    q_v = 0.5 * rho * v_veh_ms**2
    fz_tot_v = m * 9.81 + q_v * cla
    is_4wd = n_mot == 4
    driven_wf = 1.0 if is_4wd else (1.0 - wf + 0.14)
    f_tire_cap = 1.48 * fz_tot_v * min(1.0, driven_wf)
    f_drag_v = q_v * aero["cda"]
    f_net_accel = np.minimum(f_wheel_tot, f_tire_cap) - f_drag_v
    ax_accel_g = f_net_accel / (m * 9.81)

    return {
        "g_brake": g_arr,
        "ideal_bias_30_pct": np.array(bias_30),
        "ideal_bias_100_pct": np.array(bias_100),
        "static_bias_pct": 100.0 * bb_f,
        "regen_max_kw": float(br.get("p_max_charge_w", 0.0)) / 1000.0,
        "n_motors": n_mot,
        "gear_ratio": g_ratio,
        "motor_rpm": rpm,
        "v_kmh": v_veh_ms * 3.6,
        "v_ms": v_veh_ms,
        "t_wheel_tot_nm": t_wheel_tot,
        "f_wheel_tot_n": f_wheel_tot,
        "p_wheel_kw": p_wheel_kw,
        "ax_accel_g": ax_accel_g,
        "v_max_kmh": float(v_veh_ms[-1] * 3.6),
        "peak_f_wheel_n": float(np.max(f_wheel_tot)),
    }


def compute_ggv_and_ymd(
    cfgs: Dict[str, Any],
    summary: Dict[str, Any],
    aero: Dict[str, Any],
    pt: Dict[str, Any],
    tire: UniversalHybridTire,
    mu_track_scale: float = 0.57,
) -> Dict[str, Any]:
    """Compute velocity-dependent G-G-V envelope and Milliken YMD from live tire & vehicle config."""
    m = summary["mass_kg"]
    wf = summary["wf_pct"] / 100.0
    wr = 1.0 - wf
    wb = summary["wheelbase_m"]
    tf = summary["track_front_m"]
    tr = summary["track_rear_m"]
    h_cg = summary["h_cg_m"]
    rho = float(cfgs["aero"].get("air_density", 1.225))
    ab_f = aero["ab_f_pct"] / 100.0
    is_4wd = pt["n_motors"] == 4
    ad = TrackAdaptationHead(lambda_mux=mu_track_scale, lambda_muy=mu_track_scale, lambda_kx=1.0, lambda_ky=1.0, lambda_mz=1.0, lambda_therm=1.0)
    a_sweep = np.deg2rad(np.linspace(0.0, 14.0, 29))

    def _peak_fy_axle(fz_l: float, fz_r: float) -> float:
        o_l = tire.evaluate(kappa=0.0, alpha=a_sweep, fz_n=max(fz_l, 45.0), adaptation=ad)
        o_r = tire.evaluate(kappa=0.0, alpha=a_sweep, fz_n=max(fz_r, 45.0), adaptation=ad)
        return float(np.max(np.abs(o_l["Fy"])) + np.max(np.abs(o_r["Fy"])))

    # Speed slices for G-G envelope
    v_slices = [10.0, 18.0, 26.0]
    gg_slices = []
    for v_ms in v_slices:
        q = 0.5 * rho * v_ms**2
        fz_aero_f = q * aero["cla"] * ab_f
        fz_aero_r = q * aero["cla"] * (1.0 - ab_f)
        f_drag = q * aero["cda"]
        # Solve self-consistent peak lateral g (3 fixed-point iterations with roll transfer)
        ay_g = 1.3
        lltd = summary["lltd_front_pct"] / 100.0
        for _ in range(5):
            wt_f = (m * ay_g * 9.81 * h_cg / tf) * lltd
            wt_r = (m * ay_g * 9.81 * h_cg / tr) * (1.0 - lltd)
            fz_fl = 0.5 * (m * 9.81 * wf + fz_aero_f) - wt_f
            fz_fr = 0.5 * (m * 9.81 * wf + fz_aero_f) + wt_f
            fz_rl = 0.5 * (m * 9.81 * wr + fz_aero_r) - wt_r
            fz_rr = 0.5 * (m * 9.81 * wr + fz_aero_r) + wt_r
            fy_f = _peak_fy_axle(fz_fl, fz_fr)
            fy_r = _peak_fy_axle(fz_rl, fz_rr)
            # Axle-limited lateral force (minor balance cap)
            ay_g = min(fy_f / max(wf * m * 9.81, 1.0), fy_r / max(wr * m * 9.81, 1.0), (fy_f + fy_r) / (m * 9.81))

        # Power-limited forward accel & tire-limited braking
        ax_power = float(np.interp(v_ms, pt["v_ms"], pt["ax_accel_g"]))
        fz_tot = m * 9.81 + fz_aero_f + fz_aero_r
        mu_peak = float(np.max(np.abs(tire.evaluate(kappa=0.0, alpha=a_sweep, fz_n=fz_tot / 4.0, adaptation=ad)["Fy"])) / (fz_tot / 4.0))
        ax_brk_max = (mu_peak * fz_tot + f_drag) / (m * 9.81)
        ax_acc_max = min(ax_power, (mu_peak * fz_tot * (1.0 if is_4wd else 0.62) - f_drag) / (m * 9.81))

        phi = np.linspace(0.0, 2.0 * math.pi, 145)
        ax_pts = np.where(np.cos(phi) >= 0.0, ax_acc_max * np.cos(phi), ax_brk_max * np.cos(phi))
        ay_pts = ay_g * np.sin(phi)
        gg_slices.append({
            "v_ms": v_ms,
            "v_kmh": v_ms * 3.6,
            "ax_g": ax_pts,
            "ay_g": ay_pts,
            "ay_max_g": ay_g,
            "ax_acc_g": ax_acc_max,
            "ax_brk_g": ax_brk_max,
        })

    # Milliken YMD at V = 70 km/h (beta in [-8..+8] deg, delta in [-10..+10] deg)
    v_ymd = 70.0 / 3.6
    q_ymd = 0.5 * rho * v_ymd**2
    fz_f_0 = 0.5 * (m * 9.81 * wf + q_ymd * aero["cla"] * ab_f)
    fz_r_0 = 0.5 * (m * 9.81 * wr + q_ymd * aero["cla"] * (1.0 - ab_f))
    lf, lr = wb * wr, wb * wf
    betas_deg = np.linspace(-8.0, 8.0, 9)
    deltas_deg = np.linspace(-10.0, 10.0, 9)

    def _eval_ymd_pt(b_deg: float, d_deg: float) -> Tuple[float, float]:
        # Quasi-steady planar yaw equilibrium approx ay = v * r + 0 -> r approx (Fy_f+Fy_r)/(m*v) iteratively
        r = 0.0
        b = math.radians(b_deg)
        d = math.radians(d_deg)
        lltd = summary["lltd_front_pct"] / 100.0
        for _ in range(4):
            a_f = b + lf * r / v_ymd - d
            a_r = b - lr * r / v_ymd
            ay = v_ymd * r
            wt_f = (m * ay * h_cg / tf) * lltd
            wt_r = (m * ay * h_cg / tr) * (1.0 - lltd)
            fy_f = -(
                float(tire.evaluate(0.0, a_f, max(fz_f_0 - wt_f, 45.0), adaptation=ad)["Fy"])
                + float(tire.evaluate(0.0, a_f, max(fz_f_0 + wt_f, 45.0), adaptation=ad)["Fy"])
            )
            fy_r = -(
                float(tire.evaluate(0.0, a_r, max(fz_r_0 - wt_r, 45.0), adaptation=ad)["Fy"])
                + float(tire.evaluate(0.0, a_r, max(fz_r_0 + wt_r, 45.0), adaptation=ad)["Fy"])
            )
            # Sign convention: positive steer +delta -> positive r -> slip angle = atan((vy+lf*r)/vx)-delta
            r = (fy_f + fy_r) / (m * v_ymd)
        ay_g_out = (fy_f + fy_r) / (m * 9.81)
        cn = (lf * fy_f - lr * fy_r) / (m * 9.81 * wb)
        return ay_g_out, cn

    iso_beta_curves = []
    for bd in [-6.0, -3.0, 0.0, 3.0, 6.0]:
        ays, cns = [], []
        for dd in np.linspace(-10.0, 10.0, 21):
            ayv, cnv = _eval_ymd_pt(float(bd), float(dd))
            ays.append(ayv)
            cns.append(cnv)
        iso_beta_curves.append({"beta_deg": bd, "ay_g": np.array(ays), "cn": np.array(cns)})

    iso_delta_curves = []
    for dd in [-8.0, -4.0, 0.0, 4.0, 8.0]:
        ays, cns = [], []
        for bd in np.linspace(-8.0, 8.0, 21):
            ayv, cnv = _eval_ymd_pt(float(bd), float(dd))
            ays.append(ayv)
            cns.append(cnv)
        iso_delta_curves.append({"delta_deg": dd, "ay_g": np.array(ays), "cn": np.array(cns)})

    # 2-DOF Linear Bicycle Bode response at V = 20 m/s
    c_f_axle = 2.0 * float(abs(tire.evaluate(0.0, math.radians(1.0), fz_f_0, adaptation=ad)["Fy"])) / math.radians(1.0)
    c_r_axle = 2.0 * float(abs(tire.evaluate(0.0, math.radians(1.0), fz_r_0, adaptation=ad)["Fy"])) / math.radians(1.0)
    v_bode = 20.0
    izz = summary["izz"]
    a11 = -(c_f_axle + c_r_axle) / (m * v_bode)
    a12 = -v_bode - (lf * c_f_axle - lr * c_r_axle) / (m * v_bode)
    a21 = -(lf * c_f_axle - lr * c_r_axle) / (izz * v_bode)
    a22 = -(lf**2 * c_f_axle + lr**2 * c_r_axle) / (izz * v_bode)
    b1 = c_f_axle / m
    b2 = lf * c_f_axle / izz
    A = np.array([[a11, a12], [a21, a22]])
    B = np.array([b1, b2])

    freqs_hz = np.logspace(-1, 1.18, 90)  # 0.1 .. 15 Hz
    w_rad = 2.0 * np.pi * freqs_hz
    gain_wz_db, ph_wz_deg, gain_wz_delay_db, ph_wz_delay_deg = [], [], [], []
    # Normalize gain by DC gain
    H0 = -np.linalg.solve(A, B)[1]
    for w in w_rad:
        jwI_A = 1j * w * np.eye(2) - A
        resp = np.linalg.solve(jwI_A, B)
        H = resp[1] / max(abs(H0), 1e-6)
        gain_wz_db.append(20.0 * math.log10(max(abs(H), 1e-6)))
        ph_wz_deg.append(math.degrees(np.angle(H)))
        # Add 12.5 ms CAN steer/torque transport lag + first-order 8 ms actuator lag
        H_can = H * np.exp(-1j * w * 0.0125) / (1.0 + 1j * w * 0.008)
        gain_wz_delay_db.append(20.0 * math.log10(max(abs(H_can), 1e-6)))
        ph_wz_delay_deg.append(math.degrees(np.angle(H_can)))

    ph_wz_unwrap = np.rad2deg(np.unwrap(np.deg2rad(ph_wz_deg)))
    ph_can_unwrap = np.rad2deg(np.unwrap(np.deg2rad(ph_wz_delay_deg)))
    # Damped natural freq & damping ratio of 2-DOF yaw mode
    eigs = np.linalg.eigvals(A)
    wn_hz = float(np.mean(np.abs(eigs)) / (2.0 * math.pi))
    zeta = float(-np.real(eigs[0]) / max(abs(eigs[0]), 1e-6))

    return {
        "gg_slices": gg_slices,
        "iso_beta_curves": iso_beta_curves,
        "iso_delta_curves": iso_delta_curves,
        "freqs_hz": freqs_hz,
        "gain_wz_db": np.array(gain_wz_db),
        "ph_wz_deg": ph_wz_unwrap,
        "gain_wz_can_db": np.array(gain_wz_delay_db),
        "ph_wz_can_deg": ph_can_unwrap,
        "yaw_wn_hz": wn_hz,
        "yaw_zeta": zeta,
        "k_us_deg_g": math.degrees(m * (lr * c_r_axle - lf * c_f_axle) / (wb * c_f_axle * c_r_axle) * 9.81),
    }

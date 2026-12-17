#!/usr/bin/env python3
"""
FSG Event Optimizers: Skidpad, Autocross (~1.05 km), and Endurance (22 km w/ 11 km Driver Change)
using JointSetupTrajectoryOptimizer (40-State 14-DOF + UniversalHybridTire v2).

Evaluates both FSG_RUBBERED (0.57) and COLD_TEST_OCT (0.47) grip regimes, comparing
Baseline Setup vs Jointly Optimized Setup (including P_cold_f, P_cold_r, heave springs,
ARBs, static ride heights, camber, toe, brake bias, regen cap <= 25 kW, 4WD torque bias),
and computes official Formula Student Germany (FSG) dynamic scores.

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.tire_mf62_pinn.universal import (  # noqa: E402
    TireConfig,
    UniversalHybridTire,
)
from vd_correlation_lab.optimization.joint_setup_trajectory_optimizer import (  # noqa: E402
    JointSetupTrajectoryOptimizer,
    OptimizationResult,
    SETUP_KEYS,
    TER27_BASE_CONSTANTS,
    TrackProblemSpec,
    default_setup_dict,
    verify_setup_on_40state_14dof,
)
from vd_correlation_lab.optimization.lap_time_sim.scoring import (  # noqa: E402
    compute_fs_scores,
    project_endurance_22km,
)
from vd_correlation_lab.optimization.lap_time_sim.tracks.generate_tracks import (  # noqa: E402
    build_fsg_autocross_endurance,
)


def make_skidpad_spec(
    n_intervals: int = 24,
    t_init_c: float = 25.0,
) -> TrackProblemSpec:
    """Official FSG Skidpad circle (R_center = 9.125 m, width = 3.0 m, min_clear >= 0.150 m)."""
    r_c = 9.125
    th = np.linspace(0.0, 2.0 * math.pi, n_intervals + 1)
    ds = np.full(n_intervals, 2.0 * math.pi * r_c / n_intervals, dtype=np.float64)
    return TrackProblemSpec(
        name="skidpad",
        ds=ds,
        kappa=np.full(n_intervals + 1, 1.0 / r_c, dtype=np.float64),
        w_left=np.full(n_intervals + 1, 1.50, dtype=np.float64),
        w_right=np.full(n_intervals + 1, 1.50, dtype=np.float64),
        x_ref=r_c * np.sin(th),
        y_ref=r_c * (1.0 - np.cos(th)),
        psi_ref=th,
        is_closed=True,
        periodic=True,
        t_init_c=t_init_c,
        t_road_c=28.0,
        t_amb_c=22.0,
        min_clearance_m=0.150,
    )


def make_fsg_track_spec(
    name: str = "autocross",
    n_intervals: int = 72,
    t_init_c: float = 38.0,
    e_lap_max_kj: float | None = None,
    thermal_ss_target_f_c: float | None = None,
    thermal_ss_target_r_c: float | None = None,
) -> TrackProblemSpec:
    """
    Build periodic collocation mesh on canonical FSG Autocross / Endurance track (~1.055 km).
    Smoothly resamples centerline coordinates and curvature to n_intervals.
    """
    trk = build_fsg_autocross_endurance(ds_target=0.5)
    s_dense = trk.s
    L = float(trk.length)
    s_grid = np.linspace(0.0, L, n_intervals + 1)

    cs_x = CubicSpline(np.append(s_dense, L), np.append(trk.x, trk.x[0]), bc_type="periodic")
    cs_y = CubicSpline(np.append(s_dense, L), np.append(trk.y, trk.y[0]), bc_type="periodic")
    xr = cs_x(s_grid)
    yr = cs_y(s_grid)
    dx = cs_x(s_grid, 1)
    dy = cs_y(s_grid, 1)
    ddx = cs_x(s_grid, 2)
    ddy = cs_y(s_grid, 2)
    psi = np.unwrap(np.arctan2(dy, dx))
    spd2 = np.maximum(dx * dx + dy * dy, 1e-6)
    kap = (dx * ddy - dy * ddx) / np.power(spd2, 1.5)
    # Clip pathological peaks from coarse spline curvature while preserving closed-loop integral
    kap = np.clip(kap, -0.15, 0.15)
    ds = np.full(n_intervals, L / n_intervals, dtype=np.float64)

    return TrackProblemSpec(
        name=name,
        ds=ds,
        kappa=kap,
        w_left=np.full(n_intervals + 1, 1.80, dtype=np.float64),
        w_right=np.full(n_intervals + 1, 1.80, dtype=np.float64),
        x_ref=xr,
        y_ref=yr,
        psi_ref=psi,
        is_closed=True,
        periodic=True,
        t_init_c=t_init_c,
        t_road_c=35.0,
        t_amb_c=24.0,
        min_clearance_m=0.150,
        e_lap_max_kj=e_lap_max_kj,
        thermal_ss_target_f_c=thermal_ss_target_f_c,
        thermal_ss_target_r_c=thermal_ss_target_r_c,
    )


def simulate_22km_endurance_thermal_profile(
    res: OptimizationResult,
    t_init_c: float = 28.0,
    driver_change_pause_s: float = 180.0,
) -> Dict[str, Any]:
    """
    Integrate 2-state flash/bulk thermal + ideal-gas hot pressure + cumulative HV energy
    over a full 22 km Endurance (~21 laps) including a 180 s driver-change cooldown at 11 km.
    """
    tire = UniversalHybridTire(TireConfig.for_compound("R20"), use_pinn=True)
    tr = res.trajectory
    s_m = tr["s_m"]
    lap_len_m = float(s_m[-1])
    n_laps = max(int(math.ceil(22000.0 / lap_len_m)), 1)
    lap_switch = n_laps // 2

    # Compute local segment dt, slip velocities, and nominal axle forces along lap
    ds = np.diff(s_m)
    vx = np.maximum(tr["vx_ms"][:-1], 3.5)
    dt_seg = ds / vx
    lap_time_s = float(np.sum(dt_seg))

    v_eff = np.maximum(vx, 3.0)
    om_w = v_eff / TER27_BASE_CONSTANTS["wheel_radius_m"]
    kap_f = tr["kappa_f"][:-1]
    kap_r = tr["kappa_r"][:-1]
    ay_abs = np.abs(tr["ay_g"][:-1]) * TER27_BASE_CONSTANTS["gravity"]
    ax_vec = tr["ax_g"][:-1] * TER27_BASE_CONSTANTS["gravity"]

    # Approximate steady-state lateral force split (0.45 F / 0.55 R) & normal loads
    m_tot = TER27_BASE_CONSTANTS["mass_kg"]
    fz_f_base = 0.5 * m_tot * (9.80665 * 0.45 - ax_vec * 0.29 / 1.54)
    fz_r_base = 0.5 * m_tot * (9.80665 * 0.55 + ax_vec * 0.29 / 1.54)
    fy_f = 0.45 * m_tot * ay_abs * 0.5
    fy_r = 0.55 * m_tot * ay_abs * 0.5
    fx_f = 0.5 * m_tot * ax_vec * res.setup_opt["torque_bias_4wd"]
    fx_r = 0.5 * m_tot * ax_vec * (1.0 - res.setup_opt["torque_bias_4wd"])
    al_est = np.clip(ay_abs / (18.0 * 9.81), 0.0, 0.16)
    vsx_f = -kap_f * v_eff
    vsx_r = -kap_r * v_eff
    vsy = -np.tan(al_est) * v_eff

    p_cold_f_pa = res.setup_opt["P_cold_f"] * 1000.0
    p_cold_r_pa = res.setup_opt["P_cold_r"] * 1000.0

    ts_f, tb_f = float(t_init_c), float(t_init_c)
    ts_r, tb_r = float(t_init_c), float(t_init_c)
    t_cum_s = 0.0
    d_cum_km = 0.0
    e_cum_kwh = 0.0

    hist_d_km: List[float] = [0.0]
    hist_t_s: List[float] = [0.0]
    hist_ts_f: List[float] = [ts_f]
    hist_tb_f: List[float] = [tb_f]
    hist_ts_r: List[float] = [ts_r]
    hist_tb_r: List[float] = [tb_r]
    hist_pf: List[float] = [float(tire.thermo.hot_pressure_pa(tb_f, p_cold_f_pa) / 1000.0)]
    hist_pr: List[float] = [float(tire.thermo.hot_pressure_pa(tb_r, p_cold_r_pa) / 1000.0)]
    hist_mu_f: List[float] = [float(tire.thermo.grip_multiplier(ts_f, 1.0))]
    hist_mu_r: List[float] = [float(tire.thermo.grip_multiplier(ts_r, 1.0))]
    hist_ekwh: List[float] = [0.0]

    for lap in range(1, n_laps + 1):
        for i in range(len(ds)):
            dti = float(dt_seg[i])
            dts_f, dtb_f, _ = tire.thermo.derivatives(
                ts_f, tb_f, fz_f_base[i], fx_f[i], fy_f[i], vsx_f[i], vsy[i], om_w[i], v_eff[i], p_cold_pa=p_cold_f_pa
            )
            dts_r, dtb_r, _ = tire.thermo.derivatives(
                ts_r, tb_r, fz_r_base[i], fx_r[i], fy_r[i], vsx_r[i], vsy[i], om_w[i], v_eff[i], p_cold_pa=p_cold_r_pa
            )
            ts_f = float(np.clip(ts_f + dti * float(dts_f), 15.0, 120.0))
            tb_f = float(np.clip(tb_f + dti * float(dtb_f), 15.0, 105.0))
            ts_r = float(np.clip(ts_r + dti * float(dts_r), 15.0, 120.0))
            tb_r = float(np.clip(tb_r + dti * float(dtb_r), 15.0, 105.0))
            t_cum_s += dti

        d_cum_km += lap_len_m / 1000.0
        e_cum_kwh += float(res.e_net_lap_kj) / 3600.0
        hist_d_km.append(round(d_cum_km, 4))
        hist_t_s.append(round(t_cum_s, 2))
        hist_ts_f.append(round(ts_f, 3))
        hist_tb_f.append(round(tb_f, 3))
        hist_ts_r.append(round(ts_r, 3))
        hist_tb_r.append(round(tb_r, 3))
        hist_pf.append(round(float(tire.thermo.hot_pressure_pa(tb_f, p_cold_f_pa) / 1000.0), 3))
        hist_pr.append(round(float(tire.thermo.hot_pressure_pa(tb_r, p_cold_r_pa) / 1000.0), 3))
        hist_mu_f.append(round(float(tire.thermo.grip_multiplier(ts_f, 1.0)), 4))
        hist_mu_r.append(round(float(tire.thermo.grip_multiplier(ts_r, 1.0)), 4))
        hist_ekwh.append(round(e_cum_kwh, 4))

        # Driver change pitstop cooldown at ~11 km (180 s static, v = 0)
        if lap == lap_switch:
            for _ in range(int(driver_change_pause_s / 5.0)):
                dts_f, dtb_f, _ = tire.thermo.derivatives(ts_f, tb_f, 600.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p_cold_pa=p_cold_f_pa)
                dts_r, dtb_r, _ = tire.thermo.derivatives(ts_r, tb_r, 700.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p_cold_pa=p_cold_r_pa)
                ts_f = float(np.clip(ts_f + 5.0 * float(dts_f), 15.0, 120.0))
                tb_f = float(np.clip(tb_f + 5.0 * float(dtb_f), 15.0, 105.0))
                ts_r = float(np.clip(ts_r + 5.0 * float(dts_r), 15.0, 120.0))
                tb_r = float(np.clip(tb_r + 5.0 * float(dtb_r), 15.0, 105.0))
                t_cum_s += 5.0
            hist_d_km.append(round(d_cum_km, 4))
            hist_t_s.append(round(t_cum_s, 2))
            hist_ts_f.append(round(ts_f, 3))
            hist_tb_f.append(round(tb_f, 3))
            hist_ts_r.append(round(ts_r, 3))
            hist_tb_r.append(round(tb_r, 3))
            hist_pf.append(round(float(tire.thermo.hot_pressure_pa(tb_f, p_cold_f_pa) / 1000.0), 3))
            hist_pr.append(round(float(tire.thermo.hot_pressure_pa(tb_r, p_cold_r_pa) / 1000.0), 3))
            hist_mu_f.append(round(float(tire.thermo.grip_multiplier(ts_f, 1.0)), 4))
            hist_mu_r.append(round(float(tire.thermo.grip_multiplier(ts_r, 1.0)), 4))
            hist_ekwh.append(round(e_cum_kwh, 4))

    scale_22km = 22.0 / d_cum_km
    return {
        "n_laps": int(n_laps),
        "lap_length_m": round(lap_len_m, 2),
        "total_distance_km": round(d_cum_km, 3),
        "t_22km_driving_s": round(lap_time_s * 22000.0 / lap_len_m, 2),
        "e_net_22km_kwh": round(e_cum_kwh * scale_22km, 4),
        "peak_ts_c": round(float(max(max(hist_ts_f), max(hist_ts_r))), 3),
        "peak_tb_c": round(float(max(max(hist_tb_f), max(hist_tb_r))), 3),
        "peak_p_hot_kpa": round(float(max(max(hist_pf), max(hist_pr))), 3),
        "end_ts_f_c": hist_ts_f[-1],
        "end_ts_r_c": hist_ts_r[-1],
        "end_tb_f_c": hist_tb_f[-1],
        "end_tb_r_c": hist_tb_r[-1],
        "end_p_hot_f_kpa": hist_pf[-1],
        "end_p_hot_r_kpa": hist_pr[-1],
        "trace": {
            "dist_km": hist_d_km,
            "t_s": hist_t_s,
            "ts_f_c": hist_ts_f,
            "tb_f_c": hist_tb_f,
            "ts_r_c": hist_ts_r,
            "tb_r_c": hist_tb_r,
            "p_hot_f_kpa": hist_pf,
            "p_hot_r_kpa": hist_pr,
            "mu_therm_f": hist_mu_f,
            "mu_therm_r": hist_mu_r,
            "e_cum_kwh": hist_ekwh,
        },
    }


def _pack_summary(
    res: OptimizationResult,
    ver_40: Dict[str, Any],
    endurance_22km: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    out = {
        "event": res.name,
        "grip_profile": res.grip_profile,
        "t_lap_s": res.t_lap_s,
        "ipopt_status": res.ipopt_status,
        "converged": res.converged,
        "wall_time_s": res.wall_time_s,
        "setup_opt": res.setup_opt,
        "min_rh_f_mm": res.min_rh_f_mm,
        "min_rh_r_mm": res.min_rh_r_mm,
        "min_clear_m": res.min_clear_m,
        "e_net_lap_kj": res.e_net_lap_kj,
        "e_regen_lap_kj": res.e_regen_lap_kj,
        "max_hv_kw": res.max_hv_kw,
        "max_regen_kw": res.max_regen_kw,
        "max_speed_kmh": res.max_speed_kmh,
        "peak_ay_g": res.peak_ay_g,
        "peak_ax_brake_g": res.peak_ax_brake_g,
        "mean_ts_f_c": res.mean_ts_f_c,
        "mean_ts_r_c": res.mean_ts_r_c,
        "mean_tb_f_c": res.mean_tb_f_c,
        "mean_tb_r_c": res.mean_tb_r_c,
        "mean_p_hot_f_kpa": res.mean_p_hot_f_kpa,
        "mean_p_hot_r_kpa": res.mean_p_hot_r_kpa,
        "max_ts_c": res.max_ts_c,
        "max_p_hot_kpa": res.max_p_hot_kpa,
        "design_sensitivities_dt_dq": res.design_sensitivities_dt_dq,
        "verify_40state_14dof": ver_40,
    }
    if endurance_22km is not None:
        out["endurance_22km"] = endurance_22km
    return out


def _skidpad_fsg_score(t_cur: float, t_best: float) -> float:
    """Official FSG Skidpad formula (75 pts max, t_max = 1.25 * t_best)."""
    t_max = 1.25 * t_best
    if t_cur >= t_max:
        return 3.5
    pts = 3.5 + 71.5 * (((t_max / t_cur) ** 2 - 1.0) / ((t_max / t_best) ** 2 - 1.0))
    return float(min(75.0, max(3.5, pts)))


def run_all_fsg_event_optimizations(
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run Baseline vs Joint Optimal Setup solves across Skidpad, Autocross, Endurance."""
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization")
    dst.mkdir(parents=True, exist_ok=True)

    # Track specs (Autocross length ~1055 m -> 20.85 laps in 22 km -> max 604 kJ/lap for 3.50 kWh)
    spec_skid = make_skidpad_spec(n_intervals=24, t_init_c=25.0)
    spec_auto = make_fsg_track_spec(name="autocross", n_intervals=64, t_init_c=38.0)
    n_laps_22km = 22000.0 / float(np.sum(spec_auto.ds))
    e_lap_cap_kj = (3.50 * 3600.0) / n_laps_22km
    spec_end = make_fsg_track_spec(
        name="endurance",
        n_intervals=48,
        t_init_c=42.0,
        e_lap_max_kj=e_lap_cap_kj,
        thermal_ss_target_f_c=None,
        thermal_ss_target_r_c=None,
    )

    all_regimes: Dict[str, Any] = {}
    traj_archive: Dict[str, np.ndarray] = {}

    for regime in ("FSG_RUBBERED", "COLD_TEST_OCT"):
        print(f"[events] === Solving regime {regime} ===", flush=True)
        opt = JointSetupTrajectoryOptimizer(grip_profile=regime, compound="R20")
        base_p = default_setup_dict()

        # 1. Skidpad (cold start 25 C, no heavy braking in verification)
        r_skid_b = opt.solve(spec_skid, free_setup_keys=[], initial_setup=base_p)
        r_skid_o = opt.solve(spec_skid, free_setup_keys=None, initial_setup=base_p, warm_start_result=r_skid_b)
        v_skid_b = verify_setup_on_40state_14dof(r_skid_b.setup_opt, grip_profile=regime, t_init_c=25.0, include_braking=False)
        v_skid_o = verify_setup_on_40state_14dof(r_skid_o.setup_opt, grip_profile=regime, t_init_c=25.0, include_braking=False)
        print(f"  [{regime} Skidpad]  Base={r_skid_b.t_lap_s:.4f}s ({r_skid_b.ipopt_status}) | Opt={r_skid_o.t_lap_s:.4f}s ({r_skid_o.ipopt_status})", flush=True)

        # 2. Autocross (~1.05 km, 105 km/h max, diffuser anti-stall >= 10 mm)
        r_auto_b = opt.solve(spec_auto, free_setup_keys=[], initial_setup=base_p)
        r_auto_o = opt.solve(spec_auto, free_setup_keys=None, initial_setup=base_p, warm_start_result=r_auto_b)
        v_auto_b = verify_setup_on_40state_14dof(r_auto_b.setup_opt, grip_profile=regime, t_init_c=38.0, include_braking=True)
        v_auto_o = verify_setup_on_40state_14dof(r_auto_o.setup_opt, grip_profile=regime, t_init_c=38.0, include_braking=True)
        print(f"  [{regime} Autocross] Base={r_auto_b.t_lap_s:.4f}s ({r_auto_b.ipopt_status}, rh={r_auto_b.min_rh_f_mm:.1f}mm) | Opt={r_auto_o.t_lap_s:.4f}s ({r_auto_o.ipopt_status}, rh={r_auto_o.min_rh_f_mm:.1f}mm)", flush=True)

        # 3. Endurance (22 km with 180 s driver change at 11 km, <= 3.50 kWh budget)
        r_end_b = opt.solve(spec_end, free_setup_keys=[], initial_setup=base_p, tol=1e-5, max_iter=700)
        r_end_o = opt.solve(spec_end, free_setup_keys=None, initial_setup=base_p, warm_start_result=r_end_b, tol=1e-5, max_iter=700)
        e22_b = simulate_22km_endurance_thermal_profile(r_end_b, t_init_c=26.0)
        e22_o = simulate_22km_endurance_thermal_profile(r_end_o, t_init_c=26.0)
        v_end_b = verify_setup_on_40state_14dof(r_end_b.setup_opt, grip_profile=regime, t_init_c=42.0, include_braking=True)
        v_end_o = verify_setup_on_40state_14dof(r_end_o.setup_opt, grip_profile=regime, t_init_c=42.0, include_braking=True)
        print(
            f"  [{regime} Endurance] Base={r_end_b.t_lap_s:.4f}s ({r_end_b.ipopt_status}, E22={e22_b['e_net_22km_kwh']:.3f}kWh) | "
            f"Opt={r_end_o.t_lap_s:.4f}s ({r_end_o.ipopt_status}, E22={e22_o['e_net_22km_kwh']:.3f}kWh, Pc={r_end_o.setup_opt['P_cold_f']:.1f}/{r_end_o.setup_opt['P_cold_r']:.1f}kPa)",
            flush=True,
        )

        # Official FSG Score Comparison (relative between Baseline Setup & Optimized Setup)
        len_m = float(np.sum(spec_auto.ds))
        proj_auto = [
            project_endurance_22km("Baseline Setup", len_m, r_auto_b.t_lap_s, r_auto_b.e_net_lap_kj, r_auto_b.e_regen_lap_kj),
            project_endurance_22km("Optimized Setup", len_m, r_auto_o.t_lap_s, r_auto_o.e_net_lap_kj, r_auto_o.e_regen_lap_kj),
        ]
        proj_end = [
            project_endurance_22km("Baseline Setup", len_m, r_end_b.t_lap_s, r_end_b.e_net_lap_kj, r_end_b.e_regen_lap_kj),
            project_endurance_22km("Optimized Setup", len_m, r_end_o.t_lap_s, r_end_o.e_net_lap_kj, r_end_o.e_regen_lap_kj),
        ]
        sc_auto = compute_fs_scores(proj_auto)
        sc_end = compute_fs_scores(proj_end)
        sk_best = min(r_skid_b.t_lap_s, r_skid_o.t_lap_s)
        pts_skid_b = _skidpad_fsg_score(r_skid_b.t_lap_s, sk_best)
        pts_skid_o = _skidpad_fsg_score(r_skid_o.t_lap_s, sk_best)

        fsg_cmp = {
            "skidpad": {
                "baseline_t_s": r_skid_b.t_lap_s,
                "optimized_t_s": r_skid_o.t_lap_s,
                "delta_t_s": round(r_skid_o.t_lap_s - r_skid_b.t_lap_s, 4),
                "baseline_pts": round(pts_skid_b, 2),
                "optimized_pts": round(pts_skid_o, 2),
                "delta_pts": round(pts_skid_o - pts_skid_b, 2),
            },
            "autocross": {
                "baseline_t_s": r_auto_b.t_lap_s,
                "optimized_t_s": r_auto_o.t_lap_s,
                "delta_t_s": round(r_auto_o.t_lap_s - r_auto_b.t_lap_s, 4),
                "baseline_pts": round(float(sc_auto[0]["pts_autocross_rel"]), 2),
                "optimized_pts": round(float(sc_auto[1]["pts_autocross_rel"]), 2),
                "delta_pts": round(float(sc_auto[1]["pts_autocross_rel"] - sc_auto[0]["pts_autocross_rel"]), 2),
            },
            "endurance_and_efficiency": {
                "baseline_lap_s": r_end_b.t_lap_s,
                "optimized_lap_s": r_end_o.t_lap_s,
                "baseline_22km_s": e22_b["t_22km_driving_s"],
                "optimized_22km_s": e22_o["t_22km_driving_s"],
                "delta_22km_s": round(e22_o["t_22km_driving_s"] - e22_b["t_22km_driving_s"], 2),
                "baseline_end_pts": round(float(sc_end[0]["pts_endurance_rel"]), 2),
                "optimized_end_pts": round(float(sc_end[1]["pts_endurance_rel"]), 2),
                "baseline_eff_pts": round(float(sc_end[0]["pts_efficiency_rel"]), 2),
                "optimized_eff_pts": round(float(sc_end[1]["pts_efficiency_rel"]), 2),
                "delta_end_plus_eff_pts": round(
                    float(
                        (sc_end[1]["pts_endurance_rel"] + sc_end[1]["pts_efficiency_rel"])
                        - (sc_end[0]["pts_endurance_rel"] + sc_end[0]["pts_efficiency_rel"])
                    ),
                    2,
                ),
            },
            "total_dynamic_gain_pts": round(
                float(
                    (pts_skid_o - pts_skid_b)
                    + (sc_auto[1]["pts_autocross_rel"] - sc_auto[0]["pts_autocross_rel"])
                    + (sc_end[1]["pts_endurance_rel"] - sc_end[0]["pts_endurance_rel"])
                    + (sc_end[1]["pts_efficiency_rel"] - sc_end[0]["pts_efficiency_rel"])
                ),
                2,
            ),
        }

        all_regimes[regime] = {
            "skidpad": {"baseline": _pack_summary(r_skid_b, v_skid_b), "optimized": _pack_summary(r_skid_o, v_skid_o)},
            "autocross": {"baseline": _pack_summary(r_auto_b, v_auto_b), "optimized": _pack_summary(r_auto_o, v_auto_o)},
            "endurance": {"baseline": _pack_summary(r_end_b, v_end_b, e22_b), "optimized": _pack_summary(r_end_o, v_end_o, e22_o)},
            "fsg_score_comparison": fsg_cmp,
        }

        # Store Autocross trajectory & 22km thermal traces for plotting
        for tag, ro in [("auto_base", r_auto_b), ("auto_opt", r_auto_o), ("end_base", r_end_b), ("end_opt", r_end_o)]:
            for k, arr in ro.trajectory.items():
                traj_archive[f"{regime}_{tag}_{k}"] = arr

    (dst / "event_optimization_results.json").write_text(json.dumps(all_regimes, indent=2), encoding="utf-8")
    np.savez_compressed(dst / "trajectories.npz", **traj_archive)
    print(f"[events] Saved event_optimization_results.json & trajectories.npz to {dst}", flush=True)
    return all_regimes


if __name__ == "__main__":
    run_all_fsg_event_optimizations()

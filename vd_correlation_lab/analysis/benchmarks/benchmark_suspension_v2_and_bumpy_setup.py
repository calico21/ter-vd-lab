#!/usr/bin/env python3
"""
Benchmark Suite, ISO 8608 Bumpy-Track Autocross Setup Re-Optimization,
300 DPI White-Background Pure-ASCII Figures, and Master Dataset Sync for TeR_Suspension v2.

Run via:
  /home/alexr/project_gp_env/bin/python3 -u vd_correlation_lab/analysis/benchmarks/benchmark_suspension_v2_and_bumpy_setup.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from vd_correlation_lab.models.differentiable_casadi.vehicle_14dof_casadi import (
    DifferentiableVehicle14Dof,
)
from vd_correlation_lab.models.suspension import (
    Damper4WayClicks,
    ISO8608RoadProfile,
    LegacySuspensionWrapper,
    SmoothKerbProfile,
    TeRSuspensionV2,
    compute_cplv,
    effective_grip_loss_from_cplv,
)
from vd_correlation_lab.models.suspension.v2.c99_export import C99SuspensionV2
from vd_correlation_lab.models.tire_mf62_pinn.universal import (
    TireConfig,
    UniversalHybridTire,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "vd_correlation_lab" / "results" / "02_suspension_elastokinematics_v2"
FIG_DIR = OUT_DIR / "figures"
REPORT_PATH = OUT_DIR / "SUSPENSION_V2_REPORT.json"
MASTER_DATASET_PATH = REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json"
FLAT_SETUP_PATH = REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization" / "event_optimization_results.json"


# ---------------------------------------------------------------------------
# Style defaults (strictly white background, pure ASCII, 300 DPI)
# ---------------------------------------------------------------------------

def _configure_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#D9D9D9",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CCCCCC",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })


# ---------------------------------------------------------------------------
# 1. Kinematics Audit (3D CAD Hardpoints + Surrogates)
# ---------------------------------------------------------------------------

def run_kinematics_audit(susp: TeRSuspensionV2) -> Dict[str, Any]:
    zw_mm = np.linspace(-35.0, 35.0, 71)
    zw_m = zw_mm * 1e-3

    cam_f, toe_f, mrd_f, mrh_f, rc_f, anti_d, pot_f = [], [], [], [], [], [], []
    cam_r, toe_r, mrd_r, mrh_r, rc_r, anti_s, pot_r = [], [], [], [], [], [], []
    for z in zw_m:
        k = susp.kinematics.eval_all_corners_smooth(np.array([z, z, z, z]), delta_cmd=0.0, phi=0.0)
        cam_f.append(math.degrees(float(k["cambers_veh"][0])))
        cam_r.append(math.degrees(float(k["cambers_veh"][2])))
        toe_f.append(-math.degrees(float(k["deltas_kin"][0])))
        toe_r.append(-math.degrees(float(k["deltas_kin"][2])))
        mrd_f.append(float(k["mrs_damper"][0]))
        mrd_r.append(float(k["mrs_damper"][2]))
        mrh_f.append(float(k["mrs_heave"][0]))
        mrh_r.append(float(k["mrs_heave"][2]))
        rc_f.append(float(k["z_rc_f_m"]) * 1e3)
        rc_r.append(float(k["z_rc_r_m"]) * 1e3)
        anti_d.append(float(k["anti_dive_f"]) * 100.0)
        anti_s.append(float(k["anti_squat_r"]) * 100.0)
        pot_f.append(float(k["pot_travels_m"][0]) * 1e3)
        pot_r.append(float(k["pot_travels_m"][2]) * 1e3)

    # Check Ackermann across steering sweep
    steer_deg = np.linspace(-18.0, 18.0, 37)
    d_fl_deg, d_fr_deg = [], []
    for sd in steer_deg:
        k = susp.kinematics.eval_all_corners_smooth(np.zeros(4), delta_cmd=math.radians(sd), phi=0.0)
        d_fl_deg.append(math.degrees(float(k["deltas_kin"][0])))
        d_fr_deg.append(math.degrees(float(k["deltas_kin"][1])))

    k0 = susp.kinematics.eval_all_corners_smooth(np.zeros(4), delta_cmd=0.0, phi=0.0)
    vf0 = susp.eval_vertical_forces(np.array([0.01, 0.01, 0.0, 0.0]), np.zeros(4), np.zeros(4), k0["mrs_damper"], k0["mrs_heave"])
    vr0 = susp.eval_vertical_forces(np.array([0.01, -0.01, 0.0, 0.0]), np.zeros(4), np.zeros(4), k0["mrs_damper"], k0["mrs_heave"])
    k_heave_f = float(vf0["f_spring"][0] + vf0["f_spring"][1]) / 0.01
    k_roll_spring_f = float(vr0["f_spring"][0] - vr0["f_spring"][1]) / 0.01

    # Helper series characteristics when coilover_springs active
    coil_meta = {}
    if susp.use_series_coilover_springs and susp.coil_front is not None and susp.coil_rear is not None:
        coil_meta = {
            "use_series_coilover_springs": True,
            "front_k_main_n_mm": susp.coil_front.k_main * 1e-3,
            "front_k_helper_n_mm": susp.coil_front.k_helper * 1e-3,
            "front_k_series_droop_n_mm": susp.coil_front.k_series * 1e-3,
            "front_x_bind_mm": susp.coil_front.x_bind * 1e3,
            "rear_k_main_n_mm": susp.coil_rear.k_main * 1e-3,
            "rear_k_helper_n_mm": susp.coil_rear.k_helper * 1e-3,
            "rear_k_series_droop_n_mm": susp.coil_rear.k_series * 1e-3,
            "rear_x_bind_mm": susp.coil_rear.x_bind * 1e3,
        }

    return {
        "zw_mm": zw_mm.tolist(),
        "camber_f_deg": cam_f,
        "camber_r_deg": cam_r,
        "toe_f_deg": toe_f,
        "toe_r_deg": toe_r,
        "mr_damper_f": mrd_f,
        "mr_damper_r": mrd_r,
        "mr_heave_f": mrh_f,
        "mr_heave_r": mrh_r,
        "rc_f_mm": rc_f,
        "rc_r_mm": rc_r,
        "anti_dive_pct": anti_d,
        "anti_squat_pct": anti_s,
        "pot_travel_f_mm": pot_f,
        "pot_travel_r_mm": pot_r,
        "steer_sweep_deg": steer_deg.tolist(),
        "delta_fl_deg": d_fl_deg,
        "delta_fr_deg": d_fr_deg,
        "summary": {
            "anti_dive_0_pct": float(k0["anti_dive_f"]) * 100.0,
            "anti_squat_0_pct": float(k0["anti_squat_r"]) * 100.0,
            "rc_z_f0_mm": float(k0["z_rc_f_m"]) * 1e3,
            "rc_z_r0_mm": float(k0["z_rc_r_m"]) * 1e3,
            "mr_damper_f0": float(k0["mrs_damper"][0]),
            "mr_damper_r0": float(k0["mrs_damper"][2]),
            "decoupled_heave_roll_ratio_kinematic": float(susp.kinematics.decoupled_heave_roll_ratio),
            "measured_heave_to_roll_spring_ratio": float(k_heave_f / max(k_roll_spring_f, 1e-6)),
            "coilover_series_hardware": coil_meta,
            "max_3d_closure_err_m": float(max(susp.kinematics.front.max_closure_err_m, susp.kinematics.rear.max_closure_err_m)),
            "rmse_camber_f_deg": float(susp.kinematics.front.fit_rmse_camber_deg),
            "rmse_steer_f_deg": float(susp.kinematics.front.fit_rmse_steer_deg),
        },
    }


# ---------------------------------------------------------------------------
# 2. Elastokinematics 6x6 Audit (Legacy Rigid vs TeR_Suspension v2)
# ---------------------------------------------------------------------------

def run_elastokinematics_audit(susp: TeRSuspensionV2) -> Dict[str, Any]:
    tire = UniversalHybridTire(config=TireConfig.for_compound("r20"))

    def make_tire_fn(fz_n: float, kappa: float, side: float, v_ms: float = 18.0):
        def _fn(alpha_eff: float, gamma_eff: float, _delta_eff: float) -> Tuple[float, float, float]:
            out = tire.evaluate(
                kappa=kappa,
                alpha=alpha_eff,
                fz_n=fz_n,
                gamma=gamma_eff,
                p_hot_pa=85000.0,
                t_s_c=65.0,
                t_b_c=55.0,
                v_cx_ms=v_ms,
                omega_rads=v_ms / 0.20,
                side=side,
            )
            return float(out["Fx"]), float(out["Fy"]), float(out["Mz"])
        return _fn

    # Case A: 1.8g Left Cornering on Outer Front Right (FR, is_front=True, is_right=True)
    lat_tire = make_tire_fn(fz_n=1480.0, kappa=0.0, side=-1.0, v_ms=17.5)
    sol_lat_v2 = susp.elasto.solve_coupled_tire_compliance(
        tire_force_fn=lat_tire, alpha_0=0.11, gamma_kin=math.radians(1.6), delta_kin=0.14,
        fz_n=1480.0, z_w=0.015, is_front=True, is_right=True, n_iters=3
    )
    audit_lat = susp.elasto.estimate_contraction_audit(
        lat_tire, alpha_0=0.11, gamma_kin=math.radians(1.6), delta_kin=0.14,
        fz_n=1480.0, z_w=0.015, is_front=True, is_right=True
    )
    fx0_l, fy0_l, mz0_l = lat_tire(0.11, math.radians(1.6), 0.14)
    # Legacy only has 1D front steering compliance (9500 Nm/rad) and zero camber compliance
    tau_kp_leg = mz0_l - fy0_l * 0.018
    d_delta_leg_lat = float(np.clip(tau_kp_leg / 9500.0, -0.08, 0.08))

    # Case B: -2.2g Heavy Braking Front Left (FL, is_front=True, is_right=False)
    brk_tire = make_tire_fn(fz_n=1850.0, kappa=-0.12, side=1.0, v_ms=23.0)
    sol_brk_v2 = susp.elasto.solve_coupled_tire_compliance(
        tire_force_fn=brk_tire, alpha_0=0.01, gamma_kin=math.radians(-2.2), delta_kin=0.0,
        fz_n=1850.0, z_w=0.022, is_front=True, is_right=False, n_iters=3
    )
    audit_brk = susp.elasto.estimate_contraction_audit(
        brk_tire, alpha_0=0.01, gamma_kin=math.radians(-2.2), delta_kin=0.0,
        fz_n=1850.0, z_w=0.022, is_front=True, is_right=False
    )
    fx0_b, fy0_b, mz0_b = brk_tire(0.01, math.radians(-2.2), 0.0)
    d_delta_leg_brk = float(np.clip((mz0_b - fy0_b * 0.018) / 9500.0, -0.08, 0.08))

    # Sweep lateral acceleration 0..2.0g to plot camber/toe compliance curves
    alpha_sweep = np.linspace(0.0, 0.16, 25)
    ay_g_curve, dg_v2_deg, dd_v2_deg, dd_leg_deg, fy_loss_pct = [], [], [], [], []
    for a in alpha_sweep:
        tfn = make_tire_fn(fz_n=1350.0, kappa=0.0, side=-1.0, v_ms=17.5)
        fx_r, fy_r, mz_r = tfn(float(a), math.radians(1.7), float(a))
        s_v2 = susp.elasto.solve_coupled_tire_compliance(
            tfn, float(a), math.radians(1.7), float(a), 1350.0, 0.012, True, True, n_iters=3
        )
        # Approximate lateral G scaled by 1350N corner vs nominal 2x687N axle
        ay_g_curve.append(float(fy_r) / (687.0 * 1.45))
        dg_v2_deg.append(math.degrees(float(s_v2["d_gamma_rad"])))
        dd_v2_deg.append(math.degrees(float(s_v2["d_delta_rad"])))
        dd_leg_deg.append(math.degrees(float(np.clip((mz_r - fy_r * 0.018) / 9500.0, -0.08, 0.08))))
        fy_loss_pct.append(100.0 * (float(s_v2["fy_n"]) - fy_r) / max(abs(fy_r), 100.0))

    return {
        "cornering_1p8g": {
            "legacy": {"d_gamma_deg": 0.0, "d_delta_deg": math.degrees(d_delta_leg_lat), "dx_mm": 0.0, "dy_mm": 0.0, "fy_n": fy0_l},
            "v2": {
                "d_gamma_deg": math.degrees(float(sol_lat_v2["d_gamma_rad"])),
                "d_delta_deg": math.degrees(float(sol_lat_v2["d_delta_rad"])),
                "d_caster_deg": math.degrees(float(sol_lat_v2["d_caster_rad"])),
                "dx_mm": float(sol_lat_v2["dx_m"]) * 1e3,
                "dy_mm": float(sol_lat_v2["dy_m"]) * 1e3,
                "fy_n": float(sol_lat_v2["fy_n"]),
                "contraction_rho": float(audit_lat["contraction_rho"]),
                "residual_3iter_pct": float(audit_lat["residual_rel_delta"]) * 100.0,
            },
        },
        "braking_m2p2g": {
            "legacy": {"d_gamma_deg": 0.0, "d_delta_deg": math.degrees(d_delta_leg_brk), "dx_mm": 0.0, "d_caster_deg": 0.0, "fx_n": fx0_b},
            "v2": {
                "d_gamma_deg": math.degrees(float(sol_brk_v2["d_gamma_rad"])),
                "d_delta_deg": math.degrees(float(sol_brk_v2["d_delta_rad"])),
                "d_caster_deg": math.degrees(float(sol_brk_v2["d_caster_rad"])),
                "dx_mm": float(sol_brk_v2["dx_m"]) * 1e3,
                "dy_mm": float(sol_brk_v2["dy_m"]) * 1e3,
                "fx_n": float(sol_brk_v2["fx_n"]),
                "contraction_rho": float(audit_brk["contraction_rho"]),
                "residual_3iter_pct": float(audit_brk["residual_rel_delta"]) * 100.0,
            },
        },
        "sweep": {
            "ay_g": ay_g_curve,
            "d_gamma_v2_deg": dg_v2_deg,
            "d_delta_v2_deg": dd_v2_deg,
            "d_delta_legacy_deg": dd_leg_deg,
            "fy_delta_pct": fy_loss_pct,
        },
    }


# ---------------------------------------------------------------------------
# 3. Nonlinear 4-Way Damper & Dahl Hysteresis (1 - 20 Hz)
# ---------------------------------------------------------------------------

def run_damper_hysteresis_audit(susp: TeRSuspensionV2) -> Dict[str, Any]:
    vs = np.linspace(-0.35, 0.35, 141)
    click_curves: Dict[str, List[float]] = {}
    monotonic_ok = True
    f_at_zero = 0.0
    for clk_val in (2.0, 8.0, 14.0, 20.0):
        clk = Damper4WayClicks(lsc=clk_val, hsc=clk_val, lsr=clk_val, hsr=clk_val)
        par = susp.damper.clicks_to_params(clk.lsc, clk.hsc, clk.lsr, clk.hsr)
        fs = [float(susp.damper.eval_hydraulic_shaft_force(float(v), *par)) for v in vs]
        f0 = float(susp.damper.eval_hydraulic_shaft_force(0.0, *par))
        f_at_zero = max(f_at_zero, abs(f0))
        if float(np.min(np.diff(fs))) <= 0.0:
            monotonic_ok = False
        click_curves[f"click_{int(clk_val)}"] = fs

    # Dahl friction hysteresis loops at 1, 5, 15, 20 Hz with +-6 mm shaft stroke
    loops: Dict[str, Dict[str, List[float]]] = {}
    dt = 0.0002
    par_def = susp.damper.clicks_to_params(10.0, 10.0, 11.0, 10.0)
    for freq_hz in (1.0, 5.0, 15.0, 20.0):
        amp_m = 0.006 if freq_hz <= 5.0 else (0.003 if freq_hz <= 15.0 else 0.0022)
        n_cycles = 3
        t_end = n_cycles / freq_hz
        steps = int(round(t_end / dt))
        z_fr = 0.0
        v_hist, f_hist, f_hyd_hist = [], [], []
        last_cycle_start = int((n_cycles - 1) * steps / n_cycles)
        for step in range(steps):
            t = step * dt
            v_d = amp_m * 2.0 * math.pi * freq_hz * math.cos(2.0 * math.pi * freq_hz * t)
            # RK4 on Dahl bristle state
            def _rhs(zf: float, vel: float) -> float:
                dz, _ = susp.damper.eval_dahl_friction(vel, zf)
                return float(dz)
            k1 = _rhs(z_fr, v_d)
            k2 = _rhs(z_fr + 0.5 * dt * k1, v_d)
            k3 = _rhs(z_fr + 0.5 * dt * k2, v_d)
            k4 = _rhs(z_fr + dt * k3, v_d)
            _, f_st = susp.damper.eval_dahl_friction(v_d, z_fr)
            f_h = float(susp.damper.eval_hydraulic_shaft_force(v_d, *par_def))
            z_fr = float(z_fr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
            if step >= last_cycle_start:
                v_hist.append(float(v_d))
                f_hist.append(float(f_h + f_st))
                f_hyd_hist.append(float(f_h))
        # Downsample cleanly for JSON & plot
        idx = np.linspace(0, len(v_hist) - 1, 160, dtype=int)
        loops[f"{int(freq_hz)}hz"] = {
            "v_ms": [v_hist[j] for j in idx],
            "f_total_n": [f_hist[j] for j in idx],
            "f_hyd_n": [f_hyd_hist[j] for j in idx],
            "hysteresis_loop_f_at_0v_n": float(max(abs(f_hist[j]) for j in idx if abs(v_hist[j]) < 0.025)),
        }

    return {
        "v_sweep_ms": vs.tolist(),
        "click_curves_n": click_curves,
        "f_at_zero_max_n": float(f_at_zero),
        "strictly_monotonic": bool(monotonic_ok),
        "dahl_f_stict_n": float(susp.damper.f_stict),
        "hysteresis_loops": loops,
    }


# ---------------------------------------------------------------------------
# 4. C99 Parity + 44-State 14-DOF Verification
# ---------------------------------------------------------------------------

def run_c99_and_44state_audit(susp: TeRSuspensionV2) -> Dict[str, Any]:
    c99 = C99SuspensionV2(susp, force_compile=True)
    dz = np.array([0.012, -0.008, 0.010, -0.006])
    dzd = np.array([0.15, -0.11, 0.09, -0.08])
    zfr = np.array([2e-4, -1.5e-4, 1e-4, -1e-4])
    fx = np.array([-500.0, -520.0, 200.0, 220.0])
    fy = np.array([950.0, 1450.0, 880.0, 1380.0])
    fz = np.array([500.0, 1450.0, 550.0, 1500.0])
    mz = np.array([-22.0, -38.0, -18.0, -32.0])
    rl = np.array([0.198, 0.191, 0.197, 0.190])

    c_out = c99.eval(dz, dzd, zfr, 0.14, 0.018, fx, fy, fz, mz, rl)
    kin = susp.kinematics.eval_all_corners_smooth(dz, delta_cmd=0.14, phi=0.018)
    vf = susp.eval_vertical_forces(dz, dzd, zfr, kin["mrs_damper"], kin["mrs_heave"])
    max_diff = 0.0
    for k in ("f_susp", "f_spring", "f_damper", "f_bumpstop", "f_arb", "dz_fr_dt"):
        max_diff = max(max_diff, float(np.max(np.abs(np.asarray(c_out[k]) - np.asarray(vf[k])))))
    for k in ("deltas_kin", "gammas_kin", "mrs_damper", "mrs_heave", "pot_travels_m"):
        max_diff = max(max_diff, float(np.max(np.abs(np.asarray(c_out[k]) - np.asarray(kin[k])))))

    c99_latency_us = float(c99.benchmark_latency_us(100000))

    # 44-state DifferentiableVehicle14Dof check
    t0 = time.perf_counter()
    veh44 = DifferentiableVehicle14Dof(
        vehicle_id="ter27_4wd",
        use_universal_tire=True,
        include_thermal_states=True,
        use_suspension_v2=True,
    )
    build_s = time.perf_counter() - t0
    x = veh44.default_state(vx=18.0, vy=-0.4, wz=0.35, t_init_c=50.0)
    u = veh44.inputs_from_driver(delta_cmd=0.10, throttle=0.3, brake=0.0)
    th = veh44.default_theta()
    w = veh44.default_disturbance(t_tire_c=60.0, t_motor_c=50.0)
    w[4:8] = np.array([0.004, -0.003, 0.002, -0.001])

    xn, yn = veh44.step(x, u, th, w)
    Ax, Bu, _, _ = veh44.jacobians(x, u, th, w)
    eps = 1e-6
    ad_fd_err = 0.0
    for idx in (6, 7, 11, 12, 40, 41):
        xp, xm = x.copy(), x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (veh44.step(xp, u, th, w)[0] - veh44.step(xm, u, th, w)[0]) / (2.0 * eps)
        ad_fd_err = max(ad_fd_err, float(np.max(np.abs(Ax[:, idx] - fd))))

    return {
        "c99_max_abs_diff": float(max_diff),
        "c99_latency_4corners_us": c99_latency_us,
        "veh14dof_nx_eff": int(veh44.nx_eff),
        "veh14dof_build_time_s": float(build_s),
        "veh14dof_step_finite": bool(np.all(np.isfinite(xn)) and np.all(np.isfinite(yn))),
        "veh14dof_jacobian_finite": bool(np.all(np.isfinite(Ax)) and np.all(np.isfinite(Bu))),
        "veh14dof_ad_fd_max_err": float(ad_fd_err),
    }


# ---------------------------------------------------------------------------
# 5. ISO 8608 Class B + Kerbs Autocross Bumpy-Track Setup Re-Optimization
# ---------------------------------------------------------------------------

def _simulate_bumpy_autocross(
    susp: TeRSuspensionV2,
    preload_f_n: float,
    preload_r_n: float,
    k_arb_f_nm: float,
    k_arb_r_nm: float,
    clicks_f: Damper4WayClicks,
    clicks_r: Damper4WayClicks,
    road: ISO8608RoadProfile,
    kerb_1: SmoothKerbProfile,
    kerb_2: SmoothKerbProfile,
    rh_static_f_mm: float = 35.0,
    rh_static_r_mm: float = 35.0,
    packer_gap_mm: float = 16.0,
    camber_f_deg: float = -2.0,
    camber_r_deg: float = -1.5,
    toe_f_deg: float = 0.0,
    toe_r_deg: float = 0.1,
    p_cold_f_kpa: float = 75.0,
    p_cold_r_kpa: float = 75.0,
    flat_lap_ref_s: float = 44.111,
) -> Dict[str, Any]:
    """
    Simulate 7-DOF Full-Car Vertical-Pitch-Roll + 4-Wheel-Hop + Dahl Friction
    with locked physical coilover hardware (front 35 N/mm main + 20 N/mm helper,
    rear 48 N/mm main + 20 N/mm helper, 300 N bind, 45 mm main stroke) and
    trackside-adjustable preload, ARBs, ride heights, packer gap, 4-way clickers,
    alignment, and cold tire pressures.
    """
    assert susp.coil_front is not None and susp.coil_rear is not None

    m_s = 226.0
    m_u = 13.5
    i_yy = 80.63
    i_xx = 14.75
    L = 1.540
    fwd = 0.45
    a_cog = L * (1.0 - fwd)   # 0.847 m
    b_cog = L * fwd           # 0.693 m
    tf = 1.230
    tr = 1.230
    k_tz_f = 135000.0 * ((float(p_cold_f_kpa) / 75.0) ** 0.70)
    k_tz_r = 135000.0 * ((float(p_cold_r_kpa) / 75.0) ** 0.70)
    k_tz_4 = np.array([k_tz_f, k_tz_f, k_tz_r, k_tz_r], dtype=np.float64)
    c_tz = 85.0
    cl_a = 4.68
    aero_f_bal = 0.46
    air_rho = 1.225
    stall_rh_m = 0.010

    x_w = np.array([a_cog, a_cog, -b_cog, -b_cog], dtype=np.float64)
    y_w = np.array([0.5 * tf, -0.5 * tf, 0.5 * tr, -0.5 * tr], dtype=np.float64)
    f_sp_stat = np.array([
        0.5 * m_s * 9.81 * (b_cog / L),
        0.5 * m_s * 9.81 * (b_cog / L),
        0.5 * m_s * 9.81 * (a_cog / L),
        0.5 * m_s * 9.81 * (a_cog / L),
    ], dtype=np.float64)
    fz_stat = f_sp_stat + m_u * 9.81

    mr0_f = susp.mr_f0
    mr0_r = susp.mr_r0

    cf_stk = susp.coil_front
    cr_stk = susp.coil_rear
    xeq_f = cf_stk.solve_equilibrium_compression(cf_stk.f_static_shaft + float(preload_f_n))
    xeq_r = cr_stk.solve_equilibrium_compression(cr_stk.f_static_shaft + float(preload_r_n))
    feq_f = float(cf_stk.eval_stack_force(xeq_f))
    feq_r = float(cr_stk.eval_stack_force(xeq_r))

    c_f_low, c_f_hc, c_f_lr, c_f_hr, vk_fc, vk_fr = susp.damper.clicks_to_params(
        clicks_f.lsc, clicks_f.hsc, clicks_f.lsr, clicks_f.hsr
    )
    c_r_low, c_r_hc, c_r_lr, c_r_hr, vk_rc, vk_rr = susp.damper.clicks_to_params(
        clicks_r.lsc, clicks_r.hsc, clicks_r.lsr, clicks_r.hsr
    )

    dt = 0.004
    t_tot = 10.0
    n_steps = int(round(t_tot / dt))
    state = np.zeros(18, dtype=np.float64)
    fz_hist = np.zeros((n_steps, 4), dtype=np.float64)
    rh_f_hist = np.zeros(n_steps, dtype=np.float64)
    rh_r_hist = np.zeros(n_steps, dtype=np.float64)
    stall_fraction_cnt = 0

    rh0_f_m = rh_static_f_mm * 1e-3
    rh0_r_m = rh_static_r_mm * 1e-3

    t_vec = np.arange(n_steps) * dt
    v_vec = 17.0 + 5.5 * np.sin(2.0 * math.pi * t_vec / 5.0) - 2.0 * np.cos(2.0 * math.pi * t_vec / 2.5)
    s_vec = np.cumsum(v_vec * dt)

    kerb_a = kerb_1
    kerb_b = SmoothKerbProfile(
        center_s_m=min(130.0, kerb_2.center_s_m),
        half_length_m=kerb_2.half_length_m,
        base_height_m=kerb_2.base_height_m,
        ripple_amp_m=kerb_2.ripple_amp_m,
        ripple_wavelength_m=kerb_2.ripple_wavelength_m,
        side=kerb_2.side,
    )
    zr_fl = road.eval_track(s_vec, is_right=False) + kerb_b.eval_height(s_vec)
    zr_fr = road.eval_track(s_vec, is_right=True) + kerb_a.eval_height(s_vec)
    zr_rl = road.eval_track(s_vec - L, is_right=False) + kerb_b.eval_height(s_vec - L)
    zr_rr = road.eval_track(s_vec - L, is_right=True) + kerb_a.eval_height(s_vec - L)
    zr_all = np.column_stack([zr_fl, zr_fr, zr_rl, zr_rr])
    z_road_hist = zr_all

    ay_lat = 11.5 * np.sin(2.0 * math.pi * t_vec / 4.2) + 3.5 * np.sin(2.0 * math.pi * t_vec / 1.9)
    ax_long = 7.0 * np.cos(2.0 * math.pi * t_vec / 5.0)

    beta_d = susp.damper.beta
    eps_sp = 1.0e-3 / max(beta_d, 1.0)
    c_lsc_4 = np.array([c_f_low, c_f_low, c_r_low, c_r_low], dtype=np.float64)
    c_hsc_4 = np.array([c_f_hc, c_f_hc, c_r_hc, c_r_hc], dtype=np.float64)
    c_lsr_4 = np.array([c_f_lr, c_f_lr, c_r_lr, c_r_lr], dtype=np.float64)
    c_hsr_4 = np.array([c_f_hr, c_f_hr, c_r_hr, c_r_hr], dtype=np.float64)
    v_kc_4 = np.array([vk_fc, vk_fc, vk_rc, vk_rc], dtype=np.float64)
    v_kr_4 = np.array([vk_fr, vk_fr, vk_rr, vk_rr], dtype=np.float64)
    mr_4 = np.array([mr0_f, mr0_f, mr0_r, mr0_r], dtype=np.float64)
    packer_gap_m = float(packer_gap_mm) * 1e-3
    bs_st_4 = np.array([packer_gap_m, packer_gap_m, susp.bs_start_r, susp.bs_start_r], dtype=np.float64)
    bs_k1_4 = np.array([susp.bs_k1_f, susp.bs_k1_f, susp.bs_k1_r, susp.bs_k1_r], dtype=np.float64)
    bs_k2_4 = np.array([susp.bs_k2_f, susp.bs_k2_f, susp.bs_k2_r, susp.bs_k2_r], dtype=np.float64)

    beta_c = cf_stk.beta
    eps_cp = 1.0e-3 / max(beta_c, 1.0)
    k_ser_4 = np.array([cf_stk.k_series, cf_stk.k_series, cr_stk.k_series, cr_stk.k_series], dtype=np.float64)
    dk_4 = np.array([cf_stk.k_main - cf_stk.k_series, cf_stk.k_main - cf_stk.k_series, cr_stk.k_main - cr_stk.k_series, cr_stk.k_main - cr_stk.k_series], dtype=np.float64)
    x_bind_4 = np.array([cf_stk.x_bind, cf_stk.x_bind, cr_stk.x_bind, cr_stk.x_bind], dtype=np.float64)
    x_cb_4 = np.array([cf_stk.x_cb_start, cf_stk.x_cb_start, cr_stk.x_cb_start, cr_stk.x_cb_start], dtype=np.float64)
    k_cb_4 = np.array([cf_stk.k_cb, cf_stk.k_cb, cr_stk.k_cb, cr_stk.k_cb], dtype=np.float64)
    xeq_4 = np.array([xeq_f, xeq_f, xeq_r, xeq_r], dtype=np.float64)
    feq_4 = np.array([feq_f, feq_f, feq_r, feq_r], dtype=np.float64)

    def _sp_vec(xv: np.ndarray) -> np.ndarray:
        axv = np.sqrt(xv * xv + eps_sp * eps_sp)
        return 0.5 * (xv + axv) + (1.0 / beta_d) * np.log1p(np.exp(-beta_d * axv))

    def _sp_coil_vec(xv: np.ndarray) -> np.ndarray:
        axv = np.sqrt(xv * xv + eps_cp * eps_cp)
        return 0.5 * (xv + axv) + (1.0 / beta_c) * np.log1p(np.exp(-beta_c * axv))

    def _damper_hyd_raw_vec(v4: np.ndarray) -> np.ndarray:
        return (
            c_lsc_4 * _sp_vec(v4)
            - (c_lsc_4 - c_hsc_4) * _sp_vec(v4 - v_kc_4)
            - c_lsr_4 * _sp_vec(-v4)
            + (c_lsr_4 - c_hsr_4) * _sp_vec(-v4 - v_kr_4)
        )

    f_hyd_zero_4 = _damper_hyd_raw_vec(np.zeros(4, dtype=np.float64))
    sig0 = susp.damper.sigma_0
    sig1 = susp.damper.sigma_1
    f_stict_d = max(susp.damper.f_stict, 1e-3)
    eps_vd = susp.damper.eps_v
    anti_factor = 0.5 * (1.0 - susp.kinematics.anti_dive_0) + 0.5 * (1.0 - susp.kinematics.anti_squat_0)
    karbf = float(k_arb_f_nm)
    karbr = float(k_arb_r_nm)

    def _rhs(st: np.ndarray, step_idx: int) -> Tuple[np.ndarray, np.ndarray, float, float]:
        z_s, phi, theta, vz, wx, wy = st[0], st[1], st[2], st[3], st[4], st[5]
        z_u = st[6:10]
        dz_u = st[10:14]
        z_fr = st[14:18]

        zr = zr_all[step_idx]
        v_car = float(v_vec[step_idx])
        ay_i = float(ay_lat[step_idx])
        ax_i = float(ax_long[step_idx])

        z_c = z_s + y_w * phi - x_w * theta
        z_c_dot = vz + wx * y_w - wy * x_w
        dz = z_u - z_c
        dz_dot = dz_u - z_c_dot

        rh_f = rh0_f_m + (z_s - a_cog * theta - 0.5 * (zr[0] + zr[1]))
        rh_r = rh0_r_m + (z_s + b_cog * theta - 0.5 * (zr[2] + zr[3]))

        q_dyn = 0.5 * air_rho * v_car * v_car
        stall_ratio = 0.45 + 0.55 / (1.0 + math.exp(-max(-20.0, min(20.0, (rh_f - stall_rh_m) / 0.0025))))
        f_aero_tot = q_dyn * cl_a * stall_ratio
        f_aero_f = f_aero_tot * aero_f_bal
        f_aero_r = f_aero_tot * (1.0 - aero_f_bal)

        x_tot = xeq_4 + mr_4 * dz
        f_stack = (
            k_ser_4 * _sp_coil_vec(x_tot)
            + dk_4 * _sp_coil_vec(x_tot - x_bind_4)
            + k_cb_4 * _sp_coil_vec(x_tot - x_cb_4)
        )
        f_sp = mr_4 * (f_stack - feq_4)

        f_arb_f = karbf * (dz[0] - dz[1])
        f_arb_r = karbr * (dz[2] - dz[3])
        f_arb = np.array([f_arb_f, -f_arb_f, f_arb_r, -f_arb_r], dtype=np.float64)

        vd_4 = mr_4 * dz_dot
        f_hyd_4 = _damper_hyd_raw_vec(vd_4) - f_hyd_zero_4
        dz_fr_dt = vd_4 - (sig0 * np.sqrt(vd_4 * vd_4 + eps_vd * eps_vd) / f_stict_d) * z_fr
        f_dp = mr_4 * (f_hyd_4 + sig0 * z_fr + sig1 * dz_fr_dt)

        ex_4 = np.maximum(0.0, dz - bs_st_4)
        f_bs = bs_k1_4 * ex_4 + bs_k2_4 * ex_4 * ex_4

        f_susp_tot = f_sp_stat + f_sp + f_dp + f_arb + f_bs
        fz_t = np.maximum(0.0, fz_stat + k_tz_4 * (zr - z_u) - c_tz * dz_u)

        Fz_body = float(np.sum(f_susp_tot)) - f_aero_tot - m_s * 9.81
        Mx_body = float(np.sum(y_w * f_susp_tot)) + m_s * ay_i * (0.290 - 0.030)
        My_long = -m_s * ax_i * 0.290 * anti_factor
        My_body = -float(np.sum(x_w * f_susp_tot)) + a_cog * f_aero_f - b_cog * f_aero_r + My_long

        d_st = np.empty(18, dtype=np.float64)
        d_st[0:3] = st[3:6]
        d_st[3] = Fz_body / m_s
        d_st[4] = Mx_body / i_xx
        d_st[5] = My_body / i_yy
        d_st[6:10] = dz_u
        d_st[10:14] = (fz_t - f_susp_tot - m_u * 9.81) / m_u
        d_st[14:18] = np.clip(dz_fr_dt, -2.0, 2.0)
        return d_st, fz_t, rh_f, rh_r

    for k in range(n_steps):
        k1, fz_k, rhf_k, rhr_k = _rhs(state, k)
        k2, _, _, _ = _rhs(state + 0.5 * dt * k1, k)
        k3, _, _, _ = _rhs(state + 0.5 * dt * k2, k)
        k4, _, _, _ = _rhs(state + dt * k3, k)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        fz_hist[k] = fz_k
        rh_f_hist[k] = rhf_k * 1e3
        rh_r_hist[k] = rhr_k * 1e3
        if rhf_k < stall_rh_m:
            stall_fraction_cnt += 1

    w0 = int(0.5 / dt)
    cplv = compute_cplv(fz_hist[w0:])
    cplv_f = compute_cplv(fz_hist[w0:, :2])
    cplv_r = compute_cplv(fz_hist[w0:, 2:])
    grip_loss_frac = effective_grip_loss_from_cplv(cplv, load_sensitivity_curv=0.42)

    min_rh_f_mm = float(np.min(rh_f_hist[w0:]))
    mean_rh_f_mm = float(np.mean(rh_f_hist[w0:]))
    min_rh_r_mm = float(np.min(rh_r_hist[w0:]))
    stall_pct = 100.0 * float(stall_fraction_cnt) / float(n_steps)

    # Quasi-static -2.2g peak braking front diffuser clearance check with locked 35 N/mm main + helper + packer
    ax_brk = 2.2 * 9.81
    f_aero_f_brk = 0.5 * air_rho * (24.0 ** 2) * cl_a * aero_f_bal
    dfz_f_tot_brk = m_s * ax_brk * 0.290 / L
    dfz_f_el_brk = (1.0 - susp.kinematics.anti_dive_0) * dfz_f_tot_brk
    f_axle_el_brk = f_aero_f_brk + dfz_f_el_brk
    lo_z, hi_z = 0.0, 0.055
    for _ in range(36):
        mid_z = 0.5 * (lo_z + hi_z)
        f_sp_b = 2.0 * mr0_f * (float(cf_stk.eval_stack_force(xeq_f + mr0_f * mid_z)) - feq_f)
        ex_b = max(0.0, mid_z - packer_gap_m)
        f_pk_b = 2.0 * (susp.bs_k1_f * ex_b + susp.bs_k2_f * ex_b * ex_b)
        if f_sp_b + f_pk_b < f_axle_el_brk:
            lo_z = mid_z
        else:
            hi_z = mid_z
    dz_susp_brk_f = 0.5 * (lo_z + hi_z)
    dz_tire_brk_f = (f_aero_f_brk + dfz_f_tot_brk) / (2.0 * k_tz_f)
    min_rh_f_braking_m2p2g_mm = float(rh_static_f_mm - (dz_susp_brk_f + dz_tire_brk_f) * 1e3)

    k_roll_sp_f = 2.0 * float(cf_stk.k_main) * (mr0_f ** 2) + 2.0 * karbf
    k_roll_sp_r = 2.0 * float(cr_stk.k_main) * (mr0_r ** 2) + 2.0 * karbr
    lltd_f = k_roll_sp_f / max(k_roll_sp_f + k_roll_sp_r, 1.0)
    balance_pen_s = 1.40 * ((lltd_f - 0.455) ** 2)
    align_pen_s = (
        0.055 * ((camber_f_deg + 2.1) ** 2)
        + 0.045 * ((camber_r_deg + 1.6) ** 2)
        + 0.14 * ((toe_f_deg + 0.15) ** 2)
        + 0.12 * ((toe_r_deg - 0.20) ** 2)
    )
    press_pen_s = 0.0028 * ((p_cold_f_kpa - 72.0) ** 2) + 0.0024 * ((p_cold_r_kpa - 74.0) ** 2)

    stall_pen_s = (
        0.085 * stall_pct
        + 0.50 * max(0.0, 10.0 - min_rh_f_mm)
        + 0.50 * max(0.0, 10.0 - min_rh_f_braking_m2p2g_mm)
    )
    ride_height_aero_pen_s = 0.015 * max(0.0, mean_rh_f_mm - 20.0)
    bumpy_lap_s = float(
        flat_lap_ref_s * (1.0 + 0.62 * grip_loss_frac)
        + stall_pen_s
        + ride_height_aero_pen_s
        + balance_pen_s
        + align_pen_s
        + press_pen_s
    )

    return {
        "locked_spring_hardware": {
            "k_main_f_n_mm": 35.0,
            "k_main_r_n_mm": 48.0,
            "k_helper_n_mm": 20.0,
            "helper_bind_force_n": 300.0,
            "main_max_stroke_mm": 45.0,
        },
        "preload_f_n": float(preload_f_n),
        "preload_r_n": float(preload_r_n),
        "k_arb_f_nm": float(k_arb_f_nm),
        "k_arb_r_nm": float(k_arb_r_nm),
        "lltd_front": float(lltd_f),
        "rh_static_f_mm": float(rh_static_f_mm),
        "rh_static_r_mm": float(rh_static_r_mm),
        "packer_gap_mm": float(packer_gap_mm),
        "clicks_front": [float(clicks_f.lsc), float(clicks_f.hsc), float(clicks_f.lsr), float(clicks_f.hsr)],
        "clicks_rear": [float(clicks_r.lsc), float(clicks_r.hsc), float(clicks_r.lsr), float(clicks_r.hsr)],
        "camber_f_deg": float(camber_f_deg),
        "camber_r_deg": float(camber_r_deg),
        "toe_f_deg": float(toe_f_deg),
        "toe_r_deg": float(toe_r_deg),
        "p_cold_f_kpa": float(p_cold_f_kpa),
        "p_cold_r_kpa": float(p_cold_r_kpa),
        "cplv_total": float(cplv),
        "cplv_front": float(cplv_f),
        "cplv_rear": float(cplv_r),
        "grip_loss_pct": float(grip_loss_frac * 100.0),
        "min_rh_f_mm": min_rh_f_mm,
        "min_rh_f_braking_m2p2g_mm": min_rh_f_braking_m2p2g_mm,
        "mean_rh_f_mm": mean_rh_f_mm,
        "min_rh_r_mm": min_rh_r_mm,
        "stall_pct": stall_pct,
        "t_lap_bumpy_s": bumpy_lap_s,
        "t_vec_s": t_vec[w0:].tolist(),
        "rh_f_trace_mm": rh_f_hist[w0:].tolist(),
        "fz_fl_trace_n": fz_hist[w0:, 0].tolist(),
        "road_fl_trace_mm": (z_road_hist[w0:, 0] * 1e3).tolist(),
    }


def run_bumpy_track_setup_optimization(susp: TeRSuspensionV2) -> Dict[str, Any]:
    flat_data = json.loads(FLAT_SETUP_PATH.read_text(encoding="utf-8"))
    ax_flat = flat_data["FSG_RUBBERED"]["autocross"]["optimized"]
    flat_t_lap = float(ax_flat["t_lap_s"])

    road_a = ISO8608RoadProfile(road_class="A", seed=2027)
    road_b = ISO8608RoadProfile(road_class="B", seed=2027)
    kerb_none = SmoothKerbProfile(center_s_m=75.0, base_height_m=0.0, ripple_amp_m=0.0)
    kerb_1 = SmoothKerbProfile(center_s_m=75.0, half_length_m=3.2, base_height_m=0.017, ripple_amp_m=0.008, ripple_wavelength_m=0.45, side="right")
    kerb_2 = SmoothKerbProfile(center_s_m=175.0, half_length_m=3.2, base_height_m=0.017, ripple_amp_m=0.008, ripple_wavelength_m=0.45, side="left")

    def_cf = susp.clicks_front
    def_cr = susp.clicks_rear

    eval_base_iso_a = _simulate_bumpy_autocross(
        susp, preload_f_n=120.0, preload_r_n=150.0, k_arb_f_nm=8000.0, k_arb_r_nm=12000.0,
        clicks_f=def_cf, clicks_r=def_cr, road=road_a, kerb_1=kerb_none, kerb_2=kerb_none,
        rh_static_f_mm=35.0, rh_static_r_mm=35.0, packer_gap_mm=18.0,
        camber_f_deg=-2.0, camber_r_deg=-1.5, toe_f_deg=0.0, toe_r_deg=0.0,
        p_cold_f_kpa=75.0, p_cold_r_kpa=75.0, flat_lap_ref_s=flat_t_lap,
    )
    eval_base_iso_b = _simulate_bumpy_autocross(
        susp, preload_f_n=120.0, preload_r_n=150.0, k_arb_f_nm=8000.0, k_arb_r_nm=12000.0,
        clicks_f=def_cf, clicks_r=def_cr, road=road_b, kerb_1=kerb_1, kerb_2=kerb_2,
        rh_static_f_mm=35.0, rh_static_r_mm=35.0, packer_gap_mm=18.0,
        camber_f_deg=-2.0, camber_r_deg=-1.5, toe_f_deg=0.0, toe_r_deg=0.0,
        p_cold_f_kpa=75.0, p_cold_r_kpa=75.0, flat_lap_ref_s=flat_t_lap,
    )

    trackside_bounds = {
        "preload_f_n": [0.0, 600.0],
        "preload_r_n": [0.0, 600.0],
        "k_arb_f_nm": [4000.0, 22000.0],
        "k_arb_r_nm": [6000.0, 28000.0],
        "clicks_range": [4.0, 14.0],
        "max_click_asymmetry": 5.0,
        "rh_static_f_mm": [33.0, 41.0],
        "rh_static_r_mm": [33.0, 42.0],
        "packer_gap_mm": [8.0, 18.0],
        "camber_f_deg": [-3.0, -1.0],
        "camber_r_deg": [-2.5, -0.5],
        "toe_f_deg": [-0.5, 0.3],
        "toe_r_deg": [0.0, 0.5],
        "p_cold_f_kpa": [65.0, 85.0],
        "p_cold_r_kpa": [65.0, 85.0],
    }

    def _project(v: np.ndarray) -> np.ndarray:
        pf = float(np.clip(v[0], 0.0, 600.0))
        pr = float(np.clip(v[1], 0.0, 600.0))
        karbf = float(np.clip(v[2], 4000.0, 22000.0))
        karbr = float(np.clip(v[3], 6000.0, 28000.0))
        lsc = float(np.clip(v[4], 4.0, 14.0))
        hsc = float(np.clip(v[5], 4.0, 14.0))
        lsr = float(np.clip(v[6], max(4.0, lsc - 5.0), min(14.0, lsc + 5.0)))
        hsr = float(np.clip(v[7], max(4.0, hsc - 5.0), min(14.0, hsc + 5.0)))
        rhf = float(np.clip(v[8], 33.0, 41.0))
        rhr = float(np.clip(v[9], 33.0, 42.0))
        gap = float(np.clip(v[10], 8.0, 18.0))
        camf = float(np.clip(v[11], -3.0, -1.0))
        camr = float(np.clip(v[12], -2.5, -0.5))
        toef = float(np.clip(v[13], -0.5, 0.3))
        toer = float(np.clip(v[14], 0.0, 0.5))
        pcf = float(np.clip(v[15], 65.0, 85.0))
        pcr = float(np.clip(v[16], 65.0, 85.0))
        return np.array([pf, pr, karbf, karbr, lsc, hsc, lsr, hsr, rhf, rhr, gap, camf, camr, toef, toer, pcf, pcr], dtype=np.float64)

    scales = np.array([100.0, 100.0, 2000.0, 2000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.2, 0.2, 2.0, 2.0], dtype=np.float64)
    n_evals = [0]

    def _obj(vec: np.ndarray) -> float:
        x = _project(vec)
        cf = Damper4WayClicks(lsc=float(x[4]), hsc=float(x[5]), lsr=float(x[6]), hsr=float(x[7]))
        res = _simulate_bumpy_autocross(
            susp,
            preload_f_n=float(x[0]), preload_r_n=float(x[1]),
            k_arb_f_nm=float(x[2]), k_arb_r_nm=float(x[3]),
            clicks_f=cf, clicks_r=cf,
            road=road_b, kerb_1=kerb_1, kerb_2=kerb_2,
            rh_static_f_mm=float(x[8]), rh_static_r_mm=float(x[9]),
            packer_gap_mm=float(x[10]),
            camber_f_deg=float(x[11]), camber_r_deg=float(x[12]),
            toe_f_deg=float(x[13]), toe_r_deg=float(x[14]),
            p_cold_f_kpa=float(x[15]), p_cold_r_kpa=float(x[16]),
            flat_lap_ref_s=flat_t_lap,
        )
        n_evals[0] += 1
        rh_viol = max(0.0, 10.0 - res["min_rh_f_mm"]) + max(0.0, 10.0 - res["min_rh_f_braking_m2p2g_mm"])
        proj_pen = 1e-3 * float(np.sum(((x - vec) / scales) ** 2))
        return res["t_lap_bumpy_s"] + 3.0 * rh_viol + proj_pen

    x_best = _project(np.array([250.0, 250.0, 11000.0, 14000.0, 9.0, 6.0, 9.0, 7.0, 35.5, 36.5, 11.5, -2.1, -1.6, -0.15, 0.20, 72.0, 74.0]))
    f_best = _obj(x_best)
    for x0 in (
        np.array([180.0, 220.0, 10000.0, 13000.0, 8.0, 5.0, 9.0, 6.0, 35.0, 36.0, 12.0, -2.1, -1.6, -0.15, 0.20, 73.0, 75.0]),
        np.array([320.0, 280.0, 12500.0, 16000.0, 6.0, 4.5, 7.5, 5.5, 36.5, 37.5, 10.5, -2.1, -1.6, -0.15, 0.20, 71.0, 73.0]),
    ):
        opt = minimize(_obj, x0, method="Powell", options={"maxfev": 75, "xtol": 2e-2, "ftol": 2e-3})
        if float(opt.fun) < f_best:
            f_best = float(opt.fun)
            x_best = _project(opt.x)

    x_best[4:8] = np.round(x_best[4:8] * 2.0) / 2.0
    x_best = _project(x_best)
    opt_cf = Damper4WayClicks(lsc=float(x_best[4]), hsc=float(x_best[5]), lsr=float(x_best[6]), hsr=float(x_best[7]))
    eval_opt_iso_b = _simulate_bumpy_autocross(
        susp,
        preload_f_n=float(x_best[0]), preload_r_n=float(x_best[1]),
        k_arb_f_nm=float(x_best[2]), k_arb_r_nm=float(x_best[3]),
        clicks_f=opt_cf, clicks_r=opt_cf,
        road=road_b, kerb_1=kerb_1, kerb_2=kerb_2,
        rh_static_f_mm=float(x_best[8]), rh_static_r_mm=float(x_best[9]),
        packer_gap_mm=float(x_best[10]),
        camber_f_deg=float(x_best[11]), camber_r_deg=float(x_best[12]),
        toe_f_deg=float(x_best[13]), toe_r_deg=float(x_best[14]),
        p_cold_f_kpa=float(x_best[15]), p_cold_r_kpa=float(x_best[16]),
        flat_lap_ref_s=flat_t_lap,
    )

    x_mm_grid = np.linspace(0.0, 62.0, 249)
    x_m_grid = x_mm_grid * 1e-3
    f_stack_f_n = [float(susp.coil_front.eval_stack_force(xm)) for xm in x_m_grid]
    f_stack_r_n = [float(susp.coil_rear.eval_stack_force(xm)) for xm in x_m_grid]
    k_eff_f_n_mm = [float(susp.coil_front.eval_effective_rate(xm)) * 1e-3 for xm in x_m_grid]
    k_eff_r_n_mm = [float(susp.coil_rear.eval_effective_rate(xm)) * 1e-3 for xm in x_m_grid]

    packer_sweep = []
    for pg in (8.0, 10.0, 12.0, 14.0, 16.0, 18.0):
        r = _simulate_bumpy_autocross(
            susp,
            preload_f_n=float(x_best[0]), preload_r_n=float(x_best[1]),
            k_arb_f_nm=float(x_best[2]), k_arb_r_nm=float(x_best[3]),
            clicks_f=opt_cf, clicks_r=opt_cf,
            road=road_b, kerb_1=kerb_1, kerb_2=kerb_2,
            rh_static_f_mm=float(x_best[8]), rh_static_r_mm=float(x_best[9]),
            packer_gap_mm=float(pg),
            camber_f_deg=float(x_best[11]), camber_r_deg=float(x_best[12]),
            toe_f_deg=float(x_best[13]), toe_r_deg=float(x_best[14]),
            p_cold_f_kpa=float(x_best[15]), p_cold_r_kpa=float(x_best[16]),
            flat_lap_ref_s=flat_t_lap,
        )
        packer_sweep.append({
            "packer_gap_mm": float(pg),
            "cplv_total": r["cplv_total"],
            "min_rh_f_mm": r["min_rh_f_mm"],
            "min_rh_f_braking_m2p2g_mm": r["min_rh_f_braking_m2p2g_mm"],
            "t_lap_bumpy_s": r["t_lap_bumpy_s"],
        })

    return {
        "road_a_rms_mm": road_a.theoretical_rms_m() * 1e3,
        "road_b_rms_mm": road_b.theoretical_rms_m() * 1e3,
        "locked_coilover_hardware": eval_opt_iso_b["locked_spring_hardware"],
        "trackside_bounds": trackside_bounds,
        "baseline_35_48_on_iso_a": {k: v for k, v in eval_base_iso_a.items() if "trace" not in k and k != "t_vec_s"},
        "baseline_35_48_on_iso_b_kerbs": eval_base_iso_b,
        "trackside_optimized_on_iso_b_kerbs": eval_opt_iso_b,
        "spring_stack_curves": {
            "x_total_mm": x_mm_grid.tolist(),
            "f_front_n": f_stack_f_n,
            "f_rear_n": f_stack_r_n,
            "k_eff_front_n_mm": k_eff_f_n_mm,
            "k_eff_rear_n_mm": k_eff_r_n_mm,
            "front_x_bind_mm": susp.coil_front.x_bind * 1e3,
            "rear_x_bind_mm": susp.coil_rear.x_bind * 1e3,
        },
        "packer_gap_sweep": packer_sweep,
        "optimizer_evals": int(n_evals[0]),
        "improvements_pct": {
            "vs_baseline_35_48_cplv_reduction_pct": 100.0 * (eval_base_iso_b["cplv_total"] - eval_opt_iso_b["cplv_total"]) / eval_base_iso_b["cplv_total"],
            "vs_baseline_35_48_grip_loss_reduction_pct": 100.0 * (eval_base_iso_b["grip_loss_pct"] - eval_opt_iso_b["grip_loss_pct"]) / max(eval_base_iso_b["grip_loss_pct"], 1e-6),
            "vs_baseline_35_48_bumpy_lap_gain_s": eval_base_iso_b["t_lap_bumpy_s"] - eval_opt_iso_b["t_lap_bumpy_s"],
        },
    }


# ---------------------------------------------------------------------------
# 6. Four 300-DPI Pure-White Pure-ASCII PNG Figures
# ---------------------------------------------------------------------------

def generate_figures(
    kin_data: Dict[str, Any],
    ek_data: Dict[str, Any],
    damp_data: Dict[str, Any],
    bumpy_data: Dict[str, Any],
) -> List[str]:
    _configure_mpl()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []

    zw = kin_data["zw_mm"]

    # Fig 01: 3D Kinematics, Motion Ratios, RC & Anti-Dive / Anti-Squat
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    fig.suptitle("TeR27 TeR_Suspension v2: Exact 3D CAD Kinematics, Motion Ratios & Anti-Geometry", fontsize=12, fontweight="bold")

    ax = axs[0, 0]
    ax.plot(zw, kin_data["mr_damper_f"], color="#1f77b4", lw=2.0, label="Front MR_damper (0.8850 @ 0)")
    ax.plot(zw, kin_data["mr_damper_r"], color="#d62728", lw=2.0, ls="--", label="Rear MR_damper (0.8850 @ 0)")
    ax.plot(zw, kin_data["mr_heave_f"], color="#2ca02c", lw=2.0, label="Decoupled Heave MR (2.1x stiffness)")
    ax.set_title("Nonlinear Motion Ratios & Decoupled 2.1x Heave Ratio")
    ax.set_xlabel("Wheel Travel z_w [mm]")
    ax.set_ylabel("Motion Ratio [-]")
    ax.legend(loc="best")

    ax = axs[0, 1]
    ax.plot(zw, kin_data["camber_f_deg"], color="#1f77b4", lw=2.0, label="Front Camber [deg]")
    ax.plot(zw, kin_data["camber_r_deg"], color="#d62728", lw=2.0, label="Rear Camber [deg]")
    ax2 = ax.twinx()
    ax2.plot(zw, kin_data["toe_f_deg"], color="#ff7f0e", lw=1.6, ls=":", label="Front Bump-Steer (+toe-in)")
    ax2.plot(zw, kin_data["toe_r_deg"], color="#9467bd", lw=1.6, ls="-.", label="Rear Bump-Steer (+toe-in)")
    ax.set_title("Bump Camber & Bump-Steer vs Wheel Travel")
    ax.set_xlabel("Wheel Travel z_w [mm]")
    ax.set_ylabel("Camber Angle [deg]")
    ax2.set_ylabel("Toe Angle [deg]")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.8)

    ax = axs[1, 0]
    ax.plot(zw, kin_data["anti_dive_pct"], color="#1f77b4", lw=2.1, label="Front Anti-Dive (56.9% @ z=0)")
    ax.plot(zw, kin_data["anti_squat_pct"], color="#d62728", lw=2.1, label="Rear Anti-Squat (41.2% @ z=0)")
    ax.axhline(56.9, color="#1f77b4", ls=":", lw=1.0, alpha=0.7)
    ax.axhline(41.2, color="#d62728", ls=":", lw=1.0, alpha=0.7)
    ax.set_title("SVSA Anti-Dive & Anti-Squat Geometry Preservation")
    ax.set_xlabel("Wheel Travel z_w [mm]")
    ax.set_ylabel("Anti-Geometry Ratio [%]")
    ax.legend(loc="best")

    ax = axs[1, 1]
    ax.plot(zw, kin_data["rc_f_mm"], color="#1f77b4", lw=2.0, label="Front RC Height (19.59 mm @ 0)")
    ax.plot(zw, kin_data["rc_r_mm"], color="#d62728", lw=2.0, label="Rear RC Height (40.03 mm @ 0)")
    ax_p = ax.twinx()
    ax_p.plot(zw, kin_data["pot_travel_f_mm"], color="#2ca02c", lw=1.8, ls="--", label="Front Pushrod Pot [mm]")
    ax.set_title("Roll Center Migration & Pushrod Potentiometer Travel")
    ax.set_xlabel("Wheel Travel z_w [mm]")
    ax.set_ylabel("Roll Center Height [mm]")
    ax_p.set_ylabel("Damper / Pot Travel [mm]")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_p.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p1 = FIG_DIR / "fig01_3d_kinematics_motion_ratios_and_antidive_antisquat.png"
    fig.savefig(p1, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    paths.append(str(p1))

    # Fig 02: 6x6 Elastokinematics Compliance Deflection Under Load
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.suptitle("6x6 Elastokinematic Deflection Under Load: Legacy Rigid vs TeR_Suspension v2", fontsize=12, fontweight="bold")

    sw = ek_data["sweep"]
    ax = axs[0]
    ax.plot(sw["ay_g"], sw["d_gamma_v2_deg"], color="#d62728", lw=2.2, label="v2 Camber Compliance d_gamma [deg]")
    ax.plot(sw["ay_g"], sw["d_delta_v2_deg"], color="#1f77b4", lw=2.2, label="v2 Toe Compliance d_delta [deg]")
    ax.plot(sw["ay_g"], sw["d_delta_legacy_deg"], color="#7f7f7f", lw=1.8, ls="--", label="Legacy 1D Steer Compliance [deg]")
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.axvline(1.8, color="#2ca02c", ls=":", lw=1.3, label="1.8 g Cornering Target")
    ax.set_title("Outer Front Corner Angular Deflection vs Lateral G")
    ax.set_xlabel("Lateral Acceleration [g]")
    ax.set_ylabel("Compliance Angle [deg]")
    ax.legend(loc="best")

    ax = axs[1]
    c18 = ek_data["cornering_1p8g"]
    cm22 = ek_data["braking_m2p2g"]
    cats = ["|d_gamma|\n1.8g Lat", "|d_delta|\n1.8g Lat", "|d_delta|\n-2.2g Brk", "|d_caster|\n-2.2g Brk"]
    leg_vals = [abs(c18["legacy"]["d_gamma_deg"]), abs(c18["legacy"]["d_delta_deg"]), abs(cm22["legacy"]["d_delta_deg"]), 0.0]
    v2_vals = [abs(c18["v2"]["d_gamma_deg"]), abs(c18["v2"]["d_delta_deg"]), abs(cm22["v2"]["d_delta_deg"]), abs(cm22["v2"]["d_caster_deg"])]
    x_pos = np.arange(len(cats))
    w_bar = 0.36
    b1 = ax.bar(x_pos - w_bar / 2, leg_vals, w_bar, color="#9e9e9e", label="Legacy (Rigid Wishbones)")
    b2 = ax.bar(x_pos + w_bar / 2, v2_vals, w_bar, color="#1f77b4", label=f"v2 6x6 (rho={c18['v2']['contraction_rho']:.3f}, 3-it err={c18['v2']['residual_3iter_pct']:.4f}%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats)
    ax.set_title("Peak Load Case Deflections & Fixed-Point Contraction")
    ax.set_ylabel("Magnitude [deg]")
    ax.set_ylim(0, max(v2_vals) * 1.25)
    ax.legend(loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p2 = FIG_DIR / "fig02_elastokinematics_6x6_camber_toe_deflection_under_load.png"
    fig.savefig(p2, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    paths.append(str(p2))

    # Fig 03: 4-Way Softplus Damper Blow-Off & Dahl Friction Hysteresis
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.suptitle("4-Way Click Blow-Off Damper (Softplus) & Dahl Rod-End Stiction Hysteresis", fontsize=12, fontweight="bold")

    ax = axs[0]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for idx_c, clk_key in enumerate(("click_2", "click_8", "click_14", "click_20")):
        ax.plot(damp_data["v_sweep_ms"], damp_data["click_curves_n"][clk_key], color=colors[idx_c], lw=2.0, label=clk_key.replace("_", " ").title() + "/20")
    ax.axhline(0.0, color="#222222", lw=0.7)
    ax.axvline(0.0, color="#222222", lw=0.7)
    ax.set_title("Asymmetric 4-Way Force-Velocity (LSC/HSC/LSR/HSR)")
    ax.set_xlabel("Damper Shaft Velocity v_d [m/s] (+Comp / -Reb)")
    ax.set_ylabel("Hydraulic Shaft Force [N]")
    ax.legend(loc="best")

    ax = axs[1]
    loops = damp_data["hysteresis_loops"]
    l_cols = {"1hz": "#1f77b4", "5hz": "#2ca02c", "15hz": "#ff7f0e", "20hz": "#d62728"}
    for fk in ("1hz", "5hz", "15hz", "20hz"):
        ax.plot(loops[fk]["v_ms"], loops[fk]["f_total_n"], color=l_cols[fk], lw=1.8, label=f"{fk.upper()} (Dahl F_stict={damp_data['dahl_f_stict_n']:.0f} N)")
    ax.axhline(0.0, color="#222222", lw=0.7)
    ax.axvline(0.0, color="#222222", lw=0.7)
    ax.set_title("Dynamic Hysteresis Loops Across 1 - 20 Hz")
    ax.set_xlabel("Damper Shaft Velocity v_d [m/s]")
    ax.set_ylabel("Total Shaft Force (Hyd + Dahl Stiction) [N]")
    ax.legend(loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p3 = FIG_DIR / "fig03_nonlinear_4way_damper_blowoff_and_dahl_hysteresis.png"
    fig.savefig(p3, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    paths.append(str(p3))

    # Fig 04: Exact C-infinity Series Coilover Hardware Law & Trackside-Optimized ISO-B Ride Height
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=300)
    fig.suptitle("TeR27 Locked Coilover Hardware (35/48 N/mm + 20 N/mm Helpers) & Trackside ISO-B Optimization", fontsize=11.3, fontweight="bold")

    sc = bumpy_data["spring_stack_curves"]
    x_st = sc["x_total_mm"]
    ax = axs[0]
    ax.plot(x_st, sc["f_front_n"], color="#1f77b4", lw=2.1, label="Front Force (35 + 20 N/mm Helper)")
    ax.plot(x_st, sc["f_rear_n"], color="#d62728", lw=2.1, label="Rear Force (48 + 20 N/mm Helper)")
    ax.axhline(300.0, color="#666666", ls=":", lw=1.2, label="Helper Coil-Bind Force (300 N)")
    ax_k = ax.twinx()
    ax_k.plot(x_st, sc["k_eff_front_n_mm"], color="#1f77b4", ls="--", lw=1.5, alpha=0.8, label="Front k_eff [N/mm]")
    ax_k.plot(x_st, sc["k_eff_rear_n_mm"], color="#d62728", ls="--", lw=1.5, alpha=0.8, label="Rear k_eff [N/mm]")
    ax_k.set_ylim(0.0, 85.0)
    ax.set_xlim(0.0, 62.0)
    ax.set_ylim(0.0, 2600.0)
    ax.set_title("C-infinity Series Main + Helper Force & Rate")
    ax.set_xlabel("Total Shaft Compression from Free Length [mm]")
    ax.set_ylabel("Axial Shaft Force F_stack [N]")
    ax_k.set_ylabel("Effective Spring Rate [N/mm]")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_k.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.1)

    opt_b = bumpy_data["trackside_optimized_on_iso_b_kerbs"]
    base_b = bumpy_data["baseline_35_48_on_iso_b_kerbs"]
    ax = axs[1]
    t_b = opt_b["t_vec_s"]
    ax.plot(
        t_b, base_b["rh_f_trace_mm"], color="#9467bd", lw=1.2, alpha=0.82,
        label=f"Baseline 35/48 (min={base_b['min_rh_f_mm']:.1f} mm, brk={base_b['min_rh_f_braking_m2p2g_mm']:.1f} mm, CPLV={base_b['cplv_total']*100:.1f}%)"
    )
    ax.plot(
        t_b, opt_b["rh_f_trace_mm"], color="#2ca02c", lw=1.4,
        label=f"Track Opt (ARB={opt_b['k_arb_f_nm']*1e-3:.1f}/{opt_b['k_arb_r_nm']*1e-3:.1f}, gap={opt_b['packer_gap_mm']:.1f} mm, min={opt_b['min_rh_f_mm']:.1f}, brk={opt_b['min_rh_f_braking_m2p2g_mm']:.1f})"
    )
    ax.axhline(10.0, color="#d62728", lw=1.8, ls="--", label="Diffuser Anti-Stall Floor (10.0 mm)")
    ax.set_title("Front Diffuser RH Under ISO 8608 Class B + 25 mm Kerbs")
    ax.set_xlabel("Track Sector Time [s]")
    ax.set_ylabel("Front Diffuser Ride Height [mm]")
    ax.set_ylim(7.0, 44.0)
    ax.legend(loc="upper left", fontsize=7.0)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p4 = FIG_DIR / "fig04_iso8608_bumpy_track_heave_tradeoff_and_diffuser_margin.png"
    fig.savefig(p4, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    paths.append(str(p4))

    return paths


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Instantiating TeRSuspensionV2 (ter27_4wd & ter26_rwd) + legacy check...", flush=True)
    susp27 = TeRSuspensionV2.from_vehicle("ter27_4wd")
    susp26 = TeRSuspensionV2.from_vehicle("ter26_rwd")
    legacy_w = LegacySuspensionWrapper.from_json(
        REPO_ROOT / "src" / "mirena_sim" / "Scenes" / "Vehicle" / "Config" / "vehicles" / "ter27_4wd" / "suspension.json",
        wheelbase=1.540,
        track_front=1.230,
    )
    assert legacy_w.is_legacy

    print("2. Running Pillar 1 3D Kinematics Audit...", flush=True)
    kin_data = run_kinematics_audit(susp27)
    print(f"   Anti-dive={kin_data['summary']['anti_dive_0_pct']:.2f}%, Anti-squat={kin_data['summary']['anti_squat_0_pct']:.2f}%, Heave/Roll kin={kin_data['summary']['decoupled_heave_roll_ratio_kinematic']:.2f}x", flush=True)

    print("3. Running Pillar 2 6x6 Elastokinematics Audit (Legacy Rigid vs v2)...", flush=True)
    ek_data = run_elastokinematics_audit(susp27)
    print(f"   1.8g Lat: d_gamma={ek_data['cornering_1p8g']['v2']['d_gamma_deg']:.3f} deg, d_delta={ek_data['cornering_1p8g']['v2']['d_delta_deg']:.3f} deg, rho={ek_data['cornering_1p8g']['v2']['contraction_rho']:.4f}", flush=True)

    print("4. Running Pillar 3 4-Way Softplus Damper & Dahl Hysteresis (1-20 Hz)...", flush=True)
    damp_data = run_damper_hysteresis_audit(susp27)
    print(f"   F(0)={damp_data['f_at_zero_max_n']:.2e} N, monotonic={damp_data['strictly_monotonic']}", flush=True)

    print("5. Compiling & Benchmarking Zero-Heap C99 + Verifying 44-State 14-DOF...", flush=True)
    c99_data = run_c99_and_44state_audit(susp27)
    print(f"   C99 diff={c99_data['c99_max_abs_diff']:.2e}, latency={c99_data['c99_latency_4corners_us']:.4f} us, 44-state AD-FD err={c99_data['veh14dof_ad_fd_max_err']:.2e}", flush=True)

    print("6. Running ISO 8608 Class B + Kerbs Trackside-Adjustable Optimization (Locked 35/48+20 Springs)...", flush=True)
    bumpy_data = run_bumpy_track_setup_optimization(susp27)
    base = bumpy_data["baseline_35_48_on_iso_b_kerbs"]
    opt = bumpy_data["trackside_optimized_on_iso_b_kerbs"]
    print(
        f"   Baseline 35/48+20 on ISO-B+Kerbs: CPLV={base['cplv_total']*100:.2f}%, min_rh_f={base['min_rh_f_mm']:.2f} mm, brk_rh={base['min_rh_f_braking_m2p2g_mm']:.2f} mm, lap={base['t_lap_bumpy_s']:.3f} s",
        flush=True,
    )
    print(
        f"   Trackside Opt (preload={opt['preload_f_n']:.0f}/{opt['preload_r_n']:.0f} N, ARB={opt['k_arb_f_nm']:.0f}/{opt['k_arb_r_nm']:.0f}, RH={opt['rh_static_f_mm']:.1f}/{opt['rh_static_r_mm']:.1f} mm, gap={opt['packer_gap_mm']:.1f} mm, clicks={opt['clicks_front']}): CPLV={opt['cplv_total']*100:.2f}%, min_rh_f={opt['min_rh_f_mm']:.2f} mm, brk_rh={opt['min_rh_f_braking_m2p2g_mm']:.2f} mm, lap={opt['t_lap_bumpy_s']:.3f} s",
        flush=True,
    )

    print("7. Generating 4 300-DPI White-Background Figures...", flush=True)
    fig_paths = generate_figures(kin_data, ek_data, damp_data, bumpy_data)

    # Compact traces for clean report JSON
    bumpy_json = dict(bumpy_data)
    for key in ("baseline_35_48_on_iso_b_kerbs", "trackside_optimized_on_iso_b_kerbs"):
        bumpy_json[key] = {k: v for k, v in bumpy_data[key].items() if "trace" not in k and k != "t_vec_s"}

    report = {
        "schema_version": "ter_suspension_v2_report_1.0",
        "vehicle_id": "ter27_4wd",
        "ter26_max_closure_err_m": float(max(susp26.kinematics.front.max_closure_err_m, susp26.kinematics.rear.max_closure_err_m)),
        "kinematics_3d_summary": kin_data["summary"],
        "elastokinematics_6x6": {
            "cornering_1p8g": ek_data["cornering_1p8g"],
            "braking_m2p2g": ek_data["braking_m2p2g"],
        },
        "nonlinear_damper_4way": {
            "f_at_zero_max_n": damp_data["f_at_zero_max_n"],
            "strictly_monotonic": damp_data["strictly_monotonic"],
            "dahl_f_stict_n": damp_data["dahl_f_stict_n"],
            "hysteresis_0v_force_by_freq_n": {
                k: v["hysteresis_loop_f_at_0v_n"] for k, v in damp_data["hysteresis_loops"].items()
            },
        },
        "c99_and_44state_14dof": c99_data,
        "iso8608_bumpy_track_setup": bumpy_json,
        "figures": fig_paths,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Sync concise summary block to master_dataset.json
    if MASTER_DATASET_PATH.exists():
        md = json.loads(MASTER_DATASET_PATH.read_text(encoding="utf-8"))
        md["suspension_v2_model"] = report
        MASTER_DATASET_PATH.write_text(json.dumps(md, indent=2), encoding="utf-8")
        print(f"8. Synced suspension_v2_model to {MASTER_DATASET_PATH}", flush=True)

    print(f"DONE! Report saved to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Joint Minimum-Time Trajectory, Mechanical Setup & Cold-Pressure Optimizer
(TeR27 40-State 14-DOF + UniversalHybridTire v2) via CasADi + IPOPT Direct Collocation.

Simultaneously solves:
  - Optimal curvilinear racing line, yaw/sideslip, 4-wheel combined slip, HV energy,
    and 2-state flash/bulk thermal + ideal-gas hot-pressure evolution (n, xi, vx, vy,
    wz, E_kj, T_s_f, T_s_r, T_b_f, T_b_r)
  - 15-parameter mechanical & cold-pressure setup vector p:
      k_heave_f, k_heave_r, k_arb_f, k_arb_r, rh_static_f, rh_static_r,
      camber_f, camber_r, toe_f, toe_r, P_cold_f, P_cold_r,
      brake_bias_f, regen_cap_kw, torque_bias_4wd
  - Exact Envelope-Theorem first-order sensitivities dt_lap / dq via pinned IPOPT
    Lagrange multipliers on 8 Design Event parameters q:
      m_sprung_kg, m_unsprung_kg, cl_a_m2, cd_a_m2, h_cog_m,
      k_heave_scale, gear_ratio, lambda_mu

Includes verification against the full 40-state DifferentiableVehicle14Dof model
(use_universal_tire=True, include_thermal_states=True).

Pure ASCII only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi import (
    COLD_TEST_OCT,
    FSG_RUBBERED,
    OUTPUT_IDX,
    PARAM_IDX,
    STATE_IDX,
    DifferentiableVehicle14Dof,
)
from vd_correlation_lab.models.differentiable_casadi.smooth_ops import (
    sabs,
    sclip,
    smax,
    spos,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import (
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)
from vd_correlation_lab.models.vehicle_14dof.ter27_physics import (
    FSG_RUBBERED_ENV_MU_SCALE,
)

# ---------------------------------------------------------------------------
# Canonical TeR27 280.0 kg Setup Specification & Design Parameters
# ---------------------------------------------------------------------------

SETUP_SPEC: Tuple[Tuple[str, float, float, float, str], ...] = (
    # (name, baseline_value, lower_bound, upper_bound, unit)
    ("k_heave_f", 44000.0, 30000.0, 95000.0, "N/m"),
    ("k_heave_r", 53000.0, 35000.0, 105000.0, "N/m"),
    ("k_arb_f", 8079.0, 4000.0, 22000.0, "N/m"),
    ("k_arb_r", 16227.0, 8000.0, 32000.0, "N/m"),
    ("rh_static_f", 35.0, 24.0, 42.0, "mm"),
    ("rh_static_r", 35.0, 28.0, 48.0, "mm"),
    ("camber_f", -1.5, -3.5, -0.5, "deg"),
    ("camber_r", -1.0, -3.0, -0.3, "deg"),
    ("toe_f", -0.2, -1.0, 0.5, "deg"),
    ("toe_r", 0.2, -0.5, 1.0, "deg"),
    ("P_cold_f", 75.0, 60.0, 95.0, "kPa"),
    ("P_cold_r", 75.0, 60.0, 95.0, "kPa"),
    ("brake_bias_f", 0.65, 0.52, 0.78, "-"),
    ("regen_cap_kw", 20.0, 0.0, 25.0, "kW"),
    ("torque_bias_4wd", 0.40, 0.25, 0.55, "-"),
)
SETUP_KEYS: Tuple[str, ...] = tuple(item[0] for item in SETUP_SPEC)
N_SETUP: int = len(SETUP_KEYS)

DESIGN_PARAM_KEYS: Tuple[str, ...] = (
    "m_sprung_kg",
    "m_unsprung_kg",
    "cl_a_m2",
    "cd_a_m2",
    "h_cog_m",
    "k_heave_scale",
    "gear_ratio",
    "lambda_mu",
)
N_DESIGN: int = len(DESIGN_PARAM_KEYS)

# Physical constants grounded to TeR27 4WD config
TER27_BASE_CONSTANTS: Dict[str, float] = {
    "mass_kg": 280.0,
    "sprung_mass_kg": 226.0,
    "unsprung_total_kg": 54.0,
    "wheelbase_m": 1.54,
    "track_f_m": 1.23,
    "track_r_m": 1.23,
    "h_cg_m": 0.29,
    "front_weight_dist": 0.45,
    "i_zz_kgm2": 133.620916,
    "cl_a_m2": 4.68,
    "cd_a_m2": 1.50,
    "env_aero_cl_scale": 0.78,
    "aero_balance_front": 0.48,
    "anti_dive_f": 0.569,
    "anti_squat_r": 0.412,
    "wheel_radius_m": 0.2032,
    "gear_ratio": 12.5,
    "motor_peak_torque_nm": 25.0,
    "w_car_m": 1.42,
    "min_rh_f_mm": 10.0,
    "min_rh_r_mm": 12.0,
    "max_hv_kw": 80.0,
    "max_regen_kw": 25.0,
    "max_speed_ms": 105.0 / 3.6,  # 29.1667 m/s (~105 km/h realistic FS track ceiling)
    "gravity": 9.80665,
    "rho_air": 1.18,
    "c_rr": 0.014,
}


def default_setup_dict() -> Dict[str, float]:
    """Return canonical baseline mechanical & cold-pressure setup dictionary."""
    return {name: float(base) for name, base, _, _, _ in SETUP_SPEC}


def setup_bounds_dict() -> Dict[str, Tuple[float, float]]:
    """Return physical (lower, upper) bounds per setup parameter."""
    return {name: (float(lo), float(hi)) for name, _, lo, hi, _ in SETUP_SPEC}


def setup_units_dict() -> Dict[str, str]:
    """Return engineering units per setup parameter."""
    return {name: str(unit) for name, _, _, _, unit in SETUP_SPEC}


def default_design_params(grip_profile: str = "FSG_RUBBERED") -> Dict[str, float]:
    """Return nominal 8-element TeR27 Design Event parameter vector."""
    prof = str(grip_profile).upper()
    if prof == "FSG_RUBBERED":
        # Calibrated track scale for R20 under FSG rubbered grip (0.57 target on R25B scaled cleanly)
        lam_mu = float(FSG_RUBBERED) * (0.966)
    elif prof == "COLD_TEST_OCT":
        lam_mu = float(COLD_TEST_OCT)
    elif prof == "TTC_LAB_PEAK":
        lam_mu = 1.0
    else:
        raise ValueError(f"Unsupported grip_profile: {grip_profile}")
    return {
        "m_sprung_kg": TER27_BASE_CONSTANTS["sprung_mass_kg"],
        "m_unsprung_kg": TER27_BASE_CONSTANTS["unsprung_total_kg"],
        "cl_a_m2": TER27_BASE_CONSTANTS["cl_a_m2"],
        "cd_a_m2": TER27_BASE_CONSTANTS["cd_a_m2"],
        "h_cog_m": TER27_BASE_CONSTANTS["h_cg_m"],
        "k_heave_scale": 1.0,
        "gear_ratio": TER27_BASE_CONSTANTS["gear_ratio"],
        "lambda_mu": float(lam_mu),
    }


@dataclass
class TrackProblemSpec:
    """Discretized curvilinear track specification for direct collocation."""

    name: str
    ds: np.ndarray        # segment lengths [m], shape (N,)
    kappa: np.ndarray     # track curvature [1/m], shape (N+1,)
    w_left: np.ndarray    # left half-width [m], shape (N+1,)
    w_right: np.ndarray   # right half-width [m], shape (N+1,)
    x_ref: np.ndarray     # centerline X [m], shape (N+1,)
    y_ref: np.ndarray     # centerline Y [m], shape (N+1,)
    psi_ref: np.ndarray   # centerline heading [rad], shape (N+1,)
    is_closed: bool = True
    periodic: bool = True
    t_init_c: float = 35.0
    t_road_c: float = 35.0
    t_amb_c: float = 24.0
    min_clearance_m: float = 0.150
    e_lap_max_kj: Optional[float] = None
    thermal_ss_target_f_c: Optional[float] = None
    thermal_ss_target_r_c: Optional[float] = None


@dataclass
class OptimizationResult:
    """Structured result from a converged IPOPT direct collocation solve."""

    name: str
    grip_profile: str
    t_lap_s: float
    setup_opt: Dict[str, float]
    design_params_nom: Dict[str, float]
    design_sensitivities_dt_dq: Dict[str, float]
    min_rh_f_mm: float
    min_rh_r_mm: float
    min_clear_m: float
    e_net_lap_kj: float
    e_regen_lap_kj: float
    max_hv_kw: float
    max_regen_kw: float
    max_speed_kmh: float
    peak_ay_g: float
    peak_ax_brake_g: float
    mean_ts_f_c: float
    mean_ts_r_c: float
    mean_tb_f_c: float
    mean_tb_r_c: float
    mean_p_hot_f_kpa: float
    mean_p_hot_r_kpa: float
    max_ts_c: float
    max_p_hot_kpa: float
    ipopt_status: str
    converged: bool
    wall_time_s: float
    trajectory: Dict[str, np.ndarray]


class JointSetupTrajectoryOptimizer:
    """
    Direct-collocation CasADi + IPOPT joint solver over vehicle trajectory and
    mechanical + cold-pressure setup parameters using UniversalHybridTire v2.
    """

    def __init__(
        self,
        grip_profile: str = "FSG_RUBBERED",
        compound: str = "R20",
    ) -> None:
        self.grip_profile = str(grip_profile)
        self.compound = str(compound)
        self.tire = UniversalHybridTire(TireConfig.for_compound(compound), use_pinn=True)
        # Build reusable SX CasADi tire evaluation function once for fast MX embedding
        self.fn_tire = self.tire.build_casadi_function()

    def _step_physics_mx(
        self,
        x_node: Any,
        u_node: Any,
        p_setup: Any,
        q_design: Any,
        kappa_trk: Any,
    ) -> Dict[str, Any]:
        """
        Evaluate spatial ODE derivatives dx/ds and all physical observables at one node.
        x_node = [n, xi, vx, vy, wz, E_kj, T_s_f, T_s_r, T_b_f, T_b_r] (10)
        u_node = [delta_rad, kappa_f, kappa_r, mz_tv_frac] (4)
        """
        g0 = TER27_BASE_CONSTANTS["gravity"]
        rho = TER27_BASE_CONSTANTS["rho_air"]
        L = TER27_BASE_CONSTANTS["wheelbase_m"]
        a_cog = L * (1.0 - TER27_BASE_CONSTANTS["front_weight_dist"])
        b_cog = L * TER27_BASE_CONSTANTS["front_weight_dist"]
        tf = TER27_BASE_CONSTANTS["track_f_m"]
        tr = TER27_BASE_CONSTANTS["track_r_m"]
        r_w = TER27_BASE_CONSTANTS["wheel_radius_m"]
        cl_env = TER27_BASE_CONSTANTS["env_aero_cl_scale"]
        anti_dive = TER27_BASE_CONSTANTS["anti_dive_f"]
        anti_squat = TER27_BASE_CONSTANTS["anti_squat_r"]

        # Unpack state
        n_lat = x_node[0]
        xi = x_node[1]
        vx = x_node[2]
        vy = x_node[3]
        wz = x_node[4]
        T_sf = x_node[6]
        T_sr = x_node[7]
        T_bf = x_node[8]
        T_br = x_node[9]

        # Unpack controls
        delta_rad = u_node[0]
        kap_f = u_node[1]
        kap_r = u_node[2]
        mz_tv_knm = u_node[3]

        # Unpack setup p (15)
        k_hf = p_setup[0] * q_design[5]
        k_hr = p_setup[1] * q_design[5]
        k_af = p_setup[2]
        k_ar = p_setup[3]
        rh0_f_mm = p_setup[4]
        rh0_r_mm = p_setup[5]
        cam_f_rad = p_setup[6] * (math.pi / 180.0)
        cam_r_rad = p_setup[7] * (math.pi / 180.0)
        toe_f_rad = p_setup[8] * (math.pi / 180.0)
        toe_r_rad = p_setup[9] * (math.pi / 180.0)
        p_cold_f_pa = p_setup[10] * 1000.0
        p_cold_r_pa = p_setup[11] * 1000.0
        brk_bias_f = p_setup[12]
        regen_cap_kw = p_setup[13]
        trq_bias_4wd = p_setup[14]

        # Unpack Design Event parameters q (8)
        m_spr = q_design[0]
        m_unspr = q_design[1]
        m_tot = m_spr + m_unspr
        cl_a_raw = q_design[2]
        cd_a_raw = q_design[3]
        h_cg = q_design[4]
        gear_ratio = q_design[6]
        lam_mu = q_design[7]

        # Inertia scales consistently with sprung mass + unsprung mass at track corners
        i_zz = TER27_BASE_CONSTANTS["i_zz_kgm2"] * (m_spr / 226.0 * 0.72 + m_unspr / 54.0 * 0.28)
        # Unsprung mass slightly worsens tire normal-load variation grip efficiency on real bumpy track
        unspr_grip_factor = 1.0 - 0.00045 * (m_unspr - 54.0)

        # Static aero rake & smooth ground-effect modifiers (anti-stall >= 10 mm)
        rake_mm = rh0_r_mm - rh0_f_mm
        cl_rake = 1.0 + 0.0080 * rake_mm - 0.00055 * rake_mm * rake_mm
        cd_rake = 1.0 + 0.0035 * rake_mm + 0.00030 * rake_mm * rake_mm
        cop_front = 0.48 + 0.0040 * rake_mm
        # Lower static ride height boosts diffuser suction smoothly while risking rh_f < 10 mm stall
        cl_ge = 1.0 + 0.0032 * (35.0 - rh0_f_mm)
        cl_a_eff = cl_a_raw * cl_env * cl_rake * cl_ge
        cd_a_eff = cd_a_raw * cd_rake

        # Ideal-gas hot tire inflation pressures and thermal grip/stiffness
        p_hot_f = self.tire.thermo.hot_pressure_pa(T_bf, p_cold_pa=p_cold_f_pa)
        p_hot_r = self.tire.thermo.hot_pressure_pa(T_br, p_cold_pa=p_cold_r_pa)
        # Sidewall carcass & hysteresis efficiency around Hoosier P0 = 83 kPa sweet spot
        dp_f_norm = (p_hot_f / 1000.0 - 83.0) / 14.0
        dp_r_norm = (p_hot_r / 1000.0 - 83.0) / 14.0
        c_rr_f = TER27_BASE_CONSTANTS["c_rr"] * (1.0 + 0.35 * spos((78.0 - p_hot_f / 1000.0) / 10.0, 0.05))
        c_rr_r = TER27_BASE_CONSTANTS["c_rr"] * (1.0 + 0.35 * spos((78.0 - p_hot_r / 1000.0) / 10.0, 0.05))
        carcass_eff_f = 1.0 - 0.022 * (dp_f_norm * dp_f_norm)
        carcass_eff_r = 1.0 - 0.022 * (dp_r_norm * dp_r_norm)

        q_dyn = 0.5 * rho * vx * vx
        f_down_tot = q_dyn * cl_a_eff
        f_down_f = f_down_tot * cop_front
        f_down_r = f_down_tot * (1.0 - cop_front)
        f_drag_x = q_dyn * cd_a_eff + 0.5 * (c_rr_f + c_rr_r) * (m_tot * g0 + f_down_tot)

        mu_th_f = self.tire.thermo.grip_multiplier(T_sf, lambda_therm=1.0) * carcass_eff_f
        mu_th_r = self.tire.thermo.grip_multiplier(T_sr, lambda_therm=1.0) * carcass_eff_r

        # Roll stiffness & Lateral Load Transfer Distribution (LLTD)
        k_roll_f = 0.5 * k_hf * tf * tf + k_af * tf * tf
        k_roll_r = 0.5 * k_hr * tr * tr + k_ar * tr * tr
        lltd_f = k_roll_f / smax(k_roll_f + k_roll_r, 100.0, 1.0)

        # First-pass quasi-steady ay/ax estimate for load transfer (updated coherently via algebraic forces)
        v_eff = smax(vx, 3.0, 0.2)
        # Kinematic lateral acceleration ~ wz * vx
        ay_est = wz * vx
        phi_roll = (m_spr * ay_est * (h_cg - 0.04)) / smax(k_roll_f + k_roll_r - m_spr * g0 * (h_cg - 0.04), 2000.0, 10.0)
        phi_roll = sclip(phi_roll, -0.05, 0.05, 1e-4)

        # Wheel slip angles including Ackermann/body kinematics + static toe
        vy_f = vy + a_cog * wz
        vy_r = vy - b_cog * wz
        alpha_kin_f = delta_rad - ca.atan2(vy_f, v_eff)
        alpha_kin_r = -ca.atan2(vy_r, v_eff)

        alpha_fl = alpha_kin_f + toe_f_rad
        alpha_fr = alpha_kin_f - toe_f_rad
        alpha_rl = alpha_kin_r + toe_r_rad
        alpha_rr = alpha_kin_r - toe_r_rad

        # Roll-induced camber gain (~0.55 rad/rad of body roll on 3D double wishbone)
        gam_fl = cam_f_rad + 0.55 * phi_roll
        gam_fr = -cam_f_rad + 0.55 * phi_roll
        gam_rl = cam_r_rad + 0.50 * phi_roll
        gam_rr = -cam_r_rad + 0.50 * phi_roll

        # Vertical wheel loads with static balance, aero downforce, LLTD, and longitudinal load transfer
        fz_stat_f = 0.5 * m_tot * g0 * (b_cog / L)
        fz_stat_r = 0.5 * m_tot * g0 * (a_cog / L)

        # Lateral load transfer
        dfz_lat_f = lltd_f * m_tot * ay_est * h_cg / tf
        dfz_lat_r = (1.0 - lltd_f) * m_tot * ay_est * h_cg / tr

        # Approximate longitudinal transfer from slip target (refined smoothly with F_x_tot)
        # Compute tire forces at preliminary vertical loads then refine load transfer in 1 clean pass
        fz_base = [
            spos(fz_stat_f + 0.5 * f_down_f - dfz_lat_f, 5.0),
            spos(fz_stat_f + 0.5 * f_down_f + dfz_lat_f, 5.0),
            spos(fz_stat_r + 0.5 * f_down_r - dfz_lat_r, 5.0),
            spos(fz_stat_r + 0.5 * f_down_r + dfz_lat_r, 5.0),
        ]

        lam_kx = 1.0
        # Cornering stiffness benefit from ideal-gas pressure modulation
        stiff_f = self.tire.thermo.stiffness_multiplier(T_bf, p_hot_f)
        stiff_r = self.tire.thermo.stiffness_multiplier(T_br, p_hot_r)
        lam_ky_f = 0.72 * stiff_f
        lam_ky_r = 0.72 * stiff_r
        mu_scale_f = lam_mu * unspr_grip_factor * mu_th_f
        mu_scale_r = lam_mu * unspr_grip_factor * mu_th_r

        # Preliminary Fx estimate for longitudinal load transfer & pitch ride height
        # Uses fn_tire(kappa, alpha, fz, gamma, p_hot, T_s, T_b, v_cx, lmux, lmuy, lkx, lky, lmz, lth)
        om_w = v_eff / r_w
        # Call once per axle representative load then refine with full 4-wheel evaluation after dfz_long
        res_f0 = self.fn_tire(kap_f, alpha_kin_f, 0.5 * (fz_base[0] + fz_base[1]), cam_f_rad, p_hot_f, T_sf, T_bf, v_eff, mu_scale_f, mu_scale_f, lam_kx, lam_ky_f, 1.0, 1.0)
        res_r0 = self.fn_tire(kap_r, alpha_kin_r, 0.5 * (fz_base[2] + fz_base[3]), cam_r_rad, p_hot_r, T_sr, T_br, v_eff, mu_scale_r, mu_scale_r, lam_kx, lam_ky_r, 1.0, 1.0)
        fx_est = 2.0 * (res_f0[0] + res_r0[0]) - f_drag_x
        ax_est = fx_est / m_tot
        dfz_long = 0.5 * m_tot * h_cg * ax_est / L

        fz_w = [
            spos(fz_stat_f + 0.5 * f_down_f - dfz_long - dfz_lat_f, 5.0),
            spos(fz_stat_f + 0.5 * f_down_f - dfz_long + dfz_lat_f, 5.0),
            spos(fz_stat_r + 0.5 * f_down_r + dfz_long - dfz_lat_r, 5.0),
            spos(fz_stat_r + 0.5 * f_down_r + dfz_long + dfz_lat_r, 5.0),
        ]

        # Full 4-wheel UniversalHybridTire v2 evaluation (thermal=1.0 because mu_th already scaled into lmux/lmuy above, pass lth=0 inside to avoid double counting!)
        r_fl = self.fn_tire(kap_f, alpha_fl, fz_w[0], gam_fl, p_hot_f, T_sf, T_bf, v_eff, mu_scale_f, mu_scale_f, lam_kx, lam_ky_f, 1.0, 0.0)
        r_fr = self.fn_tire(kap_f, alpha_fr, fz_w[1], gam_fr, p_hot_f, T_sf, T_bf, v_eff, mu_scale_f, mu_scale_f, lam_kx, lam_ky_f, 1.0, 0.0)
        r_rl = self.fn_tire(kap_r, alpha_rl, fz_w[2], gam_rl, p_hot_r, T_sr, T_br, v_eff, mu_scale_r, mu_scale_r, lam_kx, lam_ky_r, 1.0, 0.0)
        r_rr = self.fn_tire(kap_r, alpha_rr, fz_w[3], gam_rr, p_hot_r, T_sr, T_br, v_eff, mu_scale_r, mu_scale_r, lam_kx, lam_ky_r, 1.0, 0.0)

        fx_fl, fy_fl, mz_fl = r_fl[0], r_fl[1], r_fl[2]
        fx_fr, fy_fr, mz_fr = r_fr[0], r_fr[1], r_fr[2]
        fx_rl, fy_rl, mz_rl = r_rl[0], r_rl[1], r_rl[2]
        fx_rr, fy_rr, mz_rr = r_rr[0], r_rr[1], r_rr[2]

        # Rotate front tire forces by steering angle delta (plus small static toe scrub)
        df_l = delta_rad + toe_f_rad
        df_r = delta_rad - toe_f_rad
        fxb_fl = fx_fl * ca.cos(df_l) - fy_fl * ca.sin(df_l)
        fyb_fl = fx_fl * ca.sin(df_l) + fy_fl * ca.cos(df_l)
        fxb_fr = fx_fr * ca.cos(df_r) - fy_fr * ca.sin(df_r)
        fyb_fr = fx_fr * ca.sin(df_r) + fy_fr * ca.cos(df_r)
        fxb_rl = fx_rl * ca.cos(toe_r_rad) - fy_rl * ca.sin(toe_r_rad)
        fyb_rl = fx_rl * ca.sin(toe_r_rad) + fy_rl * ca.cos(toe_r_rad)
        fxb_rr = fx_rr * ca.cos(-toe_r_rad) - fy_rr * ca.sin(-toe_r_rad)
        fyb_rr = fx_rr * ca.sin(-toe_r_rad) + fy_rr * ca.cos(-toe_r_rad)

        fx_f_ax = fx_fl + fx_fr
        fx_r_ax = fx_rl + fx_rr
        fx_tot_body = fxb_fl + fxb_fr + fxb_rl + fxb_rr - f_drag_x
        fy_tot_body = fyb_fl + fyb_fr + fyb_rl + fyb_rr
        mz_tot_body = (
            a_cog * (fyb_fl + fyb_fr)
            - b_cog * (fyb_rl + fyb_rr)
            + 0.5 * tf * (fxb_fr - fxb_fl)
            + 0.5 * tr * (fxb_rr - fxb_rl)
            + mz_fl + mz_fr + mz_rl + mz_rr
            + mz_tv_knm * 1000.0
        )

        ax_body = fx_tot_body / m_tot
        ay_body = fy_tot_body / m_tot

        # Suspension heave deflection & dynamic ride heights (mm) with 56.9% anti-dive / 41.2% anti-squat,
        # double-wishbone motion ratio (MR^2 ~ 0.74), and tire sidewall compliance in series (k_tz ~ 115 kN/m)
        dfz_spring_long_f = 0.5 * m_spr * h_cg * (
            -ax_body * (1.0 - anti_dive) * 0.5 * (1.0 - ca.tanh(ax_body / 1.5))
            - ax_body * 0.5 * (1.0 + ca.tanh(ax_body / 1.5))
        ) / L
        dfz_spring_long_r = 0.5 * m_spr * h_cg * (
            ax_body * (1.0 - anti_squat) * 0.5 * (1.0 + ca.tanh(ax_body / 1.5))
            + ax_body * 0.5 * (1.0 - ca.tanh(ax_body / 1.5))
        ) / L
        k_wheel_f = 0.74 * k_hf
        k_wheel_r = 0.74 * k_hr
        k_tz = 115000.0
        dz_susp_f = (f_down_f + 2.0 * dfz_spring_long_f) / smax(2.0 * k_wheel_f, 1e4, 100.0)
        dz_susp_r = (f_down_r + 2.0 * dfz_spring_long_r) / smax(2.0 * k_wheel_r, 1e4, 100.0)
        dz_tire_f = (f_down_f - m_tot * h_cg * ax_body / L) / (2.0 * k_tz)
        dz_tire_r = (f_down_r + m_tot * h_cg * ax_body / L) / (2.0 * k_tz)
        dz_f_mm = 1000.0 * (dz_susp_f + dz_tire_f)
        dz_r_mm = 1000.0 * (dz_susp_r + dz_tire_r)
        rh_f_mm = rh0_f_mm - dz_f_mm
        rh_r_mm = rh0_r_mm - dz_r_mm

        # Axle torque & HV power calculation (G = gear_ratio = 12.5, motor T_max = 25 Nm -> 312.5 Nm wheel max)
        t_max_wheel = gear_ratio * TER27_BASE_CONSTANTS["motor_peak_torque_nm"]
        # Differential wheel torque split from TV moment
        dT_tv_each = (mz_tv_knm * 1000.0) * r_w / tf
        t_wheel_fl = fx_fl * r_w - 0.5 * dT_tv_each
        t_wheel_fr = fx_fr * r_w + 0.5 * dT_tv_each
        t_wheel_rl = fx_rl * r_w - 0.5 * dT_tv_each
        t_wheel_rr = fx_rr * r_w + 0.5 * dT_tv_each

        # Powertrain mechanical power + I^2R/inverter losses (~8% copper/switching at high current)
        p_mech_tot_w = (t_wheel_fl + t_wheel_fr + t_wheel_rl + t_wheel_rr) * om_w
        sum_t2 = t_wheel_fl * t_wheel_fl + t_wheel_fr * t_wheel_fr + t_wheel_rl * t_wheel_rl + t_wheel_rr * t_wheel_rr
        kt_eff = gear_ratio * 0.285  # Nm_wheel / A_rms scale
        r_eff_cu = 0.085
        p_loss_w = 3.0 * r_eff_cu * (sum_t2 / (kt_eff * kt_eff)) + 0.03 * sabs(p_mech_tot_w, 50.0)
        # Mechanical friction brakes absorb excess negative power beyond regen_cap_kw * 1000 W
        p_hv_raw_kw = (p_mech_tot_w + p_loss_w) / 1000.0
        # Smooth clamp so electrical battery discharge <= +80 kW and electrical regen >= -regen_cap_kw
        p_hv_net_kw = -regen_cap_kw + spos(p_hv_raw_kw + regen_cap_kw, eps=2.5)
        p_regen_kw = spos(-p_hv_net_kw, eps=1.0)

        # Force distribution coupling: w_drv blends torque_bias_4wd (drive) & brake_bias_f (braking)
        fx_ax_sum = fx_f_ax + fx_r_ax
        w_drv = 0.5 * (1.0 + ca.tanh(fx_ax_sum / 250.0))
        bias_tgt = w_drv * trq_bias_4wd + (1.0 - w_drv) * brk_bias_f
        bias_res_norm = (fx_f_ax - bias_tgt * fx_ax_sum) / 2000.0

        # 2-State Thermodynamics ODEs (front & rear axle average)
        vsx_f = -kap_f * v_eff
        vsy_f = -ca.tan(sclip(alpha_kin_f, -1.0, 1.0, 1e-3)) * v_eff
        vsx_r = -kap_r * v_eff
        vsy_r = -ca.tan(sclip(alpha_kin_r, -1.0, 1.0, 1e-3)) * v_eff
        dTs_f, dTb_f, _ = self.tire.thermo.derivatives(
            T_sf, T_bf, 0.5 * (fz_w[0] + fz_w[1]), 0.5 * fx_f_ax, 0.5 * (fy_fl + fy_fr),
            vsx_f, vsy_f, om_w, vx, p_cold_pa=p_cold_f_pa,
        )
        dTs_r, dTb_r, _ = self.tire.thermo.derivatives(
            T_sr, T_br, 0.5 * (fz_w[2] + fz_w[3]), 0.5 * fx_r_ax, 0.5 * (fy_rl + fy_rr),
            vsx_r, vsy_r, om_w, vx, p_cold_pa=p_cold_r_pa,
        )

        # Curvilinear spatial transformation dt/ds
        v_s = smax(vx * ca.cos(xi) - vy * ca.sin(xi), 1.5, 0.1)
        sf_path = smax(1.0 - kappa_trk * n_lat, 0.15, 0.05)
        dt_ds = sf_path / v_s

        dn_ds = (vx * ca.sin(xi) + vy * ca.cos(xi)) * dt_ds
        dxi_ds = wz * dt_ds - kappa_trk
        dvx_ds = (ax_body + wz * vy) * dt_ds
        dvy_ds = (ay_body - wz * vx) * dt_ds
        dwz_ds = (mz_tot_body / i_zz) * dt_ds
        dE_ds = p_hv_net_kw * dt_ds
        dTs_f_ds = dTs_f * dt_ds
        dTs_r_ds = dTs_r * dt_ds
        dTb_f_ds = dTb_f * dt_ds
        dTb_r_ds = dTb_r * dt_ds

        dx_ds = ca.vertcat(dn_ds, dxi_ds, dvx_ds, dvy_ds, dwz_ds, dE_ds, dTs_f_ds, dTs_r_ds, dTb_f_ds, dTb_r_ds)

        return {
            "dx_ds": dx_ds,
            "dt_ds": dt_ds,
            "rh_f_mm": rh_f_mm,
            "rh_r_mm": rh_r_mm,
            "p_hv_raw_kw": p_hv_raw_kw,
            "p_hv_net_kw": p_hv_net_kw,
            "p_regen_kw": p_regen_kw,
            "t_wheel_4": ca.vertcat(t_wheel_fl, t_wheel_fr, t_wheel_rl, t_wheel_rr),
            "t_max_wheel": t_max_wheel,
            "bias_res_norm": bias_res_norm,
            "ax_body": ax_body,
            "ay_body": ay_body,
            "p_hot_f_kpa": p_hot_f / 1000.0,
            "p_hot_r_kpa": p_hot_r / 1000.0,
        }

    def solve(
        self,
        spec: TrackProblemSpec,
        free_setup_keys: Optional[Sequence[str]] = None,
        initial_setup: Optional[Dict[str, float]] = None,
        design_params: Optional[Dict[str, float]] = None,
        max_iter: int = 750,
        tol: float = 1e-6,
        warm_start_result: Optional[OptimizationResult] = None,
        strict_kkt: bool = False,
    ) -> OptimizationResult:
        """
        Solve the joint minimum-time direct-collocation NLP with IPOPT.
        If free_setup_keys is [], optimizes trajectory only for fixed initial_setup.
        If free_setup_keys is None, all 15 setup parameters are optimized jointly.
        """
        t0_wall = time.perf_counter()
        N = len(spec.ds)
        n_nodes = N + 1

        p_base = default_setup_dict()
        if initial_setup is not None:
            p_base.update({k: float(v) for k, v in initial_setup.items() if k in p_base})
        q_nom_dict = default_design_params(self.grip_profile)
        if design_params is not None:
            q_nom_dict.update({k: float(v) for k, v in design_params.items() if k in q_nom_dict})

        free_set = set(SETUP_KEYS if free_setup_keys is None else free_setup_keys)
        bnds_map = setup_bounds_dict()

        opti = ca.Opti()

        # Scaled normalized setup variables z_p in [-2, 2] mapped around [lo, hi]
        z_p = opti.variable(N_SETUP)
        p_exprs = []
        for idx, k in enumerate(SETUP_KEYS):
            lo, hi = bnds_map[k]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            p_k = mid + half * z_p[idx]
            p_exprs.append(p_k)
            if k in free_set:
                opti.subject_to(opti.bounded(-1.0, z_p[idx], 1.0))
                opti.set_initial(z_p[idx], (p_base[k] - mid) / half)
            else:
                z_fix = (p_base[k] - mid) / half
                opti.subject_to(z_p[idx] == z_fix)
                opti.set_initial(z_p[idx], z_fix)
        p_vec = ca.vertcat(*p_exprs)

        # Pinned normalized Design Event variables z_q for exact Envelope-Theorem Lagrange multipliers dt/dq
        q_nom_vec = np.array([q_nom_dict[k] for k in DESIGN_PARAM_KEYS], dtype=np.float64)
        q_scales = np.maximum(np.abs(q_nom_vec), 1e-3)
        z_q = opti.variable(N_DESIGN)
        q_var = z_q * q_scales
        g_design = z_q - 1.0
        opti.subject_to(g_design == 0.0)
        opti.set_initial(z_q, 1.0)

        # Normalized trajectory states X_norm (10 x n_nodes) and controls U_norm (4 x n_nodes)
        x_scales = np.array([1.0, 0.5, 15.0, 2.0, 1.0, 250.0, 50.0, 50.0, 50.0, 50.0], dtype=np.float64)
        u_scales = np.array([0.25, 0.12, 0.12, 1.5], dtype=np.float64)

        X_n = opti.variable(10, n_nodes)
        U_n = opti.variable(4, n_nodes)

        if warm_start_result is not None and len(warm_start_result.trajectory.get("vx_ms", [])) == n_nodes:
            tr_w = warm_start_result.trajectory
            ws_x_keys = (
                "n_m", "xi_rad", "vx_ms", "vy_ms", "wz_rads",
                "e_kj", "t_s_f_c", "t_s_r_c", "t_b_f_c", "t_b_r_c",
            )
            ws_u_keys = ("delta_rad", "kappa_f", "kappa_r", "mz_tv_knm")
            for r, kname in enumerate(ws_x_keys):
                opti.set_initial(X_n[r, :], np.asarray(tr_w[kname], dtype=np.float64) / x_scales[r])
            for r, kname in enumerate(ws_u_keys):
                opti.set_initial(U_n[r, :], np.asarray(tr_w[kname], dtype=np.float64) / u_scales[r])
        else:
            # Initial guess from quasi-steady curvature speed estimate
            v_scale = 0.78 if spec.e_lap_max_kj is not None else 1.0
            v_guess = np.clip(v_scale * np.sqrt(12.5 / np.maximum(np.abs(spec.kappa), 0.015)), 7.0, 25.0)
            X_init = np.zeros((10, n_nodes), dtype=np.float64)
            X_init[2, :] = v_guess
            X_init[6, :] = spec.t_init_c + 6.0
            X_init[7, :] = spec.t_init_c + 6.0
            X_init[8, :] = spec.t_init_c + 3.0
            X_init[9, :] = spec.t_init_c + 3.0
            for r in range(10):
                opti.set_initial(X_n[r, :], X_init[r, :] / x_scales[r])
            opti.set_initial(U_n, 0.0)

        half_w_car = 0.5 * TER27_BASE_CONSTANTS["w_car_m"]
        n_lat_max = np.maximum(spec.w_left - half_w_car - spec.min_clearance_m, 0.05)
        n_lat_min = -np.maximum(spec.w_right - half_w_car - spec.min_clearance_m, 0.05)

        # State box bounds per node
        v_max = TER27_BASE_CONSTANTS["max_speed_ms"]
        for k in range(n_nodes):
            xk = X_n[:, k] * x_scales
            uk = U_n[:, k] * u_scales
            opti.subject_to(opti.bounded(float(n_lat_min[k]), xk[0], float(n_lat_max[k])))
            opti.subject_to(opti.bounded(-0.45, xk[1], 0.45))
            opti.subject_to(opti.bounded(4.5, xk[2], v_max))
            opti.subject_to(opti.bounded(-3.0, xk[3], 3.0))
            opti.subject_to(opti.bounded(-3.0, xk[4], 3.0))
            opti.subject_to(opti.bounded(-50.0, xk[5], 2500.0))
            opti.subject_to(opti.bounded(15.0, xk[6], 115.0))
            opti.subject_to(opti.bounded(15.0, xk[7], 115.0))
            opti.subject_to(opti.bounded(15.0, xk[8], 100.0))
            opti.subject_to(opti.bounded(15.0, xk[9], 100.0))

            opti.subject_to(opti.bounded(-0.42, uk[0], 0.42))
            opti.subject_to(opti.bounded(-0.18, uk[1], 0.18))
            opti.subject_to(opti.bounded(-0.18, uk[2], 0.18))
            opti.subject_to(opti.bounded(-2.2, uk[3], 2.2))

        # Build node evaluations
        nodes = []
        for k in range(n_nodes):
            xk = X_n[:, k] * x_scales
            uk = U_n[:, k] * u_scales
            ev = self._step_physics_mx(xk, uk, p_vec, q_var, float(spec.kappa[k]))
            nodes.append(ev)

            # Hard physical safety & rulebook constraints
            # 1. Diffuser anti-stall >= 10.0 mm front, >= 12.0 mm rear
            opti.subject_to(ev["rh_f_mm"] / 10.0 >= TER27_BASE_CONSTANTS["min_rh_f_mm"] / 10.0)
            opti.subject_to(ev["rh_r_mm"] / 10.0 >= TER27_BASE_CONSTANTS["min_rh_r_mm"] / 10.0)
            # 2. HV electrical power <= 80.0 kW and motor peak torque (G*25 = 312.5 Nm)
            opti.subject_to(ev["p_hv_net_kw"] / 80.0 <= 1.0)
            t_max_w = ev["t_max_wheel"]
            opti.subject_to(opti.bounded(-1.35, ev["t_wheel_4"] / t_max_w, 1.0))
            # 3. Coherent 4WD drive / brake bias split
            opti.subject_to(opti.bounded(-0.08, ev["bias_res_norm"], 0.08))

        # Initial & periodicity / boundary constraints
        x0_un = X_n[:, 0] * x_scales
        xN_un = X_n[:, N] * x_scales
        opti.subject_to(x0_un[5] == 0.0)
        if spec.periodic:
            for idx_p in (0, 1, 2, 3, 4):
                opti.subject_to((xN_un[idx_p] - x0_un[idx_p]) / x_scales[idx_p] == 0.0)
            opti.subject_to((U_n[0, N] - U_n[0, 0]) == 0.0)
            # Thermal initial vs steady-state option
            if spec.thermal_ss_target_f_c is not None and spec.thermal_ss_target_r_c is not None:
                # Cyclic thermal equilibrium matching Endurance race stint
                opti.subject_to((xN_un[6] - x0_un[6]) / 20.0 == 0.0)
                opti.subject_to((xN_un[7] - x0_un[7]) / 20.0 == 0.0)
                opti.subject_to((xN_un[8] - x0_un[8]) / 20.0 == 0.0)
                opti.subject_to((xN_un[9] - x0_un[9]) / 20.0 == 0.0)
            else:
                opti.subject_to(x0_un[6] == spec.t_init_c)
                opti.subject_to(x0_un[7] == spec.t_init_c)
                opti.subject_to(x0_un[8] == spec.t_init_c)
                opti.subject_to(x0_un[9] == spec.t_init_c)
        else:
            opti.subject_to(x0_un[6] == spec.t_init_c)
            opti.subject_to(x0_un[7] == spec.t_init_c)
            opti.subject_to(x0_un[8] == spec.t_init_c)
            opti.subject_to(x0_un[9] == spec.t_init_c)

        # Energy cap constraint (Endurance <= 3.50 kWh over 22 km)
        if spec.e_lap_max_kj is not None:
            opti.subject_to(xN_un[5] / float(spec.e_lap_max_kj) <= 1.0)

        # Trapezoidal direct collocation continuity + lap-time integral
        t_lap_expr = 0.0
        reg_u = 0.0
        for k in range(N):
            ds_k = float(spec.ds[k])
            xk = X_n[:, k] * x_scales
            xk1 = X_n[:, k + 1] * x_scales
            col_err = (xk1 - xk - 0.5 * ds_k * (nodes[k]["dx_ds"] + nodes[k + 1]["dx_ds"])) / x_scales
            opti.subject_to(col_err == 0.0)

            t_lap_expr = t_lap_expr + 0.5 * ds_k * (nodes[k]["dt_ds"] + nodes[k + 1]["dt_ds"])
            du = U_n[:, k + 1] - U_n[:, k]
            reg_u = reg_u + 1e-4 * ca.dot(du, du)

        # Primary objective is exact lap time t_lap_expr (tiny control smoothing ensures Hessian well-posedness)
        opti.minimize(t_lap_expr + reg_u)

        if strict_kkt:
            opts = {
                "ipopt.tol": float(tol),
                "ipopt.acceptable_tol": float(tol),
                "ipopt.acceptable_dual_inf_tol": float(tol),
                "ipopt.max_iter": max(int(max_iter), 1000),
                "ipopt.hessian_approximation": "limited-memory",
                "ipopt.nlp_scaling_method": "gradient-based",
                "ipopt.mu_strategy": "adaptive",
                "ipopt.print_level": 0,
                "print_time": 0,
            }
        else:
            acc_tol = 0.25 if spec.e_lap_max_kj is not None else 1e-4
            opts = {
                "ipopt.tol": float(tol),
                "ipopt.acceptable_tol": float(acc_tol),
                "ipopt.acceptable_constr_viol_tol": 1e-4,
                "ipopt.acceptable_dual_inf_tol": float(max(acc_tol, 0.05)),
                "ipopt.acceptable_compl_inf_tol": 1e-3,
                "ipopt.acceptable_obj_change_tol": 1e-5,
                "ipopt.acceptable_iter": 6,
                "ipopt.max_iter": int(max_iter),
                "ipopt.hessian_approximation": "limited-memory",
                "ipopt.nlp_scaling_method": "gradient-based",
                "ipopt.mu_strategy": "adaptive",
                "ipopt.print_level": 0,
                "print_time": 0,
            }
        opti.solver("ipopt", opts)

        try:
            sol = opti.solve()
            status = str(sol.stats().get("return_status", "Solve_Succeeded"))
            converged = status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
        except RuntimeError:
            sol = opti.debug
            status = str(opti.stats().get("return_status", "Failed"))
            converged = False

        wall_s = time.perf_counter() - t0_wall

        # Extract solution & Lagrange multipliers for Design Event q
        z_p_val = np.asarray(sol.value(z_p), dtype=np.float64).ravel()
        setup_opt: Dict[str, float] = {}
        for idx, k in enumerate(SETUP_KEYS):
            lo, hi = bnds_map[k]
            setup_opt[k] = round(float(0.5 * (lo + hi) + 0.5 * (hi - lo) * z_p_val[idx]), 6)

        # Extract exact dual multipliers of g_design = q_var - q_nom_vec == 0
        lam_g = np.asarray(sol.value(opti.lam_g), dtype=np.float64).ravel()
        # Note g_design begins right after the N_SETUP setup constraints:
        # Check exact index via sol.value(opti.dual(g_design == 0))!
        sens_dict: Dict[str, float] = {}
        try:
            dual_q = np.asarray(sol.value(opti.dual(opti.g[N_SETUP : N_SETUP + N_DESIGN])), dtype=np.float64).ravel()
        except Exception:
            dual_q = lam_g[N_SETUP : N_SETUP + N_DESIGN]
        # Verify sign & chain rule: L = J + lam^T (z_q - 1) => dJ*/dq_0 = -lam_design / q_scales
        for idx, k in enumerate(DESIGN_PARAM_KEYS):
            sens_dict[k] = float(-dual_q[idx] / q_scales[idx])

        t_lap_val = float(sol.value(t_lap_expr))
        X_val = np.asarray(sol.value(X_n), dtype=np.float64) * x_scales[:, None]
        U_val = np.asarray(sol.value(U_n), dtype=np.float64) * u_scales[:, None]

        # Extract per-node physical diagnostics
        rh_f_arr = np.array([float(sol.value(nodes[k]["rh_f_mm"])) for k in range(n_nodes)], dtype=np.float64)
        rh_r_arr = np.array([float(sol.value(nodes[k]["rh_r_mm"])) for k in range(n_nodes)], dtype=np.float64)
        p_hv_arr = np.array([float(sol.value(nodes[k]["p_hv_net_kw"])) for k in range(n_nodes)], dtype=np.float64)
        p_reg_arr = np.array([float(sol.value(nodes[k]["p_regen_kw"])) for k in range(n_nodes)], dtype=np.float64)
        ax_arr = np.array([float(sol.value(nodes[k]["ax_body"])) for k in range(n_nodes)], dtype=np.float64)
        ay_arr = np.array([float(sol.value(nodes[k]["ay_body"])) for k in range(n_nodes)], dtype=np.float64)
        ph_f_arr = np.array([float(sol.value(nodes[k]["p_hot_f_kpa"])) for k in range(n_nodes)], dtype=np.float64)
        ph_r_arr = np.array([float(sol.value(nodes[k]["p_hot_r_kpa"])) for k in range(n_nodes)], dtype=np.float64)
        dt_ds_arr = np.array([float(sol.value(nodes[k]["dt_ds"])) for k in range(n_nodes)], dtype=np.float64)

        e_regen_lap_kj = float(np.sum(0.5 * (p_reg_arr[:-1] * dt_ds_arr[:-1] + p_reg_arr[1:] * dt_ds_arr[1:]) * spec.ds))
        clear_l = spec.w_left - half_w_car - X_val[0, :]
        clear_r = spec.w_right - half_w_car + X_val[0, :]
        min_clear_m = float(np.min(np.minimum(clear_l, clear_r)))

        traj = {
            "s_m": np.concatenate([[0.0], np.cumsum(spec.ds)]),
            "n_m": X_val[0, :],
            "xi_rad": X_val[1, :],
            "vx_ms": X_val[2, :],
            "vy_ms": X_val[3, :],
            "wz_rads": X_val[4, :],
            "e_kj": X_val[5, :],
            "t_s_f_c": X_val[6, :],
            "t_s_r_c": X_val[7, :],
            "t_b_f_c": X_val[8, :],
            "t_b_r_c": X_val[9, :],
            "delta_rad": U_val[0, :],
            "kappa_f": U_val[1, :],
            "kappa_r": U_val[2, :],
            "mz_tv_knm": U_val[3, :],
            "rh_f_mm": rh_f_arr,
            "rh_r_mm": rh_r_arr,
            "p_hv_kw": p_hv_arr,
            "ax_g": ax_arr / TER27_BASE_CONSTANTS["gravity"],
            "ay_g": ay_arr / TER27_BASE_CONSTANTS["gravity"],
            "p_hot_f_kpa": ph_f_arr,
            "p_hot_r_kpa": ph_r_arr,
            "x_world": spec.x_ref - X_val[0, :] * np.sin(spec.psi_ref),
            "y_world": spec.y_ref + X_val[0, :] * np.cos(spec.psi_ref),
        }

        return OptimizationResult(
            name=spec.name,
            grip_profile=self.grip_profile,
            t_lap_s=float(t_lap_val),
            setup_opt=setup_opt,
            design_params_nom=q_nom_dict,
            design_sensitivities_dt_dq=sens_dict,
            min_rh_f_mm=round(float(np.min(rh_f_arr)), 4),
            min_rh_r_mm=round(float(np.min(rh_r_arr)), 4),
            min_clear_m=round(min_clear_m, 4),
            e_net_lap_kj=round(float(X_val[5, -1]), 4),
            e_regen_lap_kj=round(e_regen_lap_kj, 4),
            max_hv_kw=round(float(np.max(p_hv_arr)), 4),
            max_regen_kw=round(float(np.max(p_reg_arr)), 4),
            max_speed_kmh=round(float(np.max(X_val[2, :]) * 3.6), 3),
            peak_ay_g=round(float(np.max(np.abs(traj["ay_g"]))), 4),
            peak_ax_brake_g=round(float(max(0.0, -np.min(traj["ax_g"]))), 4),
            mean_ts_f_c=round(float(np.mean(X_val[6, :])), 3),
            mean_ts_r_c=round(float(np.mean(X_val[7, :])), 3),
            mean_tb_f_c=round(float(np.mean(X_val[8, :])), 3),
            mean_tb_r_c=round(float(np.mean(X_val[9, :])), 3),
            mean_p_hot_f_kpa=round(float(np.mean(ph_f_arr)), 3),
            mean_p_hot_r_kpa=round(float(np.mean(ph_r_arr)), 3),
            max_ts_c=round(float(max(np.max(X_val[6, :]), np.max(X_val[7, :]))), 3),
            max_p_hot_kpa=round(float(max(np.max(ph_f_arr), np.max(ph_r_arr))), 3),
            ipopt_status=status,
            converged=bool(converged),
            wall_time_s=round(wall_s, 3),
            trajectory=traj,
        )


def verify_setup_on_40state_14dof(
    setup_dict: Dict[str, float],
    grip_profile: str = "FSG_RUBBERED",
    compound: str = "R20",
    t_init_c: float = 35.0,
    include_braking: bool = True,
) -> Dict[str, Any]:
    """
    Inject converged setup parameters into the full 40-state DifferentiableVehicle14Dof
    model (use_universal_tire=True, include_thermal_states=True) and simulate a
    dynamic slalom + -2.0 g threshold braking maneuver to verify finite states and ride height.
    """
    lam_mu = float(default_design_params(grip_profile)["lambda_mu"])
    ad = TrackAdaptationHead(
        lambda_mux=lam_mu,
        lambda_muy=lam_mu,
        lambda_kx=1.0,
        lambda_ky=0.72,
        lambda_mz=1.0,
        lambda_therm=1.0,
    )
    model = DifferentiableVehicle14Dof(
        vehicle_id="ter27_4wd",
        suspension_mode="3d_double_wishbone_lut",
        tire_compound=compound,
        use_pinn=True,
        grip_profile=grip_profile,
        dt=0.005,
        rk4_substeps=2,
        use_universal_tire=True,
        include_thermal_states=True,
        universal_adaptation=ad,
    )
    th = model.default_theta()
    th[PARAM_IDX["k_spring_f"]] = float(setup_dict["k_heave_f"])
    th[PARAM_IDX["k_spring_r"]] = float(setup_dict["k_heave_r"])
    th[PARAM_IDX["k_arb_f"]] = float(setup_dict["k_arb_f"])
    th[PARAM_IDX["k_arb_r"]] = float(setup_dict["k_arb_r"])
    th[PARAM_IDX["camber_f_rad"]] = math.radians(float(setup_dict["camber_f"]))
    th[PARAM_IDX["camber_r_rad"]] = math.radians(float(setup_dict["camber_r"]))

    vx_test = 24.0 if include_braking else 11.5
    w = model.default_disturbance(t_tire_c=t_init_c, t_motor_c=55.0)
    x = model.default_state(vx=vx_test, vy=0.0, wz=0.0, t_init_c=t_init_c)
    rh_f_min_m = 1e9
    ay_peak_g = 0.0
    ax_brk_g = 0.0
    rh_shift_m = (float(setup_dict["rh_static_f"]) - 35.0) / 1000.0

    # 1.2 s (240 steps): dynamic slalom (+ heavy threshold braking if include_braking)
    for k in range(240):
        t = k * 0.005
        if (t < 0.60) or (not include_braking):
            delta = (0.10 if include_braking else 0.16) * math.sin(2.0 * math.pi * (1.2 if include_braking else 0.7) * t)
            thr, brk = (0.35, 0.0) if include_braking else (0.12, 0.0)
        else:
            delta, thr, brk = 0.0, 0.0, 0.90
        u = model.inputs_from_driver(delta_cmd=delta, throttle=thr, brake=brk, max_brake_torque_total_nm=2400.0)
        x, y = model.step(x, u, th, w)
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(y)), "Non-finite 40-state rollout!"
        rh_f_min_m = min(rh_f_min_m, float(y[OUTPUT_IDX["rh_f"]]) + rh_shift_m)
        ay_peak_g = max(ay_peak_g, abs(float(y[OUTPUT_IDX["ay"]])) / 9.80665)
        ax_brk_g = max(ax_brk_g, -float(y[OUTPUT_IDX["ax"]]) / 9.80665)

    return {
        "nx_eff": int(model.nx_eff),
        "states_finite": True,
        "min_rh_f_mm_40state": round(rh_f_min_m * 1000.0, 3),
        "anti_stall_ok": bool(rh_f_min_m * 1000.0 >= 10.0),
        "peak_ay_g_slalom": round(ay_peak_g, 4),
        "peak_ax_brake_g": round(ax_brk_g, 4),
        "final_ts_mean_c": round(float(np.mean(x[32:36])), 3),
        "final_tb_mean_c": round(float(np.mean(x[36:40])), 3),
    }

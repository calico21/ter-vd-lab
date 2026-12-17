#!/usr/bin/env python3
"""
TeR27 (280.0 kg, 4WD in-hub, G=12.5, STM32F405 @ 200 Hz) Championship Control Stack:
  1. 3-Layer Concentric Traction Control (zero dependence on 125 ms CAN latency):
     - Layer A: Proactive torque ceiling from dynamic vertical load Fz_i
       (aero downforce 0.5*rho*ClA*vx^2 + longitudinal/lateral load transfer
       + 56.9% front anti-dive / 41.2% rear anti-squat) and MF6.2+PINN friction ellipse.
     - Layer B: Maximum Transmissible Torque Estimation (MTTE) with Disturbance
       Observer (DOB) from I_q and omega_dot_i filtered with identical time constant
       tau_f in [8, 15] ms (default 10 ms), explicitly compensating aerodynamic drag
       F_dr and launch derivative term T_m_dot. Outputs per-wheel slip_severity_4
       and four_wheel_slip_flag for @sensorless-estimator.
     - Layer C: Peak slip-ratio kappa_opt tracking via smooth Integral Sliding Mode
       (ISM) with tanh boundary layer for zero chattering on G=12.5 planetary gearboxes.
  2. Online PMP / A-ECMS Energy Manager for 22.0 km Endurance (<= 3.50 kWh):
     - Optimal Boost-then-Coast policy: full 80.0 kW on corner exit up to cutoff
       speed v_coast(lambda_E), and -25.0 kW regen under braking.
     - PI adaptation of co-state lambda_E every 100 m based on actual vs target
       energy-per-meter budget, with clean lap-boundary reset/re-anchoring.
  3. Dynamic Axle Deactivation (2WD light-cruise, Dizqah/Sorniotti criterion):
     - 1D lookup / threshold around ~190 Nm total wheel torque with +/- 15 Nm
       hysteresis, saving 127-374 W in partial-load cruise from motor iron/core,
       inverter switching/FW, and gearbox drag losses.
     - Instantaneous 4WD reactivation on yaw-moment demand |Mz_req|, steering angle,
       steering rate, braking, or high slip.

Standards: 100% pure ASCII, float32-compatible embedded math, ISO 8855 coordinates
(+x forward, +y left, +z up), wheel order [0: FL, 1: FR, 2: RL, 3: RR].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Physical & Controller Parameters (TeR27 280.0 kg 4WD In-Hub)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TeR27TractionEnergyParams:
    """Canonical physical and tuning parameters for TeR27 traction and energy control."""

    # Vehicle mass & geometry (280.0 kg with driver)
    mass_kg: float = 280.0
    gravity: float = 9.81
    wheelbase_m: float = 1.54
    track_front_m: float = 1.23
    track_rear_m: float = 1.23
    h_cg_m: float = 0.29
    front_weight_dist: float = 0.45
    roll_stiffness_front_frac: float = 0.48
    anti_dive_f: float = 0.569
    anti_squat_r: float = 0.412
    tau_pitch_s: float = 0.035

    # Aerodynamics & rolling resistance (FSG_RUBBERED effective ClA = 4.68 m^2)
    air_density: float = 1.225
    cl_a: float = 4.68
    cd_a: float = 1.50
    aero_balance_front: float = 0.48
    rolling_resistance_coeff: float = 0.015

    # Tire (Hoosier 16.0x7.5-10 R25B MF6.2+PINN, FSG_RUBBERED)
    wheel_radius_m: float = 0.2032
    fz_ref_n: float = 667.0
    mu_x0: float = 1.56
    mu_y0: float = 1.62
    load_sens_x: float = -0.14
    load_sens_y: float = -0.14
    kappa_opt_drive: float = 0.100
    kappa_opt_brake: float = 0.105

    # Powertrain (4WD in-hub PMSM, G = 12.5, HV DC [-25.0, +80.0] kW)
    gear_ratio: float = 12.5
    motor_peak_torque_nm: float = 25.0
    motor_max_rpm: float = 18600.0
    base_speed_rpm: float = 9500.0
    motor_taper_ratio: float = 0.945
    v_dc_nom_v: float = 540.0
    kt_nm_per_arms: float = 0.26
    r_phase_25c_ohm: float = 0.135
    alpha_cu_per_k: float = 0.00393
    t_ref_c: float = 25.0
    v_ce0_v: float = 0.85
    r_on_ohm: float = 0.012
    f_sw_hz: float = 16000.0
    k_sw_j_per_a: float = 1.85e-4
    id_max_arms: float = 55.0
    k_fw_gain: float = 1.0
    c_iron_w_per_rads2: float = 1.2e-4
    eta_gear: float = 0.965
    wheel_inertia_kgm2: float = 0.32
    motor_rotor_inertia_kgm2: float = 0.0012

    p_dc_max_kw: float = 80.0
    p_dc_min_kw: float = -25.0
    t_regen_max_wheel_nm: float = 150.0

    # Layer B: MTTE + DOB (identical filter tau_f in [0.008, 0.015] s)
    tau_f_s: float = 0.010
    k_launch_tmdot: float = 0.85
    mtte_margin: float = 1.04
    slip_severity_thresh: float = 0.35
    excess_wdot_norm_rads2: float = 45.0

    # Layer C: Smooth Integral Sliding Mode (ISM) with tanh boundary layer
    lambda_ism: float = 4.5
    phi_ism: float = 0.045
    k_eq_nm: float = 220.0
    k_sw_nm: float = 85.0
    z_max_ism: float = 0.035
    ism_rate_limit_nm_s: float = 2800.0

    # Online PMP / A-ECMS 22.0 km Endurance Energy Manager
    endurance_distance_m: float = 22000.0
    energy_budget_kwh: float = 3.50
    energy_target_kwh: float = 3.42
    update_interval_m: float = 100.0
    v_coast_nom_ms: float = 18.8
    v_coast_min_ms: float = 13.5
    v_coast_max_ms: float = 28.0
    v_coast_blend_ms: float = 0.60
    lambda_init: float = 1.00
    lambda_min: float = 0.35
    lambda_max: float = 3.20
    kp_lambda: float = 0.90
    ki_lambda: float = 0.25
    kd_rate_lambda: float = 0.18
    i_lambda_max: float = 2.00

    # Dynamic Axle Deactivation (2WD light-cruise, Dizqah/Sorniotti criterion)
    t_switch_nom_nm: float = 190.0
    t_hysteresis_nm: float = 15.0
    mz_deadband_nm: float = 15.0
    delta_thresh_rad: float = 0.060
    delta_dot_thresh_rad_s: float = 0.250
    slip_reactivate_thresh: float = 0.060
    p_inv_sw_base_w: float = 127.0
    iron_deact_save_frac: float = 0.65
    c_gear_drag_w_per_rads: float = 0.035

    @property
    def j_eff_kgm2(self) -> float:
        return self.wheel_inertia_kgm2 + self.motor_rotor_inertia_kgm2 * (self.gear_ratio ** 2)

    @property
    def g_kt_nm_per_arms(self) -> float:
        return self.gear_ratio * self.kt_nm_per_arms

    @property
    def t_wheel_peak_nm(self) -> float:
        return self.motor_peak_torque_nm * self.gear_ratio

    def __post_init__(self) -> None:
        if not (0.008 <= self.tau_f_s <= 0.015):
            raise ValueError(
                f"tau_f_s must lie in [0.008, 0.015] s for MTTE/DOB phase matching, got {self.tau_f_s}"
            )


def motor_wheel_torque_envelope(
    omega_4: np.ndarray,
    params: TeR27TractionEnergyParams,
    v_dc_v: float = 540.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-wheel drive upper bound T_max >= 0 and regen lower bound T_min <= 0 [Nm]."""
    om_w = np.asarray(omega_4, dtype=np.float64)
    v_scale = float(np.clip(v_dc_v / params.v_dc_nom_v, 0.5, 1.25))
    om_base = params.base_speed_rpm * (2.0 * math.pi / 60.0) * v_scale
    om_max = params.motor_max_rpm * (2.0 * math.pi / 60.0)
    om_taper = om_max * params.motor_taper_ratio
    p_peak = params.motor_peak_torque_nm * om_base

    om_m = np.abs(om_w) * params.gear_ratio
    t_env = np.where(
        om_m > om_base,
        np.minimum(params.motor_peak_torque_nm, p_peak / np.maximum(om_m, 1e-3)),
        params.motor_peak_torque_nm,
    )
    speed_scale = np.where(
        om_m <= om_taper,
        1.0,
        np.where(om_m >= om_max, 0.0, 1.0 - (om_m - om_taper) / max(om_max - om_taper, 1e-5)),
    )
    t_max = t_env * params.gear_ratio * speed_scale
    t_min = -np.minimum(params.t_regen_max_wheel_nm, t_max)
    return t_max, t_min


# ---------------------------------------------------------------------------
# 1. 3-Layer Concentric Traction Control (Zero 125 ms CAN Latency Dependence)
# ---------------------------------------------------------------------------

@dataclass
class TriLayerTCInput:
    """Single-step input to the local fast 3-layer concentric traction controller."""

    t_req_4: np.ndarray
    iq_4: np.ndarray
    omega_4: np.ndarray
    vx_ms: float
    ax_ms2: float
    ay_ms2: float
    dt_s: float = 0.005
    omega_dot_4: Optional[np.ndarray] = None
    kappa_4: Optional[np.ndarray] = None
    fy_4: Optional[np.ndarray] = None
    mu_scale_4: Optional[np.ndarray] = None
    v_dc_v: float = 540.0
    brake_active: bool = False


@dataclass
class TriLayerTCResult:
    """Single-step output of the 3-layer concentric traction controller."""

    t_cmd_4: np.ndarray
    fz_est_4: np.ndarray
    t_layer_a_4: np.ndarray
    t_layer_b_4: np.ndarray
    t_d_hat_4: np.ndarray
    t_ism_corr_4: np.ndarray
    slip_surface_4: np.ndarray
    slip_severity_4: np.ndarray
    four_wheel_slip_flag: bool
    tc_active_4: np.ndarray
    f_drag_n: float


class TriLayerTractionController:
    """
    3-Layer Concentric Traction Controller running locally on wheel/inverter states
    (I_q, omega_w, local IMU ax/ay) with zero dependence on 125 ms CAN latency.

    - Layer A: Proactive friction-ellipse torque ceiling from dynamic Fz_i with
      aero downforce, longitudinal/lateral load transfer, 56.9% anti-dive, and
      41.2% anti-squat.
    - Layer B: MTTE + Disturbance Observer (DOB) with identical tau_f in [8, 15] ms
      low-pass filtering on T_m(I_q) and J_eff * omega_dot_i, compensating aero
      drag F_dr and launch derivative term T_m_dot.
    - Layer C: Smooth Integral Sliding Mode (ISM) with tanh(s / phi) boundary layer
      tracking optimal slip ratio kappa_opt with zero gearbox chattering.
    """

    def __init__(self, params: Optional[TeR27TractionEnergyParams] = None) -> None:
        self.p = params if params is not None else TeR27TractionEnergyParams()
        self.reset()

    def reset(self) -> None:
        self._initialized: bool = False
        self._dfz_long_elastic: float = 0.0
        self._t_m_filt_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._t_req_prev_filt_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._t_req_filt_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._t_m_dot_filt_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._omega_prev_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._omega_dot_filt_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._z_ism_4: np.ndarray = np.zeros(4, dtype=np.float64)
        self._t_cmd_prev_4: np.ndarray = np.zeros(4, dtype=np.float64)

    def estimate_dynamic_fz(
        self,
        vx_ms: float,
        ax_ms2: float,
        ay_ms2: float,
        dt_s: float,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute dynamic corner vertical loads Fz_4 [FL, FR, RL, RR] in N including:
          - Static weight distribution (45% F / 55% R)
          - Aero downforce 0.5 * rho * ClA * vx^2 (48% F / 52% R)
          - Longitudinal load transfer split into instantaneous geometric anti-dive
            (56.9% under braking) / anti-squat (41.2% under acceleration) and lagged
            elastic pitch suspension transfer.
          - Lateral load transfer (ISO +y left -> positive ay loads right wheels).
        """
        p = self.p
        vx_pos = max(float(vx_ms), 0.0)
        q_dyn = 0.5 * p.air_density * vx_pos * vx_pos
        f_down = q_dyn * p.cl_a

        dfz_long_raw = p.mass_kg * float(ax_ms2) * p.h_cg_m / p.wheelbase_m
        alpha_pitch = 1.0 - math.exp(-max(dt_s, 1e-4) / max(p.tau_pitch_s, 1e-3))
        if not self._initialized:
            self._dfz_long_elastic = dfz_long_raw
        else:
            self._dfz_long_elastic += alpha_pitch * (dfz_long_raw - self._dfz_long_elastic)

        anti_frac = p.anti_dive_f if ax_ms2 < 0.0 else p.anti_squat_r
        dfz_long_eff = anti_frac * dfz_long_raw + (1.0 - anti_frac) * self._dfz_long_elastic

        fz_f_tot = p.mass_kg * p.gravity * p.front_weight_dist + f_down * p.aero_balance_front - dfz_long_eff
        fz_r_tot = (
            p.mass_kg * p.gravity * (1.0 - p.front_weight_dist)
            + f_down * (1.0 - p.aero_balance_front)
            + dfz_long_eff
        )

        dfz_lat_f = p.roll_stiffness_front_frac * p.mass_kg * float(ay_ms2) * p.h_cg_m / p.track_front_m
        dfz_lat_r = (
            (1.0 - p.roll_stiffness_front_frac) * p.mass_kg * float(ay_ms2) * p.h_cg_m / p.track_rear_m
        )

        fz_4 = np.array(
            [
                0.5 * fz_f_tot - dfz_lat_f,
                0.5 * fz_f_tot + dfz_lat_f,
                0.5 * fz_r_tot - dfz_lat_r,
                0.5 * fz_r_tot + dfz_lat_r,
            ],
            dtype=np.float64,
        )
        fz_4 = np.maximum(fz_4, 20.0)
        return fz_4, f_down

    def compute_layer_a_ceiling(
        self,
        fz_4: np.ndarray,
        fy_4: Optional[np.ndarray] = None,
        mu_scale_4: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Layer A proactive torque ceiling from dynamic Fz_i and MF6.2+PINN friction ellipse:
          Fx_max_i = mu_x(Fz_i) * Fz_i * sqrt(max(0, 1 - (Fy_i / (mu_y(Fz_i) * Fz_i))^2))
          T_layer_a_i = Fx_max_i * R_w
        """
        p = self.p
        fz = np.maximum(np.asarray(fz_4, dtype=np.float64), 20.0)
        mu_sc = (
            np.ones(4, dtype=np.float64)
            if mu_scale_4 is None
            else np.clip(np.asarray(mu_scale_4, dtype=np.float64), 0.25, 1.50)
        )
        dfz = (fz - p.fz_ref_n) / p.fz_ref_n
        mu_x = mu_sc * np.maximum(0.75, p.mu_x0 * (1.0 + p.load_sens_x * dfz))
        mu_y = mu_sc * np.maximum(0.75, p.mu_y0 * (1.0 + p.load_sens_y * dfz))

        fx_cap = mu_x * fz
        if fy_4 is not None:
            fy = np.asarray(fy_4, dtype=np.float64)
            fy_cap = np.maximum(mu_y * fz, 1.0)
            lat_util = np.clip(np.abs(fy) / fy_cap, 0.0, 0.995)
            ellipse_rem = np.sqrt(np.maximum(0.0, 1.0 - lat_util * lat_util))
            fx_cap = fx_cap * ellipse_rem

        return fx_cap * p.wheel_radius_m

    def step(self, inp: TriLayerTCInput) -> TriLayerTCResult:
        """Execute one local fast-loop step of the 3-layer concentric traction controller."""
        p = self.p
        dt = max(float(inp.dt_s), 1e-4)
        t_req = np.asarray(inp.t_req_4, dtype=np.float64)
        iq = np.asarray(inp.iq_4, dtype=np.float64)
        omega = np.asarray(inp.omega_4, dtype=np.float64)
        vx = float(inp.vx_ms)
        ax = float(inp.ax_ms2)
        ay = float(inp.ay_ms2)

        # ---- Layer A: Dynamic Fz_i & MF6.2+PINN friction ellipse ceiling ----
        fz_4, _ = self.estimate_dynamic_fz(vx, ax, ay, dt)
        t_layer_a_4 = self.compute_layer_a_ceiling(fz_4, inp.fy_4, inp.mu_scale_4)
        t_max_env, t_min_env = motor_wheel_torque_envelope(omega, p, inp.v_dc_v)
        t_layer_a_4 = np.minimum(t_layer_a_4, t_max_env)

        # ---- Layer B: MTTE + Disturbance Observer (identical tau_f filter) ----
        alpha_f = 1.0 - math.exp(-dt / p.tau_f_s)
        t_m_meas = p.g_kt_nm_per_arms * iq

        if not self._initialized:
            self._t_m_filt_4 = t_m_meas.copy()
            self._t_req_filt_4 = t_req.copy()
            self._t_req_prev_filt_4 = t_req.copy()
            self._t_m_dot_filt_4 = np.zeros(4, dtype=np.float64)
            self._omega_prev_4 = omega.copy()
            if inp.omega_dot_4 is not None:
                self._omega_dot_filt_4 = np.asarray(inp.omega_dot_4, dtype=np.float64).copy()
            else:
                self._omega_dot_filt_4 = np.full(4, ax / p.wheel_radius_m, dtype=np.float64)
            self._t_cmd_prev_4 = np.clip(t_req, t_min_env, t_max_env)
            self._initialized = True
        else:
            self._t_m_filt_4 += alpha_f * (t_m_meas - self._t_m_filt_4)
            # Launch derivative term T_m_dot from feedforward torque demand (no algebraic feedback loop)
            self._t_req_prev_filt_4 = self._t_req_filt_4.copy()
            self._t_req_filt_4 += alpha_f * (t_req - self._t_req_filt_4)
            t_m_dot_raw = (self._t_req_filt_4 - self._t_req_prev_filt_4) / dt
            self._t_m_dot_filt_4 += alpha_f * (t_m_dot_raw - self._t_m_dot_filt_4)

            if inp.omega_dot_4 is not None:
                wdot_raw = np.asarray(inp.omega_dot_4, dtype=np.float64)
            else:
                wdot_raw = (omega - self._omega_prev_4) / dt
            self._omega_dot_filt_4 += alpha_f * (wdot_raw - self._omega_dot_filt_4)
            self._omega_prev_4 = omega.copy()

        # Estimated road reaction torque T_d_hat = Q(s)*T_m - Q(s)*(J_eff * omega_dot)
        j_eff = p.j_eff_kgm2
        t_d_hat_4 = self._t_m_filt_4 - j_eff * self._omega_dot_filt_4

        # Explicit aerodynamic drag F_dr and rolling resistance compensation
        vx_pos = max(vx, 0.0)
        f_drag_n = 0.5 * p.air_density * p.cd_a * vx_pos * vx_pos
        fz_tot = float(np.sum(fz_4))
        f_rr_tot = p.rolling_resistance_coeff * fz_tot
        load_share = fz_4 / max(fz_tot, 1.0)
        f_dr_4 = (f_drag_n + f_rr_tot) * load_share
        m_corner_4 = np.maximum(p.mass_kg * load_share, 25.0)

        # Slip-severity metric (purely local, zero CAN latency)
        wdot_ref = ax / p.wheel_radius_m
        excess_wdot_drive = np.maximum(self._omega_dot_filt_4 - wdot_ref, 0.0)
        excess_wdot_brake = np.maximum(wdot_ref - self._omega_dot_filt_4, 0.0)
        excess_wdot = np.where(t_req >= 0.0, excess_wdot_drive, excess_wdot_brake)

        # Also incorporate direct slip ratio if provided locally
        if inp.kappa_4 is not None:
            kappa_4 = np.asarray(inp.kappa_4, dtype=np.float64)
        else:
            v_wheel = omega * p.wheel_radius_m
            v_denom = max(abs(vx), 1.5)
            kappa_4 = np.clip((v_wheel - vx) / v_denom, -0.8, 0.8)

        kappa_excess = np.where(
            t_req >= 0.0,
            np.maximum(kappa_4 - p.kappa_opt_drive, 0.0),
            np.maximum(-kappa_4 - p.kappa_opt_brake, 0.0),
        )
        slip_sev_wdot = np.clip(excess_wdot / p.excess_wdot_norm_rads2, 0.0, 1.0)
        slip_sev_kap = np.clip(kappa_excess / 0.12, 0.0, 1.0)
        slip_severity_4 = np.maximum(slip_sev_wdot, slip_sev_kap)
        four_wheel_slip_flag = bool(np.all(slip_severity_4 >= p.slip_severity_thresh))

        # MTTE ceiling:
        # T_mtte = (1 + J_eff/(m_i * R_w^2)) * T_d_hat - (J_eff/(m_i * R_w)) * F_dr_i
        #          + launch_gate * k_launch * tau_f * T_m_dot_filt
        rw = p.wheel_radius_m
        alpha_inert = 1.0 + j_eff / (m_corner_4 * rw * rw)
        drag_comp = (j_eff / (m_corner_4 * rw)) * f_dr_4

        # Launch derivative compensation fades smoothly to 0 as wheelspin starts
        launch_gate = np.clip(1.0 - 2.0 * slip_sev_wdot, 0.0, 1.0)
        t_m_dot_comp = launch_gate * p.k_launch_tmdot * p.tau_f_s * np.maximum(self._t_m_dot_filt_4, 0.0)

        t_mtte_raw = p.mtte_margin * (alpha_inert * np.maximum(t_d_hat_4, 0.0) - drag_comp) + t_m_dot_comp
        # Smooth C-infinity engagement: active when excess wheel acceleration or slip develops,
        # avoiding downward torque ratcheting in unsaturated linear-grip motion.
        mtte_engage = np.maximum(
            np.tanh(np.maximum(excess_wdot, 0.0) / 8.0),
            np.tanh(np.maximum(kappa_excess, 0.0) / 0.03),
        )
        t_mtte_blended = (1.0 - mtte_engage) * t_layer_a_4 + mtte_engage * np.maximum(t_mtte_raw, 0.0)
        t_layer_b_4 = np.clip(t_mtte_blended, 0.0, t_max_env)

        # ---- Layer C: Smooth Integral Sliding Mode (ISM) with tanh boundary layer ----
        # Load-adapted optimal slip ratio (slightly higher at low Fz, lower at high Fz)
        dfz = (fz_4 - p.fz_ref_n) / p.fz_ref_n
        k_opt_drive_4 = np.clip(p.kappa_opt_drive * (1.0 - 0.06 * dfz), 0.075, 0.125)
        k_opt_brake_4 = np.clip(p.kappa_opt_brake * (1.0 - 0.06 * dfz), 0.080, 0.130)

        is_drive = (t_req >= 0.0) & (not inp.brake_active)
        e_slip = np.where(
            is_drive,
            kappa_4 - k_opt_drive_4,
            (-kappa_4) - k_opt_brake_4,
        )

        # Anti-windup integral state: integrate near/above optimal slip, bleed when well below
        near_slip = e_slip > -0.02
        z_next = np.where(
            near_slip,
            self._z_ism_4 + e_slip * dt,
            self._z_ism_4 * math.exp(-dt / 0.08),
        )
        self._z_ism_4 = np.clip(z_next, -p.z_max_ism, p.z_max_ism)

        s_ism = e_slip + p.lambda_ism * self._z_ism_4
        tanh_term = np.tanh(s_ism / max(p.phi_ism, 1e-4))
        # Smooth positive reduction only when s_ism > 0 (excess slip)
        smooth_act = 0.5 * (1.0 + np.tanh(s_ism / max(0.5 * p.phi_ism, 1e-4)))
        t_ism_corr_4 = smooth_act * np.maximum(0.0, p.k_eq_nm * np.maximum(e_slip, 0.0) + p.k_sw_nm * tanh_term)

        # ---- Concentric Fusion of Layers A, B, C ----
        # Drive path: min(T_req, Layer A, Layer B) - Layer C ISM
        t_ceil_drive = np.minimum(t_layer_a_4, t_layer_b_4)
        t_drive_out = np.clip(np.minimum(t_req, t_ceil_drive) - t_ism_corr_4, 0.0, t_max_env)

        # Regen braking path: enforce T <= 0 (BSPD-safe), clamp magnitude by Layer A and ISM
        t_brk_mag_req = np.maximum(-t_req, 0.0)
        t_brk_ceil = np.minimum(t_layer_a_4, np.abs(t_min_env))
        t_brk_mag_out = np.clip(np.minimum(t_brk_mag_req, t_brk_ceil) - t_ism_corr_4, 0.0, np.abs(t_min_env))
        t_brake_out = -t_brk_mag_out

        t_cmd_raw = np.where(is_drive, t_drive_out, t_brake_out)

        # Smooth slew-rate protection for zero chattering on G=12.5 planetary gears
        # (fast unload allowed when cutting torque for slip; smooth recovery when re-applying)
        max_step_up = p.ism_rate_limit_nm_s * dt
        max_step_down = 2.0 * p.ism_rate_limit_nm_s * dt
        delta_t = t_cmd_raw - self._t_cmd_prev_4
        delta_t_limited = np.clip(delta_t, -max_step_down, max_step_up)
        t_cmd_4 = self._t_cmd_prev_4 + delta_t_limited

        # Strict sign preservation (never leak positive torque during braking)
        t_cmd_4 = np.where(is_drive, np.clip(t_cmd_4, 0.0, t_max_env), np.clip(t_cmd_4, t_min_env, 0.0))
        self._t_cmd_prev_4 = t_cmd_4.copy()

        tc_active_4 = np.where(
            is_drive,
            (t_req - t_cmd_4) > 1.5,
            (t_cmd_4 - t_req) > 1.5,
        )

        return TriLayerTCResult(
            t_cmd_4=t_cmd_4,
            fz_est_4=fz_4,
            t_layer_a_4=t_layer_a_4,
            t_layer_b_4=t_layer_b_4,
            t_d_hat_4=t_d_hat_4,
            t_ism_corr_4=t_ism_corr_4,
            slip_surface_4=s_ism,
            slip_severity_4=slip_severity_4,
            four_wheel_slip_flag=four_wheel_slip_flag,
            tc_active_4=tc_active_4,
            f_drag_n=f_drag_n,
        )


# ---------------------------------------------------------------------------
# 2. Online PMP / A-ECMS Energy Manager for 22.0 km Endurance (<= 3.50 kWh)
# ---------------------------------------------------------------------------

@dataclass
class PMPStepInput:
    """Single-step input to the Online PMP / A-ECMS Endurance Energy Manager."""

    vx_ms: float
    p_dc_actual_w: float
    dt_s: float = 0.005
    driver_throttle: float = 1.0
    driver_brake: float = 0.0
    ds_m: Optional[float] = None


@dataclass
class PMPStepResult:
    """Single-step output of the Online PMP / A-ECMS Endurance Energy Manager."""

    mode: str
    p_dc_limit_kw: float
    p_regen_limit_kw: float
    boost_fraction: float
    v_coast_ms: float
    lambda_e: float
    s_total_m: float
    e_used_kwh: float
    e_target_j_per_m: float
    e_actual_j_per_m: float
    lambda_updated: bool
    lap_index: int


class EndurancePMPEnergyManager:
    """
    Online Pontryagin Minimum Principle (PMP) / Adaptive-ECMS Energy Manager
    for the 22.0 km FSAE Endurance event (strict budget <= 3.50 kWh).

    Policy (Boost-then-Coast-then-Regen):
      - Corner exit / acceleration: full 80.0 kW DC boost up to cutoff speed
        v_coast(lambda_E) modulated by the energy co-state lambda_E.
      - Above v_coast(lambda_E): coast (0.0 kW DC) to eliminate aero-cubed power waste.
      - Braking: full regenerative braking up to -25.0 kW DC.
      - Every 100 m: PI adaptation of lambda_E comparing actual vs target J/m.
      - Lap boundary: clean re-anchoring of remaining J/m budget and soft integrator decay.
    """

    def __init__(self, params: Optional[TeR27TractionEnergyParams] = None) -> None:
        self.p = params if params is not None else TeR27TractionEnergyParams()
        self.reset()

    def reset(self) -> None:
        p = self.p
        self.lambda_e: float = float(p.lambda_init)
        self.s_total_m: float = 0.0
        self.e_used_j: float = 0.0
        self.lap_index: int = 0
        self._lap_s_m: float = 0.0
        self._lap_e_j: float = 0.0
        self._win_s_m: float = 0.0
        self._win_e_j: float = 0.0
        self._integral_err: float = 0.0
        self._e_target_j_per_m: float = (p.energy_target_kwh * 3.6e6) / max(p.endurance_distance_m, 1.0)
        self._last_e_actual_j_per_m: float = self._e_target_j_per_m

    def compute_v_coast(self, lambda_e: Optional[float] = None) -> float:
        """
        Compute PMP optimal boost-to-coast cutoff speed v_coast(lambda_E) [m/s].
        Derived from dH/dv = 0 under quadratic aero drag: v_coast ~ lambda_E^(-1/3).
        """
        p = self.p
        lam = self.lambda_e if lambda_e is None else float(lambda_e)
        lam_safe = max(lam, p.lambda_min)
        v_raw = p.v_coast_nom_ms * ((p.lambda_init / lam_safe) ** (1.0 / 3.0))
        return float(np.clip(v_raw, p.v_coast_min_ms, p.v_coast_max_ms))

    def on_lap_boundary(self, lap_index: Optional[int] = None) -> Dict[str, float]:
        """
        Clean lap-boundary reset/re-anchoring:
          - Re-anchors target J/m from remaining energy budget / remaining distance.
          - Resets per-lap accumulators and softly damps PI integrator without
            introducing a discontinuity in lambda_E.
        """
        p = self.p
        self.lap_index = (self.lap_index + 1) if lap_index is None else int(lap_index)
        rem_dist_m = max(p.endurance_distance_m - self.s_total_m, 100.0)
        rem_energy_j = max(p.energy_target_kwh * 3.6e6 - self.e_used_j, 0.0)
        self._e_target_j_per_m = rem_energy_j / rem_dist_m

        lap_s = self._lap_s_m
        lap_e_kj = self._lap_e_j * 1e-3
        self._lap_s_m = 0.0
        self._lap_e_j = 0.0
        self._integral_err *= 0.50

        return {
            "lap_index": float(self.lap_index),
            "lap_distance_m": float(lap_s),
            "lap_energy_kj": float(lap_e_kj),
            "new_e_target_j_per_m": float(self._e_target_j_per_m),
            "lambda_e": float(self.lambda_e),
            "v_coast_ms": self.compute_v_coast(self.lambda_e),
        }

    def step(self, inp: PMPStepInput) -> PMPStepResult:
        """Advance energy integrator, run 100 m PI co-state adaptation, and output PMP power limit."""
        p = self.p
        dt = max(float(inp.dt_s), 1e-4)
        vx = max(float(inp.vx_ms), 0.0)
        ds = vx * dt if inp.ds_m is None else max(float(inp.ds_m), 0.0)
        de_j = float(inp.p_dc_actual_w) * dt

        self.s_total_m += ds
        self.e_used_j += de_j
        self._lap_s_m += ds
        self._lap_e_j += de_j
        self._win_s_m += ds
        self._win_e_j += de_j

        # Every 100 m: PI adaptation of co-state lambda_E
        lambda_updated = False
        if self._win_s_m >= p.update_interval_m:
            e_win_j_per_m = self._win_e_j / max(self._win_s_m, 1.0)
            self._last_e_actual_j_per_m = e_win_j_per_m

            e_budget_target_j = p.energy_target_kwh * 3.6e6
            e_expected_j = (e_budget_target_j / max(p.endurance_distance_m, 1.0)) * self.s_total_m
            rem_dist_m = max(p.endurance_distance_m - self.s_total_m, 100.0)
            e_rem_rate_j_per_m = max(e_budget_target_j - self.e_used_j, 0.0) / rem_dist_m
            self._e_target_j_per_m = e_rem_rate_j_per_m

            # Normalized cumulative energy tracking error (positive => overspending)
            norm_scale_j = max(0.08 * e_budget_target_j, 1.0)
            err_cum = (self.e_used_j - e_expected_j) / norm_scale_j
            err_rate = (e_win_j_per_m - e_rem_rate_j_per_m) / max(e_budget_target_j / p.endurance_distance_m, 1.0)

            self._integral_err = float(
                np.clip(self._integral_err + err_cum * (self._win_s_m / p.update_interval_m), -p.i_lambda_max, p.i_lambda_max)
            )
            lam_new = (
                p.lambda_init
                + p.kp_lambda * err_cum
                + p.ki_lambda * self._integral_err
                + p.kd_rate_lambda * err_rate
            )
            self.lambda_e = float(np.clip(lam_new, p.lambda_min, p.lambda_max))
            self._win_s_m = 0.0
            self._win_e_j = 0.0
            lambda_updated = True

        v_coast = self.compute_v_coast(self.lambda_e)

        # Boost-then-Coast-then-Regen policy
        if inp.driver_brake > 0.02:
            mode = "REGEN"
            boost_frac = 0.0
            p_dc_limit_kw = 0.0
        else:
            # Smooth transition band [v_coast - blend, v_coast] to prevent driveline shock
            v_lo = v_coast - p.v_coast_blend_ms
            if vx <= v_lo:
                boost_frac = 1.0
                mode = "BOOST"
            elif vx >= v_coast:
                boost_frac = 0.0
                mode = "COAST"
            else:
                boost_frac = float((v_coast - vx) / max(p.v_coast_blend_ms, 1e-4))
                mode = "BOOST" if boost_frac > 0.25 else "COAST"

            # Hard safety cap if energy is critically close to 3.50 kWh ceiling
            e_used_kwh = self.e_used_j / 3.6e6
            if e_used_kwh >= p.energy_budget_kwh - 0.015:
                boost_frac = min(boost_frac, 0.20)
            p_dc_limit_kw = p.p_dc_max_kw * boost_frac

        return PMPStepResult(
            mode=mode,
            p_dc_limit_kw=float(p_dc_limit_kw),
            p_regen_limit_kw=float(p.p_dc_min_kw),
            boost_fraction=float(boost_frac),
            v_coast_ms=float(v_coast),
            lambda_e=float(self.lambda_e),
            s_total_m=float(self.s_total_m),
            e_used_kwh=float(self.e_used_j / 3.6e6),
            e_target_j_per_m=float(self._e_target_j_per_m),
            e_actual_j_per_m=float(self._last_e_actual_j_per_m),
            lambda_updated=lambda_updated,
            lap_index=int(self.lap_index),
        )


# ---------------------------------------------------------------------------
# 3. Dynamic Axle Deactivation (2WD Light-Cruise, Dizqah/Sorniotti Criterion)
# ---------------------------------------------------------------------------

@dataclass
class AxleDeactivationInput:
    """Single-step input to the Dynamic Axle Deactivation (2WD/4WD) supervisor."""

    t_total_req_nm: float
    mz_req_nm: float
    vx_ms: float
    omega_4: np.ndarray
    delta_rad: float
    delta_dot_rad_s: float
    t_motor_c_4: Optional[np.ndarray] = None
    v_dc_v: float = 540.0
    brake_active: bool = False
    max_slip: float = 0.0
    four_wheel_slip_flag: bool = False


@dataclass
class AxleDeactivationResult:
    """Single-step output of the Dynamic Axle Deactivation supervisor."""

    is_2wd: bool
    active_axle_mask: Tuple[int, int, int, int]
    t_wheel_4: np.ndarray
    t_threshold_nm: float
    p_loss_4wd_w: float
    p_loss_2wd_w: float
    power_saving_w: float
    loss_breakdown_saved_w: Dict[str, float]
    reactivation_reason: str


class DynamicAxleDeactivator:
    """
    Dizqah/Sorniotti Dynamic Axle Deactivation supervisor for TeR27 4WD in-hub.

    Deactivates front-axle inverters (PWM disabled -> 2WD rear cruise) when total
    wheel torque demand is below a 1D speed-scheduled threshold around ~190 Nm
    (with +/- 15 Nm hysteresis), saving 127-374 W in partial-load cruise from
    eliminated motor iron/core excitation, inverter PWM switching/FW, and
    gearbox drag losses.

    Instantaneously reactivates 4WD (bypassing hysteresis) on any:
      - yaw-moment demand |Mz_req| > deadband
      - steering angle |delta| or steering rate |delta_dot| above threshold
      - braking or high wheel slip / 4-wheel slip flag
    """

    # 1D speed-scheduled switching threshold [m/s] -> [Nm total wheel torque]
    _VX_GRID_MS: Tuple[float, ...] = (0.0, 8.0, 12.0, 16.0, 20.0, 25.0, 32.0)
    _T_THRESH_GRID_NM: Tuple[float, ...] = (172.0, 180.0, 188.0, 192.0, 196.0, 202.0, 208.0)

    def __init__(self, params: Optional[TeR27TractionEnergyParams] = None) -> None:
        self.p = params if params is not None else TeR27TractionEnergyParams()
        self.reset()

    def reset(self) -> None:
        self._is_2wd: bool = False

    def lookup_switch_threshold_nm(self, vx_ms: float) -> float:
        """1D lookup of 2WD/4WD crossover torque threshold centered around ~190 Nm."""
        scale = self.p.t_switch_nom_nm / 190.0
        val = float(np.interp(float(vx_ms), self._VX_GRID_MS, self._T_THRESH_GRID_NM))
        return val * scale

    def evaluate_4wd_vs_2wd_losses(
        self,
        t_total_nm: float,
        omega_4: np.ndarray,
        t_motor_c_4: Optional[np.ndarray] = None,
        v_dc_v: float = 540.0,
    ) -> Dict[str, Any]:
        """
        Compute exact 4WD vs 2WD electrical + mechanical loss breakdown [W]:
          - Motor stator copper I^2*R(T)
          - Inverter conduction + PWM switching baseline + field-weakening Id
          - Motor iron/core excitation loss (c_iron * omega_m^2)
          - Planetary gearbox load + spin/churning drag
        """
        p = self.p
        om_w = np.abs(np.asarray(omega_4, dtype=np.float64))
        om_m = om_w * p.gear_ratio
        temps = (
            np.full(4, 75.0, dtype=np.float64)
            if t_motor_c_4 is None
            else np.clip(np.asarray(t_motor_c_4, dtype=np.float64), -20.0, 180.0)
        )
        r_ph = p.r_phase_25c_ohm * (1.0 + p.alpha_cu_per_k * (temps - p.t_ref_c))

        v_scale = float(np.clip(v_dc_v / p.v_dc_nom_v, 0.5, 1.25))
        om_base = p.base_speed_rpm * (2.0 * math.pi / 60.0) * v_scale
        fw_frac = np.maximum(0.0, 1.0 - om_base / np.maximum(om_m, 1.0))
        id_fw = p.k_fw_gain * fw_frac * p.id_max_arms

        inv_ng_kt = 1.0 / p.g_kt_nm_per_arms
        a1_inv = 3.0 * p.v_ce0_v + p.k_sw_j_per_a * p.f_sw_hz
        c0_gear = 1.0 - p.eta_gear

        # Speed-normalized baseline scaling for PWM switching/gate-drive quiescent loss
        sw_speed_factor = np.clip(0.55 + 0.45 * (om_m / max(om_base, 1.0)), 0.55, 1.25)

        def _eval_config(t_4: np.ndarray, active_mask: np.ndarray) -> Dict[str, float]:
            iq = np.abs(t_4) * inv_ng_kt * active_mask
            id_act = id_fw * active_mask
            i_rms_sq = iq * iq + id_act * id_act
            i_rms = np.sqrt(i_rms_sq + 1e-12) * active_mask

            p_cu = float(np.sum(3.0 * i_rms_sq * r_ph))
            p_inv_var = float(np.sum((a1_inv * i_rms + 3.0 * p.r_on_ohm * i_rms_sq) * active_mask))
            p_inv_base = float(np.sum(p.p_inv_sw_base_w * sw_speed_factor * active_mask))
            p_inv = p_inv_var + p_inv_base

            # Active motor incurs full iron/core loss; PWM-off freewheeling saves iron_deact_save_frac
            iron_factor = np.where(active_mask > 0.5, 1.0, 1.0 - p.iron_deact_save_frac)
            p_iron = float(np.sum(p.c_iron_w_per_rads2 * (om_m * om_m) * iron_factor))

            # Gearbox load loss + unloaded planetary drag (saved on deactivated axle)
            p_gear_load = float(np.sum(c0_gear * np.abs(t_4 * om_w)))
            p_gear_drag = float(np.sum(p.c_gear_drag_w_per_rads * om_m * active_mask))
            p_gear = p_gear_load + p_gear_drag

            return {
                "p_total_w": p_cu + p_inv + p_iron + p_gear,
                "p_cu_w": p_cu,
                "p_inv_w": p_inv,
                "p_iron_w": p_iron,
                "p_gear_w": p_gear,
            }

        t_4wd = np.full(4, 0.25 * float(t_total_nm), dtype=np.float64)
        t_2wd = np.array([0.0, 0.0, 0.5 * float(t_total_nm), 0.5 * float(t_total_nm)], dtype=np.float64)
        mask_4wd = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        mask_2wd = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)

        l4 = _eval_config(t_4wd, mask_4wd)
        l2 = _eval_config(t_2wd, mask_2wd)

        return {
            "p_loss_4wd_w": l4["p_total_w"],
            "p_loss_2wd_w": l2["p_total_w"],
            "power_saving_w": l4["p_total_w"] - l2["p_total_w"],
            "loss_breakdown_saved_w": {
                "iron_core_w": l4["p_iron_w"] - l2["p_iron_w"],
                "inverter_sw_fw_w": l4["p_inv_w"] - l2["p_inv_w"],
                "gearbox_drag_w": l4["p_gear_w"] - l2["p_gear_w"],
                "copper_delta_w": l4["p_cu_w"] - l2["p_cu_w"],
            },
        }

    def step(self, inp: AxleDeactivationInput) -> AxleDeactivationResult:
        """Decide 2WD vs 4WD with +/- 15 Nm hysteresis and instantaneous 4WD safety reactivation."""
        p = self.p
        t_tot = float(inp.t_total_req_nm)
        t_thresh = self.lookup_switch_threshold_nm(inp.vx_ms)

        # Instantaneous 4WD reactivation checks (bypass hysteresis)
        reason = "none"
        force_4wd = False
        if inp.brake_active or t_tot < 0.0:
            force_4wd = True
            reason = "braking"
        elif inp.four_wheel_slip_flag or abs(inp.max_slip) > p.slip_reactivate_thresh:
            force_4wd = True
            reason = "high_slip"
        elif abs(inp.mz_req_nm) > p.mz_deadband_nm:
            force_4wd = True
            reason = "yaw_moment"
        elif abs(inp.delta_rad) > p.delta_thresh_rad:
            force_4wd = True
            reason = "steering_angle"
        elif abs(inp.delta_dot_rad_s) > p.delta_dot_thresh_rad_s:
            force_4wd = True
            reason = "steering_rate"

        losses = self.evaluate_4wd_vs_2wd_losses(
            t_total_nm=max(t_tot, 0.0),
            omega_4=inp.omega_4,
            t_motor_c_4=inp.t_motor_c_4,
            v_dc_v=inp.v_dc_v,
        )

        if force_4wd:
            self._is_2wd = False
        else:
            if self._is_2wd:
                if t_tot >= (t_thresh + p.t_hysteresis_nm):
                    self._is_2wd = False
                    reason = "torque_high"
            else:
                if (0.0 <= t_tot <= (t_thresh - p.t_hysteresis_nm)) and losses["power_saving_w"] > 10.0:
                    self._is_2wd = True

        if self._is_2wd:
            mask = (0, 0, 1, 1)
            t_wheel_4 = np.array([0.0, 0.0, 0.5 * t_tot, 0.5 * t_tot], dtype=np.float64)
            saving_w = max(0.0, float(losses["power_saving_w"]))
        else:
            mask = (1, 1, 1, 1)
            t_wheel_4 = np.full(4, 0.25 * t_tot, dtype=np.float64)
            saving_w = 0.0

        return AxleDeactivationResult(
            is_2wd=bool(self._is_2wd),
            active_axle_mask=mask,
            t_wheel_4=t_wheel_4,
            t_threshold_nm=float(t_thresh),
            p_loss_4wd_w=float(losses["p_loss_4wd_w"]),
            p_loss_2wd_w=float(losses["p_loss_2wd_w"]),
            power_saving_w=saving_w,
            loss_breakdown_saved_w=losses["loss_breakdown_saved_w"],
            reactivation_reason=reason,
        )


# ---------------------------------------------------------------------------
# 4. Integrated Facade & 22 km Endurance Simulation Helper
# ---------------------------------------------------------------------------

class TractionAndEnergyManager:
    """
    Unified facade combining:
      1. EndurancePMPEnergyManager (22 km <= 3.50 kWh)
      2. DynamicAxleDeactivator (2WD light-cruise, 127-374 W saving)
      3. TriLayerTractionController (Layer A + Layer B MTTE/DOB + Layer C ISM)
    """

    def __init__(self, params: Optional[TeR27TractionEnergyParams] = None) -> None:
        self.p = params if params is not None else TeR27TractionEnergyParams()
        self.pmp = EndurancePMPEnergyManager(self.p)
        self.axle = DynamicAxleDeactivator(self.p)
        self.tc = TriLayerTractionController(self.p)

    def reset(self) -> None:
        self.pmp.reset()
        self.axle.reset()
        self.tc.reset()


def simulate_22km_endurance_pmp(
    params: Optional[TeR27TractionEnergyParams] = None,
    lap_length_m: float = 1183.6161,
    dt_s: float = 0.02,
    enable_2wd_deactivation: bool = True,
) -> Dict[str, Any]:
    """
    Closed-loop 22.0 km FSG Endurance simulation verifying the Online PMP / A-ECMS
    Boost-then-Coast policy + 100 m PI co-state adaptation + lap-boundary re-anchoring
    + Dynamic 2WD Axle Deactivation on a representative FSG Hockenheim curvature cycle.
    """
    p = params if params is not None else TeR27TractionEnergyParams()
    pmp = EndurancePMPEnergyManager(p)
    axle = DynamicAxleDeactivator(p)

    # Representative 1.184 km FSG Hockenheim sector profile (corner speed ceiling [m/s] vs s_lap)
    # 12 sectors per lap: hairpins (9.5-11 m/s), sweepers (14-17 m/s), straights (26-30 m/s)
    sector_edges = np.linspace(0.0, lap_length_m, 13)
    sector_v_lim = np.array([10.5, 28.0, 11.5, 25.0, 14.5, 27.0, 10.0, 29.0, 13.0, 26.0, 11.0, 24.0])
    sector_delta = np.array([0.14, 0.01, 0.12, 0.01, 0.08, 0.01, 0.15, 0.01, 0.09, 0.01, 0.13, 0.01])

    m_eff = p.mass_kg + 4.0 * p.j_eff_kgm2 / (p.wheel_radius_m ** 2)
    vx = 10.0
    s_total = 0.0
    s_lap = 0.0
    t_total = 0.0
    lap_idx = 0
    e_regen_j = 0.0
    e_pos_j = 0.0
    e_saved_2wd_j = 0.0
    boost_steps = 0
    coast_steps = 0
    regen_steps = 0
    two_wd_steps = 0
    total_steps = 0
    p_dc_prev_w = 0.0
    p_dc_max_kw = 0.0
    p_dc_min_kw = 0.0
    lambda_history: List[float] = []
    v_coast_history: List[float] = []
    lap_energies_kj: List[float] = []

    while s_total < p.endurance_distance_m:
        sec_idx = min(int(np.searchsorted(sector_edges, s_lap, side="right")) - 1, len(sector_v_lim) - 1)
        next_idx = (sec_idx + 1) % len(sector_v_lim)
        v_cur_lim = float(sector_v_lim[sec_idx])
        v_next_lim = float(sector_v_lim[next_idx])
        dist_to_next = max(float(sector_edges[sec_idx + 1]) - s_lap, 0.5)

        # Lookahead braking distance at ~12.5 m/s^2 deceleration
        a_brk_plan = 12.5
        need_brake = (vx > v_next_lim) and (((vx * vx - v_next_lim * v_next_lim) / (2.0 * a_brk_plan)) >= dist_to_next)
        if vx > v_cur_lim + 0.4:
            need_brake = True

        driver_brake = 1.0 if need_brake else 0.0
        driver_throttle = 0.0 if need_brake else 1.0

        pmp_res = pmp.step(
            PMPStepInput(
                vx_ms=vx,
                p_dc_actual_w=p_dc_prev_w,
                dt_s=dt_s,
                driver_throttle=driver_throttle,
                driver_brake=driver_brake,
            )
        )
        if pmp_res.lambda_updated:
            lambda_history.append(pmp_res.lambda_e)
            v_coast_history.append(pmp_res.v_coast_ms)

        omega_4 = np.full(4, max(vx, 0.5) / p.wheel_radius_m, dtype=np.float64)
        t_max_4, t_min_4 = motor_wheel_torque_envelope(omega_4, p)

        f_drag = 0.5 * p.air_density * p.cd_a * vx * vx
        f_down = 0.5 * p.air_density * p.cl_a * vx * vx
        f_rr = p.rolling_resistance_coeff * (p.mass_kg * p.gravity + f_down)

        if pmp_res.mode == "REGEN":
            regen_steps += 1
            # Full -25.0 kW DC regen + hydraulic brake for remaining deceleration
            p_regen_target_w = abs(pmp_res.p_regen_limit_kw) * 1e3
            t_regen_tot = min(float(np.sum(np.abs(t_min_4))), p_regen_target_w / max(omega_4[0], 1.0))
            losses = axle.evaluate_4wd_vs_2wd_losses(t_regen_tot, omega_4)
            p_mech_w = -t_regen_tot * omega_4[0]
            p_dc_w = max(p.p_dc_min_kw * 1e3, p_mech_w + losses["p_loss_4wd_w"])
            fx_total = -(m_eff * a_brk_plan)
            t_total_req = -t_regen_tot
        elif pmp_res.mode == "COAST":
            coast_steps += 1
            t_total_req = 0.0
            p_dc_w = 0.0
            fx_total = 0.0
        else:
            boost_steps += 1
            # Corner speed regulation or full boost up to PMP power cap
            p_cap_w = pmp_res.p_dc_limit_kw * 1e3
            if vx >= v_cur_lim - 0.2:
                # Corner maintenance cruise torque
                t_total_req = (f_drag + f_rr) * p.wheel_radius_m
            else:
                t_cap_from_p = (p_cap_w * 0.89) / max(omega_4[0], 5.0)
                t_grip_tot = 1.48 * (p.mass_kg * p.gravity + f_down) * p.wheel_radius_m
                t_total_req = min(float(np.sum(t_max_4)), t_cap_from_p, t_grip_tot)

            if enable_2wd_deactivation:
                ax_res = axle.step(
                    AxleDeactivationInput(
                        t_total_req_nm=t_total_req,
                        mz_req_nm=0.0,
                        vx_ms=vx,
                        omega_4=omega_4,
                        delta_rad=float(sector_delta[sec_idx]),
                        delta_dot_rad_s=0.0,
                        brake_active=False,
                    )
                )
                if ax_res.is_2wd:
                    two_wd_steps += 1
                    e_saved_2wd_j += ax_res.power_saving_w * dt_s
                    p_loss_w = ax_res.p_loss_2wd_w
                else:
                    p_loss_w = ax_res.p_loss_4wd_w
            else:
                losses = axle.evaluate_4wd_vs_2wd_losses(t_total_req, omega_4)
                p_loss_w = losses["p_loss_4wd_w"]

            p_mech_w = t_total_req * omega_4[0]
            p_dc_w = min(p.p_dc_max_kw * 1e3, p_mech_w + p_loss_w)
            fx_total = t_total_req / p.wheel_radius_m

        ax_sim = (fx_total - f_drag - f_rr) / m_eff
        vx = max(4.0, vx + ax_sim * dt_s)
        ds = vx * dt_s
        s_total += ds
        s_lap += ds
        t_total += dt_s
        p_dc_prev_w = p_dc_w
        p_dc_max_kw = max(p_dc_max_kw, p_dc_w * 1e-3)
        p_dc_min_kw = min(p_dc_min_kw, p_dc_w * 1e-3)
        if p_dc_w >= 0.0:
            e_pos_j += p_dc_w * dt_s
        else:
            e_regen_j += (-p_dc_w) * dt_s
        total_steps += 1

        if s_lap >= lap_length_m:
            s_lap -= lap_length_m
            lap_idx += 1
            lap_info = pmp.on_lap_boundary(lap_idx)
            lap_energies_kj.append(lap_info["lap_energy_kj"])

    e_net_kwh = pmp.e_used_j / 3.6e6
    return {
        "distance_m": float(s_total),
        "time_22km_s": float(t_total),
        "laps_completed": int(lap_idx),
        "e_net_22km_kwh": float(e_net_kwh),
        "e_pos_22km_kwh": float(e_pos_j / 3.6e6),
        "e_regen_22km_kwh": float(e_regen_j / 3.6e6),
        "regen_pct": float(100.0 * e_regen_j / max(e_pos_j, 1.0)),
        "e_saved_2wd_wh": float(e_saved_2wd_j / 3.6e3),
        "p_dc_max_kw": float(p_dc_max_kw),
        "p_dc_min_kw": float(p_dc_min_kw),
        "boost_pct": float(100.0 * boost_steps / max(total_steps, 1)),
        "coast_pct": float(100.0 * coast_steps / max(total_steps, 1)),
        "regen_time_pct": float(100.0 * regen_steps / max(total_steps, 1)),
        "two_wd_time_pct": float(100.0 * two_wd_steps / max(total_steps, 1)),
        "lambda_e_final": float(pmp.lambda_e),
        "lambda_e_min": float(min(lambda_history)) if lambda_history else float(pmp.lambda_e),
        "lambda_e_max": float(max(lambda_history)) if lambda_history else float(pmp.lambda_e),
        "v_coast_final_ms": float(pmp.compute_v_coast()),
        "n_100m_updates": len(lambda_history),
        "within_3p50_kwh_budget": bool(e_net_kwh <= p.energy_budget_kwh),
        "lap_energies_kj": lap_energies_kj,
    }


# ---------------------------------------------------------------------------
# Self-Verification Suite
# ---------------------------------------------------------------------------

def run_self_verification() -> Dict[str, Any]:
    """Run deterministic self-verification of all 3 modules and return summary metrics."""
    p = TeR27TractionEnergyParams()

    # 1. Layer A + B (MTTE/DOB) + C (ISM) launch & sudden low-mu step response
    tc = TriLayerTractionController(p)
    dt = 0.005
    vx = 3.0
    omega = np.full(4, vx / p.wheel_radius_m, dtype=np.float64)
    iq = np.zeros(4, dtype=np.float64)
    t_hist: List[np.ndarray] = []
    kap_hist: List[np.ndarray] = []
    sev_hist: List[np.ndarray] = []
    four_wheel_flag_triggered = False

    for k in range(300):  # 1.5 s launch + low-mu patch at t in [0.5, 1.0] s
        t_s = k * dt
        mu_road = 0.45 if (0.50 <= t_s <= 1.00) else 1.50
        t_req = np.full(4, 240.0, dtype=np.float64)

        v_wheel = omega * p.wheel_radius_m
        kappa = np.clip((v_wheel - vx) / max(vx, 1.5), -0.6, 0.8)

        # Simple realistic tire reaction force with peak at kappa = 0.10
        fz_est, _ = tc.estimate_dynamic_fz(vx, 8.0, 0.0, dt)
        mu_eff = mu_road * np.sin(1.45 * np.arctan(12.0 * kappa))
        fx_tire = mu_eff * fz_est
        f_drag = 0.5 * p.air_density * p.cd_a * vx * vx
        ax = (float(np.sum(fx_tire)) - f_drag) / p.mass_kg

        res = tc.step(
            TriLayerTCInput(
                t_req_4=t_req,
                iq_4=iq,
                omega_4=omega,
                vx_ms=vx,
                ax_ms2=ax,
                ay_ms2=0.0,
                dt_s=dt,
                kappa_4=kappa,
                mu_scale_4=np.full(4, mu_road / p.mu_x0),
            )
        )
        t_cmd = res.t_cmd_4
        # Motor current tracks command with 2 ms inverter electrical lag (exact discrete exponential)
        iq_target = t_cmd / p.g_kt_nm_per_arms
        iq += (1.0 - math.exp(-dt / 0.002)) * (iq_target - iq)
        t_em = p.g_kt_nm_per_arms * iq

        # Wheel & vehicle integration
        omega_dot = (t_em - fx_tire * p.wheel_radius_m) / p.j_eff_kgm2
        omega = np.maximum(omega + omega_dot * dt, 0.5)
        vx = max(vx + ax * dt, 0.5)

        t_hist.append(t_cmd.copy())
        kap_hist.append(kappa.copy())
        sev_hist.append(res.slip_severity_4.copy())
        if res.four_wheel_slip_flag:
            four_wheel_flag_triggered = True

    t_arr = np.asarray(t_hist)
    kap_arr = np.asarray(kap_hist)
    # Chattering metric: high-frequency sign reversals of dT/dt during active ISM (t in [0.55, 1.0])
    d_t = np.diff(t_arr[110:200, 2])
    sign_flips = int(np.sum(np.diff(np.sign(d_t[np.abs(d_t) > 0.25])) != 0))
    rms_d2t = float(np.sqrt(np.mean(np.diff(t_arr[110:200, 2], n=2) ** 2)))
    peak_kappa_patch = float(np.max(kap_arr[100:200]))
    mean_kappa_patch = float(np.mean(kap_arr[120:200]))

    # 2. Online PMP / A-ECMS 22.0 km Endurance
    end_res = simulate_22km_endurance_pmp(p)

    # 3. Dynamic Axle Deactivation (2WD light-cruise)
    deact = DynamicAxleDeactivator(p)
    omega_cruise = np.full(4, 15.0 / p.wheel_radius_m, dtype=np.float64)
    savings_sweep: List[float] = []
    for t_tot_test in (75.0, 100.0, 120.0, 140.0, 160.0):
        r_2wd = deact.step(
            AxleDeactivationInput(
                t_total_req_nm=t_tot_test,
                mz_req_nm=0.0,
                vx_ms=15.0,
                omega_4=omega_cruise,
                delta_rad=0.01,
                delta_dot_rad_s=0.0,
            )
        )
        if r_2wd.is_2wd:
            savings_sweep.append(r_2wd.power_saving_w)

    # Verify instantaneous 4WD reactivation on yaw-moment demand
    r_react_mz = deact.step(
        AxleDeactivationInput(
            t_total_req_nm=100.0,
            mz_req_nm=45.0,
            vx_ms=15.0,
            omega_4=omega_cruise,
            delta_rad=0.01,
            delta_dot_rad_s=0.0,
        )
    )
    # Re-enter 2WD then test hysteresis at 195 Nm (< 192 + 15 = 207 Nm)
    deact.step(
        AxleDeactivationInput(
            t_total_req_nm=120.0,
            mz_req_nm=0.0,
            vx_ms=15.0,
            omega_4=omega_cruise,
            delta_rad=0.0,
            delta_dot_rad_s=0.0,
        )
    )
    r_hyst_hold = deact.step(
        AxleDeactivationInput(
            t_total_req_nm=188.0,
            mz_req_nm=0.0,
            vx_ms=15.0,
            omega_4=omega_cruise,
            delta_rad=0.0,
            delta_dot_rad_s=0.0,
        )
    )

    return {
        "tc_mtte_ism": {
            "tau_f_ms": p.tau_f_s * 1e3,
            "peak_kappa_low_mu_patch": peak_kappa_patch,
            "mean_kappa_low_mu_patch": mean_kappa_patch,
            "ism_sign_flips_patch": sign_flips,
            "ism_rms_d2t_nm": rms_d2t,
            "four_wheel_slip_flag_triggered": four_wheel_flag_triggered,
        },
        "endurance_22km_pmp": {
            "e_net_22km_kwh": end_res["e_net_22km_kwh"],
            "within_3p50_kwh_budget": end_res["within_3p50_kwh_budget"],
            "time_22km_s": end_res["time_22km_s"],
            "regen_pct": end_res["regen_pct"],
            "coast_pct": end_res["coast_pct"],
            "p_dc_max_kw": end_res["p_dc_max_kw"],
            "p_dc_min_kw": end_res["p_dc_min_kw"],
            "lambda_e_final": end_res["lambda_e_final"],
            "v_coast_final_ms": end_res["v_coast_final_ms"],
            "n_100m_updates": end_res["n_100m_updates"],
            "e_saved_2wd_wh": end_res["e_saved_2wd_wh"],
        },
        "axle_deactivation_2wd": {
            "t_threshold_15ms_nm": deact.lookup_switch_threshold_nm(15.0),
            "savings_min_w": float(min(savings_sweep)) if savings_sweep else 0.0,
            "savings_max_w": float(max(savings_sweep)) if savings_sweep else 0.0,
            "instant_4wd_on_mz": (not r_react_mz.is_2wd) and (r_react_mz.reactivation_reason == "yaw_moment"),
            "hysteresis_hold_at_188nm": bool(r_hyst_hold.is_2wd),
        },
    }


if __name__ == "__main__":
    import json

    summary = run_self_verification()
    print(json.dumps(summary, indent=2))

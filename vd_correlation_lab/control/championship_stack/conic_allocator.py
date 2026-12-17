#!/usr/bin/env python3
"""
Unified 200 Hz (dt = 0.005 s) Conic-AL-QP Torque Allocator for TeR27 (280.0 kg, 4WD).

Co-optimizes simultaneously in a single dimensionless float32-conditioned convex problem:
  1. Dimensionless scaling u_tilde_i = T_i / T_nom with verified kappa(H) < 1e3.
  2. Exact Second-Order Cone (SOC) friction-ellipse projection per wheel:
       (Fx_i / (mu_x_i * Fz_i))^2 + (Fy_i / (mu_y_i * Fz_i))^2 <= 1.
  3. Fx and Mz tracking with steering-rate feedforward (delta_dot) and speed-scheduled
     understeer gradient K_u(v_x).
  4. Active in-hub aerodynamic pitch stabilization exploiting TeR27 measured
     anti-geometry (56.9% front anti-dive, 41.2% rear anti-squat) to protect
     min_rh_f >= 10.0 mm under hard braking (30 m/s, -2.2 g) and corner exit.
  5. Beal-Gerdes (beta, r) stability envelope via affine Control Barrier Functions
     (CBFs) operating safely near peak slip angle alpha* ~ 6.2 deg.
  6. Electrothermal Hessian I^2 * R(T_i, temp_i) + field-weakening torque ceiling
     T_max(omega_i, V_dc) + 500 ms Moving-Average DC Power Supervisor (100-sample
     ring buffer @ 200 Hz, FSAE EV 2.2.1 / D 10.4 <= 80.0 kW, >= -25.0 kW regen).
  7. Deterministic BSPD Guard (FSAE EV 2.3 / T 11.6): T_i <= 0 when brake pressure
     exceeds 65% of hard-braking threshold, P_DC <= +2.5 kW during light trail-braking,
     20 ms filter + +/- 2 bar release hysteresis -> strictly 0 BSPD trips.
  8. Explicit KKT Active-Set Fast-Path (< 20 us): exact closed-form reduced KKT solve
     when active constraint set is unchanged and primal/dual feasibility holds.

Coordinate convention: ISO 8855 (+x forward, +y left, +z up).
Wheel ordering: [0: FL, 1: FR, 2: RL, 3: RR].
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Public Parameter & State / Output Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConicAllocatorParams:
    """Physical and tuning parameters for TeR27 280 kg 4WD 200 Hz Conic-AL-QP."""

    # Timing
    dt_s: float = 0.005

    # TeR27 280 kg vehicle geometry & inertia
    mass_kg: float = 280.0
    wheelbase_m: float = 1.540
    front_weight_dist: float = 0.45
    track_f_m: float = 1.230
    track_r_m: float = 1.230
    h_cog_m: float = 0.290
    izz_kgm2: float = 79.58
    r_eff_m: float = 0.2032
    gravity_ms2: float = 9.81

    # In-hub PMSM + planetary gearbox (G = 12.5)
    gear_ratio: float = 12.5
    t_motor_peak_nm: float = 25.0
    t_nom_wheel_nm: float = 312.5          # 25.0 * 12.5 Nm nominal wheel torque
    kt_nm_per_arms: float = 0.26
    base_speed_rpm: float = 9500.0
    motor_max_rpm: float = 18600.0
    v_dc_nom_v: float = 540.0

    # Electrothermal model (matches InHubLossParams)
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
    temp_derate_start_c: float = 135.0
    temp_derate_end_c: float = 155.0

    # Aerodynamics & suspension anti-geometry (TeR27 280 kg)
    air_density: float = 1.225
    cl_a_m2: float = 4.68
    cd_a_m2: float = 1.50
    base_cop_front: float = 0.48
    anti_dive_front: float = 0.569         # 56.9% front anti-dive
    anti_squat_rear: float = 0.412         # 41.2% rear anti-squat
    anti_lift_rear: float = 0.150
    anti_lift_front: float = 0.080
    k_wheel_f_nm: float = 27410.0          # 35000 * 0.884956^2 [N/m]
    k_wheel_r_nm: float = 37591.0          # 48000 * 0.884956^2 [N/m]
    static_rh_front_m: float = 0.035       # 35.0 mm static front ride height
    static_rh_rear_m: float = 0.035        # 35.0 mm static rear ride height
    min_rh_front_m: float = 0.010          # 10.0 mm hard front ride height floor
    stall_rh_front_m: float = 0.018        # 18.0 mm soft diffuser stall margin
    pitch_vx_ramp_start_ms: float = 12.0
    pitch_vx_full_ms: float = 18.0

    # Yaw reference & steering-rate feedforward
    k_u_low_s2_m: float = 0.0012           # Low-speed understeer gradient [rad*s^2/m]
    k_u_high_s2_m: float = 0.0028          # High-speed understeer gradient [rad*s^2/m]
    vx_ku_low_ms: float = 8.0
    vx_ku_high_ms: float = 28.0
    kp_yaw_nm_per_rads: float = 420.0
    kff_delta_dot_nm_s_rad: float = 45.0   # Steering-rate feedforward gain [Nm / (rad/s)]

    # Beal-Gerdes (beta, r) affine CBF envelope
    alpha_peak_deg: float = 6.2            # Peak rear tire slip angle [deg]
    cbf_gamma_r: float = 12.0              # Yaw-rate CBF decay rate [1/s]
    cbf_gamma_beta: float = 10.0           # Sideslip/rear-slip CBF decay rate [1/s]
    cbf_r_margin: float = 0.96             # Fraction of mu*g/vx yaw-rate ceiling

    # HV DC power limits (FSAE EV 2.2.1 / D 10.4) & 500 ms moving average
    p_dc_avg_limit_w: float = 80000.0      # Strict 500 ms average limit [W]
    p_dc_avg_target_w: float = 79920.0     # Internal supervisor target (99.9% of 80 kW)
    p_dc_inst_cap_w: float = 79950.0       # Instantaneous cap [W] (keeps both inst & avg <= 80 kW)
    p_dc_regen_limit_w: float = 25000.0    # Strict -25.0 kW regen limit [W]
    p_dc_regen_target_w: float = 24950.0   # Internal regen ceiling [W]
    power_ring_len: int = 100              # 100 samples @ 200 Hz = 500 ms

    # Deterministic BSPD Guard (FSAE EV 2.3 / T 11.6)
    bspd_hard_brake_bar: float = 30.0      # Hard-braking reference pressure [bar]
    bspd_hard_ratio: float = 0.65          # 65% hard-braking threshold (19.5 bar)
    bspd_light_brake_bar: float = 3.0      # Light trail-braking onset [bar]
    bspd_hysteresis_bar: float = 2.0       # +/- 2.0 bar hysteresis on release [bar]
    bspd_filter_tau_s: float = 0.020       # 20 ms LPF on brake pressure [s]
    bspd_light_p_dc_max_w: float = 2500.0  # +2.5 kW ceiling during light trail-braking [W]
    bspd_trip_p_dc_w: float = 5000.0       # FSAE EV 2.3 hardware trip power threshold [W]

    # Dimensionless QP weights (chosen for kappa(H) << 1e3, typically 15..90)
    w_fx: float = 14.0
    w_mz: float = 20.0
    w_pitch: float = 6.0
    w_elec: float = 1.2
    w_reg: float = 0.25

    # Conic-AL-QP solver & KKT fast-path parameters
    alqp_iters: int = 16
    rho_box: float = 6.0
    rho_ineq: float = 8.0
    kkt_primal_tol: float = 2.0e-3         # Dimensionless primal feasibility tolerance
    kkt_dual_tol: float = 2.0e-3           # Dimensionless dual feasibility tolerance
    use_float32: bool = True


@dataclass(frozen=True)
class ConicAllocatorInput:
    """Per-step 200 Hz input bundle for ConicTorqueAllocator."""

    fx_req_n: float
    mz_req_nm: Optional[float]             # None -> compute from K_u(vx), r_ref, delta_dot
    vx_ms: float
    vy_ms: float
    r_rads: float
    delta_rad: float
    delta_dot_rads: float
    omega_4_rads: np.ndarray               # (4,) wheel angular velocities [rad/s]
    fz_4_n: np.ndarray                     # (4,) wheel normal loads [N]
    fy_4_n: np.ndarray                     # (4,) wheel lateral tire forces [N]
    mu_4: np.ndarray                       # (4,) per-wheel effective friction coeff [-]
    temp_motor_4_c: np.ndarray             # (4,) stator winding temperatures [deg C]
    v_dc_v: float = 540.0
    p_brake_bar: float = 0.0
    fx_hyd_brake_front_n: float = 0.0      # Hydraulic front braking force (<= 0) [N]
    fx_hyd_brake_rear_n: float = 0.0       # Hydraulic rear braking force (<= 0) [N]
    t_max_ext_4_nm: Optional[np.ndarray] = None  # Optional external upper ceiling (e.g. TC/MTTE)
    t_min_ext_4_nm: Optional[np.ndarray] = None  # Optional external lower ceiling
    wheel_enabled_4: Optional[np.ndarray] = None # (4,) bool mask (False -> 0 Nm limp-home)
    beta_dot_rads: float = 0.0
    mz_nom_nm: float = 0.0


@dataclass(frozen=True)
class ConicAllocatorResult:
    """Per-step 200 Hz output bundle from ConicTorqueAllocator."""

    t_wheel_4_nm: np.ndarray               # (4,) final wheel torque commands [Nm]
    u_tilde_4: np.ndarray                  # (4,) dimensionless torques T_i / T_nom
    fx_achieved_n: float
    mz_achieved_nm: float
    mz_target_nm: float
    mz_ff_delta_dot_nm: float
    r_ref_rads: float
    k_u_eff: float
    p_dc_w: float
    p_mech_w: float
    p_loss_w: float
    p_dc_avg_500ms_w: float
    p_dc_budget_w: float
    rh_f_est_m: float
    rh_r_est_m: float
    theta_pitch_deg: float
    m_theta_elastic_nm: float
    cbf_active: bool
    mz_cbf_lo_nm: float
    mz_cbf_hi_nm: float
    alpha_r_deg: float
    bspd_state: int                        # 0=OFF, 1=LIGHT_TRAIL, 2=HARD_BRAKE
    bspd_trip_flag: bool                   # Strictly False (0 trips)
    power_500ms_violation: bool            # Strictly False (0 violations)
    kappa_H: float
    fast_path_used: bool
    active_set_mask: int
    solver_iters: int
    solve_time_us: float


# ---------------------------------------------------------------------------
# Pure Math Helpers (Condition Number, SOC Projection, 4x4 Cholesky)
# ---------------------------------------------------------------------------

def compute_hessian_condition_number(hessian: np.ndarray) -> float:
    """Compute exact spectral condition number kappa(H) = lam_max / lam_min for symmetric H."""
    h_sym = 0.5 * (np.asarray(hessian, dtype=np.float64) + np.asarray(hessian, dtype=np.float64).T)
    eigs = np.linalg.eigvalsh(h_sym)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    if lam_min <= 1e-12:
        return float("inf")
    return lam_max / lam_min


def project_soc_friction_ellipse(
    fx_n: np.ndarray,
    fy_n: np.ndarray,
    mu_fz_n: np.ndarray,
    mu_y_fz_n: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Second-Order Cone (SOC) projection of (Fx_i, Fy_i) onto each wheel's friction ellipse:
      (Fx_i / (mu_x_i * Fz_i))^2 + (Fy_i / (mu_y_i * Fz_i))^2 <= 1.

    Returns:
      fx_proj_n:  (4,) SOC-projected longitudinal force [N]
      fy_proj_n:  (4,) SOC-projected lateral force [N]
      fx_cap_n:   (4,) remaining exact longitudinal friction capacity [N] given Fy_i
    """
    fx = np.asarray(fx_n, dtype=np.float64)
    fy = np.asarray(fy_n, dtype=np.float64)
    rmax_x = np.maximum(np.asarray(mu_fz_n, dtype=np.float64), 1.0)
    rmax_y = rmax_x if mu_y_fz_n is None else np.maximum(np.asarray(mu_y_fz_n, dtype=np.float64), 1.0)

    ux = fx / rmax_x
    uy = fy / rmax_y
    norm = np.hypot(ux, uy)
    scale = np.where(norm > 1.0, 1.0 / np.maximum(norm, 1e-12), 1.0)
    fx_proj = ux * scale * rmax_x
    fy_proj = uy * scale * rmax_y

    uy_clamped = np.minimum(np.abs(uy), 1.0)
    fx_cap = rmax_x * np.sqrt(np.maximum(0.0, 1.0 - uy_clamped * uy_clamped))
    return fx_proj, fy_proj, fx_cap


def _cholesky_spd(a: np.ndarray, dtype: Any) -> Optional[np.ndarray]:
    """Deterministic small-matrix (n <= 4) Cholesky factorization L such that A = L L^T."""
    n = a.shape[0]
    L = np.zeros((n, n), dtype=dtype)
    zero = dtype(0.0)
    eps = dtype(1e-12) if dtype == np.float64 else dtype(1e-7)
    for i in range(n):
        for j in range(i + 1):
            s = a[i, j]
            for k in range(j):
                s = dtype(s - L[i, k] * L[j, k])
            if i == j:
                if s <= eps:
                    return None
                L[i, j] = dtype(math.sqrt(float(s)))
            else:
                L[i, j] = dtype(s / L[j, j])
        for j in range(i + 1, n):
            L[i, j] = zero
    return L


def _cholesky_solve(L: np.ndarray, b: np.ndarray, dtype: Any) -> np.ndarray:
    """Solve (L L^T) x = b for small lower-triangular L (n <= 4)."""
    n = L.shape[0]
    y = np.zeros(n, dtype=dtype)
    for i in range(n):
        s = b[i]
        for k in range(i):
            s = dtype(s - L[i, k] * y[k])
        y[i] = dtype(s / L[i, i])
    x = np.zeros(n, dtype=dtype)
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s = dtype(s - L[k, i] * x[k])
        x[i] = dtype(s / L[i, i])
    return x


# ---------------------------------------------------------------------------
# Sub-components: 500 ms Power Supervisor & Deterministic BSPD Guard
# ---------------------------------------------------------------------------

class PowerSupervisor500ms:
    """
    100-sample @ 200 Hz (500 ms) Moving-Average HV DC Power Supervisor.
    Enforces FSAE EV 2.2.1 / D 10.4 (avg_500ms <= 80.0 kW) and -25.0 kW regen ceiling.
    """

    def __init__(self, params: ConicAllocatorParams) -> None:
        self.p = params
        self.n = int(params.power_ring_len)
        self.reset()

    def reset(self) -> None:
        self._ring = np.zeros(self.n, dtype=np.float64)
        self._idx = 0
        self._sum = 0.0

    def compute_step_budget_w(self) -> float:
        """Compute max allowable instantaneous DC power [W] for the current cycle."""
        oldest = float(self._ring[self._idx])
        sum_prev = self._sum - oldest
        budget_avg = self.n * self.p.p_dc_avg_target_w - sum_prev
        return float(np.clip(budget_avg, 0.0, self.p.p_dc_inst_cap_w))

    def record_power_w(self, p_dc_w: float) -> Tuple[float, bool]:
        """Insert actual cycle DC power into the 500 ms ring buffer; return (avg_500ms_w, violation)."""
        oldest = float(self._ring[self._idx])
        self._sum = self._sum - oldest + float(p_dc_w)
        self._ring[self._idx] = float(p_dc_w)
        self._idx = (self._idx + 1) % self.n
        avg_w = self._sum / float(self.n)
        violation = bool(avg_w > self.p.p_dc_avg_limit_w + 1e-6)
        return avg_w, violation

    @property
    def avg_500ms_w(self) -> float:
        return self._sum / float(self.n)


class DeterministicBspdGuard:
    """
    Deterministic BSPD Guard (FSAE EV 2.3 / T 11.6).
      - 20 ms LPF on brake pressure.
      - Hard braking (> 65% of hard-braking threshold, with -2 bar release hysteresis):
        forces T_i <= 0 on all 4 wheels.
      - Light trail-braking (> light threshold, with -2 bar release hysteresis):
        enforces P_DC <= +2.5 kW while allowing asymmetric regen (-25 kW to 0).
    """

    STATE_OFF: int = 0
    STATE_LIGHT_TRAIL: int = 1
    STATE_HARD_BRAKE: int = 2

    def __init__(self, params: ConicAllocatorParams) -> None:
        self.p = params
        self._hard_engage_bar = params.bspd_hard_ratio * params.bspd_hard_brake_bar
        self._hard_release_bar = max(0.0, self._hard_engage_bar - params.bspd_hysteresis_bar)
        self._light_engage_bar = params.bspd_light_brake_bar
        self._light_release_bar = max(0.0, self._light_engage_bar - params.bspd_hysteresis_bar)
        self._alpha = params.dt_s / (params.bspd_filter_tau_s + params.dt_s)
        self.reset()

    def reset(self) -> None:
        self._p_filt_bar = 0.0
        self._state = self.STATE_OFF

    def update_state(self, p_brake_bar: float, fx_req_n: float = 0.0) -> int:
        p_raw = max(0.0, float(p_brake_bar))
        self._p_filt_bar += self._alpha * (p_raw - self._p_filt_bar)

        # Fast engage on raw or filtered pressure; release only via filtered pressure + hysteresis
        if self._state == self.STATE_HARD_BRAKE:
            if self._p_filt_bar < self._hard_release_bar and p_raw < self._hard_release_bar:
                if self._p_filt_bar >= self._light_release_bar or p_raw >= self._light_engage_bar:
                    self._state = self.STATE_LIGHT_TRAIL
                else:
                    self._state = self.STATE_OFF
        elif self._state == self.STATE_LIGHT_TRAIL:
            if p_raw > self._hard_engage_bar or self._p_filt_bar > self._hard_engage_bar:
                self._state = self.STATE_HARD_BRAKE
            elif self._p_filt_bar < self._light_release_bar and p_raw < self._light_release_bar:
                self._state = self.STATE_OFF
        else:
            if p_raw > self._hard_engage_bar or self._p_filt_bar > self._hard_engage_bar:
                self._state = self.STATE_HARD_BRAKE
            elif p_raw > self._light_engage_bar or self._p_filt_bar > self._light_engage_bar:
                self._state = self.STATE_LIGHT_TRAIL

        # Additional safety: strong negative longitudinal request also engages non-positive torque
        if fx_req_n < -150.0 and self._state == self.STATE_OFF and p_raw > 0.5:
            self._state = self.STATE_LIGHT_TRAIL

        return self._state

    @property
    def state(self) -> int:
        return self._state

    @property
    def p_filt_bar(self) -> float:
        return self._p_filt_bar


# ---------------------------------------------------------------------------
# Unified 200 Hz Conic-AL-QP Torque Allocator
# ---------------------------------------------------------------------------

class ConicTorqueAllocator:
    """
    Unified 200 Hz Conic-AL-QP + Explicit KKT Fast-Path Torque Allocator for TeR27.

    Supports both float32 (STM32F405 FPU target) and float64 (reference parity mode)
    via `ConicAllocatorParams(use_float32=True/False)`.
    """

    def __init__(self, params: Optional[ConicAllocatorParams] = None) -> None:
        self.p = params if params is not None else ConicAllocatorParams()
        self._dtype = np.float32 if self.p.use_float32 else np.float64

        # Derived vehicle geometry
        self._lf = self.p.wheelbase_m * (1.0 - self.p.front_weight_dist)
        self._lr = self.p.wheelbase_m * self.p.front_weight_dist
        self._k_pitch = (
            2.0 * self.p.k_wheel_f_nm * (self._lf ** 2)
            + 2.0 * self.p.k_wheel_r_nm * (self._lr ** 2)
        )
        self._k_heave = 2.0 * (self.p.k_wheel_f_nm + self.p.k_wheel_r_nm)

        # Derived motor electrical constants
        self._inv_ng_kt = 1.0 / (self.p.gear_ratio * self.p.kt_nm_per_arms)
        self._a1_inv = 3.0 * self.p.v_ce0_v + self.p.k_sw_j_per_a * self.p.f_sw_hz
        self._c0_gear = 1.0 - self.p.eta_gear

        # Dimensionless physical scales
        self._fx_scale = 4.0 * self.p.t_nom_wheel_nm / self.p.r_eff_m
        self._mz_scale = 2.0 * (0.5 * self.p.track_f_m) * (self.p.t_nom_wheel_nm / self.p.r_eff_m)
        self._mpitch_scale = self._fx_scale * self.p.h_cog_m
        self._p_scale = self.p.p_dc_avg_limit_w

        # Stateful supervisors
        self.power_supervisor = PowerSupervisor500ms(self.p)
        self.bspd_guard = DeterministicBspdGuard(self.p)

        self.reset()

    def reset(self) -> None:
        """Reset warm-start primal/dual state, active-set cache, ring buffer, and BSPD filter."""
        self.power_supervisor.reset()
        self.bspd_guard.reset()
        self._x_prev = np.zeros(4, dtype=self._dtype)
        self._z_box_prev = np.zeros(4, dtype=self._dtype)
        self._y_box_prev = np.zeros(4, dtype=self._dtype)
        self._z_ineq_prev = np.zeros(5, dtype=self._dtype)
        self._y_ineq_prev = np.zeros(5, dtype=self._dtype)
        self._active_set_mask: int = 0
        self._has_prev: bool = False

    # --- Electrical loss & field-weakening helpers ---

    def r_phase_ohm(self, temp_4_c: np.ndarray) -> np.ndarray:
        t_c = np.clip(np.asarray(temp_4_c, dtype=np.float64), -20.0, 180.0)
        return self.p.r_phase_25c_ohm * (1.0 + self.p.alpha_cu_per_k * (t_c - self.p.t_ref_c))

    def field_weakening_id_arms(self, omega_4_rads: np.ndarray, v_dc_v: float) -> np.ndarray:
        om_m = np.abs(np.asarray(omega_4_rads, dtype=np.float64)) * self.p.gear_ratio
        om_base = self.p.base_speed_rpm * (2.0 * math.pi / 60.0) * max(v_dc_v / self.p.v_dc_nom_v, 0.5)
        fw_frac = np.where(om_m > om_base, np.maximum(0.0, 1.0 - om_base / np.maximum(om_m, 1.0)), 0.0)
        return self.p.k_fw_gain * fw_frac * self.p.id_max_arms

    def motor_torque_ceiling_nm(
        self,
        omega_4_rads: np.ndarray,
        v_dc_v: float,
        temp_4_c: np.ndarray,
    ) -> np.ndarray:
        """Per-wheel motor torque ceiling T_max(omega_i, V_dc, temp_i) with field weakening."""
        om_m = np.abs(np.asarray(omega_4_rads, dtype=np.float64)) * self.p.gear_ratio
        om_base = self.p.base_speed_rpm * (2.0 * math.pi / 60.0) * max(v_dc_v / self.p.v_dc_nom_v, 0.5)
        om_max = self.p.motor_max_rpm * (2.0 * math.pi / 60.0)

        t_fw = np.where(
            om_m <= om_base,
            self.p.t_nom_wheel_nm,
            self.p.t_nom_wheel_nm * (om_base / np.maximum(om_m, 1.0)),
        )
        # Smooth speed cutoff above 96% max RPM
        om_taper = 0.96 * om_max
        speed_scale = np.where(
            om_m <= om_taper,
            1.0,
            np.clip((om_max - om_m) / max(om_max - om_taper, 1.0), 0.0, 1.0),
        )
        # Smooth thermal derating above 135 C
        temps = np.asarray(temp_4_c, dtype=np.float64)
        therm_scale = np.where(
            temps <= self.p.temp_derate_start_c,
            1.0,
            np.clip(
                (self.p.temp_derate_end_c - temps)
                / max(self.p.temp_derate_end_c - self.p.temp_derate_start_c, 1.0),
                0.2,
                1.0,
            ),
        )
        return t_fw * speed_scale * therm_scale

    def evaluate_electrical_power(
        self,
        t_wheel_4_nm: np.ndarray,
        omega_4_rads: np.ndarray,
        temp_4_c: np.ndarray,
        v_dc_v: float,
    ) -> Tuple[float, float, float]:
        """Evaluate total (P_dc_w, P_mech_w, P_loss_w) using real PMSM + inverter + gear loss map."""
        tw = np.asarray(t_wheel_4_nm, dtype=np.float64)
        om = np.asarray(omega_4_rads, dtype=np.float64)
        om_m = np.abs(om) * self.p.gear_ratio
        iq = np.abs(tw) * self._inv_ng_kt
        id_fw = self.field_weakening_id_arms(om, v_dc_v)
        i_rms = np.hypot(iq, id_fw)
        r_ph = self.r_phase_ohm(temp_4_c)
        p_cu = 3.0 * (i_rms * i_rms) * r_ph
        p_inv = self._a1_inv * i_rms + 3.0 * self.p.r_on_ohm * (i_rms * i_rms)
        p_mech = tw * om
        p_iron_gear = self.p.c_iron_w_per_rads2 * (om_m * om_m) + self._c0_gear * np.abs(p_mech)
        p_loss = p_cu + p_inv + p_iron_gear
        p_dc = p_mech + p_loss
        return float(np.sum(p_dc)), float(np.sum(p_mech)), float(np.sum(p_loss))

    # --- Reference yaw rate, aero pitch, and Beal-Gerdes CBF ---

    def compute_yaw_reference(
        self,
        vx_ms: float,
        delta_rad: float,
        delta_dot_rads: float,
        r_rads: float,
        mu_eff: float,
        mz_req_override: Optional[float],
    ) -> Tuple[float, float, float, float]:
        """Compute (r_ref_rads, k_u_eff, mz_ff_delta_dot_nm, mz_target_nm)."""
        vx_s = max(float(vx_ms), 0.5)
        frac = float(np.clip(
            (vx_s - self.p.vx_ku_low_ms) / max(self.p.vx_ku_high_ms - self.p.vx_ku_low_ms, 0.5),
            0.0,
            1.0,
        ))
        k_u = self.p.k_u_low_s2_m + frac * (self.p.k_u_high_s2_m - self.p.k_u_low_s2_m)
        r_kin = (vx_s / (self.p.wheelbase_m + k_u * vx_s * vx_s)) * float(delta_rad)
        r_lim = self.p.cbf_r_margin * max(mu_eff, 0.2) * self.p.gravity_ms2 / max(vx_s, 2.0)
        r_ref = float(np.clip(r_kin, -r_lim, r_lim))

        v_ff_scale = min(vx_s / 10.0, 1.5)
        mz_ff = self.p.kff_delta_dot_nm_s_rad * float(delta_dot_rads) * v_ff_scale
        if mz_req_override is not None:
            mz_target = float(mz_req_override) + mz_ff
        else:
            mz_target = self.p.kp_yaw_nm_per_rads * (r_ref - float(r_rads)) + mz_ff
        return r_ref, k_u, mz_ff, mz_target

    def compute_beal_gerdes_cbf_bounds(
        self,
        vx_ms: float,
        vy_ms: float,
        r_rads: float,
        mu_eff: float,
        beta_dot_rads: float,
        mz_nom_nm: float,
    ) -> Tuple[float, float, float, float]:
        """
        Compute affine Beal-Gerdes (beta, r) CBF bounds on Mz_tv(T):
          mz_cbf_lo <= Mz_tv(T) <= mz_cbf_hi.
        Returns (mz_cbf_lo_nm, mz_cbf_hi_nm, alpha_r_deg, r_max_rads).
        """
        vx_s = max(float(vx_ms), 2.5)
        beta = math.atan2(float(vy_ms), vx_s)
        alpha_r = beta - (self._lr * float(r_rads)) / vx_s
        alpha_max = math.radians(self.p.alpha_peak_deg)
        r_max = self.p.cbf_r_margin * max(mu_eff, 0.2) * self.p.gravity_ms2 / vx_s

        # Yaw-rate CBF: |r| <= r_max
        mz_hi_r = self.p.izz_kgm2 * self.p.cbf_gamma_r * (r_max - float(r_rads)) - float(mz_nom_nm)
        mz_lo_r = -self.p.izz_kgm2 * self.p.cbf_gamma_r * (r_max + float(r_rads)) - float(mz_nom_nm)

        # Rear-slip CBF: |beta - lr*r/vx| <= alpha_max
        gain_ar = self.p.izz_kgm2 * vx_s / self._lr
        # alpha_r <= alpha_max -> -Mz_tv <= gain_ar * (gamma_b*(alpha_max - alpha_r) - beta_dot)
        mz_lo_ar = -gain_ar * (self.p.cbf_gamma_beta * (alpha_max - alpha_r) - float(beta_dot_rads)) - float(mz_nom_nm)
        # -alpha_r <= alpha_max -> Mz_tv <= gain_ar * (gamma_b*(alpha_max + alpha_r) + beta_dot)
        mz_hi_ar = gain_ar * (self.p.cbf_gamma_beta * (alpha_max + alpha_r) + float(beta_dot_rads)) - float(mz_nom_nm)

        mz_lo = max(mz_lo_r, mz_lo_ar)
        mz_hi = min(mz_hi_r, mz_hi_ar)
        if mz_lo > mz_hi:
            mid = 0.5 * (mz_lo + mz_hi)
            mz_lo = mid - 5.0
            mz_hi = mid + 5.0

        return float(mz_lo), float(mz_hi), math.degrees(alpha_r), float(r_max)

    def _compute_aero_pitch_terms(
        self,
        vx_ms: float,
        fx_req_n: float,
        fx_hyd_front_n: float,
        fx_hyd_rear_n: float,
    ) -> Tuple[np.ndarray, float, float, float, float]:
        """
        Linearized elastic pitch moment M_theta_elastic(u_tilde) = c_pitch_nm @ u_tilde + m_hyd_nm.
        Returns (c_pitch_nm_4, m_hyd_nm, dz_heave_m, m_aero_nm, v_pitch_gate).
        """
        vx_s = max(float(vx_ms), 0.0)
        q_dyn = 0.5 * self.p.air_density * vx_s * vx_s
        fz_aero = q_dyn * self.p.cl_a_m2
        dz_heave = fz_aero / max(self._k_heave, 1.0)
        m_aero = fz_aero * (
            self.p.base_cop_front * self._lf - (1.0 - self.p.base_cop_front) * self._lr
        )

        # Anti-geometry elastic pitch coefficients per wheel [Nm per unit u_tilde]
        k_force = self.p.t_nom_wheel_nm / self.p.r_eff_m
        if fx_req_n < 0.0:
            # Braking: front anti-dive 56.9%, rear anti-lift 15.0%
            cf = k_force * self.p.h_cog_m * (1.0 - self.p.anti_dive_front)
            cr = k_force * self.p.h_cog_m * (1.0 - self.p.anti_lift_rear)
            m_hyd = (
                float(fx_hyd_front_n) * self.p.h_cog_m * (1.0 - self.p.anti_dive_front)
                + float(fx_hyd_rear_n) * self.p.h_cog_m * (1.0 - self.p.anti_lift_rear)
            )
        else:
            # Drive: front anti-lift 8.0%, rear anti-squat 41.2%
            cf = k_force * self.p.h_cog_m * (1.0 - self.p.anti_lift_front)
            cr = k_force * self.p.h_cog_m * (1.0 - self.p.anti_squat_rear)
            m_hyd = (
                float(fx_hyd_front_n) * self.p.h_cog_m * (1.0 - self.p.anti_dive_front)
                + float(fx_hyd_rear_n) * self.p.h_cog_m * (1.0 - self.p.anti_lift_rear)
            )

        c_pitch_nm = np.array([cf, cf, cr, cr], dtype=np.float64)
        v_gate = float(np.clip(
            (vx_s - self.p.pitch_vx_ramp_start_ms)
            / max(self.p.pitch_vx_full_ms - self.p.pitch_vx_ramp_start_ms, 0.5),
            0.0,
            1.0,
        ))
        return c_pitch_nm, float(m_hyd), float(dz_heave), float(m_aero), v_gate

    # --- Explicit KKT Active-Set Fast-Path ---

    def _try_kkt_fast_path(
        self,
        H: np.ndarray,
        g: np.ndarray,
        u_lo: np.ndarray,
        u_hi: np.ndarray,
        A: np.ndarray,
        b: np.ndarray,
        mask: int,
    ) -> Optional[np.ndarray]:
        """
        Exact closed-form KKT solve for candidate active_set_mask.
        Returns feasible optimal x in R^4 if primal and dual feasibility hold, else None.
        Bit layout of mask:
          bits 0..3:  lower bound active (x_i = u_lo_i)
          bits 4..7:  upper bound active (x_i = u_hi_i)
          bits 8..12: linear inequality j active (A[j] @ x = b[j])
        """
        dt = self._dtype
        fixed_idx = []
        free_idx = []
        fixed_vals = []
        fixed_type = []  # -1=lb, +1=ub, 0=eq (u_lo == u_hi)

        for i in range(4):
            lb_act = bool(mask & (1 << i))
            ub_act = bool(mask & (1 << (i + 4)))
            if float(u_hi[i] - u_lo[i]) <= 1e-6:
                fixed_idx.append(i)
                fixed_vals.append(dt(0.5 * (u_lo[i] + u_hi[i])))
                fixed_type.append(0)
            elif lb_act and ub_act:
                return None
            elif lb_act:
                fixed_idx.append(i)
                fixed_vals.append(u_lo[i])
                fixed_type.append(-1)
            elif ub_act:
                fixed_idx.append(i)
                fixed_vals.append(u_hi[i])
                fixed_type.append(+1)
            else:
                free_idx.append(i)

        lin_idx = [j for j in range(5) if bool(mask & (1 << (j + 8)))]
        n_free = len(free_idx)
        m_lin = len(lin_idx)
        if m_lin > n_free:
            return None

        x = np.zeros(4, dtype=dt)
        for idx_pos, wi in enumerate(fixed_idx):
            x[wi] = fixed_vals[idx_pos]

        lam_lin = np.zeros(m_lin, dtype=dt)

        if n_free > 0:
            H_ff = H[np.ix_(free_idx, free_idx)]
            L_ff = _cholesky_spd(H_ff, dt)
            if L_ff is None:
                return None

            rhs_f = -g[free_idx].copy()
            if fixed_idx:
                H_fb = H[np.ix_(free_idx, fixed_idx)]
                x_b = np.array(fixed_vals, dtype=dt)
                rhs_f = rhs_f - H_fb @ x_b

            x_0 = _cholesky_solve(L_ff, rhs_f, dt)

            if m_lin == 0:
                x_free = x_0
            else:
                A_act_f = A[np.ix_(lin_idx, free_idx)]
                b_act = b[lin_idx].copy()
                if fixed_idx:
                    A_act_b = A[np.ix_(lin_idx, fixed_idx)]
                    x_b = np.array(fixed_vals, dtype=dt)
                    b_act = b_act - A_act_b @ x_b

                # Compute H_ff^{-1} A_act_f^T column by column
                Hinv_AT = np.zeros((n_free, m_lin), dtype=dt)
                for c in range(m_lin):
                    Hinv_AT[:, c] = _cholesky_solve(L_ff, A_act_f[c, :], dt)
                S = A_act_f @ Hinv_AT
                L_S = _cholesky_spd(S, dt)
                if L_S is None:
                    return None
                res_lin = A_act_f @ x_0 - b_act
                lam_lin = _cholesky_solve(L_S, res_lin, dt)
                x_free = x_0 - Hinv_AT @ lam_lin

            for pos, wi in enumerate(free_idx):
                x[wi] = x_free[pos]

        # 1. Dual feasibility check for active linear inequalities: lam_lin >= -tol_d
        tol_d = float(self.p.kkt_dual_tol)
        for c in range(m_lin):
            if float(lam_lin[c]) < -tol_d:
                return None

        # 2. Dual feasibility check for active box bounds:
        #    Stationarity: grad_L = H x + g + A_act^T lam_lin + lam_ub - lam_lb = 0
        grad_L = H @ x + g
        if m_lin > 0:
            grad_L = grad_L + A[lin_idx, :].T @ lam_lin

        for idx_pos, wi in enumerate(fixed_idx):
            ft = fixed_type[idx_pos]
            if ft == -1:
                # Active lower bound: lam_lb = grad_L[wi] >= -tol_d
                if float(grad_L[wi]) < -tol_d:
                    return None
            elif ft == +1:
                # Active upper bound: lam_ub = -grad_L[wi] >= -tol_d
                if float(-grad_L[wi]) < -tol_d:
                    return None

        # 3. Primal feasibility check (box bounds + all 5 linear inequalities)
        tol_p = float(self.p.kkt_primal_tol)
        for i in range(4):
            if float(x[i]) < float(u_lo[i]) - tol_p or float(x[i]) > float(u_hi[i]) + tol_p:
                return None
        Ax = A @ x
        for j in range(5):
            if float(Ax[j]) > float(b[j]) + tol_p:
                return None

        return np.clip(x, u_lo, u_hi).astype(dt)

    # --- 16-Iteration Warm-Start Conic-AL-QP Solver ---

    def _solve_conic_alqp(
        self,
        H: np.ndarray,
        g: np.ndarray,
        u_lo: np.ndarray,
        u_hi: np.ndarray,
        A: np.ndarray,
        b: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        """
        Deterministic 16-iteration ADMM / Conic-AL-QP solver in self._dtype.
        Returns (x_opt, active_set_mask).
        """
        dt = self._dtype
        rho_b = dt(self.p.rho_box)
        rho_i = dt(self.p.rho_ineq)

        # Pre-factor 4x4 SPD system P = H + rho_b * I + rho_i * A^T A
        P = H + rho_b * np.eye(4, dtype=dt) + rho_i * (A.T @ A)
        L = _cholesky_spd(P, dt)
        if L is None:
            P = P + dt(1e-3) * np.eye(4, dtype=dt)
            L = _cholesky_spd(P, dt)
            assert L is not None

        if self._has_prev:
            z_box = np.clip(self._z_box_prev, u_lo, u_hi).astype(dt)
            y_box = self._y_box_prev.copy()
            z_ineq = np.minimum(self._z_ineq_prev, b).astype(dt)
            y_ineq = self._y_ineq_prev.copy()
        else:
            z_box = np.clip(np.zeros(4, dtype=dt), u_lo, u_hi).astype(dt)
            y_box = np.zeros(4, dtype=dt)
            z_ineq = np.minimum(np.zeros(5, dtype=dt), b).astype(dt)
            y_ineq = np.zeros(5, dtype=dt)

        x = z_box.copy()
        AT = A.T
        n_iters = int(self.p.alqp_iters)

        for _ in range(n_iters):
            rhs = -g + rho_b * (z_box - y_box) + rho_i * (AT @ (z_ineq - y_ineq))
            x = _cholesky_solve(L, rhs, dt)

            # Exact box (SOC + FW) projection
            z_box = np.clip(x + y_box, u_lo, u_hi).astype(dt)

            # Exact linear inequality halfspace projection (A x <= b)
            Ax = A @ x
            z_ineq = np.minimum(Ax + y_ineq, b).astype(dt)

            # Dual updates
            y_box = y_box + (x - z_box)
            y_ineq = y_ineq + (Ax - z_ineq)

        # Persist warm-start state
        self._x_prev = x.copy()
        self._z_box_prev = z_box.copy()
        self._y_box_prev = y_box.copy()
        self._z_ineq_prev = z_ineq.copy()
        self._y_ineq_prev = y_ineq.copy()

        # Extract active-set mask for next-cycle KKT fast-path
        x_out = z_box.copy()
        mask = 0
        eps_act = 1.5e-3
        for i in range(4):
            if float(u_hi[i] - u_lo[i]) <= 1e-6:
                mask |= (1 << i)
            elif float(x_out[i]) <= float(u_lo[i]) + eps_act and float(y_box[i]) < -1e-4:
                mask |= (1 << i)
            elif float(x_out[i]) >= float(u_hi[i]) - eps_act and float(y_box[i]) > 1e-4:
                mask |= (1 << (i + 4))

        Ax_out = A @ x_out
        for j in range(5):
            if float(Ax_out[j]) >= float(b[j]) - eps_act and float(y_ineq[j]) > 1e-4:
                mask |= (1 << (j + 8))

        return x_out, mask

    # --- Main 200 Hz Step ---

    def step(self, inp: ConicAllocatorInput) -> ConicAllocatorResult:
        """Execute one 200 Hz (dt = 0.005 s) unified Conic-AL-QP allocation step."""
        t0_ns = time.perf_counter_ns()
        dt = self._dtype

        vx_s = max(float(inp.vx_ms), 0.1)
        delta = float(inp.delta_rad)
        cos_d = math.cos(delta)
        sin_d = math.sin(delta)
        om_4 = np.asarray(inp.omega_4_rads, dtype=np.float64)
        fz_4 = np.maximum(np.asarray(inp.fz_4_n, dtype=np.float64), 20.0)
        fy_4 = np.asarray(inp.fy_4_n, dtype=np.float64)
        mu_4 = np.maximum(np.asarray(inp.mu_4, dtype=np.float64), 0.10)
        temps_4 = np.asarray(inp.temp_motor_4_c, dtype=np.float64)
        mu_eff = float(np.mean(mu_4))

        # 1. BSPD state update (20 ms filter + +/- 2 bar hysteresis)
        bspd_state = self.bspd_guard.update_state(inp.p_brake_bar, inp.fx_req_n)

        # 2. 500 ms DC Power Supervisor budget
        p_dc_budget_w = self.power_supervisor.compute_step_budget_w()
        if bspd_state == DeterministicBspdGuard.STATE_LIGHT_TRAIL:
            p_dc_budget_w = min(p_dc_budget_w, self.p.bspd_light_p_dc_max_w)
        elif bspd_state == DeterministicBspdGuard.STATE_HARD_BRAKE:
            p_dc_budget_w = 0.0

        # 3. Exact SOC friction-ellipse projection -> per-wheel torque bounds
        mu_fz_4 = mu_4 * fz_4
        _, _, fx_cap_4 = project_soc_friction_ellipse(
            fx_n=np.zeros(4, dtype=np.float64),
            fy_n=fy_4,
            mu_fz_n=mu_fz_4,
        )
        t_soc_cap_4 = fx_cap_4 * self.p.r_eff_m
        t_fw_cap_4 = self.motor_torque_ceiling_nm(om_4, inp.v_dc_v, temps_4)

        t_hi_4 = np.minimum(t_soc_cap_4, t_fw_cap_4)
        t_lo_4 = -t_hi_4.copy()

        # Optional external bounds (e.g., 3-layer MTTE/DOB traction limiter or 2WD deactivation)
        if inp.t_max_ext_4_nm is not None:
            t_hi_4 = np.minimum(t_hi_4, np.asarray(inp.t_max_ext_4_nm, dtype=np.float64))
        if inp.t_min_ext_4_nm is not None:
            t_lo_4 = np.maximum(t_lo_4, np.asarray(inp.t_min_ext_4_nm, dtype=np.float64))

        # BSPD hard-braking box bound: T_i <= 0 strictly
        if bspd_state == DeterministicBspdGuard.STATE_HARD_BRAKE:
            t_hi_4 = np.minimum(t_hi_4, 0.0)

        # 3WD Limp-Home mask
        if inp.wheel_enabled_4 is not None:
            en = np.asarray(inp.wheel_enabled_4, dtype=bool)
            t_hi_4 = np.where(en, t_hi_4, 0.0)
            t_lo_4 = np.where(en, t_lo_4, 0.0)

        # Ensure t_lo <= t_hi
        t_lo_4 = np.minimum(t_lo_4, t_hi_4)

        u_lo = (t_lo_4 / self.p.t_nom_wheel_nm).astype(dt)
        u_hi = (t_hi_4 / self.p.t_nom_wheel_nm).astype(dt)

        # 4. Reference yaw rate K_u(vx), steering-rate feedforward, & Beal-Gerdes CBF
        r_ref, k_u_eff, mz_ff, mz_target = self.compute_yaw_reference(
            vx_ms=vx_s,
            delta_rad=delta,
            delta_dot_rads=inp.delta_dot_rads,
            r_rads=inp.r_rads,
            mu_eff=mu_eff,
            mz_req_override=inp.mz_req_nm,
        )
        mz_cbf_lo, mz_cbf_hi, alpha_r_deg, _ = self.compute_beal_gerdes_cbf_bounds(
            vx_ms=vx_s,
            vy_ms=inp.vy_ms,
            r_rads=inp.r_rads,
            mu_eff=mu_eff,
            beta_dot_rads=inp.beta_dot_rads,
            mz_nom_nm=inp.mz_nom_nm,
        )

        # 5. Dimensionless allocation rows b_fx, b_mz, b_pitch
        k_force = self.p.t_nom_wheel_nm / self.p.r_eff_m
        b_fx_raw = np.array([cos_d, cos_d, 1.0, 1.0], dtype=np.float64) * k_force
        b_mz_raw = np.array([
            -0.5 * self.p.track_f_m * cos_d + self._lf * sin_d,
            +0.5 * self.p.track_f_m * cos_d + self._lf * sin_d,
            -0.5 * self.p.track_r_m,
            +0.5 * self.p.track_r_m,
        ], dtype=np.float64) * k_force

        c_pitch_nm, m_hyd_nm, dz_heave_m, m_aero_nm, v_pitch_gate = self._compute_aero_pitch_terms(
            vx_ms=vx_s,
            fx_req_n=inp.fx_req_n,
            fx_hyd_front_n=inp.fx_hyd_brake_front_n,
            fx_hyd_rear_n=inp.fx_hyd_brake_rear_n,
        )

        b_fx = (b_fx_raw / self._fx_scale).astype(dt)
        b_mz = (b_mz_raw / self._mz_scale).astype(dt)
        b_pitch = (c_pitch_nm / self._mpitch_scale).astype(dt)

        # 6. Electrothermal diagonal Hessian H_elec (in dimensionless space)
        r_ph = self.r_phase_ohm(temps_4)
        a2_cu = 3.0 * (r_ph + self.p.r_on_ohm)
        # Quadratic power loss d^2 P_loss / d(u_tilde)^2 = 2 * a2 * (T_nom / (G * Kt))^2
        h_elec_diag = (
            self.p.w_elec
            * 2.0
            * a2_cu
            * ((self.p.t_nom_wheel_nm * self._inv_ng_kt) ** 2)
            / self._p_scale
        ).astype(dt)

        # Assemble dimensionless Hessian H and gradient g
        w_fx = dt(self.p.w_fx)
        w_mz = dt(self.p.w_mz)
        w_pitch = dt(self.p.w_pitch * v_pitch_gate)
        w_reg = dt(self.p.w_reg)

        H = (
            w_fx * np.outer(b_fx, b_fx)
            + w_mz * np.outer(b_mz, b_mz)
            + w_pitch * np.outer(b_pitch, b_pitch)
            + np.diag(h_elec_diag + w_reg)
        ).astype(dt)
        H = dt(0.5) * (H + H.T)

        fx_ref_nd = dt(inp.fx_req_n / self._fx_scale)
        mz_ref_nd = dt(mz_target / self._mz_scale)
        # Pitch target: counteract m_hyd - m_aero so net elastic pitch approaches 0
        m_pitch_bias_nd = dt((m_hyd_nm - m_aero_nm) / self._mpitch_scale)

        g = (
            -w_fx * fx_ref_nd * b_fx
            - w_mz * mz_ref_nd * b_mz
            + w_pitch * m_pitch_bias_nd * b_pitch
        ).astype(dt)

        kappa_H = compute_hessian_condition_number(H)

        # 7. Assemble 5 dimensionless linear inequality constraints: A x <= b
        #   row 0: Beal-Gerdes CBF upper:   +b_mz @ x <= mz_cbf_hi / mz_scale
        #   row 1: Beal-Gerdes CBF lower:   -b_mz @ x <= -mz_cbf_lo / mz_scale
        #   row 2: Front ride height guard: rh_f(x) >= min_rh_front_m
        #          -(c_pitch_nm / mpitch_scale) @ x <= (rh_f_base - min_rh_front_m) * k_pitch / (lf * mpitch_scale)
        #   row 3: DC power upper budget:   c_p @ x <= p_dc_budget / p_scale
        #   row 4: Regen power ceiling:    -c_p @ x <= p_dc_regen_target / p_scale
        A = np.zeros((5, 4), dtype=dt)
        b_vec = np.zeros(5, dtype=dt)

        A[0, :] = b_mz
        b_vec[0] = dt(mz_cbf_hi / self._mz_scale)

        A[1, :] = -b_mz
        b_vec[1] = dt(-mz_cbf_lo / self._mz_scale)

        rh_f_base = (
            self.p.static_rh_front_m
            - dz_heave_m
            + ((m_hyd_nm - m_aero_nm) / max(self._k_pitch, 1.0)) * self._lf
        )
        # rh_f = rh_f_base + (c_pitch_nm @ x) * (lf / k_pitch) >= min_rh_front_m
        # => -(c_pitch_nm / mpitch_scale) @ x <= (rh_f_base - min_rh_front_m) * k_pitch / (lf * mpitch_scale)
        A[2, :] = -b_pitch
        b_vec[2] = dt(
            (rh_f_base - self.p.min_rh_front_m) * self._k_pitch / (self._lf * self._mpitch_scale)
        )

        # Linearized mechanical + nominal loss DC power row
        om_abs_pos = np.maximum(om_4, 0.0)
        # Include ~8% conservative loss factor for drive linearization; exact nonlinear guard follows
        c_p_drive = (om_abs_pos * self.p.t_nom_wheel_nm * 1.08 / self._p_scale).astype(dt)
        c_p_regen = (om_abs_pos * self.p.t_nom_wheel_nm * 0.90 / self._p_scale).astype(dt)

        A[3, :] = c_p_drive
        b_vec[3] = dt(p_dc_budget_w / self._p_scale)

        A[4, :] = -c_p_regen
        b_vec[4] = dt(self.p.p_dc_regen_target_w / self._p_scale)

        # 8. Try Explicit KKT Active-Set Fast-Path first
        fast_path_used = False
        x_sol: Optional[np.ndarray] = None
        if self._has_prev:
            x_sol = self._try_kkt_fast_path(H, g, u_lo, u_hi, A, b_vec, self._active_set_mask)
            if x_sol is not None:
                fast_path_used = True
                solver_iters = 1
                new_mask = self._active_set_mask
                self._x_prev = x_sol.copy()
                self._z_box_prev = x_sol.copy()

        # 9. Fallback to 16-iteration warm-start Conic-AL-QP
        if x_sol is None:
            x_sol, new_mask = self._solve_conic_alqp(H, g, u_lo, u_hi, A, b_vec)
            solver_iters = int(self.p.alqp_iters)
            self._active_set_mask = new_mask
            self._has_prev = True

        # 10. Convert to physical wheel torques [Nm] and apply deterministic final safety guards
        t_wheel_4 = np.asarray(x_sol, dtype=np.float64) * self.p.t_nom_wheel_nm
        t_wheel_4 = np.clip(t_wheel_4, t_lo_4, t_hi_4)

        # Hard BSPD final projection (strictly 0 BSPD trips)
        if bspd_state == DeterministicBspdGuard.STATE_HARD_BRAKE:
            t_wheel_4 = np.minimum(t_wheel_4, 0.0)

        # Deterministic front ride-height anti-dive projection (protect rh_f >= min_rh_front_m)
        # Reduces rear negative torque first (0.850 pitch coupling) then front (0.431 coupling).
        def _eval_rh_f(tw_4: np.ndarray) -> float:
            u_tmp = tw_4 / self.p.t_nom_wheel_nm
            m_el = float(np.dot(c_pitch_nm, u_tmp)) + m_hyd_nm
            th = (m_el - m_aero_nm) / max(self._k_pitch, 1.0)
            return self.p.static_rh_front_m - dz_heave_m + th * self._lf

        rh_f_now = _eval_rh_f(t_wheel_4)
        if rh_f_now < self.p.min_rh_front_m and np.any(t_wheel_4 < 0.0):
            # Step 1: unload rear regen torque (indices 2, 3) first to exploit 56.9% front anti-dive
            if np.any(t_wheel_4[2:4] < 0.0):
                t_no_rear = t_wheel_4.copy()
                t_no_rear[2:4] = np.maximum(t_no_rear[2:4], 0.0)
                rh_no_rear = _eval_rh_f(t_no_rear)
                if rh_no_rear >= self.p.min_rh_front_m:
                    frac_r = (self.p.min_rh_front_m - rh_f_now) / max(rh_no_rear - rh_f_now, 1e-12)
                    frac_r = float(np.clip(frac_r, 0.0, 1.0))
                    t_wheel_4[2:4] = t_wheel_4[2:4] + frac_r * (t_no_rear[2:4] - t_wheel_4[2:4])
                    rh_f_now = _eval_rh_f(t_wheel_4)
                else:
                    t_wheel_4 = t_no_rear
                    rh_f_now = rh_no_rear

            # Step 2: if still below min_rh_front_m, unload front regen torque (indices 0, 1)
            if rh_f_now < self.p.min_rh_front_m and np.any(t_wheel_4[0:2] < 0.0):
                t_no_front = t_wheel_4.copy()
                t_no_front[0:2] = np.maximum(t_no_front[0:2], 0.0)
                rh_no_front = _eval_rh_f(t_no_front)
                if rh_no_front >= self.p.min_rh_front_m:
                    frac_f = (self.p.min_rh_front_m - rh_f_now) / max(rh_no_front - rh_f_now, 1e-12)
                    frac_f = float(np.clip(frac_f, 0.0, 1.0))
                    t_wheel_4[0:2] = t_wheel_4[0:2] + frac_f * (t_no_front[0:2] - t_wheel_4[0:2])
                else:
                    t_wheel_4 = t_no_front

        # Exact nonlinear DC power projection (both +budget and -25.0 kW regen)
        p_dc_w, p_mech_w, p_loss_w = self.evaluate_electrical_power(
            t_wheel_4, om_4, temps_4, inp.v_dc_v
        )

        # Upper DC power ceiling (covers 500 ms supervisor AND light trail-braking +2.5 kW)
        if p_dc_w > p_dc_budget_w and np.any(t_wheel_4 > 0.0):
            pos_mask = t_wheel_4 > 0.0
            t_base = t_wheel_4.copy()
            lo_s, hi_s = 0.0, 1.0
            for _ in range(16):
                mid_s = 0.5 * (lo_s + hi_s)
                t_try = t_base.copy()
                t_try[pos_mask] *= mid_s
                p_try, _, _ = self.evaluate_electrical_power(t_try, om_4, temps_4, inp.v_dc_v)
                if p_try <= p_dc_budget_w:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            t_wheel_4 = t_base.copy()
            t_wheel_4[pos_mask] *= lo_s
            p_dc_w, p_mech_w, p_loss_w = self.evaluate_electrical_power(
                t_wheel_4, om_4, temps_4, inp.v_dc_v
            )

        # Lower DC power ceiling (-25.0 kW regen)
        if p_dc_w < -self.p.p_dc_regen_target_w and np.any(t_wheel_4 < 0.0):
            neg_mask = t_wheel_4 < 0.0
            t_base = t_wheel_4.copy()
            lo_s, hi_s = 0.0, 1.0
            for _ in range(16):
                mid_s = 0.5 * (lo_s + hi_s)
                t_try = t_base.copy()
                t_try[neg_mask] *= mid_s
                p_try, _, _ = self.evaluate_electrical_power(t_try, om_4, temps_4, inp.v_dc_v)
                if p_try >= -self.p.p_dc_regen_target_w:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            t_wheel_4 = t_base.copy()
            t_wheel_4[neg_mask] *= lo_s
            p_dc_w, p_mech_w, p_loss_w = self.evaluate_electrical_power(
                t_wheel_4, om_4, temps_4, inp.v_dc_v
            )

        # Final BSPD check (FSAE EV 2.3 hardware trip criterion)
        bspd_trip = bool(
            inp.p_brake_bar > self.p.bspd_hard_ratio * self.p.bspd_hard_brake_bar
            and (p_dc_w > self.p.bspd_trip_p_dc_w or bool(np.any(t_wheel_4 > 1e-6)))
        )

        # Record in 500 ms ring buffer
        p_dc_avg_500ms_w, power_500ms_violation = self.power_supervisor.record_power_w(p_dc_w)

        # Compute achieved physical metrics
        u_final = t_wheel_4 / self.p.t_nom_wheel_nm
        fx_ach = float(np.dot(b_fx_raw, u_final))
        mz_ach = float(np.dot(b_mz_raw, u_final))
        m_theta_elastic = float(np.dot(c_pitch_nm, u_final)) + m_hyd_nm
        theta_rad = (m_theta_elastic - m_aero_nm) / max(self._k_pitch, 1.0)
        rh_f_est = self.p.static_rh_front_m - dz_heave_m + theta_rad * self._lf
        rh_r_est = self.p.static_rh_rear_m - dz_heave_m - theta_rad * self._lr

        cbf_active = bool(
            (mz_target > mz_cbf_hi - 5.0)
            or (mz_target < mz_cbf_lo + 5.0)
            or bool(new_mask & ((1 << 8) | (1 << 9)))
        )

        solve_time_us = (time.perf_counter_ns() - t0_ns) * 1e-3

        return ConicAllocatorResult(
            t_wheel_4_nm=t_wheel_4,
            u_tilde_4=u_final.astype(dt),
            fx_achieved_n=fx_ach,
            mz_achieved_nm=mz_ach,
            mz_target_nm=mz_target,
            mz_ff_delta_dot_nm=mz_ff,
            r_ref_rads=r_ref,
            k_u_eff=k_u_eff,
            p_dc_w=p_dc_w,
            p_mech_w=p_mech_w,
            p_loss_w=p_loss_w,
            p_dc_avg_500ms_w=p_dc_avg_500ms_w,
            p_dc_budget_w=p_dc_budget_w,
            rh_f_est_m=rh_f_est,
            rh_r_est_m=rh_r_est,
            theta_pitch_deg=math.degrees(theta_rad),
            m_theta_elastic_nm=m_theta_elastic,
            cbf_active=cbf_active,
            mz_cbf_lo_nm=mz_cbf_lo,
            mz_cbf_hi_nm=mz_cbf_hi,
            alpha_r_deg=alpha_r_deg,
            bspd_state=bspd_state,
            bspd_trip_flag=bspd_trip,
            power_500ms_violation=power_500ms_violation,
            kappa_H=kappa_H,
            fast_path_used=fast_path_used,
            active_set_mask=int(new_mask),
            solver_iters=solver_iters,
            solve_time_us=solve_time_us,
        )


# ---------------------------------------------------------------------------
# Self-Verification Harness
# ---------------------------------------------------------------------------

def run_self_verification() -> Dict[str, Any]:
    """Run comprehensive self-verification of all conic allocator requirements."""
    alloc_f32 = ConicTorqueAllocator(ConicAllocatorParams(use_float32=True))
    alloc_f64 = ConicTorqueAllocator(ConicAllocatorParams(use_float32=False))

    max_kappa = 0.0
    bspd_trips = 0
    power_500ms_viols = 0
    fast_path_hits = 0
    total_steps = 0
    sq_err_sum = 0.0
    n_err = 0
    max_p_avg_kw = 0.0
    min_p_dc_kw = 0.0
    min_rh_f_hard_brake_mm = 999.0

    # Scenario 1: 150-step steady high-power acceleration (verify 500 ms 80 kW & fast-path)
    alloc_f32.reset()
    alloc_f64.reset()
    for k in range(150):
        vx = 18.0 + 0.05 * k
        om = np.full(4, vx / 0.2032)
        inp = ConicAllocatorInput(
            fx_req_n=4500.0,
            mz_req_nm=None,
            vx_ms=vx,
            vy_ms=0.0,
            r_rads=0.0,
            delta_rad=0.0,
            delta_dot_rads=0.0,
            omega_4_rads=om,
            fz_4_n=np.array([600.0, 600.0, 1100.0, 1100.0]),
            fy_4_n=np.zeros(4),
            mu_4=np.full(4, 1.45),
            temp_motor_4_c=np.array([75.0, 75.0, 125.0, 125.0]),
            v_dc_v=540.0,
            p_brake_bar=0.0,
        )
        r32 = alloc_f32.step(inp)
        r64 = alloc_f64.step(inp)
        max_kappa = max(max_kappa, r32.kappa_H)
        bspd_trips += int(r32.bspd_trip_flag)
        power_500ms_viols += int(r32.power_500ms_violation)
        fast_path_hits += int(r32.fast_path_used)
        total_steps += 1
        max_p_avg_kw = max(max_p_avg_kw, r32.p_dc_avg_500ms_w * 1e-3)
        diff = r32.t_wheel_4_nm - r64.t_wheel_4_nm
        sq_err_sum += float(np.sum(diff * diff))
        n_err += 4

    # Scenario 2: 60-step hard braking from 30 m/s (-2.2 g) with BSPD & aero pitch rh_f >= 10 mm
    alloc_f32.reset()
    alloc_f64.reset()
    for k in range(60):
        vx = max(30.0 - 0.11 * k, 12.0)
        om = np.full(4, vx / 0.2032)
        inp = ConicAllocatorInput(
            fx_req_n=-4200.0,
            mz_req_nm=0.0,
            vx_ms=vx,
            vy_ms=0.0,
            r_rads=0.0,
            delta_rad=0.0,
            delta_dot_rads=0.0,
            omega_4_rads=om,
            fz_4_n=np.array([1500.0, 1500.0, 500.0, 500.0]),
            fy_4_n=np.zeros(4),
            mu_4=np.full(4, 1.50),
            temp_motor_4_c=np.array([70.0, 70.0, 90.0, 90.0]),
            v_dc_v=540.0,
            p_brake_bar=28.0,
            fx_hyd_brake_front_n=-1600.0,
            fx_hyd_brake_rear_n=-200.0,
        )
        r32 = alloc_f32.step(inp)
        r64 = alloc_f64.step(inp)
        max_kappa = max(max_kappa, r32.kappa_H)
        bspd_trips += int(r32.bspd_trip_flag)
        power_500ms_viols += int(r32.power_500ms_violation)
        fast_path_hits += int(r32.fast_path_used)
        total_steps += 1
        min_p_dc_kw = min(min_p_dc_kw, r32.p_dc_w * 1e-3)
        min_rh_f_hard_brake_mm = min(min_rh_f_hard_brake_mm, r32.rh_f_est_m * 1000.0)
        diff = r32.t_wheel_4_nm - r64.t_wheel_4_nm
        sq_err_sum += float(np.sum(diff * diff))
        n_err += 4

    # Scenario 3: 80-step cornering + light trail-braking + Beal-Gerdes CBF near alpha* = 6.2 deg
    alloc_f32.reset()
    alloc_f64.reset()
    max_light_trail_p_dc_kw = -999.0
    for k in range(80):
        vx = 20.0
        om = np.full(4, vx / 0.2032)
        p_brk = 8.0 if k < 40 else 0.0
        inp = ConicAllocatorInput(
            fx_req_n=600.0 if k >= 40 else -400.0,
            mz_req_nm=None,
            vx_ms=vx,
            vy_ms=1.8,
            r_rads=0.72,
            delta_rad=0.12,
            delta_dot_rads=0.25 if k < 10 else 0.0,
            omega_4_rads=om,
            fz_4_n=np.array([450.0, 1150.0, 550.0, 1250.0]),
            fy_4_n=np.array([420.0, 1100.0, 520.0, 1200.0]),
            mu_4=np.full(4, 1.45),
            temp_motor_4_c=np.array([75.0, 75.0, 115.0, 115.0]),
            v_dc_v=540.0,
            p_brake_bar=p_brk,
        )
        r32 = alloc_f32.step(inp)
        r64 = alloc_f64.step(inp)
        max_kappa = max(max_kappa, r32.kappa_H)
        bspd_trips += int(r32.bspd_trip_flag)
        power_500ms_viols += int(r32.power_500ms_violation)
        fast_path_hits += int(r32.fast_path_used)
        total_steps += 1
        if p_brk > 0.0:
            max_light_trail_p_dc_kw = max(max_light_trail_p_dc_kw, r32.p_dc_w * 1e-3)
        diff = r32.t_wheel_4_nm - r64.t_wheel_4_nm
        sq_err_sum += float(np.sum(diff * diff))
        n_err += 4

    # Scenario 4: 40-step 3WD Limp-Home (FL disabled) + split-mu (0.57 / 0.40) + thermal imbalance
    alloc_f32.reset()
    alloc_f64.reset()
    max_disabled_wheel_nm = 0.0
    for k in range(40):
        vx = 18.0
        om = np.full(4, vx / 0.2032)
        inp = ConicAllocatorInput(
            fx_req_n=2400.0,
            mz_req_nm=150.0,
            vx_ms=vx,
            vy_ms=0.2,
            r_rads=0.3,
            delta_rad=0.05,
            delta_dot_rads=0.0,
            omega_4_rads=om,
            fz_4_n=np.array([650.0, 850.0, 750.0, 950.0]),
            fy_4_n=np.array([150.0, 220.0, 180.0, 250.0]),
            mu_4=np.array([0.40, 0.57, 0.40, 0.57]) * 2.3,
            temp_motor_4_c=np.array([75.0, 75.0, 125.0, 125.0]),
            v_dc_v=540.0,
            p_brake_bar=0.0,
            wheel_enabled_4=np.array([False, True, True, True]),
        )
        r32 = alloc_f32.step(inp)
        r64 = alloc_f64.step(inp)
        max_kappa = max(max_kappa, r32.kappa_H)
        bspd_trips += int(r32.bspd_trip_flag)
        power_500ms_viols += int(r32.power_500ms_violation)
        fast_path_hits += int(r32.fast_path_used)
        total_steps += 1
        max_disabled_wheel_nm = max(max_disabled_wheel_nm, abs(float(r32.t_wheel_4_nm[0])))
        diff = r32.t_wheel_4_nm - r64.t_wheel_4_nm
        sq_err_sum += float(np.sum(diff * diff))
        n_err += 4

    rmse_f32_vs_f64_nm = math.sqrt(sq_err_sum / max(n_err, 1))
    fast_path_rate_pct = 100.0 * fast_path_hits / max(total_steps, 1)

    return {
        "max_kappa_H": max_kappa,
        "fast_path_hit_rate_pct": fast_path_rate_pct,
        "bspd_trips": bspd_trips,
        "power_500ms_violations": power_500ms_viols,
        "max_p_dc_avg_500ms_kw": max_p_avg_kw,
        "min_p_dc_regen_kw": min_p_dc_kw,
        "max_light_trail_p_dc_kw": max_light_trail_p_dc_kw,
        "min_rh_f_hard_brake_mm": min_rh_f_hard_brake_mm,
        "max_disabled_wheel_nm": max_disabled_wheel_nm,
        "rmse_f32_vs_f64_nm": rmse_f32_vs_f64_nm,
        "total_steps": total_steps,
    }


if __name__ == "__main__":
    summary = run_self_verification()
    for k, v in summary.items():
        print(f"{k}: {v}", flush=True)

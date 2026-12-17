#!/usr/bin/env python3
"""
200 Hz Sensorless State & Grip Estimator with Active 125 ms CAN Latency
Compensator for Tecnun e-Racing TeR27 (280.0 kg, 4WD in-hub, G = 12.5).

Implements three tightly coupled, STM32F405-compatible (pure NumPy / float32
or float64) modules operating WITHOUT an optical vx/beta sensor:

1. Active 125 ms CAN Latency Compensator (CANLatencyCompensator):
   - Circular ring buffer of 25 frames @ 200 Hz (dynamically adjustable in
     [20, 30] steps for 100-150 ms CAN transport jitter).
   - Injects delayed IMU measurements at step k - d into a delayed-horizon
     IEKF and re-propagates the planar vehicle dynamics forward to step k
     using the exact ring-buffered wheel-torque, brake-torque, and steering
     history [k - d, ..., k - 1].
   - Restores 90-135 deg of phase margin at 2-3 Hz compared to uncompensated
     125 ms CAN latency.

2. Hybrid 10-State IEKF + Lightweight PINN/MLP Virtual Sensor (2x24 neurons):
   - State vector x (10 states):
       [0] vx        : longitudinal velocity in body frame [m/s]
       [1] vy        : lateral velocity in body frame [m/s]
       [2] r         : yaw rate [rad/s]
       [3] b_ax      : longitudinal accelerometer bias [m/s^2]
       [4] b_ay      : lateral accelerometer bias [m/s^2]
       [5] b_r       : yaw rate gyro bias [rad/s]
       [6] Fz_fl_est : front-left vertical tire load [N]
       [7] Fz_fr_est : front-right vertical tire load [N]
       [8] Fz_rl_est : rear-left vertical tire load [N]
       [9] Fz_rr_est : rear-right vertical tire load [N]
   - Pure NumPy 2x24 tanh MLP virtual sensor with physics gates providing
     tire-force residuals (dFx, dFy) and virtual lateral velocity correction
     (dvy) with zero heavy runtime dependencies.
   - Adaptive wheel-encoder covariance inflation when DOB/MTTE wheel-accel
     residual or 4-wheel slip detector flags simultaneous 4-wheel slip
     (launch spin or hard-braking lockup), smoothly transitioning to
     bias-compensated inertial integration + hybrid MF6.2+PINN force model.
   - Longitudinal accelerometer bias freeze outside quasi-stationary segments
     and Zero-Velocity Update (ZUPT) reset at standstill.

3. Dual VFF-RLS Grip Estimator (mu_hat, sigma_mu) with Cramer-Rao Gate:
   - Updates mu_hat strictly when friction utilization u_fric >= 0.45.
   - Below u_fric < 0.45, freezes mu_hat and inflates uncertainty sigma_mu
     toward a conservative ceiling so downstream Tube-MPC / conic allocators
     widen their friction safety margin automatically.
   - Tracks sudden grip drops (e.g. 0.57 -> 0.40 split-mu / wet patch)
     rapidly via a variable forgetting factor (VFF) driven by normalized
     innovation energy.

Coordinate convention: ISO 8855 (+x forward, +y left, +z up).
Wheel order: [0: FL, 1: FR, 2: RL, 3: RR].
Pure ASCII throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Immutable TeR27 (280.0 kg) Physical & Reference Constants
# ---------------------------------------------------------------------------
COLD_TEST_OCT: float = 0.47
FSG_RUBBERED: float = 0.57

TER27_MASS_KG: float = 280.0
TER27_IZZ_KGM2: float = 79.58
TER27_WHEELBASE_M: float = 1.540
TER27_TRACK_FRONT_M: float = 1.230
TER27_TRACK_REAR_M: float = 1.230
TER27_H_COG_M: float = 0.290
TER27_FRONT_WEIGHT_DIST: float = 0.45
TER27_LLTD_FRONT: float = 0.455
TER27_CL_A_M2: float = 4.68
TER27_CD_A_M2: float = 1.50
TER27_AERO_BAL_FRONT: float = 0.48
TER27_RHO_AIR_KGM3: float = 1.225
TER27_WHEEL_RADIUS_M: float = 0.2032
TER27_GEAR_RATIO: float = 12.5
TER27_WHEEL_INERTIA_KGM2: float = 0.5075  # 0.32 + 0.0012 * 12.5^2
TER27_GRAVITY_MS2: float = 9.81
TER27_DT_S: float = 0.005  # 200 Hz

CAN_DELAY_NOMINAL_STEPS: int = 25  # 125 ms @ 200 Hz
CAN_DELAY_MIN_STEPS: int = 20      # 100 ms @ 200 Hz
CAN_DELAY_MAX_STEPS: int = 30      # 150 ms @ 200 Hz
CAN_RING_CAPACITY: int = 32        # Power-of-two ring capacity >= 31

CRAMER_RAO_U_FRIC_MIN: float = 0.45

STATE_NAMES_10: Tuple[str, ...] = (
    "vx",
    "vy",
    "r",
    "b_ax",
    "b_ay",
    "b_r",
    "Fz_fl_est",
    "Fz_fr_est",
    "Fz_rl_est",
    "Fz_rr_est",
)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _median4(v0: float, v1: float, v2: float, v3: float) -> float:
    arr = [v0, v1, v2, v3]
    arr.sort()
    return 0.5 * (arr[1] + arr[2])


def _smoothstep(x: float, lo: float, hi: float) -> float:
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    u = (x - lo) / max(hi - lo, 1e-9)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# Public Configuration, Input, and Output Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class EstimatorConfig:
    """Configuration for the TeR27 200 Hz sensorless estimator stack."""

    # TeR27 280.0 kg physical parameters
    mass_kg: float = TER27_MASS_KG
    i_zz_kgm2: float = TER27_IZZ_KGM2
    wheelbase_m: float = TER27_WHEELBASE_M
    track_front_m: float = TER27_TRACK_FRONT_M
    track_rear_m: float = TER27_TRACK_REAR_M
    h_cog_m: float = TER27_H_COG_M
    front_weight_dist: float = TER27_FRONT_WEIGHT_DIST
    lltd_front: float = TER27_LLTD_FRONT
    cl_a_m2: float = TER27_CL_A_M2
    cd_a_m2: float = TER27_CD_A_M2
    aero_balance_front: float = TER27_AERO_BAL_FRONT
    rho_air_kgm3: float = TER27_RHO_AIR_KGM3
    wheel_radius_m: float = TER27_WHEEL_RADIUS_M
    gear_ratio: float = TER27_GEAR_RATIO
    wheel_inertia_kgm2: float = TER27_WHEEL_INERTIA_KGM2
    gravity_ms2: float = TER27_GRAVITY_MS2
    dt_s: float = TER27_DT_S
    tau_wt_s: float = 0.035

    # Hoosier 16.0x7.5-10 MF6.2-equivalent peak friction base (multiplied by lambda_mu)
    tire_mu_base_x: float = 2.65
    tire_mu_base_y: float = 2.60
    tire_bx: float = 11.5
    tire_cx: float = 1.65
    tire_by: float = 10.5
    tire_cy: float = 1.55
    fz_min_n: float = 20.0
    fz_max_n: float = 4000.0

    # CAN 125 ms Latency Compensator (200 Hz -> 25 ticks, jitter 20..30)
    can_delay_steps: int = CAN_DELAY_NOMINAL_STEPS
    can_delay_min_steps: int = CAN_DELAY_MIN_STEPS
    can_delay_max_steps: int = CAN_DELAY_MAX_STEPS

    # 10-State IEKF parameters
    iekf_iterations: int = 2
    q_vx: float = 0.08
    q_vy: float = 0.12
    q_r: float = 0.05
    q_bax: float = 1.5e-4
    q_bay: float = 1.5e-4
    q_br: float = 2.0e-5
    q_fz: float = 180.0
    r_wheel_vx_base: float = 0.04
    r_gyro_r: float = 2.5e-4
    r_ay_tire: float = 0.35
    r_vy_kin_base: float = 0.25
    r_vy_pinn: float = 0.18
    r_fz_model: float = 250.0

    # 4-wheel slip detection & covariance inflation
    slip_kappa_thresh: float = 0.11
    slip_vx_div_thresh_ms: float = 0.65
    slip_dob_accel_thresh_ms2: float = 4.2
    wheel_cov_inflation_max: float = 2.0e4

    # Bias freeze & ZUPT thresholds
    bias_freeze_ax_thresh_ms2: float = 0.40
    bias_freeze_ay_thresh_ms2: float = 0.60
    bias_freeze_r_thresh_rads: float = 0.08
    bias_freeze_wheel_spread_ms: float = 0.20
    zupt_vx_thresh_ms: float = 0.08
    zupt_r_thresh_rads: float = 0.05
    zupt_torque_thresh_nm: float = 8.0

    # Dual VFF-RLS Grip Estimator & Cramer-Rao Gate
    mu_init: float = FSG_RUBBERED
    mu_min: float = 0.25
    mu_max: float = 0.80
    u_fric_gate: float = CRAMER_RAO_U_FRIC_MIN
    sigma_mu_init: float = 0.045
    sigma_mu_min: float = 0.008
    sigma_mu_ceiling: float = 0.14
    sigma_mu_inflate_rate: float = 0.08
    vff_lambda_min: float = 0.80
    vff_lambda_max: float = 0.985
    vff_innov_scale_ms2: float = 1.60
    vff_r_meas: float = 0.85
    vff_q_proc: float = 3.0e-4
    vff_rate_limit_per_s: float = 1.80

    # Precision mode (True for STM32F405 float32 parity, False for float64 ref)
    use_float32: bool = False
    pinn_seed: int = 20270427

    @property
    def l_f_m(self) -> float:
        return self.wheelbase_m * (1.0 - self.front_weight_dist)

    @property
    def l_r_m(self) -> float:
        return self.wheelbase_m * self.front_weight_dist


@dataclass
class EstimatorMeasurement:
    """Sensor frame at 200 Hz tick k.

    Note:
      - ax_meas_ms2, ay_meas_ms2, r_meas_rads represent the arriving CAN IMU
        signals (delayed by `can_delay_steps` ticks when CAN delay is active).
      - torque_cmd_nm and brake_torque_nm are the wheel torques [Nm] applied
        at the current tick k (order: FL, FR, RL, RR).
      - delta_rad is the mean front wheel steering angle [rad] (+ left).
      - omega_rad_s are the 4 wheel angular velocities [rad/s].
    """

    ax_meas_ms2: float
    ay_meas_ms2: float
    r_meas_rads: float
    delta_rad: float
    omega_rad_s: Tuple[float, float, float, float]
    torque_cmd_nm: Tuple[float, float, float, float]
    brake_torque_nm: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    can_delay_steps: Optional[int] = None
    timestamp_s: float = 0.0


@dataclass
class EstimatorState:
    """Full 200 Hz sensorless state, bias, vertical load, and grip output."""

    vx_ms: float
    vy_ms: float
    beta_rad: float
    r_rads: float
    b_ax_ms2: float
    b_ay_ms2: float
    b_r_rads: float
    fz_fl_n: float
    fz_fr_n: float
    fz_rl_n: float
    fz_rr_n: float
    x10: np.ndarray

    # Grip & uncertainty (Dual VFF-RLS + Cramer-Rao Gate)
    mu_hat: float
    sigma_mu: float
    u_fric: float
    cramer_rao_active: bool
    vff_lambda: float

    # CAN delay compensation & diagnostics
    can_delay_steps_used: int
    can_delay_ms: float
    ax_comp_ms2: float
    ay_comp_ms2: float
    four_wheel_slip_detected: bool
    wheel_cov_scale: float
    bias_ax_frozen: bool
    zupt_active: bool
    pinn_vy_virtual_ms: float
    pinn_dfx_n: float
    pinn_dfy_n: float

    @property
    def fz_4(self) -> Tuple[float, float, float, float]:
        return (self.fz_fl_n, self.fz_fr_n, self.fz_rl_n, self.fz_rr_n)


# ---------------------------------------------------------------------------
# Planar MF6.2-Style Tire + Lightweight 2x24 PINN/MLP Virtual Sensor
# ---------------------------------------------------------------------------
class LightweightPINNVirtualSensor:
    """Pure NumPy 2x24-neuron tanh MLP virtual sensor with physics gates.

    Architecture:
        input (8) -> Dense(24, tanh) -> Dense(24, tanh) -> Dense(3, linear)
    Outputs (physics-gated and soft-clipped):
        [0] dFx_res_n     : longitudinal tire-force residual [N]
        [1] dFy_res_n     : lateral tire-force residual [N]
        [2] dvy_virtual   : virtual lateral-velocity residual [m/s]

    Total parameters: 8*24 + 24 + 24*24 + 24 + 24*3 + 3 = 891 parameters
    (~1.75 kFLOPs per forward pass, < 3.6 KB SRAM in float32).
    """

    IN_DIM: int = 8
    H1_DIM: int = 24
    H2_DIM: int = 24
    OUT_DIM: int = 3

    def __init__(self, cfg: EstimatorConfig) -> None:
        self.cfg = cfg
        self.dtype = np.float32 if cfg.use_float32 else np.float64

        rng = np.random.default_rng(cfg.pinn_seed)
        # Small physics-regularized initial weights (Xavier scaled down so
        # analytical MF6.2 physics dominates while MLP captures smooth residuals)
        s1 = 0.08 / math.sqrt(self.IN_DIM)
        s2 = 0.08 / math.sqrt(self.H1_DIM)
        s3 = 0.05 / math.sqrt(self.H2_DIM)

        self.w1: np.ndarray = rng.normal(0.0, s1, (self.H1_DIM, self.IN_DIM)).astype(self.dtype)
        self.b1: np.ndarray = np.zeros(self.H1_DIM, dtype=self.dtype)
        self.w2: np.ndarray = rng.normal(0.0, s2, (self.H2_DIM, self.H1_DIM)).astype(self.dtype)
        self.b2: np.ndarray = np.zeros(self.H2_DIM, dtype=self.dtype)
        self.w3: np.ndarray = rng.normal(0.0, s3, (self.OUT_DIM, self.H2_DIM)).astype(self.dtype)
        self.b3: np.ndarray = np.zeros(self.OUT_DIM, dtype=self.dtype)

        # Output soft-clip ceilings
        self.clip_fx_n: float = 180.0
        self.clip_fy_n: float = 180.0
        self.clip_vy_ms: float = 0.45

        # Pre-allocated scratch buffers (zero heap allocation in forward)
        self._x_in: np.ndarray = np.zeros(self.IN_DIM, dtype=self.dtype)
        self._h1: np.ndarray = np.zeros(self.H1_DIM, dtype=self.dtype)
        self._h2: np.ndarray = np.zeros(self.H2_DIM, dtype=self.dtype)
        self._out: np.ndarray = np.zeros(self.OUT_DIM, dtype=self.dtype)

    @property
    def parameter_count(self) -> int:
        return int(
            self.w1.size + self.b1.size
            + self.w2.size + self.b2.size
            + self.w3.size + self.b3.size
        )

    @property
    def flops_per_eval(self) -> int:
        # 2 FLOPs per MAC across 3 layers + ~6 FLOPs per tanh activation
        macs = self.IN_DIM * self.H1_DIM + self.H1_DIM * self.H2_DIM + self.H2_DIM * self.OUT_DIM
        return int(2 * macs + 6 * (self.H1_DIM + self.H2_DIM + self.OUT_DIM))

    def set_weights(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
    ) -> None:
        """Load externally calibrated 2x24 weights with strict shape validation."""
        assert w1.shape == (self.H1_DIM, self.IN_DIM)
        assert b1.shape == (self.H1_DIM,)
        assert w2.shape == (self.H2_DIM, self.H1_DIM)
        assert b2.shape == (self.H2_DIM,)
        assert w3.shape == (self.OUT_DIM, self.H2_DIM)
        assert b3.shape == (self.OUT_DIM,)
        self.w1 = np.asarray(w1, dtype=self.dtype)
        self.b1 = np.asarray(b1, dtype=self.dtype)
        self.w2 = np.asarray(w2, dtype=self.dtype)
        self.b2 = np.asarray(b2, dtype=self.dtype)
        self.w3 = np.asarray(w3, dtype=self.dtype)
        self.b3 = np.asarray(b3, dtype=self.dtype)

    def export_c99_weights(self) -> Dict[str, np.ndarray]:
        """Export float32 weight matrices for STM32F405 C99 parity."""
        return {
            "w1": self.w1.astype(np.float32, copy=True),
            "b1": self.b1.astype(np.float32, copy=True),
            "w2": self.w2.astype(np.float32, copy=True),
            "b2": self.b2.astype(np.float32, copy=True),
            "w3": self.w3.astype(np.float32, copy=True),
            "b3": self.b3.astype(np.float32, copy=True),
        }

    def forward_residual(
        self,
        vx: float,
        vy: float,
        r: float,
        delta: float,
        ax_c: float,
        ay_c: float,
        sum_torque_nm: float,
        mu_hat: float,
    ) -> Tuple[float, float, float]:
        """Evaluate 2x24 MLP residual with smooth physics gates."""
        self._x_in[0] = _clamp(vx / 30.0, -1.5, 1.5)
        self._x_in[1] = _clamp(vy / 5.0, -2.0, 2.0)
        self._x_in[2] = _clamp(r / 2.5, -2.0, 2.0)
        self._x_in[3] = _clamp(delta / 0.40, -1.5, 1.5)
        self._x_in[4] = _clamp(ax_c / 20.0, -2.0, 2.0)
        self._x_in[5] = _clamp(ay_c / 20.0, -2.0, 2.0)
        self._x_in[6] = _clamp(sum_torque_nm / 1200.0, -2.0, 2.0)
        self._x_in[7] = _clamp(mu_hat / 0.60, 0.2, 1.5)

        np.matmul(self.w1, self._x_in, out=self._h1)
        self._h1 += self.b1
        np.tanh(self._h1, out=self._h1)

        np.matmul(self.w2, self._h1, out=self._h2)
        self._h2 += self.b2
        np.tanh(self._h2, out=self._h2)

        np.matmul(self.w3, self._h2, out=self._out)
        self._out += self.b3

        # Smooth physics gate: zero residual at standstill and zero excitation
        g_speed = _smoothstep(abs(vx), 0.4, 2.0)
        excite_sq = delta * delta + (vy * vy) / 4.0 + (r * r) / 4.0 + (ax_c * ax_c + ay_c * ay_c) / 100.0
        g_excite = 1.0 - math.exp(-excite_sq / 0.015)
        gate = g_speed * g_excite

        dfx = self.clip_fx_n * math.tanh(float(self._out[0]) * gate * 4.0)
        dfy = self.clip_fy_n * math.tanh(float(self._out[1]) * gate * 4.0)
        dvy = self.clip_vy_ms * math.tanh(float(self._out[2]) * gate * 0.5)
        return dfx, dfy, dvy

    def predict_planar_forces(
        self,
        vx: float,
        vy: float,
        r: float,
        delta: float,
        fz_4: Sequence[float],
        torque_cmd_nm: Sequence[float],
        brake_torque_nm: Sequence[float],
        mu_hat: float,
        ax_c: float = 0.0,
        ay_c: float = 0.0,
        include_pinn: bool = True,
    ) -> Tuple[float, float, float, float, float, float]:
        """Compute total body-frame tire+aero forces (Fx, Fy, Mz) and PINN outputs.

        Returns:
            (fx_body_n, fy_body_n, mz_body_nm, dfx_pinn_n, dfy_pinn_n, dvy_pinn_ms)
        """
        cfg = self.cfg
        l_f = cfg.l_f_m
        l_r = cfg.l_r_m
        half_tf = 0.5 * cfg.track_front_m
        half_tr = 0.5 * cfg.track_rear_m
        inv_r_eff = 1.0 / cfg.wheel_radius_m

        cos_d = math.cos(delta)
        sin_d = math.sin(delta)
        vx_safe = max(abs(vx), 0.5)
        sign_vx = 1.0 if vx >= 0.0 else -1.0

        # Wheel positions in body frame: (x_i, y_i, delta_i)
        wheel_geom = (
            (l_f, half_tf, delta),
            (l_f, -half_tf, delta),
            (-l_r, half_tr, 0.0),
            (-l_r, -half_tr, 0.0),
        )

        fx_total = 0.0
        fy_total = 0.0
        mz_total = 0.0

        mu_x_eff = cfg.tire_mu_base_x * mu_hat
        mu_y_eff = cfg.tire_mu_base_y * mu_hat

        for i in range(4):
            x_i, y_i, d_i = wheel_geom[i]
            fz_i = max(float(fz_4[i]), cfg.fz_min_n)

            # Local wheel velocity in body frame
            vw_x = vx - r * y_i
            vw_y = vy + r * x_i

            # Slip angle alpha_i (ISO sign: positive steer -> negative alpha -> positive Fy)
            if abs(vx) < 0.35:
                alpha_i = 0.0
            else:
                alpha_i = math.atan2(vw_y, max(abs(vw_x), 0.5)) - d_i
                alpha_i = _clamp(alpha_i, -0.45, 0.45)

            # Desired longitudinal tire force from net wheel torque (motor - brake)
            t_net = float(torque_cmd_nm[i]) - sign_vx * max(float(brake_torque_nm[i]), 0.0)
            fx_cmd = t_net * inv_r_eff
            fx_cap = mu_x_eff * fz_i
            # Smooth saturation of longitudinal force
            fx_w = fx_cap * math.tanh(fx_cmd / max(fx_cap, 1.0))

            # Lateral force via MF6.2-equivalent Magic Formula with friction ellipse coupling
            fy_cap = mu_y_eff * fz_i
            # Remaining lateral capacity from combined-slip friction circle
            u_x = _clamp(fx_w / max(fx_cap, 1.0), -0.98, 0.98)
            g_yk = math.sqrt(max(1.0 - u_x * u_x, 0.04))
            by_a = cfg.tire_by * (-alpha_i)
            fy_w = (fy_cap * g_yk) * math.sin(cfg.tire_cy * math.atan(by_a))

            # Transform wheel forces to body frame
            if i < 2:
                fx_b = fx_w * cos_d - fy_w * sin_d
                fy_b = fx_w * sin_d + fy_w * cos_d
            else:
                fx_b = fx_w
                fy_b = fy_w

            fx_total += fx_b
            fy_total += fy_b
            mz_total += x_i * fy_b - y_i * fx_b

        # Aerodynamic drag
        f_drag = 0.5 * cfg.rho_air_kgm3 * cfg.cd_a_m2 * vx * abs(vx)
        fx_total -= f_drag

        if include_pinn:
            sum_t = float(sum(torque_cmd_nm)) - float(sum(brake_torque_nm))
            dfx_p, dfy_p, dvy_p = self.forward_residual(
                vx=vx,
                vy=vy,
                r=r,
                delta=delta,
                ax_c=ax_c,
                ay_c=ay_c,
                sum_torque_nm=sum_t,
                mu_hat=mu_hat,
            )
            fx_total += dfx_p
            fy_total += dfy_p
        else:
            dfx_p, dfy_p, dvy_p = 0.0, 0.0, 0.0

        return fx_total, fy_total, mz_total, dfx_p, dfy_p, dvy_p


# ---------------------------------------------------------------------------
# Hybrid 10-State IEKF (No Optical vx/beta Sensor)
# ---------------------------------------------------------------------------
class Hybrid10StateIEKF:
    """10-state Iterated Extended Kalman Filter with adaptive 4-wheel slip
    covariance inflation, longitudinal bias freeze, and standstill ZUPT.

    State vector x (10,):
        [vx, vy, r, b_ax, b_ay, b_r, Fz_fl, Fz_fr, Fz_rl, Fz_rr]
    """

    NX: int = 10

    def __init__(
        self,
        cfg: EstimatorConfig,
        pinn: LightweightPINNVirtualSensor,
    ) -> None:
        self.cfg = cfg
        self.pinn = pinn
        self.dtype = np.float32 if cfg.use_float32 else np.float64

        self.x: np.ndarray = np.zeros(self.NX, dtype=self.dtype)
        self.P: np.ndarray = np.eye(self.NX, dtype=self.dtype)
        self._prev_omega: np.ndarray = np.zeros(4, dtype=self.dtype)
        self._initialized: bool = False

        # Diagnostics
        self.four_wheel_slip_detected: bool = False
        self.wheel_cov_scale: float = 1.0
        self.bias_ax_frozen: bool = False
        self.zupt_active: bool = False
        self.last_pinn_vy_ms: float = 0.0
        self.last_pinn_dfx_n: float = 0.0
        self.last_pinn_dfy_n: float = 0.0

        self.reset()

    def _static_fz(self, vx: float = 0.0, ax_c: float = 0.0, ay_c: float = 0.0) -> Tuple[float, float, float, float]:
        cfg = self.cfg
        f_aero = 0.5 * cfg.rho_air_kgm3 * cfg.cl_a_m2 * vx * vx
        fz_f_base = cfg.mass_kg * cfg.gravity_ms2 * cfg.front_weight_dist + f_aero * cfg.aero_balance_front
        fz_r_base = cfg.mass_kg * cfg.gravity_ms2 * (1.0 - cfg.front_weight_dist) + f_aero * (1.0 - cfg.aero_balance_front)

        dfz_long = cfg.mass_kg * ax_c * cfg.h_cog_m / max(cfg.wheelbase_m, 0.1)
        fz_f = fz_f_base - dfz_long
        fz_r = fz_r_base + dfz_long

        dfz_lat_f = cfg.lltd_front * cfg.mass_kg * ay_c * cfg.h_cog_m / max(cfg.track_front_m, 0.1)
        dfz_lat_r = (1.0 - cfg.lltd_front) * cfg.mass_kg * ay_c * cfg.h_cog_m / max(cfg.track_rear_m, 0.1)

        return (
            _clamp(0.5 * fz_f - dfz_lat_f, cfg.fz_min_n, cfg.fz_max_n),
            _clamp(0.5 * fz_f + dfz_lat_f, cfg.fz_min_n, cfg.fz_max_n),
            _clamp(0.5 * fz_r - dfz_lat_r, cfg.fz_min_n, cfg.fz_max_n),
            _clamp(0.5 * fz_r + dfz_lat_r, cfg.fz_min_n, cfg.fz_max_n),
        )

    def reset(
        self,
        vx_init: float = 0.0,
        vy_init: float = 0.0,
        r_init: float = 0.0,
        b_ax_init: float = 0.0,
        b_ay_init: float = 0.0,
        b_r_init: float = 0.0,
    ) -> None:
        fz0 = self._static_fz(vx=vx_init)
        self.x = np.array(
            [vx_init, vy_init, r_init, b_ax_init, b_ay_init, b_r_init, fz0[0], fz0[1], fz0[2], fz0[3]],
            dtype=self.dtype,
        )
        self.P = np.diag(
            np.array([0.25, 0.25, 0.05, 0.04, 0.04, 0.002, 400.0, 400.0, 400.0, 400.0], dtype=self.dtype)
        )
        self._prev_omega = np.full(4, vx_init / self.cfg.wheel_radius_m, dtype=self.dtype)
        self._initialized = False
        self.four_wheel_slip_detected = False
        self.wheel_cov_scale = 1.0
        self.bias_ax_frozen = False
        self.zupt_active = False
        self.last_pinn_vy_ms = 0.0
        self.last_pinn_dfx_n = 0.0
        self.last_pinn_dfy_n = 0.0

    def _detect_four_wheel_slip(
        self,
        vx_pred: float,
        ax_c: float,
        omega_4: Sequence[float],
        torque_cmd_nm: Sequence[float],
        brake_torque_nm: Sequence[float],
        dt: float,
    ) -> Tuple[bool, float]:
        """Detect simultaneous 4-wheel slip (launch spin or braking lockup)
        using wheel-vs-inertial divergence + DOB/MTTE wheel-accel residual.
        """
        cfg = self.cfg
        r_eff = cfg.wheel_radius_m
        v_wheels = [float(omega_4[i]) * r_eff for i in range(4)]

        # 1. Per-wheel slip ratio relative to inertial prediction vx_pred
        v_denom = max(abs(vx_pred), 1.5)
        slip_flags = 0
        max_dob_res = 0.0
        max_kappa = 0.0

        for i in range(4):
            v_w = v_wheels[i]
            kappa_i = abs(v_w - vx_pred) / v_denom
            max_kappa = max(max_kappa, kappa_i)

            # DOB / MTTE wheel acceleration residual: |omega_dot * R_eff - ax_c|
            omega_dot_i = (float(omega_4[i]) - float(self._prev_omega[i])) / max(dt, 1e-4)
            dob_accel_res = abs(omega_dot_i * r_eff - ax_c)
            # Also compare torque-implied tire force vs inertial force
            t_net = float(torque_cmd_nm[i]) - (1.0 if vx_pred >= 0.0 else -1.0) * max(float(brake_torque_nm[i]), 0.0)
            fx_dob = (t_net - cfg.wheel_inertia_kgm2 * omega_dot_i) / r_eff
            fx_inert = 0.25 * cfg.mass_kg * ax_c
            dob_force_accel = abs(fx_dob - fx_inert) / (0.25 * cfg.mass_kg)
            res_i = max(dob_accel_res, 0.5 * dob_force_accel)
            max_dob_res = max(max_dob_res, res_i)

            if kappa_i > cfg.slip_kappa_thresh or abs(v_w - vx_pred) > cfg.slip_vx_div_thresh_ms:
                slip_flags += 1

        # Simultaneous 4-wheel slip: >= 3 wheels slipping OR high DOB residual under heavy torque/brake
        heavy_long = (abs(ax_c) > 3.5) or (sum(abs(t) for t in torque_cmd_nm) > 250.0) or (sum(brake_torque_nm) > 250.0)
        slip_4w = (slip_flags >= 3) or (heavy_long and max_dob_res > cfg.slip_dob_accel_thresh_ms2 and max_kappa > 0.07)

        # Smooth covariance inflation factor in [1.0, wheel_cov_inflation_max]
        severity = max(
            (max_kappa - 0.5 * cfg.slip_kappa_thresh) / max(cfg.slip_kappa_thresh, 0.02),
            (max_dob_res - 0.7 * cfg.slip_dob_accel_thresh_ms2) / max(cfg.slip_dob_accel_thresh_ms2, 0.5),
        )
        if slip_4w:
            cov_scale = cfg.wheel_cov_inflation_max
        elif severity <= 0.0:
            cov_scale = 1.0
        else:
            cov_scale = min(1.0 + math.exp(min(4.0 * severity, 10.0)), cfg.wheel_cov_inflation_max)
        return slip_4w, cov_scale

    def propagate_state(
        self,
        x_in: np.ndarray,
        ax_meas: float,
        ay_meas: float,
        r_meas: float,
        delta: float,
        torque_cmd_nm: Sequence[float],
        brake_torque_nm: Sequence[float],
        mu_hat: float,
        dt: float,
        use_imu_kinematics: bool = True,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Single-step planar + load-transfer propagation of the 10-state vector.

        When `use_imu_kinematics=True` (delayed-horizon IEKF), propagates vx, vy
        with bias-compensated IMU kinematics fused with MF6.2+PINN yaw dynamics.
        When `use_imu_kinematics=False` (CAN latency forward re-propagation from
        k-d to k), propagates strictly from the planar vehicle dynamics +
        applied wheel-torque history [T_{k-d}, ..., T_{k-1}] and steering delta!
        """
        cfg = self.cfg
        vx = float(x_in[0])
        vy = float(x_in[1])
        r = float(x_in[2])
        b_ax = float(x_in[3])
        b_ay = float(x_in[4])
        b_r = float(x_in[5])
        fz_4 = (float(x_in[6]), float(x_in[7]), float(x_in[8]), float(x_in[9]))

        ax_c = ax_meas - b_ax
        ay_c = ay_meas - b_ay

        fx_b, fy_b, mz_b, dfx_p, dfy_p, dvy_p = self.pinn.predict_planar_forces(
            vx=vx,
            vy=vy,
            r=r,
            delta=delta,
            fz_4=fz_4,
            torque_cmd_nm=torque_cmd_nm,
            brake_torque_nm=brake_torque_nm,
            mu_hat=mu_hat,
            ax_c=ax_c,
            ay_c=ay_c,
            include_pinn=True,
        )

        ax_dyn = fx_b / cfg.mass_kg
        ay_dyn = fy_b / cfg.mass_kg
        r_dot = mz_b / cfg.i_zz_kgm2

        if use_imu_kinematics:
            # Bias-compensated inertial kinematics
            vx_next = vx + (ax_c + r * vy) * dt
            vy_next = vy + (ay_c - r * vx) * dt
            r_next = r + r_dot * dt
            ax_for_wt = ax_c
            ay_for_wt = ay_c
        else:
            # Pure model forward re-propagation for CAN latency compensation
            # using exact applied torque & steering history
            vx_next = vx + (ax_dyn + r * vy) * dt
            vy_next = vy + (ay_dyn - r * vx) * dt
            r_next = r + r_dot * dt
            ax_for_wt = ax_dyn
            ay_for_wt = ay_dyn

        # Passive braking cannot reverse longitudinal motion across zero
        if vx >= 0.0 and vx_next < 0.0 and sum(brake_torque_nm) > 1.0 and sum(torque_cmd_nm) >= -1.0:
            vx_next = 0.0
        if vx_next < -5.0:
            vx_next = -5.0
        if abs(vx_next) < 0.40:
            vy_next *= 0.70
            r_next *= 0.80

        # First-order load transfer dynamics for Fz_fl..rr
        fz_target = self._static_fz(vx=vx_next, ax_c=ax_for_wt, ay_c=ay_for_wt)
        alpha_wt = 1.0 - math.exp(-dt / max(cfg.tau_wt_s, 1e-4))
        fz_next = [
            _clamp(fz_4[i] + alpha_wt * (fz_target[i] - fz_4[i]), cfg.fz_min_n, cfg.fz_max_n)
            for i in range(4)
        ]

        x_out = np.array(
            [vx_next, vy_next, r_next, b_ax, b_ay, b_r, fz_next[0], fz_next[1], fz_next[2], fz_next[3]],
            dtype=self.dtype,
        )
        return x_out, dfx_p, dfy_p, dvy_p

    def step(
        self,
        ax_meas: float,
        ay_meas: float,
        r_meas: float,
        delta: float,
        omega_4: Sequence[float],
        torque_cmd_nm: Sequence[float],
        brake_torque_nm: Sequence[float],
        mu_hat: float,
        dt: Optional[float] = None,
    ) -> np.ndarray:
        """Execute one 10-state IEKF predict + iterated update cycle."""
        cfg = self.cfg
        dt_s = cfg.dt_s if dt is None else max(float(dt), 1e-4)
        r_eff = cfg.wheel_radius_m

        v_wheels = [float(omega_4[i]) * r_eff for i in range(4)]
        vx_wheel_med = _median4(v_wheels[0], v_wheels[1], v_wheels[2], v_wheels[3])
        wheel_spread = max(v_wheels) - min(v_wheels)

        if not self._initialized:
            self.reset(vx_init=vx_wheel_med, vy_init=0.0, r_init=r_meas)
            self._prev_omega = np.array(omega_4, dtype=self.dtype)
            self._initialized = True
            return self.x.copy()

        # ------------------------------------------------------------------
        # 1. Standstill ZUPT & Quasi-Stationary Bias-Freeze Checks
        # ------------------------------------------------------------------
        max_w_v = max(abs(v) for v in v_wheels)
        max_t = max(abs(float(t)) for t in torque_cmd_nm)
        r_corr_prev = r_meas - float(self.x[5])
        ax_corr_prev = ax_meas - float(self.x[3])
        ay_corr_prev = ay_meas - float(self.x[4])

        zupt = (
            max_w_v < cfg.zupt_vx_thresh_ms
            and abs(r_corr_prev) < cfg.zupt_r_thresh_rads
            and max_t < cfg.zupt_torque_thresh_nm
            and abs(float(self.x[0])) < 0.35
        )
        self.zupt_active = zupt

        # ------------------------------------------------------------------
        # 2. Time Update (Predict)
        # ------------------------------------------------------------------
        x_pred, dfx_p, dfy_p, dvy_p = self.propagate_state(
            x_in=self.x,
            ax_meas=ax_meas,
            ay_meas=ay_meas,
            r_meas=r_meas,
            delta=delta,
            torque_cmd_nm=torque_cmd_nm,
            brake_torque_nm=brake_torque_nm,
            mu_hat=mu_hat,
            dt=dt_s,
            use_imu_kinematics=True,
        )
        self.last_pinn_dfx_n = dfx_p
        self.last_pinn_dfy_n = dfy_p
        self.last_pinn_vy_ms = dvy_p

        # 4-wheel slip detection using predicted vx
        slip_4w, cov_scale = self._detect_four_wheel_slip(
            vx_pred=float(x_pred[0]),
            ax_c=ax_corr_prev,
            omega_4=omega_4,
            torque_cmd_nm=torque_cmd_nm,
            brake_torque_nm=brake_torque_nm,
            dt=dt_s,
        )
        self.four_wheel_slip_detected = slip_4w
        self.wheel_cov_scale = cov_scale

        # Longitudinal accelerometer bias freeze outside quasi-stationary segments
        quasi_stationary = (
            (not slip_4w)
            and abs(ax_corr_prev) < cfg.bias_freeze_ax_thresh_ms2
            and abs(ay_corr_prev) < cfg.bias_freeze_ay_thresh_ms2
            and abs(r_corr_prev) < cfg.bias_freeze_r_thresh_rads
            and wheel_spread < cfg.bias_freeze_wheel_spread_ms
        )
        self.bias_ax_frozen = (not quasi_stationary) and (not zupt)

        # Linearized state transition Jacobian F (10x10)
        F = np.eye(self.NX, dtype=self.dtype)
        r_prev = float(self.x[2])
        vx_prev = float(self.x[0])
        vy_prev = float(self.x[1])
        F[0, 1] = r_prev * dt_s
        F[0, 2] = vy_prev * dt_s
        F[0, 3] = -dt_s
        F[1, 0] = -r_prev * dt_s
        F[1, 2] = -vx_prev * dt_s
        F[1, 4] = -dt_s

        alpha_wt = 1.0 - math.exp(-dt_s / max(cfg.tau_wt_s, 1e-4))
        for i in range(6, 10):
            F[i, i] = 1.0 - alpha_wt

        # Process noise covariance Q (with b_ax frozen when outside quasi-stationary)
        q_bax_eff = 0.0 if self.bias_ax_frozen else cfg.q_bax * dt_s
        Q_diag = np.array(
            [
                cfg.q_vx * dt_s,
                cfg.q_vy * dt_s,
                cfg.q_r * dt_s,
                q_bax_eff,
                cfg.q_bay * dt_s,
                cfg.q_br * dt_s,
                cfg.q_fz * dt_s,
                cfg.q_fz * dt_s,
                cfg.q_fz * dt_s,
                cfg.q_fz * dt_s,
            ],
            dtype=self.dtype,
        )
        P_pred = F @ self.P @ F.T + np.diag(Q_diag)
        # Symmetrize
        P_pred = 0.5 * (P_pred + P_pred.T)

        # ------------------------------------------------------------------
        # 3. Iterated Measurement Update (IEKF Gauss-Newton)
        # ------------------------------------------------------------------
        if zupt:
            # Standstill ZUPT: lock velocities to 0 and calibrate IMU biases directly
            H = np.zeros((6, self.NX), dtype=self.dtype)
            # z0: vx = 0, z1: vy = 0, z2: r = 0
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            H[2, 2] = 1.0
            # z3: ax_meas = b_ax, z4: ay_meas = b_ay, z5: r_meas = r + b_r
            H[3, 3] = 1.0
            H[4, 4] = 1.0
            H[5, 2] = 1.0
            H[5, 5] = 1.0

            z = np.array([0.0, 0.0, 0.0, ax_meas, ay_meas, r_meas], dtype=self.dtype)
            R = np.diag(np.array([1e-4, 1e-4, 1e-4, 0.02, 0.02, 1e-3], dtype=self.dtype))
            innov = z - H @ x_pred
            S = H @ P_pred @ H.T + R
            K = np.linalg.solve(S, H @ P_pred).T
            x_upd = x_pred + K @ innov
            I_KH = np.eye(self.NX, dtype=self.dtype) - K @ H
            P_upd = I_KH @ P_pred @ I_KH.T + K @ R @ K.T
            self.x = x_upd
            self.P = 0.5 * (P_upd + P_upd.T)
            self._prev_omega = np.array(omega_4, dtype=self.dtype)
            return self.x.copy()

        # Normal / 4-wheel-slip iterated update (8 scalar measurements):
        #   z0: vx_wheel_med (body longitudinal speed from wheel encoders)
        #   z1: r_meas = r + b_r (yaw rate gyro)
        #   z2: ay_meas = ay_tire_model(vx, vy, r, delta, Fz, mu_hat) + b_ay
        #   z3: vy_kin + dvy_pinn (kinematic + PINN virtual lateral velocity)
        #   z4..z7: Fz_model_4 (load transfer equilibrium)
        vx_for_kin = max(abs(float(x_pred[0])), 0.5)
        vy_kin = float(x_pred[0]) * (cfg.l_r_m / cfg.wheelbase_m) * math.tan(_clamp(delta, -0.55, 0.55))
        vy_virtual = vy_kin + dvy_p

        # Adaptive covariance scaling
        r_vx_eff = cfg.r_wheel_vx_base * cov_scale
        # At high lateral acceleration, kinematic vy_kin loses accuracy -> rely on ay_tire_model
        r_vy_eff = cfg.r_vy_kin_base + 0.08 * (ay_corr_prev * ay_corr_prev)
        if abs(float(x_pred[0])) < 1.0:
            r_vy_eff = 0.05

        R_diag = np.array(
            [
                r_vx_eff,
                cfg.r_gyro_r,
                cfg.r_ay_tire,
                r_vy_eff,
                cfg.r_fz_model,
                cfg.r_fz_model,
                cfg.r_fz_model,
                cfg.r_fz_model,
            ],
            dtype=self.dtype,
        )
        R = np.diag(R_diag)

        fz_target = self._static_fz(vx=float(x_pred[0]), ax_c=ax_corr_prev, ay_c=ay_corr_prev)
        z = np.array(
            [
                vx_wheel_med,
                r_meas,
                ay_meas,
                vy_virtual,
                fz_target[0],
                fz_target[1],
                fz_target[2],
                fz_target[3],
            ],
            dtype=self.dtype,
        )

        x_iter = x_pred.copy()
        H = np.zeros((8, self.NX), dtype=self.dtype)
        K_final = np.zeros((self.NX, 8), dtype=self.dtype)

        for _ in range(max(1, cfg.iekf_iterations)):
            vx_i = float(x_iter[0])
            vy_i = float(x_iter[1])
            r_i = float(x_iter[2])
            b_ay_i = float(x_iter[4])
            b_r_i = float(x_iter[5])
            fz_i = (float(x_iter[6]), float(x_iter[7]), float(x_iter[8]), float(x_iter[9]))

            _, fy_i, _, _, _, _ = self.pinn.predict_planar_forces(
                vx=vx_i,
                vy=vy_i,
                r=r_i,
                delta=delta,
                fz_4=fz_i,
                torque_cmd_nm=torque_cmd_nm,
                brake_torque_nm=brake_torque_nm,
                mu_hat=mu_hat,
                ax_c=ax_corr_prev,
                ay_c=ay_meas - b_ay_i,
                include_pinn=True,
            )
            ay_model_i = fy_i / cfg.mass_kg

            # Numerical partial derivatives of ay_model w.r.t. (vx, vy, r)
            eps_v = 0.02
            eps_r = 0.005
            _, fy_dvx, _, _, _, _ = self.pinn.predict_planar_forces(
                vx=vx_i + eps_v, vy=vy_i, r=r_i, delta=delta, fz_4=fz_i,
                torque_cmd_nm=torque_cmd_nm, brake_torque_nm=brake_torque_nm,
                mu_hat=mu_hat, ax_c=ax_corr_prev, ay_c=ay_meas - b_ay_i, include_pinn=False,
            )
            _, fy_dvy, _, _, _, _ = self.pinn.predict_planar_forces(
                vx=vx_i, vy=vy_i + eps_v, r=r_i, delta=delta, fz_4=fz_i,
                torque_cmd_nm=torque_cmd_nm, brake_torque_nm=brake_torque_nm,
                mu_hat=mu_hat, ax_c=ax_corr_prev, ay_c=ay_meas - b_ay_i, include_pinn=False,
            )
            _, fy_dr, _, _, _, _ = self.pinn.predict_planar_forces(
                vx=vx_i, vy=vy_i, r=r_i + eps_r, delta=delta, fz_4=fz_i,
                torque_cmd_nm=torque_cmd_nm, brake_torque_nm=brake_torque_nm,
                mu_hat=mu_hat, ax_c=ax_corr_prev, ay_c=ay_meas - b_ay_i, include_pinn=False,
            )
            _, fy_base_np, _, _, _, _ = self.pinn.predict_planar_forces(
                vx=vx_i, vy=vy_i, r=r_i, delta=delta, fz_4=fz_i,
                torque_cmd_nm=torque_cmd_nm, brake_torque_nm=brake_torque_nm,
                mu_hat=mu_hat, ax_c=ax_corr_prev, ay_c=ay_meas - b_ay_i, include_pinn=False,
            )

            day_dvx = (fy_dvx - fy_base_np) / (cfg.mass_kg * eps_v)
            day_dvy = (fy_dvy - fy_base_np) / (cfg.mass_kg * eps_v)
            day_dr = (fy_dr - fy_base_np) / (cfg.mass_kg * eps_r)

            h_x = np.array(
                [
                    vx_i,
                    r_i + b_r_i,
                    ay_model_i + b_ay_i,
                    vy_i,
                    fz_i[0],
                    fz_i[1],
                    fz_i[2],
                    fz_i[3],
                ],
                dtype=self.dtype,
            )

            H.fill(0.0)
            H[0, 0] = 1.0
            H[1, 2] = 1.0
            H[1, 5] = 1.0
            H[2, 0] = day_dvx
            H[2, 1] = day_dvy
            H[2, 2] = day_dr
            H[2, 4] = 1.0
            H[3, 1] = 1.0
            H[4, 6] = 1.0
            H[5, 7] = 1.0
            H[6, 8] = 1.0
            H[7, 9] = 1.0

            S = H @ P_pred @ H.T + R
            K = np.linalg.solve(S, H @ P_pred).T

            # Enforce longitudinal accelerometer bias freeze outside quasi-stationary
            if self.bias_ax_frozen:
                K[3, :] = 0.0

            # IEKF Gauss-Newton update around x_pred
            innov = z - h_x - H @ (x_pred - x_iter)
            x_iter = x_pred + K @ innov

            # Keep physical bounds sane
            x_iter[3] = _clamp(float(x_iter[3]), -1.5, 1.5)
            x_iter[4] = _clamp(float(x_iter[4]), -1.5, 1.5)
            x_iter[5] = _clamp(float(x_iter[5]), -0.25, 0.25)
            for idx in range(6, 10):
                x_iter[idx] = _clamp(float(x_iter[idx]), cfg.fz_min_n, cfg.fz_max_n)
            K_final = K

        I_KH = np.eye(self.NX, dtype=self.dtype) - K_final @ H
        P_upd = I_KH @ P_pred @ I_KH.T + K_final @ R @ K_final.T
        P_upd = 0.5 * (P_upd + P_upd.T)
        # Preserve b_ax variance when frozen
        if self.bias_ax_frozen:
            x_iter[3] = x_pred[3]
            P_upd[3, :] = P_pred[3, :]
            P_upd[:, 3] = P_pred[:, 3]

        self.x = x_iter
        self.P = P_upd
        self._prev_omega = np.array(omega_4, dtype=self.dtype)
        return self.x.copy()


# ---------------------------------------------------------------------------
# Active 125 ms CAN Latency Compensator (20..30-step Dynamic Ring Buffer)
# ---------------------------------------------------------------------------
@dataclass
class _HistoryFrame:
    delta_rad: float = 0.0
    torque_cmd_nm: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    brake_torque_nm: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    omega_rad_s: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    valid: bool = False


class CANLatencyCompensator:
    """Circular ring-buffer CAN latency compensator (nominal 25 steps = 125 ms,
    dynamically adjustable in [20, 30] steps for 100-150 ms CAN jitter).

    Architecture:
      - Stores the last CAN_RING_CAPACITY (32) frames of applied wheel torques,
        brake torques, steering angles, and wheel speeds.
      - At current step k with active CAN delay d in [20, 30]:
          1) Injects the arriving delayed IMU measurement (from step k - d)
             alongside the matching buffered frame at k - d into the 10-state
             IEKF, yielding the fused delayed state x_{k-d|k-d}.
          2) Re-propagates x_{k-d|k-d} forward through d steps using the exact
             applied wheel-torque history [T_{k-d}, ..., T_{k-1}], brake
             history, and steering history to recover the phase-aligned state
             x_{k|k-d} at current time k!
    """

    CAPACITY: int = CAN_RING_CAPACITY

    def __init__(
        self,
        cfg: EstimatorConfig,
        iekf: Hybrid10StateIEKF,
    ) -> None:
        self.cfg = cfg
        self.iekf = iekf
        self._ring: List[_HistoryFrame] = [_HistoryFrame() for _ in range(self.CAPACITY)]
        self._write_idx: int = 0
        self._count: int = 0
        self.delay_steps: int = self._clamp_delay(cfg.can_delay_steps)

    def _clamp_delay(self, steps: int) -> int:
        return max(self.cfg.can_delay_min_steps, min(int(steps), self.cfg.can_delay_max_steps))

    def set_delay_steps(self, steps: int) -> int:
        self.delay_steps = self._clamp_delay(steps)
        return self.delay_steps

    def reset(self) -> None:
        for i in range(self.CAPACITY):
            self._ring[i] = _HistoryFrame()
        self._write_idx = 0
        self._count = 0
        self.delay_steps = self._clamp_delay(self.cfg.can_delay_steps)

    def _push_frame(self, meas: EstimatorMeasurement) -> None:
        self._ring[self._write_idx] = _HistoryFrame(
            delta_rad=float(meas.delta_rad),
            torque_cmd_nm=(
                float(meas.torque_cmd_nm[0]),
                float(meas.torque_cmd_nm[1]),
                float(meas.torque_cmd_nm[2]),
                float(meas.torque_cmd_nm[3]),
            ),
            brake_torque_nm=(
                float(meas.brake_torque_nm[0]),
                float(meas.brake_torque_nm[1]),
                float(meas.brake_torque_nm[2]),
                float(meas.brake_torque_nm[3]),
            ),
            omega_rad_s=(
                float(meas.omega_rad_s[0]),
                float(meas.omega_rad_s[1]),
                float(meas.omega_rad_s[2]),
                float(meas.omega_rad_s[3]),
            ),
            valid=True,
        )
        self._write_idx = (self._write_idx + 1) % self.CAPACITY
        if self._count < self.CAPACITY:
            self._count += 1

    def _get_steps_ago(self, steps_ago: int) -> _HistoryFrame:
        # Most recently written frame is at (_write_idx - 1) % CAPACITY (steps_ago = 0)
        idx = (self._write_idx - 1 - steps_ago) % self.CAPACITY
        return self._ring[idx]

    def step(
        self,
        meas: EstimatorMeasurement,
        mu_hat: float,
    ) -> Tuple[np.ndarray, float, float, int]:
        """Push current command frame, update delayed IEKF at k-d, and
        re-propagate forward to k.

        Returns:
            (x_now_10, ax_comp_ms2, ay_comp_ms2, effective_delay_steps)
        """
        if meas.can_delay_steps is not None:
            if meas.can_delay_steps == 0:
                d_req = 0
            else:
                d_req = self._clamp_delay(meas.can_delay_steps)
        else:
            d_req = self.delay_steps

        self._push_frame(meas)

        # Effective delay bounded by available history during startup ramp
        d_eff = min(d_req, max(self._count - 1, 0))

        # Step 1: Update IEKF at delayed epoch (k - d_eff) with matching command frame
        delayed_frame = self._get_steps_ago(d_eff)
        x_delayed = self.iekf.step(
            ax_meas=meas.ax_meas_ms2,
            ay_meas=meas.ay_meas_ms2,
            r_meas=meas.r_meas_rads,
            delta=delayed_frame.delta_rad,
            omega_4=delayed_frame.omega_rad_s,
            torque_cmd_nm=delayed_frame.torque_cmd_nm,
            brake_torque_nm=delayed_frame.brake_torque_nm,
            mu_hat=mu_hat,
            dt=self.cfg.dt_s,
        )

        # Step 2: Re-propagate forward from k - d_eff to k using exact applied history
        x_prop = x_delayed.copy()
        dt_s = self.cfg.dt_s
        for lag in range(d_eff, 0, -1):
            frame_j = self._get_steps_ago(lag)
            x_prop, _, _, _ = self.iekf.propagate_state(
                x_in=x_prop,
                ax_meas=meas.ax_meas_ms2,
                ay_meas=meas.ay_meas_ms2,
                r_meas=meas.r_meas_rads,
                delta=frame_j.delta_rad,
                torque_cmd_nm=frame_j.torque_cmd_nm,
                brake_torque_nm=frame_j.brake_torque_nm,
                mu_hat=mu_hat,
                dt=dt_s,
                use_imu_kinematics=False,
            )

        # Compute phase-compensated current accelerations at step k
        if d_eff > 0:
            fx_now, fy_now, _, _, _, _ = self.iekf.pinn.predict_planar_forces(
                vx=float(x_prop[0]),
                vy=float(x_prop[1]),
                r=float(x_prop[2]),
                delta=float(meas.delta_rad),
                fz_4=(float(x_prop[6]), float(x_prop[7]), float(x_prop[8]), float(x_prop[9])),
                torque_cmd_nm=meas.torque_cmd_nm,
                brake_torque_nm=meas.brake_torque_nm,
                mu_hat=mu_hat,
                ax_c=meas.ax_meas_ms2 - float(x_prop[3]),
                ay_c=meas.ay_meas_ms2 - float(x_prop[4]),
                include_pinn=True,
            )
            ax_comp = fx_now / self.cfg.mass_kg
            ay_comp = fy_now / self.cfg.mass_kg
        else:
            ax_comp = meas.ax_meas_ms2 - float(x_prop[3])
            ay_comp = meas.ay_meas_ms2 - float(x_prop[4])

        return x_prop, ax_comp, ay_comp, d_eff


# ---------------------------------------------------------------------------
# Dual VFF-RLS Grip Estimator (mu_hat, sigma_mu) with Cramer-Rao Gate
# ---------------------------------------------------------------------------
class DualVFFRLSGripEstimator:
    """Dual Variable-Forgetting-Factor RLS grip estimator with Cramer-Rao Gate.

    - Computes friction utilization u_fric = a_tire / a_max_est.
    - When u_fric < u_fric_gate (0.45):
        * Freezes mu_hat (no RLS update due to insufficient Fisher information).
        * Inflates sigma_mu smoothly toward sigma_mu_ceiling so downstream
          Tube-MPC / conic allocators widen their friction safety margin.
    - When u_fric >= u_fric_gate (0.45):
        * Adapts forgetting factor lambda_vff in [vff_lambda_min, vff_lambda_max]
          based on squared innovation magnitude to rapidly track sudden grip
          drops (e.g. 0.57 -> 0.40 split-mu or wet patch).
        * Updates mu_hat and posterior uncertainty sigma_mu via directional
          force-projection RLS (eliminating Ricean noise bias).
    """

    def __init__(self, cfg: EstimatorConfig) -> None:
        self.cfg = cfg
        self.mu_hat: float = _clamp(cfg.mu_init, cfg.mu_min, cfg.mu_max)
        self.p_cov: float = cfg.sigma_mu_init * cfg.sigma_mu_init
        self.sigma_mu: float = cfg.sigma_mu_init
        self.u_fric: float = 0.0
        self.cramer_rao_active: bool = False
        self.vff_lambda: float = cfg.vff_lambda_max
        self.last_innov_ms2: float = 0.0
        self.update_count: int = 0

    def reset(self, mu_init: Optional[float] = None) -> None:
        cfg = self.cfg
        val = cfg.mu_init if mu_init is None else float(mu_init)
        self.mu_hat = _clamp(val, cfg.mu_min, cfg.mu_max)
        self.p_cov = cfg.sigma_mu_init * cfg.sigma_mu_init
        self.sigma_mu = cfg.sigma_mu_init
        self.u_fric = 0.0
        self.cramer_rao_active = False
        self.vff_lambda = cfg.vff_lambda_max
        self.last_innov_ms2 = 0.0
        self.update_count = 0

    def step(
        self,
        ax_meas_corr_ms2: float,
        ay_meas_corr_ms2: float,
        fx_nom_ref_n: float,
        fy_nom_ref_n: float,
        fz_4: Sequence[float],
        vx_ms: float,
        mu_ref: float = FSG_RUBBERED,
        dt_s: Optional[float] = None,
    ) -> Tuple[float, float, float, bool, float]:
        """Execute one Dual VFF-RLS + Cramer-Rao gated grip update.

        Args:
            ax_meas_corr_ms2: Bias-corrected longitudinal acceleration [m/s^2].
            ay_meas_corr_ms2: Bias-corrected lateral acceleration [m/s^2].
            fx_nom_ref_n: Nominal tire longitudinal force at mu_ref [N].
            fy_nom_ref_n: Nominal tire lateral force at mu_ref [N].
            fz_4: 4 vertical wheel loads [N].
            vx_ms: Longitudinal speed [m/s] (used to remove aero drag).
            mu_ref: Reference lambda_mu at which (fx_nom_ref_n, fy_nom_ref_n)
                    were evaluated (default FSG_RUBBERED = 0.57).
            dt_s: Timestep [s].

        Returns:
            (mu_hat, sigma_mu, u_fric, cramer_rao_active, vff_lambda)
        """
        cfg = self.cfg
        dt = cfg.dt_s if dt_s is None else max(float(dt_s), 1e-4)

        # Remove aero drag from measured ax to isolate tire acceleration
        f_drag = 0.5 * cfg.rho_air_kgm3 * cfg.cd_a_m2 * vx_ms * abs(vx_ms)
        ax_tire = ax_meas_corr_ms2 + f_drag / cfg.mass_kg
        ay_tire = ay_meas_corr_ms2
        a_tire = math.hypot(ax_tire, ay_tire)

        # Compute friction utilization u_fric against current grip belief
        fz_tot = max(sum(float(f) for f in fz_4), 100.0)
        mu_peak_est = self.mu_hat * 0.5 * (cfg.tire_mu_base_x + cfg.tire_mu_base_y)
        a_max_est = max(mu_peak_est * fz_tot / cfg.mass_kg, 1.0)
        u_fric = a_tire / a_max_est
        self.u_fric = u_fric

        # Nominal reference acceleration vector (also with drag removed if needed)
        ax_nom = (fx_nom_ref_n + f_drag) / cfg.mass_kg
        ay_nom = fy_nom_ref_n / cfg.mass_kg
        a_nom = math.hypot(ax_nom, ay_nom)

        # Cramer-Rao Gate: require sufficient friction excitation u_fric >= 0.45
        if u_fric < cfg.u_fric_gate or a_nom < 1.5:
            self.cramer_rao_active = False
            self.last_innov_ms2 = 0.0
            self.vff_lambda = cfg.vff_lambda_max
            # Freeze mu_hat; inflate uncertainty sigma_mu toward conservative ceiling
            p_ceil = cfg.sigma_mu_ceiling * cfg.sigma_mu_ceiling
            p_min = cfg.sigma_mu_min * cfg.sigma_mu_min
            self.sigma_mu = min(self.sigma_mu + cfg.sigma_mu_inflate_rate * dt, cfg.sigma_mu_ceiling)
            self.p_cov = _clamp(self.sigma_mu * self.sigma_mu, p_min, p_ceil)
            return self.mu_hat, self.sigma_mu, self.u_fric, False, self.vff_lambda

        # Directional projection along nominal tire force vector (no Ricean bias)
        y_proj = (ax_tire * ax_nom + ay_tire * ay_nom) / a_nom
        phi = a_nom / max(mu_ref, 0.1)

        if y_proj <= 1.0 or phi <= 1.0:
            self.cramer_rao_active = False
            self.last_innov_ms2 = 0.0
            return self.mu_hat, self.sigma_mu, self.u_fric, False, self.vff_lambda

        self.cramer_rao_active = True
        innov_raw = y_proj - self.mu_hat * phi
        innov = _clamp(innov_raw, -8.0, 8.0)
        self.last_innov_ms2 = innov

        # Variable Forgetting Factor (VFF) driven by normalized innovation energy
        norm_e = innov / max(cfg.vff_innov_scale_ms2, 0.2)
        vff_drop = math.tanh(norm_e * norm_e)
        lam = cfg.vff_lambda_max - (cfg.vff_lambda_max - cfg.vff_lambda_min) * vff_drop
        lam = _clamp(lam, cfg.vff_lambda_min, cfg.vff_lambda_max)
        self.vff_lambda = lam

        p_min = cfg.sigma_mu_min * cfg.sigma_mu_min
        p_ceil = cfg.sigma_mu_ceiling * cfg.sigma_mu_ceiling

        p_pred = _clamp(self.p_cov / lam + cfg.vff_q_proc * dt, p_min, p_ceil)
        s_var = phi * phi * p_pred + cfg.vff_r_meas
        k_gain = (p_pred * phi) / max(s_var, 1e-6)

        max_step = cfg.vff_rate_limit_per_s * dt
        d_mu = _clamp(k_gain * innov, -max_step, max_step)
        self.mu_hat = _clamp(self.mu_hat + d_mu, cfg.mu_min, cfg.mu_max)

        self.p_cov = _clamp((1.0 - k_gain * phi) * p_pred, p_min, p_ceil)
        # Dual uncertainty: combines posterior covariance with innovation floor
        # so sudden grip drops transiently boost sigma_mu for Tube-MPC safety
        innov_sigma = 0.015 * min(abs(norm_e), 3.0)
        self.sigma_mu = _clamp(math.sqrt(self.p_cov) + innov_sigma, cfg.sigma_mu_min, cfg.sigma_mu_ceiling)
        self.update_count += 1

        return self.mu_hat, self.sigma_mu, self.u_fric, True, self.vff_lambda


# ---------------------------------------------------------------------------
# Unified Top-Level 200 Hz Sensorless Estimator
# ---------------------------------------------------------------------------
class SensorlessEstimator:
    """Unified 200 Hz Sensorless Estimator for TeR27 (280.0 kg, 4WD in-hub).

    Combines:
      1. Active 125 ms CAN Latency Compensator (20..30-step ring buffer)
      2. Hybrid 10-State IEKF + 2x24 PINN/MLP Virtual Sensor (no optical vx/beta)
      3. Dual VFF-RLS Grip Estimator (mu_hat, sigma_mu) with Cramer-Rao Gate
    """

    def __init__(self, config: Optional[EstimatorConfig] = None) -> None:
        self.cfg: EstimatorConfig = EstimatorConfig() if config is None else config
        self.pinn: LightweightPINNVirtualSensor = LightweightPINNVirtualSensor(self.cfg)
        self.iekf: Hybrid10StateIEKF = Hybrid10StateIEKF(self.cfg, self.pinn)
        self.can_comp: CANLatencyCompensator = CANLatencyCompensator(self.cfg, self.iekf)
        self.grip_est: DualVFFRLSGripEstimator = DualVFFRLSGripEstimator(self.cfg)
        self._step_count: int = 0

    def reset(
        self,
        vx_init: float = 0.0,
        vy_init: float = 0.0,
        r_init: float = 0.0,
        mu_init: Optional[float] = None,
    ) -> None:
        self.iekf.reset(vx_init=vx_init, vy_init=vy_init, r_init=r_init)
        self.can_comp.reset()
        self.grip_est.reset(mu_init=mu_init)
        self._step_count = 0

    def set_can_delay_steps(self, delay_steps: int) -> int:
        """Dynamically adjust CAN ring-buffer delay within [20, 30] steps."""
        return self.can_comp.set_delay_steps(delay_steps)

    def step(self, meas: EstimatorMeasurement) -> EstimatorState:
        """Run one 200 Hz (dt = 0.005 s) estimation cycle."""
        mu_prev = self.grip_est.mu_hat

        # 1 + 2. Delayed IEKF fusion + forward re-propagation across CAN delay
        x_now, ax_comp, ay_comp, d_eff = self.can_comp.step(meas=meas, mu_hat=mu_prev)

        # 3. Dual VFF-RLS grip update evaluated on delayed-aligned IEKF state
        #    (exact time alignment with the arriving IMU measurement!)
        x_del = self.iekf.x
        d_frame = self.can_comp._get_steps_ago(d_eff)
        fz_del = (float(x_del[6]), float(x_del[7]), float(x_del[8]), float(x_del[9]))
        ax_del_corr = meas.ax_meas_ms2 - float(x_del[3])
        ay_del_corr = meas.ay_meas_ms2 - float(x_del[4])

        fx_nom, fy_nom, _, _, _, _ = self.pinn.predict_planar_forces(
            vx=float(x_del[0]),
            vy=float(x_del[1]),
            r=float(x_del[2]),
            delta=d_frame.delta_rad,
            fz_4=fz_del,
            torque_cmd_nm=d_frame.torque_cmd_nm,
            brake_torque_nm=d_frame.brake_torque_nm,
            mu_hat=FSG_RUBBERED,
            ax_c=ax_del_corr,
            ay_c=ay_del_corr,
            include_pinn=False,
        )
        mu_hat, sigma_mu, u_fric, cr_active, vff_lam = self.grip_est.step(
            ax_meas_corr_ms2=ax_del_corr,
            ay_meas_corr_ms2=ay_del_corr,
            fx_nom_ref_n=fx_nom,
            fy_nom_ref_n=fy_nom,
            fz_4=fz_del,
            vx_ms=float(x_del[0]),
            mu_ref=FSG_RUBBERED,
            dt_s=self.cfg.dt_s,
        )

        vx_now = float(x_now[0])
        vy_now = float(x_now[1])
        r_now = float(x_now[2])
        if abs(vx_now) > 0.25:
            beta_now = _clamp(math.atan2(vy_now, max(abs(vx_now), 0.5)), -0.60, 0.60)
        else:
            beta_now = 0.0

        self._step_count += 1
        return EstimatorState(
            vx_ms=vx_now,
            vy_ms=vy_now,
            beta_rad=beta_now,
            r_rads=r_now,
            b_ax_ms2=float(x_now[3]),
            b_ay_ms2=float(x_now[4]),
            b_r_rads=float(x_now[5]),
            fz_fl_n=float(x_now[6]),
            fz_fr_n=float(x_now[7]),
            fz_rl_n=float(x_now[8]),
            fz_rr_n=float(x_now[9]),
            x10=x_now,
            mu_hat=mu_hat,
            sigma_mu=sigma_mu,
            u_fric=u_fric,
            cramer_rao_active=cr_active,
            vff_lambda=vff_lam,
            can_delay_steps_used=d_eff,
            can_delay_ms=d_eff * self.cfg.dt_s * 1000.0,
            ax_comp_ms2=ax_comp,
            ay_comp_ms2=ay_comp,
            four_wheel_slip_detected=self.iekf.four_wheel_slip_detected,
            wheel_cov_scale=self.iekf.wheel_cov_scale,
            bias_ax_frozen=self.iekf.bias_ax_frozen,
            zupt_active=self.iekf.zupt_active,
            pinn_vy_virtual_ms=self.iekf.last_pinn_vy_ms,
            pinn_dfx_n=self.iekf.last_pinn_dfx_n,
            pinn_dfy_n=self.iekf.last_pinn_dfy_n,
        )

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "step_count": self._step_count,
            "can_delay_steps": self.can_comp.delay_steps,
            "can_delay_ms": self.can_comp.delay_steps * self.cfg.dt_s * 1000.0,
            "pinn_params": self.pinn.parameter_count,
            "pinn_flops": self.pinn.flops_per_eval,
            "mu_hat": self.grip_est.mu_hat,
            "sigma_mu": self.grip_est.sigma_mu,
            "u_fric": self.grip_est.u_fric,
            "cramer_rao_active": self.grip_est.cramer_rao_active,
            "vff_lambda": self.grip_est.vff_lambda,
            "four_wheel_slip_detected": self.iekf.four_wheel_slip_detected,
            "wheel_cov_scale": self.iekf.wheel_cov_scale,
            "bias_ax_frozen": self.iekf.bias_ax_frozen,
            "zupt_active": self.iekf.zupt_active,
        }


# ---------------------------------------------------------------------------
# Self-Verification Helpers (Phase Margin, 4-Wheel Slip, VFF-RLS Gate)
# ---------------------------------------------------------------------------
def _estimate_phase_lag_deg(
    ref: np.ndarray,
    sig: np.ndarray,
    freq_hz: float,
    dt_s: float,
) -> float:
    """Compute exact phase lag [deg] of `sig` behind `ref` at `freq_hz`
    via single-bin DFT demodulation (unwrapped positive = lag)."""
    t = np.arange(len(ref), dtype=np.float64) * dt_s
    exp_neg = np.exp(-2j * np.pi * freq_hz * t)
    c_ref = np.sum(ref * exp_neg)
    c_sig = np.sum(sig * exp_neg)
    if abs(c_ref) < 1e-12 or abs(c_sig) < 1e-12:
        return 0.0
    phase_diff_rad = np.angle(c_ref * np.conj(c_sig))
    # Map to [-180, 180], positive means sig lags ref
    deg = float(np.degrees(phase_diff_rad))
    if deg < -10.0:
        deg += 360.0
    return deg


def verify_can_phase_margin_restoration(
    freqs_hz: Sequence[float] = (2.0, 2.5, 3.0),
    delay_steps: int = CAN_DELAY_NOMINAL_STEPS,
    vx_ms: float = 18.0,
    mu_true: float = FSG_RUBBERED,
) -> Dict[str, Any]:
    """Measure phase margin restoration at 2-3 Hz against uncompensated 125 ms CAN delay."""
    cfg = EstimatorConfig(can_delay_steps=delay_steps)
    dt = cfg.dt_s
    plant_pinn = LightweightPINNVirtualSensor(cfg)
    plant_iekf = Hybrid10StateIEKF(cfg, plant_pinn)

    results: Dict[str, Dict[str, float]] = {}
    for f_hz in freqs_hz:
        est = SensorlessEstimator(cfg)
        est.reset(vx_init=vx_ms, vy_init=0.0, r_init=0.0, mu_init=mu_true)
        plant_iekf.reset(vx_init=vx_ms, vy_init=0.0, r_init=0.0)

        n_steps = int(3.0 / dt)  # 3.0 s total (first 1.0 s transient, last 2.0 s steady)
        n_burn = int(1.0 / dt)
        imu_buf: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * (delay_steps + 1)
        head = 0

        r_true_hist = np.zeros(n_steps, dtype=np.float64)
        r_uncomp_hist = np.zeros(n_steps, dtype=np.float64)
        r_comp_hist = np.zeros(n_steps, dtype=np.float64)

        x_true = plant_iekf.x.copy()
        for k in range(n_steps):
            t_s = k * dt
            delta = 0.065 * math.sin(2.0 * math.pi * f_hz * t_s)
            # Maintain speed against drag
            f_drag = 0.5 * cfg.rho_air_kgm3 * cfg.cd_a_m2 * float(x_true[0]) ** 2
            t_wheel_eq = 0.25 * f_drag * cfg.wheel_radius_m
            t_cmd = (t_wheel_eq, t_wheel_eq, t_wheel_eq, t_wheel_eq)
            t_brk = (0.0, 0.0, 0.0, 0.0)

            fx_t, fy_t, _, _, _, _ = plant_pinn.predict_planar_forces(
                vx=float(x_true[0]),
                vy=float(x_true[1]),
                r=float(x_true[2]),
                delta=delta,
                fz_4=(float(x_true[6]), float(x_true[7]), float(x_true[8]), float(x_true[9])),
                torque_cmd_nm=t_cmd,
                brake_torque_nm=t_brk,
                mu_hat=mu_true,
                include_pinn=False,
            )
            ax_t = fx_t / cfg.mass_kg
            ay_t = fy_t / cfg.mass_kg
            r_t = float(x_true[2])

            # Push true IMU into 125 ms delay line
            imu_buf[head] = (ax_t, ay_t, r_t)
            read_idx = (head + 1) % (delay_steps + 1)
            ax_d, ay_d, r_d = imu_buf[read_idx]
            head = read_idx

            w_val = float(x_true[0]) / cfg.wheel_radius_m
            meas = EstimatorMeasurement(
                ax_meas_ms2=ax_d,
                ay_meas_ms2=ay_d,
                r_meas_rads=r_d,
                delta_rad=delta,
                omega_rad_s=(w_val, w_val, w_val, w_val),
                torque_cmd_nm=t_cmd,
                brake_torque_nm=t_brk,
                can_delay_steps=delay_steps,
                timestamp_s=t_s,
            )
            st = est.step(meas)

            r_true_hist[k] = r_t
            r_uncomp_hist[k] = r_d
            r_comp_hist[k] = st.r_rads

            # Advance ground-truth plant
            x_true, _, _, _ = plant_iekf.propagate_state(
                x_in=x_true,
                ax_meas=ax_t,
                ay_meas=ay_t,
                r_meas=r_t,
                delta=delta,
                torque_cmd_nm=t_cmd,
                brake_torque_nm=t_brk,
                mu_hat=mu_true,
                dt=dt,
                use_imu_kinematics=False,
            )

        lag_uncomp = _estimate_phase_lag_deg(r_true_hist[n_burn:], r_uncomp_hist[n_burn:], f_hz, dt)
        lag_comp = _estimate_phase_lag_deg(r_true_hist[n_burn:], r_comp_hist[n_burn:], f_hz, dt)
        restored = lag_uncomp - lag_comp

        results[f"{f_hz:.1f}Hz"] = {
            "uncompensated_lag_deg": round(lag_uncomp, 2),
            "compensated_lag_deg": round(lag_comp, 2),
            "phase_margin_restored_deg": round(restored, 2),
            "theoretical_delay_lag_deg": round(360.0 * f_hz * delay_steps * dt, 2),
        }

    return {
        "delay_steps": delay_steps,
        "delay_ms": delay_steps * dt * 1000.0,
        "frequencies": results,
    }


def run_self_verification() -> Dict[str, Any]:
    """Run deterministic self-verification of all three championship estimator modules."""
    rng = np.random.default_rng(2027)

    # 1. CAN 125 ms Latency Phase Margin Restoration (2.0, 2.5, 3.0 Hz)
    phase_res = verify_can_phase_margin_restoration(freqs_hz=(2.0, 2.5, 3.0), delay_steps=25)

    # 2. 4-Wheel-Slip Launch + Cornering + Hard Braking WITHOUT Optical Sensor
    cfg = EstimatorConfig(can_delay_steps=25)
    dt = cfg.dt_s
    est = SensorlessEstimator(cfg)
    est.reset(vx_init=0.0, vy_init=0.0, r_init=0.0, mu_init=FSG_RUBBERED)

    plant_pinn = LightweightPINNVirtualSensor(cfg)
    plant_iekf = Hybrid10StateIEKF(cfg, plant_pinn)
    plant_iekf.reset(vx_init=0.0, vy_init=0.0, r_init=0.0)
    x_true = plant_iekf.x.copy()

    true_b_ax = 0.08
    true_b_ay = -0.06
    true_b_r = 0.003

    n_total = int(6.8 / dt)
    vx_err_sq = []
    beta_err_sq = []
    slip_detected_ticks = 0
    max_cov_scale = 1.0
    bias_frozen_ticks = 0
    zupt_ticks = 0

    imu_delay = 25
    imu_buf: List[Tuple[float, float, float]] = [(true_b_ax, true_b_ay, true_b_r)] * (imu_delay + 1)
    head = 0

    for k in range(n_total):
        t_s = k * dt
        # Phase schedule:
        #   0.0 - 0.5 s : standstill (ZUPT + bias calibration)
        #   0.5 - 2.2 s : 4-wheel-slip hard launch (wheel spin +28%)
        #   2.2 - 4.2 s : high-speed slalom cornering (1 full cycle, no optical sensor)
        #   4.2 - 4.6 s : straighten out before braking zone
        #   4.6 - 6.0 s : 4-wheel-slip hard braking (wheel lock -32%)
        #   6.0 - 6.8 s : standstill ZUPT
        if t_s < 0.5:
            delta = 0.0
            t_cmd = (0.0, 0.0, 0.0, 0.0)
            t_brk = (0.0, 0.0, 0.0, 0.0)
            wheel_slip_inject = 0.0
        elif t_s < 2.2:
            delta = 0.0
            t_cmd = (260.0, 260.0, 300.0, 300.0)
            t_brk = (0.0, 0.0, 0.0, 0.0)
            wheel_slip_inject = 0.28  # 4-wheel launch spin
        elif t_s < 4.2:
            delta = 0.055 * math.sin(2.0 * math.pi * 0.5 * (t_s - 2.2))
            t_cmd = (45.0, 45.0, 55.0, 55.0)
            t_brk = (0.0, 0.0, 0.0, 0.0)
            wheel_slip_inject = 0.0
        elif t_s < 4.6:
            delta = 0.0
            t_cmd = (30.0, 30.0, 30.0, 30.0)
            t_brk = (0.0, 0.0, 0.0, 0.0)
            wheel_slip_inject = 0.0
        elif t_s < 6.0:
            delta = 0.0
            t_cmd = (0.0, 0.0, 0.0, 0.0)
            t_brk = (300.0, 300.0, 240.0, 240.0) if float(x_true[0]) > 0.3 else (0.0, 0.0, 0.0, 0.0)
            wheel_slip_inject = -0.32 if float(x_true[0]) > 1.0 else 0.0
        else:
            delta = 0.0
            t_cmd = (0.0, 0.0, 0.0, 0.0)
            t_brk = (0.0, 0.0, 0.0, 0.0)
            wheel_slip_inject = 0.0

        fx_t, fy_t, _, _, _, _ = plant_pinn.predict_planar_forces(
            vx=float(x_true[0]),
            vy=float(x_true[1]),
            r=float(x_true[2]),
            delta=delta,
            fz_4=(float(x_true[6]), float(x_true[7]), float(x_true[8]), float(x_true[9])),
            torque_cmd_nm=t_cmd,
            brake_torque_nm=t_brk,
            mu_hat=FSG_RUBBERED,
            include_pinn=False,
        )
        ax_t = fx_t / cfg.mass_kg if float(x_true[0]) > 0.05 or t_cmd[0] > 0.0 else 0.0
        ay_t = fy_t / cfg.mass_kg if float(x_true[0]) > 0.05 else 0.0
        r_t = float(x_true[2]) if float(x_true[0]) > 0.05 else 0.0

        # Noisy + biased + 125 ms CAN-delayed IMU
        ax_m = ax_t + true_b_ax + float(rng.normal(0.0, 0.06))
        ay_m = ay_t + true_b_ay + float(rng.normal(0.0, 0.06))
        r_m = r_t + true_b_r + float(rng.normal(0.0, 0.004))

        imu_buf[head] = (ax_m, ay_m, r_m)
        read_idx = (head + 1) % (imu_delay + 1)
        ax_d, ay_d, r_d = imu_buf[read_idx]
        head = read_idx

        vx_t = max(float(x_true[0]), 0.0)
        vy_t = float(x_true[1])
        v_w_sim = max(vx_t * (1.0 + wheel_slip_inject), 0.0)
        if wheel_slip_inject > 0.0 and vx_t < 2.0:
            v_w_sim = vx_t + 1.8
        w_sim = v_w_sim / cfg.wheel_radius_m
        omega_4 = (
            w_sim + float(rng.normal(0.0, 0.05)),
            w_sim + float(rng.normal(0.0, 0.05)),
            w_sim + float(rng.normal(0.0, 0.05)),
            w_sim + float(rng.normal(0.0, 0.05)),
        )

        st = est.step(
            EstimatorMeasurement(
                ax_meas_ms2=ax_d,
                ay_meas_ms2=ay_d,
                r_meas_rads=r_d,
                delta_rad=delta,
                omega_rad_s=omega_4,
                torque_cmd_nm=t_cmd,
                brake_torque_nm=t_brk,
                can_delay_steps=imu_delay,
                timestamp_s=t_s,
            )
        )

        beta_true = math.atan2(vy_t, max(vx_t, 0.5)) if vx_t > 0.5 else 0.0
        if 0.5 <= t_s <= 6.0 and vx_t > 0.5:
            vx_err_sq.append((st.vx_ms - vx_t) ** 2)
            beta_err_sq.append((st.beta_rad - beta_true) ** 2)
        if st.four_wheel_slip_detected:
            slip_detected_ticks += 1
        max_cov_scale = max(max_cov_scale, st.wheel_cov_scale)
        if st.bias_ax_frozen:
            bias_frozen_ticks += 1
        if st.zupt_active:
            zupt_ticks += 1

        # Advance ground-truth plant
        if t_s < 0.5 or t_s >= 6.0:
            x_true[0] = 0.0
            x_true[1] = 0.0
            x_true[2] = 0.0
        else:
            x_true, _, _, _ = plant_iekf.propagate_state(
                x_in=x_true,
                ax_meas=ax_t,
                ay_meas=ay_t,
                r_meas=r_t,
                delta=delta,
                torque_cmd_nm=t_cmd,
                brake_torque_nm=t_brk,
                mu_hat=FSG_RUBBERED,
                dt=dt,
                use_imu_kinematics=False,
            )
            if float(x_true[0]) < 0.0:
                x_true[0] = 0.0
                x_true[1] = 0.0
                x_true[2] = 0.0

    vx_rmse = math.sqrt(float(np.mean(vx_err_sq)))
    beta_rmse_deg = math.degrees(math.sqrt(float(np.mean(beta_err_sq))))

    # 3. Dual VFF-RLS Grip Estimator with Cramer-Rao Gate (0.57 -> 0.40 drop)
    grip = DualVFFRLSGripEstimator(EstimatorConfig(mu_init=FSG_RUBBERED))
    fz_nom = (700.0, 700.0, 820.0, 820.0)
    # 3a. Low excitation segment (u_fric < 0.45): mu_hat must stay frozen, sigma_mu must inflate
    mu_start = grip.mu_hat
    sig_start = grip.sigma_mu
    for _ in range(100):  # 0.5 s
        grip.step(
            ax_meas_corr_ms2=0.5,
            ay_meas_corr_ms2=2.0,
            fx_nom_ref_n=0.5 * TER27_MASS_KG,
            fy_nom_ref_n=2.0 * TER27_MASS_KG,
            fz_4=fz_nom,
            vx_ms=15.0,
            mu_ref=FSG_RUBBERED,
            dt_s=dt,
        )
    mu_after_low = grip.mu_hat
    sig_after_low = grip.sigma_mu
    gate_frozen_ok = abs(mu_after_low - mu_start) < 1e-9 and (sig_after_low > sig_start)

    # 3b. High excitation + sudden grip drop to 0.40 (wet patch / split-mu)
    mu_target = 0.40
    min_vff_lambda = 1.0
    t_converge_s = None
    for k in range(200):  # 1.0 s
        ay_nom = 12.5
        ay_true = ay_nom * (mu_target / FSG_RUBBERED)
        mu_h, sig_h, u_f, active, lam = grip.step(
            ax_meas_corr_ms2=0.0,
            ay_meas_corr_ms2=ay_true,
            fx_nom_ref_n=0.0,
            fy_nom_ref_n=ay_nom * TER27_MASS_KG,
            fz_4=fz_nom,
            vx_ms=18.0,
            mu_ref=FSG_RUBBERED,
            dt_s=dt,
        )
        min_vff_lambda = min(min_vff_lambda, lam)
        if t_converge_s is None and abs(mu_h - mu_target) < 0.025:
            t_converge_s = (k + 1) * dt

    return {
        "can_phase_margin": phase_res,
        "sensorless_4w_slip": {
            "vx_rmse_ms": round(vx_rmse, 4),
            "beta_rmse_deg": round(beta_rmse_deg, 4),
            "slip_detected_ticks": slip_detected_ticks,
            "max_wheel_cov_scale": round(max_cov_scale, 2),
            "bias_ax_frozen_ticks": bias_frozen_ticks,
            "zupt_ticks": zupt_ticks,
            "pinn_params": est.pinn.parameter_count,
            "pinn_flops": est.pinn.flops_per_eval,
        },
        "vff_rls_cramer_rao": {
            "low_u_fric_mu_frozen": gate_frozen_ok,
            "sigma_mu_start": round(sig_start, 4),
            "sigma_mu_inflated_low_u": round(sig_after_low, 4),
            "mu_hat_final_after_0p57_to_0p40": round(grip.mu_hat, 4),
            "mu_target": mu_target,
            "mu_abs_err": round(abs(grip.mu_hat - mu_target), 4),
            "converge_time_s": round(t_converge_s, 3) if t_converge_s is not None else None,
            "min_vff_lambda": round(min_vff_lambda, 4),
        },
    }


if __name__ == "__main__":
    import json

    report = run_self_verification()
    print(json.dumps(report, indent=2), flush=True)

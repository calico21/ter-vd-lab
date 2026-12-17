#!/usr/bin/env python3
"""
Layer 2: 200 Hz Real-Time Online Self-Calibration Engine (TeR_OnlineSysID).

Implements:
  - 4-state augmented kinematic observer (vx_hat, vy_hat, wz_hat, beta_hat)
  - 8-parameter PE-gated dimensionless VFF-RLS with smooth C^inf bounded
    projection, Huber/Cauchy outlier rejection, and Fisher information tracking
  - Exact 1-to-1 mathematical parity with strict ISO C99 ter_online_sysid.c (< 1e-8)

Pure ASCII only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from vd_correlation_lab.estimation.online_sysid.telemetry_stream_adapter import (
    OnlineTelemetryFrame,
    TelemetryStream,
)

PARAM_NAMES: Tuple[str, ...] = (
    "mu_peak_hat",
    "lambda_ca_hat",
    "lambda_cla_hat",
    "re_scale_f_hat",
    "re_scale_r_hat",
    "brake_gain_hat",
    "drag_scale_hat",
    "pedal_gain_hat",
)
NUM_PARAMS: int = len(PARAM_NAMES)


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@dataclass
class OnlineSysIdConfig:
    is_ter27_4wd: bool = True
    dt_s: float = 0.005
    mass_kg: float = 280.0
    m_eff_long_kg: float = 280.0 + (4.0 * 0.35) / (0.2032 * 0.2032)
    wheelbase_m: float = 1.540
    lf_m: float = 0.847
    lr_m: float = 0.693
    r_wheel_nom_m: float = 0.2032
    gravity_ms2: float = 9.81
    air_density_kgm3: float = 1.225
    cla_nom_m2: float = 4.68
    cda_nom_m2: float = 1.42
    f_roll_nom_n: float = 42.0
    c_alpha_f_nom_nrad: float = 22000.0
    c_alpha_r_nom_nrad: float = 26000.0
    k_pushrod_f_nm: float = 56000.0
    k_pushrod_r_nm: float = 76000.0
    pushrod_f_static_m: float = 0.0
    pushrod_r_static_m: float = 0.0
    k_brk_n_per_bar: float = 180.0

    init_params: np.ndarray = field(
        default_factory=lambda: np.array([1.15, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=np.float64)
    )
    lo_bounds: np.ndarray = field(
        default_factory=lambda: np.array([0.45, 0.65, 0.70, 0.95, 0.95, 0.70, 0.70, 0.75], dtype=np.float64)
    )
    hi_bounds: np.ndarray = field(
        default_factory=lambda: np.array([1.65, 1.35, 1.25, 1.05, 1.06, 1.30, 1.40, 1.30], dtype=np.float64)
    )
    p_init: np.ndarray = field(
        default_factory=lambda: np.array([0.10, 0.18, 0.09, 0.06, 0.06, 0.12, 0.12, 0.06], dtype=np.float64)
    )
    p_min: np.ndarray = field(
        default_factory=lambda: np.array([0.0025, 0.0012, 0.0015, 0.0005, 0.0005, 0.0020, 0.0020, 0.0015], dtype=np.float64)
    )
    p_max: np.ndarray = field(
        default_factory=lambda: np.array([0.16, 0.22, 0.12, 0.08, 0.08, 0.16, 0.16, 0.10], dtype=np.float64)
    )
    lam_min: np.ndarray = field(
        default_factory=lambda: np.array([0.850, 0.935, 0.945, 0.960, 0.960, 0.925, 0.935, 0.955], dtype=np.float64)
    )
    lam_max: np.ndarray = field(
        default_factory=lambda: np.array([0.9960, 0.9980, 0.9980, 0.9990, 0.9990, 0.9975, 0.9980, 0.9985], dtype=np.float64)
    )
    phi_ref: np.ndarray = field(
        default_factory=lambda: np.array([9.81, 1500.0, 600.0, 12.0, 12.0, 2200.0, 200.0, 1000.0], dtype=np.float64)
    )
    huber_norm: np.ndarray = field(
        default_factory=lambda: np.array([0.42, 0.45, 0.35, 0.08, 0.08, 0.35, 0.40, 0.40], dtype=np.float64)
    )
    vff_err_norm: np.ndarray = field(
        default_factory=lambda: np.array([0.20, 0.22, 0.16, 0.03, 0.03, 0.16, 0.18, 0.18], dtype=np.float64)
    )

    @classmethod
    def for_vehicle(cls, vehicle_id: str = "ter27_4wd", init_params: Optional[Sequence[float]] = None) -> "OnlineSysIdConfig":
        is_27 = "27" in vehicle_id or "4wd" in vehicle_id
        if is_27:
            cfg = cls(
                is_ter27_4wd=True,
                mass_kg=280.0,
                m_eff_long_kg=280.0 + (4.0 * 0.35) / (0.2032 * 0.2032),
                lf_m=0.847,
                lr_m=0.693,
                cla_nom_m2=4.68,
                cda_nom_m2=1.42,
                f_roll_nom_n=42.0,
                c_alpha_f_nom_nrad=22000.0,
                c_alpha_r_nom_nrad=26000.0,
                k_pushrod_f_nm=56000.0,
                k_pushrod_r_nm=76000.0,
            )
        else:
            cfg = cls(
                is_ter27_4wd=False,
                mass_kg=240.0,
                m_eff_long_kg=240.0,
                lf_m=0.770,
                lr_m=0.770,
                cla_nom_m2=2.10,
                cda_nom_m2=1.15,
                f_roll_nom_n=36.0,
                c_alpha_f_nom_nrad=6600.0,
                c_alpha_r_nom_nrad=6800.0,
                k_pushrod_f_nm=50000.0,
                k_pushrod_r_nm=62000.0,
            )
        if init_params is not None:
            cfg.init_params = np.asarray(init_params, dtype=np.float64).copy()
        return cfg


@dataclass
class OnlineSysIdState:
    vx_hat_ms: float = 0.0
    vy_hat_ms: float = 0.0
    wz_hat_rads: float = 0.0
    beta_hat_rad: float = 0.0
    theta_hat: np.ndarray = field(default_factory=lambda: np.zeros(NUM_PARAMS, dtype=np.float64))
    cov_p: np.ndarray = field(default_factory=lambda: np.zeros(NUM_PARAMS, dtype=np.float64))
    fisher_info: np.ndarray = field(default_factory=lambda: np.ones(NUM_PARAMS, dtype=np.float64))
    pe_gate_counts: np.ndarray = field(default_factory=lambda: np.zeros(NUM_PARAMS, dtype=np.int64))
    outlier_reject_counts: np.ndarray = field(default_factory=lambda: np.zeros(NUM_PARAMS, dtype=np.int64))
    step_count: int = 0


@dataclass
class OnlineSysIdOutput:
    vx_hat_ms: float
    vy_hat_ms: float
    wz_hat_rads: float
    beta_hat_rad: float
    theta_hat: np.ndarray
    fisher_trace: float
    alpha_eff_deg: float
    kappa_eff: float
    pe_gates: np.ndarray
    flops_step: int


class TeROnlineSysID:
    """Real-time 200 Hz self-calibrator (1-to-1 parity with C99 ter_online_sysid.c)."""

    def __init__(self, cfg: Optional[OnlineSysIdConfig] = None) -> None:
        self.cfg = cfg or OnlineSysIdConfig.for_vehicle("ter27_4wd")
        self.state = OnlineSysIdState()
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        th0 = np.array([_clamp(float(c.init_params[j]), float(c.lo_bounds[j]) + 1e-6, float(c.hi_bounds[j]) - 1e-6) for j in range(NUM_PARAMS)], dtype=np.float64)
        self.state = OnlineSysIdState(
            vx_hat_ms=0.0,
            vy_hat_ms=0.0,
            wz_hat_rads=0.0,
            beta_hat_rad=0.0,
            theta_hat=th0,
            cov_p=c.p_init.copy(),
            fisher_info=np.ones(NUM_PARAMS, dtype=np.float64),
            pe_gate_counts=np.zeros(NUM_PARAMS, dtype=np.int64),
            outlier_reject_counts=np.zeros(NUM_PARAMS, dtype=np.int64),
            step_count=0,
        )

    def _vff_rls_scalar_step(self, idx: int, gate: int, y_meas: float, phi_reg: float, flops: int) -> Tuple[int, int]:
        if not gate or (not math.isfinite(y_meas)) or (not math.isfinite(phi_reg)):
            return gate, flops
        c = self.cfg
        st = self.state
        pref = float(c.phi_ref[idx])
        if abs(phi_reg) < 1e-6 * pref:
            return 0, flops

        lo = float(c.lo_bounds[idx])
        hi = float(c.hi_bounds[idx])
        span = hi - lo
        y_n = y_meas / pref
        phi_n = phi_reg / pref
        th = float(st.theta_hat[idx])
        p = float(st.cov_p[idx])

        err = y_n - phi_n * th
        h_lim = float(c.huber_norm[idx])
        if abs(err) > 4.5 * h_lim:
            st.outlier_reject_counts[idx] += 1
            return 1, flops + 10

        wh = 1.0 / (1.0 + (err / h_lim) * (err / h_lim))
        e_norm = err / float(c.vff_err_norm[idx])
        e_norm = e_norm * e_norm
        if e_norm > 16.0:
            e_norm = 16.0
        lmin = float(c.lam_min[idx])
        lmax = float(c.lam_max[idx])
        lam = lmax - (lmax - lmin) * (e_norm / (1.0 + e_norm))

        phi2 = wh * phi_n * phi_n
        denom = lam + phi2 * p
        k_gain = (p * wh * phi_n) / denom
        p_new = _clamp((p - k_gain * phi_n * p) / lam, float(c.p_min[idx]), float(c.p_max[idx]))

        raw_step = k_gain * err
        pos_w = 0.5 * (1.0 + math.tanh(raw_step / 1e-5))
        dist_hi = (hi - th) / span if hi > th else 0.0
        dist_lo = (th - lo) / span if th > lo else 0.0
        barrier = pos_w * (1.0 - math.exp(-12.0 * dist_hi)) + (1.0 - pos_w) * (1.0 - math.exp(-12.0 * dist_lo))
        th_next = _clamp(th + barrier * raw_step, lo + 1e-6, hi - 1e-6)

        st.theta_hat[idx] = th_next
        st.cov_p[idx] = p_new
        st.fisher_info[idx] = float(st.fisher_info[idx]) * lam + phi2
        st.pe_gate_counts[idx] += 1
        return 1, flops + 38

    def step_dict(self, **kw: float | bool) -> OnlineSysIdOutput:
        c = self.cfg
        st = self.state
        dt = float(c.dt_s)
        flops = 0

        vx_m = float(kw.get("vx_ms", 0.0))
        vy_m = float(kw.get("vy_ms", 0.0))
        wz_m = float(kw.get("wz_rads", 0.0))
        ax_m = float(kw.get("ax_ms2", 0.0))
        ay_m = float(kw.get("ay_ms2", 0.0))
        delta_rad = float(kw.get("delta_rad", 0.0))
        thr = float(kw.get("throttle", 0.0))
        brk = float(kw.get("brake", 0.0))
        p_brk = float(kw.get("p_brake_bar", 0.0))
        om_fl = float(kw.get("omega_fl_rads", 0.0))
        om_fr = float(kw.get("omega_fr_rads", 0.0))
        om_rl = float(kw.get("omega_rl_rads", 0.0))
        om_rr = float(kw.get("omega_rr_rads", 0.0))
        t_axle = float(kw.get("t_axle_cmd_nm", 0.0))
        pr_f = float(kw.get("pushrod_f_m", 0.0))
        pr_r = float(kw.get("pushrod_r_m", 0.0))

        has_fl = bool(kw.get("has_front_wheel_speed", True))
        has_brk_p = bool(kw.get("has_brake_pressure", False))
        has_pr = bool(kw.get("has_pushrod_pots", False))
        has_steer = bool(kw.get("has_steering_angle", True))
        steer_sat = bool(kw.get("steer_saturated", False))
        active = 1 if bool(kw.get("valid_active", True)) else 0

        # 1. 4-State Augmented Kinematic Observer
        wz_f = wz_m if st.step_count == 0 else (st.wz_hat_rads + 0.55 * (wz_m - st.wz_hat_rads))
        vx_pred = st.vx_hat_ms + (ax_m + wz_f * st.vy_hat_ms) * dt
        if vx_pred < 0.0:
            vx_pred = 0.0
        if st.step_count == 0:
            vx_f = vx_m if vx_m > 0.0 else 0.0
        else:
            vx_f = vx_pred + 0.28 * (vx_m - vx_pred)
        if vx_f < 0.0:
            vx_f = 0.0

        vy_pred = st.vy_hat_ms * (1.0 - 1.2 * dt) + (ay_m - wz_f * vx_f) * dt
        vy_f = vy_m if st.step_count == 0 else (vy_pred + 0.35 * (vy_m - vy_pred))

        st.vx_hat_ms = vx_f
        st.vy_hat_ms = vy_f
        st.wz_hat_rads = wz_f
        v_safe = vx_f if vx_f > 2.0 else 2.0
        st.beta_hat_rad = math.atan2(vy_f, v_safe)
        flops += 28

        # 2. Slip Angles & Wheel Slip Ratios
        af = delta_rad - math.atan2(vy_f + c.lf_m * wz_f, v_safe)
        ar = -math.atan2(vy_f - c.lr_m * wz_f, v_safe)
        alpha_eff_rad = 0.5 * (abs(af) + abs(ar))
        alpha_eff_deg = alpha_eff_rad * 57.29577951308232

        re_f = c.r_wheel_nom_m * float(st.theta_hat[3])
        re_r = c.r_wheel_nom_m * float(st.theta_hat[4])
        om_f_mean = 0.5 * (om_fl + om_fr)
        om_r_mean = 0.5 * (om_rl + om_rr)
        kap_f = ((om_f_mean * re_f - vx_f) / v_safe) if has_fl else 0.0
        kap_r = (om_r_mean * re_r - vx_f) / v_safe
        kap_eff = abs(kap_r) if abs(kap_r) > abs(kap_f) else abs(kap_f)
        flops += 24

        # 3. Dynamic Normal Load & Aero Terms
        fz_aero_nom = 0.5 * c.air_density_kgm3 * c.cla_nom_m2 * (vx_f * vx_f)
        fz_ratio = 1.0 + (float(st.theta_hat[2]) * fz_aero_nom) / (c.mass_kg * c.gravity_ms2)
        f_drag_nom = 0.5 * c.air_density_kgm3 * c.cda_nom_m2 * (vx_f * vx_f) + c.f_roll_nom_n
        a_comb = math.sqrt(ax_m * ax_m + ay_m * ay_m)
        flops += 16

        pe_gates = np.zeros(NUM_PARAMS, dtype=np.uint8)

        # [0] mu_peak_hat
        s_norm = math.sqrt((alpha_eff_rad / 0.078) ** 2 + (kap_eff / 0.085) ** 2)
        eta_sat = math.tanh(1.03 * s_norm)
        g_mu = 1 if (
            active and has_steer and (not steer_sat) and (vx_f > 6.5)
            and (
                (alpha_eff_deg > 3.8 and (a_comb / (c.gravity_ms2 * fz_ratio) > 0.55))
                or (kap_eff > 0.045 and (a_comb / (c.gravity_ms2 * fz_ratio) > 0.55))
            )
            and (eta_sat > 0.50)
        ) else 0
        pe_gates[0], flops = self._vff_rls_scalar_step(0, g_mu, a_comb, c.gravity_ms2 * fz_ratio * eta_sat, flops)

        # [1] lambda_ca_hat
        g_ca = 1 if (
            active and has_steer and (not steer_sat)
            and abs(delta_rad) < 0.34906585
            and vx_f > 7.0 and abs(ay_m) > 2.943 and abs(ay_m) < 7.358
            and kap_eff < 0.05
        ) else 0
        fy_meas = c.mass_kg * ay_m
        fy_nom_slope = (c.c_alpha_f_nom_nrad * af + c.c_alpha_r_nom_nrad * ar) * fz_ratio
        pe_gates[1], flops = self._vff_rls_scalar_step(1, g_ca, fy_meas, fy_nom_slope, flops)

        # [2] lambda_cla_hat
        g_cla = 1 if (active and has_pr and vx_f > 15.0 and abs(ax_m) < 2.4525 and abs(ay_m) < 4.905) else 0
        fz_pr_dyn = c.k_pushrod_f_nm * (pr_f - c.pushrod_f_static_m) + c.k_pushrod_r_nm * (pr_r - c.pushrod_r_static_m)
        pe_gates[2], flops = self._vff_rls_scalar_step(2, g_cla, fz_pr_dyn, fz_aero_nom, flops)

        # [3] re_scale_f_hat and [4] re_scale_r_hat
        g_rer = 1 if (
            active and vx_f > 6.5 and abs(t_axle) < 20.0
            and kap_eff < 0.08 and abs(ax_m) < 1.5 and om_r_mean > 20.0
        ) else 0
        g_ref = 1 if (g_rer and has_fl and om_f_mean > 20.0) else 0
        pe_gates[3], flops = self._vff_rls_scalar_step(3, g_ref, vx_f, om_f_mean * c.r_wheel_nom_m, flops)
        pe_gates[4], flops = self._vff_rls_scalar_step(4, g_rer, vx_f, om_r_mean * c.r_wheel_nom_m, flops)

        # [5] brake_gain_hat
        g_brk = 1 if (active and has_brk_p and p_brk > 8.0 and kap_eff < 0.12 and vx_f > 4.0 and ax_m < -1.5) else 0
        f_brk_meas = -c.m_eff_long_kg * ax_m - float(st.theta_hat[6]) * f_drag_nom
        if f_brk_meas < 0.0:
            f_brk_meas = 0.0
        f_brk_nom = c.k_brk_n_per_bar * p_brk
        pe_gates[5], flops = self._vff_rls_scalar_step(5, g_brk, f_brk_meas, f_brk_nom, flops)

        # [6] drag_scale_hat
        g_drg = 1 if (
            active and has_steer and abs(delta_rad) < 0.043633
            and abs(t_axle) < 12.0 and p_brk < 1.0 and brk < 0.02 and thr < 0.03 and vx_f > 10.0
        ) else 0
        pe_gates[6], flops = self._vff_rls_scalar_step(6, g_drg, -c.m_eff_long_kg * ax_m + t_axle / re_r, f_drag_nom, flops)

        # [7] pedal_gain_hat
        g_ped = 1 if (
            active and has_steer and abs(delta_rad) < 0.043633
            and thr > 0.25 and p_brk < 1.0 and brk < 0.02 and kap_eff < 0.035 and vx_f > 6.5 and t_axle > 15.0
        ) else 0
        pe_gates[7], flops = self._vff_rls_scalar_step(
            7, g_ped, c.m_eff_long_kg * ax_m + float(st.theta_hat[6]) * f_drag_nom, t_axle / re_r, flops
        )

        st.step_count += 1
        return OnlineSysIdOutput(
            vx_hat_ms=st.vx_hat_ms,
            vy_hat_ms=st.vy_hat_ms,
            wz_hat_rads=st.wz_hat_rads,
            beta_hat_rad=st.beta_hat_rad,
            theta_hat=st.theta_hat.copy(),
            fisher_trace=float(np.sum(st.fisher_info)),
            alpha_eff_deg=alpha_eff_deg,
            kappa_eff=kap_eff,
            pe_gates=pe_gates,
            flops_step=flops,
        )

    def step_frame(self, frame: OnlineTelemetryFrame) -> OnlineSysIdOutput:
        return self.step_dict(
            t_s=frame.t_s,
            vx_ms=frame.vx_ms,
            vy_ms=frame.vy_ms,
            wz_rads=frame.wz_rads,
            ax_ms2=frame.ax_ms2,
            ay_ms2=frame.ay_ms2,
            az_ms2=frame.az_ms2,
            delta_rad=frame.delta_rad,
            throttle=frame.throttle,
            brake=frame.brake,
            p_brake_bar=frame.p_brake_bar,
            omega_fl_rads=frame.omega_fl_rads,
            omega_fr_rads=frame.omega_fr_rads,
            omega_rl_rads=frame.omega_rl_rads,
            omega_rr_rads=frame.omega_rr_rads,
            t_axle_cmd_nm=frame.t_axle_cmd_nm,
            pushrod_f_m=frame.pushrod_f_m,
            pushrod_r_m=frame.pushrod_r_m,
            t_tire_c=frame.t_tire_c,
            has_front_wheel_speed=frame.has_front_wheel_speed,
            has_brake_pressure=frame.has_brake_pressure,
            has_pushrod_pots=frame.has_pushrod_pots,
            has_ir_tire_temp=frame.has_ir_tire_temp,
            has_steering_angle=frame.has_steering_angle,
            steer_saturated=frame.steer_saturated,
            valid_active=frame.valid_active,
        )

    def replay_stream(self, stream: TelemetryStream) -> Dict[str, np.ndarray]:
        """Replay a full 200 Hz TelemetryStream and record trajectory arrays."""
        n = stream.n_steps
        theta_hist = np.zeros((n, NUM_PARAMS), dtype=np.float64)
        gates_hist = np.zeros((n, NUM_PARAMS), dtype=np.uint8)
        fisher_hist = np.zeros(n, dtype=np.float64)
        vx_hist = np.zeros(n, dtype=np.float64)
        beta_hist = np.zeros(n, dtype=np.float64)
        for k in range(n):
            out = self.step_dict(
                t_s=float(stream.t_s[k]),
                vx_ms=float(stream.vx_ms[k]),
                vy_ms=float(stream.vy_ms[k]),
                wz_rads=float(stream.wz_rads[k]),
                ax_ms2=float(stream.ax_ms2[k]),
                ay_ms2=float(stream.ay_ms2[k]),
                az_ms2=float(stream.az_ms2[k]),
                delta_rad=float(stream.delta_rad[k]),
                throttle=float(stream.throttle[k]),
                brake=float(stream.brake[k]),
                p_brake_bar=float(stream.p_brake_bar[k]),
                omega_fl_rads=float(stream.omega_fl_rads[k]),
                omega_fr_rads=float(stream.omega_fr_rads[k]),
                omega_rl_rads=float(stream.omega_rl_rads[k]),
                omega_rr_rads=float(stream.omega_rr_rads[k]),
                t_axle_cmd_nm=float(stream.t_axle_cmd_nm[k]),
                pushrod_f_m=float(stream.pushrod_f_m[k]),
                pushrod_r_m=float(stream.pushrod_r_m[k]),
                t_tire_c=float(stream.t_tire_c[k]),
                has_front_wheel_speed=bool(stream.has_front_wheel_speed[k]),
                has_brake_pressure=bool(stream.has_brake_pressure[k]),
                has_pushrod_pots=bool(stream.has_pushrod_pots[k]),
                has_ir_tire_temp=bool(stream.has_ir_tire_temp[k]),
                has_steering_angle=bool(stream.has_steering_angle[k]),
                steer_saturated=bool(stream.steer_saturated[k]),
                valid_active=bool(stream.valid_active[k]),
            )
            theta_hist[k] = out.theta_hat
            gates_hist[k] = out.pe_gates
            fisher_hist[k] = out.fisher_trace
            vx_hist[k] = out.vx_hat_ms
            beta_hist[k] = out.beta_hat_rad
        return {
            "theta_hist": theta_hist,
            "gates_hist": gates_hist,
            "fisher_trace": fisher_hist,
            "vx_hat_ms": vx_hist,
            "beta_hat_rad": beta_hist,
            "theta_final": self.state.theta_hat.copy(),
            "pe_gate_counts": self.state.pe_gate_counts.copy(),
            "outlier_reject_counts": self.state.outlier_reject_counts.copy(),
        }

    def param_dict(self) -> Dict[str, float]:
        return {name: float(self.state.theta_hat[j]) for j, name in enumerate(PARAM_NAMES)}

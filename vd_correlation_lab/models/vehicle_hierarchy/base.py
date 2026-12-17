#!/usr/bin/env python3
"""
Unified Base Class, Parameter Container, and Shared Physics Helpers for the
5-Tier Vehicle Model Hierarchy (Tier 1 Linear Bicycle -> Tier 5 44-State Twin).

All physical constants default to the calibrated TeR26 RWD configuration from
phi_calibrated_44dof_v2.json so multi-fidelity comparisons share an identical
baseline parameterization, initial condition, standstill guard, and IMU observer.

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from vd_correlation_lab.calibration.ter26_44dof_adjoint_sysid import (
    ALL_30_NAMES,
    N_ACT,
    N_TH,
    unpack_phi_30,
)
from vd_correlation_lab.models.differentiable_casadi import (
    PARAM_IDX,
    DifferentiableVehicle14Dof,
    Vehicle14DofConfig,
    load_vehicle_14dof_config,
)
from vd_correlation_lab.models.differentiable_casadi.tire_mf62_pinn_casadi import (
    TireMF62PINNCasADi,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import (
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PHI_V2_JSON = (
    REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2" / "phi_calibrated_44dof_v2.json"
)


def _smax_np(a: float, b: float, eps: float = 1e-3) -> float:
    return 0.5 * (a + b + math.sqrt((a - b) ** 2 + eps * eps))


def _smin_np(a: float, b: float, eps: float = 1.0) -> float:
    return 0.5 * (a + b - math.sqrt((a - b) ** 2 + eps * eps))


def _spos_np(x: float, eps: float = 1e-2) -> float:
    return 0.5 * (x + math.sqrt(x * x + eps * eps))


def _sclip_np(x: float, lo: float, hi: float, eps: float = 1e-4) -> float:
    x1 = lo + _spos_np(x - lo, eps)
    return hi - _spos_np(hi - x1, eps)


@dataclass(frozen=True)
class TierMetadata:
    """Structured descriptor for one model tier in the hierarchy."""

    tier: str
    name: str
    n_states: int
    state_names: Tuple[str, ...]
    subsystems: Tuple[str, ...]
    active_params: Tuple[str, ...]
    description: str


@dataclass
class VehicleHierarchyParams:
    """Shared calibrated TeR26 RWD parameters across Tier 1 through Tier 5."""

    cfg_14dof: Vehicle14DofConfig
    theta_28: np.ndarray
    act_10: np.ndarray
    imu_7: np.ndarray
    re_scale_f: float
    re_scale_r: float
    c_alpha_f_axle: float
    c_alpha_r_axle: float
    lltd_front: float
    mf62_r20: Dict[str, float]
    overrides: Dict[str, Any] = field(default_factory=dict)

    @property
    def mass(self) -> float:
        return float(self.theta_28[PARAM_IDX["mass"]])

    @property
    def i_zz(self) -> float:
        return float(self.theta_28[PARAM_IDX["i_zz"]])

    @property
    def wheelbase(self) -> float:
        return float(self.cfg_14dof.wheelbase)

    @property
    def l_f(self) -> float:
        return float(self.wheelbase * (1.0 - float(self.theta_28[PARAM_IDX["front_weight_dist"]])))

    @property
    def l_r(self) -> float:
        return float(self.wheelbase * float(self.theta_28[PARAM_IDX["front_weight_dist"]]))

    @property
    def h_cg(self) -> float:
        return float(self.theta_28[PARAM_IDX["h_cg"]])

    @property
    def track_front(self) -> float:
        return float(self.cfg_14dof.track_front)

    @property
    def track_rear(self) -> float:
        return float(self.cfg_14dof.track_rear)

    @property
    def wheel_radius(self) -> float:
        return float(self.cfg_14dof.wheel_radius)

    @property
    def wheel_inertia(self) -> float:
        return float(self.cfg_14dof.wheel_eff_inertia)

    @property
    def cl_a(self) -> float:
        return float(self.theta_28[PARAM_IDX["cl_a"]])

    @property
    def cd_a(self) -> float:
        return float(self.theta_28[PARAM_IDX["cd_a"]])

    @property
    def aero_balance_front(self) -> float:
        return float(self.theta_28[PARAM_IDX["aero_balance_front"]])

    @property
    def lambda_mux(self) -> float:
        return float(self.theta_28[PARAM_IDX["lambda_mux"]])

    @property
    def lambda_muy(self) -> float:
        return float(self.theta_28[PARAM_IDX["lambda_muy"]])

    @property
    def kya_scale(self) -> float:
        return float(self.theta_28[PARAM_IDX["kya_scale"]])

    @property
    def k_steer_comp(self) -> float:
        return float(self.theta_28[PARAM_IDX["k_steer_comp"]])

    @property
    def ackermann_factor(self) -> float:
        return float(self.theta_28[PARAM_IDX["ackermann_factor"]])

    @property
    def camber_f_rad(self) -> float:
        return float(self.theta_28[PARAM_IDX["camber_f_rad"]])

    @property
    def camber_r_rad(self) -> float:
        return float(self.theta_28[PARAM_IDX["camber_r_rad"]])

    @classmethod
    def from_phi_calibrated_v2(
        cls,
        phi_json: Optional[Path] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "VehicleHierarchyParams":
        """Build unified parameter bundle from phi_calibrated_44dof_v2.json."""
        cfg = load_vehicle_14dof_config(
            vehicle_id="ter26_rwd",
            suspension_mode="3d_double_wishbone_lut",
            use_pinn=True,
            grip_profile="COLD_TEST_OCT",
        )
        # Nominal base theta from reference vehicle template
        ref_model = DifferentiableVehicle14Dof(
            vehicle_id="ter26_rwd",
            suspension_mode="3d_double_wishbone_lut",
            use_pinn=True,
            grip_profile="COLD_TEST_OCT",
            dt=0.01,
            rk4_substeps=1,
            use_universal_tire=False,
        )
        theta_base = ref_model.default_theta()

        jpath = Path(phi_json) if phi_json is not None else DEFAULT_PHI_V2_JSON
        pdata = json.loads(jpath.read_text(encoding="utf-8"))
        phi30 = np.asarray(pdata["phi_calibrated_30"], dtype=np.float64)
        th, act, imu = unpack_phi_30(phi30, theta_base)

        ov = dict(overrides or {})
        for k, v in ov.items():
            if k in PARAM_IDX:
                th[PARAM_IDX[k]] = float(v)
            elif k in ALL_30_NAMES[N_TH : N_TH + N_ACT]:
                idx = ALL_30_NAMES[N_TH : N_TH + N_ACT].index(k)
                act[idx] = float(v)

        re_scale_f = float(ov.get("re_scale_f", np.clip(imu[5], 0.92, 1.08)))
        re_scale_r = float(ov.get("re_scale_r", np.clip(imu[6], 0.92, 1.12)))
        imu[5] = re_scale_f
        imu[6] = re_scale_r

        mf_raw = TireMF62PINNCasADi(compound="R20", use_pinn=False).d
        mf62_scalars = {k: float(v) for k, v in mf_raw.items() if isinstance(v, (int, float))}

        # Compute exact linear axle cornering stiffness from UniversalHybridTire v2 at static corner loads
        mass = float(th[PARAM_IDX["mass"]])
        wd_f = float(th[PARAM_IDX["front_weight_dist"]])
        fz_f_corner = 0.5 * mass * 9.81 * wd_f
        fz_r_corner = 0.5 * mass * 9.81 * (1.0 - wd_f)
        lmux = float(th[PARAM_IDX["lambda_mux"]])
        lmuy = float(th[PARAM_IDX["lambda_muy"]])
        kya_s = float(th[PARAM_IDX["kya_scale"]])
        cam_f = float(th[PARAM_IDX["camber_f_rad"]])
        cam_r = float(th[PARAM_IDX["camber_r_rad"]])

        ad_static = TrackAdaptationHead(
            lambda_mux=lmux,
            lambda_muy=lmuy,
            lambda_kx=1.0,
            lambda_ky=kya_s,
            lambda_mz=1.0,
            lambda_therm=0.0,
        )
        utire = UniversalHybridTire(
            config=TireConfig.for_compound("R20"),
            adaptation=ad_static,
            use_pinn=True,
        )
        d_alpha = 0.002
        p_cold = float(cfg.p_infl_kpa) * 1000.0
        # ISO 8855 slip convention: Fy(alpha > 0) > 0, so cornering stiffness C_alpha = dFy/dalpha > 0
        fy_fp = float(utire.evaluate(0.0, +d_alpha, fz_f_corner, cam_f, p_hot_pa=p_cold, t_s_c=20.0, t_b_c=20.0, v_cx_ms=15.0, side=1.0, adaptation=ad_static)["Fy"])
        fy_fm = float(utire.evaluate(0.0, -d_alpha, fz_f_corner, cam_f, p_hot_pa=p_cold, t_s_c=20.0, t_b_c=20.0, v_cx_ms=15.0, side=1.0, adaptation=ad_static)["Fy"])
        fy_rp = float(utire.evaluate(0.0, +d_alpha, fz_r_corner, cam_r, p_hot_pa=p_cold, t_s_c=20.0, t_b_c=20.0, v_cx_ms=15.0, side=1.0, adaptation=ad_static)["Fy"])
        fy_rm = float(utire.evaluate(0.0, -d_alpha, fz_r_corner, cam_r, p_hot_pa=p_cold, t_s_c=20.0, t_b_c=20.0, v_cx_ms=15.0, side=1.0, adaptation=ad_static)["Fy"])

        c_alpha_f_axle = float(ov.get("c_alpha_f_axle", abs(fy_fp - fy_fm) / (2.0 * d_alpha) * 2.0))
        c_alpha_r_axle = float(ov.get("c_alpha_r_axle", abs(fy_rp - fy_rm) / (2.0 * d_alpha) * 2.0))

        # Roll-stiffness / LLTD distribution from spring + ARB rates and track widths
        mr_f = float(cfg.susp.motion_ratio_front)
        mr_r = float(cfg.susp.motion_ratio_rear)
        tf = float(cfg.track_front)
        tr = float(cfg.track_rear)
        k_phi_f = 0.5 * (float(th[PARAM_IDX["k_spring_f"]]) * mr_f * mr_f + float(th[PARAM_IDX["k_arb_f"]])) * tf * tf
        k_phi_r = 0.5 * (float(th[PARAM_IDX["k_spring_r"]]) * mr_r * mr_r + float(th[PARAM_IDX["k_arb_r"]])) * tr * tr
        lltd_f = float(np.clip(k_phi_f / max(k_phi_f + k_phi_r, 1.0), 0.25, 0.75))

        return cls(
            cfg_14dof=cfg,
            theta_28=th,
            act_10=act,
            imu_7=imu,
            re_scale_f=re_scale_f,
            re_scale_r=re_scale_r,
            c_alpha_f_axle=c_alpha_f_axle,
            c_alpha_r_axle=c_alpha_r_axle,
            lltd_front=lltd_f,
            mf62_r20=mf62_scalars,
            overrides=ov,
        )


def compute_rwd_torques_np(
    vx: float,
    om_rl: float,
    om_rr: float,
    thr: float,
    brk: float,
    act_10: np.ndarray,
    wheel_r: float = 0.2032,
    use_lsd: bool = True,
    use_tc: bool = True,
) -> Tuple[float, float, float, float]:
    """
    Pure-NumPy C-infinity RWD powertrain + nonlinear pedal + hydraulic brake + LSD map
    matching build_upgraded_rwd_ctrl_function in ter26_44dof_adjoint_sysid.py.

    Returns:
        (T_drive_rl, T_drive_rr, T_brake_front_each, T_brake_rear_each) [Nm]
    """
    thr_c = _sclip_np(float(thr), 0.0, 1.0, 1e-4)
    brk_c = _sclip_np(float(brk), 0.0, 1.0, 1e-4)

    torque_scale = float(act_10[0])
    pedal_expo = _sclip_np(float(act_10[1]), 0.25, 1.60, 1e-3)
    drag_coast = _spos_np(float(act_10[2]), 1e-2)
    k_brk_gain = float(act_10[3])
    brk_bias_f = _sclip_np(float(act_10[4]), 0.45, 0.70, 1e-4)
    brk_expo = _sclip_np(float(act_10[5]), 0.50, 1.60, 1e-3)
    lsd_preload = _spos_np(float(act_10[6]), 1e-2)
    lsd_k_drv = _spos_np(float(act_10[7]), 1e-3)
    lsd_k_cst = _spos_np(float(act_10[8]), 1e-3)
    kap_tc_on = _sclip_np(float(act_10[9]), 0.06, 0.18, 1e-3)

    eps_t = 1e-3
    thr_eff = ((thr_c + eps_t) ** pedal_expo - (eps_t ** pedal_expo)) / (
        (1.0 + eps_t) ** pedal_expo - (eps_t ** pedal_expo)
    )
    brk_eff = ((brk_c + eps_t) ** brk_expo - (eps_t ** brk_expo)) / (
        (1.0 + eps_t) ** brk_expo - (eps_t ** brk_expo)
    )

    v_safe = _smax_np(vx, 0.5, 1e-3)
    om_w = v_safe / wheel_r
    t_pwr_tot = (80000.0 * 0.96 * torque_scale) / _smax_np(om_w, 1.0, 1e-3)
    t_nom_tot = 2.0 * 21.0 * 11.5 * 0.96 * torque_scale
    t_drv_each = 0.5 * thr_eff * _smin_np(t_nom_tot, t_pwr_tot, 1.0)

    if use_tc:
        v_slip_den = _smax_np(v_safe, 1.5, 1e-3)
        kap_rl = (om_rl * wheel_r - v_safe) / v_slip_den
        kap_rr = (om_rr * wheel_r - v_safe) / v_slip_den
        tc_rl = _sclip_np(1.0 - _spos_np(kap_rl - kap_tc_on, 1e-3) / 0.08, 0.05, 1.0, 1e-3)
        tc_rr = _sclip_np(1.0 - _spos_np(kap_rr - kap_tc_on, 1e-3) / 0.08, 0.05, 1.0, 1e-3)
    else:
        tc_rl = 1.0
        tc_rr = 1.0

    g_thr = 0.5 * (1.0 - math.tanh((thr_c - 0.025) / 0.012))
    g_brk = 0.5 * (1.0 - math.tanh((brk_c - 0.020) / 0.012))
    g_spd = 0.5 * (1.0 + math.tanh((v_safe - 1.5) / 0.25))
    coast_gate = g_thr * g_brk * g_spd

    t_brk_tot = (brk_eff * k_brk_gain + coast_gate * drag_coast) * wheel_r
    t_brk_f = 0.5 * brk_bias_f * t_brk_tot
    t_brk_r = 0.5 * (1.0 - brk_bias_f) * t_brk_tot

    t_rl_raw = t_drv_each * tc_rl
    t_rr_raw = t_drv_each * tc_rr
    if use_lsd:
        t_axle = t_rl_raw + t_rr_raw - 2.0 * t_brk_r
        t_lock = lsd_preload + lsd_k_drv * _spos_np(t_axle, 1.0) + lsd_k_cst * _spos_np(-t_axle, 1.0)
        dt_lsd = t_lock * math.tanh((om_rl - om_rr) / 1.5)
    else:
        dt_lsd = 0.0

    return t_rl_raw - dt_lsd, t_rr_raw + dt_lsd, t_brk_f, t_brk_r


def apply_imu_obs_3d(
    wz: float,
    ay_body: float,
    ax_body: float,
    az_body: float,
    imu_7: np.ndarray,
) -> Tuple[float, float, float]:
    """Rotate body accelerations through IMU mounting angles and apply biases."""
    psi_m, theta_m, phi_m, ax_b0, ay_b0 = (
        float(imu_7[0]), float(imu_7[1]), float(imu_7[2]), float(imu_7[3]), float(imu_7[4])
    )
    cy, sy = math.cos(psi_m), math.sin(psi_m)
    cp, sp = math.cos(theta_m), math.sin(theta_m)
    cr, sr = math.cos(phi_m), math.sin(phi_m)
    ax_tilt = cp * ax_body + sp * az_body
    ay_tilt = cr * ay_body - sr * az_body
    ax_obs = cy * ax_tilt - sy * ay_tilt + ax_b0
    ay_obs = sy * ax_tilt + cy * ay_tilt + ay_b0
    return float(wz), float(ay_obs), float(ax_obs)


def _shape_cos(b: float, c: float, e: float, x: float) -> float:
    bx = b * x
    return math.cos(c * math.atan(bx - e * (bx - math.atan(bx))))


def eval_mf62_steady_np(
    d: Dict[str, float],
    kappa: float,
    alpha: float,
    fz: float,
    gamma: float,
    side: float,
    lmux: float,
    lmuy: float,
    kya_scale: float = 1.0,
    p_kpa: float = 83.0,
    combined: bool = True,
) -> Tuple[float, float]:
    """Pure-NumPy steady-state Pacejka MF 6.2 evaluation returning (Fx [N], Fy [N])."""
    fz_pos = _spos_np(fz, 0.1)
    fnomin = d["FNOMIN"]
    pinom = d["PINOM"]
    dfz_raw = (fz_pos - fnomin) / fnomin
    dfz_max = (d["FZ_VALID_MAX"] - fnomin) / fnomin if "FZ_VALID_MAX" in d else 1e9
    dfz = _smin_np(dfz_raw, dfz_max, 1e-4)
    dpi = (p_kpa - pinom) / pinom

    gamma_sq = gamma * gamma
    abs_gamma = math.sqrt(gamma_sq + 1e-10)

    # Pure lateral Fy0
    cy = d["PCY1"]
    cam_fy = _smax_np(1.0 - d["PDY3"] * gamma_sq, 0.2, 1e-4)
    mu_y = (d["PDY1"] + d["PDY2"] * dfz) * (1.0 + d["PPY3"] * dpi + d["PPY4"] * dpi * dpi) * cam_fy * lmuy
    dy = mu_y * fz_pos
    shy = side * (d["PHY1"] + d["PHY2"] * dfz) + d["PHY3"] * gamma
    svy = side * fz_pos * (d["PVY1"] + d["PVY2"] * dfz) + fz_pos * (d["PVY3"] + d["PVY4"] * dfz) * gamma
    alpha_y = alpha + shy
    kya = (
        kya_scale * d["PKY1"] * fnomin * (1.0 + d["PPY1"] * dpi) * (1.0 - d["PKY3"] * abs_gamma)
        * math.sin(2.0 * math.atan(fz_pos / (d["PKY2"] * fnomin * (1.0 + d["PPY2"] * dpi) + 1e-4)))
    )
    by = kya / (cy * dy + 1e-4)
    sgn_ay = math.tanh(alpha_y / 1e-4)
    ey = _sclip_np((d["PEY1"] + d["PEY2"] * dfz) * (1.0 + d["PEY5"] * gamma_sq - (d["PEY3"] + d["PEY4"] * gamma) * sgn_ay), -10.0, 1.0, 1e-4)
    y_arg = by * alpha_y
    fy0 = dy * math.sin(cy * math.atan(y_arg - ey * (y_arg - math.atan(y_arg)))) + svy

    # Pure longitudinal Fx0
    cx = d["PCX1"]
    cam_fx = _smax_np(1.0 - d["PDX3"] * gamma_sq, 0.2, 1e-4)
    mu_x = (d["PDX1"] + d["PDX2"] * dfz) * (1.0 + d["PPX3"] * dpi + d["PPX4"] * dpi * dpi) * cam_fx * lmux
    dx = mu_x * fz_pos
    kx = kappa + d["PHX1"] + d["PHX2"] * dfz
    svx = fz_pos * (d["PVX1"] + d["PVX2"] * dfz)
    kxk = fz_pos * (d["PKX1"] + d["PKX2"] * dfz) * math.exp(d["PKX3"] * dfz) * (1.0 + d["PPX1"] * dpi + d["PPX2"] * dpi * dpi)
    bx = kxk / (cx * dx + 1e-4)
    sgn_kx = math.tanh(kx / 1e-4)
    ex = _sclip_np((d["PEX1"] + d["PEX2"] * dfz + d["PEX3"] * dfz * dfz) * (1.0 - d["PEX4"] * sgn_kx), -10.0, 1.0, 1e-4)
    x_arg = bx * kx
    fx0 = dx * math.sin(cx * math.atan(x_arg - ex * (x_arg - math.atan(x_arg)))) + svx

    if not combined:
        return fx0, fy0

    bxa = (d["RBX1"] + d["RBX3"] * gamma_sq) * math.cos(math.atan(d["RBX2"] * kappa))
    exa = _sclip_np(d["REX1"] + d["REX2"] * dfz, -10.0, 1.0, 1e-4)
    gxa_den = max(_shape_cos(bxa, d["RCX1"], exa, d["RHX1"]), 1e-4)
    gxa = max(_shape_cos(bxa, d["RCX1"], exa, alpha + d["RHX1"]) / gxa_den, 0.0)

    byk = (d["RBY1"] + d["RBY4"] * gamma_sq) * math.cos(math.atan(d["RBY2"] * (alpha - d["RBY3"])))
    eyk = _sclip_np(d["REY1"] + d["REY2"] * dfz, -10.0, 1.0, 1e-4)
    shyk = d["RHY1"] + d["RHY2"] * dfz
    gyk_den = max(_shape_cos(byk, d["RCY1"], eyk, shyk), 1e-4)
    gyk = max(_shape_cos(byk, d["RCY1"], eyk, kappa + shyk) / gyk_den, 0.0)

    dvyk = mu_y * fz_pos * (d["RVY1"] + d["RVY2"] * dfz + d["RVY3"] * gamma) * math.cos(math.atan(d["RVY4"] * alpha))
    svyk = dvyk * math.sin(d["RVY5"] * math.atan(d["RVY6"] * kappa))

    return gxa * fx0, gyk * fy0 + svyk


class BaseVehicleModel(ABC):
    """Common interface shared across Tier 1 through Tier 5 vehicle models."""

    metadata: TierMetadata

    def __init__(self, params: VehicleHierarchyParams, dt: float = 0.01) -> None:
        self.params = params
        self.dt = float(dt)

    @abstractmethod
    def default_state(self, vx: float = 5.0, vy: float = 0.0, wz: float = 0.0, t_tire_c: float = 20.0) -> np.ndarray:
        """Return an initialized equilibrium state vector."""

    @abstractmethod
    def step(
        self,
        x: np.ndarray,
        drv: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Advance state by self.dt given drv=[delta_rad, throttle, brake]."""

    def _inject_vx_observer(self, x: np.ndarray, dv: float) -> np.ndarray:
        """Apply soft longitudinal velocity correction to chassis vx (and wheels if present)."""
        x_out = x.copy()
        x_out[0] += dv
        return x_out

    def simulate_telemetry_window(
        self,
        g: pd.DataFrame,
        horizon_reset_s: float = 0.0,
        standstill_vx_ms: float = 1.0,
        vx_observer_tau_s: float = 1.5,
        t_tire_c: float = 20.0,
    ) -> Dict[str, Any]:
        """
        Replay a corrected TeR26 telemetry DataFrame continuously with identical
        initial state, standstill reset guard, gentle vx observer, and timing.
        """
        t_s = g["t_s"].to_numpy(dtype=np.float64)
        vx_r = g["vx_ref_ms"].to_numpy(dtype=np.float64)
        wz_r = g["wz_rads"].to_numpy(dtype=np.float64)
        delta_r = g["delta_wheel_rad"].to_numpy(dtype=np.float64)
        thr_r = g["throttle"].to_numpy(dtype=np.float64)
        brk_r = g["brake"].to_numpy(dtype=np.float64)
        n = len(t_s)
        dt = self.dt
        inv_re_f = 1.0 / max(self.params.re_scale_f, 0.5)
        inv_re_r = 1.0 / max(self.params.re_scale_r, 0.5)
        alpha_h = (1.0 - math.exp(-dt / vx_observer_tau_s)) if vx_observer_tau_s > 0.0 else 0.0

        keys = (
            "wz_rads", "wx_rads", "ay_cg_ms2", "ax_cg_ms2", "vx_ms",
            "vy_ekf_ms", "beta_ekf_deg", "omega_fl_rads", "omega_fr_rads",
            "omega_rl_rads", "omega_rr_rads",
        )
        out: Dict[str, Any] = {k: np.zeros(n, dtype=np.float64) for k in keys}

        x = self.default_state(vx=max(float(vx_r[0]), 0.5), vy=0.0, wz=float(wz_r[0]), t_tire_c=t_tire_c)
        last_reset = float(t_s[0])

        t_cpu0 = time.perf_counter()
        for k in range(n):
            if vx_r[k] < standstill_vx_ms or (
                horizon_reset_s > 0.0 and (float(t_s[k]) - last_reset) >= horizon_reset_s
            ):
                x = self.default_state(vx=max(float(vx_r[k]), 0.5), vy=0.0, wz=float(wz_r[k]), t_tire_c=t_tire_c)
                last_reset = float(t_s[k])

            drv_k = np.array([float(delta_r[k]), float(thr_r[k]), float(brk_r[k])], dtype=np.float64)
            x_next, y = self.step(x, drv_k)

            out["wz_rads"][k] = y["wz_obs"]
            out["wx_rads"][k] = y["wx_rads"]
            out["ay_cg_ms2"][k] = y["ay_obs"]
            out["ax_cg_ms2"][k] = y["ax_obs"]
            out["vx_ms"][k] = y["vx_ms"]
            out["vy_ekf_ms"][k] = y["vy_ms"]
            out["beta_ekf_deg"][k] = math.degrees(math.atan2(y["vy_ms"], max(abs(y["vx_ms"]), 0.5)))
            out["omega_fl_rads"][k] = y["omega_fl"] * inv_re_f
            out["omega_fr_rads"][k] = y["omega_fr"] * inv_re_f
            out["omega_rl_rads"][k] = y["omega_rl"] * inv_re_r
            out["omega_rr_rads"][k] = y["omega_rr"] * inv_re_r

            x = x_next
            if alpha_h > 0.0 and (k + 1 < n):
                v_t = max(float(vx_r[k + 1]), 0.5)
                dv = (v_t - y["vx_ms"]) * alpha_h
                x = self._inject_vx_observer(x, dv)

        cpu_s = time.perf_counter() - t_cpu0
        sim_s = max(n * dt, 1e-6)
        out["alpha_z_rads2"] = np.gradient(out["wz_rads"], dt)
        out["cpu_time_s"] = float(cpu_s)
        out["sim_time_s"] = float(sim_s)
        out["cpu_ms_per_sim_s"] = float((cpu_s * 1000.0) / sim_s)
        return out

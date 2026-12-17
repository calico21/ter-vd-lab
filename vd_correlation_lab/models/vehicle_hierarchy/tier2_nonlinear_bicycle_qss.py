#!/usr/bin/env python3
"""
Tier 2 Vehicle Model: 5-State Nonlinear Bicycle with QSS Load Transfer
(vx, vy, wz, omega_f, omega_r).

Features:
  - Reduced Pacejka Magic Formula (nonlinear tire saturation + peak grip ceiling).
  - Aero downforce + longitudinal load transfer Fz(ax) + quasi-static LLTD lateral
    load sensitivity degradation (left/right average of shifted loads).
  - Friction ellipse combined-slip interaction.
  - 2 axle wheel-spin states (omega_f, omega_r) without 4-corner LSD or suspension DOFs.
  - Pure RK4 integration (2 substeps).

Pure ASCII only.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from vd_correlation_lab.models.vehicle_hierarchy.base import (
    BaseVehicleModel,
    TierMetadata,
    VehicleHierarchyParams,
    apply_imu_obs_3d,
    compute_rwd_torques_np,
)


class Tier2NonlinearBicycleQSS(BaseVehicleModel):
    """5-state nonlinear bicycle with QSS LLTD and friction-circle Pacejka."""

    metadata = TierMetadata(
        tier="tier2",
        name="Tier 2: 5-State Nonlinear Bicycle (QSS)",
        n_states=5,
        state_names=("vx", "vy", "wz", "omega_f", "omega_r"),
        subsystems=(
            "reduced_pacejka_tire",
            "friction_circle_combined",
            "qss_longitudinal_and_lltd_load_transfer",
            "aero_downforce_drag",
            "axle_wheel_spin",
        ),
        active_params=(
            "mass", "i_zz", "h_cg", "cl_a", "cd_a", "lambda_mux", "lambda_muy",
            "kya_scale", "lltd_front", "torque_scale_rwd", "brake_gain_n",
        ),
        description="5-DOF nonlinear bicycle with Pacejka saturation, QSS LLTD load transfer, and friction ellipse.",
    )

    def __init__(
        self,
        params: Optional[VehicleHierarchyParams] = None,
        dt: float = 0.01,
        rk4_substeps: int = 2,
    ) -> None:
        super().__init__(params or VehicleHierarchyParams.from_phi_calibrated_v2(), dt=dt)
        self.rk4_substeps = max(int(rk4_substeps), 1)
        self._ax_qss = 0.0
        self._ay_qss = 0.0

    def default_state(
        self, vx: float = 5.0, vy: float = 0.0, wz: float = 0.0, t_tire_c: float = 20.0
    ) -> np.ndarray:
        om0 = float(vx) / max(self.params.wheel_radius, 0.05)
        self._ax_qss = 0.0
        self._ay_qss = 0.0
        return np.array([float(vx), float(vy), float(wz), om0, om0], dtype=np.float64)

    def _inject_vx_observer(self, x: np.ndarray, dv: float) -> np.ndarray:
        x_out = x.copy()
        x_out[0] += dv
        x_out[3] += dv / self.params.wheel_radius
        x_out[4] += dv / self.params.wheel_radius
        return x_out

    def _pacejka_single_corner_fy_mag(self, alpha: float, fz_corner: float) -> Tuple[float, float]:
        """Reduced MF lateral peak and curve force on one tire under vertical load fz_corner."""
        p = self.params
        d = p.mf62_r20
        fz = max(fz_corner, 10.0)
        dfz = min((fz - d["FNOMIN"]) / d["FNOMIN"], 1.5)
        mu_y = max((d["PDY1"] + d["PDY2"] * dfz) * p.lambda_muy, 0.25)
        d_peak = mu_y * fz
        kya = (
            p.kya_scale * d["PKY1"] * d["FNOMIN"]
            * math.sin(2.0 * math.atan(fz / (d["PKY2"] * d["FNOMIN"] + 1e-4)))
        )
        c_y = d["PCY1"]
        b_y = kya / max(c_y * d_peak, 1e-4)
        e_y = max(min(d["PEY1"] + d["PEY2"] * dfz, 1.0), -2.0)
        arg = b_y * alpha
        fy = d_peak * math.sin(c_y * math.atan(arg - e_y * (arg - math.atan(arg))))
        return fy, mu_y

    def _axle_tire_forces(
        self,
        alpha: float,
        kappa: float,
        fz_axle: float,
        dfz_lat: float,
    ) -> Tuple[float, float]:
        """Evaluate combined axle (Fx, Fy) accounting for QSS lateral load shift + friction ellipse."""
        p = self.params
        d = p.mf62_r20
        fz_in = max(0.5 * fz_axle - dfz_lat, 15.0)
        fz_out = max(0.5 * fz_axle + dfz_lat, 15.0)

        fy_in, muy_in = self._pacejka_single_corner_fy_mag(alpha, fz_in)
        fy_out, muy_out = self._pacejka_single_corner_fy_mag(alpha, fz_out)
        fy0 = fy_in + fy_out

        # Pure longitudinal reduced Pacejka on axle (sum of in + out)
        fx0 = 0.0
        fx_max_tot = 0.0
        for fz_c in (fz_in, fz_out):
            dfz = min((fz_c - d["FNOMIN"]) / d["FNOMIN"], 1.5)
            mu_x = max((d["PDX1"] + d["PDX2"] * dfz) * p.lambda_mux, 0.25)
            d_x = mu_x * fz_c
            kxk = fz_c * (d["PKX1"] + d["PKX2"] * dfz) * math.exp(d["PKX3"] * dfz)
            c_x = d["PCX1"]
            b_x = kxk / max(c_x * d_x, 1e-4)
            e_x = max(min(d["PEX1"] + d["PEX2"] * dfz, 1.0), -2.0)
            argx = b_x * kappa
            fx0 += d_x * math.sin(c_x * math.atan(argx - e_x * (argx - math.atan(argx))))
            fx_max_tot += d_x

        fy_max_tot = max(muy_in * fz_in + muy_out * fz_out, 50.0)
        fx_max_tot = max(fx_max_tot, 50.0)

        # Smooth friction ellipse combined scaling
        rx = abs(fx0) / fx_max_tot
        ry = abs(fy0) / fy_max_tot
        scale = 1.0 / math.sqrt(max(1.0, rx * rx + ry * ry))
        return fx0 * scale, fy0 * scale

    def _rhs_and_out(
        self, x: np.ndarray, drv: np.ndarray, ax_est: float, ay_est: float
    ) -> Tuple[np.ndarray, Dict[str, float], float, float]:
        p = self.params
        vx, vy, wz, om_f, om_r = float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])
        delta = float(drv[0])
        thr = float(drv[1])
        brk = float(drv[2])

        mass = p.mass
        i_zz = p.i_zz
        l_f = p.l_f
        l_r = p.l_r
        L = p.wheelbase
        r_w = p.wheel_radius
        i_w_axle = 2.0 * p.wheel_inertia

        # QSS axle normal loads (static + aero + ax transfer; QSS ay transfer via LLTD)
        v_sq = vx * vx + vy * vy
        q_dyn = 0.5 * p.cfg_14dof.air_density * v_sq
        fz_aero = q_dyn * p.cl_a
        fz_f_stat = mass * 9.81 * (l_r / L) + fz_aero * p.aero_balance_front
        fz_r_stat = mass * 9.81 * (l_f / L) + fz_aero * (1.0 - p.aero_balance_front)

        dfz_long = (mass * p.h_cg * ax_est) / L
        fz_f = max(fz_f_stat - dfz_long, 40.0)
        fz_r = max(fz_r_stat + dfz_long, 40.0)
        dfz_lat_f = p.lltd_front * mass * ay_est * p.h_cg / p.track_front
        dfz_lat_r = (1.0 - p.lltd_front) * mass * ay_est * p.h_cg / p.track_rear

        # Kinematics & slips
        cd, sd = math.cos(delta), math.sin(delta)
        v_fx_b = vx
        v_fy_b = vy + l_f * wz
        v_fx_w = v_fx_b * cd + v_fy_b * sd
        v_fy_w = -v_fx_b * sd + v_fy_b * cd
        u_f = max(abs(v_fx_w), p.cfg_14dof.slip_reg_speed)
        alpha_f = -math.atan2(v_fy_w, u_f)
        kappa_f = (om_f * r_w - v_fx_w) / u_f

        v_rx_w = vx
        v_ry_w = vy - l_r * wz
        u_r = max(abs(v_rx_w), p.cfg_14dof.slip_reg_speed)
        alpha_r = -math.atan2(v_ry_w, u_r)
        kappa_r = (om_r * r_w - v_rx_w) / u_r

        fx_f_w, fy_f_w = self._axle_tire_forces(alpha_f, kappa_f, fz_f, dfz_lat_f)
        fx_r_w, fy_r_w = self._axle_tire_forces(alpha_r, kappa_r, fz_r, dfz_lat_r)

        c_rr = p.cfg_14dof.rolling_resistance_coeff
        f_rr_f = c_rr * fz_f * math.tanh(v_fx_w / 0.5)
        f_rr_r = c_rr * fz_r * math.tanh(v_rx_w / 0.5)

        fx_f_c = (fx_f_w - f_rr_f) * cd - fy_f_w * sd
        fy_f_c = (fx_f_w - f_rr_f) * sd + fy_f_w * cd
        fx_r_c = fx_r_w - f_rr_r
        fy_r_c = fy_r_w

        f_drag = q_dyn * p.cd_a * (vx / math.sqrt(v_sq + 1e-4))
        fx_tot = fx_f_c + fx_r_c - f_drag
        fy_tot = fy_f_c + fy_r_c
        mz_tot = l_f * fy_f_c - l_r * fy_r_c

        ax_body = fx_tot / mass
        ay_body = fy_tot / mass
        dvx = ax_body + wz * vy
        dvy = ay_body - wz * vx
        dwz = mz_tot / i_zz

        # Drivetrain & brake on front/rear axles (no corner-to-corner LSD)
        t_rl, t_rr, t_bf, t_br = compute_rwd_torques_np(
            vx=vx, om_rl=om_r, om_rr=om_r, thr=thr, brk=brk,
            act_10=p.act_10, wheel_r=r_w, use_lsd=False, use_tc=True,
        )
        t_brk_f_tot = 2.0 * t_bf * math.tanh(om_f / 0.5)
        t_brk_r_tot = 2.0 * t_br * math.tanh(om_r / 0.5)
        dom_f = (-t_brk_f_tot - r_w * (fx_f_w + f_rr_f)) / i_w_axle
        dom_r = ((t_rl + t_rr) - t_brk_r_tot - r_w * (fx_r_w + f_rr_r)) / i_w_axle

        wz_obs, ay_obs, ax_obs = apply_imu_obs_3d(wz, ay_body, ax_body, 9.81, p.imu_7)
        y = {
            "wz_obs": wz_obs,
            "wx_rads": 0.0,
            "ay_obs": ay_obs,
            "ax_obs": ax_obs,
            "vx_ms": vx,
            "vy_ms": vy,
            "omega_fl": om_f,
            "omega_fr": om_f,
            "omega_rl": om_r,
            "omega_rr": om_r,
        }
        return np.array([dvx, dvy, dwz, dom_f, dom_r], dtype=np.float64), y, ax_body, ay_body

    def step(
        self,
        x: np.ndarray,
        drv: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        h = self.dt / float(self.rk4_substeps)
        xc = np.asarray(x, dtype=np.float64).copy()
        ax_est, ay_est = self._ax_qss, self._ay_qss
        for _ in range(self.rk4_substeps):
            k1, _, ax1, ay1 = self._rhs_and_out(xc, drv, ax_est, ay_est)
            k2, _, ax2, ay2 = self._rhs_and_out(xc + 0.5 * h * k1, drv, ax1, ay1)
            k3, _, _, _ = self._rhs_and_out(xc + 0.5 * h * k2, drv, ax2, ay2)
            k4, _, _, _ = self._rhs_and_out(xc + h * k3, drv, ax2, ay2)
            xc = xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            xc[0] = max(xc[0], 0.1)
            xc[3] = max(xc[3], 0.0)
            xc[4] = max(xc[4], 0.0)
        _, y_out, ax_end, ay_end = self._rhs_and_out(xc, drv, ax_est, ay_est)
        self._ax_qss = ax_end
        self._ay_qss = ay_end
        return xc, y_out

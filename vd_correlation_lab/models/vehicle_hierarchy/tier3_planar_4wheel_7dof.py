#!/usr/bin/env python3
"""
Tier 3 Vehicle Model: 7-DOF Planar 4-Wheel Vehicle with Independent MF 6.2 Corners
and Mechanical LSD (vx, vy, wz, omega_FL, omega_FR, omega_RL, omega_RR).

Features:
  - 4 independent corners with steady-state Pacejka MF 6.2 (no PINN, no thermo, no sigma lag).
  - Quasi-static 4-corner vertical load transfer (ax + ay*LLTD + aero + anti-dive/squat).
  - Ackermann steering geometry + front steering compliance.
  - Smooth C-infinity mechanical RWD LSD + nonlinear pedal/brake map + TC.
  - Zero sprung chassis DOFs (heave z, roll phi, pitch theta absent).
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
    eval_mf62_steady_np,
)


class Tier3Planar4Wheel7Dof(BaseVehicleModel):
    """7-DOF planar 4-wheel model with steady MF 6.2, QSS loads, and rear LSD."""

    metadata = TierMetadata(
        tier="tier3",
        name="Tier 3: 7-DOF Planar 4-Wheel + LSD",
        n_states=7,
        state_names=("vx", "vy", "wz", "omega_FL", "omega_FR", "omega_RL", "omega_RR"),
        subsystems=(
            "steady_mf62_4corners",
            "qss_4corner_load_transfer",
            "ackermann_steering_compliance",
            "mechanical_lsd_rwd",
            "nonlinear_pedal_and_hydraulic_brake",
            "4wheel_spin_dynamics",
        ),
        active_params=(
            "mass", "i_zz", "h_cg", "cl_a", "cd_a", "lambda_mux", "lambda_muy",
            "kya_scale", "k_steer_comp", "ackermann_factor", "lltd_front",
            "lsd_preload_nm", "lsd_k_drive", "lsd_k_coast", "torque_scale_rwd",
        ),
        description="7-DOF 4-wheel planar model with steady-state MF 6.2 per corner and RWD mechanical LSD, without sprung roll/heave/pitch.",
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
        return np.array([float(vx), float(vy), float(wz), om0, om0, om0, om0], dtype=np.float64)

    def _inject_vx_observer(self, x: np.ndarray, dv: float) -> np.ndarray:
        x_out = x.copy()
        x_out[0] += dv
        x_out[3:7] += dv / self.params.wheel_radius
        return x_out

    def _rhs_and_out(
        self, x: np.ndarray, drv: np.ndarray, ax_est: float, ay_est: float
    ) -> Tuple[np.ndarray, Dict[str, float], float, float]:
        p = self.params
        vx, vy, wz = float(x[0]), float(x[1]), float(x[2])
        om = x[3:7]
        delta_cmd = float(drv[0])
        thr = float(drv[1])
        brk = float(drv[2])

        mass = p.mass
        i_zz = p.i_zz
        l_f = p.l_f
        l_r = p.l_r
        L = p.wheelbase
        tf = p.track_front
        tr = p.track_rear
        r_w = p.wheel_radius
        i_w = p.wheel_inertia

        # Ackermann front wheel angles (+delta -> left turn)
        tan_d = math.tan(delta_cmd)
        denom_fl = 1.0 - 0.5 * (tf / L) * tan_d
        denom_fr = 1.0 + 0.5 * (tf / L) * tan_d
        d_fl_ack = math.atan2(tan_d, max(abs(denom_fl), 0.2)) if delta_cmd >= 0.0 else math.atan2(tan_d, max(abs(denom_fr), 0.2))
        d_fr_ack = math.atan2(tan_d, max(abs(denom_fr), 0.2)) if delta_cmd >= 0.0 else math.atan2(tan_d, max(abs(denom_fl), 0.2))
        ack_f = float(np.clip(p.ackermann_factor, 0.0, 1.5))
        deltas_kin = (
            delta_cmd + ack_f * (d_fl_ack - delta_cmd),
            delta_cmd + ack_f * (d_fr_ack - delta_cmd),
            0.0,
            0.0,
        )

        # Quasi-static 4-corner normal loads (static + aero + QSS ax & ay transfer)
        v_sq = vx * vx + vy * vy
        q_dyn = 0.5 * p.cfg_14dof.air_density * v_sq
        fz_aero = q_dyn * p.cl_a
        fz_f_ax = mass * 9.81 * (l_r / L) + fz_aero * p.aero_balance_front - (mass * p.h_cg * ax_est) / L
        fz_r_ax = mass * 9.81 * (l_f / L) + fz_aero * (1.0 - p.aero_balance_front) + (mass * p.h_cg * ax_est) / L
        dfz_lat_f = p.lltd_front * mass * ay_est * p.h_cg / tf
        dfz_lat_r = (1.0 - p.lltd_front) * mass * ay_est * p.h_cg / tr
        # ISO 8855: +ay -> left turn -> load transfers to right side (FR, RR)
        fz_4 = (
            max(0.5 * fz_f_ax - dfz_lat_f, 15.0),
            max(0.5 * fz_f_ax + dfz_lat_f, 15.0),
            max(0.5 * fz_r_ax - dfz_lat_r, 15.0),
            max(0.5 * fz_r_ax + dfz_lat_r, 15.0),
        )

        x_w = (l_f, l_f, -l_r, -l_r)
        y_w = (0.5 * tf, -0.5 * tf, 0.5 * tr, -0.5 * tr)
        side_s = (1.0, -1.0, 1.0, -1.0)
        cam_4 = (p.camber_f_rad, -p.camber_f_rad, p.camber_r_rad, -p.camber_r_rad)
        lmux = p.lambda_mux
        lmuy = p.lambda_muy
        kya_s = p.kya_scale
        slip_reg = p.cfg_14dof.slip_reg_speed
        trail_f = p.cfg_14dof.susp.mechanical_trail_front
        k_sc = max(p.k_steer_comp, 500.0)
        c_rr = p.cfg_14dof.rolling_resistance_coeff

        fx_c_list = [0.0, 0.0, 0.0, 0.0]
        fy_c_list = [0.0, 0.0, 0.0, 0.0]
        fx_w_list = [0.0, 0.0, 0.0, 0.0]
        f_rr_list = [0.0, 0.0, 0.0, 0.0]

        for i in range(4):
            vhx = vx - wz * y_w[i]
            vhy = vy + wz * x_w[i]
            del_i = deltas_kin[i]
            cd, sd = math.cos(del_i), math.sin(del_i)
            vwx = vhx * cd + vhy * sd
            vwy = -vhx * sd + vhy * cd
            u_den = max(abs(vwx), slip_reg)
            alp_i = -math.atan2(vwy, u_den)
            kap_i = (float(om[i]) * r_w - vwx) / u_den

            fx_i, fy_i = eval_mf62_steady_np(
                p.mf62_r20, kap_i, alp_i, fz_4[i], cam_4[i], side_s[i],
                lmux=lmux, lmuy=lmuy, kya_scale=kya_s,
                p_kpa=p.cfg_14dof.p_infl_kpa, combined=True,
            )

            # One-iteration compliant steer update on front axle (no dynamic lag)
            if i < 2:
                d_comp = max(-0.08, min(0.08, -(fy_i * trail_f) / k_sc))
                del_e = del_i + d_comp
                cd, sd = math.cos(del_e), math.sin(del_e)
                vwx = vhx * cd + vhy * sd
                vwy = -vhx * sd + vhy * cd
                u_den = max(abs(vwx), slip_reg)
                alp_i = -math.atan2(vwy, u_den)
                kap_i = (float(om[i]) * r_w - vwx) / u_den
                fx_i, fy_i = eval_mf62_steady_np(
                    p.mf62_r20, kap_i, alp_i, fz_4[i], cam_4[i], side_s[i],
                    lmux=lmux, lmuy=lmuy, kya_scale=kya_s,
                    p_kpa=p.cfg_14dof.p_infl_kpa, combined=True,
                )

            frr = c_rr * fz_4[i] * math.tanh(vwx / 0.5)
            fx_net = fx_i - frr
            fx_c_list[i] = fx_net * cd - fy_i * sd
            fy_c_list[i] = fx_net * sd + fy_i * cd
            fx_w_list[i] = fx_i
            f_rr_list[i] = frr

        f_drag = q_dyn * p.cd_a * (vx / math.sqrt(v_sq + 1e-4))
        fx_tot = sum(fx_c_list) - f_drag
        fy_tot = sum(fy_c_list)
        mz_tot = sum(x_w[i] * fy_c_list[i] - y_w[i] * fx_c_list[i] for i in range(4))

        ax_body = fx_tot / mass
        ay_body = fy_tot / mass
        dvx = ax_body + wz * vy
        dvy = ay_body - wz * vx
        dwz = mz_tot / i_zz

        t_rl, t_rr, t_bf, t_br = compute_rwd_torques_np(
            vx=vx, om_rl=float(om[2]), om_rr=float(om[3]), thr=thr, brk=brk,
            act_10=p.act_10, wheel_r=r_w, use_lsd=True, use_tc=True,
        )
        t_drv_4 = (0.0, 0.0, t_rl, t_rr)
        t_brk_4 = (t_bf, t_bf, t_br, t_br)
        dom_4 = np.zeros(4, dtype=np.float64)
        for i in range(4):
            t_b_eff = t_brk_4[i] * math.tanh(float(om[i]) / 0.5)
            dom_4[i] = (t_drv_4[i] - t_b_eff - r_w * (fx_w_list[i] + f_rr_list[i])) / i_w

        wz_obs, ay_obs, ax_obs = apply_imu_obs_3d(wz, ay_body, ax_body, 9.81, p.imu_7)
        y = {
            "wz_obs": wz_obs,
            "wx_rads": 0.0,
            "ay_obs": ay_obs,
            "ax_obs": ax_obs,
            "vx_ms": vx,
            "vy_ms": vy,
            "omega_fl": float(om[0]),
            "omega_fr": float(om[1]),
            "omega_rl": float(om[2]),
            "omega_rr": float(om[3]),
        }
        return np.array([dvx, dvy, dwz, dom_4[0], dom_4[1], dom_4[2], dom_4[3]], dtype=np.float64), y, ax_body, ay_body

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
            xc[3:7] = np.maximum(xc[3:7], 0.0)
        _, y_out, ax_end, ay_end = self._rhs_and_out(xc, drv, ax_est, ay_est)
        self._ax_qss = ax_end
        self._ay_qss = ay_end
        return xc, y_out

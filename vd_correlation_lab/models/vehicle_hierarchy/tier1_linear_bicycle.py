#!/usr/bin/env python3
"""
Tier 1 Vehicle Model: Classic 3-State Linear Bicycle (vx, vy, wz).

Features:
  - Constant axle cornering stiffness (C_alpha_f, C_alpha_r) matched to the
    linear slope of UniversalHybridTire v2 at static corner loads.
  - Zero tire saturation, zero load transfer, zero roll/pitch dynamics.
  - Decoupled longitudinal dynamics (drive - brake - aero drag - rolling res).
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


class Tier1LinearBicycle(BaseVehicleModel):
    """3-state linear bicycle model (vx, vy, wz)."""

    metadata = TierMetadata(
        tier="tier1",
        name="Tier 1: 3-State Linear Bicycle",
        n_states=3,
        state_names=("vx", "vy", "wz"),
        subsystems=("linear_cornering_stiffness", "decoupled_longitudinal"),
        active_params=("mass", "i_zz", "l_f", "l_r", "c_alpha_f_axle", "c_alpha_r_axle", "cd_a"),
        description="Classic 3-DOF linear bicycle with constant axle C_alpha and no saturation or load transfer.",
    )

    def __init__(
        self,
        params: Optional[VehicleHierarchyParams] = None,
        dt: float = 0.01,
        rk4_substeps: int = 2,
    ) -> None:
        super().__init__(params or VehicleHierarchyParams.from_phi_calibrated_v2(), dt=dt)
        self.rk4_substeps = max(int(rk4_substeps), 1)

    def default_state(
        self, vx: float = 5.0, vy: float = 0.0, wz: float = 0.0, t_tire_c: float = 20.0
    ) -> np.ndarray:
        return np.array([float(vx), float(vy), float(wz)], dtype=np.float64)

    def _rhs_and_out(self, x: np.ndarray, drv: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        p = self.params
        vx, vy, wz = float(x[0]), float(x[1]), float(x[2])
        delta = float(drv[0])
        thr = float(drv[1])
        brk = float(drv[2])

        mass = p.mass
        i_zz = p.i_zz
        l_f = p.l_f
        l_r = p.l_r
        r_w = p.wheel_radius
        v_safe = math.sqrt(vx * vx + 2.25)

        # Pure linear tire slip angles (ISO 8855: +delta -> +alpha -> +Fy left)
        alpha_f = delta - (vy + l_f * wz) / v_safe
        alpha_r = -(vy - l_r * wz) / v_safe

        fy_f = p.c_alpha_f_axle * alpha_f
        fy_r = p.c_alpha_r_axle * alpha_r

        # Decoupled longitudinal dynamics (kinematic wheel speed -> no spin slip)
        om_kin = vx / r_w
        t_rl, t_rr, t_bf, t_br = compute_rwd_torques_np(
            vx=vx, om_rl=om_kin, om_rr=om_kin, thr=thr, brk=brk,
            act_10=p.act_10, wheel_r=r_w, use_lsd=False, use_tc=False,
        )
        f_drive = (t_rl + t_rr) / r_w
        f_brake = 2.0 * (t_bf + t_br) / r_w
        f_drag = 0.5 * p.cfg_14dof.air_density * p.cd_a * vx * abs(vx)
        f_roll = p.cfg_14dof.rolling_resistance_coeff * mass * 9.81 * math.tanh(vx / 0.5)

        fx_tot = f_drive - f_brake - f_drag - f_roll
        fy_tot = fy_f + fy_r
        mz_tot = l_f * fy_f - l_r * fy_r

        ax_body = fx_tot / mass
        ay_body = fy_tot / mass
        dvx = ax_body + wz * vy
        dvy = ay_body - wz * vx
        dwz = mz_tot / i_zz

        wz_obs, ay_obs, ax_obs = apply_imu_obs_3d(wz, ay_body, ax_body, 9.81, p.imu_7)
        y = {
            "wz_obs": wz_obs,
            "wx_rads": 0.0,
            "ay_obs": ay_obs,
            "ax_obs": ax_obs,
            "vx_ms": vx,
            "vy_ms": vy,
            "omega_fl": om_kin,
            "omega_fr": om_kin,
            "omega_rl": om_kin,
            "omega_rr": om_kin,
        }
        return np.array([dvx, dvy, dwz], dtype=np.float64), y

    def step(
        self,
        x: np.ndarray,
        drv: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        h = self.dt / float(self.rk4_substeps)
        xc = np.asarray(x, dtype=np.float64).copy()
        for _ in range(self.rk4_substeps):
            k1, _ = self._rhs_and_out(xc, drv)
            k2, _ = self._rhs_and_out(xc + 0.5 * h * k1, drv)
            k3, _ = self._rhs_and_out(xc + 0.5 * h * k2, drv)
            k4, _ = self._rhs_and_out(xc + h * k3, drv)
            xc = xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            xc[0] = max(xc[0], 0.1)
        _, y_out = self._rhs_and_out(xc, drv)
        return xc, y_out

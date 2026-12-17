#!/usr/bin/env python3
"""
Tier 4 Vehicle Model: Full 14-DOF Chassis + Unsprung + Linear Suspension v1
with Steady-State MF 6.2 (No PINN, No Thermal States, No Elastokinematics v2).

Pure ASCII only.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from vd_correlation_lab.calibration.ter26_44dof_adjoint_sysid import (
    build_imu_obs7_function,
    build_upgraded_rwd_ctrl_function,
)
from vd_correlation_lab.models.differentiable_casadi import (
    OUTPUT_IDX,
    PARAM_IDX,
    STATE_IDX,
    DifferentiableVehicle14Dof,
)
from vd_correlation_lab.models.vehicle_hierarchy.base import (
    BaseVehicleModel,
    TierMetadata,
    VehicleHierarchyParams,
)


class _CasadiVehicleWrapper(BaseVehicleModel):
    """Shared wrapper over DifferentiableVehicle14Dof for Tier 4 and Tier 5."""

    _model: DifferentiableVehicle14Dof
    _theta: np.ndarray

    def _init_casadi_runtime(self, model: DifferentiableVehicle14Dof, theta: np.ndarray) -> None:
        self._model = model
        self._theta = np.asarray(theta, dtype=np.float64).copy()
        self._w = model.default_disturbance(t_tire_c=20.0, t_motor_c=55.0)
        self._fn_ctrl = build_upgraded_rwd_ctrl_function(float(model.cfg.wheel_radius))
        self._fn_obs = build_imu_obs7_function()

    @property
    def casadi_model(self) -> DifferentiableVehicle14Dof:
        return self._model

    def default_state(
        self, vx: float = 5.0, vy: float = 0.0, wz: float = 0.0, t_tire_c: float = 20.0
    ) -> np.ndarray:
        x = self._model.default_state(vx=float(vx), vy=float(vy), wz=float(wz), t_init_c=float(t_tire_c))
        if len(x) >= 40:
            x[32:40] = float(t_tire_c)
        return x

    def _inject_vx_observer(self, x: np.ndarray, dv: float) -> np.ndarray:
        x_out = x.copy()
        x_out[STATE_IDX["vx"]] += dv
        x_out[20:24] += dv / float(self._model.cfg.wheel_radius)
        return x_out

    def step(
        self,
        x: np.ndarray,
        drv: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        w_use = self._w if w is None else w
        u_k = np.asarray(self._fn_ctrl(x[:32], drv, self.params.act_10), dtype=np.float64).ravel()
        x_next, y_next = self._model.step(x, u_k, self._theta, w_use)
        obs_k = np.asarray(self._fn_obs(x_next[:32], y_next, self.params.imu_7), dtype=np.float64).ravel()
        y_dict: Dict[str, float] = {
            "wz_obs": float(obs_k[0]),
            "ay_obs": float(obs_k[1]),
            "ax_obs": float(obs_k[2]),
            "vx_ms": float(obs_k[3]),
            "vy_ms": float(x_next[STATE_IDX["vy"]]),
            "wx_rads": float(x_next[STATE_IDX["wx"]]),
            "omega_fl": float(x_next[STATE_IDX["omega_FL"]]),
            "omega_fr": float(x_next[STATE_IDX["omega_FR"]]),
            "omega_rl": float(x_next[STATE_IDX["omega_RL"]]),
            "omega_rr": float(x_next[STATE_IDX["omega_RR"]]),
            "az_ms2": float(y_next[OUTPUT_IDX["az"]]),
        }
        return x_next, y_dict


class Tier4Full14DofLinearSusp(_CasadiVehicleWrapper):
    """
    Tier 4: Full 14-DOF vehicle model (6 chassis + 4 unsprung z_u + 4 omega_i)
    using linear v1 analytic suspension and quasi-steady MF 6.2 without PINN,
    without thermal states, and without Suspension v2 3D elastokinematics.
    """

    metadata = TierMetadata(
        tier="tier4",
        name="Tier 4: 14-DOF + Linear Suspension v1",
        n_states=14,
        state_names=(
            "vx", "vy", "vz", "wx", "wy", "wz",
            "z_u_FL", "z_u_FR", "z_u_RL", "z_u_RR",
            "omega_FL", "omega_FR", "omega_RL", "omega_RR",
        ),
        subsystems=(
            "6dof_sprung_chassis",
            "4_unsprung_vertical_masses",
            "linear_suspension_v1_analytic",
            "steady_mf62_no_pinn",
            "mechanical_lsd_rwd",
        ),
        active_params=(
            "mass", "i_xx", "i_yy", "i_zz", "k_spring_f", "k_spring_r",
            "k_arb_f", "k_arb_r", "h_rc_f", "h_rc_r", "cl_a", "cd_a",
            "lambda_mux", "lambda_muy", "kya_scale", "k_steer_comp",
        ),
        description="14-DOF full-body vehicle with linear suspension v1 and steady-state MF 6.2 (no PINN, no thermo, no carcass lag).",
    )

    def __init__(
        self,
        params: Optional[VehicleHierarchyParams] = None,
        dt: float = 0.01,
        rk4_substeps: int = 2,
    ) -> None:
        super().__init__(params or VehicleHierarchyParams.from_phi_calibrated_v2(), dt=dt)
        model = DifferentiableVehicle14Dof(
            vehicle_id="ter26_rwd",
            suspension_mode="analytic_1d_lut",
            use_pinn=False,
            grip_profile="COLD_TEST_OCT",
            dt=self.dt,
            rk4_substeps=max(int(rk4_substeps), 1),
            use_thermal_coupling=False,
            use_universal_tire=False,
            include_thermal_states=False,
            use_suspension_v2=False,
        )
        th = self.params.theta_28.copy()
        # Quasi-steady tire contact patch (RK4-stable across the full TeR26 speed range)
        th[PARAM_IDX["sigma_x"]] = float(self.params.overrides.get("sigma_x_tier4", 0.045))
        th[PARAM_IDX["sigma_y"]] = float(self.params.overrides.get("sigma_y_tier4", 0.045))
        self._init_casadi_runtime(model, th)

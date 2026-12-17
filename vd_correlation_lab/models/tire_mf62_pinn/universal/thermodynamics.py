"""
Layer 2: Identifiable 2-State Tire Thermodynamics (C-infinity smooth, NumPy + CasADi SX).

States per wheel:
  - T_s [deg C]: flash surface temperature (fast contact-patch dynamics)
  - T_b [deg C]: bulk / inflation-gas temperature (slow carcass dynamics)

Determines:
  - Hot inflation pressure P_hot = P_cold * (T_b + 273.15) / (T_cold + 273.15)
  - Smooth viscoelastic grip bell mu_therm(T_s) centered at T_opt
  - Smooth carcass/pressure stiffness modulation k_stiff(T_b, P_hot)

Pure ASCII only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi


def _spos(x: Any, eps: float = 1e-2) -> Any:
    if is_casadi(x):
        return 0.5 * (x + ca.sqrt(x * x + eps * eps))
    return 0.5 * (x + np.sqrt(x * x + eps * eps))


def _sabs(x: Any, eps: float = 1e-2) -> Any:
    if is_casadi(x):
        return ca.sqrt(x * x + eps * eps)
    return np.sqrt(x * x + eps * eps)


@dataclass
class ThermoParams:
    """Identifiable 2-state tire thermodynamic parameters."""

    T_opt_c: float = 55.0
    T_spread_c: float = 32.0
    mu_cold_floor: float = 0.72
    mu_overheat_floor: float = 0.80
    C_s: float = 480.0
    C_b: float = 2200.0
    eta_s: float = 0.14
    h_sb: float = 22.0
    h_road_base: float = 0.42
    h_air_base: float = 8.5
    h_air_vel: float = 0.85
    k_hyst: float = 0.0022
    k_brake_rim: float = 0.035
    h_b_amb: float = 6.5
    P_cold_pa: float = 76000.0
    T_cold_c: float = 20.0
    T_amb_c: float = 22.0
    T_road_c: float = 28.0
    k_stiff_temp: float = -0.0018
    k_stiff_press: float = 0.35

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ThermoParams":
        valid = {f: float(data[f]) for f in cls.__dataclass_fields__ if f in data}
        return cls(**valid)


class TwoStateThermodynamics:
    """
    Two-state flash/bulk tire thermal model supporting NumPy arrays and CasADi SX/MX.
    """

    def __init__(self, params: ThermoParams, p0_pa: float = 83000.0, fz0_n: float = 800.0) -> None:
        self.p = params
        self.p0_pa = float(p0_pa)
        self.fz0_n = float(fz0_n)

    def hot_pressure_pa(self, t_b_c: Any, p_cold_pa: Any | None = None) -> Any:
        """Ideal-gas inflation pressure P_hot [Pa] from bulk/gas temperature T_b [deg C]."""
        pc = self.p.P_cold_pa if p_cold_pa is None else p_cold_pa
        t_b_k = _spos(t_b_c + 273.15, eps=1.0)
        t_cold_k = max(self.p.T_cold_c + 273.15, 200.0)
        return pc * (t_b_k / t_cold_k)

    def grip_multiplier(self, t_s_c: Any, lambda_therm: Any = 1.0) -> Any:
        """
        Smooth rational asymmetric viscoelastic grip bell centered at T_opt_c.
        C-infinity differentiable everywhere, bounded cleanly above mu_floor.
        """
        p = self.p
        dt_norm = (t_s_c - p.T_opt_c) / max(p.T_spread_c, 5.0)
        # Smooth asymmetric blend between cold floor and overheat floor via tanh
        if is_casadi(dt_norm):
            w_hot = 0.5 * (1.0 + ca.tanh(2.0 * dt_norm))
        else:
            w_hot = 0.5 * (1.0 + np.tanh(2.0 * dt_norm))
        floor = p.mu_cold_floor * (1.0 - w_hot) + p.mu_overheat_floor * w_hot
        # Smooth rational Lorentzian-Gaussian bell in [floor, 1.0]
        bell = floor + (1.0 - floor) / (1.0 + dt_norm * dt_norm + 0.15 * dt_norm * dt_norm * dt_norm * dt_norm)
        # lambda_therm modulates thermal sensitivity smoothly around 1.0
        return 1.0 + lambda_therm * (bell - 1.0)

    def stiffness_multiplier(self, t_b_c: Any, p_hot_pa: Any) -> Any:
        """
        Carcass & inflation pressure effect on cornering/longitudinal stiffness.
        """
        p = self.p
        dpi = (p_hot_pa - self.p0_pa) / max(self.p0_pa, 1.0e4)
        dt_b = t_b_c - p.T_opt_c
        raw = 1.0 + p.k_stiff_temp * dt_b + p.k_stiff_press * dpi
        return 0.5 + _spos(raw - 0.5, eps=0.05)

    def derivatives(
        self,
        t_s_c: Any,
        t_b_c: Any,
        fz_n: Any,
        fx_n: Any,
        fy_n: Any,
        v_sx: Any,
        v_sy: Any,
        omega_rads: Any,
        v_car_ms: Any,
        p_cold_pa: Any | None = None,
        t_road_c: Any | None = None,
        t_amb_c: Any | None = None,
        q_brake_rim_w: Any = 0.0,
    ) -> Tuple[Any, Any, Any]:
        """
        Compute ODE derivatives (dT_s/dt [C/s], dT_b/dt [C/s], P_hot [Pa]).

        Note: Dissipation power is |Fx * v_sx + Fy * v_sy| smoothed via sabs so
        passivity sign never injects artificial cooling.
        Contact patch area scales smoothly as (Fz / Fz0)^0.7 * (P_hot / P0)^-0.5.
        """
        p = self.p
        tr = p.T_road_c if t_road_c is None else t_road_c
        ta = p.T_amb_c if t_amb_c is None else t_amb_c
        p_hot = self.hot_pressure_pa(t_b_c, p_cold_pa=p_cold_pa)

        fz_pos = _spos(fz_n, eps=10.0)
        p_ratio = _spos(p_hot / max(self.p0_pa, 1.0e4), eps=0.1)
        fz_ratio = _spos(fz_pos / max(self.fz0_n, 100.0), eps=0.02)
        # Smooth contact patch factor A_cp ~ Fz^0.7 * P^-0.5
        if is_casadi(fz_ratio):
            acp_factor = ca.power(fz_ratio, 0.7) * ca.power(p_ratio, -0.5)
        else:
            acp_factor = np.power(fz_ratio, 0.7) * np.power(p_ratio, -0.5)

        # Flash surface slip-power heating: eta_s * |Fx * v_sx + Fy * v_sy|
        slip_power = _sabs(fx_n * v_sx + fy_n * v_sy, eps=1.0)
        q_slip_s = p.eta_s * slip_power

        # Conduction between surface and bulk
        q_cond_sb = p.h_sb * (t_s_c - t_b_c)

        # Contact cooling to road + convective air cooling
        v_pos = _spos(v_car_ms, eps=0.2)
        q_road = p.h_road_base * acp_factor * (t_s_c - tr) * (1.0 + 0.08 * v_pos)
        q_air_s = (p.h_air_base + p.h_air_vel * v_pos) * (t_s_c - ta)

        d_ts = (q_slip_s - q_cond_sb - q_road - q_air_s) / max(p.C_s, 10.0)

        # Bulk carcass hysteresis heating ~ |omega| * (|Fx| + |Fy|)
        om_abs = _sabs(omega_rads, eps=0.5)
        f_mag = _sabs(fx_n, eps=5.0) + _sabs(fy_n, eps=5.0)
        q_hyst = p.k_hyst * om_abs * f_mag
        q_rim = p.k_brake_rim * _spos(q_brake_rim_w, eps=1.0)
        q_air_b = p.h_b_amb * (1.0 + 0.04 * v_pos) * (t_b_c - ta)

        d_tb = (q_hyst + q_cond_sb + q_rim - q_air_b) / max(p.C_b, 50.0)
        return d_ts, d_tb, p_hot

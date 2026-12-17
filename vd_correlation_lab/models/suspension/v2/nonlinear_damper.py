#!/usr/bin/env python3
"""
Pillar 3: 4-Way Click-Adjustable Asymmetric Nonlinear Shim-Stack Damper
(LSC / HSC / LSR / HSR via additive C-infinity softplus) + Smooth Dahl Friction ODE.

Guarantees:
  - F_hyd(0) == 0.0 identically
  - dF_hyd / dv_d > 0 strictly everywhere (C-infinity smooth and strictly monotonic)
  - Smooth Dahl bristle friction capturing spherical rod-end & seal stiction (+4 states)

Pure ASCII. Supports Python floats, NumPy arrays, and CasADi SX/MX.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi, sabs, sclip, softplus


@dataclass
class Damper4WayClicks:
    lsc: float = 10.0
    hsc: float = 10.0
    lsr: float = 11.0
    hsr: float = 10.0


@dataclass
class DamperShaftParams:
    c_lsc: float
    c_hsc: float
    c_lsr: float
    c_hsr: float
    v_knee_c: float
    v_knee_r: float
    beta: float = 65.0


class NonlinearDamper4Way:
    """
    4-Way Asymmetric Shim-Stack Blow-Off Damper + Smooth Dahl Friction Model.

    Shaft velocity sign convention:
      v_d = MR_damper * dz_wheel_dt
      v_d > 0 -> compression (jounce) -> positive upward wheel force opposing bump
      v_d < 0 -> rebound (droop)      -> negative wheel force
    """

    def __init__(self, damper_cfg: Dict[str, Any]) -> None:
        self.cfg = damper_cfg
        c_min_max = damper_cfg.get("clicks_range", [0.0, 20.0])
        self.click_min = float(c_min_max[0])
        self.click_max = float(c_min_max[1])

        self.c_lsc_min = float(damper_cfg.get("c_lsc_min", 1400.0))
        self.c_lsc_max = float(damper_cfg.get("c_lsc_max", 4800.0))
        self.c_hsc_min = float(damper_cfg.get("c_hsc_min", 550.0))
        self.c_hsc_max = float(damper_cfg.get("c_hsc_max", 2200.0))
        self.c_lsr_min = float(damper_cfg.get("c_lsr_min", 1900.0))
        self.c_lsr_max = float(damper_cfg.get("c_lsr_max", 6400.0))
        self.c_hsr_min = float(damper_cfg.get("c_hsr_min", 750.0))
        self.c_hsr_max = float(damper_cfg.get("c_hsr_max", 2800.0))

        self.v_knee_c_base = float(damper_cfg.get("v_knee_comp_base_ms", 0.045))
        self.v_knee_r_base = float(damper_cfg.get("v_knee_reb_base_ms", 0.055))
        self.beta = float(damper_cfg.get("smooth_beta_s_per_m", 65.0))

        df_f = damper_cfg.get("default_clicks_front", {})
        df_r = damper_cfg.get("default_clicks_rear", {})
        self.default_clicks_front = Damper4WayClicks(
            lsc=float(df_f.get("lsc", 10.0)),
            hsc=float(df_f.get("hsc", 10.0)),
            lsr=float(df_f.get("lsr", 11.0)),
            hsr=float(df_f.get("hsr", 10.0)),
        )
        self.default_clicks_rear = Damper4WayClicks(
            lsc=float(df_r.get("lsc", 11.0)),
            hsc=float(df_r.get("hsc", 10.0)),
            lsr=float(df_r.get("lsr", 12.0)),
            hsr=float(df_r.get("hsr", 11.0)),
        )

        dahl = damper_cfg.get("dahl_friction", {})
        self.f_stict = float(dahl.get("F_stict_n", 28.0))
        self.sigma_0 = float(dahl.get("sigma_0_n_per_m", 42000.0))
        self.sigma_1 = float(dahl.get("sigma_1_ns_per_m", 35.0))
        self.eps_v = float(dahl.get("eps_v_ms", 0.0025))

    @classmethod
    def from_json(cls, path: Path) -> "NonlinearDamper4Way":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["nonlinear_damper_4way"])

    def clicks_to_params(
        self,
        click_lsc: Any,
        click_hsc: Any,
        click_lsr: Any,
        click_hsr: Any,
    ) -> Tuple[Any, Any, Any, Any, Any, Any]:
        """
        Smooth C-infinity click-to-damping mapping (clicks in [0, 20]):
          click 0  -> softest shim stack
          click 20 -> stiffest shim stack
        """
        span = max(self.click_max - self.click_min, 1.0)
        u_lsc = sclip((click_lsc - self.click_min) / span, 0.0, 1.0, 1e-4)
        u_hsc = sclip((click_hsc - self.click_min) / span, 0.0, 1.0, 1e-4)
        u_lsr = sclip((click_lsr - self.click_min) / span, 0.0, 1.0, 1e-4)
        u_hsr = sclip((click_hsr - self.click_min) / span, 0.0, 1.0, 1e-4)

        c_lsc = self.c_lsc_min + u_lsc * (self.c_lsc_max - self.c_lsc_min)
        c_hsc = self.c_hsc_min + u_hsc * (self.c_hsc_max - self.c_hsc_min)
        c_lsr = self.c_lsr_min + u_lsr * (self.c_lsr_max - self.c_lsr_min)
        c_hsr = self.c_hsr_min + u_hsr * (self.c_hsr_max - self.c_hsr_min)

        # Higher HSC/HSR preload delays shim blow-off knee slightly
        v_knee_c = self.v_knee_c_base * (0.75 + 0.50 * u_hsc)
        v_knee_r = self.v_knee_r_base * (0.75 + 0.50 * u_hsr)
        return c_lsc, c_hsc, c_lsr, c_hsr, v_knee_c, v_knee_r

    def eval_hydraulic_shaft_force(
        self,
        v_d: Any,
        c_lsc: Any,
        c_hsc: Any,
        c_lsr: Any,
        c_hsr: Any,
        v_knee_c: Any,
        v_knee_r: Any,
    ) -> Any:
        """
        Additive softplus 4-way blow-off law with exact F_hyd(0) == 0 and dF/dv_d > 0.

        f_raw(v) =
            c_lsc * softplus(v, beta) - (c_lsc - c_hsc) * softplus(v - v_knee_c, beta)
          - c_lsr * softplus(-v, beta) + (c_lsr - c_hsr) * softplus(-v - v_knee_r, beta)
        F_hyd(v) = f_raw(v) - f_raw(0)
        """
        b = self.beta

        def _f_raw(vel: Any) -> Any:
            sp_c0 = softplus(vel, b)
            sp_ck = softplus(vel - v_knee_c, b)
            sp_r0 = softplus(-vel, b)
            sp_rk = softplus(-vel - v_knee_r, b)
            return (
                c_lsc * sp_c0
                - (c_lsc - c_hsc) * sp_ck
                - c_lsr * sp_r0
                + (c_lsr - c_hsr) * sp_rk
            )

        return _f_raw(v_d) - _f_raw(0.0 * v_d)

    def eval_dahl_friction(self, v_d: Any, z_fr: Any) -> Tuple[Any, Any]:
        """
        Smooth C-infinity Dahl bristle friction model for spherical rod-ends & shaft seals:
          dz_fr/dt = v_d - (sigma_0 * sqrt(v_d^2 + eps_v^2) / F_stict) * z_fr
          F_stict_out = sigma_0 * z_fr + sigma_1 * dz_fr/dt
        Returns (dz_fr_dt, F_stict_out_n).
        """
        v_abs = sabs(v_d, self.eps_v)
        dz_fr_dt = v_d - (self.sigma_0 * v_abs / max(self.f_stict, 1e-3)) * z_fr
        f_stict_out = self.sigma_0 * z_fr + self.sigma_1 * dz_fr_dt
        return dz_fr_dt, f_stict_out

    def eval_wheel_force(
        self,
        dz_wheel_dt: Any,
        mr_damper: Any,
        z_fr: Any,
        clicks: Optional[Damper4WayClicks] = None,
        is_front: bool = True,
        damping_scale: Any = 1.0,
        include_dahl: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate total wheel-referred damper + Dahl friction force (N) and state ODE dz_fr/dt.
        """
        clk = clicks if clicks is not None else (self.default_clicks_front if is_front else self.default_clicks_rear)
        c_lsc, c_hsc, c_lsr, c_hsr, v_kc, v_kr = self.clicks_to_params(
            clk.lsc, clk.hsc, clk.lsr, clk.hsr
        )
        v_d = mr_damper * dz_wheel_dt
        f_hyd_shaft = damping_scale * self.eval_hydraulic_shaft_force(
            v_d=v_d,
            c_lsc=c_lsc,
            c_hsc=c_hsc,
            c_lsr=c_lsr,
            c_hsr=c_hsr,
            v_knee_c=v_kc,
            v_knee_r=v_kr,
        )
        if include_dahl:
            dz_fr_dt, f_stict_shaft = self.eval_dahl_friction(v_d, z_fr)
        else:
            dz_fr_dt = 0.0 * v_d
            f_stict_shaft = 0.0 * v_d

        f_shaft_tot = f_hyd_shaft + f_stict_shaft
        f_wheel_tot = mr_damper * f_shaft_tot
        return {
            "v_damper_ms": v_d,
            "f_hyd_shaft_n": f_hyd_shaft,
            "f_stict_shaft_n": f_stict_shaft,
            "f_shaft_total_n": f_shaft_tot,
            "f_wheel_total_n": f_wheel_tot,
            "dz_fr_dt": dz_fr_dt,
        }

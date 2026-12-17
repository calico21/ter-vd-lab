#!/usr/bin/env python3
"""
TeR_Suspension v2 Unified Facade combining:
  - Pillar 1: LinkageKinematics3D (CAD 3D hardpoints -> C-infinity smooth MRs, RC, SVSA, decoupled heave/roll)
  - Pillar 2: Elastokinematics6x6 (Ansys 6x6 compliance + 3-iteration unrolled fixed-point coupling)
  - Pillar 3: NonlinearDamper4Way (4-way click LSC/HSC/LSR/HSR softplus + Dahl stiction ODE)
  - Pillar 4: ISO8608RoadProfile & SmoothKerbProfile (road excitation & CPLV metrics)

Pure ASCII. Zero hard branches inside symbolic/numeric runtime physics.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import (
    is_casadi,
    sclip,
    smax,
    smooth_bumpstop,
    softplus,
    spos,
)
from vd_correlation_lab.models.suspension.v2.elastokinematics_6x6 import (
    Elastokinematics6x6,
    ensure_symmetric_psd,
    from_ansys_unit_load_cases,
)
from vd_correlation_lab.models.suspension.v2.linkage_kinematics_3d import (
    AxleKinematicsSurrogate,
    LinkageKinematics3D,
)
from vd_correlation_lab.models.suspension.v2.nonlinear_damper import (
    Damper4WayClicks,
    NonlinearDamper4Way,
)
from vd_correlation_lab.models.suspension.v2.road_roughness_and_kerbs import (
    ISO8608RoadProfile,
    SmoothKerbProfile,
    compute_cplv,
    effective_grip_loss_from_cplv,
)

class SeriesCoiloverSpringStack:
    """
    C-infinity smooth series Main + Helper coilover spring stack model.

    Physical regimes along shaft compression x (m >= 0 from free stack length):
      1. Helper + Main active in series (0 < x < x_bind):
           k_series = k_main * k_helper / (k_main + k_helper)
         where helper reaches solid height x_h_max at F_h_bind = k_helper * x_h_max.
      2. Main active only (x_bind <= x < x_solid - margin):
           k_eff = k_main
      3. Main coil-bind protection (x >= x_solid - margin):
           smooth high stiffness k_cb engaging before total stroke x_solid = x_h_max + x_m_max.
    """

    def __init__(
        self,
        k_main_nm: float,
        k_helper_nm: float,
        x_helper_max_m: float,
        x_main_max_m: float,
        f_static_shaft_n: float,
        preload_n: float = 0.0,
        beta_per_m: float = 600.0,
        cb_margin_m: float = 0.002,
        k_cb_nm: float = 500000.0,
    ) -> None:
        self.k_main = float(k_main_nm)
        self.k_helper = float(k_helper_nm)
        self.x_h_max = float(x_helper_max_m)
        self.x_m_max = float(x_main_max_m)
        self.f_h_bind = self.k_helper * self.x_h_max
        self.k_series = (self.k_main * self.k_helper) / max(self.k_main + self.k_helper, 1.0)
        self.x_bind = self.f_h_bind / max(self.k_series, 1.0)
        self.x_solid = self.x_h_max + self.x_m_max
        self.beta = float(beta_per_m)
        self.cb_margin = float(cb_margin_m)
        self.x_cb_start = self.x_solid - self.cb_margin
        self.k_cb = float(k_cb_nm)
        self.f_static_shaft = float(f_static_shaft_n)
        self.preload = float(preload_n)
        self.x_eq = self.solve_equilibrium_compression(self.f_static_shaft + self.preload)
        self.f_eq = float(self.eval_stack_force(self.x_eq))

    def eval_stack_force(self, x_total_m: Any) -> Any:
        """Total axial shaft spring force F_stack(x) [N] strictly C-infinity smooth."""
        dk = self.k_main - self.k_series
        return (
            self.k_series * softplus(x_total_m, self.beta)
            + dk * softplus(x_total_m - self.x_bind, self.beta)
            + self.k_cb * softplus(x_total_m - self.x_cb_start, self.beta)
        )

    def eval_effective_rate(self, x_total_m: float) -> float:
        """Analytical derivative dF_stack/dx [N/m] at stack compression x_total_m."""
        dx = 1e-6
        return float((self.eval_stack_force(x_total_m + dx) - self.eval_stack_force(x_total_m - dx)) / (2.0 * dx))

    def solve_equilibrium_compression(self, target_force_n: float) -> float:
        """Solve F_stack(x_eq) = target_force_n via deterministic bisection."""
        lo, hi = 0.0, self.x_solid + 0.02
        t = float(max(target_force_n, 0.0))
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if float(self.eval_stack_force(mid)) < t:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def eval_dynamic_shaft_force(self, x_shaft_m: Any, x_eq_override_m: Optional[float] = None) -> Any:
        """Dynamic axial shaft force delta_F = F_stack(x_eq + x_shaft) - F_stack(x_eq)."""
        xeq = self.x_eq if x_eq_override_m is None else float(x_eq_override_m)
        feq = self.f_eq if x_eq_override_m is None else float(self.eval_stack_force(xeq))
        return self.eval_stack_force(xeq + x_shaft_m) - feq


V2_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"


class TeRSuspensionV2:
    """
    Unified 4-pillar suspension subsystem usable standalone (NumPy/CasADi)
    or embedded inside the 44-state DifferentiableVehicle14Dof model.
    """

    def __init__(
        self,
        config_dict: Dict[str, Any],
        clicks_front: Optional[Damper4WayClicks] = None,
        clicks_rear: Optional[Damper4WayClicks] = None,
    ) -> None:
        self.cfg = config_dict
        self.vehicle_id = str(config_dict.get("vehicle_id", "ter27_4wd"))
        self.geom = config_dict["geometry"]
        self.springs = config_dict["springs_and_decoupling"]

        self.kinematics = LinkageKinematics3D(config_dict)
        self.elasto = Elastokinematics6x6.from_dict(config_dict["elastokinematics_6x6"])
        self.damper = NonlinearDamper4Way(config_dict["nonlinear_damper_4way"])

        self.clicks_front = clicks_front or self.damper.default_clicks_front
        self.clicks_rear = clicks_rear or self.damper.default_clicks_rear

        self.decoupled_heave_roll = bool(self.springs.get("decoupled_heave_roll", True))
        self.decoupled_heave_roll_ratio = float(self.springs.get("decoupled_heave_roll_ratio", 2.1))
        self.k_spring_f0 = float(self.springs["k_spring_front_n_m"])
        self.k_spring_r0 = float(self.springs["k_spring_rear_n_m"])
        self.k_heave_f0 = float(self.springs["k_heave_front_n_m"])
        self.k_heave_r0 = float(self.springs["k_heave_rear_n_m"])
        self.k_roll_f0 = float(self.springs["k_roll_front_nm_rad"])
        self.k_roll_r0 = float(self.springs["k_roll_rear_nm_rad"])
        self.k_arb_f0 = float(self.springs["k_arb_front_n_m"])
        self.k_arb_r0 = float(self.springs["k_arb_rear_n_m"])
        self.mr_f0 = float(self.springs["motion_ratio_front_0"])
        self.mr_r0 = float(self.springs["motion_ratio_rear_0"])

        self.bs_start_f = float(self.springs.get("bumpstop_start_front_m", 0.025))
        self.bs_start_r = float(self.springs.get("bumpstop_start_rear_m", 0.025))
        self.bs_k1_f = float(self.springs.get("bumpstop_k1_front_n_m", 120000.0))
        self.bs_k1_r = float(self.springs.get("bumpstop_k1_rear_n_m", 150000.0))
        self.bs_k2_f = float(self.springs.get("bumpstop_k2_front_n_m2", 2000000.0))
        self.bs_k2_r = float(self.springs.get("bumpstop_k2_rear_n_m2", 2500000.0))

        self.use_series_coilover_springs = bool(self.springs.get("use_series_coilover_springs", False))
        self.coil_front: Optional[SeriesCoiloverSpringStack] = None
        self.coil_rear: Optional[SeriesCoiloverSpringStack] = None
        if self.use_series_coilover_springs and "coilover_springs" in self.springs:
            cs = self.springs["coilover_springs"]
            fm, rm, hp = cs["front_main"], cs["rear_main"], cs["helper"]
            self.coil_front = SeriesCoiloverSpringStack(
                k_main_nm=float(fm["rate_n_m"]),
                k_helper_nm=float(hp["rate_n_m"]),
                x_helper_max_m=float(hp["max_stroke_m"]),
                x_main_max_m=float(fm["max_stroke_m"]),
                f_static_shaft_n=float(cs.get("static_shaft_load_front_n", 689.0)),
                preload_n=float(cs.get("default_preload_front_n", 120.0)),
                beta_per_m=float(cs.get("transition_beta_per_m", 600.0)),
                cb_margin_m=float(cs.get("coil_bind_margin_m", 0.002)),
                k_cb_nm=float(cs.get("coil_bind_stiffness_n_m", 500000.0)),
            )
            self.coil_rear = SeriesCoiloverSpringStack(
                k_main_nm=float(rm["rate_n_m"]),
                k_helper_nm=float(hp["rate_n_m"]),
                x_helper_max_m=float(hp["max_stroke_m"]),
                x_main_max_m=float(rm["max_stroke_m"]),
                f_static_shaft_n=float(cs.get("static_shaft_load_rear_n", 842.0)),
                preload_n=float(cs.get("default_preload_rear_n", 150.0)),
                beta_per_m=float(cs.get("transition_beta_per_m", 600.0)),
                cb_margin_m=float(cs.get("coil_bind_margin_m", 0.002)),
                k_cb_nm=float(cs.get("coil_bind_stiffness_n_m", 500000.0)),
            )

    @classmethod
    def from_vehicle(
        cls,
        vehicle_id: str = "ter27_4wd",
        clicks_front: Optional[Damper4WayClicks] = None,
        clicks_rear: Optional[Damper4WayClicks] = None,
    ) -> "TeRSuspensionV2":
        vid = str(vehicle_id).strip().lower()
        if "ter27" in vid:
            cfg_path = V2_CONFIGS_DIR / "ter27_suspension.json"
        elif "ter26" in vid:
            cfg_path = V2_CONFIGS_DIR / "ter26_suspension.json"
        else:
            raise ValueError(f"Unknown vehicle_id '{vehicle_id}' for TeRSuspensionV2")
        return cls(
            config_dict=json.loads(cfg_path.read_text(encoding="utf-8")),
            clicks_front=clicks_front,
            clicks_rear=clicks_rear,
        )

    def eval_vertical_forces(
        self,
        dz_4: Any,
        dz_dot_4: Any,
        z_fr_4: Any,
        mrs_damper_4: Any,
        mrs_heave_4: Any,
        k_spring_f: Optional[Any] = None,
        k_spring_r: Optional[Any] = None,
        k_arb_f: Optional[Any] = None,
        k_arb_r: Optional[Any] = None,
        c_damp_f_scale: Any = 1.0,
        c_damp_r_scale: Any = 1.0,
        clicks_front: Optional[Damper4WayClicks] = None,
        clicks_rear: Optional[Damper4WayClicks] = None,
        include_dahl: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate decoupled 2.1x heave/roll spring + 4-way softplus damper + Dahl friction
        + progressive bumpstops for [FL, FR, RL, RR]. Strictly C-infinity smooth.
        """
        ksf = self.k_spring_f0 if k_spring_f is None else k_spring_f
        ksr = self.k_spring_r0 if k_spring_r is None else k_spring_r
        karbf = self.k_arb_f0 if k_arb_f is None else k_arb_f
        karbr = self.k_arb_r0 if k_arb_r is None else k_arb_r

        # Corner/heave spring contribution: exact main+helper series coilover stack when active
        f_spring = []
        if self.use_series_coilover_springs and self.coil_front is not None and self.coil_rear is not None:
            for i in range(4):
                is_f = i < 2
                mr_d = mrs_damper_4[i]
                stack = self.coil_front if is_f else self.coil_rear
                df_shaft = stack.eval_dynamic_shaft_force(mr_d * dz_4[i])
                f_spring.append(mr_d * df_shaft)
        else:
            for i in range(4):
                is_f = i < 2
                mr_h = mrs_heave_4[i]
                ks = ksf if is_f else ksr
                f_sp_i = ks * (mr_h * mr_h) * dz_4[i]
                f_spring.append(f_sp_i)

            if self.decoupled_heave_roll:
                zh_f = 0.5 * (dz_4[0] + dz_4[1])
                zr_f = 0.5 * (dz_4[0] - dz_4[1])
                zh_r = 0.5 * (dz_4[2] + dz_4[3])
                zr_r = 0.5 * (dz_4[2] - dz_4[3])

                mr_f_mean = 0.5 * (mrs_damper_4[0] + mrs_damper_4[1])
                mr_r_mean = 0.5 * (mrs_damper_4[2] + mrs_damper_4[3])
                k_heave_eff_f = 2.0 * ksf * (mr_f_mean * mr_f_mean) * self.decoupled_heave_roll_ratio
                k_heave_eff_r = 2.0 * ksr * (mr_r_mean * mr_r_mean) * self.decoupled_heave_roll_ratio

                k_roll_wheel_f = 2.0 * ksf * (mr_f_mean * mr_f_mean)
                k_roll_wheel_r = 2.0 * ksr * (mr_r_mean * mr_r_mean)

                f_sp_f_l = 0.5 * k_heave_eff_f * zh_f + 0.5 * k_roll_wheel_f * zr_f
                f_sp_f_r = 0.5 * k_heave_eff_f * zh_f - 0.5 * k_roll_wheel_f * zr_f
                f_sp_r_l = 0.5 * k_heave_eff_r * zh_r + 0.5 * k_roll_wheel_r * zr_r
                f_sp_r_r = 0.5 * k_heave_eff_r * zh_r - 0.5 * k_roll_wheel_r * zr_r
                f_spring = [f_sp_f_l, f_sp_f_r, f_sp_r_l, f_sp_r_r]

        # 4-way nonlinear damper + Dahl friction per corner
        f_damper = []
        dz_fr_dots = []
        f_stict_list = []
        cf_clk = clicks_front or self.clicks_front
        cr_clk = clicks_rear or self.clicks_rear
        for i in range(4):
            is_f = i < 2
            d_out = self.damper.eval_wheel_force(
                dz_wheel_dt=dz_dot_4[i],
                mr_damper=mrs_damper_4[i],
                z_fr=z_fr_4[i],
                clicks=cf_clk if is_f else cr_clk,
                is_front=is_f,
                damping_scale=c_damp_f_scale if is_f else c_damp_r_scale,
                include_dahl=include_dahl,
            )
            f_damper.append(d_out["f_wheel_total_n"])
            dz_fr_dots.append(d_out["dz_fr_dt"])
            f_stict_list.append(d_out["f_stict_shaft_n"])

        # ARB pure roll moment
        f_arb_fl = karbf * (dz_4[0] - dz_4[1])
        f_arb_rl = karbr * (dz_4[2] - dz_4[3])
        f_arb = [f_arb_fl, -f_arb_fl, f_arb_rl, -f_arb_rl]

        # Bumpstops
        f_bump = []
        for i in range(4):
            is_f = i < 2
            f_bump.append(
                smooth_bumpstop(
                    dz_4[i],
                    self.bs_start_f if is_f else self.bs_start_r,
                    self.bs_k1_f if is_f else self.bs_k1_r,
                    self.bs_k2_f if is_f else self.bs_k2_r,
                    eps=1e-4,
                )
            )

        f_tot = [f_spring[i] + f_damper[i] + f_bump[i] + f_arb[i] for i in range(4)]
        is_ca = any(is_casadi(v) for v in f_tot + dz_fr_dots)
        pack = ca.vertcat if is_ca else (lambda *args: np.array(args, dtype=np.float64))

        return {
            "f_susp": pack(*f_tot),
            "f_spring": pack(*f_spring),
            "f_damper": pack(*f_damper),
            "f_bumpstop": pack(*f_bump),
            "f_arb": pack(*f_arb),
            "dz_fr_dt": pack(*dz_fr_dots),
            "f_stict_shaft": pack(*f_stict_list),
        }


__all__ = [
    "AxleKinematicsSurrogate",
    "Damper4WayClicks",
    "Elastokinematics6x6",
    "ISO8608RoadProfile",
    "LinkageKinematics3D",
    "NonlinearDamper4Way",
    "SeriesCoiloverSpringStack",
    "SmoothKerbProfile",
    "TeRSuspensionV2",
    "compute_cplv",
    "effective_grip_loss_from_cplv",
    "ensure_symmetric_psd",
    "from_ansys_unit_load_cases",
]

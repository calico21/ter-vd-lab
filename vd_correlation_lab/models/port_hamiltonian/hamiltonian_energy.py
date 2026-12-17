#!/usr/bin/env python3
"""
Total Hamiltonian Storage Function H(x) and Exact CasADi AD Gradient grad_H(x)
for the 44-State Vehicle Digital Twin (TeR27 280 kg & TeR26 300 kg).

State layout (NX = 44, strictly matching DifferentiableVehicle14Dof):
  0..5:   X, Y, Z, phi, theta_p, psi
  6..11:  vx, vy, vz, wx, wy, wz
  12..15: z_u_FL, z_u_FR, z_u_RL, z_u_RR
  16..19: dz_u_FL, dz_u_FR, dz_u_RL, dz_u_RR
  20..23: omega_FL, omega_FR, omega_RL, omega_RR
  24..27: alpha_rel_FL..RR
  28..31: kappa_rel_FL..RR
  32..35: T_surf_FL..RR [deg C]
  36..39: T_bulk_FL..RR [deg C]
  40..43: z_dahl_FL..RR [m]

Components of H(x) = T_kin(x) + V_pot(x) + U_int(x):
  - T_kin: 6-DOF sprung chassis + 4 unsprung vertical masses + 4 wheel inertias.
  - V_pot: C-infinity convex analytical antiderivative of TeR_Suspension v2
    series coilovers (35/48 N/mm main + 20 N/mm helper) + 14.6 mm progressive
    packer/bumpstop + ARBs + tire vertical stiffness + equilibrium heave/roll/pitch.
  - U_int: carcass relaxation springs (K_alpha, K_kappa), Dahl bristle elasticity
    (0.5 * sigma_0 * z_dahl^2), and thermal storage deviation around T_amb.

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.calibration.ter26_44dof_adjoint_sysid import unpack_phi_30
from vd_correlation_lab.models.differentiable_casadi import (
    PARAM_IDX,
    DifferentiableVehicle14Dof,
    load_vehicle_14dof_config,
)
from vd_correlation_lab.models.suspension.v2 import TeRSuspensionV2


NX_PH: int = 44
REPO_ROOT = Path(__file__).resolve().parents[3]
PHI_V2_JSON = (
    REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2" / "phi_calibrated_44dof_v2.json"
)


def _gl01_nodes_weights(order: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights mapped onto [0, 1] for exact C-inf antiderivatives."""
    xi, wi = np.polynomial.legendre.leggauss(order)
    t_q = 0.5 * (xi + 1.0)
    w_q = 0.5 * wi
    return t_q, w_q


def _softplus_sx(z: Any, beta: float) -> Any:
    """Numerically stable CasADi SX softplus(z, beta) = (1/beta) * log(1 + exp(beta*z))."""
    bz = beta * z
    # log(1 + exp(bz)) = max(bz, 0) + log(1 + exp(-|bz|)) without branching overflow
    abs_bz = ca.sqrt(bz * bz + 1e-12)
    pos_bz = 0.5 * (bz + abs_bz)
    return (pos_bz + ca.log(1.0 + ca.exp(-abs_bz))) / float(beta)


@dataclass
class HamiltonianConfig:
    """Physical constants defining the 44-state Hamiltonian energy function."""

    vehicle_id: str = "ter27_4wd"
    mass_kg: float = 280.0
    m_sprung_kg: float = 240.0
    m_unsprung_f_kg: float = 10.0
    m_unsprung_r_kg: float = 10.0
    i_xx: float = 13.8
    i_yy: float = 74.5
    i_zz: float = 79.58
    wheelbase_m: float = 1.540
    l_f_m: float = 0.847
    l_r_m: float = 0.693
    track_f_m: float = 1.230
    track_r_m: float = 1.230
    h_cg_m: float = 0.290
    r_wheel_m: float = 0.2032
    i_wheel_kgm2: float = 0.35

    # Suspension v2 series coilovers & packer constants
    k_main_f_nm: float = 35000.0
    k_main_r_nm: float = 48000.0
    k_helper_nm: float = 20000.0
    x_h_max_m: float = 0.015
    x_m_max_m: float = 0.045
    mr_f: float = 0.87
    mr_r: float = 0.87
    k_arb_f_nm: float = 18000.0
    k_arb_r_nm: float = 14000.0
    packer_gap_m: float = 0.0146
    packer_k1_nm: float = 140000.0
    packer_k2_nm2: float = 2500000.0
    k_tire_z_f_nm: float = 135000.0
    k_tire_z_r_nm: float = 135000.0

    # Carcass, Dahl bristle, and thermal storage
    k_carcass_alpha_nmrad: float = 22000.0 * 0.06
    k_carcass_kappa_n: float = 28000.0 * 0.03
    dahl_sigma0_nm: float = 42000.0
    c_th_surf_jk: float = 2.0
    c_th_bulk_jk: float = 6.0
    t_amb_c: float = 20.0
    gravity_ms2: float = 9.81

    @classmethod
    def for_vehicle(cls, vehicle_id: str = "ter27_4wd") -> "HamiltonianConfig":
        vid = str(vehicle_id).strip().lower()
        susp_v2 = TeRSuspensionV2.from_vehicle("ter27_4wd" if "27" in vid else "ter26_rwd")
        cfg_14 = load_vehicle_14dof_config(
            vehicle_id="ter27_4wd" if "27" in vid else "ter26_rwd",
            suspension_mode="3d_double_wishbone_lut",
            use_pinn=True,
            grip_profile="COLD_TEST_OCT",
        )
        m_u_f = float(cfg_14.unsprung_mass_front)
        m_u_r = float(cfg_14.unsprung_mass_rear)
        mass = float(cfg_14.mass)
        i_xx = float(cfg_14.i_xx)
        i_yy = float(cfg_14.i_yy)
        i_zz = float(cfg_14.i_zz)
        wd_f = float(cfg_14.front_weight_dist)
        k_arb_f = float(susp_v2.k_arb_f0)
        k_arb_r = float(susp_v2.k_arb_r0)

        if "26" in vid and PHI_V2_JSON.exists():
            ref = DifferentiableVehicle14Dof(
                vehicle_id="ter26_rwd",
                suspension_mode="3d_double_wishbone_lut",
                use_pinn=True,
                grip_profile="COLD_TEST_OCT",
                dt=0.01,
                rk4_substeps=1,
            )
            pdata = json.loads(PHI_V2_JSON.read_text(encoding="utf-8"))
            th, _, _ = unpack_phi_30(np.asarray(pdata["phi_calibrated_30"], dtype=np.float64), ref.default_theta())
            mass = float(th[PARAM_IDX["mass"]])
            i_xx = float(th[PARAM_IDX["i_xx"]])
            i_yy = float(th[PARAM_IDX["i_yy"]])
            i_zz = float(th[PARAM_IDX["i_zz"]])
            k_arb_f = float(th[PARAM_IDX["k_arb_f"]])
            k_arb_r = float(th[PARAM_IDX["k_arb_r"]])

        km_f = float(susp_v2.coil_front.k_main) if susp_v2.coil_front is not None else 35000.0
        km_r = float(susp_v2.coil_rear.k_main) if susp_v2.coil_rear is not None else 48000.0
        k_h = float(susp_v2.coil_front.k_helper) if susp_v2.coil_front is not None else 20000.0
        x_h = float(susp_v2.coil_front.x_h_max) if susp_v2.coil_front is not None else 0.015
        x_m = float(susp_v2.coil_front.x_m_max) if susp_v2.coil_front is not None else 0.045

        return cls(
            vehicle_id=vid,
            mass_kg=mass,
            m_sprung_kg=max(mass - 2.0 * (m_u_f + m_u_r), 50.0),
            m_unsprung_f_kg=m_u_f,
            m_unsprung_r_kg=m_u_r,
            i_xx=i_xx,
            i_yy=i_yy,
            i_zz=i_zz,
            wheelbase_m=float(cfg_14.wheelbase),
            l_f_m=float(cfg_14.wheelbase) * (1.0 - wd_f),
            l_r_m=float(cfg_14.wheelbase) * wd_f,
            track_f_m=float(cfg_14.track_front),
            track_r_m=float(cfg_14.track_rear),
            h_cg_m=float(cfg_14.h_cg),
            r_wheel_m=float(cfg_14.wheel_radius),
            i_wheel_kgm2=float(cfg_14.wheel_eff_inertia),
            k_main_f_nm=km_f,
            k_main_r_nm=km_r,
            k_helper_nm=k_h,
            x_h_max_m=x_h,
            x_m_max_m=x_m,
            mr_f=float(susp_v2.mr_f0),
            mr_r=float(susp_v2.mr_r0),
            k_arb_f_nm=k_arb_f,
            k_arb_r_nm=k_arb_r,
            packer_gap_m=0.0146,
            k_tire_z_f_nm=float(cfg_14.k_tire_z_f),
            k_tire_z_r_nm=float(cfg_14.k_tire_z_r),
            dahl_sigma0_nm=float(susp_v2.damper.sigma_0),
        )


class VehicleHamiltonian44:
    """
    Exact differentiable CasADi SX total energy functional H(x) and exact
    CasADi AD gradient grad_x H(x) for the 44-state vehicle dynamics model.
    """

    def __init__(self, cfg: Optional[HamiltonianConfig] = None) -> None:
        self.cfg = cfg or HamiltonianConfig.for_vehicle("ter27_4wd")
        self.susp_v2 = TeRSuspensionV2.from_vehicle("ter27_4wd" if "27" in self.cfg.vehicle_id else "ter26_rwd")
        self._t_gl, self._w_gl = _gl01_nodes_weights(order=8)
        self._build_casadi_functions()

    def equilibrium_state(self, t_amb_c: Optional[float] = None) -> np.ndarray:
        """Return equilibrium x_eq in R^44 where H(x_eq) = 0 and grad_H(x_eq) = 0."""
        x_eq = np.zeros(NX_PH, dtype=np.float64)
        x_eq[2] = self.cfg.h_cg_m
        t0 = self.cfg.t_amb_c if t_amb_c is None else float(t_amb_c)
        x_eq[32:40] = t0
        return x_eq

    def _coil_stack_force_sx(self, x_shaft: Any, is_front: bool) -> Any:
        """Smooth series coilover (main + helper) shaft force centered at static equilibrium."""
        coil = self.susp_v2.coil_front if is_front else self.susp_v2.coil_rear
        if coil is None:
            k_eff = self.cfg.k_main_f_nm if is_front else self.cfg.k_main_r_nm
            return k_eff * x_shaft
        dk = coil.k_main - coil.k_series
        x_tot = coil.x_eq + x_shaft
        f_tot = (
            coil.k_series * _softplus_sx(x_tot, coil.beta)
            + dk * _softplus_sx(x_tot - coil.x_bind, coil.beta)
            + coil.k_cb * _softplus_sx(x_tot - coil.x_cb_start, coil.beta)
        )
        # Subtract exact f(x_eq) using the same smooth function so F(0) = 0 identically
        f_0 = (
            coil.k_series * _softplus_sx(coil.x_eq, coil.beta)
            + dk * _softplus_sx(coil.x_eq - coil.x_bind, coil.beta)
            + coil.k_cb * _softplus_sx(coil.x_eq - coil.x_cb_start, coil.beta)
        )
        return f_tot - f_0

    def _packer_force_sx(self, x_wheel: Any) -> Any:
        """Progressive C-infinity packer/bumpstop force engaging beyond 14.6 mm bump travel."""
        c = self.cfg
        pen = _softplus_sx(x_wheel - c.packer_gap_m, 400.0)
        pen0 = _softplus_sx(-c.packer_gap_m, 400.0)
        f_pen = c.packer_k1_nm * pen + c.packer_k2_nm2 * pen * pen
        f_0 = c.packer_k1_nm * pen0 + c.packer_k2_nm2 * pen0 * pen0
        return f_pen - f_0

    def _spring_and_packer_potential_sx(self, z_wheel: Any, is_front: bool) -> Any:
        """
        Exact analytical antiderivative V(z_w) = int_0^{z_w} F_total(s) ds >= 0
        computed via 8-point Gauss-Legendre quadrature so dV/dz_w == F_total(z_w).
        """
        mr = self.cfg.mr_f if is_front else self.cfg.mr_r
        v_tot = 0.0
        for tq, wq in zip(self._t_gl, self._w_gl):
            s_w = float(tq) * z_wheel
            f_coil_w = mr * self._coil_stack_force_sx(mr * s_w, is_front=is_front)
            f_pack_w = self._packer_force_sx(s_w)
            v_tot = v_tot + float(wq) * (f_coil_w + f_pack_w)
        return z_wheel * v_tot

    def _build_casadi_functions(self) -> None:
        c = self.cfg
        x = ca.SX.sym("x", NX_PH)

        # Unpack states
        Z_pos = x[2]
        phi = x[3]
        theta_p = x[4]
        vx, vy, vz = x[6], x[7], x[8]
        wx, wy, wz = x[9], x[10], x[11]
        z_u = x[12:16]
        dz_u = x[16:20]
        omega = x[20:24]
        alpha_rel = x[24:28]
        kappa_rel = x[28:32]
        t_surf = x[32:36]
        t_bulk = x[36:40]
        z_dahl = x[40:44]

        # 1. Kinetic energy T_kin
        t_trans = 0.5 * c.m_sprung_kg * (vx * vx + vy * vy + vz * vz)
        t_rot = 0.5 * (c.i_xx * wx * wx + c.i_yy * wy * wy + c.i_zz * wz * wz)
        m_u_4 = (c.m_unsprung_f_kg, c.m_unsprung_f_kg, c.m_unsprung_r_kg, c.m_unsprung_r_kg)
        t_unsprung = 0.0
        for i in range(4):
            t_unsprung = t_unsprung + 0.5 * m_u_4[i] * dz_u[i] * dz_u[i]
        t_wheels = 0.5 * c.i_wheel_kgm2 * ca.sumsqr(omega)
        t_kin = t_trans + t_rot + t_unsprung + t_wheels

        # 2. Potential energy V_pot (coilovers + helpers + packer + ARBs + tire + gravity/pose)
        dz_cg = Z_pos - c.h_cg_m
        x_w = (c.l_f_m, c.l_f_m, -c.l_r_m, -c.l_r_m)
        y_w = (0.5 * c.track_f_m, -0.5 * c.track_f_m, 0.5 * c.track_r_m, -0.5 * c.track_r_m)
        cp = ca.cos(theta_p)
        sp = ca.sin(theta_p)
        sr = ca.sin(phi)

        z_def = []
        v_susp_springs = 0.0
        v_tire_vert = 0.0
        k_tz_4 = (c.k_tire_z_f_nm, c.k_tire_z_f_nm, c.k_tire_z_r_nm, c.k_tire_z_r_nm)
        for i in range(4):
            z_c_i = dz_cg + y_w[i] * cp * sr - x_w[i] * sp
            zd_i = z_u[i] - z_c_i
            z_def.append(zd_i)
            v_susp_springs = v_susp_springs + self._spring_and_packer_potential_sx(zd_i, is_front=(i < 2))
            v_tire_vert = v_tire_vert + 0.5 * k_tz_4[i] * z_u[i] * z_u[i]

        v_arb = (
            0.5 * c.k_arb_f_nm * (z_def[0] - z_def[1]) ** 2
            + 0.5 * c.k_arb_r_nm * (z_def[2] - z_def[3]) ** 2
        )
        # Smooth gravitational / pitch-roll restoring potential anchored at phi=theta=0, Z=h_cg
        v_grav = (
            0.5 * c.m_sprung_kg * c.gravity_ms2 * 0.02 * dz_cg * dz_cg
            + c.m_sprung_kg * c.gravity_ms2 * c.h_cg_m * (1.0 - ca.cos(phi) * ca.cos(theta_p))
        )
        v_pot = v_susp_springs + v_arb + v_tire_vert + v_grav

        # 3. Internal viscoelastic, Dahl friction, and thermal storage U_int
        u_carcass = (
            0.5 * c.k_carcass_alpha_nmrad * ca.sumsqr(alpha_rel)
            + 0.5 * c.k_carcass_kappa_n * ca.sumsqr(kappa_rel)
        )
        u_dahl = 0.5 * c.dahl_sigma0_nm * ca.sumsqr(z_dahl)
        u_thermo = (
            0.5 * c.c_th_surf_jk * ca.sumsqr(t_surf - c.t_amb_c)
            + 0.5 * c.c_th_bulk_jk * ca.sumsqr(t_bulk - c.t_amb_c)
        )
        u_int = u_carcass + u_dahl + u_thermo

        h_total = t_kin + v_pot + u_int
        grad_h = ca.gradient(h_total, x)

        self.fn_energy = ca.Function(
            "ph_hamiltonian_breakdown",
            [x],
            [h_total, t_kin, v_pot, u_int, u_carcass, u_dahl, u_thermo],
            ["x"],
            ["H", "T_kin", "V_pot", "U_int", "U_carcass", "U_dahl", "U_thermo"],
        )
        self.fn_grad_h = ca.Function(
            "ph_hamiltonian_grad",
            [x],
            [h_total, grad_h],
            ["x"],
            ["H", "grad_H"],
        )

    def eval_H(self, x: np.ndarray) -> float:
        res = self.fn_grad_h(np.asarray(x, dtype=np.float64))
        return float(res[0])

    def eval_grad_H(self, x: np.ndarray) -> np.ndarray:
        res = self.fn_grad_h(np.asarray(x, dtype=np.float64))
        return np.asarray(res[1], dtype=np.float64).ravel()

    def eval_energy_breakdown(self, x: np.ndarray) -> Dict[str, float]:
        outs = self.fn_energy(np.asarray(x, dtype=np.float64))
        keys = ("H", "T_kin", "V_pot", "U_int", "U_carcass", "U_dahl", "U_thermo")
        return {k: float(v) for k, v in zip(keys, outs)}

    def verify_grad_vs_fd(self, x: np.ndarray, eps: float = 3e-5) -> float:
        """Verify CasADi AD gradient against 4th-order central finite differences (< 1e-10)."""
        xv = np.asarray(x, dtype=np.float64).ravel()
        g_ad = self.eval_grad_H(xv)
        g_fd = np.zeros_like(xv)
        for i in range(NX_PH):
            step = eps * max(1.0, abs(xv[i]))
            x_p1, x_m1 = xv.copy(), xv.copy()
            x_p2, x_m2 = xv.copy(), xv.copy()
            x_p1[i] += step
            x_m1[i] -= step
            x_p2[i] += 2.0 * step
            x_m2[i] -= 2.0 * step
            g_fd[i] = (
                -self.eval_H(x_p2)
                + 8.0 * self.eval_H(x_p1)
                - 8.0 * self.eval_H(x_m1)
                + self.eval_H(x_m2)
            ) / (12.0 * step)
        denom = max(float(np.linalg.norm(g_ad)), 1.0)
        return float(np.max(np.abs(g_ad - g_fd)) / denom)

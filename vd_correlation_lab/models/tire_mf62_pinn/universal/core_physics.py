"""
Layers 1 & 3: Dimensionless Buckingham-Pi Normalization, Full Pacejka MF 6.2,
and Transient Carcass / Footprint Dynamics (C-infinity smooth, NumPy + CasADi SX).

Coordinate convention: ISO 8855 / ROS REP-103 (+X forward, +Y left, +Z up).
Pure ASCII only.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi


def _atan(x: Any) -> Any:
    return ca.atan(x) if is_casadi(x) else np.arctan(x)


def _sin(x: Any) -> Any:
    return ca.sin(x) if is_casadi(x) else np.sin(x)


def _cos(x: Any) -> Any:
    return ca.cos(x) if is_casadi(x) else np.cos(x)


def _tan(x: Any) -> Any:
    return ca.tan(x) if is_casadi(x) else np.tan(x)


def _exp(x: Any) -> Any:
    return ca.exp(x) if is_casadi(x) else np.exp(x)


def _sqrt(x: Any) -> Any:
    return ca.sqrt(x) if is_casadi(x) else np.sqrt(x)


def _tanh(x: Any) -> Any:
    return ca.tanh(x) if is_casadi(x) else np.tanh(x)


def _spos(x: Any, eps: float = 1e-3) -> Any:
    return 0.5 * (x + _sqrt(x * x + eps * eps))


def _sabs(x: Any, eps: float = 1e-4) -> Any:
    return _sqrt(x * x + eps * eps)


def _smax(a: Any, b: Any, eps: float = 1e-4) -> Any:
    return 0.5 * (a + b + _sqrt((a - b) * (a - b) + eps * eps))


def _smin(a: Any, b: Any, eps: float = 1e-4) -> Any:
    return 0.5 * (a + b - _sqrt((a - b) * (a - b) + eps * eps))


def _sclip(x: Any, lo: float, hi: float, eps: float = 1e-3) -> Any:
    return _smin(_smax(x, lo, eps=eps), hi, eps=eps)


def _ssign(x: Any, eps: float = 1e-4) -> Any:
    return x / _sqrt(x * x + eps * eps)


def _shape_cos(b: Any, c: Any, e: Any, x: Any) -> Any:
    bx = b * x
    return _cos(c * _atan(bx - e * (bx - _atan(bx))))


class UniversalCorePhysics:
    """
    Implements:
      - Layer 1: Buckingham-Pi dimensionless slip/load/pressure scaling + full MF 6.2
        (Fx, Fy, Mz with pneumatic trail, Mx overturning, My rolling resistance).
      - Layer 3: Load/pressure-dependent relaxation lengths, singularity-free transient
        slip ODE, centrifugal radius growth, vertical deflection, and smooth arctan Re.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg = config
        nom = config["nominal"]
        self.fz0: float = float(nom["Fz0"])
        self.p0_pa: float = float(nom["P0_pa"])
        self.p0_kpa: float = self.p0_pa / 1000.0
        self.r0: float = float(nom["R0_m"])
        self.v0: float = float(nom.get("V0_ms", 16.6667))
        self.fz_min_gate: float = float(nom.get("Fz_min_gate_n", 45.0))
        self.fz_valid_max: float = float(nom.get("Fz_valid_max_n", 1600.0))
        self.dfz_max: float = (self.fz_valid_max - self.fz0) / max(self.fz0, 1.0)

        self.mf: Dict[str, float] = {k: float(v) for k, v in config["mf62"].items()}
        tr = config["transient"]
        self.sigma_kappa0: float = float(tr.get("sigma_kappa0", 0.18))
        self.sigma_alpha0: float = float(tr.get("sigma_alpha0", 0.28))
        self.sigma_load_exp: float = float(tr.get("sigma_load_exp", 0.35))
        self.sigma_press_exp: float = float(tr.get("sigma_press_exp", -0.25))
        self.v_low: float = float(tr.get("v_low_ms", 1.2))
        self.q_v1: float = float(tr.get("q_v1", 0.008))
        self.k_z0: float = float(tr.get("k_z0", self.mf.get("VERTICAL_STIFFNESS", 115000.0)))
        self.k_zp: float = float(tr.get("k_zp", 620.0))
        self.b_re: float = float(tr.get("b_re", 0.65))
        self.d_re: float = float(tr.get("d_re", 0.40))
        self.f_re: float = float(tr.get("f_re", 0.12))

    def _p(self, key: str, default: float = 0.0) -> float:
        return self.mf.get(key, default)

    # ------------------------------------------------------------------
    # Layer 3: Carcass Geometry, Rolling Radius & Transient Relaxation
    # ------------------------------------------------------------------
    def compute_footprint_geometry(
        self,
        fz_n: Any,
        p_hot_pa: Any,
        omega_rads: Any,
    ) -> Dict[str, Any]:
        """
        Compute centrifugal unloaded radius R_omega, vertical deflection rho_z,
        loaded radius R_l, and smooth arctan dynamic effective rolling radius R_e.
        """
        fz_pos = _spos(fz_n, eps=1.0)
        p_kpa = _spos(p_hot_pa / 1000.0, eps=5.0)
        dpi_kpa = p_kpa - self.p0_kpa

        # Centrifugal growth: R_omega = R0 * (1 + q_v1 * (omega * R0 / V0)^2)
        v_rot = omega_rads * self.r0 / max(self.v0, 1.0)
        r_omega = self.r0 * (1.0 + self.q_v1 * v_rot * v_rot)

        # Pressure-dependent vertical stiffness and smooth nonlinear deflection
        k_z = _smax(self.k_z0 + self.k_zp * dpi_kpa, 2.0e4, eps=100.0)
        rho_z_lin = fz_pos / k_z
        # Mild progressive stiffening at high deflection
        rho_z = rho_z_lin / (1.0 + 1.5 * rho_z_lin / self.r0)
        r_l = _smax(r_omega - rho_z, 0.5 * self.r0, eps=1e-3)

        # Smooth arctan effective rolling radius R_e (Pacejka Eq. 9.236)
        rho_f0 = self.fz0 / k_z
        rho_norm = rho_z / _smax(rho_f0, 1e-4, eps=1e-5)
        r_e = r_omega - rho_f0 * (self.d_re * _atan(self.b_re * rho_norm) + self.f_re * rho_norm)
        r_e = _sclip(r_e, 0.55 * self.r0, 1.05 * r_omega, eps=1e-4)

        return {
            "R_omega": r_omega,
            "R_l": r_l,
            "R_e": r_e,
            "rho_z": rho_z,
            "k_z": k_z,
        }

    def compute_relaxation_lengths(self, fz_n: Any, p_hot_pa: Any) -> Tuple[Any, Any]:
        """Load- and pressure-dependent relaxation lengths sigma_kappa, sigma_alpha [m]."""
        fz_ratio = _spos(fz_n / max(self.fz0, 50.0), eps=0.05)
        p_ratio = _spos(p_hot_pa / max(self.p0_pa, 1.0e4), eps=0.1)
        if is_casadi(fz_ratio):
            scale = ca.power(fz_ratio, self.sigma_load_exp) * ca.power(p_ratio, self.sigma_press_exp)
        else:
            scale = np.power(fz_ratio, self.sigma_load_exp) * np.power(p_ratio, self.sigma_press_exp)
        sigma_k = _sclip(self.sigma_kappa0 * scale, 0.04, 0.80, eps=1e-3)
        sigma_a = _sclip(self.sigma_alpha0 * scale, 0.06, 1.20, eps=1e-3)
        return sigma_k, sigma_a

    def transient_slip_derivatives(
        self,
        kappa_t: Any,
        alpha_t: Any,
        kappa_ss: Any,
        alpha_ss: Any,
        vx_wheel_ms: Any,
        fz_n: Any,
        p_hot_pa: Any,
    ) -> Tuple[Any, Any]:
        """
        Singularity-free first-order carcass relaxation ODE:
          d(kappa_t)/dt = (V_eff / sigma_kappa) * (kappa_ss - kappa_t)
          d(alpha_t)/dt = (V_eff / sigma_alpha) * (alpha_ss - alpha_t)
        where V_eff = sqrt(V_cx^2 + V_low^2) avoids division by zero at V_cx -> 0.
        """
        sigma_k, sigma_a = self.compute_relaxation_lengths(fz_n, p_hot_pa)
        v_eff = _sqrt(vx_wheel_ms * vx_wheel_ms + self.v_low * self.v_low)
        dk_dt = (v_eff / sigma_k) * (kappa_ss - kappa_t)
        da_dt = (v_eff / sigma_a) * (alpha_ss - alpha_t)
        return dk_dt, da_dt

    # ------------------------------------------------------------------
    # Layer 1: Buckingham-Pi Dimensionless Features + Full Pacejka MF 6.2
    # ------------------------------------------------------------------
    def evaluate_mf62_and_pi(
        self,
        kappa: Any,
        alpha: Any,
        fz_n: Any,
        gamma: Any,
        p_hot_pa: Any,
        mu_therm: Any = 1.0,
        k_stiff_therm: Any = 1.0,
        lambda_mux: Any = 1.0,
        lambda_muy: Any = 1.0,
        lambda_kx: Any = 1.0,
        lambda_ky: Any = 1.0,
        lambda_mz: Any = 1.0,
        v_cx_ms: Any = 15.0,
        side: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Evaluate full C-infinity smooth Pacejka MF 6.2 and compute Buckingham-Pi
        dimensionless inputs for the Layer 4 neural residual.
        """
        fz_pos = _spos(fz_n, eps=0.5)
        dfz_raw = (fz_pos - self.fz0) / max(self.fz0, 1.0)
        dfz = _smin(dfz_raw, self.dfz_max, eps=1e-3)
        dpi = (p_hot_pa - self.p0_pa) / max(self.p0_pa, 1.0e4)
        fz_gate = _tanh(fz_pos / max(self.fz_min_gate, 1.0))

        abs_gamma = _sabs(gamma, eps=1e-5)
        gamma_sq = gamma * gamma

        # --- Pure lateral Fy0 ---
        cy = self._p("PCY1", 1.44)
        camber_f_y = _smax(1.0 - self._p("PDY3", 0.0) * gamma_sq, 0.2, eps=1e-4)
        mu_y_base = (
            (self._p("PDY1", 2.4) + self._p("PDY2", -0.25) * dfz)
            * (1.0 + self._p("PPY3", 0.0) * dpi + self._p("PPY4", 0.0) * dpi * dpi)
            * camber_f_y
        )
        mu_y_eff = _spos(mu_y_base * mu_therm * lambda_muy, eps=0.05)
        dy = mu_y_eff * fz_pos

        shy = side * (self._p("PHY1", 0.0) + self._p("PHY2", 0.0) * dfz) + self._p("PHY3", 0.0) * gamma
        svy = (
            side * fz_pos * (self._p("PVY1", 0.0) + self._p("PVY2", 0.0) * dfz)
            + fz_pos * (self._p("PVY3", 0.0) + self._p("PVY4", 0.0) * dfz) * gamma
        ) * fz_gate

        tan_alpha = _tan(_sclip(alpha, -1.35, 1.35, eps=1e-3))
        alpha_y = alpha + shy
        kya = (
            lambda_ky
            * k_stiff_therm
            * self._p("PKY1", 40.0)
            * self.fz0
            * (1.0 + self._p("PPY1", 0.0) * dpi)
            * (1.0 - self._p("PKY3", 0.0) * abs_gamma)
            * _sin(
                2.0
                * _atan(
                    fz_pos / (self._p("PKY2", 2.0) * self.fz0 * (1.0 + self._p("PPY2", 0.0) * dpi) + 1e-3)
                )
            )
        )
        by = kya / _spos(cy * dy, eps=1.0)
        ey_raw = (self._p("PEY1", -0.2) + self._p("PEY2", 0.0) * dfz) * (
            1.0
            + self._p("PEY5", 0.0) * gamma_sq
            - (self._p("PEY3", 0.0) + self._p("PEY4", 0.0) * gamma) * _ssign(alpha_y, eps=1e-4)
        )
        ey = _sclip(ey_raw, -10.0, 1.0, eps=1e-4)
        y_arg = by * alpha_y
        fy0 = dy * _sin(cy * _atan(y_arg - ey * (y_arg - _atan(y_arg)))) + svy

        # --- Pure longitudinal Fx0 ---
        cx = self._p("PCX1", 1.50)
        camber_f_x = _smax(1.0 - self._p("PDX3", 0.0) * gamma_sq, 0.2, eps=1e-4)
        mu_x_base = (
            (self._p("PDX1", 2.1) + self._p("PDX2", 0.0) * dfz)
            * (1.0 + self._p("PPX3", 0.0) * dpi + self._p("PPX4", 0.0) * dpi * dpi)
            * camber_f_x
        )
        mu_x_eff = _spos(mu_x_base * mu_therm * lambda_mux, eps=0.05)
        dx = mu_x_eff * fz_pos
        kx = kappa + self._p("PHX1", 0.0) + self._p("PHX2", 0.0) * dfz
        svx = fz_pos * (self._p("PVX1", 0.0) + self._p("PVX2", 0.0) * dfz) * fz_gate
        kxk = (
            lambda_kx
            * k_stiff_therm
            * fz_pos
            * (self._p("PKX1", 40.0) + self._p("PKX2", 0.0) * dfz)
            * _exp(_sclip(self._p("PKX3", 0.0) * dfz, -5.0, 5.0, eps=1e-3))
            * (1.0 + self._p("PPX1", 0.0) * dpi + self._p("PPX2", 0.0) * dpi * dpi)
        )
        bx = kxk / _spos(cx * dx, eps=1.0)
        ex_raw = (self._p("PEX1", -0.2) + self._p("PEX2", 0.0) * dfz + self._p("PEX3", 0.0) * dfz * dfz) * (
            1.0 - self._p("PEX4", 0.0) * _ssign(kx, eps=1e-4)
        )
        ex = _sclip(ex_raw, -10.0, 1.0, eps=1e-4)
        x_arg = bx * kx
        fx0 = dx * _sin(cx * _atan(x_arg - ex * (x_arg - _atan(x_arg)))) + svx

        # --- Combined slip weighting G_xalpha, G_yk ---
        bxa = (self._p("RBX1", 12.0) + self._p("RBX3", 0.0) * gamma_sq) * _cos(
            _atan(self._p("RBX2", 10.0) * kappa)
        )
        exa = _sclip(self._p("REX1", 0.1) + self._p("REX2", 0.0) * dfz, -10.0, 1.0, eps=1e-4)
        gxa_den = _smax(_shape_cos(bxa, self._p("RCX1", 1.02), exa, self._p("RHX1", 0.0)), 1e-4, eps=1e-5)
        gxa = _smax(_shape_cos(bxa, self._p("RCX1", 1.02), exa, alpha + self._p("RHX1", 0.0)) / gxa_den, 0.0, eps=1e-5)

        byk = (self._p("RBY1", 12.5) + self._p("RBY4", 0.0) * gamma_sq) * _cos(
            _atan(self._p("RBY2", 11.0) * (alpha - self._p("RBY3", 0.0)))
        )
        eyk = _sclip(self._p("REY1", 0.1) + self._p("REY2", 0.0) * dfz, -10.0, 1.0, eps=1e-4)
        shyk = self._p("RHY1", 0.0) + self._p("RHY2", 0.0) * dfz
        gyk_den = _smax(_shape_cos(byk, self._p("RCY1", 1.0), eyk, shyk), 1e-4, eps=1e-5)
        gyk = _smax(_shape_cos(byk, self._p("RCY1", 1.0), eyk, kappa + shyk) / gyk_den, 0.0, eps=1e-5)

        dvyk = (
            mu_y_eff
            * fz_pos
            * (self._p("RVY1", 0.0) + self._p("RVY2", 0.0) * dfz + self._p("RVY3", 0.0) * gamma)
            * _cos(_atan(self._p("RVY4", 0.0) * alpha))
        )
        svyk = dvyk * _sin(self._p("RVY5", 1.9) * _atan(self._p("RVY6", 10.0) * kappa)) * fz_gate

        fx_mf = gxa * fx0 * fz_gate
        fy_mf = (gyk * fy0 + svyk) * fz_gate

        # --- Self-aligning torque Mz = -t(alpha_eq)*Fy + Mzr + s*Fx ---
        shf = shy + svy / _spos(kya, eps=1.0)
        sht = self._p("QHZ1", 0.0) + self._p("QHZ2", 0.0) * dfz + (self._p("QHZ3", 0.0) + self._p("QHZ4", 0.0) * dfz) * gamma
        alpha_t = alpha + sht
        alpha_r = alpha + shf
        kx_eq = (kxk / _spos(kya, eps=1.0)) * kappa
        alpha_t_mag = _sqrt(alpha_t * alpha_t + kx_eq * kx_eq + 1e-10)
        alpha_r_mag = _sqrt(alpha_r * alpha_r + kx_eq * kx_eq + 1e-10)
        alpha_t_signed = _ssign(alpha_t, eps=1e-4) * alpha_t_mag

        dt = (
            (fz_pos / max(self.fz0, 1.0))
            * self.r0
            * (self._p("QDZ1", 0.13) + self._p("QDZ2", 0.0) * dfz)
            * (1.0 + self._p("PPZ1", 0.0) * dpi)
            * (1.0 + self._p("QDZ3", 0.0) * abs_gamma + self._p("QDZ4", 0.0) * gamma_sq)
        )
        ct = self._p("QCZ1", 1.65)
        bt = (self._p("QBZ1", 6.5) + self._p("QBZ2", 2.5) * dfz + self._p("QBZ3", 0.0) * dfz * dfz) * (
            1.0 + self._p("QBZ4", 0.0) * gamma + self._p("QBZ5", 0.0) * abs_gamma
        )
        t_arg = bt * alpha_t_mag
        et_raw = (self._p("QEZ1", 0.0) + self._p("QEZ2", 1.5) * dfz + self._p("QEZ3", 0.0) * dfz * dfz) * (
            1.0
            + (self._p("QEZ4", 0.0) + self._p("QEZ5", 0.0) * gamma)
            * (2.0 / math.pi)
            * _atan(bt * ct * alpha_t_signed)
        )
        et = _sclip(et_raw, -10.0, 1.0, eps=1e-4)
        trail = dt * _cos(ct * _atan(t_arg - et * (t_arg - _atan(t_arg)))) * _cos(alpha)
        mz_prime = -trail * (fy_mf - svyk)

        dr = (
            fz_pos
            * self.r0
            * (
                side * (self._p("QDZ6", 0.0) + self._p("QDZ7", 0.0) * dfz)
                + (self._p("QDZ8", 2.0) + self._p("QDZ9", 0.0) * dfz) * (1.0 + self._p("PPZ2", 0.0) * dpi) * gamma
            )
            * _cos(alpha)
        )
        br = self._p("QBZ9", 8.0) + self._p("QBZ10", 0.0) * by * cy
        mzr = dr * _cos(_atan(br * alpha_r_mag))
        s_arm = self.r0 * (
            self._p("SSZ1", 0.0)
            + self._p("SSZ2", 0.04) * (fy_mf / max(self.fz0, 1.0))
            + (self._p("SSZ3", 0.01) + self._p("SSZ4", 0.0) * dfz) * gamma
        )
        mz_mf = lambda_mz * (mz_prime + mzr + s_arm * fx_mf) * fz_gate

        # --- Overturning moment Mx and rolling resistance My ---
        mx_mf = (
            self.r0
            * fz_pos
            * (1.0 + self._p("PPMX1", 0.0) * dpi)
            * (
                self._p("QSX1", 0.0)
                - self._p("QSX2", 2.0) * gamma
                + self._p("QSX3", 0.05) * (fy_mf / max(self.fz0, 1.0))
            )
            * fz_gate
        )
        v_norm = _sabs(v_cx_ms, eps=0.5) / max(self.v0, 1.0)
        qsy_sum = (
            self._p("QSY1", 0.015)
            + self._p("QSY2", 0.0) * (fx_mf / max(self.fz0, 1.0))
            + self._p("QSY3", 0.001) * v_norm
            + self._p("QSY4", 0.0) * v_norm * v_norm * v_norm * v_norm
        )
        my_mf = -self.r0 * fz_pos * qsy_sum * _tanh(v_cx_ms / 0.5) * fz_gate

        # --- Buckingham-Pi dimensionless coordinates ---
        kappa_tilde = (kxk / _spos(mu_x_eff * fz_pos, eps=10.0)) * kappa
        alpha_tilde = (kya / _spos(mu_y_eff * fz_pos, eps=10.0)) * tan_alpha

        return {
            "Fx_mf": fx_mf,
            "Fy_mf": fy_mf,
            "Mz_mf": mz_mf,
            "Mx": mx_mf,
            "My": my_mf,
            "mu_x": mu_x_eff,
            "mu_y": mu_y_eff,
            "C_Fx": kxk,
            "C_Fy": kya,
            "Gxa": gxa,
            "Gyk": gyk,
            "trail_m": trail,
            "fz_gate": fz_gate,
            "dfz": dfz,
            "dpi": dpi,
            "kappa_tilde": kappa_tilde,
            "alpha_tilde": alpha_tilde,
        }

#!/usr/bin/env python3
"""
Pillar 2: 6x6 Corner Elastokinematics (Compliance Matrix from 6 Unit Ansys FEA Cases)
+ 3-Iteration Unrolled Fixed-Point Tire-Compliance Coupling in NumPy and CasADi SX/MX.

No algebraic loops; strict C-infinity smoothness; exact AD gradients.
Pure ASCII.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi, sclip


# Canonical wheel-center compliance vector ordering:
#   Wrench: W_wc = [Fx (N), Fy (N), Fz (N), Mx (Nm), My (Nm), Mz (Nm)]
#   Deflection: q_ek = [dx (m), dy (m), dz (m), d_gamma (rad), d_caster (rad), d_delta (rad)]
WRENCH_LABELS: Tuple[str, ...] = ("Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm")
DEFLECTION_LABELS: Tuple[str, ...] = ("dx_m", "dy_m", "dz_m", "d_gamma_rad", "d_caster_rad", "d_delta_rad")


def ensure_symmetric_psd(mat: np.ndarray, min_eig: float = 1e-12) -> np.ndarray:
    """Symmetrize and project 6x6 compliance matrix onto symmetric PSD cone."""
    M = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    evals, evecs = np.linalg.eigh(M)
    evals_clipped = np.maximum(evals, min_eig)
    return (evecs * evals_clipped) @ evecs.T


def from_ansys_unit_load_cases(
    unit_load_displacements: np.ndarray,
    unit_loads: Tuple[float, ...] = (1000.0, 1000.0, 1000.0, 100.0, 100.0, 100.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Reconstruct 6x6 symmetric PSD compliance matrix C from 6 unit Ansys FEA load cases.

    Parameters
    ----------
    unit_load_displacements : array-like (6, 6)
        Column j is the resulting deflection vector [dx, dy, dz, d_gamma, d_caster, d_delta]
        under unit load vector j applied in wheel-center coordinates.
    unit_loads : tuple of 6 floats
        Magnitudes of each FEA unit load [Fx_N, Fy_N, Fz_N, Mx_Nm, My_Nm, Mz_Nm].
    """
    D = np.asarray(unit_load_displacements, dtype=np.float64)
    if D.shape != (6, 6):
        raise ValueError(f"Expected (6, 6) Ansys unit-load table, got {D.shape}")
    L = np.asarray(unit_loads, dtype=np.float64)
    C_raw = D / L[None, :]
    asym_rel = float(np.linalg.norm(C_raw - C_raw.T) / max(np.linalg.norm(C_raw), 1e-15))
    C_psd = ensure_symmetric_psd(C_raw)
    min_eig = float(np.min(np.linalg.eigvalsh(C_psd)))
    return C_psd, {"asymmetry_rel": asym_rel, "min_eigenvalue": min_eig}


@dataclass
class ComplianceResult:
    dx_m: Any
    dy_m: Any
    dz_m: Any
    d_gamma_rad: Any
    d_caster_rad: Any
    d_delta_rad: Any


class Elastokinematics6x6:
    """
    6x6 Wheel-Center Corner Compliance Matrix + Unrolled 3-Iteration Fixed-Point
    Tire-Compliance Coupling Solver.

    Transform contact-patch wrench (Fx_cp, Fy_cp, Fz_cp, Mz_cp) -> wheel-center wrench:
      W_wc = [
        Fx_cp,
        Fy_cp,
        Fz_cp,
        Fy_cp * r_loaded,                  # Mx (overturning arm at wheel center)
        -Fx_cp * r_loaded,                 # My (longitudinal brake/drive pitch torque)
        Mz_cp - Fy_cp * mech_trail - Fx_cp * scrub_signed,  # Mz (kingpin/steer align moment)
      ]
    and compute compliant deflection:
      q_ek = C_i(z_w) @ W_wc
    taking left/right symmetry into account cleanly.
    """

    def __init__(
        self,
        C_front: np.ndarray,
        C_rear: np.ndarray,
        travel_modulation_per_m: float = 1.2,
    ) -> None:
        self.C_front = ensure_symmetric_psd(C_front)
        self.C_rear = ensure_symmetric_psd(C_rear)
        self.travel_modulation_per_m = float(travel_modulation_per_m)

        # Eigenvalue & PSD audit metadata
        self.eigvals_front = np.linalg.eigvalsh(self.C_front)
        self.eigvals_rear = np.linalg.eigvalsh(self.C_rear)

    @classmethod
    def from_json(cls, path: Path) -> "Elastokinematics6x6":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ek = data["elastokinematics_6x6"]
        return cls(
            C_front=np.asarray(ek["front_C0"], dtype=np.float64),
            C_rear=np.asarray(ek["rear_C0"], dtype=np.float64),
            travel_modulation_per_m=float(ek.get("travel_modulation_per_m", 1.2)),
        )

    @classmethod
    def from_dict(cls, ek_dict: Dict[str, Any]) -> "Elastokinematics6x6":
        return cls(
            C_front=np.asarray(ek_dict["front_C0"], dtype=np.float64),
            C_rear=np.asarray(ek_dict["rear_C0"], dtype=np.float64),
            travel_modulation_per_m=float(ek_dict.get("travel_modulation_per_m", 1.2)),
        )

    def wheel_center_wrench(
        self,
        fx_cp: Any,
        fy_cp: Any,
        fz_cp: Any,
        mz_cp: Any,
        r_loaded: Any,
        mech_trail: Any,
        scrub_radius: Any,
        is_right: bool,
    ) -> Any:
        """
        Convert tire contact-patch loads (ISO wheel frame) to wheel-center 6-wrench:
          [Fx, Fy, Fz, Mx, My, Mz]
        Sign convention:
          - Left corner is at +Y, right corner at -Y.
          - Positive Fy_cp pushes chassis left -> contact patch pulls bottom right (-Y),
            producing rolling moment Mx_wc = +Fy_cp * r_loaded (ISO +X tilt = camber loss).
          - Scrub offset arm flips sign between left (+Y) and right (-Y).
        """
        scrub_signed = (-scrub_radius) if is_right else scrub_radius
        mx_wc = fy_cp * r_loaded
        my_wc = -fx_cp * r_loaded
        mz_wc = mz_cp - fy_cp * mech_trail + fx_cp * scrub_signed
        if any(is_casadi(v) for v in (fx_cp, fy_cp, fz_cp, mz_cp, r_loaded, mech_trail, scrub_radius)):
            return ca.vertcat(fx_cp, fy_cp, fz_cp, mx_wc, my_wc, mz_wc)
        return np.array([fx_cp, fy_cp, fz_cp, mx_wc, my_wc, mz_wc], dtype=np.float64)

    def eval_deflection(
        self,
        is_front: bool,
        is_right: bool,
        z_w: Any,
        fx_cp: Any,
        fy_cp: Any,
        fz_cp: Any,
        mz_cp: Any,
        r_loaded: Any = 0.20,
        mech_trail: Any = 0.018,
        scrub_radius: Any = 0.012,
    ) -> Dict[str, Any]:
        """
        Evaluate 6-DOF corner elastic deflection q_ek = scale(z_w) * C_base @ W_wc
        strictly C-infinity smoothly for both NumPy and CasADi SX/MX.
        """
        C0 = self.C_front if is_front else self.C_rear
        # Mild smooth geometric stiffness modulation over suspension travel (+/- ~4%)
        zw_c = sclip(z_w, -0.05, 0.05, 1e-4)
        scale = 1.0 + self.travel_modulation_per_m * (zw_c * zw_c * 8.0)

        W = self.wheel_center_wrench(
            fx_cp=fx_cp,
            fy_cp=fy_cp,
            fz_cp=fz_cp,
            mz_cp=mz_cp,
            r_loaded=r_loaded,
            mech_trail=mech_trail,
            scrub_radius=scrub_radius,
            is_right=is_right,
        )

        is_ca = is_casadi(W) or is_casadi(scale)
        if is_ca:
            C_mat = ca.DM(C0)
            q = scale * ca.mtimes(C_mat, W)
            # Soft physical clamp on angular compliance; d_gamma = -d_phi_wc (wheel roll +X leans top -Y)
            d_gamma = -sclip(q[3], -0.05, 0.05, 1e-4)
            d_caster = sclip(q[4], -0.05, 0.05, 1e-4)
            d_delta = sclip(q[5], -0.08, 0.08, 1e-4)
            return {
                "dx_m": q[0],
                "dy_m": q[1],
                "dz_m": q[2],
                "d_gamma_rad": d_gamma,
                "d_caster_rad": d_caster,
                "d_delta_rad": d_delta,
                "q_vec": ca.vertcat(q[0], q[1], q[2], d_gamma, d_caster, d_delta),
            }

        q_np = float(scale) * (C0 @ np.asarray(W, dtype=np.float64))
        d_gamma = -float(sclip(q_np[3], -0.05, 0.05, 1e-4))
        d_caster = float(sclip(q_np[4], -0.05, 0.05, 1e-4))
        d_delta = float(sclip(q_np[5], -0.08, 0.08, 1e-4))
        return {
            "dx_m": float(q_np[0]),
            "dy_m": float(q_np[1]),
            "dz_m": float(q_np[2]),
            "d_gamma_rad": d_gamma,
            "d_caster_rad": d_caster,
            "d_delta_rad": d_delta,
            "q_vec": np.array([q_np[0], q_np[1], q_np[2], d_gamma, d_caster, d_delta], dtype=np.float64),
        }

    def solve_coupled_tire_compliance(
        self,
        tire_force_fn: Callable[[Any, Any, Any], Tuple[Any, Any, Any]],
        alpha_0: Any,
        gamma_kin: Any,
        delta_kin: Any,
        fz_n: Any,
        z_w: Any,
        is_front: bool,
        is_right: bool,
        r_loaded: Any = 0.20,
        mech_trail: Any = 0.018,
        scrub_radius: Any = 0.012,
        n_iters: int = 3,
    ) -> Dict[str, Any]:
        """
        3-iteration unrolled fixed-point solver coupling tire forces (Fx, Fy, Mz)
        and 6x6 structural compliance q_ek = C(z_w) @ W_wc(Fx, Fy, Fz, Mz).

        No algebraic loop, no branch termination -> exact CasADi AD gradients.

        Parameters
        ----------
        tire_force_fn : callable(alpha_eff, gamma_eff, delta_eff) -> (Fx, Fy, Mz)
            Returns tire forces & self-aligning torque at compliant pose.
        """
        d_delta = 0.0 * alpha_0
        d_gamma = 0.0 * alpha_0
        d_caster = 0.0 * alpha_0
        dx_m = 0.0 * alpha_0
        dy_m = 0.0 * alpha_0
        dz_m = 0.0 * alpha_0

        history_delta = []
        history_fy = []

        fx, fy, mz = tire_force_fn(alpha_0, gamma_kin, delta_kin)
        for _ in range(max(int(n_iters), 1)):
            q = self.eval_deflection(
                is_front=is_front,
                is_right=is_right,
                z_w=z_w,
                fx_cp=fx,
                fy_cp=fy,
                fz_cp=fz_n,
                mz_cp=mz,
                r_loaded=r_loaded,
                mech_trail=mech_trail,
                scrub_radius=scrub_radius,
            )
            d_delta = q["d_delta_rad"]
            d_gamma = q["d_gamma_rad"]
            d_caster = q["d_caster_rad"]
            dx_m = q["dx_m"]
            dy_m = q["dy_m"]
            dz_m = q["dz_m"]

            alpha_eff = alpha_0 + d_delta
            gamma_eff = gamma_kin + d_gamma
            delta_eff = delta_kin + d_delta
            fx, fy, mz = tire_force_fn(alpha_eff, gamma_eff, delta_eff)
            history_delta.append(d_delta)
            history_fy.append(fy)

        return {
            "fx_n": fx,
            "fy_n": fy,
            "mz_nm": mz,
            "alpha_eff_rad": alpha_0 + d_delta,
            "gamma_eff_rad": gamma_kin + d_gamma,
            "delta_eff_rad": delta_kin + d_delta,
            "d_delta_rad": d_delta,
            "d_gamma_rad": d_gamma,
            "d_caster_rad": d_caster,
            "dx_m": dx_m,
            "dy_m": dy_m,
            "dz_m": dz_m,
            "history_d_delta": history_delta,
            "history_fy": history_fy,
        }

    def estimate_contraction_audit(
        self,
        tire_force_fn: Callable[[float, float, float], Tuple[float, float, float]],
        alpha_0: float,
        gamma_kin: float,
        delta_kin: float,
        fz_n: float,
        z_w: float,
        is_front: bool,
        is_right: bool,
        r_loaded: float = 0.20,
        mech_trail: float = 0.018,
        scrub_radius: float = 0.012,
    ) -> Dict[str, float]:
        """
        Audit contraction factor rho and residual of the 3-iteration fixed-point map
        against a converged 20-iteration ground truth in NumPy.
        """
        sol_3 = self.solve_coupled_tire_compliance(
            tire_force_fn=tire_force_fn,
            alpha_0=alpha_0,
            gamma_kin=gamma_kin,
            delta_kin=delta_kin,
            fz_n=fz_n,
            z_w=z_w,
            is_front=is_front,
            is_right=is_right,
            r_loaded=r_loaded,
            mech_trail=mech_trail,
            scrub_radius=scrub_radius,
            n_iters=3,
        )
        sol_20 = self.solve_coupled_tire_compliance(
            tire_force_fn=tire_force_fn,
            alpha_0=alpha_0,
            gamma_kin=gamma_kin,
            delta_kin=delta_kin,
            fz_n=fz_n,
            z_w=z_w,
            is_front=is_front,
            is_right=is_right,
            r_loaded=r_loaded,
            mech_trail=mech_trail,
            scrub_radius=scrub_radius,
            n_iters=20,
        )
        h_d = [float(v) for v in sol_20["history_d_delta"]]
        s0 = abs(h_d[1] - h_d[0])
        s1 = abs(h_d[2] - h_d[1])
        rho_est = s1 / max(s0, 1e-12)
        res_rel_delta = abs(float(sol_3["d_delta_rad"]) - float(sol_20["d_delta_rad"])) / max(abs(float(sol_20["d_delta_rad"])), 1e-6)
        res_rel_fy = abs(float(sol_3["fy_n"]) - float(sol_20["fy_n"])) / max(abs(float(sol_20["fy_n"])), 1.0)
        return {
            "contraction_rho": float(rho_est),
            "residual_rel_delta": float(res_rel_delta),
            "residual_rel_fy": float(res_rel_fy),
            "d_delta_3it_deg": math.degrees(float(sol_3["d_delta_rad"])),
            "d_gamma_3it_deg": math.degrees(float(sol_3["d_gamma_rad"])),
            "d_delta_20it_deg": math.degrees(float(sol_20["d_delta_rad"])),
            "d_gamma_20it_deg": math.degrees(float(sol_20["d_gamma_rad"])),
        }

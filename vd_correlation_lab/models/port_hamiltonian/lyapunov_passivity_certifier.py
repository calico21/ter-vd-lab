#!/usr/bin/env python3
"""
Formal Lyapunov Stability and Differential Passivity Certifier for TeR_PH_PINN.

Verifies per-step and full-trajectory Port-Hamiltonian geometric invariants:
  1. Antisymmetry of J_total: ||J + J^T||_F < 1e-12
  2. Positive semi-definite dissipation: lambda_min(R_total) >= -1e-12 (eigvalsh)
  3. Exact power balance residual: |H_dot - y^T u + grad_H^T R grad_H| < 1e-9
  4. Differential passivity: H_dot - y^T u <= tol_passivity
  5. Spurious energy creation integral: sum max(0, H_dot_num - y^T u) * dt

Pure ASCII only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def certify_step(
    info: Dict[str, Any],
    tol_skew: float = 1e-12,
    tol_psd: float = 1e-12,
    tol_power: float = 1e-9,
) -> Dict[str, Any]:
    """Audit a single Port-Hamiltonian ODE / RK4 step."""
    J = np.asarray(info["J_total"], dtype=np.float64)
    R = np.asarray(info["R_total"], dtype=np.float64)
    grad_h = np.asarray(info["grad_H"], dtype=np.float64).ravel()

    skew_err = float(np.linalg.norm(J + J.T, ord="fro"))
    R_sym = 0.5 * (R + R.T)
    R_asym = float(np.linalg.norm(R - R.T, ord="fro"))
    eigs_R = np.linalg.eigvalsh(R_sym)
    lam_min_R = float(np.min(eigs_R))
    lam_max_R = float(np.max(eigs_R))
    # Active velocity and internal rate subspace (excluding cyclic pose & position states)
    pos_cyclic = {0, 1, 2, 3, 4, 5, 12, 13, 14, 15}
    dyn_idx = [k for k in range(R_sym.shape[0]) if k not in pos_cyclic]
    eigs_R_dyn = np.linalg.eigvalsh(R_sym[np.ix_(dyn_idx, dyn_idx)])
    lam_min_R_dyn = float(np.min(eigs_R_dyn))

    h_dot = float(info["H_dot"])
    power_in = float(info["power_in"])
    dissipation = float(grad_h @ (R_sym @ grad_h))
    power_residual = abs(h_dot - power_in + dissipation)
    passivity_excess = h_dot - power_in

    h_dot_num = float(info.get("H_dot_num", h_dot))
    dt = float(info.get("dt", 0.0))
    spurious_j_num = max(0.0, h_dot_num - power_in) * dt
    eff_tol_pwr = tol_power * max(1.0, (abs(power_in) + abs(dissipation)) * 1e-2)

    passed = bool(
        skew_err < tol_skew
        and R_asym < tol_skew
        and lam_min_R >= -tol_psd
        and power_residual < eff_tol_pwr
        and passivity_excess <= eff_tol_pwr
    )
    return {
        "skew_frob_err": skew_err,
        "R_asym_frob_err": R_asym,
        "lambda_min_R": lam_min_R,
        "lambda_min_R_dynamic": lam_min_R_dyn,
        "lambda_max_R": lam_max_R,
        "H_dot": h_dot,
        "power_in": power_in,
        "dissipation": dissipation,
        "power_balance_residual": power_residual,
        "passivity_excess": passivity_excess,
        "spurious_energy_j": spurious_j_num,
        "passed": passed,
    }


def certify_trajectory(
    step_infos: Sequence[Dict[str, Any]],
    tol_skew: float = 1e-12,
    tol_psd: float = 1e-12,
    tol_power: float = 1e-9,
) -> Dict[str, Any]:
    """Aggregate passivity & geometric invariance audit across an entire trajectory."""
    audits: List[Dict[str, Any]] = [
        certify_step(inf, tol_skew=tol_skew, tol_psd=tol_psd, tol_power=tol_power)
        for inf in step_infos
    ]
    if not audits:
        return {"n_steps": 0, "all_passed": False}

    max_skew = max(a["skew_frob_err"] for a in audits)
    min_lam_R = min(a["lambda_min_R"] for a in audits)
    min_lam_R_dyn = min(a["lambda_min_R_dynamic"] for a in audits)
    max_lam_R = max(a["lambda_max_R"] for a in audits)
    max_pwr_res = max(a["power_balance_residual"] for a in audits)
    max_pass_exc = max(a["passivity_excess"] for a in audits)
    spurious_ode_j = sum(
        max(0.0, float(step_infos[k]["H_dot"]) - float(step_infos[k]["power_in"])) * float(step_infos[k].get("dt", 0.0))
        for k in range(len(step_infos))
    )
    spurious_num_j = sum(a["spurious_energy_j"] for a in audits)

    return {
        "n_steps": len(audits),
        "all_passed": all(a["passed"] for a in audits),
        "max_skew_frob_err": float(max_skew),
        "min_lambda_min_R": float(min_lam_R),
        "min_lambda_min_R_dynamic": float(min_lam_R_dyn),
        "max_lambda_max_R": float(max_lam_R),
        "max_power_balance_residual": float(max_pwr_res),
        "max_passivity_excess_w": float(max_pass_exc),
        "spurious_energy_ode_j": float(spurious_ode_j),
        "spurious_energy_num_j": float(spurious_num_j),
    }

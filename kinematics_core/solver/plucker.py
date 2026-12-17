"""6x6 Plucker static equilibrium and rocker bearing reaction solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from kinematics_core.solver.geometry import normalize, rot_point_axis
from kinematics_core.solver.upright_6dof import CornerModel3D, UprightSolveState


@dataclass
class PluckerEquilibriumResult:
    """Internal link axial forces (+ tension / - compression), unit vectors, and rocker reactions."""

    axial_forces_n: Dict[str, float]
    unit_vectors: Dict[str, Tuple[float, float, float]]
    spring_force_n: float
    heave_force_n: float
    rocker_reaction_n: Tuple[float, float, float]
    rocker_moment_nm: Tuple[float, float, float]
    equilibrium_residual: float
    condition_number_kappa: float


def _plucker_col(
    u_hat: NDArray[np.float64],
    point_m: NDArray[np.float64],
    ref_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    return np.concatenate([u_hat, np.cross(point_m - ref_m, u_hat)])


def solve_plucker_equilibrium(
    model: CornerModel3D,
    state: UprightSolveState,
    force_cp_n: NDArray[np.float64],
    moment_cp_nm: NDArray[np.float64],
) -> PluckerEquilibriumResult:
    """Solve A @ f = -w_ext for 6 internal links + rocker spring force & bearing reaction."""
    if not state.converged:
        raise ValueError("Cannot solve Plucker equilibrium on an unconverged pose.")
    if state.pr_wb is None or state.pr_rck is None:
        raise ValueError(f"Pushrod/rocker hardpoints are not defined for {model.corner.value}.")

    ref = state.contact_patch
    w_ext = np.concatenate([force_cp_n, moment_cp_nm]).astype(np.float64)

    # Unit vectors FROM chassis/rocker TO upright/wishbone (positive f = compression)
    u_lca_f = normalize(state.lbj - model.lca_front)
    u_lca_r = normalize(state.lbj - model.lca_rear)
    u_uca_f = normalize(state.ubj - model.uca_front)
    u_uca_r = normalize(state.ubj - model.uca_rear)
    u_tie = normalize(state.tie_outer - state.tie_inner_shifted)
    u_pr = normalize(state.pr_wb - state.pr_rck)

    cols = [
        _plucker_col(u_lca_f, state.lbj, ref),
        _plucker_col(u_lca_r, state.lbj, ref),
        _plucker_col(u_uca_f, state.ubj, ref),
        _plucker_col(u_uca_r, state.ubj, ref),
        _plucker_col(u_tie, state.tie_outer, ref),
    ]

    if model.pushrod_attachment == "lower_wishbone":
        lever_bj = np.cross(model.u_lca, state.lbj - model.lca_front)
        denom = float(np.linalg.norm(lever_bj))
        n_perp = lever_bj / max(denom, 1e-15)
        m_pr = float(np.dot(model.u_lca, np.cross(state.pr_wb - model.lca_front, u_pr)))
        gamma = m_pr / max(denom, 1e-15)
        cols.append(gamma * _plucker_col(n_perp, state.lbj, ref))
    elif model.pushrod_attachment == "upper_wishbone":
        lever_bj = np.cross(model.u_uca, state.ubj - model.uca_front)
        denom = float(np.linalg.norm(lever_bj))
        n_perp = lever_bj / max(denom, 1e-15)
        m_pr = float(np.dot(model.u_uca, np.cross(state.pr_wb - model.uca_front, u_pr)))
        gamma = m_pr / max(denom, 1e-15)
        cols.append(gamma * _plucker_col(n_perp, state.ubj, ref))
    else:
        cols.append(_plucker_col(u_pr, state.pr_wb, ref))

    A = np.column_stack(cols)
    svals = np.linalg.svd(A, compute_uv=False)
    kappa_a = float(svals[0] / max(svals[-1], 1e-15))
    f = np.linalg.solve(A, -w_ext)
    residual = float(np.linalg.norm(A @ f + w_ext))

    f_pr = float(f[5])
    # Rocker equilibrium: pushrod exerts -f_pr * u_pr at pr_rck
    f_pr_on_rck = -f_pr * u_pr
    spring_force = 0.0
    r_reaction = -f_pr_on_rck.copy()
    m_reaction = np.zeros(3, dtype=np.float64)

    if (
        model.rck_piv is not None
        and model.u_rck is not None
        and state.rocker_angle_rad is not None
    ):
        tau_pr = float(np.dot(model.u_rck, np.cross(state.pr_rck - model.rck_piv, f_pr_on_rck)))
        m_pr_rck = np.cross(state.pr_rck - model.rck_piv, f_pr_on_rck)

        if model.dm_rck_0 is not None and model.dm_chas is not None:
            dm_rck = rot_point_axis(
                model.dm_rck_0, model.rck_piv, model.u_rck, state.rocker_angle_rad
            )
            u_dm = normalize(dm_rck - model.dm_chas)
            tau_dm_unit = float(np.dot(model.u_rck, np.cross(dm_rck - model.rck_piv, u_dm)))
            if abs(tau_dm_unit) > 1e-12:
                spring_force = -tau_pr / tau_dm_unit
            f_dm_on_rck = spring_force * u_dm
            r_reaction = -(f_pr_on_rck + f_dm_on_rck)
            m_dm_rck = np.cross(dm_rck - model.rck_piv, f_dm_on_rck)
            m_reaction = -(m_pr_rck + m_dm_rck)
        else:
            m_reaction = -m_pr_rck

        heave_force = 0.0
        if model.heave_rck_0 is not None and model.heave_chas is not None:
            hv_rck = rot_point_axis(
                model.heave_rck_0, model.rck_piv, model.u_rck, state.rocker_angle_rad
            )
            u_hv = normalize(hv_rck - model.heave_chas)
            tau_hv_unit = float(np.dot(model.u_rck, np.cross(hv_rck - model.rck_piv, u_hv)))
            if abs(tau_hv_unit) > 1e-12:
                heave_force = -tau_pr / tau_hv_unit
    else:
        heave_force = 0.0

    # Sign convention: + tension, - compression (f_comp > 0 -> f_signed = -f_comp)
    def _v3(v: NDArray[np.float64]) -> Tuple[float, float, float]:
        return (float(v[0]), float(v[1]), float(v[2]))

    return PluckerEquilibriumResult(
        axial_forces_n={
            "lca_front": -float(f[0]),
            "lca_rear": -float(f[1]),
            "uca_front": -float(f[2]),
            "uca_rear": -float(f[3]),
            "tie_rod": -float(f[4]),
            "pushrod": -f_pr,
        },
        unit_vectors={
            "lca_front": _v3(-u_lca_f),
            "lca_rear": _v3(-u_lca_r),
            "uca_front": _v3(-u_uca_f),
            "uca_rear": _v3(-u_uca_r),
            "tie_rod": _v3(-u_tie),
            "pushrod": _v3(-u_pr),
        },
        spring_force_n=spring_force,
        heave_force_n=heave_force,
        rocker_reaction_n=(float(r_reaction[0]), float(r_reaction[1]), float(r_reaction[2])),
        rocker_moment_nm=(float(m_reaction[0]), float(m_reaction[1]), float(m_reaction[2])),
        equilibrium_residual=residual,
        condition_number_kappa=kappa_a,
    )

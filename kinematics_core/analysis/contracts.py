"""Typed contracts and execution for Kinematic KPIs, IFT Sensitivity, and Monte Carlo."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.hardpoints import Hardpoint3D
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.solver.upright_6dof import (
    build_corner_model,
    solve_upright_6dof,
)
from kinematics_core.analysis.kpis import compute_axle_roll_center, compute_corner_kpis


class KinematicKPIs(BaseModel):
    """Standard suspension kinematic KPIs in SI units (m, rad, dimensionless)."""

    model_config = ConfigDict(extra="forbid")

    camber_rad: float
    camber_gain_rad_per_m: float
    toe_rad: float
    bump_steer_rad_per_m: float
    ackermann_pct: float
    kpi_rad: float
    caster_rad: float
    scrub_radius_m: float
    mechanical_trail_m: float
    roll_center_height_m: float
    roll_center_lateral_migration_m: float
    svsa_length_m: float
    anti_dive_pct: float
    anti_lift_pct: float
    anti_squat_pct: float
    motion_ratio_spring: float
    motion_ratio_heave: float
    motion_ratio_arb: float
    lltd_geometric: float
    lltd_elastic: float


class SensitivityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    target_kpi: str = "bump_steer_rad_per_m"
    axle: str = "front"
    perturbation_m: float = Field(default=1e-5, gt=0.0, le=1e-2)


class SensitivityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    target_kpi: str
    jacobian_by_hardpoint: Dict[str, List[float]]
    ranked_hardpoints: List[str] = Field(default_factory=list)


class MonteCarloRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    num_samples: int = Field(default=500, ge=10, le=10000)
    sigma_hardpoint_m: float = Field(default=0.0005, gt=0.0, le=0.01)
    axle: str = "front"
    seed: int = 42


class MonteCarloResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    num_samples: int
    convergence_rate: float
    kpi_mean: Dict[str, float]
    kpi_std: Dict[str, float]
    kpi_p05: Dict[str, float]
    kpi_p50: Dict[str, float]
    kpi_p95: Dict[str, float]


_SENSITIVITY_HARDPOINTS = (
    "lca_front",
    "lca_rear",
    "lbj",
    "uca_front",
    "uca_rear",
    "ubj",
    "tie_inner",
    "tie_outer",
)


def _eval_kpi_for_bundle(bundle: VehicleSSOTBundle, axle: str, target_kpi: str) -> float:
    c_l = CornerOrder.FL if axle == "front" else CornerOrder.RL
    c_r = CornerOrder.FR if axle == "front" else CornerOrder.RR
    m_l = build_corner_model(bundle.hardpoints_3d, c_l)
    st_l = solve_upright_6dof(m_l, 0.0, 0.0)
    k_l = compute_corner_kpis(bundle, m_l, st_l, 0.0, 0.0)
    if target_kpi == "roll_center_height_m":
        m_r = build_corner_model(bundle.hardpoints_3d, c_r)
        st_r = solve_upright_6dof(m_r, 0.0, 0.0)
        k_r = compute_corner_kpis(bundle, m_r, st_r, 0.0, 0.0)
        _, z_rc = compute_axle_roll_center(k_l, k_r)
        return z_rc
    if target_kpi not in k_l:
        raise ValueError(f"Unknown target_kpi '{target_kpi}'. Available: {sorted(k_l.keys())}")
    return float(k_l[target_kpi])


def run_sensitivity(bundle: VehicleSSOTBundle, request: SensitivityRequest) -> SensitivityResult:
    """Compute central-difference/IFT Jacobian d(KPI)/d(p_k,xyz) and rank hardpoints."""
    axle_attr = "front_left" if request.axle == "front" else "rear_left"
    axle_obj = getattr(bundle.hardpoints_3d, axle_attr)
    if not axle_obj.defined:
        raise ValueError(f"Hardpoints for {request.axle} axle are not defined.")

    h = request.perturbation_m
    jac: Dict[str, List[float]] = {}
    norms: Dict[str, float] = {}

    for hp_name in _SENSITIVITY_HARDPOINTS:
        hp: Optional[Hardpoint3D] = getattr(axle_obj, hp_name, None)
        if hp is None or not hp.defined or hp.coords_m is None:
            continue
        base = list(hp.coords_m)
        grad: List[float] = []
        for axis in range(3):
            b_plus = bundle.model_copy(deep=True)
            b_minus = bundle.model_copy(deep=True)
            ax_p = getattr(b_plus.hardpoints_3d, axle_attr)
            ax_m = getattr(b_minus.hardpoints_3d, axle_attr)
            c_p = list(base)
            c_m = list(base)
            c_p[axis] += h
            c_m[axis] -= h
            getattr(ax_p, hp_name).coords_m = tuple(c_p)  # type: ignore[assignment]
            getattr(ax_m, hp_name).coords_m = tuple(c_m)  # type: ignore[assignment]
            val_p = _eval_kpi_for_bundle(b_plus, request.axle, request.target_kpi)
            val_m = _eval_kpi_for_bundle(b_minus, request.axle, request.target_kpi)
            grad.append((val_p - val_m) / (2.0 * h))
        jac[hp_name] = grad
        norms[hp_name] = float(np.linalg.norm(grad))

    ranked = sorted(norms.keys(), key=lambda k: norms[k], reverse=True)
    return SensitivityResult(
        vehicle_id=bundle.manifest.vehicle_id,
        target_kpi=request.target_kpi,
        jacobian_by_hardpoint=jac,
        ranked_hardpoints=ranked,
    )


def run_montecarlo(bundle: VehicleSSOTBundle, request: MonteCarloRequest) -> MonteCarloResult:
    """Run reproducible Gaussian tolerance Monte Carlo on 3D hardpoints."""
    axle_attr = "front_left" if request.axle == "front" else "rear_left"
    axle_obj = getattr(bundle.hardpoints_3d, axle_attr)
    if not axle_obj.defined:
        raise ValueError(f"Hardpoints for {request.axle} axle are not defined.")

    rng = np.random.default_rng(request.seed)
    c_l = CornerOrder.FL if request.axle == "front" else CornerOrder.RL
    c_r = CornerOrder.FR if request.axle == "front" else CornerOrder.RR

    tracked = [
        "camber_rad",
        "camber_gain_rad_per_m",
        "toe_rad",
        "bump_steer_rad_per_m",
        "kpi_rad",
        "caster_rad",
        "scrub_radius_m",
        "mechanical_trail_m",
        "mr_spring",
        "roll_center_height_m",
    ]
    samples: Dict[str, List[float]] = {k: [] for k in tracked}
    converged_count = 0

    hp_names = [
        n for n in _SENSITIVITY_HARDPOINTS
        if getattr(axle_obj, n, None) is not None and getattr(axle_obj, n).defined
    ]

    for _ in range(request.num_samples):
        b_pert = bundle.model_copy(deep=True)
        ax_pert = getattr(b_pert.hardpoints_3d, axle_attr)
        deltas = rng.normal(0.0, request.sigma_hardpoint_m, size=(len(hp_names), 3))
        for idx, hp_name in enumerate(hp_names):
            hp = getattr(ax_pert, hp_name)
            c0 = hp.coords_m
            hp.coords_m = (
                float(c0[0] + deltas[idx, 0]),
                float(c0[1] + deltas[idx, 1]),
                float(c0[2] + deltas[idx, 2]),
            )

        m_l = build_corner_model(b_pert.hardpoints_3d, c_l)
        m_r = build_corner_model(b_pert.hardpoints_3d, c_r)
        st_l = solve_upright_6dof(m_l, 0.0, 0.0)
        st_r = solve_upright_6dof(m_r, 0.0, 0.0)
        if not (st_l.converged and st_r.converged):
            continue
        converged_count += 1
        k_l = compute_corner_kpis(b_pert, m_l, st_l, 0.0, 0.0)
        k_r = compute_corner_kpis(b_pert, m_r, st_r, 0.0, 0.0)
        _, z_rc = compute_axle_roll_center(k_l, k_r)
        k_l["roll_center_height_m"] = z_rc
        for k in tracked:
            samples[k].append(float(k_l[k]))

    if converged_count == 0:
        raise ValueError("All Monte Carlo samples failed to converge.")

    mean_d: Dict[str, float] = {}
    std_d: Dict[str, float] = {}
    p05_d: Dict[str, float] = {}
    p50_d: Dict[str, float] = {}
    p95_d: Dict[str, float] = {}
    for k in tracked:
        arr = np.asarray(samples[k], dtype=np.float64)
        mean_d[k] = float(np.mean(arr))
        std_d[k] = float(np.std(arr))
        p05_d[k] = float(np.percentile(arr, 5))
        p50_d[k] = float(np.percentile(arr, 50))
        p95_d[k] = float(np.percentile(arr, 95))

    return MonteCarloResult(
        vehicle_id=bundle.manifest.vehicle_id,
        num_samples=request.num_samples,
        convergence_rate=converged_count / float(request.num_samples),
        kpi_mean=mean_d,
        kpi_std=std_d,
        kpi_p05=p05_d,
        kpi_p50=p50_d,
        kpi_p95=p95_d,
    )

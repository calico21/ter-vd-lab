"""C2 B-Spline and CasADi/Godot Lookup Table Export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.interpolate import RectBivariateSpline

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.solver.contracts import (
    _static_angles_for_corner,
    extract_camber_toe_rad,
)
from kinematics_core.solver.upright_6dof import (
    build_corner_model,
    solve_upright_6dof,
)


class BSplineExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    degree: int = Field(default=3, ge=3, le=5)
    z_min_m: float = -0.04
    z_max_m: float = 0.04
    d_rack_max_m: float = 0.035
    grid_heave_points: int = Field(default=25, ge=5)
    grid_steer_points: int = Field(default=15, ge=5)


class BSplineExportContract(BaseModel):
    """C2 B-Spline representation compatible with CasADi `bspline` and Godot LUTs."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    degree: int
    knots_heave_m: List[float]
    knots_steer_rad: List[float]
    coefficients: Dict[str, List[float]]
    max_fit_error: Dict[str, float]


def export_bspline_tables(
    bundle: VehicleSSOTBundle,
    request: BSplineExportRequest,
    *,
    output_npz_path: Optional[Path] = None,
) -> BSplineExportContract:
    """Generate C2 B-spline tables for CasADi OCP and Godot runtime."""
    z_grid = np.linspace(request.z_min_m, request.z_max_m, request.grid_heave_points)
    d_grid = np.linspace(-request.d_rack_max_m, request.d_rack_max_m, request.grid_steer_points)

    m_fl = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    m_rl = build_corner_model(bundle.hardpoints_3d, CornerOrder.RL)
    c0_f, t0_f = _static_angles_for_corner(bundle, True)
    c0_r, t0_r = _static_angles_for_corner(bundle, False)

    camber_f = np.zeros((len(z_grid), len(d_grid)), dtype=np.float64)
    toe_f = np.zeros((len(z_grid), len(d_grid)), dtype=np.float64)
    for i, zw in enumerate(z_grid):
        for j, dr in enumerate(d_grid):
            st = solve_upright_6dof(m_fl, float(zw), float(dr))
            c_rad, t_rad = extract_camber_toe_rad(st.R_u, c0_f, t0_f, is_right=False)
            camber_f[i, j] = c_rad
            toe_f[i, j] = t_rad

    camber_r = np.zeros(len(z_grid), dtype=np.float64)
    toe_r = np.zeros(len(z_grid), dtype=np.float64)
    for i, zw in enumerate(z_grid):
        st = solve_upright_6dof(m_rl, float(zw), 0.0)
        c_rad, t_rad = extract_camber_toe_rad(st.R_u, c0_r, t0_r, is_right=False)
        camber_r[i] = c_rad
        toe_r[i] = t_rad

    k = request.degree
    sp_cf = RectBivariateSpline(z_grid, d_grid, camber_f, kx=k, ky=k)
    sp_tf = RectBivariateSpline(z_grid, d_grid, toe_f, kx=k, ky=k)

    err_cf = float(np.max(np.abs(sp_cf(z_grid, d_grid) - camber_f)))
    err_tf = float(np.max(np.abs(sp_tf(z_grid, d_grid) - toe_f)))

    if output_npz_path is not None:
        output_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_npz_path,
            zw_grid=z_grid,
            drack_grid=d_grid,
            camber_f_rad=camber_f,
            toe_f_rad=toe_f,
            camber_r_rad=camber_r,
            toe_r_rad=toe_r,
        )

    tx, ty = sp_cf.get_knots()
    return BSplineExportContract(
        vehicle_id=bundle.manifest.vehicle_id,
        degree=k,
        knots_heave_m=[float(v) for v in tx],
        knots_steer_rad=[float(v) for v in ty],
        coefficients={
            "camber_f_rad": [float(v) for v in sp_cf.get_coeffs()],
            "toe_f_rad": [float(v) for v in sp_tf.get_coeffs()],
        },
        max_fit_error={
            "camber_f_rad": err_cf,
            "toe_f_rad": err_tf,
        },
    )

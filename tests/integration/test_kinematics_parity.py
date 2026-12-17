"""Parity tests comparing `kinematics_core` against `ter26_double_wishbone_3d.py`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kinematics_core.analysis.kpis import compute_axle_roll_center, compute_corner_kpis
from kinematics_core.export.contracts import BSplineExportRequest, export_bspline_tables
from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.solver import (
    build_corner_model,
    extract_camber_toe_rad,
    solve_upright_6dof,
)
from vd_correlation_lab.models.kinematics.ter26_double_wishbone_3d import TeR26Kinematics3D

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_ter26_heave_sweep_parity_against_ter26_double_wishbone_3d() -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    ref = TeR26Kinematics3D()

    m_fl = build_corner_model(bundle.hardpoints_3d, CornerOrder.FL)
    m_fr = build_corner_model(bundle.hardpoints_3d, CornerOrder.FR)
    m_rl = build_corner_model(bundle.hardpoints_3d, CornerOrder.RL)

    zw_grid = np.linspace(-0.03, 0.03, 13)
    camber_errs_deg = []
    toe_errs_deg = []
    mr_errs = []

    for zw in zw_grid:
        st_fl = solve_upright_6dof(m_fl, float(zw), 0.0)
        st_fr = solve_upright_6dof(m_fr, float(zw), 0.0)
        assert st_fl.converged and st_fr.converged
        c_fl, t_fl = extract_camber_toe_rad(
            st_fl.R_u, math.radians(-0.5), 0.0, is_right=False
        )
        k_fl = compute_corner_kpis(bundle, m_fl, st_fl, float(zw), 0.0)

        ref_fl = ref.fl.solve_pose_with_derivatives(float(zw), 0.0)
        camber_errs_deg.append(abs(math.degrees(c_fl) - ref_fl["camber_deg"]))
        toe_errs_deg.append(abs(math.degrees(t_fl) - ref_fl["toe_deg"]))
        mr_errs.append(abs(abs(k_fl["mr_spring"]) - abs(ref_fl["mr_spring"])))

        st_rl = solve_upright_6dof(m_rl, float(zw), 0.0)
        assert st_rl.converged
        c_rl, t_rl = extract_camber_toe_rad(
            st_rl.R_u, math.radians(-1.0), 0.0, is_right=False
        )
        ref_rl = ref.rl.solve_pose_with_derivatives(float(zw), 0.0)
        camber_errs_deg.append(abs(math.degrees(c_rl) - ref_rl["camber_deg"]))
        toe_errs_deg.append(abs(math.degrees(t_rl) - ref_rl["toe_deg"]))

    assert max(camber_errs_deg) < 0.05, f"Max camber parity diff: {max(camber_errs_deg):.5f} deg"
    assert max(toe_errs_deg) < 0.05, f"Max toe parity diff: {max(toe_errs_deg):.5f} deg"
    assert max(mr_errs) < 0.02, f"Max MR parity diff: {max(mr_errs):.6f}"

    st_fl0 = solve_upright_6dof(m_fl, 0.0, 0.0)
    st_fr0 = solve_upright_6dof(m_fr, 0.0, 0.0)
    k_fl0 = compute_corner_kpis(bundle, m_fl, st_fl0, 0.0, 0.0)
    k_fr0 = compute_corner_kpis(bundle, m_fr, st_fr0, 0.0, 0.0)
    _, h_rc_f0 = compute_axle_roll_center(k_fl0, k_fr0)
    assert 0.0 < h_rc_f0 < 0.15
    assert k_fl0["caster_rad"] > 0.0
    assert k_fl0["kpi_rad"] > 0.0


def test_bspline_export_contract_to_tmp(tmp_path: Path) -> None:
    bundle = load_vehicle_ssot(VEHICLES_DIR / "ter26_rwd")
    npz_out = tmp_path / "ter26_kinematics_lut.npz"
    res = export_bspline_tables(
        bundle,
        BSplineExportRequest(vehicle_id="ter26_rwd", grid_heave_points=9, grid_steer_points=7),
        output_npz_path=npz_out,
    )
    assert npz_out.is_file()
    assert res.max_fit_error["camber_f_rad"] < 1e-6
    assert res.max_fit_error["toe_f_rad"] < 1e-6

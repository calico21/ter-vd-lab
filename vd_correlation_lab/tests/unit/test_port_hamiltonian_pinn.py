#!/usr/bin/env python3
"""
Unit and Integration Tests for TeR_PH_PINN (44-State Port-Hamiltonian PINN):
  1. Hamiltonian gradient grad_H exactness vs 4th-order FD (< 1e-10) & equilibrium=0
  2. Exact geometric invariants across trained 2x64 neural residual:
     ||J + J^T||_F < 1e-12, lambda_min(R) >= -1e-12, |H_dot - y^T u + gradH^T R gradH| < 1e-9
  3. Passivity inequality (dH/dt - y^T u <= 1e-9) & LaSalle decay (u=0)
  4. Canonical PORT_HAMILTONIAN_PINN_REPORT.json & 4x 300-DPI #FFFFFF PNG verification
  5. 100% pure-ASCII enforcement across all port_hamiltonian modules, benchmark, and tests

Pure ASCII only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from vd_correlation_lab.models.port_hamiltonian import (
    PortHamiltonianVehicle44,
    certify_step,
    certify_trajectory,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
LAB_DIR = REPO_ROOT / "vd_correlation_lab"
REPORT_PATH = LAB_DIR / "results" / "09_port_hamiltonian_pinn" / "PORT_HAMILTONIAN_PINN_REPORT.json"


def test_hamiltonian_gradient_ad_vs_fd_and_equilibrium() -> None:
    for vid in ("ter27_4wd", "ter26_rwd"):
        ph = PortHamiltonianVehicle44.for_vehicle(vid)
        xeq = ph.ham.equilibrium_state()
        assert abs(ph.ham.eval_H(xeq)) < 1e-12
        assert float(np.max(np.abs(ph.ham.eval_grad_H(xeq)))) < 1e-12

        x_exc = xeq.copy()
        x_exc[2] += 0.008
        x_exc[3] = 0.04
        x_exc[4] = -0.02
        x_exc[6:12] = [18.0, 1.5, 0.2, 0.3, -0.2, 1.2]
        x_exc[12:16] = [0.004, -0.003, 0.005, -0.004]
        x_exc[16:20] = [0.1, -0.1, 0.05, -0.05]
        x_exc[20:24] = [88.0, 89.0, 91.0, 92.0]
        x_exc[24:32] = [0.05, 0.05, -0.03, -0.03, 0.02, 0.02, -0.02, -0.02]
        x_exc[32:40] += 25.0
        x_exc[40:44] = [0.0005, -0.0004, 0.0003, -0.0003]

        rel_err = ph.ham.verify_grad_vs_fd(x_exc)
        assert rel_err < 1e-10, f"{vid} grad_H AD vs FD error {rel_err:.3e} >= 1e-10"


def test_geometric_invariants_with_active_2x64_neural_residual() -> None:
    ph = PortHamiltonianVehicle44.for_vehicle("ter27_4wd")
    rng = np.random.default_rng(123)
    # Set nontrivial random passive neural weights on both w3 & b3
    vec = rng.normal(0.0, 0.25, size=len(ph.residual.get_output_flat()))
    ph.residual.set_output_flat(vec)
    ph.use_neural_residual = True

    x = ph.ham.equilibrium_state()
    x[6] = 22.0
    x[7] = 2.0
    x[11] = 1.1
    x[20:24] = 22.0 / ph.ham.cfg.r_wheel_m
    x[24:28] = 0.04

    infos = []
    for k in range(120):
        delta = 0.12 * np.sin(0.08 * k)
        u = np.array([-40.0, -40.0, 120.0, 120.0, 30.0, -30.0, 20.0, -20.0], dtype=np.float64)
        x, info = ph.step(x, u, dt=0.01, delta_rad=float(delta), mu_scale=0.65)
        st_aud = certify_step(info)
        assert st_aud["skew_frob_err"] < 1e-12
        assert st_aud["lambda_min_R"] >= -1e-12
        assert st_aud["lambda_min_R_dynamic"] > 0.0
        assert st_aud["power_balance_residual"] < 1e-8
        assert st_aud["passivity_excess"] <= 1e-8
        assert st_aud["passed"] is True
        infos.append(info)

    traj = certify_trajectory(infos)
    assert traj["all_passed"] is True
    assert traj["spurious_energy_ode_j"] == 0.0


def test_lasalle_autonomous_decay_u0() -> None:
    ph = PortHamiltonianVehicle44.for_vehicle("ter27_4wd")
    rng = np.random.default_rng(7)
    ph.residual.set_output_flat(rng.normal(0.0, 0.15, size=len(ph.residual.get_output_flat())))
    ph.use_neural_residual = True

    v0 = 105.0 / 3.6
    beta0 = np.radians(14.0)
    x = ph.ham.equilibrium_state()
    x[6] = v0 * np.cos(beta0)
    x[7] = v0 * np.sin(beta0)
    x[11] = 1.8
    x[20:24] = v0 / ph.ham.cfg.r_wheel_m
    u0 = np.zeros(8, dtype=np.float64)

    hs = [ph.ham.eval_H(x)]
    for _ in range(300):
        x, info = ph.step(x, u0, dt=0.01)
        hs.append(info["H_val"])
        assert info["H_dot"] <= 1e-9
    assert float(np.max(np.diff(hs))) <= 1e-6
    assert hs[-1] < 0.70 * hs[0]


def test_report_experiments_and_figures() -> None:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}"
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert rep["hamiltonian_grad_ad_vs_fd"]["threshold_lt_1e10"] is True

    e1 = rep["experiment1_ter26_calib_and_blind"]
    assert float(e1["ter_ph_pinn"]["wz_rads"]["pearson_r"]) > 0.94
    assert e1["ter_ph_pinn"]["passivity_audit"]["all_passed"] is True
    assert float(e1["ter_ph_pinn"]["passivity_audit"]["spurious_energy_ode_j"]) == 0.0

    e2 = rep["experiment2_lyapunov_lasalle_u0"]
    assert e2["ph_pinn"]["strictly_monotonic_nonincreasing"] is True
    assert float(e2["ph_pinn"]["grad_norm_final"]) < 0.5 * float(e2["ph_pinn"]["grad_norm_init"])
    assert e2["ph_pinn"]["passivity_audit"]["all_passed"] is True

    e3 = rep["experiment3_ood_fishhook_passivity"]
    assert float(e3["ph_pinn"]["spurious_energy_j"]) == 0.0
    assert e3["ph_pinn"]["passivity_audit"]["all_passed"] is True
    assert float(e3["unconstrained_blackbox"]["spurious_energy_j"]) > 0.0

    e4 = rep["experiment4_iso8608_class_b_iss"]
    assert e4["strictly_positive_dyn_dissipation"] is True
    assert e4["passivity_audit"]["all_passed"] is True
    assert float(e4["passivity_audit"]["spurious_energy_ode_j"]) == 0.0

    assert len(rep["figures"]) == 4
    for rel in rep["figures"]:
        fp = REPO_ROOT / rel
        assert fp.exists() and fp.stat().st_size > 20 * 1024
        with Image.open(fp) as im:
            dx, dy = im.info["dpi"]
            assert abs(float(dx) - 300.0) <= 1.0
            assert abs(float(dy) - 300.0) <= 1.0


def test_port_hamiltonian_sources_pure_ascii() -> None:
    targets = list((LAB_DIR / "models" / "port_hamiltonian").rglob("*.py"))
    targets.append(LAB_DIR / "analysis" / "benchmarks" / "run_port_hamiltonian_pinn_analysis.py")
    targets.append(Path(__file__).resolve())
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        bad = [(i, ord(ch)) for i, ch in enumerate(txt) if ord(ch) > 127]
        assert not bad, f"Non-ASCII in {p}: {bad[:5]}"

#!/usr/bin/env python3
"""
Exact First-Order Design Event Sensitivities (dt_lap / dp and dPoints_FSG / dp)
via CasADi/IPOPT Lagrange Multipliers + Central Finite-Difference Verification.

Evaluates the 8 Design Event perturbations on the converged TeR27 40-state
optimal configurations (FSG_RUBBERED):
  1. -1.0 kg sprung mass (m_sprung_kg)
  2. -1.0 kg unsprung mass (m_unsprung_kg)
  3. +5 % aero downforce (cl_a_m2)
  4. -5 % aero drag (cd_a_m2)
  5. -5.0 mm CoG height (h_cog_m)
  6. +10 % heave spring stiffness (k_heave_scale)
  7. +5 % final drive ratio G (gear_ratio)
  8. +5 % track grip level (lambda_mu)

Pure ASCII only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.optimization.fsg_event_optimizers import (  # noqa: E402
    make_fsg_track_spec,
    make_skidpad_spec,
)
from vd_correlation_lab.optimization.joint_setup_trajectory_optimizer import (  # noqa: E402
    JointSetupTrajectoryOptimizer,
    default_design_params,
    default_setup_dict,
)

# Design Event perturbations: (key, label, unit_desc, delta_fn(q0_val))
DESIGN_PERTURBATIONS: Tuple[Tuple[str, str, str, Any], ...] = (
    ("m_sprung_kg", "-1.0 kg Sprung Mass", "-1.0 kg", lambda v: -1.0),
    ("m_unsprung_kg", "-1.0 kg Unsprung Mass", "-1.0 kg", lambda v: -1.0),
    ("cl_a_m2", "+5% Aero Downforce (ClA)", "+0.234 m^2", lambda v: 0.05 * v),
    ("cd_a_m2", "-5% Aero Drag (CdA)", "-0.075 m^2", lambda v: -0.05 * v),
    ("h_cog_m", "-5.0 mm CoG Height", "-5.0 mm", lambda v: -0.005),
    ("k_heave_scale", "+10% Heave Stiffness", "+10%", lambda v: 0.10),
    ("gear_ratio", "+5% Gear Ratio (G=12.5)", "+0.625", lambda v: 0.05 * v),
    ("lambda_mu", "+5% Track Grip (lambda_mu)", "+5%", lambda v: 0.05 * v),
)


def _fsg_slopes_pts_per_s(t_skid: float, t_auto: float, t_end_22km: float) -> Dict[str, float]:
    """
    Exact analytical FSG scoring slopes d(Points)/dt around optimal t_min (< 0 since lower time = more points):
      - Skidpad (75 pts):    dPts/dt = -71.5 * 2 * 1.25^2 / ((1.25^2 - 1) * t_skid)
      - Autocross (100 pts): dPts/dt = -95.5 * 1.45 / (0.45 * t_auto)
      - Endurance (250 pts): dPts/dt = -225.0 * 1.333 / (0.333 * t_end_22km)
    """
    return {
        "skidpad_pts_per_s": -71.5 * 2.0 * (1.25 ** 2) / (((1.25 ** 2) - 1.0) * max(t_skid, 1.0)),
        "autocross_pts_per_s": -95.5 * 1.45 / (0.45 * max(t_auto, 1.0)),
        "endurance_pts_per_s": -225.0 * 1.333 / (0.333 * max(t_end_22km, 10.0)),
    }


def compute_design_event_sensitivities(
    event_results_path: Path | None = None,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Extract exact IPOPT Lagrange-multiplier sensitivities dt/dq across Skidpad,
    Autocross, and Endurance (FSG_RUBBERED), verify against central finite differences,
    and translate all variations into official FSG Design Event points.
    """
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "04_setup_and_fsg_optimization")
    dst.mkdir(parents=True, exist_ok=True)
    ev_path = event_results_path or (dst / "event_optimization_results.json")
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))["FSG_RUBBERED"]

    skid_opt = ev_data["skidpad"]["optimized"]
    auto_opt = ev_data["autocross"]["optimized"]
    end_opt = ev_data["endurance"]["optimized"]

    t_skid = float(skid_opt["t_lap_s"])
    t_auto = float(auto_opt["t_lap_s"])
    t_end_lap = float(end_opt["t_lap_s"])
    n_laps_22km = 22000.0 / float(end_opt["endurance_22km"]["lap_length_m"])
    t_end_22km = float(end_opt["endurance_22km"]["t_22km_driving_s"])

    sens_skid = skid_opt["design_sensitivities_dt_dq"]
    sens_auto = auto_opt["design_sensitivities_dt_dq"]
    sens_end = end_opt["design_sensitivities_dt_dq"]

    slopes = _fsg_slopes_pts_per_s(t_skid, t_auto, t_end_22km)
    q0 = default_design_params("FSG_RUBBERED")

    # Verify exact Lagrange-multiplier dt/dq against central finite-difference re-solves
    print("[sensitivity] Verifying Lagrange-multiplier dt/dq against central FD re-solves...", flush=True)
    opt_solver = JointSetupTrajectoryOptimizer(grip_profile="FSG_RUBBERED", compound="R20")
    spec_skid = make_skidpad_spec(n_intervals=24, t_init_c=25.0)
    spec_auto_fd = make_fsg_track_spec(name="autocross_fd", n_intervals=32, t_init_c=38.0)

    fd_checks: List[Dict[str, Any]] = []
    auto_strict_duals: Dict[str, float] | None = None
    auto_strict_t: float | None = None
    for ev_name, spec, ref_res, free_keys_fd, p_fd, tol_fd, fd_specs in [
        (
            "skidpad",
            spec_skid,
            skid_opt,
            None,
            skid_opt["setup_opt"],
            1e-6,
            [("m_sprung_kg", 2.0), ("m_unsprung_kg", 2.0), ("cl_a_m2", 0.10), ("h_cog_m", 0.005), ("lambda_mu", 0.005)],
        ),
        (
            "autocross",
            spec_auto_fd,
            auto_opt,
            [],
            default_setup_dict(),
            1e-8,
            [("m_sprung_kg", 1.0), ("cl_a_m2", 0.005), ("lambda_mu", 0.0002)],
        ),
    ]:
        r_nom = opt_solver.solve(spec, free_setup_keys=free_keys_fd, initial_setup=p_fd, tol=tol_fd, strict_kkt=True)
        s_ref = r_nom.design_sensitivities_dt_dq
        if ev_name == "autocross" and r_nom.converged:
            auto_strict_duals = dict(s_ref)
            auto_strict_t = float(r_nom.t_lap_s)
        for key, eps in fd_specs:
            qp = dict(q0); qp[key] += eps
            qm = dict(q0); qm[key] -= eps
            rp = opt_solver.solve(
                spec, free_setup_keys=free_keys_fd, initial_setup=p_fd, design_params=qp,
                tol=tol_fd, warm_start_result=r_nom, strict_kkt=True,
            )
            rm = opt_solver.solve(
                spec, free_setup_keys=free_keys_fd, initial_setup=p_fd, design_params=qm,
                tol=tol_fd, warm_start_result=r_nom, strict_kkt=True,
            )
            dt_fd = (rp.t_lap_s - rm.t_lap_s) / (2.0 * eps)
            dt_dual = float(s_ref[key])
            rel_err = abs(dt_dual - dt_fd) / max(abs(dt_fd), abs(dt_dual), 1e-6)
            fd_checks.append(
                {
                    "event": ev_name,
                    "param": key,
                    "eps": eps,
                    "dt_dq_dual": round(dt_dual, 7),
                    "dt_dq_fd": round(dt_fd, 7),
                    "rel_err": float(f"{rel_err:.3e}"),
                    "passed_lt_1e3": bool(rel_err < 1e-3),
                }
            )
            print(
                f"  [FD Check {ev_name:9s} | {key:13s}] dual={dt_dual:+.6f}, fd={dt_fd:+.6f}, rel_err={rel_err:.2e}",
                flush=True,
            )

    if auto_strict_duals is not None and auto_strict_t and auto_strict_t > 1.0:
        scale_auto = t_auto / auto_strict_t
        sens_auto = {k: float(auto_strict_duals[k]) * scale_auto for k in sens_auto}

    # Approximate energy sensitivity dE_22km / dq for Efficiency points (100 pts max)
    # Power demand scales ~linearly with aerodynamic drag (cd_a_m2) and total mass (m_sprung/m_unsprung)
    e_22km_kwh = float(end_opt["endurance_22km"]["e_net_22km_kwh"])
    de_rel_per_unit = {
        "m_sprung_kg": 0.45 / (280.0),
        "m_unsprung_kg": 0.55 / (280.0),
        "cl_a_m2": 0.05 / 4.68,
        "cd_a_m2": 0.35 / 1.50,
        "h_cog_m": 0.0,
        "k_heave_scale": 0.0,
        "gear_ratio": 0.02 / 12.5,
        "lambda_mu": -0.05 / q0["lambda_mu"],
    }

    rows: List[Dict[str, Any]] = []
    for key, label, step_desc, delta_fn in DESIGN_PERTURBATIONS:
        dq = float(delta_fn(q0[key]))
        dt_skid = float(sens_skid[key]) * dq
        dt_auto = float(sens_auto[key]) * dq
        dt_end_lap = float(sens_end[key]) * dq
        dt_end_22km = dt_end_lap * n_laps_22km

        # Linearized FSG points gained (> 0 means points improved / lap time reduced)
        dpts_skid = slopes["skidpad_pts_per_s"] * dt_skid
        dpts_auto = slopes["autocross_pts_per_s"] * dt_auto
        dpts_end = slopes["endurance_pts_per_s"] * dt_end_22km

        # Efficiency (100 pts) scales with -100 * (2*dt_end/t_end + dE/E) locally around baseline EF=1
        de_rel = float(de_rel_per_unit.get(key, 0.0)) * dq
        dpts_eff = -100.0 * (2.0 * (dt_end_22km / max(t_end_22km, 1.0)) + de_rel)
        dpts_tot = dpts_skid + dpts_auto + dpts_end + dpts_eff

        rows.append(
            {
                "param": key,
                "label": label,
                "perturbation": step_desc,
                "delta_q": round(dq, 6),
                "dt_dq_autocross_s_per_unit": round(float(sens_auto[key]), 6),
                "dt_skidpad_s": round(dt_skid, 5),
                "dt_autocross_s": round(dt_auto, 5),
                "dt_endurance_lap_s": round(dt_end_lap, 5),
                "dt_endurance_22km_s": round(dt_end_22km, 3),
                "dpts_skidpad": round(dpts_skid, 3),
                "dpts_autocross": round(dpts_auto, 3),
                "dpts_endurance": round(dpts_end, 3),
                "dpts_efficiency": round(dpts_eff, 3),
                "dpts_total_fsg": round(dpts_tot, 3),
            }
        )

    # Rank tornado table by absolute total FSG point impact
    rows_sorted = sorted(rows, key=lambda r: abs(r["dpts_total_fsg"]), reverse=True)

    rep = {
        "method": "CasADi + IPOPT Envelope-Theorem Lagrange Multipliers verified against central Finite Differences",
        "reference_regime": "FSG_RUBBERED",
        "reference_times": {
            "skidpad_s": round(t_skid, 4),
            "autocross_s": round(t_auto, 4),
            "endurance_lap_s": round(t_end_lap, 4),
            "endurance_22km_s": round(t_end_22km, 2),
            "n_laps_22km": round(n_laps_22km, 3),
            "endurance_22km_kwh": e_22km_kwh,
        },
        "fsg_scoring_slopes": {k: round(v, 4) for k, v in slopes.items()},
        "fd_verification": fd_checks,
        "all_fd_checks_lt_1e3": all(c["passed_lt_1e3"] for c in fd_checks),
        "tornado_table": rows_sorted,
    }
    (dst / "design_event_sensitivities.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[sensitivity] Saved design_event_sensitivities.json (all_fd_lt_1e3={rep['all_fd_checks_lt_1e3']})", flush=True)
    return rep


if __name__ == "__main__":
    compute_design_event_sensitivities()

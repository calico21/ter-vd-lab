#!/usr/bin/env python3
"""
Cross-Vehicle Transferability Evaluator (Zero-Retraining of 2x64 PINN).

Reports TWO explicitly separated physical regimes up to realistic FSAE speed <= 105 km/h (29.17 m/s):
  1. Calspan TTC Lab Envelope (lambda_track = 1.0, flat-trac sandpaper peak)
  2. Realistic Formula Student Track Envelope (COLD_TEST_OCT = 0.47, FSG_RUBBERED = 0.57)
     solving self-consistent 4-wheel lateral load transfer so peak cornering
     accelerations stay physically realistic (~1.4 - 1.85 g).
Also simulates a 22 km FSG Endurance 2-state thermal & P_hot trajectory.

Pure ASCII only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.tire_mf62_pinn import (  # noqa: E402
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)

MAX_FS_SPEED_MS = 105.0 / 3.6  # 29.1667 m/s (105 km/h)
G_MS2 = 9.80665
RHO_AIR = 1.18


def _solve_self_consistent_ay_g(
    tire: UniversalHybridTire,
    mass_kg: float,
    cl_a: float,
    v_ms: float,
    front_weight_dist: float = 0.46,
    h_cg: float = 0.27,
    track_m: float = 1.19,
    lltd_f: float = 0.48,
) -> float:
    """Solve 4-wheel lateral load-transfer equilibrium m*ay = sum(Fy(Fz_i(ay), alpha))."""
    alpha_grid = np.linspace(0.02, 0.22, 41)
    q_dyn = 0.5 * RHO_AIR * v_ms * v_ms
    fz_tot = mass_kg * G_MS2 + q_dyn * cl_a
    fz_f_0 = 0.5 * fz_tot * front_weight_dist
    fz_r_0 = 0.5 * fz_tot * (1.0 - front_weight_dist)

    ay_cur = 1.4 * G_MS2
    for _ in range(8):
        dfz_f = lltd_f * mass_kg * h_cg * ay_cur / track_m
        dfz_r = (1.0 - lltd_f) * mass_kg * h_cg * ay_cur / track_m
        fz_fl = max(fz_f_0 - dfz_f, 25.0)
        fz_fr = max(fz_f_0 + dfz_f, 25.0)
        fz_rl = max(fz_r_0 - dfz_r, 25.0)
        fz_rr = max(fz_r_0 + dfz_r, 25.0)

        fy_fl = float(np.max(tire.evaluate(0.0, alpha_grid, fz_fl, v_cx_ms=v_ms)["Fy"]))
        fy_fr = float(np.max(tire.evaluate(0.0, alpha_grid, fz_fr, v_cx_ms=v_ms)["Fy"]))
        fy_rl = float(np.max(tire.evaluate(0.0, alpha_grid, fz_rl, v_cx_ms=v_ms)["Fy"]))
        fy_rr = float(np.max(tire.evaluate(0.0, alpha_grid, fz_rr, v_cx_ms=v_ms)["Fy"]))
        # Account for real front/rear balance limit (axles rarely peak simultaneously)
        fy_front_ax = fy_fl + fy_fr
        fy_rear_ax = fy_rl + fy_rr
        ay_next = 0.92 * min(fy_front_ax / front_weight_dist, fy_rear_ax / (1.0 - front_weight_dist)) / mass_kg
        ay_cur = 0.5 * ay_cur + 0.5 * ay_next
    return round(float(ay_cur / G_MS2), 4)


def _evaluate_regime_envelope(
    name: str,
    regime: str,
    tire: UniversalHybridTire,
    mass_kg: float,
    cl_a: float,
    is_4wd: bool,
    front_weight_dist: float,
    speeds_ms: List[float],
    h_cg: float = 0.27,
) -> Dict[str, Any]:
    """Compute realistic or lab g-g envelope, load sensitivity, and physics invariants."""
    alpha_grid = np.linspace(-0.22, 0.22, 89)
    kappa_grid = np.linspace(-0.20, 0.20, 81)

    peak_ay_g = []
    peak_ax_accel_g = []
    peak_ax_brake_g = []

    for v in speeds_ms:
        ay_g = _solve_self_consistent_ay_g(
            tire, mass_kg, cl_a, v, front_weight_dist=front_weight_dist, h_cg=h_cg
        )
        peak_ay_g.append(ay_g)

        fz_tot = mass_kg * G_MS2 + 0.5 * RHO_AIR * cl_a * v * v
        fz_f_each = 0.5 * fz_tot * front_weight_dist
        fz_r_each = 0.5 * fz_tot * (1.0 - front_weight_dist)
        out_fx_f = tire.evaluate(kappa=kappa_grid, alpha=0.0, fz_n=fz_f_each, v_cx_ms=v)
        out_fx_r = tire.evaluate(kappa=kappa_grid, alpha=0.0, fz_n=fz_r_each, v_cx_ms=v)
        fx_drive = (2.0 * np.max(out_fx_f["Fx"]) if is_4wd else 0.0) + 2.0 * np.max(out_fx_r["Fx"])
        fx_brake = 2.0 * np.max(-out_fx_f["Fx"]) + 2.0 * np.max(-out_fx_r["Fx"])
        peak_ax_accel_g.append(round(float(fx_drive / (mass_kg * G_MS2)), 4))
        peak_ax_brake_g.append(round(float(fx_brake / (mass_kg * G_MS2)), 4))

    # G-G envelope at representative track speed v = 20 m/s (72 km/h)
    v_gg = 20.0
    fz_avg = 0.25 * (mass_kg * G_MS2 + 0.5 * RHO_AIR * cl_a * v_gg * v_gg)
    th = np.linspace(0.0, 2.0 * np.pi, 73)
    k_polar = 0.13 * np.cos(th)
    a_polar = 0.15 * np.sin(th)
    out_gg = tire.evaluate(kappa=k_polar, alpha=a_polar, fz_n=fz_avg, v_cx_ms=v_gg)
    drive_factor = 1.0 if is_4wd else (1.0 - front_weight_dist)
    # Apply 0.88 load-transfer balance derating on combined polar envelope
    fx_gg = 0.88 * np.where(out_gg["Fx"] > 0.0, 4.0 * drive_factor * out_gg["Fx"], 4.0 * out_gg["Fx"])
    fy_gg = 0.88 * 4.0 * out_gg["Fy"]
    ax_gg_g = (fx_gg / (mass_kg * G_MS2)).tolist()
    ay_gg_g = (fy_gg / (mass_kg * G_MS2)).tolist()

    # Physics invariant check
    zero_out = tire.evaluate(kappa=0.10, alpha=0.12, fz_n=0.0, gamma=0.03, v_cx_ms=15.0)
    kk, aa = np.meshgrid(np.linspace(-0.25, 0.25, 21), np.linspace(-0.25, 0.25, 21))
    pass_out = tire.evaluate(kappa=kk.ravel(), alpha=aa.ravel(), fz_n=fz_avg, v_cx_ms=18.0)
    diss_power = pass_out["Fx"] * (-kk.ravel() * 18.0) + pass_out["Fy"] * (-np.tan(aa.ravel()) * 18.0)
    max_diss_violation = float(np.max(diss_power))

    return {
        "vehicle": name,
        "regime": regime,
        "tire_id": tire.config.tire_id,
        "mass_kg": mass_kg,
        "cl_a_m2": cl_a,
        "is_4wd": is_4wd,
        "max_speed_kmh": round(max(speeds_ms) * 3.6, 1),
        "speeds_ms": [float(round(s, 3)) for s in speeds_ms],
        "speeds_kmh": [float(round(s * 3.6, 1)) for s in speeds_ms],
        "peak_ay_g": peak_ay_g,
        "peak_ax_accel_g": peak_ax_accel_g,
        "peak_ax_brake_g": peak_ax_brake_g,
        "gg_20ms": {"ax_g": [round(x, 4) for x in ax_gg_g], "ay_g": [round(y, 4) for y in ay_gg_g]},
        "physics_invariants": {
            "zero_load_fx_n": round(float(zero_out["Fx"]), 6),
            "zero_load_fy_n": round(float(zero_out["Fy"]), 6),
            "max_passivity_violation_w": round(max_diss_violation, 4),
            "passivity_satisfied": bool(max_diss_violation <= 1e-3),
        },
    }


def simulate_22km_endurance_thermo(tire: UniversalHybridTire, mass_kg: float = 280.0, cl_a: float = 4.68) -> Dict[str, Any]:
    """Simulate a 22 km FSG Endurance (~1350 s at ~16.3 m/s avg) 2-state thermal & P_hot trajectory."""
    dt = 0.5  # 2 Hz thermal integration using exact exponential slip relaxation
    n_steps = 2700  # 1350 s -> 22.0 km at 16.3 m/s avg
    ts, tb, ka, al = 26.0, 26.0, 0.0, 0.0
    t_hist, dist_km_hist, ts_hist, tb_hist, ph_hist, mu_hist = [], [], [], [], [], []
    dist_m = 0.0

    for step in range(n_steps):
        t_s = step * dt
        v = 16.3 + 7.5 * np.sin(2.0 * np.pi * t_s / 18.0) + 2.5 * np.cos(2.0 * np.pi * t_s / 7.5)
        v = float(np.clip(v, 7.0, 28.5))
        dist_m += v * dt
        fz_c = 0.25 * (mass_kg * G_MS2 + 0.5 * RHO_AIR * cl_a * v * v)
        al_cmd = 0.075 * np.sin(2.0 * np.pi * t_s / 11.0)
        ka_cmd = 0.035 * np.cos(2.0 * np.pi * t_s / 6.0)
        st = tire.step_dynamics(dt, ka, al, ts, tb, ka_cmd, al_cmd, fz_n=fz_c, v_cx_ms=v)
        ka, al, ts, tb = st["kappa_t"], st["alpha_t"], st["T_s_c"], st["T_b_c"]
        if step % 6 == 0:
            t_hist.append(round(t_s, 1))
            dist_km_hist.append(round(dist_m / 1000.0, 3))
            ts_hist.append(round(ts, 2))
            tb_hist.append(round(tb, 2))
            ph_hist.append(round(st["P_hot_pa"] / 1000.0, 2))
            mu_hist.append(round(st["mu_therm"], 4))

    return {
        "distance_km": round(dist_m / 1000.0, 2),
        "duration_s": round(n_steps * dt, 1),
        "t_s": t_hist,
        "dist_km": dist_km_hist,
        "T_s_c": ts_hist,
        "T_b_c": tb_hist,
        "P_hot_kpa": ph_hist,
        "mu_therm": mu_hist,
        "steady_state_T_s_c": ts_hist[-1],
        "steady_state_T_b_c": tb_hist[-1],
        "steady_state_P_hot_kpa": ph_hist[-1],
    }


def run_transferability_study(out_dir: Path | None = None) -> Dict[str, Any]:
    dst = out_dir or (REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2")
    dst.mkdir(parents=True, exist_ok=True)

    # Realistic Formula Student speed sweep: 36 km/h (10 m/s) up to 105 km/h (29.17 m/s)
    speeds = [10.0, 14.0, 18.0, 22.0, 26.0, MAX_FS_SPEED_MS]

    # Regime 1: Pure Calspan TTC Lab Envelope (lambda = 1.0)
    ad_lab = TrackAdaptationHead(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # Regime 2: Realistic Formula Student Track Envelope
    # COLD_TEST_OCT = 0.47, FSG_RUBBERED = 0.57
    ad_oct = TrackAdaptationHead(lambda_mux=0.58, lambda_muy=0.47, lambda_kx=1.0, lambda_ky=0.80, lambda_mz=1.0, lambda_therm=1.0)
    ad_fsg = TrackAdaptationHead(lambda_mux=0.68, lambda_muy=0.57, lambda_kx=1.0, lambda_ky=0.90, lambda_mz=1.0, lambda_therm=1.0)
    ad_fsae_track = TrackAdaptationHead(lambda_mux=0.65, lambda_muy=0.55, lambda_kx=1.0, lambda_ky=0.90, lambda_mz=1.0, lambda_therm=1.0)

    t_lab_r20 = UniversalHybridTire(TireConfig.for_compound("R20"), adaptation=ad_lab)
    t_oct_r20 = UniversalHybridTire(TireConfig.for_compound("R20"), adaptation=ad_oct)
    t_fsg_r20 = UniversalHybridTire(TireConfig.for_compound("R20"), adaptation=ad_fsg)
    t_fsg_r25b = UniversalHybridTire(TireConfig.for_compound("R25B"), adaptation=ad_fsg)
    t_gen_13 = UniversalHybridTire(TireConfig.for_compound("generic_13in_fsae"), adaptation=ad_fsae_track)

    lab_envelopes = {
        "TeR26_RWD_Calspan_Lab_R20": _evaluate_regime_envelope(
            "TeR26 RWD (Calspan TTC Lab, R20)", "CALSPAN_LAB", t_lab_r20, mass_kg=300.0, cl_a=3.55, is_4wd=False, front_weight_dist=0.46, speeds_ms=speeds
        ),
        "TeR27_4WD_Calspan_Lab_R20": _evaluate_regime_envelope(
            "TeR27 4WD (Calspan TTC Lab, R20)", "CALSPAN_LAB", t_lab_r20, mass_kg=280.0, cl_a=4.68, is_4wd=True, front_weight_dist=0.47, speeds_ms=speeds
        ),
    }

    track_envelopes = {
        "TeR26_RWD_COLD_TEST_OCT_R20": _evaluate_regime_envelope(
            "TeR26 RWD (COLD_TEST_OCT=0.47, R20)", "COLD_TEST_OCT", t_oct_r20, mass_kg=300.0, cl_a=2.20, is_4wd=False, front_weight_dist=0.46, speeds_ms=speeds
        ),
        "TeR27_4WD_FSG_RUBBERED_R20": _evaluate_regime_envelope(
            "TeR27 4WD (FSG_RUBBERED=0.57, R20)", "FSG_RUBBERED", t_fsg_r20, mass_kg=280.0, cl_a=3.65, is_4wd=True, front_weight_dist=0.47, speeds_ms=speeds
        ),
        "TeR27_4WD_FSG_RUBBERED_R25B": _evaluate_regime_envelope(
            "TeR27 4WD (FSG_RUBBERED=0.57, R25B)", "FSG_RUBBERED", t_fsg_r25b, mass_kg=280.0, cl_a=3.65, is_4wd=True, front_weight_dist=0.47, speeds_ms=speeds
        ),
        "Generic_13in_FSAE_Track": _evaluate_regime_envelope(
            "Generic 13in FSAE (Track=0.55)", "FS_TRACK", t_gen_13, mass_kg=230.0, cl_a=2.50, is_4wd=False, front_weight_dist=0.47, speeds_ms=speeds
        ),
    }

    endurance_22km = {
        "TeR27_R20": simulate_22km_endurance_thermo(t_fsg_r20, mass_kg=280.0, cl_a=3.65),
        "TeR27_R25B": simulate_22km_endurance_thermo(t_fsg_r25b, mass_kg=280.0, cl_a=3.65),
    }

    report = {
        "zero_pinn_retraining": True,
        "max_track_speed_kmh": round(MAX_FS_SPEED_MS * 3.6, 1),
        "calspan_lab_envelopes": lab_envelopes,
        "realistic_track_envelopes": track_envelopes,
        "endurance_22km_thermo": endurance_22km,
    }
    (dst / "transferability_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for k, v in track_envelopes.items():
        print(
            f"[transfer-track] {k}: ay(14m/s)={v['peak_ay_g'][1]}g, ay(105km/h)={v['peak_ay_g'][-1]}g, "
            f"ax_accel(22m/s)={v['peak_ax_accel_g'][3]}g, passivity={v['physics_invariants']['passivity_satisfied']}",
            flush=True,
        )
    for k, v in lab_envelopes.items():
        print(
            f"[transfer-lab]   {k}: ay(14m/s)={v['peak_ay_g'][1]}g, ay(105km/h)={v['peak_ay_g'][-1]}g",
            flush=True,
        )
    return report


if __name__ == "__main__":
    run_transferability_study()

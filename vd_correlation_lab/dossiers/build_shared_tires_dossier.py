#!/usr/bin/env python3
"""
Encyclopedia Technical Dossier Builder for Shared Hoosier Tires:
  - shared_tires/hoosier_r20_round9/   (25 pairs across 5 thematic subfolders)
  - shared_tires/hoosier_r25b_round8/  (25 isolated pairs + 6 benchmark pairs = 31 pairs)
  Total: 56 verified JSON+PNG chart pairs.

R20 (TTC Round 9) and R25B (TTC Round 8) physics models, configs, TTC datasets, and PINN weights
are instantiated cleanly and evaluated strictly separately.
100% pure 7-bit ASCII. Zero '...' truncation. Zero NaN/Inf.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.analysis.visualization.dossier_style import (
    DOSSIER_PALETTE,
    validate_dossier_pair,
    write_and_render_chart,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import UniversalHybridTire

DOSSIERS_DIR = REPO_ROOT / "vd_correlation_lab" / "dossiers"
SCHEMA_PATH = DOSSIERS_DIR / "_schema" / "chart_data_schema.json"
TIRE_RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2"
TTC_PROCESSED_DIR = REPO_ROOT / "data" / "ttc_tire" / "Hoosier_16x7.5-10" / "Processed"

MIN_WIDTH_PX = 3800
CORR_REF = "vd_correlation_lab/results/01_tire_universal_v2/EXTENSIVE_TIRE_MODEL_REPORT.json"

PALETTE_CYCLE = [
    DOSSIER_PALETTE["charcoal"],
    DOSSIER_PALETTE["gold"],
    DOSSIER_PALETTE["signal_blue"],
    DOSSIER_PALETTE["green_valid"],
    DOSSIER_PALETTE["red_limit"],
    DOSSIER_PALETTE["purple"],
]


def _r(arr: Any, ndigits: int = 4) -> List[float]:
    return [round(float(x), ndigits) for x in np.asarray(arr, dtype=float).ravel()]


def _r2d(arr: Any, ndigits: int = 3) -> List[List[float]]:
    mat = np.asarray(arr, dtype=float)
    return [[round(float(v), ndigits) for v in row] for row in mat]


def _clean_shared_tires_dir(shared_dir: Path) -> None:
    """Remove all stale data/*.json and figures/*.png and legacy subtopic folders."""
    if not shared_dir.exists():
        return
    for jfile in shared_dir.rglob("*.json"):
        if jfile.parent.name == "data":
            jfile.unlink()
    for pfile in shared_dir.rglob("*.png"):
        if pfile.parent.name == "figures":
            pfile.unlink()
    for compound_name in ("hoosier_r20_round9", "hoosier_r25b_round8"):
        cdir = shared_dir / compound_name
        if not cdir.is_dir():
            continue
        for sub in list(cdir.iterdir()):
            if sub.is_dir():
                shutil.rmtree(sub)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _r2(pred: np.ndarray, target: np.ndarray) -> float:
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _emit(subtopic_dir: Path, payload: Dict[str, Any], schema: Dict[str, Any], built: List[Dict[str, Any]]) -> None:
    write_and_render_chart(subtopic_dir, payload, schema, min_width_px=MIN_WIDTH_PX)
    built.append(payload)


def _base_meta(
    chart_id: str,
    domain: str,
    subtopic: str,
    plot_type: str,
    title: str,
    subtitle: str,
    badge: str,
    evidence_level: str,
    source_model: str,
    config_ref: Any,
    kpis: Dict[str, str],
    notes: str,
    figsize: List[float] | None = None,
    cmap: str | None = None,
) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "chart_id": chart_id,
        "vehicle_id": "shared_tires",
        "domain": domain,
        "subtopic": subtopic,
        "plot_type": plot_type,
        "title": title,
        "subtitle": subtitle,
        "badge": badge,
        "evidence_level": evidence_level,
        "source_model": source_model,
        "model_correlation_ref": CORR_REF,
        "config_ref": config_ref,
        "figsize": figsize or [15.4, 8.8],
        "kpis": kpis,
        "limits_and_thresholds": [],
        "notes": notes,
    }
    if cmap:
        d["cmap"] = cmap
    return d


def _eval_ttc_calspan(
    tire_pinn: UniversalHybridTire,
    tire_mf: UniversalHybridTire,
    compound_code: str,
) -> Dict[str, Any]:
    """Evaluate isolated TTC Round 9 (R20) or Round 8 (R25B) train/val parity and slices."""
    df_tr = pd.read_csv(TTC_PROCESSED_DIR / f"{compound_code}_train.csv")
    df_va = pd.read_csv(TTC_PROCESSED_DIR / f"{compound_code}_val.csv")

    def _run_split(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        k = np.zeros(len(df), dtype=np.float64)
        a = df["alpha"].to_numpy(dtype=np.float64)
        fz = df["f_z"].to_numpy(dtype=np.float64)
        g = df["gamma"].to_numpy(dtype=np.float64)
        p = df["p_kpa"].to_numpy(dtype=np.float64) * 1000.0
        ts = df["t_center"].to_numpy(dtype=np.float64)
        vx = df["v_x"].to_numpy(dtype=np.float64)
        fy_e = df["f_y"].to_numpy(dtype=np.float64)
        mz_e = df["m_z"].to_numpy(dtype=np.float64)

        rp = tire_pinn.evaluate(k, a, fz, g, p_hot_pa=p, t_s_c=ts, t_b_c=ts, v_cx_ms=vx)
        rm = tire_mf.evaluate(k, a, fz, g, p_hot_pa=p, t_s_c=ts, t_b_c=ts, v_cx_ms=vx)
        err_p = np.asarray(rp["Fy"], dtype=np.float64) - fy_e
        err_m = np.asarray(rm["Fy"], dtype=np.float64) - fy_e
        err_mz_p = np.asarray(rp["Mz"], dtype=np.float64) - mz_e
        stats = {
            "n": int(len(df)),
            "mf_fy_rmse": _rmse(np.asarray(rm["Fy"], dtype=np.float64), fy_e),
            "pinn_fy_rmse": _rmse(np.asarray(rp["Fy"], dtype=np.float64), fy_e),
            "pinn_fy_r2": _r2(np.asarray(rp["Fy"], dtype=np.float64), fy_e),
            "pinn_mz_rmse": _rmse(np.asarray(rp["Mz"], dtype=np.float64), mz_e),
            "mf_mz_rmse": _rmse(np.asarray(rm["Mz"], dtype=np.float64), mz_e),
            "pinn_err_p95": float(np.percentile(np.abs(err_p), 95.0)),
            "mf_err_p95": float(np.percentile(np.abs(err_m), 95.0)),
        }
        return err_m, err_p, err_mz_p, fz, df["sa_deg"].to_numpy(dtype=np.float64), stats

    err_mf_tr, err_pinn_tr, _, _, _, st_tr = _run_split(df_tr)
    _, _, err_mz_va, fz_va, sa_va, st_va = _run_split(df_va)

    bins = np.linspace(-320.0, 320.0, 57)
    hist_mf, edges = np.histogram(err_mf_tr, bins=bins, density=True)
    hist_pinn, _ = np.histogram(err_pinn_tr, bins=bins, density=True)

    # Stratified Mz residual samples by Fz bin (max 1500 per bin for compact JSON)
    mz_bins: Dict[str, List[float]] = {}
    for lbl, lo, hi in [
        ("<400 N", 0.0, 400.0),
        ("400-650 N", 400.0, 650.0),
        ("650-950 N", 650.0, 950.0),
        (">950 N", 950.0, 5000.0),
    ]:
        m = (fz_va >= lo) & (fz_va < hi)
        arr = err_mz_va[m]
        step = max(1, len(arr) // 1200)
        mz_bins[lbl] = _r(arr[::step], 3)

    # KDE operating envelope sample (alpha_deg, Fz_N) from val split
    kde_step = max(1, len(sa_va) // 1100)
    kde_sa_deg = sa_va[::kde_step]
    kde_fz_n = fz_va[::kde_step]

    slices: Dict[str, Dict[str, np.ndarray]] = {}
    for fz_nom in (670.0, 1120.0):
        mask = (
            (np.abs(df_tr["f_z"].to_numpy() - fz_nom) < 40.0)
            & (np.abs(df_tr["gamma"].to_numpy()) < 0.01)
            & (np.abs(df_tr["p_kpa"].to_numpy() - 82.7) < 8.0)
        )
        sub = df_tr.loc[mask].sort_values("sa_deg")
        step = max(1, len(sub) // 180)
        sub_s = sub.iloc[::step]
        slices[str(int(fz_nom))] = {
            "sa_deg": sub_s["sa_deg"].to_numpy(dtype=float),
            "fy_n": sub_s["f_y"].to_numpy(dtype=float),
        }

    sa_curve = np.linspace(-13.5, 13.5, 136)
    al_curve = np.deg2rad(sa_curve)
    p0_pa = float(tire_pinn.core.p0_pa)
    t_opt = float(tire_pinn.thermo.p.T_opt_c)
    curves: Dict[str, Dict[str, np.ndarray]] = {}
    for fz_nom in (670.0, 1120.0):
        op = tire_pinn.evaluate(
            kappa=0.0, alpha=al_curve, fz_n=fz_nom, gamma=0.0,
            p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt,
        )
        om = tire_mf.evaluate(
            kappa=0.0, alpha=al_curve, fz_n=fz_nom, gamma=0.0,
            p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt,
        )
        curves[str(int(fz_nom))] = {
            "fy_pinn": np.asarray(op["Fy"], dtype=float),
            "fy_mf": np.asarray(om["Fy"], dtype=float),
        }

    return {
        "train": st_tr,
        "val": st_va,
        "bin_edges": edges,
        "hist_mf": hist_mf,
        "hist_pinn": hist_pinn,
        "mz_bins": mz_bins,
        "kde_sa_deg": kde_sa_deg,
        "kde_fz_n": kde_fz_n,
        "slices": slices,
        "sa_curve": sa_curve,
        "curves": curves,
    }


def _simulate_autocross_warmup(
    tire: UniversalHybridTire,
    duration_s: float = 90.0,
    t_init_c: float = 22.0,
    p_cold_pa: float = 76000.0,
) -> Dict[str, Any]:
    """Simulate a 90 s FSG autocross push lap using live step_dynamics."""
    dt = 0.05
    n_steps = int(round(duration_s / dt))
    ts, tb = float(t_init_c), float(t_init_c)
    kp, al = 0.0, 0.0

    t_arr, ts_arr, tb_arr, mu_arr, ph_arr, ca_arr = [], [], [], [], [], []
    for i in range(n_steps + 1):
        sec = i * dt
        v = 16.0 + 7.5 * math.sin(0.28 * sec) + 3.0 * math.cos(0.61 * sec)
        v = max(7.0, min(28.0, v))
        al_ss = math.radians(6.5 * math.sin(0.45 * sec) + 2.5 * math.sin(1.05 * sec))
        kp_ss = 0.08 * math.cos(0.45 * sec)
        fz = 687.0 + 380.0 * abs(math.sin(0.45 * sec))
        q_brk = max(0.0, -kp_ss) * 1800.0
        st = tire.step_dynamics(
            dt_s=dt,
            kappa_t=kp,
            alpha_t=al,
            t_s_c=ts,
            t_b_c=tb,
            kappa_ss=kp_ss,
            alpha_ss=al_ss,
            fz_n=fz,
            gamma=math.radians(-1.5),
            v_cx_ms=v,
            p_cold_pa=p_cold_pa,
            q_brake_rim_w=q_brk,
        )
        kp, al, ts, tb = st["kappa_t"], st["alpha_t"], st["T_s_c"], st["T_b_c"]
        t_arr.append(sec)
        ts_arr.append(ts)
        tb_arr.append(tb)
        mu_arr.append(st["mu_therm"])
        ph_arr.append(st["P_hot_pa"] / 1000.0)
        ca_arr.append(float(tire.thermo.stiffness_multiplier(tb, st["P_hot_pa"])))

    return {
        "t_s": np.array(t_arr, dtype=float),
        "T_s_c": np.array(ts_arr, dtype=float),
        "T_b_c": np.array(tb_arr, dtype=float),
        "mu_therm": np.array(mu_arr, dtype=float),
        "P_hot_kpa": np.array(ph_arr, dtype=float),
        "k_stiff": np.array(ca_arr, dtype=float),
    }


def _simulate_step_steer(
    tire: UniversalHybridTire,
    v_ms: float,
    fz_n: float,
    alpha_target_deg: float = 6.0,
    duration_s: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Simulate step-steer transient response (0 -> alpha_target_deg) via live step_dynamics."""
    dt = 0.002
    n_steps = int(round(duration_s / dt))
    p0_pa = float(tire.core.p0_pa)
    t_opt = float(tire.thermo.p.T_opt_c)
    al = 0.0
    kp = 0.0
    al_ss = math.radians(alpha_target_deg)
    t_arr, fy_arr, mz_arr = [], [], []
    for i in range(n_steps + 1):
        sec = i * dt
        st = tire.step_dynamics(
            dt_s=dt,
            kappa_t=kp,
            alpha_t=al,
            t_s_c=t_opt,
            t_b_c=t_opt,
            kappa_ss=0.0,
            alpha_ss=al_ss if sec >= 0.01 else 0.0,
            fz_n=fz_n,
            gamma=0.0,
            v_cx_ms=v_ms,
            p_cold_pa=p0_pa,
            q_brake_rim_w=0.0,
        )
        al = st["alpha_t"]
        t_arr.append(sec * 1000.0)
        fy_arr.append(st["Fy"])
        mz_arr.append(st["Mz"])
    return {
        "t_ms": np.array(t_arr, dtype=float),
        "Fy": np.array(fy_arr, dtype=float),
        "Mz": np.array(mz_arr, dtype=float),
    }


def _simulate_slalom(
    tire: UniversalHybridTire,
    v_ms: float,
    freq_hz: float = 2.0,
    amp_deg: float = 6.0,
    fz_n: float = 800.0,
) -> Dict[str, np.ndarray]:
    """Simulate sinusoidal slalom hysteresis via live step_dynamics."""
    dt = 0.002
    duration_s = 1.5
    n_steps = int(round(duration_s / dt))
    p0_pa = float(tire.core.p0_pa)
    t_opt = float(tire.thermo.p.T_opt_c)
    al = 0.0
    t_arr, a_cmd, fy_dyn, fy_ss = [], [], [], []
    for i in range(n_steps + 1):
        sec = i * dt
        ac_deg = amp_deg * math.sin(2.0 * math.pi * freq_hz * sec)
        ac_rad = math.radians(ac_deg)
        st = tire.step_dynamics(
            dt_s=dt,
            kappa_t=0.0,
            alpha_t=al,
            t_s_c=t_opt,
            t_b_c=t_opt,
            kappa_ss=0.0,
            alpha_ss=ac_rad,
            fz_n=fz_n,
            gamma=0.0,
            v_cx_ms=v_ms,
            p_cold_pa=p0_pa,
            q_brake_rim_w=0.0,
        )
        al = st["alpha_t"]
        oss = tire.evaluate(kappa=0.0, alpha=ac_rad, fz_n=fz_n, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        t_arr.append(sec)
        a_cmd.append(ac_deg)
        fy_dyn.append(st["Fy"])
        fy_ss.append(float(oss["Fy"]))
    return {
        "t_s": np.array(t_arr, dtype=float),
        "a_cmd_deg": np.array(a_cmd, dtype=float),
        "fy_dyn": np.array(fy_dyn, dtype=float),
        "fy_ss": np.array(fy_ss, dtype=float),
    }


def _eval_tire_compound(tire: UniversalHybridTire, compound_label: str) -> Dict[str, Any]:
    """Evaluate a single isolated UniversalHybridTire compound across all physical regimes."""
    p0_pa = float(tire.core.p0_pa)
    t_opt = float(tire.thermo.p.T_opt_c)
    tire_mf = UniversalHybridTire(tire.config, use_pinn=False)

    ttc_cal = _eval_ttc_calspan(tire, tire_mf, compound_label)

    # 1. Pure lateral Fy(alpha) & longitudinal Fx(kappa) families (Fz = 250..1250 N)
    a_fam_deg = np.linspace(-16.0, 16.0, 129)
    a_fam_rad = np.deg2rad(a_fam_deg)
    k_fam = np.linspace(-0.22, 0.22, 129)
    fz_fam = [250.0, 500.0, 750.0, 1000.0, 1250.0]
    fy_fam: Dict[str, np.ndarray] = {}
    fx_fam: Dict[str, np.ndarray] = {}
    for fz_v in fz_fam:
        oy = tire.evaluate(kappa=0.0, alpha=a_fam_rad, fz_n=fz_v, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        ox = tire.evaluate(kappa=k_fam, alpha=0.0, fz_n=fz_v, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        fy_fam[str(int(fz_v))] = np.asarray(oy["Fy"], dtype=float)
        fx_fam[str(int(fz_v))] = np.asarray(ox["Fx"], dtype=float)

    # 2. Load sensitivity sweep Fz = 200..1500 N
    fz_sweep = np.linspace(200.0, 1500.0, 27)
    a_fine_rad = np.deg2rad(np.linspace(-20.0, 20.0, 161))
    k_fine = np.linspace(-0.25, 0.25, 161)
    mu_y_peak, mu_x_peak, mu_y_mf, c_alpha_n_deg, c_kappa_kn = [], [], [], [], []
    sigma_a_sweep, sigma_k_sweep = [], []
    for fz in fz_sweep:
        oy = tire.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        ox = tire.evaluate(kappa=k_fine, alpha=0.0, fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        oy_mf = tire_mf.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        mu_y_peak.append(float(np.max(np.abs(oy["Fy"])) / fz))
        mu_x_peak.append(float(np.max(np.abs(ox["Fx"])) / fz))
        mu_y_mf.append(float(np.max(np.abs(oy_mf["Fy"])) / fz))
        oy_05 = tire.evaluate(kappa=0.0, alpha=np.deg2rad(np.array([-0.25, 0.25])), fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        ox_005 = tire.evaluate(kappa=np.array([-0.005, 0.005]), alpha=0.0, fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        c_alpha_n_deg.append(float(abs(oy_05["Fy"][1] - oy_05["Fy"][0]) / 0.5))
        c_kappa_kn.append(float(abs(ox_005["Fx"][1] - ox_005["Fx"][0]) / 0.01 / 1000.0))
        sk_v, sa_v = tire.core.compute_relaxation_lengths(float(fz), p0_pa)
        sigma_k_sweep.append(float(sk_v))
        sigma_a_sweep.append(float(sa_v))

    v_bw_ref = 18.0
    v_eff_ref = math.sqrt(v_bw_ref ** 2 + float(tire.core.v_low) ** 2)
    bw_a_18ms = [v_eff_ref / (2.0 * math.pi * sa) for sa in sigma_a_sweep]

    # 3. Pressure sweep P in {68, 76, 83, 90, 98} kPa
    p_sweep_kpa = [68.0, 76.0, 83.0, 90.0, 98.0]
    da = math.radians(0.25)
    dk = 0.005
    c_alpha_by_p: Dict[str, np.ndarray] = {}
    c_kappa_by_p: Dict[str, np.ndarray] = {}
    sigma_a_by_p: Dict[str, np.ndarray] = {}
    sigma_k_by_p: Dict[str, np.ndarray] = {}
    fy_800_by_p: Dict[str, np.ndarray] = {}
    fx_800_by_p: Dict[str, np.ndarray] = {}
    mu_y_800_by_p: List[float] = []
    ca_800_by_p: List[float] = []
    for pk in p_sweep_kpa:
        pa = pk * 1000.0
        o_p = tire.evaluate(kappa=0.0, alpha=da, fz_n=fz_sweep, gamma=0.0, p_hot_pa=pa, t_s_c=t_opt, t_b_c=t_opt)
        o_m = tire.evaluate(kappa=0.0, alpha=-da, fz_n=fz_sweep, gamma=0.0, p_hot_pa=pa, t_s_c=t_opt, t_b_c=t_opt)
        ca_arr = (np.asarray(o_p["Fy"], dtype=float) - np.asarray(o_m["Fy"], dtype=float)) / 0.5
        c_alpha_by_p[str(int(pk))] = ca_arr

        ox_p = tire.evaluate(kappa=dk, alpha=0.0, fz_n=fz_sweep, gamma=0.0, p_hot_pa=pa, t_s_c=t_opt, t_b_c=t_opt)
        ox_m = tire.evaluate(kappa=-dk, alpha=0.0, fz_n=fz_sweep, gamma=0.0, p_hot_pa=pa, t_s_c=t_opt, t_b_c=t_opt)
        c_kappa_by_p[str(int(pk))] = (np.asarray(ox_p["Fx"], dtype=float) - np.asarray(ox_m["Fx"], dtype=float)) / (2.0 * dk) / 1000.0

        sk_arr, sa_arr = tire.core.compute_relaxation_lengths(fz_sweep, pa)
        sigma_a_by_p[str(int(pk))] = np.asarray(sa_arr, dtype=float)
        sigma_k_by_p[str(int(pk))] = np.asarray(sk_arr, dtype=float)

        oy8 = tire.evaluate(kappa=0.0, alpha=a_fam_rad, fz_n=800.0, gamma=0.0, p_hot_pa=pa, t_s_c=t_opt, t_b_c=t_opt)
        ox8 = tire.evaluate(kappa=k_fam, alpha=0.0, fz_n=800.0, gamma=0.0, p_hot_pa=pa, t_s_c=t_opt, t_b_c=t_opt)
        fy_800_by_p[str(int(pk))] = np.asarray(oy8["Fy"], dtype=float)
        fx_800_by_p[str(int(pk))] = np.asarray(ox8["Fx"], dtype=float)
        mu_y_800_by_p.append(float(np.max(np.abs(oy8["Fy"])) / 800.0))
        ca_800_by_p.append(float(ca_arr[int(np.argmin(np.abs(fz_sweep - 800.0)))]))

    # 4. Combined-slip 2D maps at Fz = 800 N
    a_res_deg = np.linspace(-16.0, 16.0, 65)
    k_res = np.linspace(-0.22, 0.22, 45)
    A_res, K_res = np.meshgrid(np.deg2rad(a_res_deg), k_res, indexing="xy")
    out_res_800 = tire.evaluate(
        kappa=K_res, alpha=A_res, fz_n=800.0, gamma=0.0,
        p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt,
    )
    dfy_pinn_map = np.asarray(out_res_800["dFy_pinn"], dtype=float)
    dfx_pinn_map = np.asarray(out_res_800["dFx_pinn"], dtype=float)
    fy_2d_map = np.asarray(out_res_800["Fy"], dtype=float)
    fx_2d_map = np.asarray(out_res_800["Fx"], dtype=float)
    mz_2d_map = np.asarray(out_res_800["Mz"], dtype=float)
    fres_2d_map = np.hypot(fx_2d_map, fy_2d_map)
    mu_res_2d_map = fres_2d_map / 800.0

    # 5. Friction ellipses across gamma, slip rings, and Fz
    theta_ring = np.linspace(0.0, 2.0 * np.pi, 145)
    ellipses_ring: Dict[str, Dict[str, np.ndarray]] = {}
    for frac, lbl in [(0.45, "45% Slip"), (0.75, "75% Slip"), (1.00, "100% Peak Ring"), (1.35, "135% Post-Peak")]:
        ek = (0.12 * frac) * np.cos(theta_ring)
        ea = np.deg2rad((10.0 * frac) * np.sin(theta_ring))
        oe = tire.evaluate(kappa=ek, alpha=ea, fz_n=800.0, gamma=math.radians(-1.5), p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        ellipses_ring[lbl] = {"fx": np.asarray(oe["Fx"], dtype=float), "fy": np.asarray(oe["Fy"], dtype=float)}

    ellipses_gamma: Dict[str, Dict[str, np.ndarray]] = {}
    for g_deg in (0.0, -1.5, -3.0, -4.5):
        ek = 0.12 * np.cos(theta_ring)
        ea = np.deg2rad(10.0 * np.sin(theta_ring))
        oe = tire.evaluate(kappa=ek, alpha=ea, fz_n=800.0, gamma=math.radians(g_deg), p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        ellipses_gamma[f"{g_deg:.1f}"] = {"fx": np.asarray(oe["Fx"], dtype=float), "fy": np.asarray(oe["Fy"], dtype=float)}

    ellipses_fz: Dict[str, Dict[str, np.ndarray]] = {}
    for fz_v in (400.0, 600.0, 800.0, 1000.0, 1200.0):
        ek = 0.12 * np.cos(theta_ring)
        ea = np.deg2rad(10.0 * np.sin(theta_ring))
        oe = tire.evaluate(kappa=ek, alpha=ea, fz_n=fz_v, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        ellipses_fz[str(int(fz_v))] = {"fx": np.asarray(oe["Fx"], dtype=float), "fy": np.asarray(oe["Fy"], dtype=float)}

    # Polar anisotropy mu_res(theta) across Fz in {400, 800, 1200}
    theta_polar_deg = np.linspace(0.0, 360.0, 73)
    theta_polar_rad = np.deg2rad(theta_polar_deg)
    polar_mu_by_fz: Dict[str, np.ndarray] = {}
    for fz_v in (400.0, 800.0, 1200.0):
        ek = 0.12 * np.cos(theta_polar_rad)
        ea = np.deg2rad(10.0 * np.sin(theta_polar_rad))
        op = tire.evaluate(kappa=ek, alpha=ea, fz_n=fz_v, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        polar_mu_by_fz[str(int(fz_v))] = np.hypot(np.asarray(op["Fx"]), np.asarray(op["Fy"])) / fz_v

    # Camber sweep & camber load sensitivity
    gamma_sweep = np.linspace(-5.0, 1.0, 25)
    peak_fy_by_gamma_fz: Dict[str, np.ndarray] = {}
    peak_fx_by_gamma_fz: Dict[str, np.ndarray] = {}
    for fz_v in (400.0, 800.0, 1200.0):
        pfy_l, pfx_l = [], []
        for g_d in gamma_sweep:
            oy = tire.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=fz_v, gamma=math.radians(float(g_d)), p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
            ox = tire.evaluate(kappa=k_fine, alpha=0.0, fz_n=fz_v, gamma=math.radians(float(g_d)), p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
            pfy_l.append(float(np.max(np.abs(oy["Fy"]))))
            pfx_l.append(float(np.max(np.abs(ox["Fx"]))))
        peak_fy_by_gamma_fz[str(int(fz_v))] = np.array(pfy_l, dtype=float)
        peak_fx_by_gamma_fz[str(int(fz_v))] = np.array(pfx_l, dtype=float)

    mu_y_camber_fz: Dict[str, np.ndarray] = {}
    mu_res_camber_fz: Dict[str, np.ndarray] = {}
    for g_d in (0.0, -2.0, -4.0):
        my_l, mr_l = [], []
        g_r = math.radians(g_d)
        for fz in fz_sweep:
            oy = tire.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=float(fz), gamma=g_r, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
            oc = tire.evaluate(kappa=0.08, alpha=a_fine_rad, fz_n=float(fz), gamma=g_r, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
            my_l.append(float(np.max(np.abs(oy["Fy"])) / fz))
            mr_l.append(float(np.max(np.hypot(oc["Fx"], oc["Fy"])) / fz))
        mu_y_camber_fz[f"{int(g_d)}"] = np.array(my_l, dtype=float)
        mu_res_camber_fz[f"{int(g_d)}"] = np.array(mr_l, dtype=float)

    # 6. Pneumatic trail, Mz, warning lead, and combined Mz
    a_tp_deg = np.linspace(0.5, 16.0, 63)
    a_tp_rad = np.deg2rad(a_tp_deg)
    tp_by_fz: Dict[str, Dict[str, Any]] = {}
    for fz_v in (400.0, 800.0, 1200.0):
        o_tp = tire.evaluate(kappa=0.0, alpha=a_tp_rad, fz_n=fz_v, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        fy_v = np.asarray(o_tp["Fy"], dtype=float)
        mz_v = np.asarray(o_tp["Mz"], dtype=float)
        tp_mm = -mz_v / np.maximum(np.abs(fy_v), 15.0) * 1000.0
        idx_pk_fy = int(np.argmax(fy_v))
        idx_pk_mz = int(np.argmax(np.abs(mz_v)))
        tp_by_fz[str(int(fz_v))] = {
            "tp_mm": tp_mm,
            "mz_nm": mz_v,
            "a_pk_fy": float(a_tp_deg[idx_pk_fy]),
            "tp_pk_fy": float(tp_mm[idx_pk_fy]),
            "a_pk_mz": float(a_tp_deg[idx_pk_mz]),
            "tp_pk_mz": float(tp_mm[idx_pk_mz]),
            "peak_mz": float(np.max(np.abs(mz_v))),
        }

    mz_fam: Dict[str, np.ndarray] = {}
    for fz_v in (400.0, 600.0, 800.0, 1000.0, 1200.0):
        om = tire.evaluate(kappa=0.0, alpha=a_fam_rad, fz_n=fz_v, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        mz_fam[str(int(fz_v))] = np.asarray(om["Mz"], dtype=float)

    warn_lead_deg, peak_mz_sweep = [], []
    for fz in fz_sweep:
        ow = tire.evaluate(kappa=0.0, alpha=a_tp_rad, fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        fy_w = np.asarray(ow["Fy"], dtype=float)
        mz_w = np.asarray(ow["Mz"], dtype=float)
        warn_lead_deg.append(float(a_tp_deg[int(np.argmax(fy_w))] - a_tp_deg[int(np.argmax(np.abs(mz_w)))]))
        peak_mz_sweep.append(float(np.max(np.abs(mz_w))))

    mz_comb_800: Dict[str, np.ndarray] = {}
    for kv in (-0.12, -0.06, 0.0, 0.06, 0.12):
        ocm = tire.evaluate(kappa=kv, alpha=a_fam_rad, fz_n=800.0, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        mz_comb_800[f"{kv:+.2f}"] = np.asarray(ocm["Mz"], dtype=float)

    # 7. Overturning moment Mx, camber thrust, y_cp, footprint geometry & R_e
    mx_by_gamma: Dict[str, np.ndarray] = {}
    fy_by_gamma: Dict[str, np.ndarray] = {}
    ycp_by_gamma: Dict[str, np.ndarray] = {}
    for g_deg in (0.0, -1.5, -3.0, -4.5):
        og = tire.evaluate(
            kappa=0.0, alpha=a_fam_rad, fz_n=800.0, gamma=math.radians(g_deg),
            p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt,
        )
        mx_arr = np.asarray(og["Mx"], dtype=float)
        mx_by_gamma[f"{g_deg:.1f}"] = mx_arr
        fy_by_gamma[f"{g_deg:.1f}"] = np.asarray(og["Fy"], dtype=float)
        ycp_by_gamma[f"{g_deg:.1f}"] = (mx_arr / 800.0) * 1000.0

    re_by_v: Dict[str, np.ndarray] = {}
    for v_ms in (5.0, 15.0, 25.0, 35.0):
        geom = tire.core.compute_footprint_geometry(fz_n=fz_sweep, p_hot_pa=p0_pa, omega_rads=v_ms / tire.core.r0)
        re_by_v[f"{int(v_ms)}"] = np.asarray(geom["R_e"], dtype=float) * 1000.0

    geom_by_p: Dict[str, Dict[str, np.ndarray]] = {}
    for pk in (68.0, 83.0, 98.0):
        geom = tire.core.compute_footprint_geometry(fz_n=fz_sweep, p_hot_pa=pk * 1000.0, omega_rads=18.0 / tire.core.r0)
        r_om = np.asarray(geom["R_omega"], dtype=float)
        rho_z = np.asarray(geom["rho_z"], dtype=float)
        a_cp = np.sqrt(np.maximum(2.0 * r_om * rho_z - rho_z ** 2, 0.0))
        geom_by_p[str(int(pk))] = {
            "a_cp_mm": a_cp * 1000.0,
            "rho_z_mm": rho_z * 1000.0,
            "R_l_mm": np.asarray(geom["R_l"], dtype=float) * 1000.0,
            "R_e_mm": np.asarray(geom["R_e"], dtype=float) * 1000.0,
        }

    tp_2deg_sweep = []
    for fz in fz_sweep:
        o2 = tire.evaluate(kappa=0.0, alpha=math.radians(2.0), fz_n=float(fz), gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
        tp_2deg_sweep.append(float(-o2["Mz"] / max(abs(float(o2["Fy"])), 10.0) * 1000.0))

    # 8. Transient relaxation, step-steer, Bode, and slalom
    v_sweep = np.linspace(5.0, 35.0, 31)
    tau_by_fz: Dict[str, np.ndarray] = {}
    fc_by_fz: Dict[str, np.ndarray] = {}
    phase_2hz_by_fz: Dict[str, np.ndarray] = {}
    phase_35hz_by_fz: Dict[str, np.ndarray] = {}
    for fz_v in (400.0, 800.0, 1200.0):
        _, sa_v = tire.core.compute_relaxation_lengths(fz_v, p0_pa)
        v_eff = np.sqrt(v_sweep ** 2 + float(tire.core.v_low) ** 2)
        tau_s = float(sa_v) / v_eff
        tau_by_fz[str(int(fz_v))] = tau_s * 1000.0
        fc_by_fz[str(int(fz_v))] = 1.0 / (2.0 * math.pi * tau_s)
        phase_2hz_by_fz[str(int(fz_v))] = -np.rad2deg(np.arctan(2.0 * math.pi * 2.0 * tau_s))
        phase_35hz_by_fz[str(int(fz_v))] = -np.rad2deg(np.arctan(2.0 * math.pi * 3.5 * tau_s))

    step_by_v = {str(int(v)): _simulate_step_steer(tire, float(v), 800.0) for v in (8, 14, 20, 28)}
    step_by_fz = {str(int(fz)): _simulate_step_steer(tire, 15.0, float(fz)) for fz in (400, 800, 1200)}
    slalom_by_v = {str(int(v)): _simulate_slalom(tire, float(v), freq_hz=2.0) for v in (8, 15, 25)}

    freq_bode = np.logspace(-0.7, 1.5, 80)  # 0.2 Hz to 31.6 Hz
    _, sa_800 = tire.core.compute_relaxation_lengths(800.0, p0_pa)
    bode_by_v: Dict[str, Dict[str, np.ndarray]] = {}
    for v_ms in (6.0, 12.0, 18.0, 25.0, 32.0):
        v_eff = math.sqrt(v_ms ** 2 + float(tire.core.v_low) ** 2)
        tau_s = float(sa_800) / v_eff
        w = 2.0 * math.pi * freq_bode
        mag_lin = 1.0 / np.sqrt(1.0 + (w * tau_s) ** 2)
        mag_db = 20.0 * np.log10(mag_lin)
        ph_deg = -np.rad2deg(np.arctan(w * tau_s))
        bode_by_v[f"{int(v_ms)}"] = {"mag_db": mag_db, "mag_lin": mag_lin, "ph_deg": ph_deg}

    # 9. Thermal & Pressure Maps + Passivity Audit
    ts_grid = np.linspace(15.0, 115.0, 51)
    ph_grid_kpa = np.linspace(55.0, 110.0, 45)
    TS_g, PH_g = np.meshgrid(ts_grid, ph_grid_kpa, indexing="xy")
    a_pk_800_rad = math.radians(float(a_fam_deg[int(np.argmax(fy_fam["750"]))]))
    o_th_2d = tire.evaluate(
        kappa=0.0, alpha=a_pk_800_rad, fz_n=800.0, gamma=0.0,
        p_hot_pa=PH_g * 1000.0, t_s_c=TS_g, t_b_c=0.88 * TS_g,
    )
    mu_therm_2d = np.asarray(o_th_2d["Fy"], dtype=float) / 800.0
    mu_therm_1d = np.asarray(tire.thermo.grip_multiplier(ts_grid, lambda_therm=1.0), dtype=float)

    ca_p_2d = tire.evaluate(kappa=0.0, alpha=da, fz_n=800.0, gamma=0.0, p_hot_pa=PH_g * 1000.0, t_s_c=TS_g, t_b_c=TS_g)
    ca_m_2d = tire.evaluate(kappa=0.0, alpha=-da, fz_n=800.0, gamma=0.0, p_hot_pa=PH_g * 1000.0, t_s_c=TS_g, t_b_c=TS_g)
    ca_therm_2d = (np.asarray(ca_p_2d["Fy"]) - np.asarray(ca_m_2d["Fy"])) / 0.5

    vcx_audit = 18.0
    v_sx_2d = -K_res * vcx_audit
    v_sy_2d = -np.tan(A_res) * vcx_audit
    o_pass_2d = tire.evaluate(
        kappa=K_res, alpha=A_res, fz_n=800.0, gamma=-0.025,
        p_hot_pa=p0_pa, t_s_c=65.0, t_b_c=60.0, v_cx_ms=vcx_audit,
    )
    p_diss_kw_map = -(np.asarray(o_pass_2d["Fx"]) * v_sx_2d + np.asarray(o_pass_2d["Fy"]) * v_sy_2d) / 1000.0

    al_grid_5 = np.linspace(-0.32, 0.32, 41)
    kp_grid_5 = np.linspace(-0.28, 0.28, 41)
    fz_grid_5 = np.array([200.0, 500.0, 800.0, 1100.0, 1400.0], dtype=float)
    AL5, KP5, FZ5 = np.meshgrid(al_grid_5, kp_grid_5, fz_grid_5, indexing="ij")
    res_pass_5 = tire.evaluate(
        kappa=KP5, alpha=AL5, fz_n=FZ5, gamma=-0.025,
        p_hot_pa=p0_pa, t_s_c=65.0, t_b_c=60.0, v_cx_ms=vcx_audit,
    )
    pwr_slip_5 = (
        np.asarray(res_pass_5["Fx"], dtype=float) * (-KP5 * vcx_audit)
        + np.asarray(res_pass_5["Fy"], dtype=float) * (-np.tan(AL5) * vcx_audit)
    )
    passivity_total = int(pwr_slip_5.size)
    passivity_ok = int(np.sum(pwr_slip_5 <= 1e-6))
    max_passivity_violation_w = float(max(0.0, float(np.max(pwr_slip_5))))
    p_diss_5_kw = -pwr_slip_5.ravel() / 1000.0
    pdiss_hist, pdiss_edges = np.histogram(p_diss_5_kw, bins=np.linspace(0.0, float(np.percentile(p_diss_5_kw, 99.5)), 45), density=True)

    # Zero-load gate sweep Fz = 0.5..50 N
    fz_zlg = np.linspace(0.5, 50.0, 40)
    o_zlg_y = tire.evaluate(kappa=0.0, alpha=math.radians(6.0), fz_n=fz_zlg, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
    o_zlg_x = tire.evaluate(kappa=0.10, alpha=0.0, fz_n=fz_zlg, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)

    warmup = _simulate_autocross_warmup(tire, duration_s=90.0, t_init_c=22.0, p_cold_pa=76000.0)
    warmup_by_tinit = {
        str(ti): _simulate_autocross_warmup(tire, duration_s=90.0, t_init_c=float(ti), p_cold_pa=76000.0)
        for ti in (20, 35, 50)
    }
    warmup_p68 = _simulate_autocross_warmup(tire, duration_s=90.0, t_init_c=22.0, p_cold_pa=68000.0)
    warmup_p83 = _simulate_autocross_warmup(tire, duration_s=90.0, t_init_c=22.0, p_cold_pa=83000.0)

    o_800_y = tire.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=800.0, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
    o_800_x = tire.evaluate(kappa=k_fine, alpha=0.0, fz_n=800.0, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
    o_800_fam = tire.evaluate(kappa=0.0, alpha=a_fam_rad, fz_n=800.0, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
    o_800_mf = tire_mf.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=800.0, gamma=0.0, p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
    o_800_g2 = tire.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=800.0, gamma=math.radians(-2.0), p_hot_pa=p0_pa, t_s_c=t_opt, t_b_c=t_opt)
    o_800_t40 = tire.evaluate(kappa=0.0, alpha=a_fine_rad, fz_n=800.0, gamma=0.0, p_hot_pa=p0_pa, t_s_c=40.0, t_b_c=40.0)
    idx_800 = int(np.argmin(np.abs(fz_sweep - 800.0)))

    return {
        "compound": compound_label,
        "tire_id": tire.config.tire_id,
        "p0_kpa": p0_pa / 1000.0,
        "t_opt_c": t_opt,
        "r0_mm": float(tire.core.r0 * 1000.0),
        "k_z0_kn_m": float(tire.core.k_z0 / 1000.0),
        "ttc": ttc_cal,
        "a_fam_deg": a_fam_deg,
        "k_fam": k_fam,
        "fy_fam": fy_fam,
        "fx_fam": fx_fam,
        "fy_800_fam": np.asarray(o_800_fam["Fy"], dtype=float),
        "fz_sweep": fz_sweep,
        "mu_y_peak": np.array(mu_y_peak, dtype=float),
        "mu_x_peak": np.array(mu_x_peak, dtype=float),
        "mu_y_mf": np.array(mu_y_mf, dtype=float),
        "c_alpha_n_deg": np.array(c_alpha_n_deg, dtype=float),
        "c_kappa_kn": np.array(c_kappa_kn, dtype=float),
        "sigma_a_sweep": np.array(sigma_a_sweep, dtype=float),
        "sigma_k_sweep": np.array(sigma_k_sweep, dtype=float),
        "bw_a_18ms": np.array(bw_a_18ms, dtype=float),
        "p_sweep_kpa": p_sweep_kpa,
        "c_alpha_by_p": c_alpha_by_p,
        "c_kappa_by_p": c_kappa_by_p,
        "sigma_a_by_p": sigma_a_by_p,
        "sigma_k_by_p": sigma_k_by_p,
        "fy_800_by_p": fy_800_by_p,
        "fx_800_by_p": fx_800_by_p,
        "mu_y_800_by_p": mu_y_800_by_p,
        "ca_800_by_p": ca_800_by_p,
        "a_res_deg": a_res_deg,
        "k_res": k_res,
        "dfy_pinn_map": dfy_pinn_map,
        "dfx_pinn_map": dfx_pinn_map,
        "fy_2d_map": fy_2d_map,
        "fx_2d_map": fx_2d_map,
        "mz_2d_map": mz_2d_map,
        "fres_2d_map": fres_2d_map,
        "mu_res_2d_map": mu_res_2d_map,
        "ellipses_ring": ellipses_ring,
        "ellipses_gamma": ellipses_gamma,
        "ellipses_fz": ellipses_fz,
        "theta_polar_deg": theta_polar_deg,
        "polar_mu_by_fz": polar_mu_by_fz,
        "gamma_sweep": gamma_sweep,
        "peak_fy_by_gamma_fz": peak_fy_by_gamma_fz,
        "peak_fx_by_gamma_fz": peak_fx_by_gamma_fz,
        "mu_y_camber_fz": mu_y_camber_fz,
        "mu_res_camber_fz": mu_res_camber_fz,
        "a_tp_deg": a_tp_deg,
        "tp_by_fz": tp_by_fz,
        "mz_fam": mz_fam,
        "warn_lead_deg": np.array(warn_lead_deg, dtype=float),
        "peak_mz_sweep": np.array(peak_mz_sweep, dtype=float),
        "mz_comb_800": mz_comb_800,
        "mx_by_gamma": mx_by_gamma,
        "fy_by_gamma": fy_by_gamma,
        "ycp_by_gamma": ycp_by_gamma,
        "re_by_v": re_by_v,
        "geom_by_p": geom_by_p,
        "tp_2deg_sweep": np.array(tp_2deg_sweep, dtype=float),
        "v_sweep": v_sweep,
        "tau_by_fz": tau_by_fz,
        "fc_by_fz": fc_by_fz,
        "phase_2hz_by_fz": phase_2hz_by_fz,
        "phase_35hz_by_fz": phase_35hz_by_fz,
        "step_by_v": step_by_v,
        "step_by_fz": step_by_fz,
        "slalom_by_v": slalom_by_v,
        "freq_bode": freq_bode,
        "bode_by_v": bode_by_v,
        "ts_grid": ts_grid,
        "ph_grid_kpa": ph_grid_kpa,
        "mu_therm_2d": mu_therm_2d,
        "mu_therm_1d": mu_therm_1d,
        "ca_therm_2d": ca_therm_2d,
        "p_diss_kw_map": p_diss_kw_map,
        "passivity_total": passivity_total,
        "passivity_ok": passivity_ok,
        "max_passivity_violation_w": max_passivity_violation_w,
        "pdiss_hist": pdiss_hist,
        "pdiss_edges": pdiss_edges,
        "fz_zlg": fz_zlg,
        "fy_zlg": np.abs(np.asarray(o_zlg_y["Fy"], dtype=float)),
        "fx_zlg": np.abs(np.asarray(o_zlg_x["Fx"], dtype=float)),
        "warmup": warmup,
        "warmup_by_tinit": warmup_by_tinit,
        "warmup_p68": warmup_p68,
        "warmup_p83": warmup_p83,
        "peak_fy_800": float(np.max(np.abs(o_800_y["Fy"]))),
        "peak_fy_800_mf": float(np.max(np.abs(o_800_mf["Fy"]))),
        "peak_fy_800_g2": float(np.max(np.abs(o_800_g2["Fy"]))),
        "peak_fy_800_t40": float(np.max(np.abs(o_800_t40["Fy"]))),
        "peak_fx_800": float(np.max(np.abs(o_800_x["Fx"]))),
        "peak_mz_800": float(np.max(np.abs(o_800_y["Mz"]))),
        "mu_y_800": float(np.max(np.abs(o_800_y["Fy"])) / 800.0),
        "mu_x_800": float(np.max(np.abs(o_800_x["Fx"])) / 800.0),
        "c_alpha_800": float(c_alpha_n_deg[idx_800]),
        "sigma_a_800": float(sigma_a_sweep[idx_800]),
    }


def _build_01_pure_slip(
    td: Dict[str, Any],
    compound_dir: Path,
    domain: str,
    prefix: str,
    cfg_ref: str,
    round_lbl: str,
    schema: Dict[str, Any],
    built: List[Dict[str, Any]],
) -> None:
    sub = "01_pure_slip_and_stiffness"
    sdir = compound_dir / sub
    c_name = td["compound"]
    src = f"UniversalHybridTire ({c_name}, {round_lbl})"
    ttc = td["ttc"]
    tr, va = ttc["train"], ttc["val"]
    sa_c = _r(ttc["sa_curve"], 3)
    a_deg = _r(td["a_fam_deg"], 3)
    k_fam = _r(td["k_fam"], 4)
    fz_sw = _r(td["fz_sweep"], 1)

    # 1. Calspan PINN vs MF6.2 2x2 Plate
    p1 = _base_meta(
        f"{prefix}_pure_01_calspan_pinn_vs_mf62_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Calspan TTC PINN vs MF6.2 Parity",
        "Measured TTC slices (670 N & 1120 N), full-dataset error density, and Train/Val RMSE",
        f"{round_lbl} | Val R2 {va['pinn_fy_r2']:.4f}", "experimental_ttc", src, cfg_ref,
        {"Val Fy RMSE": f"{va['pinn_fy_rmse']:.1f} N", "Val R2": f"{va['pinn_fy_r2']:.4f}", "p95 |Err|": f"{va['pinn_err_p95']:.1f} N"},
        f"Isolated {c_name} Calspan TTC validation on {va['n']} unseen validation samples.",
    )
    p1["axes"] = {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"}
    p1["layout"] = {"nrows": 2, "ncols": 2}
    p1["panels"] = [
        {
            "title": "(a) Measured TTC Slice at Fz = 670 N (gamma=0 deg, P=82.7 kPa)",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [
                {"name": "TTC Measured", "x": _r(ttc["slices"]["670"]["sa_deg"], 3), "y": _r(ttc["slices"]["670"]["fy_n"], 1), "kind": "scatter", "color": DOSSIER_PALETTE["silver"], "markersize": 3.0, "alpha": 0.65},
                {"name": "MF6.2 Base", "x": sa_c, "y": _r(ttc["curves"]["670"]["fy_mf"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
                {"name": "Universal PINN", "x": sa_c, "y": _r(ttc["curves"]["670"]["fy_pinn"], 1), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.4},
            ],
        },
        {
            "title": "(b) Measured TTC Slice at Fz = 1120 N (gamma=0 deg, P=82.7 kPa)",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [
                {"name": "TTC Measured", "x": _r(ttc["slices"]["1120"]["sa_deg"], 3), "y": _r(ttc["slices"]["1120"]["fy_n"], 1), "kind": "scatter", "color": DOSSIER_PALETTE["silver"], "markersize": 3.0, "alpha": 0.65},
                {"name": "MF6.2 Base", "x": sa_c, "y": _r(ttc["curves"]["1120"]["fy_mf"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
                {"name": "Universal PINN", "x": sa_c, "y": _r(ttc["curves"]["1120"]["fy_pinn"], 1), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.4},
            ],
        },
        {
            "title": "(c) Full-Dataset Residual Density (Fy_pred - Fy_meas)",
            "axes": {"x_label": "Residual Error", "x_unit": "N", "y_label": "Probability Density", "y_unit": "1/N"},
            "series": [
                {"name": f"MF6.2 (RMSE {tr['mf_fy_rmse']:.1f} N)", "kind": "hist", "bin_edges": _r(ttc["bin_edges"], 2), "counts": _r(ttc["hist_mf"], 6), "color": DOSSIER_PALETTE["signal_blue"], "alpha": 0.45},
                {"name": f"PINN (RMSE {tr['pinn_fy_rmse']:.1f} N)", "kind": "hist", "bin_edges": _r(ttc["bin_edges"], 2), "counts": _r(ttc["hist_pinn"], 6), "color": DOSSIER_PALETTE["gold"], "alpha": 0.72},
            ],
        },
        {
            "title": "(d) TTC Parity Summary: MF6.2 Base vs Universal PINN",
            "axes": {"x_label": "Error Metric", "x_unit": "N or N-m", "y_label": "Split", "y_unit": "-", "categories": ["Train Fy RMSE [N]", "Val Fy RMSE [N]", "Val Fy p95 [N]", "Val Mz RMSE [Nm]"]},
            "series": [
                {"name": "MF6.2 Base", "kind": "hbar", "y": [round(tr["mf_fy_rmse"], 2), round(va["mf_fy_rmse"], 2), round(va["mf_err_p95"], 2), round(va["mf_mz_rmse"], 2)], "color": DOSSIER_PALETTE["silver"]},
                {"name": "Universal PINN", "kind": "hbar", "y": [round(tr["pinn_fy_rmse"], 2), round(va["pinn_fy_rmse"], 2), round(va["pinn_err_p95"], 2), round(va["pinn_mz_rmse"], 2)], "color": DOSSIER_PALETTE["gold"]},
            ],
        },
    ]
    _emit(sdir, p1, schema, built)

    # 2. Load Sweep Fy/Fx/mu_y/C_alpha 2x2 Plate
    p2 = _base_meta(
        f"{prefix}_pure_02_load_sweep_fy_fx_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Pure-Slip Force & Load Sensitivity",
        "Pure Fy(alpha), Fx(kappa), normalized mu_y(alpha), and dual-axis C_alpha & mu_y(Fz)",
        f"Peak Fy@800N {td['peak_fy_800']:.0f} N", "calibrated_model", src, cfg_ref,
        {"Peak Fy@800N": f"{td['peak_fy_800']:.0f} N", "Peak Fx@800N": f"{td['peak_fx_800']:.0f} N", "C_alpha@800N": f"{td['c_alpha_800']:.0f} N/deg"},
        f"Load sweep Fz in {{250, 500, 750, 1000, 1250}} N at P0={td['p0_kpa']:.1f} kPa, T_opt={td['t_opt_c']:.1f} C.",
    )
    p2["axes"] = {"x_label": "Slip", "x_unit": "-", "y_label": "Force", "y_unit": "N"}
    p2["layout"] = {"nrows": 2, "ncols": 2}
    fz_vals = [250, 500, 750, 1000, 1250]
    p2["panels"] = [
        {
            "title": "(a) Pure Lateral Force Fy(alpha) Across Normal Load",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [{"name": f"Fz = {fv} N", "x": a_deg, "y": _r(td["fy_fam"][str(fv)], 1), "color": PALETTE_CYCLE[i]} for i, fv in enumerate(fz_vals)],
        },
        {
            "title": "(b) Pure Longitudinal Force Fx(kappa) Across Normal Load",
            "axes": {"x_label": "Slip Ratio kappa", "x_unit": "-", "y_label": "Longitudinal Force Fx", "y_unit": "N"},
            "series": [{"name": f"Fz = {fv} N", "x": k_fam, "y": _r(td["fx_fam"][str(fv)], 1), "color": PALETTE_CYCLE[i]} for i, fv in enumerate(fz_vals)],
        },
        {
            "title": "(c) Normalized Lateral Friction mu_y(alpha) = Fy / Fz",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Normalized mu_y", "y_unit": "-"},
            "series": [{"name": f"Fz = {fv} N", "x": a_deg, "y": _r(td["fy_fam"][str(fv)] / float(fv), 4), "color": PALETTE_CYCLE[i]} for i, fv in enumerate(fz_vals)],
        },
        {
            "title": "(d) Cornering Stiffness C_alpha & Peak Friction mu_y vs Fz",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "C_alpha", "y_unit": "N/deg", "y2_label": "Peak mu_y", "y2_unit": "-"},
            "target_bands": [{"axis": "x", "low": 600.0, "high": 1000.0, "label": "FSG Nominal Load"}],
            "series": [
                {"name": "C_alpha (N/deg)", "x": fz_sw, "y": _r(td["c_alpha_n_deg"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "Peak mu_y (PINN)", "x": fz_sw, "y": _r(td["mu_y_peak"], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3, "secondary_y": True},
                {"name": "Peak mu_y (MF6.2)", "x": fz_sw, "y": _r(td["mu_y_mf"], 4), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
            ],
        },
    ]
    _emit(sdir, p2, schema, built)

    # 3. Pressure Sweep 2x2 Plate
    p3 = _base_meta(
        f"{prefix}_pure_03_pressure_sweep_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Inflation Pressure Sensitivity (68-98 kPa)",
        "Fy(alpha), Fx(kappa), C_alpha(Fz), and dual-axis mu_y & C_alpha vs hot pressure",
        f"P0 = {td['p0_kpa']:.1f} kPa", "calibrated_model", src, cfg_ref,
        {"mu_y@68kPa": f"{td['mu_y_800_by_p'][0]:.3f}", "mu_y@83kPa": f"{td['mu_y_800_by_p'][2]:.3f}", "mu_y@98kPa": f"{td['mu_y_800_by_p'][4]:.3f}"},
        "Evaluated at T_opt across P in {68, 76, 83, 90, 98} kPa.",
    )
    p3["axes"] = {"x_label": "Pressure / Slip", "x_unit": "-", "y_label": "Force / Stiffness", "y_unit": "-"}
    p3["layout"] = {"nrows": 2, "ncols": 2}
    p_vals = [68, 76, 83, 90, 98]
    p3["panels"] = [
        {
            "title": "(a) Fy(alpha) at Fz = 800 N Across Hot Pressure",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [{"name": f"P = {pv} kPa", "x": a_deg, "y": _r(td["fy_800_by_p"][str(pv)], 1), "color": PALETTE_CYCLE[i]} for i, pv in enumerate(p_vals)],
        },
        {
            "title": "(b) Fx(kappa) at Fz = 800 N Across Hot Pressure",
            "axes": {"x_label": "Slip Ratio kappa", "x_unit": "-", "y_label": "Longitudinal Force Fx", "y_unit": "N"},
            "series": [{"name": f"P = {pv} kPa", "x": k_fam, "y": _r(td["fx_800_by_p"][str(pv)], 1), "color": PALETTE_CYCLE[i]} for i, pv in enumerate(p_vals)],
        },
        {
            "title": "(c) Cornering Stiffness C_alpha(Fz) Across Pressure",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "C_alpha", "y_unit": "N/deg"},
            "series": [{"name": f"P = {pv} kPa", "x": fz_sw, "y": _r(td["c_alpha_by_p"][str(pv)], 2), "color": PALETTE_CYCLE[i]} for i, pv in enumerate(p_vals)],
        },
        {
            "title": "(d) Peak mu_y vs C_alpha Across Pressure at Fz = 800 N",
            "axes": {"x_label": "Hot Pressure P", "x_unit": "kPa", "y_label": "Peak mu_y", "y_unit": "-", "y2_label": "C_alpha", "y2_unit": "N/deg"},
            "target_bands": [{"axis": "x", "low": 78.0, "high": 88.0, "label": "Nominal Hot Window"}],
            "series": [
                {"name": "Peak mu_y @800N", "x": p_vals, "y": _r(td["mu_y_800_by_p"], 4), "color": DOSSIER_PALETTE["gold"], "marker": "o", "linewidth": 2.4},
                {"name": "C_alpha @800N", "x": p_vals, "y": _r(td["ca_800_by_p"], 2), "color": DOSSIER_PALETTE["charcoal"], "marker": "s", "linewidth": 2.2, "secondary_y": True},
            ],
        },
    ]
    _emit(sdir, p3, schema, built)

    # 4. TTC Operating Envelope 2D KDE
    p4 = _base_meta(
        f"{prefix}_pure_04_ttc_density_kde", domain, sub, "density_2d_kde",
        f"Hoosier {c_name} ({round_lbl}): TTC Calspan Operating Envelope Density",
        "Bivariate 2D KDE occupancy of slip angle alpha vs normal load Fz in validation dataset",
        f"N = {va['n']} TTC pts", "experimental_ttc", src, cfg_ref,
        {"Val Samples": f"{va['n']}", "Max Fz": f"{float(np.max(ttc['kde_fz_n'])):.0f} N", "Max |alpha|": f"{float(np.max(np.abs(ttc['kde_sa_deg']))):.1f} deg"},
        "Bivariate Gaussian KDE of real Calspan TTC validation sweep coverage.",
        figsize=[14.8, 7.6], cmap="cividis",
    )
    p4["axes"] = {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Normal Load Fz", "y_unit": "N", "z_label": "Sample Density", "z_unit": "-"}
    p4["limits_and_thresholds"] = [
        {"axis": "y", "value": 800.0, "label": "Nominal Load 800 N", "color": DOSSIER_PALETTE["gold_dark"], "linestyle": "--"},
        {"axis": "x", "value": -12.0, "label": "TTC Sweep Limit", "color": DOSSIER_PALETTE["red_limit"], "linestyle": ":"},
        {"axis": "x", "value": 12.0, "label": "TTC Sweep Limit", "color": DOSSIER_PALETTE["red_limit"], "linestyle": ":"},
    ]
    p4["series"] = [{"name": "TTC Val Samples", "x": _r(ttc["kde_sa_deg"], 3), "y": _r(ttc["kde_fz_n"], 1), "show_scatter": True}]
    _emit(sdir, p4, schema, built)

    # 5. Stiffness Curvature Trade (6 parametric curves on dual-axis)
    p5 = _base_meta(
        f"{prefix}_pure_05_stiffness_curvature_trade", domain, sub, "multi_line",
        f"Hoosier {c_name} ({round_lbl}): Cornering & Longitudinal Stiffness Trade",
        "C_alpha(Fz) [solid] and C_kappa(Fz) [dashed, right axis] across P in {68, 83, 98} kPa",
        f"C_alpha@800N {td['c_alpha_800']:.0f} N/deg", "calibrated_model", src, cfg_ref,
        {"C_alpha@800N": f"{td['c_alpha_800']:.1f} N/deg", "C_kappa@800N": f"{td['c_kappa_kn'][12]:.1f} kN", "Ratio Ck/Ca": f"{(td['c_kappa_kn'][12]*1000.0)/max(td['c_alpha_800']*57.2958,1e-6):.2f}"},
        "Parametric stiffness coupling across load and inflation pressure.",
        figsize=[14.8, 7.2],
    )
    p5["axes"] = {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Cornering Stiffness C_alpha", "y_unit": "N/deg", "y2_label": "Longitudinal Stiffness C_kappa", "y2_unit": "kN"}
    p5["regime_zones"] = [
        {"axis": "x", "low": 200.0, "high": 600.0, "banner": "Inside Wheel / Light Load (<600 N)", "color": DOSSIER_PALETTE["signal_blue"], "alpha": 0.08, "text_color": DOSSIER_PALETTE["tech_blue"]},
        {"axis": "x", "low": 600.0, "high": 1000.0, "banner": "FSG Nominal Cornering Band (600-1000 N)", "color": DOSSIER_PALETTE["green_valid"], "alpha": 0.11, "text_color": DOSSIER_PALETTE["green_valid"]},
        {"axis": "x", "low": 1000.0, "high": 1500.0, "banner": "High-Load (>1000 N)", "color": DOSSIER_PALETTE["amber"], "alpha": 0.09, "text_color": DOSSIER_PALETTE["gold_dark"]},
    ]
    ca_400 = float(td["c_alpha_by_p"]["83"][4])
    ca_800 = float(td["c_alpha_by_p"]["83"][12])
    ck_800 = float(td["c_kappa_by_p"]["83"][12])
    ca_1200_68 = float(td["c_alpha_by_p"]["68"][20])
    ca_1200_98 = float(td["c_alpha_by_p"]["98"][20])
    dp_pct = 100.0 * (ca_1200_68 - ca_1200_98) / max(ca_1200_98, 1e-6)
    p5["design_points"] = [
        {"x": 400.0, "y": round(ca_400, 1), "label": f"Inside Wheel 400N: {ca_400:.0f} N/deg", "marker": "o", "color": DOSSIER_PALETTE["signal_blue"], "xytext": [10, -24], "ha": "left", "va": "top"},
        {"x": 800.0, "y": round(ca_800, 1), "label": f"800N Nominal (83kPa): {ca_800:.0f} N/deg | Ck={ck_800:.1f} kN", "marker": "*", "color": DOSSIER_PALETTE["gold_bright"], "xytext": [12, -26], "ha": "left", "va": "top"},
        {"x": 1200.0, "y": round(ca_1200_68, 1), "label": f"1200N (68 vs 98kPa): +{dp_pct:.1f}% C_alpha", "marker": "D", "color": DOSSIER_PALETTE["charcoal"], "xytext": [-12, 14], "ha": "right", "va": "bottom"},
    ]
    p5["series"] = [
        {"name": "C_alpha @ 68 kPa", "x": fz_sw, "y": _r(td["c_alpha_by_p"]["68"], 2), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.2},
        {"name": "C_alpha @ 83 kPa", "x": fz_sw, "y": _r(td["c_alpha_by_p"]["83"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.5},
        {"name": "C_alpha @ 98 kPa", "x": fz_sw, "y": _r(td["c_alpha_by_p"]["98"], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.2},
        {"name": "C_kappa @ 68 kPa", "x": fz_sw, "y": _r(td["c_kappa_by_p"]["68"], 2), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8, "secondary_y": True},
        {"name": "C_kappa @ 83 kPa", "x": fz_sw, "y": _r(td["c_kappa_by_p"]["83"], 2), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 2.0, "secondary_y": True},
        {"name": "C_kappa @ 98 kPa", "x": fz_sw, "y": _r(td["c_kappa_by_p"]["98"], 2), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.8, "secondary_y": True},
    ]
    _emit(sdir, p5, schema, built)


def _build_02_combined_camber(
    td: Dict[str, Any],
    compound_dir: Path,
    domain: str,
    prefix: str,
    cfg_ref: str,
    round_lbl: str,
    schema: Dict[str, Any],
    built: List[Dict[str, Any]],
) -> None:
    sub = "02_combined_slip_and_camber"
    sdir = compound_dir / sub
    c_name = td["compound"]
    src = f"UniversalHybridTire ({c_name}, {round_lbl})"
    ar = _r(td["a_res_deg"], 3)
    kr = _r(td["k_res"], 4)
    fz_sw = _r(td["fz_sweep"], 1)

    # 1. PINN 2D Residual Plate
    p1 = _base_meta(
        f"{prefix}_comb_01_pinn_residual_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): 2D PINN Residual & Combined Force Map (Fz=800 N)",
        "Bounded 2x64 tanh PINN corrections dFy_pinn, dFx_pinn, resultant F_res, and kappa slices",
        f"Max |dFy| {float(np.max(np.abs(td['dfy_pinn_map']))):.0f} N", "calibrated_model", src, cfg_ref,
        {"Max |dFy|": f"{float(np.max(np.abs(td['dfy_pinn_map']))):.1f} N", "Max |dFx|": f"{float(np.max(np.abs(td['dfx_pinn_map']))):.1f} N", "Max F_res": f"{float(np.max(td['fres_2d_map'])):.0f} N"},
        "PINN residual is zero-load gated and bounded on the 2D (alpha, kappa) slip domain.",
        cmap="RdBu_r",
    )
    p1["axes"] = {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-"}
    p1["layout"] = {"nrows": 2, "ncols": 2}
    # Extract 1D dFy slices at kappa = 0, 0.05, 0.10, 0.15, 0.20
    k_arr = td["k_res"]
    k_slices = [0.0, 0.05, 0.10, 0.15, 0.20]
    p1["panels"] = [
        {
            "title": "(a) PINN Lateral Residual dFy_pinn(alpha, kappa) [N]",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "dFy_pinn", "z_unit": "N"},
            "cmap": "RdBu_r",
            "series": [{"name": "dFy_pinn", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["dfy_pinn_map"], 2)}],
        },
        {
            "title": "(b) PINN Longitudinal Residual dFx_pinn(alpha, kappa) [N]",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "dFx_pinn", "z_unit": "N"},
            "cmap": "RdBu_r",
            "series": [{"name": "dFx_pinn", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["dfx_pinn_map"], 2)}],
        },
        {
            "title": "(c) Combined Resultant Force F_res = sqrt(Fx^2 + Fy^2) [N]",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "F_res", "z_unit": "N"},
            "cmap": "cividis",
            "series": [{"name": "F_res", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["fres_2d_map"], 1)}],
        },
        {
            "title": "(d) dFy_pinn(alpha) Slices Across Slip Ratio kappa",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "dFy_pinn", "y_unit": "N"},
            "series": [
                {"name": f"kappa = {kv:.2f}", "x": ar, "y": _r(td["dfy_pinn_map"][int(np.argmin(np.abs(k_arr - kv))), :], 2), "color": PALETTE_CYCLE[i]}
                for i, kv in enumerate(k_slices)
            ],
        },
    ]
    _emit(sdir, p1, schema, built)

    # 2. Friction Ellipse & Camber 2x2 Plate
    p2 = _base_meta(
        f"{prefix}_comb_02_friction_ellipse_camber_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Combined Friction Ellipse & Camber Coupling",
        "Ellipses across camber gamma, slip utilization rings, normal load Fz, and Peak Fy/Fx vs gamma",
        "Fz=800 N | gamma -4.5..0 deg", "calibrated_model", src, cfg_ref,
        {"Peak Fy@0deg": f"{td['peak_fy_by_gamma_fz']['800'][20]:.0f} N", "Peak Fy@-4deg": f"{td['peak_fy_by_gamma_fz']['800'][4]:.0f} N", "Peak Fx@800N": f"{td['peak_fx_800']:.0f} N"},
        "Combined-slip friction ellipses evaluated on 145-point angular slip rings.",
    )
    p2["axes"] = {"x_label": "Fx", "x_unit": "N", "y_label": "Fy", "y_unit": "N"}
    p2["layout"] = {"nrows": 2, "ncols": 2}
    p2["panels"] = [
        {
            "title": "(a) Friction Ellipse Across Camber gamma (Fz = 800 N)",
            "axes": {"x_label": "Longitudinal Force Fx", "x_unit": "N", "y_label": "Lateral Force Fy", "y_unit": "N", "equal_aspect": True},
            "series": [
                {"name": f"gamma = {gd} deg", "kind": "polygon", "x": _r(td["ellipses_gamma"][gd]["fx"], 1), "y": _r(td["ellipses_gamma"][gd]["fy"], 1), "color": PALETTE_CYCLE[i]}
                for i, gd in enumerate(["0.0", "-1.5", "-3.0", "-4.5"])
            ],
        },
        {
            "title": "(b) Friction Ellipse Across Slip Utilization Rings (gamma = -1.5 deg)",
            "axes": {"x_label": "Longitudinal Force Fx", "x_unit": "N", "y_label": "Lateral Force Fy", "y_unit": "N", "equal_aspect": True},
            "series": [
                {"name": lbl, "kind": "polygon", "x": _r(td["ellipses_ring"][lbl]["fx"], 1), "y": _r(td["ellipses_ring"][lbl]["fy"], 1), "color": PALETTE_CYCLE[i]}
                for i, lbl in enumerate(["45% Slip", "75% Slip", "100% Peak Ring", "135% Post-Peak"])
            ],
        },
        {
            "title": "(c) Friction Ellipse Across Normal Load Fz (gamma = 0 deg)",
            "axes": {"x_label": "Longitudinal Force Fx", "x_unit": "N", "y_label": "Lateral Force Fy", "y_unit": "N", "equal_aspect": True},
            "series": [
                {"name": f"Fz = {fv} N", "kind": "polygon", "x": _r(td["ellipses_fz"][str(fv)]["fx"], 1), "y": _r(td["ellipses_fz"][str(fv)]["fy"], 1), "color": PALETTE_CYCLE[i]}
                for i, fv in enumerate([400, 600, 800, 1000, 1200])
            ],
        },
        {
            "title": "(d) Peak Fy(gamma) & Peak Fx(gamma) Across Normal Load",
            "axes": {"x_label": "Camber Angle gamma", "x_unit": "deg", "y_label": "Peak Lateral Fy", "y_unit": "N", "y2_label": "Peak Longitudinal Fx", "y2_unit": "N"},
            "series": [
                {"name": "Peak Fy @ 400 N", "x": _r(td["gamma_sweep"], 2), "y": _r(td["peak_fy_by_gamma_fz"]["400"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.0},
                {"name": "Peak Fy @ 800 N", "x": _r(td["gamma_sweep"], 2), "y": _r(td["peak_fy_by_gamma_fz"]["800"], 1), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.4},
                {"name": "Peak Fy @ 1200 N", "x": _r(td["gamma_sweep"], 2), "y": _r(td["peak_fy_by_gamma_fz"]["1200"], 1), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.2},
                {"name": "Peak Fx @ 800 N", "x": _r(td["gamma_sweep"], 2), "y": _r(td["peak_fx_by_gamma_fz"]["800"], 1), "color": DOSSIER_PALETTE["green_valid"], "linestyle": "--", "linewidth": 2.0, "secondary_y": True},
            ],
        },
    ]
    _emit(sdir, p2, schema, built)

    # 3. Utilization Contours 2x2 Plate
    p3 = _base_meta(
        f"{prefix}_comb_03_utilization_contours_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Combined Friction Utilization & Roll-Off Contours",
        "Resultant mu_res(alpha, kappa), Fy(alpha, kappa), Fx(alpha, kappa), and braking Fy roll-off",
        f"Max mu_res {float(np.max(td['mu_res_2d_map'])):.3f}", "calibrated_model", src, cfg_ref,
        {"Max mu_res@800N": f"{float(np.max(td['mu_res_2d_map'])):.3f}", "Pure mu_y@800N": f"{td['mu_y_800']:.3f}", "Pure mu_x@800N": f"{td['mu_x_800']:.3f}"},
        "2D combined-slip friction utilization and cosine-bell force roll-off at Fz=800 N.",
        cmap="cividis",
    )
    p3["axes"] = {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-"}
    p3["layout"] = {"nrows": 2, "ncols": 2}
    k_roll = [0.0, 0.04, 0.08, 0.12, 0.16]
    p3["panels"] = [
        {
            "title": "(a) Resultant Friction Utilization mu_res = F_res / Fz",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "mu_res", "z_unit": "-"},
            "cmap": "cividis",
            "series": [{"name": "mu_res", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["mu_res_2d_map"], 3)}],
        },
        {
            "title": "(b) Combined Lateral Force Fy(alpha, kappa) [N]",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "Fy", "z_unit": "N"},
            "cmap": "RdBu_r",
            "series": [{"name": "Fy", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["fy_2d_map"], 1)}],
        },
        {
            "title": "(c) Combined Longitudinal Force Fx(alpha, kappa) [N]",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "Fx", "z_unit": "N"},
            "cmap": "RdBu_r",
            "series": [{"name": "Fx", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["fx_2d_map"], 1)}],
        },
        {
            "title": "(d) Lateral Force Fy(alpha) Roll-Off Under Longitudinal Slip",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [
                {"name": f"kappa = {kv:.2f}", "x": ar, "y": _r(td["fy_2d_map"][int(np.argmin(np.abs(k_arr - kv))), :], 1), "color": PALETTE_CYCLE[i]}
                for i, kv in enumerate(k_roll)
            ],
        },
    ]
    _emit(sdir, p3, schema, built)

    # 4. Polar Anisotropy Rose
    th_deg = _r(td["theta_polar_deg"], 1)
    p4 = _base_meta(
        f"{prefix}_comb_04_polar_anisotropy_rose", domain, sub, "polar_rose",
        f"Hoosier {c_name} ({round_lbl}): Polar Friction Anisotropy mu_res(theta)",
        "Directional grip envelope around 360-deg combined slip ring across Fz in {400, 800, 1200} N",
        "0 deg = Pure Drive | 90 deg = Pure Lat", "calibrated_model", src, cfg_ref,
        {"Max mu@400N": f"{float(np.max(td['polar_mu_by_fz']['400'])):.3f}", "Max mu@800N": f"{float(np.max(td['polar_mu_by_fz']['800'])):.3f}", "Max mu@1200N": f"{float(np.max(td['polar_mu_by_fz']['1200'])):.3f}"},
        "Polar anisotropy between longitudinal traction/braking (0/180 deg) and lateral cornering (90/270 deg).",
        figsize=[14.6, 8.2],
    )
    p4["axes"] = {"x_label": "Slip Ring Angle theta", "x_unit": "deg", "y_label": "Resultant mu_res", "y_unit": "-"}
    p4["series"] = [
        {"name": "Fz = 400 N", "kind": "polygon", "theta_deg": th_deg, "r": _r(td["polar_mu_by_fz"]["400"], 4), "color": DOSSIER_PALETTE["signal_blue"], "alpha": 0.14},
        {"name": "Fz = 800 N", "kind": "polygon", "theta_deg": th_deg, "r": _r(td["polar_mu_by_fz"]["800"], 4), "color": DOSSIER_PALETTE["gold"], "alpha": 0.18},
        {"name": "Fz = 1200 N", "kind": "polygon", "theta_deg": th_deg, "r": _r(td["polar_mu_by_fz"]["1200"], 4), "color": DOSSIER_PALETTE["charcoal"], "alpha": 0.14},
    ]
    _emit(sdir, p4, schema, built)

    # 5. Camber Load Sensitivity (6 curves)
    p5 = _base_meta(
        f"{prefix}_comb_05_camber_load_sensitivity", domain, sub, "multi_line",
        f"Hoosier {c_name} ({round_lbl}): Camber-Induced Load Sensitivity",
        "Pure lateral mu_y(Fz) [solid] and combined kappa=0.08 mu_res(Fz) [dashed] for gamma in {0, -2, -4} deg",
        "Static Camber Trade", "calibrated_model", src, cfg_ref,
        {"mu_y@800N (0 deg)": f"{td['mu_y_camber_fz']['0'][12]:.3f}", "mu_y@800N (-2 deg)": f"{td['mu_y_camber_fz']['-2'][12]:.3f}", "mu_y@800N (-4 deg)": f"{td['mu_y_camber_fz']['-4'][12]:.3f}"},
        "Shows monotonic load sensitivity de-rating and camber grip shift across 200-1500 N.",
        figsize=[14.8, 7.2],
    )
    p5["axes"] = {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Peak Friction Coefficient mu", "y_unit": "-"}
    p5["regime_zones"] = [
        {"axis": "x", "low": 200.0, "high": 600.0, "banner": "Light-Load Peak mu Zone (<600 N)", "color": DOSSIER_PALETTE["signal_blue"], "alpha": 0.08, "text_color": DOSSIER_PALETTE["tech_blue"]},
        {"axis": "x", "low": 600.0, "high": 1000.0, "banner": "FSG Nominal Load Band (600-1000 N)", "color": DOSSIER_PALETTE["green_valid"], "alpha": 0.11, "text_color": DOSSIER_PALETTE["green_valid"]},
        {"axis": "x", "low": 1000.0, "high": 1500.0, "banner": "Heavy-Load De-Rating (>1000 N)", "color": DOSSIER_PALETTE["red_limit"], "alpha": 0.08, "text_color": DOSSIER_PALETTE["red_limit"]},
    ]
    mu_400_g0 = float(td["mu_y_camber_fz"]["0"][4])
    mu_400_g2 = float(td["mu_y_camber_fz"]["-2"][4])
    d_g2_400 = 100.0 * (mu_400_g2 - mu_400_g0) / max(mu_400_g0, 1e-6)
    mu_800_g2 = float(td["mu_y_camber_fz"]["-2"][12])
    mures_800_g2 = float(td["mu_res_camber_fz"]["-2"][12])
    d_comb = 100.0 * (mures_800_g2 - mu_800_g2) / max(mu_800_g2, 1e-6)
    mu_1200_g0 = float(td["mu_y_camber_fz"]["0"][20])
    mu_1200_g4 = float(td["mu_y_camber_fz"]["-4"][20])
    d_g4_1200 = 100.0 * (mu_1200_g4 - mu_1200_g0) / max(mu_1200_g0, 1e-6)
    p5["design_points"] = [
        {"x": 400.0, "y": round(mu_400_g2, 4), "label": f"-2 deg @400N: mu={mu_400_g2:.3f} ({d_g2_400:+.1f}% vs 0 deg)", "marker": "*", "color": DOSSIER_PALETTE["gold_bright"], "xytext": [10, 10], "ha": "left", "va": "bottom"},
        {"x": 800.0, "y": round(mu_800_g2, 4), "label": f"800N (-2 deg): Pure {mu_800_g2:.3f} -> Comb {mures_800_g2:.3f} ({d_comb:+.1f}%)", "marker": "o", "color": DOSSIER_PALETTE["gold"], "xytext": [10, 12], "ha": "left", "va": "bottom"},
        {"x": 1200.0, "y": round(mu_1200_g4, 4), "label": f"-4 deg Penalty @1200N: {d_g4_1200:+.1f}% mu loss", "marker": "v", "color": DOSSIER_PALETTE["red_limit"], "xytext": [-10, -18], "ha": "right", "va": "top"},
    ]
    p5["series"] = [
        {"name": "Pure mu_y (gamma = 0 deg)", "x": fz_sw, "y": _r(td["mu_y_camber_fz"]["0"], 4), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
        {"name": "Pure mu_y (gamma = -2 deg)", "x": fz_sw, "y": _r(td["mu_y_camber_fz"]["-2"], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
        {"name": "Pure mu_y (gamma = -4 deg)", "x": fz_sw, "y": _r(td["mu_y_camber_fz"]["-4"], 4), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.3},
        {"name": "Combined mu_res (gamma = 0 deg)", "x": fz_sw, "y": _r(td["mu_res_camber_fz"]["0"], 4), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.8},
        {"name": "Combined mu_res (gamma = -2 deg)", "x": fz_sw, "y": _r(td["mu_res_camber_fz"]["-2"], 4), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.8},
        {"name": "Combined mu_res (gamma = -4 deg)", "x": fz_sw, "y": _r(td["mu_res_camber_fz"]["-4"], 4), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
    ]
    _emit(sdir, p5, schema, built)


def _build_03_aligning_overturning(
    td: Dict[str, Any],
    compound_dir: Path,
    domain: str,
    prefix: str,
    cfg_ref: str,
    round_lbl: str,
    schema: Dict[str, Any],
    built: List[Dict[str, Any]],
) -> None:
    sub = "03_aligning_and_overturning"
    sdir = compound_dir / sub
    c_name = td["compound"]
    src = f"UniversalHybridTire ({c_name}, {round_lbl})"
    a_deg = _r(td["a_fam_deg"], 3)
    a_tp = _r(td["a_tp_deg"], 3)
    fz_sw = _r(td["fz_sweep"], 1)
    tp800 = td["tp_by_fz"]["800"]

    # 1. Pneumatic Trail & Mz 2x2 Plate
    p1 = _base_meta(
        f"{prefix}_align_01_pneumatic_trail_mz_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Aligning Torque Mz & Pneumatic Trail t_p",
        "Mz(alpha), pneumatic trail t_p(alpha), steering warning lead, and combined-slip trail collapse",
        f"Lead@800N {tp800['a_pk_fy'] - tp800['a_pk_mz']:.1f} deg", "calibrated_model", src, cfg_ref,
        {"Peak |Mz|@800N": f"{tp800['peak_mz']:.1f} Nm", "alpha(Pk Mz)": f"{tp800['a_pk_mz']:.1f} deg", "alpha(Pk Fy)": f"{tp800['a_pk_fy']:.1f} deg"},
        "Pneumatic trail drops to zero near peak Fy, providing natural driver steering feedback lead.",
    )
    p1["axes"] = {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Mz / Trail", "y_unit": "-"}
    p1["layout"] = {"nrows": 2, "ncols": 2}
    p1["panels"] = [
        {
            "title": "(a) Aligning Torque Mz(alpha) Across Normal Load",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Aligning Torque Mz", "y_unit": "N-m"},
            "series": [{"name": f"Fz = {fv} N", "x": a_deg, "y": _r(td["mz_fam"][str(fv)], 2), "color": PALETTE_CYCLE[i]} for i, fv in enumerate([400, 600, 800, 1000, 1200])],
        },
        {
            "title": "(b) Pneumatic Trail t_p = -Mz / Fy Across Fz",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Pneumatic Trail t_p", "y_unit": "mm"},
            "design_points": [
                {"x": round(tp800["a_pk_mz"], 2), "y": round(tp800["tp_pk_mz"], 2), "label": f"Peak Mz @ {tp800['a_pk_mz']:.1f} deg", "color": DOSSIER_PALETTE["gold"]},
                {"x": round(tp800["a_pk_fy"], 2), "y": round(tp800["tp_pk_fy"], 2), "label": f"Peak Fy @ {tp800['a_pk_fy']:.1f} deg", "color": DOSSIER_PALETTE["red_limit"]},
            ],
            "series": [
                {"name": f"Fz = {fv} N", "x": a_tp, "y": _r(td["tp_by_fz"][str(fv)]["tp_mm"], 2), "color": PALETTE_CYCLE[i]}
                for i, fv in enumerate([400, 800, 1200])
            ],
        },
        {
            "title": "(c) Driver Warning Lead (alpha_PkFy - alpha_PkMz) & Peak |Mz| vs Fz",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Warning Lead", "y_unit": "deg", "y2_label": "Peak |Mz|", "y2_unit": "N-m"},
            "series": [
                {"name": "Warning Lead (deg)", "x": fz_sw, "y": _r(td["warn_lead_deg"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "Peak |Mz| (N-m)", "x": fz_sw, "y": _r(td["peak_mz_sweep"], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3, "secondary_y": True},
            ],
        },
        {
            "title": "(d) Combined-Slip Mz(alpha) Collapse Across kappa (Fz = 800 N)",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Aligning Torque Mz", "y_unit": "N-m"},
            "series": [
                {"name": f"kappa = {ks}", "x": a_deg, "y": _r(td["mz_comb_800"][ks], 2), "color": PALETTE_CYCLE[i]}
                for i, ks in enumerate(["-0.12", "-0.06", "+0.00", "+0.06", "+0.12"])
            ],
        },
    ]
    _emit(sdir, p1, schema, built)

    # 2. Overturning Moment & Camber Thrust 2x2 Plate
    p2 = _base_meta(
        f"{prefix}_align_02_overturning_camber_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Overturning Moment Mx, Camber Thrust & R_e",
        "Mx(alpha, gamma), camber thrust Delta Fy, lateral CoP shift y_cp, and effective rolling radius R_e",
        f"R0 = {td['r0_mm']:.1f} mm", "calibrated_model", src, cfg_ref,
        {"Max |Mx|@-4.5deg": f"{float(np.max(np.abs(td['mx_by_gamma']['-4.5']))):.1f} Nm", "Camber Thrust@-4.5deg": f"{float(np.mean(td['fy_by_gamma']['-4.5'] - td['fy_by_gamma']['0.0'])):.1f} N", "R_e@800N,15m/s": f"{td['re_by_v']['15'][12]:.1f} mm"},
        "Overturning moment and camber thrust evaluated at Fz=800 N; R_e evaluated via smooth arctan transition.",
    )
    p2["axes"] = {"x_label": "alpha / Fz", "x_unit": "-", "y_label": "Mx / Fy / R_e", "y_unit": "-"}
    p2["layout"] = {"nrows": 2, "ncols": 2}
    p2["panels"] = [
        {
            "title": "(a) Overturning Moment Mx(alpha) Across Camber (Fz = 800 N)",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Overturning Moment Mx", "y_unit": "N-m"},
            "series": [{"name": f"gamma = {gd} deg", "x": a_deg, "y": _r(td["mx_by_gamma"][gd], 2), "color": PALETTE_CYCLE[i]} for i, gd in enumerate(["0.0", "-1.5", "-3.0", "-4.5"])],
        },
        {
            "title": "(b) Camber Thrust Delta Fy = Fy(gamma) - Fy(0) (Fz = 800 N)",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Camber Thrust Delta Fy", "y_unit": "N"},
            "series": [{"name": f"gamma = {gd} deg", "x": a_deg, "y": _r(td["fy_by_gamma"][gd] - td["fy_by_gamma"]["0.0"], 2), "color": PALETTE_CYCLE[i + 1]} for i, gd in enumerate(["-1.5", "-3.0", "-4.5"])],
        },
        {
            "title": "(c) Lateral Center-of-Pressure Shift y_cp = Mx / Fz [mm]",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral CoP Shift y_cp", "y_unit": "mm"},
            "series": [{"name": f"gamma = {gd} deg", "x": a_deg, "y": _r(td["ycp_by_gamma"][gd], 2), "color": PALETTE_CYCLE[i]} for i, gd in enumerate(["0.0", "-1.5", "-3.0", "-4.5"])],
        },
        {
            "title": "(d) Effective Rolling Radius R_e(Fz, V_cx) Across Speed",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Effective Radius R_e", "y_unit": "mm"},
            "series": [{"name": f"V_cx = {vs} m/s", "x": fz_sw, "y": _r(td["re_by_v"][vs], 3), "color": PALETTE_CYCLE[i]} for i, vs in enumerate(["5", "15", "25", "35"])],
        },
    ]
    _emit(sdir, p2, schema, built)

    # 3. Standalone Contour Topographic of Mz(alpha, kappa) (1 per compound = 2 total <= 6)
    p3 = _base_meta(
        f"{prefix}_align_03_mz_warning_lead_contour", domain, sub, "contour_topographic",
        f"Hoosier {c_name} ({round_lbl}): Aligning Torque Mz(alpha, kappa) Topographic Map",
        "2D aligning moment surface at Fz = 800 N showing steering-feel zero-crossing boundary",
        f"Peak |Mz| {tp800['peak_mz']:.1f} Nm", "calibrated_model", src, cfg_ref,
        {"Peak +Mz": f"{float(np.max(td['mz_2d_map'])):.1f} Nm", "Peak -Mz": f"{float(np.min(td['mz_2d_map'])):.1f} Nm", "Fz": "800 N"},
        "Topographic contour of Mz(alpha, kappa) showing pneumatic trail reversal and combined-slip attenuation.",
        figsize=[14.8, 7.6], cmap="RdBu_r",
    )
    p3["axes"] = {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "Aligning Torque Mz", "z_unit": "N-m"}
    p3["series"] = [{"name": "Mz(alpha, kappa)", "kind": "contour", "x": _r(td["a_res_deg"], 3), "y": _r(td["k_res"], 4), "z": _r2d(td["mz_2d_map"], 2)}]
    _emit(sdir, p3, schema, built)

    # 4. Footprint Geometry 2x2 Plate
    p4 = _base_meta(
        f"{prefix}_align_04_footprint_geometry_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Contact Patch Footprint & Deflection Mechanics",
        "Contact half-length a_cp, vertical deflection rho_z, loaded/effective radii, and trail scaling",
        f"Kz0 = {td['k_z0_kn_m']:.1f} kN/m", "calibrated_model", src, cfg_ref,
        {"a_cp@800N,83kPa": f"{td['geom_by_p']['83']['a_cp_mm'][12]:.1f} mm", "rho_z@800N,83kPa": f"{td['geom_by_p']['83']['rho_z_mm'][12]:.2f} mm", "R_l@800N,83kPa": f"{td['geom_by_p']['83']['R_l_mm'][12]:.1f} mm"},
        "Physical carcass deflection and contact patch geometry across P in {68, 83, 98} kPa.",
    )
    p4["axes"] = {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Length", "y_unit": "mm"}
    p4["layout"] = {"nrows": 2, "ncols": 2}
    p4["panels"] = [
        {
            "title": "(a) Contact Patch Half-Length a_cp(Fz) Across Pressure",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Half-Length a_cp", "y_unit": "mm"},
            "series": [{"name": f"P = {ps} kPa", "x": fz_sw, "y": _r(td["geom_by_p"][ps]["a_cp_mm"], 2), "color": PALETTE_CYCLE[i]} for i, ps in enumerate(["68", "83", "98"])],
        },
        {
            "title": "(b) Vertical Carcass Deflection rho_z(Fz) Across Pressure",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Deflection rho_z", "y_unit": "mm"},
            "series": [{"name": f"P = {ps} kPa", "x": fz_sw, "y": _r(td["geom_by_p"][ps]["rho_z_mm"], 2), "color": PALETTE_CYCLE[i]} for i, ps in enumerate(["68", "83", "98"])],
        },
        {
            "title": "(c) Loaded Radius R_l & Effective Radius R_e (V = 18 m/s)",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Radius", "y_unit": "mm"},
            "series": [
                {"name": "R_e @ 68 kPa", "x": fz_sw, "y": _r(td["geom_by_p"]["68"]["R_e_mm"], 2), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.1},
                {"name": "R_e @ 83 kPa", "x": fz_sw, "y": _r(td["geom_by_p"]["83"]["R_e_mm"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "R_l @ 68 kPa", "x": fz_sw, "y": _r(td["geom_by_p"]["68"]["R_l_mm"], 2), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
                {"name": "R_l @ 83 kPa", "x": fz_sw, "y": _r(td["geom_by_p"]["83"]["R_l_mm"], 2), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.8},
            ],
        },
        {
            "title": "(d) Pneumatic Trail (alpha=2 deg) vs Contact Half-Length a_cp",
            "axes": {"x_label": "Contact Half-Length a_cp (83 kPa)", "x_unit": "mm", "y_label": "Pneumatic Trail t_p @ 2 deg", "y_unit": "mm"},
            "series": [
                {"name": "t_p(a_cp) across Fz=200-1500 N", "x": _r(td["geom_by_p"]["83"]["a_cp_mm"], 2), "y": _r(td["tp_2deg_sweep"], 2), "color": DOSSIER_PALETTE["gold"], "marker": "o", "linewidth": 2.3},
            ],
        },
    ]
    _emit(sdir, p4, schema, built)

    # 5. Mz TTC Residual Uncertainty Violin
    mz_bins = td["ttc"]["mz_bins"]
    cats = ["<400 N", "400-650 N", "650-950 N", ">950 N"]
    p5 = _base_meta(
        f"{prefix}_align_05_mz_ttc_uncertainty_violin", domain, sub, "violin_mc",
        f"Hoosier {c_name} ({round_lbl}): TTC Aligning Torque Residual Distribution",
        "Stratified Mz prediction error (Mz_pred - Mz_meas) across 4 normal load bins in TTC validation",
        f"Val Mz RMSE {td['ttc']['val']['pinn_mz_rmse']:.2f} Nm", "experimental_ttc", src, cfg_ref,
        {"Val Mz RMSE": f"{td['ttc']['val']['pinn_mz_rmse']:.2f} Nm", "Median <400N": f"{float(np.median(mz_bins['<400 N'])):.2f} Nm", "Median >950N": f"{float(np.median(mz_bins['>950 N'])):.2f} Nm"},
        "Violin distributions with p5, p25, p50, p75, and p95 quantiles from real TTC validation data.",
        figsize=[14.8, 7.2],
    )
    p5["axes"] = {"x_label": "Normal Load Bin", "x_unit": "-", "y_label": "Mz Residual (Pred - Meas)", "y_unit": "N-m", "categories": cats}
    p5["limits_and_thresholds"] = [{"axis": "y", "value": 0.0, "label": "Zero Bias", "color": DOSSIER_PALETTE["green_valid"], "linestyle": "--"}]
    p5["series"] = [{"name": "TTC Val Mz Residual", "samples_by_cat": [mz_bins[c] for c in cats], "color": DOSSIER_PALETTE["gold_bright"]}]
    _emit(sdir, p5, schema, built)


def _build_04_transient_bode(
    td: Dict[str, Any],
    compound_dir: Path,
    domain: str,
    prefix: str,
    cfg_ref: str,
    round_lbl: str,
    schema: Dict[str, Any],
    built: List[Dict[str, Any]],
) -> None:
    sub = "04_transient_relaxation_bode"
    sdir = compound_dir / sub
    c_name = td["compound"]
    src = f"UniversalHybridTire ({c_name}, {round_lbl})"
    fz_sw = _r(td["fz_sweep"], 1)
    v_sw = _r(td["v_sweep"], 2)

    # 1. Relaxation Length & Bandwidth 2x2 Plate
    p1 = _base_meta(
        f"{prefix}_trans_01_relaxation_length_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Relaxation Lengths & Transient Bandwidth",
        "sigma_alpha(Fz, P), sigma_kappa(Fz, P), time constant tau_alpha(V), and -3 dB cornering bandwidth",
        f"sigma_a@800N {td['sigma_a_800']:.3f} m", "calibrated_model", src, cfg_ref,
        {"sigma_alpha@800N": f"{td['sigma_a_800']*1000:.1f} mm", "sigma_kappa@800N": f"{td['sigma_k_sweep'][12]*1000:.1f} mm", "BW@18m/s,800N": f"{td['bw_a_18ms'][12]:.2f} Hz"},
        "Load- and pressure-dependent relaxation lengths governing first-order transient slip ODEs.",
    )
    p1["axes"] = {"x_label": "Fz / V_cx", "x_unit": "-", "y_label": "Length / Time / Freq", "y_unit": "-"}
    p1["layout"] = {"nrows": 2, "ncols": 2}
    p_vals = [68, 76, 83, 90, 98]
    p1["panels"] = [
        {
            "title": "(a) Lateral Relaxation Length sigma_alpha(Fz) Across Pressure",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "sigma_alpha", "y_unit": "mm"},
            "series": [{"name": f"P = {pv} kPa", "x": fz_sw, "y": _r(td["sigma_a_by_p"][str(pv)] * 1000.0, 2), "color": PALETTE_CYCLE[i]} for i, pv in enumerate(p_vals)],
        },
        {
            "title": "(b) Longitudinal Relaxation Length sigma_kappa(Fz) Across Pressure",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "sigma_kappa", "y_unit": "mm"},
            "series": [{"name": f"P = {pv} kPa", "x": fz_sw, "y": _r(td["sigma_k_by_p"][str(pv)] * 1000.0, 2), "color": PALETTE_CYCLE[i]} for i, pv in enumerate(p_vals)],
        },
        {
            "title": "(c) Lateral Time Constant tau_alpha = sigma_alpha / V_eff [ms]",
            "axes": {"x_label": "Speed V_cx", "x_unit": "m/s", "y_label": "Time Constant tau_alpha", "y_unit": "ms"},
            "series": [{"name": f"Fz = {fv} N", "x": v_sw, "y": _r(td["tau_by_fz"][str(fv)], 2), "color": PALETTE_CYCLE[i]} for i, fv in enumerate([400, 800, 1200])],
        },
        {
            "title": "(d) Cornering -3 dB Bandwidth f_c(V_cx) Across Normal Load",
            "axes": {"x_label": "Speed V_cx", "x_unit": "m/s", "y_label": "-3 dB Bandwidth f_c", "y_unit": "Hz"},
            "target_bands": [{"axis": "y", "low": 1.5, "high": 3.0, "label": "FSG Slalom Band (1.5-3 Hz)"}],
            "series": [{"name": f"Fz = {fv} N", "x": v_sw, "y": _r(td["fc_by_fz"][str(fv)], 2), "color": PALETTE_CYCLE[i]} for i, fv in enumerate([400, 800, 1200])],
        },
    ]
    _emit(sdir, p1, schema, built)

    # 2. Step-Steer Response 2x2 Plate
    p2 = _base_meta(
        f"{prefix}_trans_02_step_steer_response_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Step-Steer Transient Response (0 -> 6 deg)",
        "Live step_dynamics Fy(t), normalized rise time, load dependence, and Mz(t) transient",
        "0 -> 6 deg Step | Fz=800 N", "calibrated_model", src, cfg_ref,
        {"tau@8m/s": f"{td['tau_by_fz']['800'][3]:.1f} ms", "tau@20m/s": f"{td['tau_by_fz']['800'][15]:.1f} ms", "tau@28m/s": f"{td['tau_by_fz']['800'][23]:.1f} ms"},
        "Integrated via live UniversalHybridTire.step_dynamics (dt=2 ms) with exponential relaxation.",
    )
    p2["axes"] = {"x_label": "Time t", "x_unit": "ms", "y_label": "Fy / Mz", "y_unit": "-"}
    p2["layout"] = {"nrows": 2, "ncols": 2}
    t_ms = _r(td["step_by_v"]["8"]["t_ms"], 1)
    p2["panels"] = [
        {
            "title": "(a) Step-Steer Lateral Force Fy(t) Across Speed (Fz = 800 N)",
            "axes": {"x_label": "Time t", "x_unit": "ms", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [{"name": f"V_cx = {vs} m/s", "x": t_ms, "y": _r(td["step_by_v"][vs]["Fy"], 1), "color": PALETTE_CYCLE[i]} for i, vs in enumerate(["8", "14", "20", "28"])],
        },
        {
            "title": "(b) Normalized Step Response Fy(t) / Fy_ss (63.2% Rise Marker)",
            "axes": {"x_label": "Time t", "x_unit": "ms", "y_label": "Normalized Fy / Fy_ss", "y_unit": "-"},
            "limits_and_thresholds": [{"axis": "y", "value": 0.632, "label": "63.2% (1 - 1/e)", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--"}],
            "series": [{"name": f"V_cx = {vs} m/s", "x": t_ms, "y": _r(td["step_by_v"][vs]["Fy"] / max(abs(td["step_by_v"][vs]["Fy"][-1]), 1.0), 4), "color": PALETTE_CYCLE[i]} for i, vs in enumerate(["8", "14", "20", "28"])],
        },
        {
            "title": "(c) Step-Steer Fy(t) Across Normal Load (V_cx = 15 m/s)",
            "axes": {"x_label": "Time t", "x_unit": "ms", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [{"name": f"Fz = {fzs} N", "x": t_ms, "y": _r(td["step_by_fz"][fzs]["Fy"], 1), "color": PALETTE_CYCLE[i]} for i, fzs in enumerate(["400", "800", "1200"])],
        },
        {
            "title": "(d) Step-Steer Aligning Torque Mz(t) Across Speed (Fz = 800 N)",
            "axes": {"x_label": "Time t", "x_unit": "ms", "y_label": "Aligning Torque Mz", "y_unit": "N-m"},
            "series": [{"name": f"V_cx = {vs} m/s", "x": t_ms, "y": _r(td["step_by_v"][vs]["Mz"], 2), "color": PALETTE_CYCLE[i]} for i, vs in enumerate(["8", "14", "20", "28"])],
        },
    ]
    _emit(sdir, p2, schema, built)

    # 3. Bode Dual (-3 dB Lag Bandwidth)
    fb = _r(td["freq_bode"], 4)
    p3 = _base_meta(
        f"{prefix}_trans_03_bode_lag_bandwidth", domain, sub, "bode_dual",
        f"Hoosier {c_name} ({round_lbl}): Tire Lateral Force Frequency Response (Bode)",
        "First-order relaxation lag G(jw) = 1 / (1 + jw*tau_alpha) across V_cx in {6, 12, 18, 25, 32} m/s",
        f"Fz=800 N | sigma_a={td['sigma_a_800']*1000:.0f} mm", "calibrated_model", src, cfg_ref,
        {"fc@6m/s": f"{td['fc_by_fz']['800'][1]:.2f} Hz", "fc@18m/s": f"{td['fc_by_fz']['800'][13]:.2f} Hz", "fc@32m/s": f"{td['fc_by_fz']['800'][27]:.2f} Hz"},
        "Bode magnitude (dB) and phase lag (deg) showing speed-dependent cornering bandwidth.",
        figsize=[14.8, 8.2],
    )
    p3["axes"] = {"x_label": "Excitation Frequency", "x_unit": "Hz", "y_label": "Magnitude", "y_unit": "dB", "y2_label": "Phase Lag", "y2_unit": "deg", "x_scale": "log"}
    p3["limits_and_thresholds"] = [
        {"axis": "y", "value": -3.0, "label": "-3 dB Cutoff", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--", "panel_idx": 0},
        {"axis": "y", "value": -45.0, "label": "-45 deg Phase", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--", "panel_idx": 1},
    ]
    bode_series = []
    for i, vs in enumerate(["6", "12", "18", "25", "32"]):
        bode_series.append({"name": f"V = {vs} m/s", "kind": "bode_mag", "x": fb, "y": _r(td["bode_by_v"][vs]["mag_db"], 3), "color": PALETTE_CYCLE[i]})
        bode_series.append({"name": f"V = {vs} m/s", "kind": "bode_phase", "x": fb, "y": _r(td["bode_by_v"][vs]["ph_deg"], 2), "color": PALETTE_CYCLE[i], "is_phase": True})
    p3["series"] = bode_series
    _emit(sdir, p3, schema, built)

    # 4. Dynamic Phase Lag vs Speed & Load (6 curves)
    p4 = _base_meta(
        f"{prefix}_trans_04_phase_lag_speed_load", domain, sub, "multi_line",
        f"Hoosier {c_name} ({round_lbl}): Slalom Phase Lag vs Speed & Load",
        "Phase lag at f = 2.0 Hz [solid] and f = 3.5 Hz [dashed] across Fz in {400, 800, 1200} N",
        "FSG Slalom 2.0 & 3.5 Hz", "calibrated_model", src, cfg_ref,
        {"Phase@15m/s,2Hz": f"{td['phase_2hz_by_fz']['800'][10]:.1f} deg", "Phase@15m/s,3.5Hz": f"{td['phase_35hz_by_fz']['800'][10]:.1f} deg"},
        "Low-speed hairpins (<10 m/s) incur significant tire phase lag above 20-35 deg.",
        figsize=[14.8, 7.2],
    )
    p4["axes"] = {"x_label": "Vehicle Speed V_cx", "x_unit": "m/s", "y_label": "Phase Lag", "y_unit": "deg"}
    p4["regime_zones"] = [
        {"axis": "x", "low": 5.0, "high": 12.0, "banner": "Low-Speed Transient Lag (<12 m/s)", "color": DOSSIER_PALETTE["red_limit"], "alpha": 0.09, "text_color": DOSSIER_PALETTE["red_limit"]},
        {"axis": "x", "low": 12.0, "high": 24.0, "banner": "FSG Slalom & Cornering (12-24 m/s)", "color": DOSSIER_PALETTE["green_valid"], "alpha": 0.11, "text_color": DOSSIER_PALETTE["green_valid"]},
        {"axis": "x", "low": 24.0, "high": 35.0, "banner": "High-Speed (>24 m/s)", "color": DOSSIER_PALETTE["signal_blue"], "alpha": 0.08, "text_color": DOSSIER_PALETTE["tech_blue"]},
    ]
    ph_8_35 = float(td["phase_35hz_by_fz"]["800"][3])
    ph_15_20 = float(td["phase_2hz_by_fz"]["800"][10])
    ph_25_35 = float(td["phase_35hz_by_fz"]["800"][20])
    p4["design_points"] = [
        {"x": 8.0, "y": round(ph_8_35, 2), "label": f"Hairpin 8 m/s (3.5 Hz): {ph_8_35:.1f} deg lag", "marker": "v", "color": DOSSIER_PALETTE["red_limit"], "xytext": [10, -14], "ha": "left", "va": "top"},
        {"x": 15.0, "y": round(ph_15_20, 2), "label": f"Slalom 15 m/s (2.0 Hz): {ph_15_20:.1f} deg lag", "marker": "*", "color": DOSSIER_PALETTE["gold_bright"], "xytext": [10, 12], "ha": "left", "va": "bottom"},
        {"x": 25.0, "y": round(ph_25_35, 2), "label": f"Chicane 25 m/s (3.5 Hz): {ph_25_35:.1f} deg", "marker": "o", "color": DOSSIER_PALETTE["signal_blue"], "xytext": [-10, -16], "ha": "right", "va": "top"},
    ]
    p4["series"] = [
        {"name": "2.0 Hz (Fz = 400 N)", "x": v_sw, "y": _r(td["phase_2hz_by_fz"]["400"], 2), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.2},
        {"name": "2.0 Hz (Fz = 800 N)", "x": v_sw, "y": _r(td["phase_2hz_by_fz"]["800"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.5},
        {"name": "2.0 Hz (Fz = 1200 N)", "x": v_sw, "y": _r(td["phase_2hz_by_fz"]["1200"], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.2},
        {"name": "3.5 Hz (Fz = 400 N)", "x": v_sw, "y": _r(td["phase_35hz_by_fz"]["400"], 2), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
        {"name": "3.5 Hz (Fz = 800 N)", "x": v_sw, "y": _r(td["phase_35hz_by_fz"]["800"], 2), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 2.0},
        {"name": "3.5 Hz (Fz = 1200 N)", "x": v_sw, "y": _r(td["phase_35hz_by_fz"]["1200"], 2), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.8},
    ]
    _emit(sdir, p4, schema, built)

    # 5. Slalom Frequency Sweep & Hysteresis 2x2 Plate
    p5 = _base_meta(
        f"{prefix}_trans_05_slalom_frequency_sweep_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Slalom Hysteresis & Dynamic Grip Retention",
        "2.0 Hz slalom Fy(t), dynamic Fy(alpha_cmd) hysteresis loop, gain roll-off, and tau_alpha(Fz, P)",
        "2.0 Hz Slalom | +/-6 deg", "calibrated_model", src, cfg_ref,
        {"Gain@2Hz,18m/s": f"{td['bode_by_v']['18']['mag_lin'][29]*100:.1f}%", "Gain@2Hz,6m/s": f"{td['bode_by_v']['6']['mag_lin'][29]*100:.1f}%"},
        "Sinusoidal slalom simulated via live step_dynamics showing phase-lag hysteresis area.",
    )
    p5["axes"] = {"x_label": "Time / alpha / Freq", "x_unit": "-", "y_label": "Fy / Gain / tau", "y_unit": "-"}
    p5["layout"] = {"nrows": 2, "ncols": 2}
    sl15 = td["slalom_by_v"]["15"]
    p5["panels"] = [
        {
            "title": "(a) 2.0 Hz Slalom Fy(t): Steady-State vs Transient (V = 15 m/s)",
            "axes": {"x_label": "Time t", "x_unit": "s", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [
                {"name": "Steady-State Fy", "x": _r(sl15["t_s"], 3), "y": _r(sl15["fy_ss"], 1), "color": DOSSIER_PALETTE["silver"], "linestyle": "--", "linewidth": 1.8},
                {"name": "Transient Fy (step_dynamics)", "x": _r(sl15["t_s"], 3), "y": _r(sl15["fy_dyn"], 1), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
            ],
        },
        {
            "title": "(b) Dynamic Fy(alpha_cmd) Hysteresis Loop (last cycle)",
            "axes": {"x_label": "Commanded Slip alpha_cmd", "x_unit": "deg", "y_label": "Transient Force Fy", "y_unit": "N"},
            "series": [
                {"name": f"V_cx = {vs} m/s", "x": _r(td["slalom_by_v"][vs]["a_cmd_deg"][-260:], 3), "y": _r(td["slalom_by_v"][vs]["fy_dyn"][-260:], 1), "color": PALETTE_CYCLE[i]}
                for i, vs in enumerate(["8", "15", "25"])
            ],
        },
        {
            "title": "(c) Dynamic Grip Retention |Fy_dyn| / |Fy_ss| vs Frequency",
            "axes": {"x_label": "Excitation Frequency", "x_unit": "Hz", "y_label": "Grip Retention Ratio", "y_unit": "-", "x_scale": "log"},
            "series": [
                {"name": f"V_cx = {vs} m/s", "x": fb, "y": _r(td["bode_by_v"][vs]["mag_lin"], 4), "color": PALETTE_CYCLE[i]}
                for i, vs in enumerate(["6", "12", "18", "25", "32"])
            ],
        },
        {
            "title": "(d) Relaxation Time Constant tau_alpha(Fz) Across Pressure (V = 15 m/s)",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Time Constant tau_alpha", "y_unit": "ms"},
            "series": [
                {"name": f"P = {ps} kPa", "x": fz_sw, "y": _r((td["sigma_a_by_p"][ps] / 15.0) * 1000.0, 2), "color": PALETTE_CYCLE[i]}
                for i, ps in enumerate(["68", "83", "98"])
            ],
        },
    ]
    _emit(sdir, p5, schema, built)


def _build_05_thermal_passivity(
    td: Dict[str, Any],
    compound_dir: Path,
    domain: str,
    prefix: str,
    cfg_ref: str,
    round_lbl: str,
    schema: Dict[str, Any],
    built: List[Dict[str, Any]],
) -> None:
    sub = "05_thermal_pressure_passivity"
    sdir = compound_dir / sub
    c_name = td["compound"]
    src = f"UniversalHybridTire ({c_name}, {round_lbl})"
    w = td["warmup"]
    ts_g = _r(td["ts_grid"], 2)
    ph_g = _r(td["ph_grid_kpa"], 2)

    # 1. 90s Autocross Warmup 2x2 Plate
    p1 = _base_meta(
        f"{prefix}_therm_01_autocross_warmup_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): 90 s Cold-Start Autocross Thermal Evolution",
        "Flash T_surf & bulk T_bulk, mu_therm & P_hot dual-axis, flash gradient, and bell trajectory",
        f"End mu_therm {w['mu_therm'][-1]:.3f}", "calibrated_model", src, cfg_ref,
        {"End T_surf": f"{w['T_s_c'][-1]:.1f} C", "End T_bulk": f"{w['T_b_c'][-1]:.1f} C", "End P_hot": f"{w['P_hot_kpa'][-1]:.1f} kPa"},
        "90 s cold-start FSG autocross push lap (T_init=22 C, P_cold=76 kPa) via live step_dynamics.",
    )
    p1["axes"] = {"x_label": "Time / T_surf", "x_unit": "-", "y_label": "Temperature / Grip", "y_unit": "-"}
    p1["layout"] = {"nrows": 2, "ncols": 2}
    t_s = _r(w["t_s"][::4], 2)
    p1["panels"] = [
        {
            "title": "(a) Surface T_surf(t) & Bulk T_bulk(t) Temperature Evolution",
            "axes": {"x_label": "Stint Time t", "x_unit": "s", "y_label": "Temperature", "y_unit": "C"},
            "series": [
                {"name": "Flash T_surf (C)", "x": t_s, "y": _r(w["T_s_c"][::4], 2), "color": DOSSIER_PALETTE["red_limit"], "linewidth": 2.2},
                {"name": "Bulk T_bulk (C)", "x": t_s, "y": _r(w["T_b_c"][::4], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.2},
            ],
        },
        {
            "title": "(b) Thermal Grip Multiplier mu_therm(t) & Hot Pressure P_hot(t)",
            "axes": {"x_label": "Stint Time t", "x_unit": "s", "y_label": "mu_therm", "y_unit": "-", "y2_label": "Hot Pressure P_hot", "y2_unit": "kPa"},
            "series": [
                {"name": "mu_therm(t)", "x": t_s, "y": _r(w["mu_therm"][::4], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
                {"name": "P_hot (kPa)", "x": t_s, "y": _r(w["P_hot_kpa"][::4], 2), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.0, "secondary_y": True},
            ],
        },
        {
            "title": "(c) Flash-to-Bulk Thermal Gradient (T_surf - T_bulk)",
            "axes": {"x_label": "Stint Time t", "x_unit": "s", "y_label": "Delta T (T_s - T_b)", "y_unit": "C"},
            "limits_and_thresholds": [{"axis": "y", "value": 0.0, "label": "Thermal Equilibrium", "color": DOSSIER_PALETTE["graphite"], "linestyle": "--"}],
            "series": [
                {"name": "T_surf - T_bulk", "x": t_s, "y": _r((w["T_s_c"] - w["T_b_c"])[::4], 2), "color": DOSSIER_PALETTE["purple"], "linewidth": 2.0},
            ],
        },
        {
            "title": "(d) Stint Trajectory Overlay on 1D Thermal Grip Bell",
            "axes": {"x_label": "Surface Temperature T_surf", "x_unit": "C", "y_label": "Thermal Grip Multiplier mu_therm", "y_unit": "-"},
            "target_bands": [{"axis": "x", "low": td["t_opt_c"] - 10.0, "high": td["t_opt_c"] + 10.0, "label": "Optimal Window"}],
            "series": [
                {"name": "Thermal Bell mu_therm(T_s)", "x": ts_g, "y": _r(td["mu_therm_1d"], 4), "color": DOSSIER_PALETTE["silver"], "linestyle": "--", "linewidth": 2.0},
                {"name": "90 s Autocross Trajectory", "x": _r(w["T_s_c"][::6], 2), "y": _r(w["mu_therm"][::6], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.5},
            ],
        },
    ]
    _emit(sdir, p1, schema, built)

    # 2. Thermal-Pressure Bell 2x2 Plate
    p2 = _base_meta(
        f"{prefix}_therm_02_thermal_pressure_bell_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Coupled Thermal-Pressure Grip & Stiffness Surfaces",
        "2D mu_y(T_surf, P_hot), 1D thermal bell, 2D C_alpha(T_bulk, P_hot), and pressure slices",
        f"T_opt = {td['t_opt_c']:.1f} C", "calibrated_model", src, cfg_ref,
        {"T_opt": f"{td['t_opt_c']:.1f} C", "Max mu_y(T,P)": f"{float(np.max(td['mu_therm_2d'])):.3f}", "Max C_alpha": f"{float(np.max(td['ca_therm_2d'])):.0f} N/deg"},
        "Two-state thermodynamics coupled with ideal-gas hot pressure P_hot and carcass stiffness.",
        cmap="cividis",
    )
    p2["axes"] = {"x_label": "Temperature T", "x_unit": "C", "y_label": "Pressure / Grip", "y_unit": "-"}
    p2["layout"] = {"nrows": 2, "ncols": 2}
    t_slices = [25.0, 45.0, 65.0, 85.0, 105.0]
    p2["panels"] = [
        {
            "title": "(a) Coupled Peak Friction mu_y(T_surf, P_hot) at Fz = 800 N",
            "axes": {"x_label": "Surface Temperature T_surf", "x_unit": "C", "y_label": "Hot Pressure P_hot", "y_unit": "kPa", "z_label": "mu_y", "z_unit": "-"},
            "cmap": "cividis",
            "series": [{"name": "mu_y", "kind": "contour", "x": ts_g, "y": ph_g, "z": _r2d(td["mu_therm_2d"], 3)}],
        },
        {
            "title": "(b) 1D Asymmetric Thermal Grip Bell mu_therm(T_surf)",
            "axes": {"x_label": "Surface Temperature T_surf", "x_unit": "C", "y_label": "Thermal Multiplier mu_therm", "y_unit": "-"},
            "target_bands": [{"axis": "x", "low": td["t_opt_c"] - 10.0, "high": td["t_opt_c"] + 10.0, "label": "Optimal Window"}],
            "design_points": [{"x": round(td["t_opt_c"], 1), "y": 1.0, "label": f"T_opt = {td['t_opt_c']:.1f} C"}],
            "series": [{"name": "mu_therm(T_s)", "x": ts_g, "y": _r(td["mu_therm_1d"], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.5}],
        },
        {
            "title": "(c) Coupled Cornering Stiffness C_alpha(T_bulk, P_hot) [N/deg]",
            "axes": {"x_label": "Bulk Temperature T_bulk", "x_unit": "C", "y_label": "Hot Pressure P_hot", "y_unit": "kPa", "z_label": "C_alpha", "z_unit": "N/deg"},
            "cmap": "viridis",
            "series": [{"name": "C_alpha", "kind": "contour", "x": ts_g, "y": ph_g, "z": _r2d(td["ca_therm_2d"], 1)}],
        },
        {
            "title": "(d) Peak mu_y(P_hot) Slices Across Surface Temperature",
            "axes": {"x_label": "Hot Pressure P_hot", "x_unit": "kPa", "y_label": "Peak mu_y", "y_unit": "-"},
            "series": [
                {"name": f"T_s = {int(tv)} C", "x": ph_g, "y": _r(td["mu_therm_2d"][:, int(np.argmin(np.abs(td["ts_grid"] - tv)))], 4), "color": PALETTE_CYCLE[i]}
                for i, tv in enumerate(t_slices)
            ],
        },
    ]
    _emit(sdir, p2, schema, built)

    # 3. Passivity Dissipation Audit 2x2 Plate
    p3 = _base_meta(
        f"{prefix}_therm_03_passivity_audit_plate", domain, sub, "panel_grid_2x2",
        f"Hoosier {c_name} ({round_lbl}): Thermodynamic Passivity & Zero-Load Gate Audit",
        f"Slip power dissipation P_diss >= 0 across {td['passivity_total']} grid points and Fz -> 0 gate",
        f"{td['passivity_ok']}/{td['passivity_total']} Pass (100%)", "calibrated_model", src, cfg_ref,
        {"Passivity Grid": f"{td['passivity_ok']}/{td['passivity_total']}", "Max Violation": f"{td['max_passivity_violation_w']:.2e} W", "Zero-Load Fy@0.5N": f"{td['fy_zlg'][0]:.2f} N"},
        "Verifies second-law passivity -(Fx*vsx + Fy*vsy) >= 0 and smooth zero-load vanishing.",
        cmap="viridis",
    )
    p3["axes"] = {"x_label": "alpha / Fz", "x_unit": "-", "y_label": "P_diss / Force", "y_unit": "-"}
    p3["layout"] = {"nrows": 2, "ncols": 2}
    ar = _r(td["a_res_deg"], 3)
    kr = _r(td["k_res"], 4)
    k_arr = td["k_res"]
    p3["panels"] = [
        {
            "title": "(a) Slip Power Dissipation P_diss(alpha, kappa) [kW] at Fz=800N, 18m/s",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Slip Ratio kappa", "y_unit": "-", "z_label": "P_diss", "z_unit": "kW"},
            "cmap": "viridis",
            "series": [{"name": "P_diss", "kind": "contour", "x": ar, "y": kr, "z": _r2d(td["p_diss_kw_map"], 3)}],
        },
        {
            "title": "(b) P_diss(alpha) Slices Across Slip Ratio kappa",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Power Dissipation P_diss", "y_unit": "kW"},
            "limits_and_thresholds": [{"axis": "y", "value": 0.0, "label": "Passivity Floor (0 kW)", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--"}],
            "series": [
                {"name": f"kappa = {kv:.2f}", "x": ar, "y": _r(td["p_diss_kw_map"][int(np.argmin(np.abs(k_arr - kv))), :], 3), "color": PALETTE_CYCLE[i]}
                for i, kv in enumerate([0.0, 0.05, 0.10, 0.15, 0.20])
            ],
        },
        {
            "title": f"(c) 8,405-Point (alpha, kappa, Fz) Passivity Margin Histogram",
            "axes": {"x_label": "Slip Power Dissipation P_diss", "x_unit": "kW", "y_label": "Probability Density", "y_unit": "1/kW"},
            "limits_and_thresholds": [{"axis": "x", "value": 0.0, "label": "Passivity Boundary", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--"}],
            "series": [
                {"name": "8,405-pt Grid P_diss", "kind": "hist", "bin_edges": _r(td["pdiss_edges"], 3), "counts": _r(td["pdiss_hist"], 5), "color": DOSSIER_PALETTE["green_valid"], "alpha": 0.72},
            ],
        },
        {
            "title": "(d) Zero-Load Gate Verification (Fz = 0.5 to 50 N)",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Force Magnitude", "y_unit": "N"},
            "series": [
                {"name": "|Fy| (alpha = 6 deg)", "x": _r(td["fz_zlg"], 2), "y": _r(td["fy_zlg"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "|Fx| (kappa = 0.10)", "x": _r(td["fz_zlg"], 2), "y": _r(td["fx_zlg"], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
            ],
        },
    ]
    _emit(sdir, p3, schema, built)

    # 4. Cold vs Warm Stint (6 curves on dual-axis)
    wt = td["warmup_by_tinit"]
    t_w = _r(wt["20"]["t_s"][::4], 2)
    p4 = _base_meta(
        f"{prefix}_therm_04_cold_vs_warm_stint", domain, sub, "multi_line",
        f"Hoosier {c_name} ({round_lbl}): Cold vs Warm Initial Tire Temp Stint",
        "90 s autocross mu_therm(t) [solid] and T_surf(t) [dashed, right axis] for T_init in {20, 35, 50} C",
        "T_init = 20 / 35 / 50 C", "calibrated_model", src, cfg_ref,
        {"End mu (20C)": f"{wt['20']['mu_therm'][-1]:.3f}", "End mu (35C)": f"{wt['35']['mu_therm'][-1]:.3f}", "End mu (50C)": f"{wt['50']['mu_therm'][-1]:.3f}"},
        "Shows warm-up grip deficit from cold ambient starts vs pre-warmed blankets.",
        figsize=[14.8, 7.2],
    )
    p4["axes"] = {"x_label": "Stint Time t", "x_unit": "s", "y_label": "Thermal Grip Multiplier mu_therm", "y_unit": "-", "y2_label": "Surface Temperature T_surf", "y2_unit": "C"}
    p4["regime_zones"] = [
        {"axis": "x", "low": 0.0, "high": 25.0, "banner": "Out-Lap Cold Grip Deficit (0-25 s)", "color": DOSSIER_PALETTE["signal_blue"], "alpha": 0.09, "text_color": DOSSIER_PALETTE["tech_blue"]},
        {"axis": "x", "low": 25.0, "high": 60.0, "banner": "Transient Warm-Up Ramp (25-60 s)", "color": DOSSIER_PALETTE["amber"], "alpha": 0.08, "text_color": DOSSIER_PALETTE["gold_dark"]},
        {"axis": "x", "low": 60.0, "high": 90.0, "banner": "Warm Window (60-90 s)", "color": DOSSIER_PALETTE["green_valid"], "alpha": 0.11, "text_color": DOSSIER_PALETTE["green_valid"]},
    ]
    mu0_20 = float(wt["20"]["mu_therm"][0])
    mu0_50 = float(wt["50"]["mu_therm"][0])
    gap0 = (mu0_50 - mu0_20) * 100.0
    mid_idx = len(wt["35"]["t_s"]) // 2
    t_mid = float(wt["35"]["t_s"][mid_idx])
    mu_mid_35 = float(wt["35"]["mu_therm"][mid_idx])
    ts_mid_35 = float(wt["35"]["T_s_c"][mid_idx])
    mu90_20 = float(wt["20"]["mu_therm"][-1])
    mu90_50 = float(wt["50"]["mu_therm"][-1])
    ts90_20 = float(wt["20"]["T_s_c"][-1])
    p4["design_points"] = [
        {"x": 0.0, "y": round(mu0_20, 4), "label": f"t=0s Cold Start (20C): {mu0_20*100:.1f}% (-{gap0:.1f}% vs 50C)", "marker": "v", "color": DOSSIER_PALETTE["signal_blue"], "xytext": [12, 12], "ha": "left", "va": "bottom"},
        {"x": round(t_mid, 1), "y": round(mu_mid_35, 4), "label": f"t={t_mid:.0f}s (35C init): {mu_mid_35*100:.1f}% @ T_s={ts_mid_35:.1f} C", "marker": "o", "color": DOSSIER_PALETTE["gold"], "xytext": [10, 14], "ha": "left", "va": "bottom"},
        {"x": 90.0, "y": round(mu90_20, 4), "label": f"t=90s (20C): {mu90_20*100:.1f}% @ {ts90_20:.1f} C (vs {mu90_50*100:.1f}% @50C)", "marker": "*", "color": DOSSIER_PALETTE["gold_bright"], "xytext": [-12, -16], "ha": "right", "va": "top"},
    ]
    p4["series"] = [
        {"name": "mu_therm (T_init = 20 C)", "x": t_w, "y": _r(wt["20"]["mu_therm"][::4], 4), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.3},
        {"name": "mu_therm (T_init = 35 C)", "x": t_w, "y": _r(wt["35"]["mu_therm"][::4], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.4},
        {"name": "mu_therm (T_init = 50 C)", "x": t_w, "y": _r(wt["50"]["mu_therm"][::4], 4), "color": DOSSIER_PALETTE["red_limit"], "linewidth": 2.3},
        {"name": "T_surf (T_init = 20 C)", "x": t_w, "y": _r(wt["20"]["T_s_c"][::4], 2), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
        {"name": "T_surf (T_init = 35 C)", "x": t_w, "y": _r(wt["35"]["T_s_c"][::4], 2), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
        {"name": "T_surf (T_init = 50 C)", "x": t_w, "y": _r(wt["50"]["T_s_c"][::4], 2), "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
    ]
    _emit(sdir, p4, schema, built)

    # 5. Cold Pressure Build Sensitivity Lollipop
    w68, w83 = td["warmup_p68"], td["warmup_p83"]
    p5 = _base_meta(
        f"{prefix}_therm_05_pressure_build_sensitivity", domain, sub, "lollipop_range",
        f"Hoosier {c_name} ({round_lbl}): Cold-Pressure Setup Shift (68 vs 83 kPa)",
        "End-of-stint (90 s) thermal, pressure, and stiffness shift between P_cold = 68 kPa and 83 kPa",
        "90 s Stint | T_init=22 C", "calibrated_model", src, cfg_ref,
        {"End P_hot (68kPa)": f"{w68['P_hot_kpa'][-1]:.1f} kPa", "End P_hot (83kPa)": f"{w83['P_hot_kpa'][-1]:.1f} kPa", "Stiff Shift": f"{(w83['k_stiff'][-1]-w68['k_stiff'][-1])*100:+.1f}%"},
        "Compares end-of-stint operating point for low vs nominal cold inflation pressure.",
        figsize=[14.8, 7.0],
    )
    p5["axes"] = {
        "x_label": "End-of-Stint Value",
        "x_unit": "-",
        "y_label": "State Metric",
        "y_unit": "-",
        "categories": ["End P_hot [kPa]", "End T_surf [C]", "End T_bulk [C]", "End mu_therm [%]", "Carcass k_stiff [%]"],
    }
    p5["series"] = [
        {"name": "P_cold = 68 kPa", "y": [round(w68["P_hot_kpa"][-1], 2), round(w68["T_s_c"][-1], 2), round(w68["T_b_c"][-1], 2), round(w68["mu_therm"][-1] * 100.0, 2), round(w68["k_stiff"][-1] * 100.0, 2)], "color": DOSSIER_PALETTE["signal_blue"]},
        {"name": "P_cold = 83 kPa", "y": [round(w83["P_hot_kpa"][-1], 2), round(w83["T_s_c"][-1], 2), round(w83["T_b_c"][-1], 2), round(w83["mu_therm"][-1] * 100.0, 2), round(w83["k_stiff"][-1] * 100.0, 2)], "color": DOSSIER_PALETTE["gold"]},
    ]
    _emit(sdir, p5, schema, built)


def _build_compound_all(
    td: Dict[str, Any],
    compound_dir: Path,
    domain: str,
    prefix: str,
    cfg_ref: str,
    round_lbl: str,
    schema: Dict[str, Any],
) -> List[Dict[str, Any]]:
    built: List[Dict[str, Any]] = []
    _build_01_pure_slip(td, compound_dir, domain, prefix, cfg_ref, round_lbl, schema, built)
    _build_02_combined_camber(td, compound_dir, domain, prefix, cfg_ref, round_lbl, schema, built)
    _build_03_aligning_overturning(td, compound_dir, domain, prefix, cfg_ref, round_lbl, schema, built)
    _build_04_transient_bode(td, compound_dir, domain, prefix, cfg_ref, round_lbl, schema, built)
    _build_05_thermal_passivity(td, compound_dir, domain, prefix, cfg_ref, round_lbl, schema, built)
    return built


def _build_06_benchmark(
    d_r20: Dict[str, Any],
    d_r25b: Dict[str, Any],
    bench_dir: Path,
    r20_cfg: str,
    r25b_cfg: str,
    schema: Dict[str, Any],
) -> List[Dict[str, Any]]:
    built: List[Dict[str, Any]] = []
    domain = "hoosier_r25b_round8"
    sub = "06_r20_vs_r25b_benchmark"
    src = "UniversalHybridTire (R20 Round 9 vs R25B Round 8)"
    cfgs = [r20_cfg, r25b_cfg]
    a_deg = _r(d_r20["a_fam_deg"], 3)
    k_fam = _r(d_r20["k_fam"], 4)
    fz_sw = _r(d_r20["fz_sweep"], 1)

    # 1. Pure & Combined Fy/Fx/Ellipse/Load Sensitivity 2x2 Plate
    p1 = _base_meta(
        "bench_01_pure_combined_fy_fx_plate", domain, sub, "panel_grid_2x2",
        "Hoosier R20 (Round 9) vs R25B (Round 8): Pure & Combined Force Benchmark",
        "Pure Fy(alpha), Fx(kappa), 800 N friction ellipse, and peak friction load sensitivity",
        f"R20 mu_y {d_r20['mu_y_800']:.3f} vs R25B {d_r25b['mu_y_800']:.3f}", "calibrated_model", src, cfgs,
        {"R20 Fy@800N": f"{d_r20['peak_fy_800']:.0f} N", "R25B Fy@800N": f"{d_r25b['peak_fy_800']:.0f} N", "Delta Fy": f"{d_r20['peak_fy_800']-d_r25b['peak_fy_800']:+.0f} N"},
        "Direct head-to-head comparison of R20 (solid) vs R25B (dashed) force envelopes.",
    )
    p1["axes"] = {"x_label": "Slip / Fz", "x_unit": "-", "y_label": "Force / mu", "y_unit": "-"}
    p1["layout"] = {"nrows": 2, "ncols": 2}
    p1["panels"] = [
        {
            "title": "(a) Pure Lateral Force Fy(alpha) at Fz in {500, 750, 1250} N",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Lateral Force Fy", "y_unit": "N"},
            "series": [
                {"name": "R20 @ 500 N", "x": a_deg, "y": _r(d_r20["fy_fam"]["500"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.2},
                {"name": "R25B @ 500 N", "x": a_deg, "y": _r(d_r25b["fy_fam"]["500"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
                {"name": "R20 @ 750 N", "x": a_deg, "y": _r(d_r20["fy_fam"]["750"], 1), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "R25B @ 750 N", "x": a_deg, "y": _r(d_r25b["fy_fam"]["750"], 1), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.9},
                {"name": "R20 @ 1250 N", "x": a_deg, "y": _r(d_r20["fy_fam"]["1250"], 1), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
                {"name": "R25B @ 1250 N", "x": a_deg, "y": _r(d_r25b["fy_fam"]["1250"], 1), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.9},
            ],
        },
        {
            "title": "(b) Pure Longitudinal Force Fx(kappa) at Fz in {500, 750, 1250} N",
            "axes": {"x_label": "Slip Ratio kappa", "x_unit": "-", "y_label": "Longitudinal Force Fx", "y_unit": "N"},
            "series": [
                {"name": "R20 @ 500 N", "x": k_fam, "y": _r(d_r20["fx_fam"]["500"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linewidth": 2.2},
                {"name": "R25B @ 500 N", "x": k_fam, "y": _r(d_r25b["fx_fam"]["500"], 1), "color": DOSSIER_PALETTE["signal_blue"], "linestyle": "--", "linewidth": 1.8},
                {"name": "R20 @ 750 N", "x": k_fam, "y": _r(d_r20["fx_fam"]["750"], 1), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "R25B @ 750 N", "x": k_fam, "y": _r(d_r25b["fx_fam"]["750"], 1), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.9},
                {"name": "R20 @ 1250 N", "x": k_fam, "y": _r(d_r20["fx_fam"]["1250"], 1), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
                {"name": "R25B @ 1250 N", "x": k_fam, "y": _r(d_r25b["fx_fam"]["1250"], 1), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.9},
            ],
        },
        {
            "title": "(c) Combined Friction Ellipse at Fz = 800 N (gamma = 0 deg)",
            "axes": {"x_label": "Longitudinal Force Fx", "x_unit": "N", "y_label": "Lateral Force Fy", "y_unit": "N", "equal_aspect": True},
            "series": [
                {"name": "R20 (Round 9)", "kind": "polygon", "x": _r(d_r20["ellipses_fz"]["800"]["fx"], 1), "y": _r(d_r20["ellipses_fz"]["800"]["fy"], 1), "color": DOSSIER_PALETTE["charcoal"]},
                {"name": "R25B (Round 8)", "kind": "polygon", "x": _r(d_r25b["ellipses_fz"]["800"]["fx"], 1), "y": _r(d_r25b["ellipses_fz"]["800"]["fy"], 1), "color": DOSSIER_PALETTE["gold"]},
            ],
        },
        {
            "title": "(d) Peak Friction Load Sensitivity mu_y(Fz) & mu_x(Fz)",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "Peak Friction mu", "y_unit": "-"},
            "series": [
                {"name": "R20 Peak mu_y", "x": fz_sw, "y": _r(d_r20["mu_y_peak"], 4), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "R25B Peak mu_y", "x": fz_sw, "y": _r(d_r25b["mu_y_peak"], 4), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
                {"name": "R20 Peak mu_x", "x": fz_sw, "y": _r(d_r20["mu_x_peak"], 4), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.8},
                {"name": "R25B Peak mu_x", "x": fz_sw, "y": _r(d_r25b["mu_x_peak"], 4), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.8},
            ],
        },
    ]
    _emit(bench_dir, p1, schema, built)

    # 2. Stiffness, Aligning, Transient & Warmup 2x2 Plate
    w20, w25 = d_r20["warmup"], d_r25b["warmup"]
    t_w = _r(w20["t_s"][::4], 2)
    p2 = _base_meta(
        "bench_02_stiffness_aligning_transient_plate", domain, sub, "panel_grid_2x2",
        "Hoosier R20 vs R25B: Stiffness, Aligning Trail, Relaxation & Warmup",
        "C_alpha(Fz), Mz & pneumatic trail @800N, sigma_alpha & BW, and 90 s autocross warmup",
        f"R20 Ca {d_r20['c_alpha_800']:.0f} vs R25B {d_r25b['c_alpha_800']:.0f}", "calibrated_model", src, cfgs,
        {"R20 C_alpha": f"{d_r20['c_alpha_800']:.0f} N/deg", "R25B C_alpha": f"{d_r25b['c_alpha_800']:.0f} N/deg", "R20 sigma_a": f"{d_r20['sigma_a_800']*1000:.0f} mm"},
        "Cross-compound comparison of carcass stiffness, steering feel, transient lag, and thermal warmup.",
    )
    p2["axes"] = {"x_label": "Fz / alpha / t", "x_unit": "-", "y_label": "Stiffness / Mz / Temp", "y_unit": "-"}
    p2["layout"] = {"nrows": 2, "ncols": 2}
    p2["panels"] = [
        {
            "title": "(a) Cornering Stiffness C_alpha(Fz) Across Normal Load",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "C_alpha", "y_unit": "N/deg"},
            "series": [
                {"name": "R20 (Round 9)", "x": fz_sw, "y": _r(d_r20["c_alpha_n_deg"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.4},
                {"name": "R25B (Round 8)", "x": fz_sw, "y": _r(d_r25b["c_alpha_n_deg"], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.4},
            ],
        },
        {
            "title": "(b) Aligning Torque Mz(alpha) & Pneumatic Trail at Fz = 800 N",
            "axes": {"x_label": "Slip Angle alpha", "x_unit": "deg", "y_label": "Aligning Torque Mz", "y_unit": "N-m", "y2_label": "Pneumatic Trail t_p", "y2_unit": "mm"},
            "series": [
                {"name": "R20 Mz (Nm)", "x": a_deg, "y": _r(d_r20["mz_fam"]["800"], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "R25B Mz (Nm)", "x": a_deg, "y": _r(d_r25b["mz_fam"]["800"], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
                {"name": "R20 t_p (mm)", "x": _r(d_r20["a_tp_deg"], 2), "y": _r(d_r20["tp_by_fz"]["800"]["tp_mm"], 2), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
                {"name": "R25B t_p (mm)", "x": _r(d_r25b["a_tp_deg"], 2), "y": _r(d_r25b["tp_by_fz"]["800"]["tp_mm"], 2), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
            ],
        },
        {
            "title": "(c) Relaxation Length sigma_alpha(Fz) & -3 dB Bandwidth (18 m/s)",
            "axes": {"x_label": "Normal Load Fz", "x_unit": "N", "y_label": "sigma_alpha", "y_unit": "mm", "y2_label": "-3 dB Bandwidth", "y2_unit": "Hz"},
            "series": [
                {"name": "R20 sigma_alpha (mm)", "x": fz_sw, "y": _r(d_r20["sigma_a_sweep"] * 1000.0, 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.3},
                {"name": "R25B sigma_alpha (mm)", "x": fz_sw, "y": _r(d_r25b["sigma_a_sweep"] * 1000.0, 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.3},
                {"name": "R20 BW @18m/s (Hz)", "x": fz_sw, "y": _r(d_r20["bw_a_18ms"], 2), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
                {"name": "R25B BW @18m/s (Hz)", "x": fz_sw, "y": _r(d_r25b["bw_a_18ms"], 2), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.7, "secondary_y": True},
            ],
        },
        {
            "title": "(d) 90 s Cold-Start Autocross Warmup: T_surf(t) & mu_therm(t)",
            "axes": {"x_label": "Stint Time t", "x_unit": "s", "y_label": "Surface Temp T_surf", "y_unit": "C", "y2_label": "mu_therm", "y2_unit": "-"},
            "series": [
                {"name": "R20 T_surf (C)", "x": t_w, "y": _r(w20["T_s_c"][::4], 2), "color": DOSSIER_PALETTE["charcoal"], "linewidth": 2.2},
                {"name": "R25B T_surf (C)", "x": t_w, "y": _r(w25["T_s_c"][::4], 2), "color": DOSSIER_PALETTE["gold"], "linewidth": 2.2},
                {"name": "R20 mu_therm", "x": t_w, "y": _r(w20["mu_therm"][::4], 4), "color": DOSSIER_PALETTE["charcoal"], "linestyle": "--", "linewidth": 1.8, "secondary_y": True},
                {"name": "R25B mu_therm", "x": t_w, "y": _r(w25["mu_therm"][::4], 4), "color": DOSSIER_PALETTE["gold"], "linestyle": "--", "linewidth": 1.8, "secondary_y": True},
            ],
        },
    ]
    _emit(bench_dir, p2, schema, built)

    # 3. TTC RMSE Lollipop Comparison
    t20_tr, t20_va = d_r20["ttc"]["train"], d_r20["ttc"]["val"]
    t25_tr, t25_va = d_r25b["ttc"]["train"], d_r25b["ttc"]["val"]
    p3 = _base_meta(
        "bench_03_ttc_rmse_lollipop", domain, sub, "lollipop_range",
        "Hoosier R20 (Round 9) vs R25B (Round 8): Calspan TTC Accuracy Benchmark",
        "Train & Val RMSE and p95 |Error| across isolated Round 9 (R20) and Round 8 (R25B) datasets",
        f"R20 Val {t20_va['pinn_fy_rmse']:.1f} N | R25B {t25_va['pinn_fy_rmse']:.1f} N", "experimental_ttc", src, cfgs,
        {"R20 Val RMSE": f"{t20_va['pinn_fy_rmse']:.1f} N", "R25B Val RMSE": f"{t25_va['pinn_fy_rmse']:.1f} N", "R20 Val R2": f"{t20_va['pinn_fy_r2']:.4f}"},
        "Direct comparison of UniversalHybridTire accuracy on Round 9 (R20) vs Round 8 (R25B).",
        figsize=[14.8, 7.0],
    )
    p3["axes"] = {
        "x_label": "Error Metric",
        "x_unit": "N or N-m",
        "y_label": "Dataset / Channel",
        "y_unit": "-",
        "categories": ["PINN Train Fy RMSE [N]", "PINN Val Fy RMSE [N]", "PINN Val Fy p95 [N]", "MF6.2 Val Fy RMSE [N]", "PINN Val Mz RMSE [Nm]"],
    }
    p3["series"] = [
        {"name": "Hoosier R20 (Round 9)", "y": [round(t20_tr["pinn_fy_rmse"], 2), round(t20_va["pinn_fy_rmse"], 2), round(t20_va["pinn_err_p95"], 2), round(t20_va["mf_fy_rmse"], 2), round(t20_va["pinn_mz_rmse"], 2)], "color": DOSSIER_PALETTE["charcoal"]},
        {"name": "Hoosier R25B (Round 8)", "y": [round(t25_tr["pinn_fy_rmse"], 2), round(t25_va["pinn_fy_rmse"], 2), round(t25_va["pinn_err_p95"], 2), round(t25_va["mf_fy_rmse"], 2), round(t25_va["pinn_mz_rmse"], 2)], "color": DOSSIER_PALETTE["gold"]},
    ]
    _emit(bench_dir, p3, schema, built)

    # 4. 7-Axis Parallel Coordinates Trade Study
    p_bounds = [
        [2.0, 2.7],
        [1.7, 2.4],
        [350.0, 580.0],
        [0.24, 0.34],
        [45.0, 75.0],
        [70.0, 100.0],
        [50.0, 120.0],
    ]
    p4 = _base_meta(
        "bench_04_seven_axis_trade_parallel", domain, sub, "parallel_coordinates",
        "Hoosier R20 vs R25B: 7-Axis Tire Capability Trade Study",
        "Normalized capability profile across Peak mu_y, mu_x, C_alpha, sigma_alpha, T_opt, Warmup Grip, and TTC RMSE",
        "7-Axis Compound Trade", "calibrated_model", src, cfgs,
        {"R20 Peak mu_y": f"{d_r20['mu_y_800']:.3f}", "R25B Peak mu_y": f"{d_r25b['mu_y_800']:.3f}", "R20 T_opt": f"{d_r20['t_opt_c']:.1f} C", "R25B T_opt": f"{d_r25b['t_opt_c']:.1f} C"},
        "Parallel coordinates trade study comparing R20 (Round 9, highlight) vs R25B (Round 8).",
        figsize=[15.2, 7.6],
    )
    p4["axes"] = {
        "x_label": "Engineering Capability Axis",
        "x_unit": "-",
        "y_label": "Normalized Capability (0-1)",
        "y_unit": "-",
        "categories": [
            "Peak mu_y\n@800N [-]",
            "Peak mu_x\n@800N [-]",
            "C_alpha\n@800N [N/deg]",
            "sigma_alpha\n@800N [m]",
            "T_opt\n[C]",
            "90s Warmup\nGrip [%]",
            "TTC Val Fy\nRMSE [N]",
        ],
        "bounds": p_bounds,
    }
    p4["series"] = [
        {
            "name": "Hoosier R20 (Round 9, Highlight)",
            "y": [
                round(d_r20["mu_y_800"], 4), round(d_r20["mu_x_800"], 4), round(d_r20["c_alpha_800"], 2),
                round(d_r20["sigma_a_800"], 4), round(d_r20["t_opt_c"], 1), round(w20["mu_therm"][-1] * 100.0, 2),
                round(t20_va["pinn_fy_rmse"], 2),
            ],
            "color": DOSSIER_PALETTE["charcoal"],
            "highlight": True,
        },
        {
            "name": "Hoosier R25B (Round 8)",
            "y": [
                round(d_r25b["mu_y_800"], 4), round(d_r25b["mu_x_800"], 4), round(d_r25b["c_alpha_800"], 2),
                round(d_r25b["sigma_a_800"], 4), round(d_r25b["t_opt_c"], 1), round(w25["mu_therm"][-1] * 100.0, 2),
                round(t25_va["pinn_fy_rmse"], 2),
            ],
            "color": DOSSIER_PALETTE["gold"],
            "linewidth": 2.4,
        },
    ]
    _emit(bench_dir, p4, schema, built)

    # 5. Bode Dual Overlay (R20 vs R25B)
    fb = _r(d_r20["freq_bode"], 4)
    p5 = _base_meta(
        "bench_05_transient_bode_overlay", domain, sub, "bode_dual",
        "Hoosier R20 vs R25B: Transient Lateral Force Bode Comparison",
        "Frequency response at Fz = 800 N across V_cx in {12, 18, 25} m/s (R20 solid vs R25B dashed)",
        f"R20 sa={d_r20['sigma_a_800']*1000:.0f}mm vs R25B {d_r25b['sigma_a_800']*1000:.0f}mm", "calibrated_model", src, cfgs,
        {"R20 BW@18m/s": f"{d_r20['bw_a_18ms'][12]:.2f} Hz", "R25B BW@18m/s": f"{d_r25b['bw_a_18ms'][12]:.2f} Hz"},
        "Compares transient cornering bandwidth and phase lag between R20 and R25B.",
        figsize=[14.8, 8.2],
    )
    p5["axes"] = {"x_label": "Excitation Frequency", "x_unit": "Hz", "y_label": "Magnitude", "y_unit": "dB", "y2_label": "Phase Lag", "y2_unit": "deg", "x_scale": "log"}
    p5["limits_and_thresholds"] = [
        {"axis": "y", "value": -3.0, "label": "-3 dB Cutoff", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--", "panel_idx": 0},
        {"axis": "y", "value": -45.0, "label": "-45 deg Phase", "color": DOSSIER_PALETTE["red_limit"], "linestyle": "--", "panel_idx": 1},
    ]
    b_ov = []
    for i, vs in enumerate(["12", "18", "25"]):
        c = PALETTE_CYCLE[i]
        b_ov.append({"name": f"R20 V={vs} m/s", "kind": "bode_mag", "x": fb, "y": _r(d_r20["bode_by_v"][vs]["mag_db"], 3), "color": c})
        b_ov.append({"name": f"R25B V={vs} m/s", "kind": "bode_mag", "x": fb, "y": _r(d_r25b["bode_by_v"][vs]["mag_db"], 3), "color": c, "linestyle": "--"})
        b_ov.append({"name": f"R20 V={vs} m/s", "kind": "bode_phase", "x": fb, "y": _r(d_r20["bode_by_v"][vs]["ph_deg"], 2), "color": c, "is_phase": True})
        b_ov.append({"name": f"R25B V={vs} m/s", "kind": "bode_phase", "x": fb, "y": _r(d_r25b["bode_by_v"][vs]["ph_deg"], 2), "color": c, "linestyle": "--", "is_phase": True})
    p5["series"] = b_ov
    _emit(bench_dir, p5, schema, built)

    # 6. Causal Delta Attribution Waterfall (R20 -> R25B Peak Fy @ 800N)
    fy_r20_base = d_r20["peak_fy_800"]
    fy_r25b_base = d_r25b["peak_fy_800"]
    d_mf = d_r25b["peak_fy_800_mf"] - d_r20["peak_fy_800_mf"]
    d_pinn = (fy_r25b_base - d_r25b["peak_fy_800_mf"]) - (fy_r20_base - d_r20["peak_fy_800_mf"])
    d_cam_25 = d_r25b["peak_fy_800_g2"] - fy_r25b_base
    d_t40_25 = d_r25b["peak_fy_800_t40"] - fy_r25b_base
    final_r25b_t40_g2 = fy_r20_base + d_mf + d_pinn + d_cam_25 + d_t40_25

    p6 = _base_meta(
        "bench_06_setup_delta_waterfall", domain, sub, "waterfall_cascade",
        "Hoosier R20 -> R25B Peak Lateral Force Attribution Waterfall (Fz = 800 N)",
        "Causal decomposition from R20 T_opt (0 deg) to R25B at gamma=-2 deg, T_s=40 C",
        f"R20 {fy_r20_base:.0f}N -> R25B {fy_r25b_base:.0f}N", "calibrated_model", src, cfgs,
        {"R20 T_opt": f"{fy_r20_base:.1f} N", "MF6.2 Delta": f"{d_mf:+.1f} N", "PINN Delta": f"{d_pinn:+.1f} N", "R25B (40C,-2deg)": f"{final_r25b_t40_g2:.1f} N"},
        "Waterfall attribution isolating MF6.2 base compound shift, PINN residual shift, camber, and cold-track temp.",
        figsize=[14.8, 7.2],
    )
    p6["axes"] = {
        "x_label": "Causal Factor",
        "x_unit": "-",
        "y_label": "Peak Lateral Force Fy",
        "y_unit": "N",
        "categories": [
            "R20 Peak Fy\n(T_opt, 0 deg)",
            "MF6.2 Carcass/\nCompound Delta",
            "PINN Residual\nDelta",
            "R25B Camber\n(0 -> -2 deg)",
            "R25B Cold Track\n(T_opt -> 40 C)",
            "R25B Net Fy\n(40 C, -2 deg)",
        ],
    }
    p6["series"] = [{
        "name": "Peak Fy Attribution",
        "y": [round(fy_r20_base, 2), round(d_mf, 2), round(d_pinn, 2), round(d_cam_25, 2), round(d_t40_25, 2), round(final_r25b_t40_g2, 2)],
        "step_types": ["total", "pos" if d_mf >= 0 else "neg", "pos" if d_pinn >= 0 else "neg", "pos" if d_cam_25 >= 0 else "neg", "pos" if d_t40_25 >= 0 else "neg", "total"],
    }]
    _emit(bench_dir, p6, schema, built)

    return built


def _write_compound_summary(
    out_dir: Path,
    compound_name: str,
    td: Dict[str, Any],
    ttc_round: int,
    ttc_val: Dict[str, Any],
    built: List[Dict[str, Any]],
) -> None:
    subtopic_counts: Dict[str, int] = {}
    for c in built:
        st = c.get("subtopic", "")
        subtopic_counts[st] = subtopic_counts.get(st, 0) + 1

    summary = {
        "compound": compound_name,
        "tire_id": td["tire_id"],
        "ttc_round": ttc_round,
        "total_chart_pairs": len(built),
        "subtopic_counts": subtopic_counts,
        "ttc_validation": ttc_val,
        "passivity_audit": {
            "grid_points": td["passivity_total"],
            "satisfied_points": td["passivity_ok"],
            "satisfaction_pct": round(100.0 * td["passivity_ok"] / td["passivity_total"], 4),
            "max_violation_w": round(td["max_passivity_violation_w"], 8),
        },
        "peak_fy_800n": round(td["peak_fy_800"], 3),
        "peak_fx_800n": round(td["peak_fx_800"], 3),
        "peak_mz_800n": round(td["peak_mz_800"], 3),
        "c_alpha_800n_deg": round(td["c_alpha_800"], 3),
        "sigma_alpha_800n_m": round(td["sigma_a_800"], 4),
        "t_opt_c": td["t_opt_c"],
        "p0_kpa": td["p0_kpa"],
        "charts": [c["chart_id"] for c in built],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compound_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def build_shared_tires_dossier() -> Dict[str, Any]:
    """Build >= 50-pair encyclopedia dossier for R20 (Round 9), R25B (Round 8), and Benchmark."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    ext_report = json.loads((TIRE_RESULTS_DIR / "EXTENSIVE_TIRE_MODEL_REPORT.json").read_text(encoding="utf-8"))
    ttc = ext_report["ttc_validation_comparison"]

    shared_dir = DOSSIERS_DIR / "shared_tires"
    _clean_shared_tires_dir(shared_dir)

    # Strictly separate compound instantiations (zero shared state or coefficients)
    tire_r20 = UniversalHybridTire("hoosier_16x75_10_r20")
    tire_r25b = UniversalHybridTire("hoosier_16x75_10_r25b")

    d_r20 = _eval_tire_compound(tire_r20, "R20")
    d_r25b = _eval_tire_compound(tire_r25b, "R25B")

    r20_dir = shared_dir / "hoosier_r20_round9"
    r25b_dir = shared_dir / "hoosier_r25b_round8"
    r20_cfg = "vd_correlation_lab/models/tire_mf62_pinn/universal/configs/hoosier_16x75_10_r20.json"
    r25b_cfg = "vd_correlation_lab/models/tire_mf62_pinn/universal/configs/hoosier_16x75_10_r25b.json"

    built_r20 = _build_compound_all(d_r20, r20_dir, "hoosier_r20_round9", "r20", r20_cfg, "TTC Round 9", schema)
    built_r25b = _build_compound_all(d_r25b, r25b_dir, "hoosier_r25b_round8", "r25b", r25b_cfg, "TTC Round 8", schema)
    built_bench = _build_06_benchmark(d_r20, d_r25b, r25b_dir / "06_r20_vs_r25b_benchmark", r20_cfg, r25b_cfg, schema)
    built_r25b_all = built_r25b + built_bench

    _write_compound_summary(r20_dir, "Hoosier 16.0x7.5-10 R20", d_r20, 9, ttc["R20_16x75_10_val"], built_r20)
    _write_compound_summary(r25b_dir, "Hoosier 16.0x7.5-10 R25B", d_r25b, 8, ttc["R25B_16x75_10_val"], built_r25b_all)

    validated = []
    plot_type_counts: Dict[str, int] = {}
    for jpath in sorted(shared_dir.rglob("data/*.json")):
        ppath = jpath.parent.parent / "figures" / f"{jpath.stem}.png"
        info = validate_dossier_pair(jpath, ppath, schema=schema, min_width_px=MIN_WIDTH_PX)
        validated.append(info)
        pt = json.loads(jpath.read_text(encoding="utf-8"))["plot_type"]
        plot_type_counts[pt] = plot_type_counts.get(pt, 0) + 1

    return {
        "r20_count": len(built_r20),
        "r25b_count": len(built_r25b_all),
        "total_pairs": len(validated),
        "min_width_px": min(v["width_px"] for v in validated),
        "plot_type_counts": plot_type_counts,
        "r20": [c["chart_id"] for c in built_r20],
        "r25b": [c["chart_id"] for c in built_r25b_all],
    }


if __name__ == "__main__":
    res = build_shared_tires_dossier()
    print(json.dumps(res, indent=2))

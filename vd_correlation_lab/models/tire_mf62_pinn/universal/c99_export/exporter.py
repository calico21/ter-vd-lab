#!/usr/bin/env python3
"""
Generate static C99 parameter initializer headers from UniversalHybridTire JSON configs
and run GCC -O3 parity + latency benchmark (< 2.0 us/wheel target).

Pure ASCII only.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.models.tire_mf62_pinn.universal import (  # noqa: E402
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)

C99_DIR = Path(__file__).resolve().parent


def _fmt_arr_1d(arr: np.ndarray) -> str:
    return ", ".join(f"{float(v):.12g}" for v in arr.reshape(-1))


def _fmt_arr_2d(arr: np.ndarray) -> str:
    rows = ["{" + _fmt_arr_1d(row) + "}" for row in arr]
    return "{\n        " + ",\n        ".join(rows) + "\n    }"


def export_tire_c99_header(tire: UniversalHybridTire, out_header: Path, var_name: str = "TER_TIRE_R20_PARAMS") -> Path:
    """Emit a pure zero-heap C99 static const struct initializer header."""
    c = tire.core
    th = tire.thermo.p
    pinn = tire.pinn
    ad = tire.adaptation

    mf_fields = [
        ("pcy1", "PCY1", 1.44), ("pdy1", "PDY1", 2.4), ("pdy2", "PDY2", -0.25), ("pdy3", "PDY3", 0.0),
        ("pey1", "PEY1", -0.2), ("pey2", "PEY2", 0.0), ("pey3", "PEY3", 0.0), ("pey4", "PEY4", 0.0), ("pey5", "PEY5", 0.0),
        ("pky1", "PKY1", 40.0), ("pky2", "PKY2", 2.0), ("pky3", "PKY3", 0.0),
        ("phy1", "PHY1", 0.0), ("phy2", "PHY2", 0.0), ("phy3", "PHY3", 0.0),
        ("pvy1", "PVY1", 0.0), ("pvy2", "PVY2", 0.0), ("pvy3", "PVY3", 0.0), ("pvy4", "PVY4", 0.0),
        ("ppy1", "PPY1", 0.0), ("ppy2", "PPY2", 0.0), ("ppy3", "PPY3", 0.0), ("ppy4", "PPY4", 0.0),
        ("pcx1", "PCX1", 1.5), ("pdx1", "PDX1", 2.1), ("pdx2", "PDX2", 0.0), ("pdx3", "PDX3", 0.0),
        ("pex1", "PEX1", -0.2), ("pex2", "PEX2", 0.0), ("pex3", "PEX3", 0.0), ("pex4", "PEX4", 0.0),
        ("pkx1", "PKX1", 40.0), ("pkx2", "PKX2", 0.0), ("pkx3", "PKX3", 0.0),
        ("phx1", "PHX1", 0.0), ("phx2", "PHX2", 0.0), ("pvx1", "PVX1", 0.0), ("pvx2", "PVX2", 0.0),
        ("ppx1", "PPX1", 0.0), ("ppx2", "PPX2", 0.0), ("ppx3", "PPX3", 0.0), ("ppx4", "PPX4", 0.0),
        ("rbx1", "RBX1", 12.0), ("rbx2", "RBX2", 10.0), ("rbx3", "RBX3", 0.0),
        ("rcx1", "RCX1", 1.02), ("rex1", "REX1", 0.1), ("rex2", "REX2", 0.0), ("rhx1", "RHX1", 0.0),
        ("rby1", "RBY1", 12.5), ("rby2", "RBY2", 11.0), ("rby3", "RBY3", 0.0), ("rby4", "RBY4", 0.0),
        ("rcy1", "RCY1", 1.0), ("rey1", "REY1", 0.1), ("rey2", "REY2", 0.0), ("rhy1", "RHY1", 0.0), ("rhy2", "RHY2", 0.0),
        ("rvy1", "RVY1", 0.0), ("rvy2", "RVY2", 0.0), ("rvy3", "RVY3", 0.0), ("rvy4", "RVY4", 0.0),
        ("rvy5", "RVY5", 1.9), ("rvy6", "RVY6", 10.0),
        ("qdz1", "QDZ1", 0.13), ("qdz2", "QDZ2", 0.0), ("qdz3", "QDZ3", 0.0), ("qdz4", "QDZ4", 0.0),
        ("qdz6", "QDZ6", 0.0), ("qdz7", "QDZ7", 0.0), ("qdz8", "QDZ8", 2.0), ("qdz9", "QDZ9", 0.0),
        ("qbz1", "QBZ1", 6.5), ("qbz2", "QBZ2", 2.5), ("qbz3", "QBZ3", 0.0), ("qbz4", "QBZ4", 0.0),
        ("qbz5", "QBZ5", 0.0), ("qbz9", "QBZ9", 8.0), ("qbz10", "QBZ10", 0.0), ("qcz1", "QCZ1", 1.65),
        ("qez1", "QEZ1", 0.0), ("qez2", "QEZ2", 1.5), ("qez3", "QEZ3", 0.0), ("qez4", "QEZ4", 0.0), ("qez5", "QEZ5", 0.0),
        ("qhz1", "QHZ1", 0.0), ("qhz2", "QHZ2", 0.0), ("qhz3", "QHZ3", 0.0), ("qhz4", "QHZ4", 0.0),
        ("ppz1", "PPZ1", 0.0), ("ppz2", "PPZ2", 0.0),
        ("ssz1", "SSZ1", 0.0), ("ssz2", "SSZ2", 0.04), ("ssz3", "SSZ3", 0.01), ("ssz4", "SSZ4", 0.0),
        ("qsx1", "QSX1", 0.0), ("qsx2", "QSX2", 2.0), ("qsx3", "QSX3", 0.05), ("ppmx1", "PPMX1", 0.0),
        ("qsy1", "QSY1", 0.015), ("qsy2", "QSY2", 0.0), ("qsy3", "QSY3", 0.001), ("qsy4", "QSY4", 0.0),
    ]

    lines = [
        "/* Auto-generated static zero-heap parameters for C99 UniversalHybridTire */",
        "#ifndef TER_UNIVERSAL_TIRE_DATA_H",
        "#define TER_UNIVERSAL_TIRE_DATA_H",
        '#include "ter_universal_tire.h"',
        "",
        f"static const TerTrackAdaptation {var_name}_ADAPT = {{",
        f"    .lambda_mux = {ad.lambda_mux:.12g},",
        f"    .lambda_muy = {ad.lambda_muy:.12g},",
        f"    .lambda_kx = {ad.lambda_kx:.12g},",
        f"    .lambda_ky = {ad.lambda_ky:.12g},",
        f"    .lambda_mz = {ad.lambda_mz:.12g},",
        f"    .lambda_therm = {ad.lambda_therm:.12g}",
        "};",
        "",
        f"static const TerUniversalTireParams {var_name} = {{",
        f"    .fz0 = {c.fz0:.12g}, .p0_pa = {c.p0_pa:.12g}, .r0_m = {c.r0:.12g},",
        f"    .v0_ms = {c.v0:.12g}, .fz_min_gate_n = {c.fz_min_gate:.12g}, .dfz_max = {c.dfz_max:.12g},",
    ]
    for c_name, mf_key, dflt in mf_fields:
        lines.append(f"    .{c_name} = {c._p(mf_key, dflt):.12g},")
    lines.extend([
        f"    .t_opt_c = {th.T_opt_c:.12g}, .t_spread_c = {th.T_spread_c:.12g},",
        f"    .mu_cold_floor = {th.mu_cold_floor:.12g}, .mu_overheat_floor = {th.mu_overheat_floor:.12g},",
        f"    .c_s = {th.C_s:.12g}, .c_b = {th.C_b:.12g}, .eta_s = {th.eta_s:.12g},",
        f"    .h_sb = {th.h_sb:.12g}, .h_road_base = {th.h_road_base:.12g},",
        f"    .h_air_base = {th.h_air_base:.12g}, .h_air_vel = {th.h_air_vel:.12g},",
        f"    .k_hyst = {th.k_hyst:.12g}, .k_brake_rim = {th.k_brake_rim:.12g}, .h_b_amb = {th.h_b_amb:.12g},",
        f"    .p_cold_pa = {th.P_cold_pa:.12g}, .t_cold_c = {th.T_cold_c:.12g},",
        f"    .t_amb_c = {th.T_amb_c:.12g}, .t_road_c = {th.T_road_c:.12g},",
        f"    .k_stiff_temp = {th.k_stiff_temp:.12g}, .k_stiff_press = {th.k_stiff_press:.12g},",
        f"    .sigma_kappa0 = {c.sigma_kappa0:.12g}, .sigma_alpha0 = {c.sigma_alpha0:.12g},",
        f"    .sigma_load_exp = {c.sigma_load_exp:.12g}, .sigma_press_exp = {c.sigma_press_exp:.12g},",
        f"    .v_low_ms = {c.v_low:.12g}, .q_v1 = {c.q_v1:.12g},",
        f"    .k_z0 = {c.k_z0:.12g}, .k_zp = {c.k_zp:.12g},",
        f"    .b_re = {c.b_re:.12g}, .d_re = {c.d_re:.12g}, .f_re = {c.f_re:.12g},",
        f"    .pinn_enabled = {1 if pinn.enabled else 0},",
        f"    .clip_fx_mu = {pinn.clip_fx_mu:.12g}, .clip_fy_mu = {pinn.clip_fy_mu:.12g},",
        f"    .clip_mz_norm = {pinn.clip_mz_norm:.12g}, .slip_gate_scale = {pinn.slip_gate_scale:.12g},",
        f"    .gamma_scale_rad = {pinn.gamma_scale_rad:.12g},",
        f"    .x_mean = {{{_fmt_arr_1d(pinn.x_mean)}}},",
        f"    .x_std = {{{_fmt_arr_1d(pinn.x_std)}}},",
        f"    .w1 = {_fmt_arr_2d(pinn.w1)},",
        f"    .b1 = {{{_fmt_arr_1d(pinn.b1)}}},",
        f"    .w2 = {_fmt_arr_2d(pinn.w2)},",
        f"    .b2 = {{{_fmt_arr_1d(pinn.b2)}}},",
        f"    .w3 = {_fmt_arr_2d(pinn.w3)},",
        f"    .b3 = {{{_fmt_arr_1d(pinn.b3)}}}",
        "};",
        "#endif",
    ])
    out_header.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_header


def run_c99_benchmark(compound: str = "R20") -> Dict[str, Any]:
    """Export C99 data header, compile double and float32 benchmarks with GCC -O3, and verify parity."""
    tire = UniversalHybridTire(TireConfig.for_compound(compound))
    data_h = C99_DIR / "ter_universal_tire_data.h"
    export_tire_c99_header(tire, data_h, var_name="TER_TIRE_PARAMS")

    # Python reference values on test points
    test_cases = [
        (0.05, 0.08, 850.0, -0.02, 83000.0, 58.0, 52.0, 18.0, 88.0, 1.0),
        (-0.12, -0.15, 1100.0, -0.03, 92000.0, 68.0, 60.0, 22.0, 108.0, 1.0),
        (0.0, 0.0, 0.0, 0.0, 83000.0, 55.0, 55.0, 15.0, 73.8, 1.0),
        (0.10, -0.05, 450.0, 0.01, 76000.0, 42.0, 38.0, 12.0, 60.0, 1.0),
    ]
    py_refs = []
    for k, a, fz, g, p_pa, ts, tb, vx, om, sd in test_cases:
        r = tire.evaluate(k, a, fz, g, p_hot_pa=p_pa, t_s_c=ts, t_b_c=tb, v_cx_ms=vx, omega_rads=om, side=sd)
        py_refs.append((float(r["Fx"]), float(r["Fy"]), float(r["Mz"]), float(r["Mx"]), float(r["My"]), float(r["R_e"])))

    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"compound": compound, "precision_modes": {}}

    for mode, flag in [("float64", []), ("float32", ["-DTER_TIRE_USE_FLOAT32"])]:
        exe = C99_DIR / f"benchmark_c99_{mode}"
        cmd = [
            "gcc", "-std=c99", "-O3", "-march=native", "-ffast-math",
            *flag,
            str(C99_DIR / "benchmark_c99.c"),
            str(C99_DIR / "ter_universal_tire.c"),
            "-I", str(C99_DIR),
            "-lm", "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        c_data = json.loads(proc.stdout)
        max_fx_err = max(abs(c_data["samples"][i]["fx"] - py_refs[i][0]) for i in range(len(test_cases)))
        max_fy_err = max(abs(c_data["samples"][i]["fy"] - py_refs[i][1]) for i in range(len(test_cases)))
        max_mz_err = max(abs(c_data["samples"][i]["mz"] - py_refs[i][2]) for i in range(len(test_cases)))
        results["precision_modes"][mode] = {
            "us_per_wheel": c_data["us_per_wheel"],
            "evals_per_sec": c_data["evals_per_sec"],
            "n_iters": c_data["n_iters"],
            "max_parity_err_fx_n": round(max_fx_err, 6),
            "max_parity_err_fy_n": round(max_fy_err, 6),
            "max_parity_err_mz_nm": round(max_mz_err, 6),
            "zero_load_fx": c_data["samples"][2]["fx"],
            "zero_load_fy": c_data["samples"][2]["fy"],
        }
        print(
            f"[c99-bench {mode}] {c_data['us_per_wheel']:.4f} us/wheel | "
            f"max_err(Fx={max_fx_err:.2e}, Fy={max_fy_err:.2e}, Mz={max_mz_err:.2e})",
            flush=True,
        )

    bench_path = out_dir / "c99_benchmark.json"
    bench_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_c99_benchmark("R20")

#!/usr/bin/env python3
"""
Orchestrator for TeR26 (RWD) Technical Dossier:
  - Calls build_ter26_part1() (Domains 01..06, 33 pairs) + build_ter26_part2()
    (Domains 07..12, 38 pairs) when rebuild_parts=True, or reads existing
    ter26/*/data/*.json when rebuild_parts=False.
  - Compiles vd_correlation_lab/dossiers/ter26/vehicle_summary.json from live
    SSOT configs, TeRSuspensionV2, and validated blind track telemetry results.

Pure ASCII only. Zero invented data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vd_correlation_lab.analysis.visualization.dossier_style import (
    assert_no_nan_inf,
    assert_pure_ascii,
)
from vd_correlation_lab.dossiers._physics_helpers import (
    compute_aero_maps,
    compute_brakes_and_powertrain,
    compute_mass_roll_pitch_summary,
    load_car_configs,
)
from vd_correlation_lab.models.suspension.v2 import TeRSuspensionV2

DOSSIERS_DIR = REPO_ROOT / "vd_correlation_lab" / "dossiers"
TER26_DIR = DOSSIERS_DIR / "ter26"
TER26_CONFIG_ROOT = REPO_ROOT / "src" / "mirena_sim" / "Scenes" / "Vehicle" / "configs" / "ter26"
RESULTS_DIR = REPO_ROOT / "vd_correlation_lab" / "results"


def _round_dict(d: Dict[str, Any], ndigits: int = 5) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, ndigits)
        else:
            out[k] = v
    return out


def _collect_existing_charts(veh_dir: Path) -> List[Dict[str, Any]]:
    charts: List[Dict[str, Any]] = []
    for jpath in sorted(veh_dir.rglob("data/*.json")):
        charts.append(json.loads(jpath.read_text(encoding="utf-8")))
    return charts


def build_ter26_dossier(rebuild_parts: bool = True) -> Dict[str, Any]:
    """Build or index all TeR26 dossier charts and write vehicle_summary.json."""
    if rebuild_parts:
        from vd_correlation_lab.dossiers.build_ter26_part1 import build_ter26_part1
        from vd_correlation_lab.dossiers.build_ter26_part2 import build_ter26_part2

        charts_p1 = build_ter26_part1()
        charts_p2 = build_ter26_part2()
        charts = charts_p1 + charts_p2
    else:
        charts = _collect_existing_charts(TER26_DIR)

    if len(charts) < 25:
        raise RuntimeError(f"Expected >= 25 TeR26 charts, found {len(charts)}")

    cfgs = load_car_configs(TER26_CONFIG_ROOT)
    susp = TeRSuspensionV2.from_vehicle("ter26")
    summary = compute_mass_roll_pitch_summary(cfgs, susp)
    aero = compute_aero_maps(cfgs, summary)
    pt = compute_brakes_and_powertrain(cfgs, aero, summary)

    bench = json.loads(
        (RESULTS_DIR / "05_all_telemetry_signals_vs_model" / "TER26_HYGIENE_BLIND_BENCHMARK.json").read_text(
            encoding="utf-8"
        )
    )
    ymd_audit = json.loads(
        (RESULTS_DIR / "08_model_complexity_comparison" / "DEEP_VD_YMD_HANDLING_AUDIT_TER27.json").read_text(
            encoding="utf-8"
        )
    )

    ol_horiz = bench["openloop_horizon_05s"]["models"]
    veh_summary: Dict[str, Any] = {
        "schema_version": "ter26_vehicle_summary_v1",
        "vehicle_id": "ter26",
        "display_name": "TeR26 (RWD)",
        "drivetrain": "RWD",
        "tire_compound": "hoosier_16x7.5_10_r20 (TTC Round 9)",
        "telemetry_status": "validated_blind_track_telemetry",
        "blind_run_id": "20261004T095356.855Z",
        "ssot_physics": _round_dict(summary, 5),
        "aero": {
            "cl_a_m2": round(float(aero["cla"]), 4),
            "cd_a_m2": round(float(aero["cda"]), 4),
            "l_over_d": round(float(aero["l_over_d"]), 4),
            "aero_balance_front_pct": round(float(aero["ab_f_pct"]), 2),
            "rh_stall_mm": round(float(aero["rh_stall_mm"]), 2),
            "f_down_100kmh_n": round(float(aero["f_down_100kmh"]), 2),
            "rh_f_100kmh_mm": round(float(aero["rh_f_100kmh_mm"]), 2),
        },
        "powertrain": {
            "drive_type": "RWD",
            "n_motors": int(pt["n_motors"]),
            "gear_ratio": float(pt["gear_ratio"]),
            "peak_wheel_force_n": round(float(pt["peak_f_wheel_n"]), 2),
            "v_max_kmh": round(float(pt["v_max_kmh"]), 2),
            "regen_max_kw": float(pt["regen_max_kw"]),
            "static_bias_pct": float(pt["static_bias_pct"]),
        },
        "fsg_points_rwd_ref": ymd_audit["tradeoff_4wd_inhub_vs_rwd_260kg"]["rwd_260kg_points"],
        "blind_correlation_44dof": bench["models"]["44dof_casadi"]["after_full"],
        "openloop_05s_44dof": ol_horiz["44dof_casadi"]["0.50s"],
        "n_charts": len(charts),
        "charts": [c["chart_id"] for c in charts],
    }

    assert_pure_ascii(veh_summary, context="ter26_vehicle_summary")
    assert_no_nan_inf(veh_summary, context="ter26_vehicle_summary")
    (TER26_DIR / "vehicle_summary.json").write_text(json.dumps(veh_summary, indent=2) + "\n", encoding="utf-8")
    return veh_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TeR26 Technical Dossier and vehicle_summary.json.")
    parser.add_argument(
        "--no-rebuild-parts",
        action="store_true",
        help="Read existing ter26/*/data/*.json instead of re-running part1/part2.",
    )
    args = parser.parse_args()
    summary = build_ter26_dossier(rebuild_parts=not args.no_rebuild_parts)
    print(f"Built TeR26 dossier summary: {summary['n_charts']} charts across 12 domains.")


if __name__ == "__main__":
    main()

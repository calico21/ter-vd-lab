#!/usr/bin/env python3
"""
Orchestrator for TeR27 (4WD In-Hub) Technical Dossier:
  - Calls build_ter27_part1() (Domains 01..06, 36 pairs) + build_ter27_part2()
    (Domains 07..12, 37 pairs) when rebuild_parts=True, or reads existing
    ter27/*/data/*.json when rebuild_parts=False.
  - Compiles vd_correlation_lab/dossiers/ter27/vehicle_summary.json from live
    SSOT configs, TeRSuspensionV2, and validated V-model/SIL audit results.
  - Enforces strict telemetry_status == "pending_track_telemetry".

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
TER27_DIR = DOSSIERS_DIR / "ter27"
TER27_CONFIG_ROOT = REPO_ROOT / "src" / "mirena_sim" / "Scenes" / "Vehicle" / "configs" / "ter27"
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


def build_ter27_dossier(rebuild_parts: bool = True) -> Dict[str, Any]:
    """Build or index all TeR27 dossier charts and write vehicle_summary.json."""
    if rebuild_parts:
        from vd_correlation_lab.dossiers.build_ter27_part1 import build_ter27_part1
        from vd_correlation_lab.dossiers.build_ter27_part2 import build_ter27_part2

        charts_p1 = build_ter27_part1()
        charts_p2 = build_ter27_part2()
        charts = charts_p1 + charts_p2
    else:
        charts = _collect_existing_charts(TER27_DIR)

    if len(charts) < 25:
        raise RuntimeError(f"Expected >= 25 TeR27 charts, found {len(charts)}")

    status_path = TER27_DIR / "12_telemetry_correlation" / "telemetry_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"Missing required telemetry status file: {status_path}")
    status_doc = json.loads(status_path.read_text(encoding="utf-8"))
    if status_doc.get("telemetry_status") != "pending_track_telemetry":
        raise ValueError(f"Unexpected TeR27 telemetry_status: {status_doc.get('telemetry_status')}")

    cfgs = load_car_configs(TER27_CONFIG_ROOT)
    susp = TeRSuspensionV2.from_vehicle("ter27")
    summary = compute_mass_roll_pitch_summary(cfgs, susp)
    aero = compute_aero_maps(cfgs, summary)
    pt = compute_brakes_and_powertrain(cfgs, aero, summary)

    ctrl = json.loads(
        (RESULTS_DIR / "03_torque_vectoring_and_4wd_control" / "CONTROL_4WD_POWERTRAIN_AUDIT_TER27.json").read_text(
            encoding="utf-8"
        )
    )
    ev_res = json.loads(
        (RESULTS_DIR / "04_setup_and_fsg_optimization" / "event_optimization_results.json").read_text(encoding="utf-8")
    )
    vmodel = json.loads(
        (RESULTS_DIR / "05_all_telemetry_signals_vs_model" / "DEEP_VALIDATION_VMODEL_AUDIT_TER27.json").read_text(
            encoding="utf-8"
        )
    )
    ymd_audit = json.loads(
        (RESULTS_DIR / "08_model_complexity_comparison" / "DEEP_VD_YMD_HANDLING_AUDIT_TER27.json").read_text(
            encoding="utf-8"
        )
    )

    fsg_rub = ev_res["FSG_RUBBERED"]["fsg_score_comparison"]
    mc = vmodel["monte_carlo_fsg_uncertainty_propagation"]
    sk_mc = mc["skidpad_s"]
    ax_mc = mc["autocross_1184m_s"]
    en_mc = mc["endurance_22km_s"]

    veh_summary: Dict[str, Any] = {
        "schema_version": "ter27_vehicle_summary_v1",
        "vehicle_id": "ter27",
        "display_name": "TeR27 (4WD In-Hub)",
        "drivetrain": "4WD_IN_HUB",
        "tire_compound": "hoosier_16x7.5_10_r20 (TTC Round 9)",
        "telemetry_status": "pending_track_telemetry",
        "track_sessions_available": 0,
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
            "drive_type": "4WD",
            "n_motors": int(pt["n_motors"]),
            "gear_ratio": float(pt["gear_ratio"]),
            "peak_wheel_force_n": round(float(pt["peak_f_wheel_n"]), 2),
            "v_max_kmh": round(float(pt["v_max_kmh"]), 2),
            "regen_max_kw": float(pt["regen_max_kw"]),
            "static_bias_pct": float(pt["static_bias_pct"]),
        },
        "ecu_c99_wcet_ms": ctrl["c99_deterministic_execution_and_parity"]["stm32f405_wcet_ms"],
        "fsg_points_4wd_280kg": ymd_audit["tradeoff_4wd_inhub_vs_rwd_260kg"]["4wd_280kg_points"],
        "fsg_optimization_fsg_rubbered": fsg_rub,
        "mc_uncertainty": {
            "n_monte_carlo": int(mc["n_monte_carlo"]),
            "skidpad_p50_s": sk_mc["p50"],
            "autocross_p50_s": ax_mc["p50"],
            "endurance_22km_p50_s": en_mc["p50"],
        },
        "n_charts": len(charts),
        "charts": [c["chart_id"] for c in charts],
    }

    assert_pure_ascii(veh_summary, context="ter27_vehicle_summary")
    assert_no_nan_inf(veh_summary, context="ter27_vehicle_summary")
    (TER27_DIR / "vehicle_summary.json").write_text(json.dumps(veh_summary, indent=2) + "\n", encoding="utf-8")
    return veh_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TeR27 Technical Dossier and vehicle_summary.json.")
    parser.add_argument(
        "--no-rebuild-parts",
        action="store_true",
        help="Read existing ter27/*/data/*.json instead of re-running part1/part2.",
    )
    args = parser.parse_args()
    summary = build_ter27_dossier(rebuild_parts=not args.no_rebuild_parts)
    print(f"Built TeR27 dossier summary: {summary['n_charts']} charts across 12 domains.")


if __name__ == "__main__":
    main()

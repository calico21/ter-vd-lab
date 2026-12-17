#!/usr/bin/env python3
"""
Master Technical Dossier Generator:
Recursively indexes and/or builds all four dossier trees (supporting nested thematic
subfolders <group>/<domain>/<subtopic>/data/<plot_id>.json <-> figures/<plot_id>.png):
  1. shared_tires/ (hoosier_r20_round9, hoosier_r25b_round8)
  2. ter26/ (Domains 01..12 + vehicle_summary.json)
  3. ter27/ (Domains 01..12 + vehicle_summary.json + pending_track_telemetry status)
  4. comparison_ter26_vs_ter27/ (Domains 01..04 + comparison_summary.json)
and compiles vd_correlation_lab/dossiers/catalog.json.

Pure ASCII only.
"""

from __future__ import annotations

import argparse
import datetime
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
from vd_correlation_lab.dossiers.build_comparison_dossier import build_comparison_dossier
from vd_correlation_lab.dossiers.build_shared_tires_dossier import build_shared_tires_dossier
from vd_correlation_lab.dossiers.build_ter26_dossier import build_ter26_dossier
from vd_correlation_lab.dossiers.build_ter27_dossier import build_ter27_dossier

DOSSIERS_DIR = REPO_ROOT / "vd_correlation_lab" / "dossiers"


def build_all_dossiers(catalog_only: bool = False) -> Dict[str, Any]:
    """Build or recursively re-index all four dossier groups and write catalog.json."""
    if catalog_only:
        shared_count = len(list((DOSSIERS_DIR / "shared_tires").rglob("data/*.json")))
        ter26_res = build_ter26_dossier(rebuild_parts=False)
        ter27_res = build_ter27_dossier(rebuild_parts=False)
        cmp_res = build_comparison_dossier(rebuild_charts=False)
    else:
        tires_res = build_shared_tires_dossier()
        shared_count = sum(len(v) for v in tires_res.values()) if isinstance(tires_res, dict) else len(tires_res)
        ter26_res = build_ter26_dossier(rebuild_parts=True)
        ter27_res = build_ter27_dossier(rebuild_parts=True)
        cmp_res = build_comparison_dossier(rebuild_charts=True)

    entries: List[Dict[str, Any]] = []
    for jpath in sorted(DOSSIERS_DIR.rglob("data/*.json")):
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        ppath = jpath.parent.parent / "figures" / f"{jpath.stem}.png"
        rel_parts = jpath.relative_to(DOSSIERS_DIR).parts
        group_name = rel_parts[0] if len(rel_parts) >= 1 else ""
        domain_name = rel_parts[1] if len(rel_parts) >= 2 else payload["domain"]
        subtopic = "/".join(rel_parts[2:-2]) if len(rel_parts) > 4 else ""
        entries.append(
            {
                "chart_id": payload["chart_id"],
                "group": group_name,
                "vehicle_id": payload["vehicle_id"],
                "domain": domain_name,
                "subtopic": subtopic,
                "plot_type": payload["plot_type"],
                "title": payload["title"],
                "evidence_level": payload["evidence_level"],
                "source_model": payload["source_model"],
                "model_correlation_ref": payload["model_correlation_ref"],
                "json_relpath": str(jpath.relative_to(DOSSIERS_DIR)),
                "png_relpath": str(ppath.relative_to(DOSSIERS_DIR)),
            }
        )

    catalog: Dict[str, Any] = {
        "schema_version": "ter_vd_dossier_catalog_v2_recursive",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "layout_convention": "<group>/<domain>/[<subtopic>/]data/<plot_id>.json + figures/<plot_id>.png",
        "counts": {
            "total_chart_pairs": len(entries),
            "shared_tires": shared_count,
            "ter26": ter26_res["n_charts"],
            "ter27": ter27_res["n_charts"],
            "comparison_ter26_vs_ter27": cmp_res["n_charts"],
        },
        "telemetry_status": {
            "ter26": ter26_res["telemetry_status"],
            "ter27": ter27_res["telemetry_status"],
        },
        "charts": entries,
    }
    assert_pure_ascii(catalog, context="catalog.json")
    assert_no_nan_inf(catalog, context="catalog.json")
    (DOSSIERS_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or re-index all TeR Vehicle Dynamics dossiers.")
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Re-index existing generated dossier charts and update summaries + catalog.json without rebuilding Wave-1 parts.",
    )
    args = parser.parse_args()
    cat = build_all_dossiers(catalog_only=args.catalog_only)
    print(json.dumps(cat["counts"], indent=2))


if __name__ == "__main__":
    main()

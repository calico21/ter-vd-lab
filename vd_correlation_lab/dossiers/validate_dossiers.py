#!/usr/bin/env python3
"""
Recursive Automated QA Validator for vd_correlation_lab/dossiers/:
Checks:
  1. Recursive 1-to-1 parity across nested subfolders between **/data/<plot_id>.json
     and **/figures/<plot_id>.png (0 orphan JSONs, 0 orphan PNGs, 0 PNGs outside figures/).
  2. 100% chart_data_schema.json conformance, 0 NaN/Inf, 0 '...' ellipsis truncation.
  3. 100% pure ASCII across every .py, .json, .md file in dossiers/.
  4. Every PNG has width >= 3800 px, 300 DPI metadata, size > 20 KB, 4 white corners (255,255,255).
  5. total_verified_pairs >= 260 and all 30 top-level domain folders (2 shared_tires, 12 ter26,
     12 ter27, 4 comparison_ter26_vs_ter27) populated cleanly.
  6. Strict recursive ter27/12_telemetry_correlation pending_track_telemetry audit.
  7. catalog.json exact consistency with recursive filesystem counts.
"""

from __future__ import annotations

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
    validate_dossier_pair,
)

DOSSIERS_DIR = REPO_ROOT / "vd_correlation_lab" / "dossiers"
SCHEMA_PATH = DOSSIERS_DIR / "_schema" / "chart_data_schema.json"

GROUP_DOMAIN_COUNTS = {
    "shared_tires": 2,
    "ter26": 12,
    "ter27": 12,
    "comparison_ter26_vs_ter27": 4,
}


def run_qa_audit(min_pairs: int = 460, min_width_px: int = 3800) -> Dict[str, Any]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # 1. Pure ASCII across all text files + zero NaN/Inf in JSONs
    text_checked = 0
    for ext in ("*.py", "*.json", "*.md"):
        for fpath in sorted(DOSSIERS_DIR.rglob(ext)):
            txt = fpath.read_text(encoding="utf-8")
            assert_pure_ascii(txt, context=str(fpath.relative_to(DOSSIERS_DIR)))
            if fpath.suffix == ".json":
                obj = json.loads(txt)
                assert_no_nan_inf(obj, context=str(fpath.relative_to(DOSSIERS_DIR)))
            text_checked += 1

    # 2. Recursive strict 1-to-1 **/data/*.json <-> **/figures/*.png parity
    jsons = sorted(DOSSIERS_DIR.rglob("data/*.json"))
    pngs = sorted(DOSSIERS_DIR.rglob("figures/*.png"))
    json_keys = {p.parent.parent / p.stem for p in jsons}
    png_keys = {p.parent.parent / p.stem for p in pngs}
    orphan_jsons = sorted(str(k.relative_to(DOSSIERS_DIR)) for k in (json_keys - png_keys))
    orphan_pngs = sorted(str(k.relative_to(DOSSIERS_DIR)) for k in (png_keys - json_keys))
    assert not orphan_jsons, f"Orphan JSONs without matching PNG: {orphan_jsons}"
    assert not orphan_pngs, f"Orphan PNGs without matching JSON: {orphan_pngs}"

    for p in sorted(DOSSIERS_DIR.rglob("*.png")):
        if p.parent.name == "_assets":
            continue
        assert p.parent.name == "figures", f"PNG outside figures/ subfolder: {p}"

    # 3. Validate domain folder tree counts recursively (30 domain folders)
    domain_counts: Dict[str, int] = {}
    for grp, expected_n_doms in GROUP_DOMAIN_COUNTS.items():
        gdir = DOSSIERS_DIR / grp
        assert gdir.is_dir(), f"Missing dossier group folder: {grp}"
        dom_dirs = sorted(d for d in gdir.iterdir() if d.is_dir())
        assert len(dom_dirs) == expected_n_doms, (
            f"Group {grp} has {len(dom_dirs)} domain dirs, expected {expected_n_doms}"
        )
        for ddir in dom_dirs:
            d_jsons = sorted(ddir.rglob("data/*.json"))
            d_pngs = sorted(ddir.rglob("figures/*.png"))
            assert len(d_jsons) == len(d_pngs), f"Mismatch in {grp}/{ddir.name}"
            assert len(d_jsons) >= 12, f"Domain {grp}/{ddir.name} has {len(d_jsons)} < 12 plates"
            domain_counts[f"{grp}/{ddir.name}"] = len(d_jsons)

    assert len(domain_counts) == 30, f"Expected 30 domain folders, found {len(domain_counts)}"

    # 4. Validate every single pair against JSONSchema + PNG pixel/DPI/width + zero '...'
    pair_stats: List[Dict[str, Any]] = []
    min_w = 100000
    min_sz = 10**9
    plot_type_counts: Dict[str, int] = {}
    for jpath in jsons:
        ppath = jpath.parent.parent / "figures" / f"{jpath.stem}.png"
        st = validate_dossier_pair(jpath, ppath, schema=schema, min_width_px=min_width_px)
        pair_stats.append(st)
        min_w = min(min_w, st["width_px"])
        min_sz = min(min_sz, st["size_bytes"])
        d_raw = json.loads(jpath.read_text(encoding="utf-8"))
        pt = d_raw["plot_type"]
        plot_type_counts[pt] = plot_type_counts.get(pt, 0) + 1
        if pt == "multi_line":
            has_context = bool(
                d_raw.get("target_bands")
                or d_raw.get("regime_zones")
                or d_raw.get("design_points")
                or d_raw.get("design_markers")
            )
            assert has_context, f"Bare multi_line without regime_zones/target_bands/design_points: {jpath.name}"

    assert len(pair_stats) >= min_pairs, f"Expected >= {min_pairs} verified pairs, got {len(pair_stats)}"
    assert plot_type_counts.get("surface_3d", 0) == 0, f"Forbidden 3D charts found: {plot_type_counts}"
    assert plot_type_counts.get("contour_topographic", 0) <= 45, (
        f"Too many contour_topographic maps ({plot_type_counts.get('contour_topographic', 0)} > 45)"
    )
    assert plot_type_counts.get("grouped_bar", 0) == 0, (
        f"Forbidden grouped_bar charts remain ({plot_type_counts.get('grouped_bar', 0)})"
    )

    for src_path in [REPO_ROOT / "vd_correlation_lab" / "analysis" / "visualization" / "dossier_style.py"] + sorted(DOSSIERS_DIR.glob("build_*.py")):
        src_txt = src_path.read_text(encoding="utf-8")
        assert "projection='3d'" not in src_txt and 'projection="3d"' not in src_txt, f"Forbidden 3D projection in {src_path.name}"
        if src_path.name != "dossier_style.py":
            assert '"surface_3d"' not in src_txt and "'surface_3d'" not in src_txt, f"Forbidden surface_3d in {src_path.name}"

    # 5. Strict TeR27 telemetry_status == pending_track_telemetry check (recursively)
    t27_status = json.loads(
        (DOSSIERS_DIR / "ter27" / "12_telemetry_correlation" / "telemetry_status.json").read_text(encoding="utf-8")
    )
    assert t27_status["telemetry_status"] == "pending_track_telemetry"
    assert int(t27_status["track_sessions_available"]) == 0
    t27_telem_jsons = sorted((DOSSIERS_DIR / "ter27" / "12_telemetry_correlation").rglob("data/*.json"))
    assert len(t27_telem_jsons) >= 4, "Missing ter27/12_telemetry_correlation charts"
    for jpath in t27_telem_jsons:
        d = json.loads(jpath.read_text(encoding="utf-8"))
        assert d["evidence_level"] == "pending_track_telemetry", (
            f"Unexpected evidence_level in {jpath.name}: {d['evidence_level']}"
        )

    # 6. Catalog consistency
    catalog = json.loads((DOSSIERS_DIR / "catalog.json").read_text(encoding="utf-8"))
    assert int(catalog["counts"]["total_chart_pairs"]) == len(jsons)
    assert len(catalog["charts"]) == len(jsons)
    assert catalog["telemetry_status"]["ter27"] == "pending_track_telemetry"
    assert catalog["telemetry_status"]["ter26"] == "validated_blind_track_telemetry"

    return {
        "qa_passed": True,
        "text_files_ascii_checked": text_checked,
        "n_domain_folders": len(domain_counts),
        "total_verified_pairs": len(pair_stats),
        "counts": catalog["counts"],
        "plot_type_counts": plot_type_counts,
        "domain_counts": domain_counts,
        "min_png_width_px": min_w,
        "min_png_size_kb": round(min_sz / 1024.0, 1),
        "orphan_jsons": len(orphan_jsons),
        "orphan_pngs": len(orphan_pngs),
        "ter27_telemetry_status": t27_status["telemetry_status"],
    }


if __name__ == "__main__":
    report = run_qa_audit()
    print(json.dumps(report, indent=2))

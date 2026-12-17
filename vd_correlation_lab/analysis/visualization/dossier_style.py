#!/usr/bin/env python3
"""
Encyclopedia Technical Dossier Visualization Engine (Tecnun eRacing Corporate Design Standard).

Enforces strict Physics -> data/<plot_id>.json -> figures/<plot_id>.png 1-to-1 parity:
  - render_chart_from_json(json_path, png_path) reads ONLY <plot_id>.json
  - Strictly light mode (#FFFFFF figure & axes, 4 corners == (255, 255, 255))
  - Charcoal (#111111), Tecnun Gold (#B8860B / #C59B27 / #8C6200), Graphite (#3D3D3D),
    Silver (#7A7A7A), Technical Red (#B22222 limits), Forest Green (#1E6B52 targets)
  - Scientific colormaps (cividis, viridis, RdBu_r, corporate_gold) for topographic/3D plots
  - Native renderers: parallel_coordinates, contour_topographic, waterfall_cascade,
    phase_portrait, density_2d_kde, violin_mc, polar_rose, bode_dual, tornado_sensitivity,
    scatter_regression, grouped_bar, radar_bar, boxplot_mc, ggv, ymd, multi_line, multi_panel
  - ZERO '...' ellipsis truncation in titles, subtitles, or footers (dynamic wrap/scale)
  - 300 DPI metadata, width >= 3800 px, size > 20 KB, 100% pure ASCII, zero NaN/Inf
"""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import jsonschema
import matplotlib
import matplotlib as mpl

if mpl.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
    try:
        matplotlib.use("Agg")
    except Exception:
        pass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde

ASSETS_DIR = Path(__file__).resolve().parents[2] / "dossiers" / "_assets"
WORDMARK_PATH = ASSETS_DIR / "tecnun_eracing_wordmark_light.png"
ICON_PATH = ASSETS_DIR / "tecnun_eracing_icon_light.png"

DOSSIER_PALETTE: Dict[str, str] = {
    "charcoal": "#111111",
    "tech_blue": "#1B365D",
    "signal_blue": "#0055CC",
    "gold": "#B8860B",
    "gold_bright": "#C59B27",
    "gold_dark": "#8C6200",
    "amber": "#D97706",
    "graphite": "#3D3D3D",
    "silver": "#7A7A7A",
    "red_limit": "#B22222",
    "green_valid": "#1E6B52",
    "ivory": "#FAFAFA",
    "bronze": "#5A4A2F",
    # Compatibility aliases mapped strictly onto corporate palette
    "deep_navy": "#1B365D",
    "ocean_blue": "#0055CC",
    "crimson": "#B22222",
    "teal": "#1E6B52",
    "purple": "#5A4A2F",
    "slate": "#7A7A7A",
    "light_slate": "#D4C59B",
    "grid": "#E5E7EB",
    "spine": "#222222",
    "text": "#111111",
    "muted": "#3D3D3D",
    "bg_fig": "#FFFFFF",
    "bg_ax": "#FFFFFF",
    "bg_box": "#FAFAFA",
}

DOSSIER_COLOR_CYCLE: List[str] = [
    DOSSIER_PALETTE["tech_blue"],
    DOSSIER_PALETTE["gold"],
    DOSSIER_PALETTE["green_valid"],
    DOSSIER_PALETTE["red_limit"],
    DOSSIER_PALETTE["charcoal"],
    DOSSIER_PALETTE["amber"],
    DOSSIER_PALETTE["graphite"],
    DOSSIER_PALETTE["silver"],
]

CORPORATE_HEAT_CMAP = LinearSegmentedColormap.from_list(
    "tecnun_gold_charcoal",
    ["#FAFAFA", "#F2E2B6", "#C59B27", "#8C6200", "#1E1E1E"],
)

EVIDENCE_STYLE: Dict[str, Tuple[str, str, str, str]] = {
    "measured_telemetry": ("MEASURED", "#1E6B52", "#F4FAF7", "#1E6B52"),
    "calibrated_model": ("CALIBRATED", "#111111", "#FAFAFA", "#C59B27"),
    "predicted_sim": ("PREDICTED SIM", "#8C6200", "#FAFAFA", "#C59B27"),
    "experimental_ttc": ("TTC LAB", "#3D3D3D", "#FAFAFA", "#B8860B"),
    "pending_track_telemetry": ("PENDING TRACK", "#B22222", "#FFF8F8", "#B22222"),
}

_KPI_LOC_MAP: Dict[str, Tuple[float, float, str, str]] = {
    "upper right": (0.98, 0.965, "right", "top"),
    "upper left": (0.02, 0.965, "left", "top"),
    "lower right": (0.98, 0.035, "right", "bottom"),
    "lower left": (0.02, 0.035, "left", "bottom"),
    "lower center": (0.50, 0.035, "center", "bottom"),
    "upper center": (0.50, 0.965, "center", "top"),
}


def _resolve_cmap(name: Optional[str], default: str = "cividis") -> Any:
    key = (name or default).strip()
    if key == "corporate_gold":
        return CORPORATE_HEAT_CMAP
    if key in ("cividis", "viridis", "RdBu_r"):
        return plt.get_cmap(key)
    return CORPORATE_HEAT_CMAP


def apply_dossier_style(dpi: int = 300) -> None:
    """Apply clean light-mode Tecnun eRacing IEEE/FSG styling."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": dpi,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "figure.edgecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": DOSSIER_PALETTE["spine"],
            "axes.linewidth": 0.95,
            "axes.labelcolor": DOSSIER_PALETTE["charcoal"],
            "axes.titlecolor": DOSSIER_PALETTE["charcoal"],
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.labelsize": 9.2,
            "axes.labelpad": 5.0,
            "axes.prop_cycle": mpl.cycler(color=DOSSIER_COLOR_CYCLE),
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.45,
            "xtick.color": DOSSIER_PALETTE["graphite"],
            "ytick.color": DOSSIER_PALETTE["graphite"],
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 9.0,
            "legend.facecolor": "#FAFAFA",
            "legend.edgecolor": "#C59B27",
            "legend.framealpha": 0.94,
            "legend.fontsize": 7.9,
            "legend.borderpad": 0.45,
            "lines.linewidth": 1.95,
            "lines.markersize": 4.8,
        }
    )


def assert_pure_ascii(obj: Any, context: str = "root") -> None:
    """Recursively verify every key and string is strictly 7-bit ASCII."""
    if isinstance(obj, str):
        for idx, ch in enumerate(obj):
            if ord(ch) > 127:
                raise ValueError(f"Non-ASCII char {ch!r} (U+{ord(ch):04X}) at {context}[{idx}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_pure_ascii(str(k), f"{context}.{k}")
            assert_pure_ascii(v, f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_pure_ascii(item, f"{context}[{i}]")


def assert_no_nan_inf(obj: Any, context: str = "root") -> None:
    """Recursively verify no float is NaN or +/-Inf."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj} at {context}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_no_nan_inf(item, f"{context}[{i}]")


def _axis_label(name: str, unit: str) -> str:
    unit = (unit or "").strip()
    if not unit or unit == "-" or f"[{unit}]" in name:
        return name
    return f"{name} [{unit}]"


def _format_kpis(kpis: Dict[str, Any], max_items: int = 8) -> str:
    lines: List[str] = []
    for idx, (k, v) in enumerate(kpis.items()):
        if idx >= max_items:
            break
        if isinstance(v, float):
            if abs(v) >= 1000.0 or (0.0 < abs(v) < 1e-2):
                lines.append(f"{k}: {v:.4g}")
            else:
                lines.append(f"{k}: {v:.3f}")
        elif isinstance(v, dict):
            val = v.get("value", v.get("val", ""))
            unit = v.get("unit", "")
            lines.append(f"{k}: {val} {unit}".strip())
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines)


def _add_dossier_header(fig: Figure, data: Dict[str, Any]) -> None:
    """Render full non-truncated header with dynamic sizing/wrapping + logo + spec badge."""
    title = str(data["title"]).strip()
    subtitle = f"{str(data['subtitle']).strip()}  |  Ref: {str(data['model_correlation_ref']).strip()}"
    ev = data["evidence_level"]
    ev_tag, fg_c, bg_c, bd_c = EVIDENCE_STYLE.get(
        ev, ("MODEL", "#111111", "#FAFAFA", "#C59B27")
    )
    badge = data.get("badge") or f"{data['vehicle_id']} | {data['source_model']}"
    badge_line = f"{badge} | [{ev_tag}]"

    # Dynamic title sizing / wrapping (never truncate with '...')
    if len(title) <= 68:
        title_txt, title_fs = title, 12.2
    elif len(title) <= 84:
        title_txt, title_fs = title, 10.6
    else:
        title_txt = textwrap.fill(title, width=86)
        title_fs = 9.4

    two_line_title = "\n" in title_txt
    sub_y = 0.921 if two_line_title else 0.940
    if len(subtitle) <= 108:
        sub_txt, sub_fs = subtitle, 8.0
    elif len(subtitle) <= 135:
        sub_txt, sub_fs = subtitle, 7.2
    else:
        sub_txt = textwrap.fill(subtitle, width=132)
        sub_fs = 6.9
    rule_y = 0.884 if (two_line_title and "\n" in sub_txt) else 0.896

    fig.text(
        0.015,
        0.978,
        title_txt,
        ha="left",
        va="top",
        fontsize=title_fs,
        fontweight="bold",
        color=DOSSIER_PALETTE["charcoal"],
    )
    fig.text(
        0.015,
        sub_y,
        sub_txt,
        ha="left",
        va="top",
        fontsize=sub_fs,
        color=DOSSIER_PALETTE["graphite"],
    )

    has_logo = WORDMARK_PATH.is_file()
    badge_x = 0.872 if has_logo else 0.985
    badge_fs = 7.2 if len(badge_line) <= 62 else 6.6
    fig.text(
        badge_x,
        0.972,
        badge_line,
        ha="right",
        va="top",
        fontsize=badge_fs,
        fontfamily="monospace",
        fontweight="bold",
        color=fg_c,
        bbox={
            "boxstyle": "round,pad=0.36",
            "facecolor": bg_c,
            "edgecolor": bd_c,
            "linewidth": 1.1,
        },
    )

    if has_logo:
        logo_ax = fig.add_axes([0.880, 0.922, 0.106, 0.056], zorder=30)
        logo_img = np.asarray(Image.open(WORDMARK_PATH).convert("RGBA"))
        logo_ax.imshow(logo_img)
        logo_ax.set_facecolor("none")
        logo_ax.axis("off")

    rule_ax = fig.add_axes([0.015, rule_y, 0.970, 0.004], zorder=25)
    rule_ax.axhline(0.5, color=DOSSIER_PALETTE["gold_bright"], linewidth=1.35)
    rule_ax.set_facecolor("none")
    rule_ax.axis("off")


def _add_footer_note(fig: Figure, data: Dict[str, Any]) -> None:
    """Render full non-truncated footer note cleanly wrapped if needed."""
    cfg = data["config_ref"]
    cfg_str = ", ".join(cfg) if isinstance(cfg, list) else str(cfg)
    raw_note = f"Model: {data['source_model']}  |  Config: {cfg_str}  |  {str(data['notes']).strip()}"
    if len(raw_note) <= 165:
        note_txt, fs = raw_note, 7.1
    else:
        note_txt = textwrap.fill(raw_note, width=165)
        fs = 6.6
    fig.text(
        0.015,
        0.008,
        note_txt,
        ha="left",
        va="bottom",
        fontsize=fs,
        color=DOSSIER_PALETTE["graphite"],
        fontfamily="monospace",
    )


def _add_kpi_box(ax: Axes, text: str, loc: str = "upper right") -> None:
    if not text.strip():
        return
    x, y, ha, va = _KPI_LOC_MAP.get(loc, _KPI_LOC_MAP["upper right"])
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=7.3, fontfamily="monospace", color=DOSSIER_PALETTE["charcoal"],
        zorder=20,
        bbox={
            "boxstyle": "round,pad=0.36",
            "facecolor": "#FAFAFA",
            "edgecolor": DOSSIER_PALETTE["gold_bright"],
            "linewidth": 0.9,
            "alpha": 0.94,
        },
    )


def _apply_thresholds(ax: Axes, thresholds: Sequence[Dict[str, Any]]) -> None:
    for thr in thresholds:
        axis = thr.get("axis", "y")
        val = float(thr["value"])
        label = thr["label"]
        color = thr.get("color", DOSSIER_PALETTE["red_limit"])
        ls = thr.get("linestyle", "--")
        if axis == "y":
            ax.axhline(val, color=color, linestyle=ls, linewidth=1.35, label=label, zorder=6)
        elif axis == "x":
            ax.axvline(val, color=color, linestyle=ls, linewidth=1.35, label=label, zorder=6)
        elif axis == "circle":
            theta = np.linspace(0.0, 2.0 * np.pi, 240)
            ax.plot(val * np.cos(theta), val * np.sin(theta), color=color, linestyle=ls, linewidth=1.25, label=label, zorder=5)


def _apply_target_bands(
    ax: Axes,
    bands: Sequence[Dict[str, Any]],
    ax2: Optional[Axes] = None,
) -> List[mpl.text.Text]:
    has_top_banner = False
    banner_artists: List[mpl.text.Text] = []
    for b in bands:
        axis = b.get("axis", "y")
        lo = float(b["low"])
        hi = float(b["high"])
        banner = b.get("banner") or b.get("zone_label")
        label = b.get("label") or (None if banner else None)
        color = b.get("color", DOSSIER_PALETTE["green_valid"])
        alpha = float(b.get("alpha", 0.11))
        if axis == "x":
            ax.axvspan(lo, hi, color=color, alpha=alpha, label=label, zorder=1)
            if banner:
                has_top_banner = True
                txt = ax.text(
                    0.5 * (lo + hi), 0.968, str(banner),
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.2, fontweight="bold",
                    color=b.get("text_color", DOSSIER_PALETTE["charcoal"]),
                    bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": color, "linewidth": 0.9, "alpha": 0.92},
                    zorder=11,
                )
                banner_artists.append(txt)
        else:
            ax.axhspan(lo, hi, color=color, alpha=alpha, label=label, zorder=1)
            if banner:
                txt = ax.text(
                    float(b.get("banner_x", 0.015)), 0.5 * (lo + hi), str(banner),
                    transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7.1, fontweight="bold",
                    color=b.get("text_color", DOSSIER_PALETTE["charcoal"]),
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": color, "linewidth": 0.9, "alpha": 0.92},
                    zorder=11,
                )
                banner_artists.append(txt)
    if has_top_banner:
        for target_a in ([ax, ax2] if ax2 is not None else [ax]):
            ymin, ymax = target_a.get_ylim()
            span_y = ymax - ymin
            if span_y > 0:
                target_a.set_ylim(ymin, ymax + 0.18 * span_y)
    return banner_artists


def _bbox_overlap_area(b1: Any, b2: Any, pad: float = 4.0) -> float:
    x0 = max(b1.x0 - pad, b2.x0 - pad)
    y0 = max(b1.y0 - pad, b2.y0 - pad)
    x1 = min(b1.x1 + pad, b2.x1 + pad)
    y1 = min(b1.y1 + pad, b2.y1 + pad)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((x1 - x0) * (y1 - y0))


def _sample_display_points(fig: Figure, ax: Axes, ax2: Optional[Axes] = None) -> np.ndarray:
    pts: List[np.ndarray] = []
    for target_a in ([ax, ax2] if ax2 is not None else [ax]):
        for line in target_a.get_lines():
            xd = np.asarray(line.get_xdata(), dtype=float)
            yd = np.asarray(line.get_ydata(), dtype=float)
            if xd.size == 0 or yd.size == 0 or xd.size != yd.size:
                continue
            mask = np.isfinite(xd) & np.isfinite(yd)
            if not np.any(mask):
                continue
            xd, yd = xd[mask], yd[mask]
            if xd.size > 40:
                idx = np.linspace(0, xd.size - 1, 40, dtype=int)
                xd, yd = xd[idx], yd[idx]
            disp = target_a.transData.transform(np.column_stack([xd, yd]))
            pts.append(disp)
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.vstack(pts)


def _count_pts_inside_bbox(pts: np.ndarray, box: Any, pad: float = 6.0) -> int:
    if pts.size == 0:
        return 0
    in_x = (pts[:, 0] >= box.x0 - pad) & (pts[:, 0] <= box.x1 + pad)
    in_y = (pts[:, 1] >= box.y0 - pad) & (pts[:, 1] <= box.y1 + pad)
    return int(np.sum(in_x & in_y))


def _resolve_annotation_overlaps(
    fig: Figure,
    ax: Axes,
    ax2: Optional[Axes] = None,
    extra_artists: Sequence[Any] = (),
) -> List[Any]:
    anns = [
        c for c in ax.get_children()
        if isinstance(c, mpl.text.Annotation) and c.get_bbox_patch() is not None
    ]
    if not anns:
        return []
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(rend)
    obstacles: List[Any] = []
    leg = ax.get_legend()
    if leg is not None:
        obstacles.append(leg.get_window_extent(rend))
    for art in extra_artists:
        try:
            obstacles.append(art.get_window_extent(rend))
        except Exception:
            pass
    pts = _sample_display_points(fig, ax, ax2)

    placed_boxes: List[Any] = []
    for ann in anns:
        try:
            px, py = float(ann.xy[0]), float(ann.xy[1])
            disp_xy = ax.transData.transform([[px, py]])[0]
            fx = (disp_xy[0] - axbox.x0) / max(1.0, axbox.width)
            fy = (disp_xy[1] - axbox.y0) / max(1.0, axbox.height)
        except Exception:
            fx, fy = 0.5, 0.5

        base_cands = [
            (14, 14, "left", "bottom"),
            (14, -18, "left", "top"),
            (-14, 14, "right", "bottom"),
            (-14, -22, "right", "top"),
            (20, 38, "left", "bottom"),
            (20, -40, "left", "top"),
            (-20, 38, "right", "bottom"),
            (-20, -40, "right", "top"),
            (-24, -64, "right", "top"),
            (-24, 62, "right", "bottom"),
            (-54, 0, "right", "center"),
            (54, 0, "left", "center"),
        ]
        # Bias candidate order inward from plot borders
        def _cand_prior(c: Tuple[int, int, str, str]) -> float:
            dx, dy, _, _ = c
            p = 0.0
            if fx > 0.68 and dx > 0:
                p += 50.0
            if fx < 0.32 and dx < 0:
                p += 50.0
            if fy > 0.68 and dy > 0:
                p += 50.0
            if fy < 0.25 and dy < 0:
                p += 50.0
            return p + 0.1 * (abs(dx) + abs(dy))

        cands = sorted(base_cands, key=_cand_prior)
        best_c = cands[0]
        best_score = float("inf")
        best_box = None
        for dx, dy, ha, va in cands:
            ann.xyann = (dx, dy)
            ann.set_ha(ha)
            ann.set_va(va)
            fig.canvas.draw()
            patch = ann.get_bbox_patch()
            box = patch.get_window_extent(rend) if patch is not None else ann.get_window_extent(rend)
            score = 0.0
            if box.x0 < axbox.x0 + 4 or box.x1 > axbox.x1 - 4 or box.y0 < axbox.y0 + 4 or box.y1 > axbox.y1 - 4:
                score += 1e7
            for ob in obstacles:
                if _bbox_overlap_area(box, ob, pad=8.0) > 0:
                    score += 1e6
            for pb in placed_boxes:
                if _bbox_overlap_area(box, pb, pad=8.0) > 0:
                    score += 1e6
            score += 80.0 * _count_pts_inside_bbox(pts, box, pad=4.0)
            score += 0.15 * (abs(dx) + abs(dy))
            if score < best_score:
                best_score = score
                best_c = (dx, dy, ha, va)
                best_box = box
                if score < 15.0:
                    break
        ann.xyann = (best_c[0], best_c[1])
        ann.set_ha(best_c[2])
        ann.set_va(best_c[3])
        if best_box is not None:
            placed_boxes.append(best_box)
    return placed_boxes


def _place_kpi_box_smart(
    fig: Figure,
    ax: Axes,
    ax2: Optional[Axes],
    kpi_txt: str,
    preferred_loc: str = "upper right",
    extra_artists: Sequence[Any] = (),
    allow_outside_right: bool = True,
) -> Optional[str]:
    if not kpi_txt.strip():
        return None
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    obstacles: List[Any] = []
    leg = ax.get_legend()
    if leg is not None:
        obstacles.append(leg.get_window_extent(rend))
    for art in extra_artists:
        try:
            obstacles.append(art.get_window_extent(rend))
        except Exception:
            pass
    for c in ax.get_children():
        if isinstance(c, mpl.text.Annotation) and c.get_bbox_patch() is not None:
            try:
                obstacles.append(c.get_window_extent(rend))
            except Exception:
                pass
    pts = _sample_display_points(fig, ax, ax2)

    locs = [preferred_loc] + [l for l in ("upper right", "lower right", "upper left", "lower left") if l != preferred_loc]
    best_loc = preferred_loc
    best_score = float("inf")
    for idx_l, loc in enumerate(locs):
        x, y, ha, va = _KPI_LOC_MAP.get(loc, _KPI_LOC_MAP["upper right"])
        t = ax.text(
            x, y, kpi_txt, transform=ax.transAxes, ha=ha, va=va,
            fontsize=7.3, fontfamily="monospace", color=DOSSIER_PALETTE["charcoal"],
            zorder=20,
            bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FAFAFA", "edgecolor": DOSSIER_PALETTE["gold_bright"], "linewidth": 0.95, "alpha": 0.95},
        )
        fig.canvas.draw()
        box = t.get_window_extent(rend)
        t.remove()

        ov_obs = sum(1 for ob in obstacles if _bbox_overlap_area(box, ob, pad=6.0) > 0)
        n_pts = _count_pts_inside_bbox(pts, box, pad=6.0)
        score = ov_obs * 1e5 + n_pts * 500.0 + idx_l * 1.0
        if score < best_score:
            best_score = score
            best_loc = loc
            if ov_obs == 0 and n_pts == 0:
                break

    # If every inside corner hits lines/annotations/legends on standalone charts, move KPI to clean right margin
    if allow_outside_right and best_score >= 500.0:
        kpi_x = 1.13 if ax2 is not None else 1.02
        ax.text(
            kpi_x, 0.50, kpi_txt, transform=ax.transAxes, ha="left", va="center",
            fontsize=7.4, fontfamily="monospace", color=DOSSIER_PALETTE["charcoal"],
            zorder=20,
            bbox={"boxstyle": "round,pad=0.42", "facecolor": "#FAFAFA", "edgecolor": DOSSIER_PALETTE["gold_bright"], "linewidth": 0.95, "alpha": 0.96},
        )
        return "outside_right"

    _add_kpi_box(ax, kpi_txt, loc=best_loc)
    return best_loc


def _apply_design_points(ax: Axes, points: Sequence[Dict[str, Any]]) -> None:
    for pt in points:
        px = float(pt["x"])
        py = float(pt["y"])
        lbl = str(pt.get("label", ""))
        marker = pt.get("marker", "*")
        color = pt.get("color", DOSSIER_PALETTE["gold_bright"])
        size = float(pt.get("size", 115.0 if marker == "*" else 68.0))
        ax.scatter(
            [px], [py],
            color=color, marker=marker, s=size,
            edgecolors="#111111", linewidths=0.9,
            label=lbl if pt.get("in_legend", False) else None,
            zorder=12,
        )
        if lbl and not pt.get("in_legend", False):
            dx, dy = pt.get("xytext", [8, 8])
            ax.annotate(
                lbl, (px, py),
                xytext=(dx, dy), textcoords="offset points",
                ha=pt.get("ha", "left"), va=pt.get("va", "bottom"),
                fontsize=7.2, fontweight="bold", color=DOSSIER_PALETTE["charcoal"],
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FAFAFA", "edgecolor": color, "alpha": 0.94},
                arrowprops={"arrowstyle": "->", "color": "#3D3D3D", "lw": 0.8} if pt.get("arrow", True) else None,
                zorder=15,
            )


def _configure_axes(ax: Axes, ax_spec: Dict[str, Any], ax2: Optional[Axes] = None) -> None:
    ax.set_xlabel(_axis_label(ax_spec.get("x_label", "X"), ax_spec.get("x_unit", "")))
    ax.set_ylabel(_axis_label(ax_spec.get("y_label", "Y"), ax_spec.get("y_unit", "")))
    if ax_spec.get("x_scale") in ("linear", "log"):
        ax.set_xscale(ax_spec["x_scale"])
    if ax_spec.get("y_scale") in ("linear", "log"):
        ax.set_yscale(ax_spec["y_scale"])
    if "x_lim" in ax_spec and len(ax_spec["x_lim"]) == 2:
        ax.set_xlim(ax_spec["x_lim"][0], ax_spec["x_lim"][1])
    if "y_lim" in ax_spec and len(ax_spec["y_lim"]) == 2:
        ax.set_ylim(ax_spec["y_lim"][0], ax_spec["y_lim"][1])
    if ax_spec.get("equal_aspect", False):
        ax.set_aspect("equal", adjustable="datalim")
    if ax2 is not None and ax_spec.get("y2_label"):
        y2_c = ax_spec.get("y2_color", DOSSIER_PALETTE["green_valid"])
        ax2.set_ylabel(_axis_label(ax_spec["y2_label"], ax_spec.get("y2_unit", "")), color=y2_c)
        ax2.tick_params(axis="y", colors=y2_c)
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
    ax.grid(True, linestyle="--", linewidth=0.65, alpha=0.25, color="#9CA3AF")


def _plot_series_into_ax(
    ax: Axes,
    series_list: Sequence[Dict[str, Any]],
    ax_spec: Dict[str, Any],
    ax2: Optional[Axes] = None,
    cmap_name: Optional[str] = None,
    contour_levels: int = 24,
) -> Optional[Axes]:
    need_y2 = any(bool(s.get("secondary_y", False)) for s in series_list)
    if need_y2 and ax2 is None:
        ax2 = ax.twinx()

    bar_indices = [i for i, s in enumerate(series_list) if s.get("kind") == "bar"]
    hbar_indices = [i for i, s in enumerate(series_list) if s.get("kind") == "hbar"]
    n_bars = len(bar_indices)
    n_hbars = len(hbar_indices)

    for idx, s in enumerate(series_list):
        target_ax = ax2 if (s.get("secondary_y", False) and ax2 is not None) else ax
        color = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
        kind = s.get("kind", "line")
        label = s.get("name", f"series_{idx}")
        alpha = float(s.get("alpha", 0.92 if kind != "band" else 0.20))
        lw = float(s.get("linewidth", 1.95))
        ls = s.get("linestyle", "-")
        marker = s.get("marker", None)
        ms = float(s.get("markersize", 4.5))

        if kind == "band":
            x = np.asarray(s["x"], dtype=float)
            y_lo = np.asarray(s["y_low"], dtype=float)
            y_hi = np.asarray(s["y_high"], dtype=float)
            target_ax.fill_between(x, y_lo, y_hi, color=color, alpha=alpha, label=label, zorder=2)
            if "y" in s and len(s["y"]) == len(x):
                target_ax.plot(x, np.asarray(s["y"], dtype=float), color=color, linewidth=lw, linestyle=ls, zorder=4)
        elif kind == "scatter":
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            if "c" in s and len(s["c"]) == len(x):
                c_arr = np.asarray(s["c"], dtype=float)
                cm = _resolve_cmap(s.get("cmap") or cmap_name, default="viridis")
                sc = target_ax.scatter(
                    x, y, c=c_arr, cmap=cm, s=ms * 10.5, alpha=max(alpha, 0.88),
                    marker=marker or "o", edgecolors="#111111", linewidths=0.55, label=label, zorder=5,
                )
                plt.colorbar(
                    sc, ax=target_ax, fraction=0.042, pad=0.025,
                    label=s.get("c_label") or _axis_label(ax_spec.get("z_label", "Value"), ax_spec.get("z_unit", "")),
                )
            else:
                target_ax.scatter(
                    x, y, color=color, s=ms * 6.0, alpha=alpha,
                    marker=marker or "o", edgecolors="none", label=label, zorder=4,
                )
        elif kind == "polygon":
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            target_ax.plot(x, y, color=color, linewidth=lw, linestyle=ls, label=label, zorder=5)
            target_ax.fill(x, y, color=color, alpha=0.07, zorder=2)
        elif kind == "region":
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            poly = MplPolygon(
                np.column_stack([x, y]), closed=True,
                facecolor=s.get("facecolor", "#FEE2E2"),
                edgecolor=color, hatch=s.get("hatch", "///"),
                alpha=s.get("alpha", 0.32), linewidth=1.2, label=label, zorder=3,
            )
            target_ax.add_patch(poly)
        elif kind == "quiver":
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            u = np.asarray(s["u"], dtype=float)
            v = np.asarray(s["v"], dtype=float)
            target_ax.quiver(x, y, u, v, color=color, alpha=0.72, angles="xy", scale_units="xy", label=label, zorder=3)
        elif kind == "stream":
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            u = np.asarray(s["u"], dtype=float)
            v = np.asarray(s["v"], dtype=float)
            target_ax.streamplot(x, y, u, v, color=color, density=float(s.get("density", 1.35)), linewidth=1.0, arrowsize=1.1, zorder=2)
        elif kind == "hist":
            counts = np.asarray(s["counts"], dtype=float)
            edges = np.asarray(s["bin_edges"], dtype=float)
            widths = np.diff(edges)
            target_ax.bar(
                edges[:-1], counts, width=widths, align="edge",
                color=color, alpha=alpha if alpha < 0.9 else 0.78,
                edgecolor="#FFFFFF", linewidth=0.6, label=label, zorder=3,
            )
        elif kind in ("bar", "hbar"):
            vals = np.asarray(s["y"], dtype=float)
            cats = s.get("x") or ax_spec.get("categories") or [str(i) for i in range(len(vals))]
            pos = np.arange(len(cats), dtype=float)
            y_err = np.asarray(s["y_err"], dtype=float) if "y_err" in s else None
            if kind == "hbar":
                b_slot = hbar_indices.index(idx)
                bar_h = 0.76 / max(1, n_hbars)
                offset = (b_slot - 0.5 * (n_hbars - 1)) * bar_h
                target_ax.barh(pos + offset, vals, height=bar_h * 0.90, color=color, alpha=alpha, xerr=y_err, label=label, zorder=3)
                target_ax.set_yticks(pos)
                target_ax.set_yticklabels(cats)
            else:
                b_slot = bar_indices.index(idx)
                bar_w = 0.76 / max(1, n_bars)
                offset = (b_slot - 0.5 * (n_bars - 1)) * bar_w
                bars = target_ax.bar(pos + offset, vals, width=bar_w * 0.90, color=color, alpha=alpha, yerr=y_err, label=label, zorder=3)
                for b in bars:
                    hv = b.get_height()
                    target_ax.annotate(
                        f"{hv:.3g}", (b.get_x() + b.get_width() / 2.0, hv),
                        xytext=(0, 2 if hv >= 0 else -9), textcoords="offset points",
                        ha="center", va="bottom" if hv >= 0 else "top", fontsize=6.8,
                    )
                target_ax.set_xticks(pos)
                target_ax.set_xticklabels(cats, rotation=12 if len(cats) > 4 else 0, ha="right" if len(cats) > 4 else "center")
        elif kind == "contour":
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            z = np.asarray(s["z"], dtype=float)
            X, Y = np.meshgrid(x, y)
            if z.shape != X.shape and z.T.shape == X.shape:
                z = z.T
            cm = _resolve_cmap(s.get("cmap") or cmap_name, default="cividis")
            cf = target_ax.contourf(X, Y, z, levels=contour_levels, cmap=cm, alpha=0.92, zorder=1)
            cs = target_ax.contour(X, Y, z, levels=max(8, contour_levels // 3), colors="#111111", linewidths=0.62, alpha=0.68, zorder=2)
            target_ax.clabel(cs, inline=True, fontsize=7.0, fmt="%.3g")
            plt.colorbar(
                cf, ax=target_ax, fraction=0.042, pad=0.025,
                label=_axis_label(ax_spec.get("z_label", label), ax_spec.get("z_unit", "")),
            )
        else:
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            if "y_low" in s and "y_high" in s:
                target_ax.fill_between(
                    x, np.asarray(s["y_low"], dtype=float), np.asarray(s["y_high"], dtype=float),
                    color=color, alpha=0.16, zorder=2,
                )
            target_ax.plot(
                x, y, color=color, linewidth=lw, linestyle=ls,
                marker=marker, markersize=ms, alpha=alpha, label=label, zorder=5,
            )

        for ann in s.get("annotations", []):
            target_ax.scatter([ann["x"]], [ann["y"]], color=DOSSIER_PALETTE["gold_dark"], s=60, marker="*", zorder=12)
            target_ax.annotate(
                ann["text"], (ann["x"], ann["y"]),
                xytext=(6, 6), textcoords="offset points",
                fontsize=7.3, fontweight="bold", color=DOSSIER_PALETTE["charcoal"],
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FAFAFA", "edgecolor": DOSSIER_PALETTE["gold_bright"], "alpha": 0.94},
                zorder=14,
            )

    _configure_axes(ax, ax_spec, ax2)
    return ax2


def _add_combined_legend(ax: Axes, ax2: Optional[Axes], loc: str = "best") -> None:
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels() if ax2 is not None else ([], [])
    handles, labels = h1 + h2, l1 + l2
    if handles:
        ax.legend(handles, labels, loc=loc, ncol=1 if len(labels) <= 6 else 2, frameon=True)


# ------------------------------------------------------------------
# Specialized Advanced Renderers
# ------------------------------------------------------------------
def _render_parallel_coordinates(fig: Figure, data: Dict[str, Any]) -> None:
    ax = fig.add_subplot(1, 1, 1)
    ax_spec = data["axes"]
    cats = list(ax_spec.get("categories") or [])
    n_ax = len(cats)
    series = data.get("series", [])
    raw_mat = np.array([s["y"] for s in series], dtype=float)
    bounds = ax_spec.get("bounds")
    if bounds and len(bounds) == n_ax:
        lo = np.array([float(b[0]) for b in bounds], dtype=float)
        hi = np.array([float(b[1]) for b in bounds], dtype=float)
    else:
        lo = np.min(raw_mat, axis=0)
        hi = np.max(raw_mat, axis=0)
    span = np.where(np.abs(hi - lo) < 1e-12, 1.0, hi - lo)
    xs = np.arange(n_ax, dtype=float)

    objs = [float(s["objective"]) for s in series if "objective" in s]
    use_cmap = len(objs) == len(series) and len(objs) > 2
    cm = _resolve_cmap(data.get("cmap"), default="cividis")
    norm = Normalize(vmin=min(objs), vmax=max(objs)) if use_cmap else None

    for idx, s in enumerate(series):
        y_norm = (np.asarray(s["y"], dtype=float) - lo) / span
        hl = bool(s.get("highlight", False))
        if hl:
            c = s.get("color") or DOSSIER_PALETTE["charcoal"]
            lw, alp, z = 2.8, 1.0, 10
        elif use_cmap and norm is not None:
            c = cm(norm(float(s["objective"])))
            lw, alp, z = float(s.get("linewidth", 1.5)), 0.72, 4
        else:
            c = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
            lw, alp, z = float(s.get("linewidth", 2.0)), 0.90, 6
        lbl = s["name"] if (hl or not use_cmap or idx == 0) else None
        ax.plot(xs, y_norm, color=c, linewidth=lw, alpha=alp, marker="o", markersize=4.2 if hl else 2.6, label=lbl, zorder=z)

    for j in range(n_ax):
        ax.axvline(xs[j], color="#333333", linewidth=1.15, zorder=2)
        ax.text(xs[j], 1.035, f"{hi[j]:.3g}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=DOSSIER_PALETTE["charcoal"])
        ax.text(xs[j], -0.055, f"{lo[j]:.3g}", ha="center", va="top", fontsize=7.5, color=DOSSIER_PALETTE["graphite"])

    if use_cmap and norm is not None:
        sm = mpl.cm.ScalarMappable(cmap=cm, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, fraction=0.032, pad=0.025, label=_axis_label(ax_spec.get("z_label", "Objective"), ax_spec.get("z_unit", "")))

    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=8.4, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(-0.12, 1.15)
    ax.set_xlim(-0.35, n_ax - 0.65)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.grid(False)
    h, l = ax.get_legend_handles_labels()
    if h:
        ax.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=min(4, len(l)), frameon=True)
    kpi_txt = _format_kpis(data["kpis"])
    if kpi_txt:
        kpi_x = 1.17 if (use_cmap and norm is not None) else 1.02
        ax.text(
            kpi_x, 0.50, kpi_txt,
            transform=ax.transAxes, va="center", ha="left",
            fontsize=7.6, family="monospace", color=DOSSIER_PALETTE["charcoal"],
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FAFAFA", edgecolor=DOSSIER_PALETTE["gold_bright"], linewidth=0.95),
            zorder=15,
        )
    fig.subplots_adjust(left=0.045, right=0.74 if (use_cmap and norm is not None) else 0.80, top=0.805, bottom=0.135)


def _render_waterfall(ax: Axes, data: Dict[str, Any]) -> None:
    ax_spec = data["axes"]
    cats = list(ax_spec.get("categories") or [])
    s0 = data["series"][0]
    vals = [float(v) for v in s0["y"]]
    n = len(vals)
    step_types = s0.get("step_types")
    if not step_types or len(step_types) != n:
        step_types = ["total"] + [("pos" if v >= 0 else "neg") for v in vals[1:-1]] + ["total"]

    bottoms, heights, colors, ends = [], [], [], []
    running = 0.0
    for val, st in zip(vals, step_types):
        if st == "total":
            bottoms.append(0.0)
            heights.append(val)
            colors.append(DOSSIER_PALETTE["charcoal"])
            running = val
            ends.append(val)
        elif val >= 0:
            bottoms.append(running)
            heights.append(val)
            colors.append(DOSSIER_PALETTE["gold"] if st == "pos" else DOSSIER_PALETTE["green_valid"])
            running += val
            ends.append(running)
        else:
            running += val
            bottoms.append(running)
            heights.append(abs(val))
            colors.append(DOSSIER_PALETTE["red_limit"])
            ends.append(running)

    pos = np.arange(n, dtype=float)
    bars = ax.bar(pos, heights, bottom=bottoms, width=0.62, color=colors, edgecolor="#111111", linewidth=0.75, alpha=0.92, zorder=4)
    for i in range(n - 1):
        ax.plot([pos[i] + 0.31, pos[i + 1] - 0.31], [ends[i], ends[i]], color="#555555", linestyle=":", linewidth=1.1, zorder=3)

    span = max([b + h for b, h in zip(bottoms, heights)] + [1.0]) - min(bottoms + [0.0])
    for b, h, bot, val, st in zip(bars, heights, bottoms, vals, step_types):
        txt = f"{val:.2f}" if st == "total" else f"{val:+.2f}"
        y_txt = bot + h + 0.015 * span if (val >= 0 or st == "total") else bot - 0.025 * span
        va = "bottom" if (val >= 0 or st == "total") else "top"
        ax.text(b.get_x() + b.get_width() / 2.0, y_txt, txt, ha="center", va=va, fontsize=7.6, fontweight="bold", color=DOSSIER_PALETTE["charcoal"])

    ax.set_xticks(pos)
    ax.set_xticklabels(cats, rotation=12 if n > 6 else 0, ha="right" if n > 6 else "center")
    lo_y = min(bottoms + [0.0])
    hi_y = max([b + h for b, h in zip(bottoms, heights)])
    ax.set_ylim(lo_y - 0.08 * span, hi_y + 0.14 * span)
    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))


def _render_violin_mc(ax: Axes, data: Dict[str, Any]) -> None:
    ax_spec = data["axes"]
    cats = list(ax_spec.get("categories") or [])
    series = data["series"]
    pos = np.arange(len(cats), dtype=float)
    all_samples = []
    for idx, s in enumerate(series):
        c = s.get("color") or DOSSIER_PALETTE["gold_bright"]
        if "samples_by_cat" in s:
            samp_list = [np.asarray(arr, dtype=float) for arr in s["samples_by_cat"]]
            parts = ax.violinplot(samp_list, positions=pos, widths=0.58, showmeans=False, showmedians=False, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(c)
                body.set_edgecolor(DOSSIER_PALETTE["charcoal"])
                body.set_alpha(0.38)
            for i, arr in enumerate(samp_list):
                p5, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
                xp = pos[i]
                ax.plot([xp, xp], [p5, p95], color=DOSSIER_PALETTE["charcoal"], linewidth=1.6, zorder=4)
                ax.plot([xp, xp], [p25, p75], color=DOSSIER_PALETTE["charcoal"], linewidth=6.0, zorder=5)
                ax.scatter([xp], [p50], color="#FFFFFF", edgecolor=DOSSIER_PALETTE["charcoal"], s=36, zorder=6)
                ax.text(xp + 0.22, p50, f"p50={p50:.3g}\n[p5={p5:.3g}, p95={p95:.3g}]", va="center", ha="left", fontsize=7.0, fontfamily="monospace")
                all_samples.append(arr)
        elif "samples" in s:
            arr = np.asarray(s["samples"], dtype=float)
            xp = float(idx)
            parts = ax.violinplot([arr], positions=[xp], widths=0.58, showmeans=False, showmedians=False, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(c)
                body.set_edgecolor(DOSSIER_PALETTE["charcoal"])
                body.set_alpha(0.38)
            p5, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
            ax.plot([xp, xp], [p5, p95], color=DOSSIER_PALETTE["charcoal"], linewidth=1.6, zorder=4)
            ax.plot([xp, xp], [p25, p75], color=DOSSIER_PALETTE["charcoal"], linewidth=6.0, zorder=5)
            ax.scatter([xp], [p50], color="#FFFFFF", edgecolor=DOSSIER_PALETTE["charcoal"], s=36, zorder=6)
            ax.text(xp + 0.22, p50, f"p50={p50:.3g}\n[{p5:.3g}, {p95:.3g}]", va="center", ha="left", fontsize=7.0, fontfamily="monospace")
    if cats:
        ax.set_xticks(pos if len(series) == 1 else np.arange(len(cats)))
        ax.set_xticklabels(cats)
        ax.set_xlim(-0.5, len(cats) - 0.1)
    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))
    _add_combined_legend(ax, None, loc="upper left")


def _render_polar_rose(fig: Figure, data: Dict[str, Any]) -> None:
    ax = fig.add_subplot(1, 1, 1, polar=True)
    ax.set_facecolor("#FFFFFF")
    series = data.get("series", [])
    for idx, s in enumerate(series):
        th_deg = np.asarray(s.get("theta_deg", s.get("x", [])), dtype=float)
        th_rad = np.deg2rad(th_deg)
        r = np.asarray(s.get("r", s.get("y", [])), dtype=float)
        c = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
        kind = s.get("kind", "polygon")
        if kind == "bar":
            w = 2.0 * np.pi / max(len(r), 1) * 0.85
            ax.bar(th_rad, r, width=w, color=c, alpha=float(s.get("alpha", 0.55)), edgecolor=DOSSIER_PALETTE["charcoal"], linewidth=0.7, label=s["name"])
        else:
            ax.plot(th_rad, r, color=c, linewidth=float(s.get("linewidth", 2.2)), linestyle=s.get("linestyle", "-"), marker=s.get("marker", None), label=s["name"])
            if kind == "polygon":
                ax.fill(th_rad, r, color=c, alpha=float(s.get("alpha", 0.14)))
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.grid(True, linestyle="--", alpha=0.45, color="#9CA3AF")
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1.02))
    fig.text(
        0.02, 0.85, _format_kpis(data["kpis"]),
        ha="left", va="top", fontsize=7.3, fontfamily="monospace", color=DOSSIER_PALETTE["charcoal"],
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#FAFAFA", "edgecolor": DOSSIER_PALETTE["gold_bright"], "alpha": 0.94},
    )
    fig.subplots_adjust(left=0.08, right=0.82, top=0.825, bottom=0.10)


def _render_density_2d_kde(ax: Axes, data: Dict[str, Any]) -> None:
    ax_spec = data["axes"]
    cm = _resolve_cmap(data.get("cmap"), default="cividis")
    for idx, s in enumerate(data.get("series", [])):
        if "z" in s:
            _plot_series_into_ax(ax, [s], ax_spec, cmap_name=data.get("cmap") or "cividis", contour_levels=24)
        elif idx == 0 and s.get("kind", "contour") in ("contour", "scatter"):
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            kde = gaussian_kde(np.vstack([x, y]))
            x_lim = ax_spec.get("x_lim") or [float(np.min(x)), float(np.max(x))]
            y_lim = ax_spec.get("y_lim") or [float(np.min(y)), float(np.max(y))]
            xg = np.linspace(x_lim[0], x_lim[1], 72)
            yg = np.linspace(y_lim[0], y_lim[1], 72)
            XG, YG = np.meshgrid(xg, yg)
            Z = kde(np.vstack([XG.ravel(), YG.ravel()])).reshape(XG.shape)
            cf = ax.contourf(XG, YG, Z, levels=24, cmap=cm, alpha=0.92, zorder=1)
            cs = ax.contour(XG, YG, Z, levels=10, colors="#111111", linewidths=0.55, alpha=0.55, zorder=2)
            ax.clabel(cs, inline=True, fontsize=6.8, fmt="%.2g")
            plt.colorbar(cf, ax=ax, fraction=0.042, pad=0.025, label=_axis_label(ax_spec.get("z_label", "Density KDE"), ax_spec.get("z_unit", "-")))
            if s.get("show_scatter", True):
                ax.scatter(x[:: max(1, len(x) // 600)], y[:: max(1, len(y) // 600)], color="#111111", s=6, alpha=0.25, zorder=3)
        else:
            _plot_series_into_ax(ax, [s], ax_spec)
    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))
    _add_combined_legend(ax, None, loc="upper left")


def _render_lollipop_range(ax: Axes, data: Dict[str, Any]) -> None:
    """High-density horizontal dumbbell / lollipop plot with uncertainty whiskers, thresholds, and direct deltas."""
    ax_spec = data["axes"]
    series = data.get("series", [])
    cats = list(ax_spec.get("categories") or data.get("categories") or [])
    if not cats and series and "x" in series[0]:
        cats = [str(v) for v in series[0]["x"]]
    n_c = len(cats)
    pos = np.arange(n_c, dtype=float)
    extra = data.get("extra") or {}
    delta_labels = list(extra.get("delta_labels") or [])
    unit_lbl = str(ax_spec.get("x_unit") or "").strip()

    for y_i in pos:
        ax.axhline(y_i, color="#ECECEC", linewidth=0.85, linestyle="--", zorder=1)

    all_vals: List[float] = []
    for s in series:
        all_vals.extend([float(v) for v in s.get("y", [])])
        if "y_low" in s:
            all_vals.extend([float(v) for v in s["y_low"]])
        if "y_high" in s:
            all_vals.extend([float(v) for v in s["y_high"]])
        if "y_err" in s:
            ys = np.asarray(s["y"], dtype=float)
            ye = np.asarray(s["y_err"], dtype=float)
            all_vals.extend((ys - ye).tolist() + (ys + ye).tolist())

    if len(series) == 2:
        s0, s1 = series[0], series[1]
        v0 = np.asarray(s0["y"], dtype=float)
        v1 = np.asarray(s1["y"], dtype=float)
        c0 = s0.get("color") or DOSSIER_PALETTE["silver"]
        c1 = s1.get("color") or DOSSIER_PALETTE["gold"]
        for i in range(n_c):
            improved = v1[i] >= v0[i]
            stem_c = DOSSIER_PALETTE["gold_bright"] if improved else DOSSIER_PALETTE["graphite"]
            ax.plot([v0[i], v1[i]], [pos[i], pos[i]], color=stem_c, linewidth=2.6, alpha=0.88, zorder=3)
            for si, vi, ci in ((s0, v0[i], c0), (s1, v1[i], c1)):
                if "y_low" in si and "y_high" in si:
                    ax.plot([float(si["y_low"][i]), float(si["y_high"][i])], [pos[i], pos[i]], color=ci, linewidth=1.2, alpha=0.65, zorder=3)
                    ax.plot([float(si["y_low"][i]), float(si["y_high"][i])], [pos[i], pos[i]], "|", color=ci, markersize=7, zorder=3)
                elif "y_err" in si:
                    e = float(si["y_err"][i])
                    ax.errorbar([vi], [pos[i]], xerr=[[e], [e]], fmt="none", ecolor=ci, elinewidth=1.2, capsize=3.2, zorder=3)

        ax.scatter(v0, pos, color=c0, edgecolors="#111111", linewidths=0.8, s=68, marker=s0.get("marker", "o"), label=s0["name"], zorder=5)
        ax.scatter(v1, pos, color=c1, edgecolors="#111111", linewidths=0.9, s=78, marker=s1.get("marker", "D"), label=s1["name"], zorder=6)

        span_x = max(1e-6, (max(all_vals) - min(all_vals)) if all_vals else 1.0)
        for i in range(n_c):
            hi_v = max(v0[i], v1[i])
            lo_v = min(v0[i], v1[i])
            if i < len(delta_labels):
                d_txt = str(delta_labels[i])
            else:
                diff = v1[i] - v0[i]
                pct = (100.0 * diff / abs(v0[i])) if abs(v0[i]) > 1e-9 else 0.0
                d_txt = f"{v0[i]:.3g} -> {v1[i]:.3g} ({pct:+.1f}%)"
            ax.text(hi_v + 0.022 * span_x, pos[i], d_txt, va="center", ha="left", fontsize=7.4, fontweight="bold", color=DOSSIER_PALETTE["charcoal"], zorder=7)
            if abs(v1[i] - v0[i]) > 0.14 * span_x:
                ax.text(lo_v - 0.018 * span_x, pos[i], f"{(v0[i] if v0[i] < v1[i] else v1[i]):.3g}", va="center", ha="right", fontsize=6.9, color=DOSSIER_PALETTE["graphite"], zorder=7)
    elif len(series) == 1:
        s0 = series[0]
        v0 = np.asarray(s0["y"], dtype=float)
        c0 = s0.get("color") or DOSSIER_PALETTE["gold"]
        base_vals = np.asarray(s0["y_base"], dtype=float) if "y_base" in s0 else np.zeros(n_c, dtype=float)
        for i in range(n_c):
            ax.plot([base_vals[i], v0[i]], [pos[i], pos[i]], color=DOSSIER_PALETTE["graphite"], linewidth=2.2, alpha=0.80, zorder=3)
            if "y_low" in s0 and "y_high" in s0:
                ax.plot([float(s0["y_low"][i]), float(s0["y_high"][i])], [pos[i], pos[i]], color=c0, linewidth=1.4, alpha=0.75, zorder=4)
                ax.plot([float(s0["y_low"][i]), float(s0["y_high"][i])], [pos[i], pos[i]], "|", color=c0, markersize=7.5, zorder=4)
            elif "y_err" in s0:
                e = float(s0["y_err"][i])
                ax.errorbar([v0[i]], [pos[i]], xerr=[[e], [e]], fmt="none", ecolor=c0, elinewidth=1.4, capsize=3.5, zorder=4)
        ax.scatter(v0, pos, color=c0, edgecolors="#111111", linewidths=0.9, s=78, marker=s0.get("marker", "o"), label=s0["name"], zorder=6)
        span_x = max(1e-6, (max(all_vals + [0.0]) - min(all_vals + [0.0])) if all_vals else 1.0)
        for i in range(n_c):
            right_edge = float(s0["y_high"][i]) if "y_high" in s0 else (v0[i] + (float(s0["y_err"][i]) if "y_err" in s0 else 0.0))
            d_txt = str(delta_labels[i]) if i < len(delta_labels) else f"{v0[i]:.3g}" + (f" {unit_lbl}" if unit_lbl and unit_lbl != "-" else "")
            ax.text(max(v0[i], right_edge) + 0.022 * span_x, pos[i], d_txt, va="center", ha="left", fontsize=7.5, fontweight="bold", color=DOSSIER_PALETTE["charcoal"], zorder=7)
    else:
        for i in range(n_c):
            row_vals = [float(s["y"][i]) for s in series]
            ax.plot([min(row_vals), max(row_vals)], [pos[i], pos[i]], color="#CCCCCC", linewidth=3.0, zorder=2)
        markers = ["o", "s", "D", "^", "v"]
        for idx, s in enumerate(series):
            vals = np.asarray(s["y"], dtype=float)
            c = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
            ax.scatter(vals, pos, color=c, edgecolors="#111111", linewidths=0.75, s=66, marker=s.get("marker", markers[idx % len(markers)]), label=s["name"], zorder=4 + idx)
        span_x = max(1e-6, (max(all_vals) - min(all_vals)) if all_vals else 1.0)
        for i in range(n_c):
            row_vals = [float(s["y"][i]) for s in series]
            d_txt = str(delta_labels[i]) if i < len(delta_labels) else f"[{min(row_vals):.3g} .. {max(row_vals):.3g}]"
            ax.text(max(row_vals) + 0.022 * span_x, pos[i], d_txt, va="center", ha="left", fontsize=7.2, fontweight="bold", color=DOSSIER_PALETTE["charcoal"], zorder=8)

    ax.set_yticks(pos)
    ax.set_yticklabels(cats)
    ax.invert_yaxis()
    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))
    if not ax_spec.get("x_lim") and all_vals:
        lo_x, hi_x = ax.get_xlim()
        span_cur = max(1e-6, hi_x - lo_x)
        ax.set_xlim(lo_x - 0.05 * span_cur, hi_x + 0.24 * span_cur)
    _add_combined_legend(ax, None, loc="lower right" if len(series) > 1 else "upper left")


def _render_annotated_matrix(fig: Figure, ax: Axes, data: Dict[str, Any]) -> None:
    """Precision numeric matrix with centered per-cell text and soft corporate/diverging colormap."""
    ax_spec = data["axes"]
    s0 = data["series"][0]
    mat = np.asarray(s0["z"], dtype=float)
    n_r, n_c = mat.shape
    x_cats = list(ax_spec.get("x_categories") or ax_spec.get("categories") or [f"C{j}" for j in range(n_c)])
    y_cats = list(ax_spec.get("y_categories") or ax_spec.get("categories") or [f"R{i}" for i in range(n_r)])
    extra = data.get("extra") or {}
    cell_fmt = str(extra.get("cell_fmt") or ".3f")
    cmap_name = str(data.get("cmap") or s0.get("cmap") or "corporate_gold")

    if cmap_name == "RdBu_r":
        vmax = float(extra.get("vmax", max(1.0, float(np.max(np.abs(mat))))))
        vmin = float(extra.get("vmin", -vmax))
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        cm = plt.get_cmap("RdBu_r")
    else:
        vmin = float(extra.get("vmin", float(np.min(mat))))
        vmax = float(extra.get("vmax", float(np.max(mat))))
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + 1.0
        norm = Normalize(vmin=vmin, vmax=vmax)
        cm = CORPORATE_HEAT_CMAP if cmap_name == "corporate_gold" else _resolve_cmap(cmap_name, default="corporate_gold")

    im = ax.imshow(mat, cmap=cm, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(n_c))
    ax.set_yticks(np.arange(n_r))
    ax.set_xticklabels(x_cats, rotation=18 if n_c > 5 else 0, ha="right" if n_c > 5 else "center", fontsize=8.2, fontweight="bold")
    ax.set_yticklabels(y_cats, fontsize=8.2, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, n_c, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_r, 1.0), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", bottom=False, left=False)

    fsize = 8.4 if max(n_r, n_c) <= 6 else (7.2 if max(n_r, n_c) <= 10 else 6.2)
    for i in range(n_r):
        for j in range(n_c):
            val = float(mat[i, j])
            rgba = cm(norm(val))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_c = "#FFFFFF" if lum < 0.52 else "#111111"
            ax.text(j, i, format(val, cell_fmt), ha="center", va="center", color=txt_c, fontsize=fsize, fontweight="bold", zorder=6)

    cbar = plt.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
    cbar.set_label(_axis_label(ax_spec.get("z_label", "Value"), ax_spec.get("z_unit", "")), fontsize=8.6, fontweight="bold")
    ax.set_xlabel(_axis_label(ax_spec.get("x_label", ""), ax_spec.get("x_unit", "")))
    ax.set_ylabel(_axis_label(ax_spec.get("y_label", ""), ax_spec.get("y_unit", "")))


def _render_grouped_bar(ax: Axes, data: Dict[str, Any]) -> None:
    ax_spec = data["axes"]
    cats = ax_spec.get("categories") or data.get("categories") or []
    series = data.get("series", [])
    n_s = max(1, len(series))
    horizontal = any(s.get("kind") == "hbar" for s in series)

    if not cats and series and "x" in series[0]:
        cats = [str(v) for v in series[0]["x"]]
    n_c = len(cats)
    pos = np.arange(n_c, dtype=float)
    bar_w = 0.78 / n_s

    for idx, s in enumerate(series):
        vals = np.asarray(s["y"], dtype=float)
        y_err = np.asarray(s["y_err"], dtype=float) if "y_err" in s else None
        color = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
        offset = (idx - 0.5 * (n_s - 1)) * bar_w
        if horizontal:
            bars = ax.barh(pos + offset, vals, height=bar_w * 0.90, color=color, alpha=0.90, xerr=y_err, label=s["name"], zorder=4)
            for b in bars:
                w = b.get_width()
                ax.text(w + 0.01 * max(1.0, abs(w)), b.get_y() + b.get_height() / 2.0, f"{w:.3g}", va="center", ha="left", fontsize=7.2)
        else:
            bars = ax.bar(pos + offset, vals, width=bar_w * 0.90, color=color, alpha=0.90, yerr=y_err, label=s["name"], zorder=4)
            for b in bars:
                h = b.get_height()
                va = "bottom" if h >= 0 else "top"
                dy = 2 if h >= 0 else -9
                ax.annotate(f"{h:.3g}", (b.get_x() + b.get_width() / 2.0, h), xytext=(0, dy), textcoords="offset points", ha="center", va=va, fontsize=7.0)

    if horizontal:
        ax.set_yticks(pos)
        ax.set_yticklabels(cats)
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(cats, rotation=14 if n_c > 5 else 0, ha="right" if n_c > 5 else "center")

    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))
    _add_combined_legend(ax, None, loc="upper left")


def _render_tornado(ax: Axes, data: Dict[str, Any]) -> None:
    ax_spec = data["axes"]
    cats = list(ax_spec.get("categories") or [])
    s0 = data["series"][0]
    if not cats and "x" in s0:
        cats = [str(v) for v in s0["x"]]
    vals = np.asarray(s0["y"], dtype=float)
    order = np.argsort(np.abs(vals))
    cats_sorted = [cats[i] for i in order]
    vals_sorted = vals[order]
    pos = np.arange(len(cats_sorted), dtype=float)
    colors = [DOSSIER_PALETTE["gold"] if v >= 0 else DOSSIER_PALETTE["charcoal"] for v in vals_sorted]

    bars = ax.barh(pos, vals_sorted, height=0.68, color=colors, alpha=0.92, edgecolor="#111111", linewidth=0.6, zorder=4)
    ax.axvline(0.0, color=DOSSIER_PALETTE["red_limit"], linewidth=1.2, linestyle="-", zorder=5)
    span = max(float(np.max(np.abs(vals_sorted))), 1e-6)
    ax.set_xlim(-1.28 * span, 1.28 * span)
    for b, v in zip(bars, vals_sorted):
        pad = 0.02 * span if v >= 0 else -0.02 * span
        ax.text(v + pad, b.get_y() + b.get_height() / 2.0, f"{v:+.3g}", va="center", ha="left" if v >= 0 else "right", fontsize=7.6, fontweight="bold")
    ax.set_yticks(pos)
    ax.set_yticklabels(cats_sorted)
    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))


def _render_boxplot_mc(ax: Axes, data: Dict[str, Any]) -> None:
    ax_spec = data["axes"]
    cats = list(ax_spec.get("categories") or [])
    series = data["series"]
    pos = np.arange(len(cats), dtype=float)
    for idx, s in enumerate(series):
        if "p50" in s:
            p5 = np.asarray(s["p5"], dtype=float)
            p25 = np.asarray(s["p25"], dtype=float)
            p50 = np.asarray(s["p50"], dtype=float)
            p75 = np.asarray(s["p75"], dtype=float)
            p95 = np.asarray(s["p95"], dtype=float)
            color = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
            off = (idx - 0.5 * (len(series) - 1)) * 0.34
            for i in range(len(cats)):
                xp = pos[i] + off
                ax.plot([xp, xp], [p5[i], p95[i]], color=color, linewidth=1.6, zorder=3)
                ax.plot([xp - 0.06, xp + 0.06], [p5[i], p5[i]], color=color, linewidth=1.4, zorder=3)
                ax.plot([xp - 0.06, xp + 0.06], [p95[i], p95[i]], color=color, linewidth=1.4, zorder=3)
                ax.bar(xp, p75[i] - p25[i], bottom=p25[i], width=0.22, color=color, alpha=0.35, edgecolor=color, linewidth=1.2, zorder=4, label=s["name"] if i == 0 else "")
                ax.plot([xp - 0.11, xp + 0.11], [p50[i], p50[i]], color=DOSSIER_PALETTE["gold_bright"], linewidth=2.4, zorder=5)
                ax.text(xp, p95[i], f" p50={p50[i]:.2f}", va="bottom", ha="center", fontsize=7.0)
        else:
            vals = np.asarray(s["y"], dtype=float)
            color = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
            ax.plot(pos, vals, color=color, marker="o", label=s["name"], zorder=4)
    ax.set_xticks(pos)
    ax.set_xticklabels(cats)
    _configure_axes(ax, ax_spec)
    _apply_thresholds(ax, data.get("limits_and_thresholds", []))
    _add_combined_legend(ax, None, loc="upper left")


def _render_radar_bar(fig: Figure, data: Dict[str, Any]) -> None:
    cats = data["axes"].get("categories") or []
    series = data.get("series", [])
    n_c = len(cats)
    angles = np.linspace(0.0, 2.0 * np.pi, n_c, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    ax_polar = fig.add_subplot(1, 2, 1, polar=True)
    ax_bar = fig.add_subplot(1, 2, 2)

    for idx, s in enumerate(series):
        vals = [float(v) for v in s["y"]]
        color = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
        v_closed = vals + vals[:1]
        ax_polar.plot(angles_closed, v_closed, color=color, linewidth=2.1, marker="o", markersize=4.5, label=s["name"])
        ax_polar.fill(angles_closed, v_closed, color=color, alpha=0.14)

    ax_polar.set_xticks(angles)
    ax_polar.set_xticklabels(cats, fontsize=8.0)
    ax_polar.tick_params(axis="x", pad=11)
    ax_polar.set_ylim(0.0, 1.05)
    ax_polar.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax_polar.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.2)
    ax_polar.set_title("Normalized Capability Spider (0-1 Scale)", pad=18.0)
    ax_polar.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=True)

    pos = np.arange(n_c, dtype=float)
    n_s = max(1, len(series))
    bar_h = 0.76 / n_s
    for idx, s in enumerate(series):
        vals = np.asarray(s.get("raw_values", s["y"]), dtype=float)
        norm_vals = np.asarray(s["y"], dtype=float)
        color = s.get("color") or DOSSIER_COLOR_CYCLE[idx % len(DOSSIER_COLOR_CYCLE)]
        offset = (idx - 0.5 * (n_s - 1)) * bar_h
        bars = ax_bar.barh(pos + offset, norm_vals, height=bar_h * 0.9, color=color, alpha=0.90, label=s["name"])
        for b, raw_v in zip(bars, vals):
            ax_bar.text(b.get_width() + 0.015, b.get_y() + b.get_height() / 2.0, f"{raw_v:.3g}", va="center", ha="left", fontsize=7.2)

    ax_bar.set_yticks(pos)
    ax_bar.set_yticklabels(cats)
    ax_bar.set_xlim(0.0, 1.24)
    ax_bar.set_ylim(-1.15, n_c - 0.35)
    ax_bar.set_xlabel(_axis_label(data["axes"].get("x_label", "Normalized Index"), data["axes"].get("x_unit", "-")))
    ax_bar.set_title("Per-Axis Metric Breakdown & Raw Values")
    ax_bar.grid(True, linestyle="--", linewidth=0.65, alpha=0.25)
    _add_kpi_box(ax_bar, _format_kpis(data["kpis"]), loc="lower right")


def _render_bode(fig: Figure, data: Dict[str, Any]) -> None:
    ax_mag = fig.add_subplot(2, 1, 1)
    ax_ph = fig.add_subplot(2, 1, 2, sharex=ax_mag)
    series = data.get("series", [])
    mag_series = [s for s in series if s.get("kind", "bode_mag") in ("bode_mag", "line") and not s.get("is_phase", False)]
    ph_series = [s for s in series if s.get("kind") == "bode_phase" or s.get("is_phase", False)]

    _plot_series_into_ax(
        ax_mag, mag_series,
        {
            "x_label": "", "x_unit": "",
            "y_label": data["axes"].get("y_label", "Magnitude"),
            "y_unit": data["axes"].get("y_unit", "dB"),
            "x_scale": data["axes"].get("x_scale", "log"),
        },
    )
    _apply_thresholds(ax_mag, [t for t in data.get("limits_and_thresholds", []) if t.get("panel_idx", 0) == 0])
    _add_combined_legend(ax_mag, None, loc="lower left")
    _add_kpi_box(ax_mag, _format_kpis(data["kpis"]), loc="upper right")

    _plot_series_into_ax(
        ax_ph, ph_series,
        {
            "x_label": data["axes"].get("x_label", "Frequency"),
            "x_unit": data["axes"].get("x_unit", "Hz"),
            "y_label": data["axes"].get("y2_label", "Phase"),
            "y_unit": data["axes"].get("y2_unit", "deg"),
            "x_scale": data["axes"].get("x_scale", "log"),
        },
    )
    _apply_thresholds(ax_ph, [t for t in data.get("limits_and_thresholds", []) if t.get("panel_idx", 0) == 1])
    _add_combined_legend(ax_ph, None, loc="lower left")


def _render_panels(fig: Figure, data: Dict[str, Any]) -> None:
    panels = data["panels"]
    n_p = len(panels)
    layout = data.get("layout", {})
    ncols = int(layout.get("ncols", 2 if n_p > 1 else 1))
    nrows = int(layout.get("nrows", math.ceil(n_p / ncols)))

    for idx, p in enumerate(panels):
        ax = fig.add_subplot(nrows, ncols, idx + 1)
        p_axes = p["axes"]
        p_series = p.get("series", [])
        p_type = p.get("panel_type", "")
        p_data = {
            "axes": p_axes,
            "series": p_series,
            "limits_and_thresholds": p.get("limits_and_thresholds")
            or [t for t in data.get("limits_and_thresholds", []) if t.get("panel_idx", -1) == idx],
            "extra": p.get("extra") or {},
            "cmap": p.get("cmap") or data.get("cmap"),
        }
        ax2 = None
        if p_type == "lollipop_range":
            _render_lollipop_range(ax, p_data)
        elif p_type == "tornado_sensitivity":
            _render_tornado(ax, p_data)
        elif p_type == "waterfall_cascade":
            _render_waterfall(ax, p_data)
        elif p_type == "violin_mc":
            _render_violin_mc(ax, p_data)
        elif p_type == "annotated_matrix":
            _render_annotated_matrix(fig, ax, p_data)
        else:
            if not p_axes.get("y2_color"):
                for s in p_series:
                    if s.get("secondary_y"):
                        p_axes = dict(p_axes)
                        p_axes["y2_color"] = s.get("color") or DOSSIER_PALETTE["green_valid"]
                        break
            ax2 = _plot_series_into_ax(ax, p_series, p_axes, cmap_name=p_data["cmap"])
            _apply_thresholds(ax, p_data["limits_and_thresholds"])

        banners = _apply_target_bands(ax, list(p.get("target_bands") or []) + list(p.get("regime_zones") or []), ax2=ax2)
        _apply_design_points(ax, p.get("design_points") or p.get("design_markers") or [])
        ax.set_title(p["title"], fontsize=10.2, fontweight="bold")
        if p_type not in ("lollipop_range", "annotated_matrix"):
            _add_combined_legend(ax, ax2, loc=p.get("legend_loc", "best"))
        if p_type not in ("lollipop_range", "annotated_matrix", "tornado_sensitivity", "waterfall_cascade", "violin_mc"):
            _resolve_annotation_overlaps(fig, ax, ax2, extra_artists=banners)
        kpi_txt = p.get("kpi_text") or (_format_kpis(data["kpis"]) if (idx == 0 and data.get("kpis")) else "")
        if kpi_txt:
            pref_kpi = str(p.get("kpi_loc", "upper right"))
            _place_kpi_box_smart(fig, ax, ax2, kpi_txt, preferred_loc=pref_kpi, extra_artists=banners, allow_outside_right=False)


def render_chart_from_json(json_path: Union[str, Path], png_path: Union[str, Path]) -> Path:
    """Render <plot_id>.png EXCLUSIVELY from its paired <plot_id>.json."""
    jpath = Path(json_path)
    ppath = Path(png_path)
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert_pure_ascii(data, context=jpath.name)
    assert_no_nan_inf(data, context=jpath.name)

    apply_dossier_style(dpi=300)
    plot_type = data["plot_type"]
    has_panels = bool(data.get("panels"))
    n_panels = len(data.get("panels") or [])
    nrows_est = int((data.get("layout") or {}).get("nrows", 2 if n_panels > 2 else 1))
    default_size = [15.4, 9.8] if (has_panels and nrows_est >= 2) or plot_type == "panel_grid_2x2" else [14.6, 7.0]
    figsize = list(data.get("figsize", default_size))
    if figsize[0] < 13.6:
        figsize[0] = default_size[0]
    if ((has_panels and nrows_est >= 2) or plot_type == "panel_grid_2x2") and figsize[1] < 9.2:
        figsize[1] = 9.8
    fig = plt.figure(figsize=tuple(figsize), facecolor="#FFFFFF")

    if has_panels:
        _render_panels(fig, data)
        if nrows_est >= 2:
            fig.subplots_adjust(left=0.056, right=0.955, top=0.840, bottom=0.082, hspace=0.34, wspace=0.28)
        else:
            fig.subplots_adjust(left=0.062, right=0.965, top=0.830, bottom=0.145, hspace=0.40, wspace=0.26)
    elif plot_type == "parallel_coordinates":
        _render_parallel_coordinates(fig, data)
    elif plot_type == "surface_3d":
        plt.close(fig)
        raise ValueError("3D plots (surface_3d) are strictly prohibited; use contour_topographic or 2D parametric slices.")
    elif plot_type == "polar_rose":
        _render_polar_rose(fig, data)
    elif plot_type == "radar_bar":
        _render_radar_bar(fig, data)
        fig.subplots_adjust(left=0.060, right=0.960, top=0.825, bottom=0.135, wspace=0.30)
    elif plot_type in ("bode", "bode_dual"):
        _render_bode(fig, data)
        fig.subplots_adjust(left=0.070, right=0.970, top=0.830, bottom=0.135, hspace=0.25)
    else:
        ax = fig.add_subplot(1, 1, 1)
        banners: List[Any] = []
        ax2: Optional[Axes] = None
        if plot_type == "grouped_bar":
            _render_grouped_bar(ax, data)
        elif plot_type == "lollipop_range":
            _render_lollipop_range(ax, data)
        elif plot_type == "annotated_matrix":
            _render_annotated_matrix(fig, ax, data)
        elif plot_type == "tornado_sensitivity":
            _render_tornado(ax, data)
        elif plot_type == "waterfall_cascade":
            _render_waterfall(ax, data)
        elif plot_type == "violin_mc":
            _render_violin_mc(ax, data)
        elif plot_type == "boxplot_mc":
            _render_boxplot_mc(ax, data)
        elif plot_type == "density_2d_kde":
            _render_density_2d_kde(ax, data)
        else:
            c_lvls = 32 if plot_type == "contour_topographic" else 18
            ax2 = _plot_series_into_ax(
                ax, data.get("series", []), data["axes"],
                cmap_name=data.get("cmap"), contour_levels=c_lvls,
            )
            _apply_thresholds(ax, data.get("limits_and_thresholds", []))
            banners = _apply_target_bands(ax, list(data.get("target_bands") or []) + list(data.get("regime_zones") or []), ax2=ax2)
            _apply_design_points(ax, data.get("design_points") or data.get("design_markers") or [])
            if plot_type in ("scatter_1to1", "scatter_regression"):
                lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
                ax.plot(lims, lims, color=DOSSIER_PALETTE["red_limit"], linestyle="--", linewidth=1.45, label="Ideal 1:1", zorder=6)
                ax.fill_between(lims, [0.9 * v for v in lims], [1.1 * v for v in lims], color=DOSSIER_PALETTE["gold_bright"], alpha=0.12, label="+/-10% Band", zorder=1)
                ax.set_xlim(lims)
                ax.set_ylim(lims)
            _add_combined_legend(ax, ax2, loc="best")
            if plot_type not in ("contour_topographic", "density_2d_kde"):
                _resolve_annotation_overlaps(fig, ax, ax2, extra_artists=banners)

        kpi_loc = str(data.get("kpi_loc") or ("upper left" if plot_type in ("scatter_1to1", "scatter_regression") else "upper right"))
        if plot_type == "tornado_sensitivity" and not data.get("kpi_loc"):
            kpi_loc = "lower right"
        if plot_type == "annotated_matrix":
            kpi_txt = _format_kpis(data["kpis"])
            if kpi_txt:
                ax.text(
                    1.18, 0.50, kpi_txt,
                    transform=ax.transAxes, va="center", ha="left",
                    fontsize=7.6, family="monospace", color=DOSSIER_PALETTE["charcoal"],
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="#FAFAFA", edgecolor=DOSSIER_PALETTE["gold_bright"], linewidth=0.95),
                    zorder=15,
                )
            fig.subplots_adjust(left=0.11, right=0.73, top=0.830, bottom=0.145)
        elif plot_type in ("multi_line", "ymd", "scatter_1to1", "scatter_regression"):
            placed_loc = _place_kpi_box_smart(
                fig, ax, ax2, _format_kpis(data["kpis"]),
                preferred_loc=kpi_loc, extra_artists=banners, allow_outside_right=True,
            )
            has_y2 = any(s.get("secondary_y") for s in data.get("series", []))
            if placed_loc == "outside_right":
                fig.subplots_adjust(left=0.072, right=0.74 if has_y2 else 0.79, top=0.830, bottom=0.145)
            else:
                fig.subplots_adjust(left=0.078, right=0.935 if has_y2 else 0.970, top=0.830, bottom=0.145)
        else:
            _add_kpi_box(ax, _format_kpis(data["kpis"]), loc=kpi_loc)
            fig.subplots_adjust(left=0.078, right=0.935 if any(s.get("secondary_y") for s in data.get("series", [])) else 0.970, top=0.830, bottom=0.145)

    _add_dossier_header(fig, data)
    _add_footer_note(fig, data)

    ppath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        ppath, dpi=300, facecolor="#FFFFFF", edgecolor="#FFFFFF",
        bbox_inches="tight", pad_inches=0.18,
    )
    plt.close(fig)
    return ppath


def validate_dossier_pair(
    json_path: Union[str, Path],
    png_path: Union[str, Path],
    schema: Dict[str, Any],
    min_width_px: int = 3800,
) -> Dict[str, Any]:
    """Audit strict 1-to-1 JSON <-> PNG invariants for one chart pair."""
    jpath = Path(json_path)
    ppath = Path(png_path)
    if not jpath.is_file():
        raise FileNotFoundError(f"Missing JSON: {jpath}")
    if not ppath.is_file():
        raise FileNotFoundError(f"Missing PNG: {ppath}")

    raw_text = jpath.read_text(encoding="utf-8")
    assert_pure_ascii(raw_text, context=str(jpath))
    data = json.loads(raw_text)
    assert_no_nan_inf(data, context=str(jpath))
    jsonschema.validate(instance=data, schema=schema)

    for fld in ("title", "subtitle", "notes", "badge"):
        val = data.get(fld, "")
        if isinstance(val, str) and "..." in val:
            raise ValueError(f"Forbidden ellipsis '...' in field '{fld}' of {jpath}")

    if data["chart_id"] != jpath.stem:
        raise ValueError(f"chart_id '{data['chart_id']}' != filename stem '{jpath.stem}'")
    if ppath.stem != jpath.stem:
        raise ValueError(f"PNG stem '{ppath.stem}' != JSON stem '{jpath.stem}'")

    sz = ppath.stat().st_size
    if sz <= 20 * 1024:
        raise ValueError(f"PNG too small ({sz} bytes): {ppath}")

    with Image.open(ppath) as im:
        dpi_info = im.info.get("dpi", (0.0, 0.0))
        if abs(float(dpi_info[0]) - 300.0) > 1.5 or abs(float(dpi_info[1]) - 300.0) > 1.5:
            raise ValueError(f"PNG DPI {dpi_info} != 300 in {ppath}")
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w < min_width_px:
            raise ValueError(f"PNG width {w} px < {min_width_px} px in {ppath}")
        for idx, pt in enumerate([(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]):
            px = rgb.getpixel(pt)
            if px != (255, 255, 255):
                raise ValueError(f"PNG corner[{idx}]={px} != (255,255,255) in {ppath}")

    return {
        "chart_id": data["chart_id"],
        "width_px": w,
        "height_px": h,
        "size_bytes": sz,
        "evidence_level": data["evidence_level"],
    }


def write_and_render_chart(
    domain_dir: Union[str, Path],
    chart_payload: Dict[str, Any],
    schema: Dict[str, Any],
    min_width_px: int = 3800,
) -> Tuple[Path, Path]:
    """Write data/<plot_id>.json, render figures/<plot_id>.png from it, and validate pair."""
    ddir = Path(domain_dir)
    plot_id = chart_payload["chart_id"]
    jpath = ddir / "data" / f"{plot_id}.json"
    ppath = ddir / "figures" / f"{plot_id}.png"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    ppath.parent.mkdir(parents=True, exist_ok=True)

    assert_pure_ascii(chart_payload, context=plot_id)
    assert_no_nan_inf(chart_payload, context=plot_id)
    jsonschema.validate(instance=chart_payload, schema=schema)

    jpath.write_text(json.dumps(chart_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    render_chart_from_json(jpath, ppath)
    validate_dossier_pair(jpath, ppath, schema=schema, min_width_px=min_width_px)
    return jpath, ppath

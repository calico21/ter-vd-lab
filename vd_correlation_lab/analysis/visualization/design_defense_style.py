#!/usr/bin/env python3
"""
Shared Formula Student Engineering Design Defense (IEEE / Publication-Grade)
Matplotlib style module for TeR27 Vehicle Dynamics.

Strict repository invariants enforced on every saved figure:
  - 100% pure ASCII source and annotations
  - Pure white (#FFFFFF) canvas & all 4 corner pixels == (255, 255, 255)
  - Exact 300 DPI metadata and file size > 20 KB
  - High-contrast colorblind-safe motorsport signal palette
  - Monospace KPI callout boxes and SI units on all axes
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib as mpl

if mpl.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
    try:
        matplotlib.use("Agg")
    except Exception:
        pass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image

# High-contrast, colorblind-safe IEEE / Motorsport Engineering palette on #FFFFFF
PALETTE: Dict[str, str] = {
    "navy": "#0F172A",       # Primary text / real telemetry / ground truth
    "blue": "#0055CC",       # TeR27 primary / 44-DOF / Active TV
    "cyan": "#0284C7",       # Front axle / secondary model (14-DOF)
    "amber": "#D97706",      # Rear axle / 7-DOF / warning threshold
    "crimson": "#DC2626",    # Limit / FSE regulatory bound / braking / violation
    "emerald": "#059669",    # Target achieved / regen / pass / optimized
    "violet": "#7C3AED",     # PINN residual / 3D kinematics / CasADi adjoint
    "teal": "#0D9488",       # Thermal / aero / secondary highlight
    "slate": "#64748B",      # Baseline / TeR26 / muted comparison
    "light_slate": "#CBD5E1",
    "bg_fig": "#FFFFFF",
    "bg_ax": "#FFFFFF",
    "bg_box": "#F8FAFC",
    "grid": "#E2E8F0",
    "grid_minor": "#F1F5F9",
    "spine": "#334155",
    "text": "#0F172A",
    "muted": "#475569",
}

COLOR_CYCLE: List[str] = [
    PALETTE["blue"],
    PALETTE["amber"],
    PALETTE["emerald"],
    PALETTE["crimson"],
    PALETTE["violet"],
    PALETTE["cyan"],
    PALETTE["teal"],
    PALETTE["slate"],
]

_KPI_LOC_MAP: Dict[str, Tuple[float, float, str, str]] = {
    "upper right": (0.975, 0.96, "right", "top"),
    "upper left": (0.025, 0.96, "left", "top"),
    "lower right": (0.975, 0.04, "right", "bottom"),
    "lower left": (0.025, 0.04, "left", "bottom"),
    "upper center": (0.50, 0.96, "center", "top"),
    "lower center": (0.50, 0.04, "center", "bottom"),
}


def apply_design_defense_style(dpi: int = 300) -> None:
    """Apply IEEE / Design Defense white-canvas Matplotlib rcParams."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": dpi,
            "figure.facecolor": PALETTE["bg_fig"],
            "savefig.facecolor": PALETTE["bg_fig"],
            "savefig.edgecolor": PALETTE["bg_fig"],
            "figure.edgecolor": PALETTE["bg_fig"],
            "axes.facecolor": PALETTE["bg_ax"],
            "axes.edgecolor": PALETTE["spine"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["text"],
            "axes.titlecolor": PALETTE["text"],
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 7.0,
            "axes.labelsize": 9.0,
            "axes.labelpad": 4.5,
            "axes.prop_cycle": mpl.cycler(color=COLOR_CYCLE),
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.9,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 8.8,
            "legend.facecolor": PALETTE["bg_box"],
            "legend.edgecolor": PALETTE["light_slate"],
            "legend.framealpha": 0.94,
            "legend.fontsize": 7.8,
            "legend.borderpad": 0.45,
            "lines.linewidth": 1.75,
            "lines.markersize": 4.5,
        }
    )


def add_header(
    fig: Figure,
    title: str,
    subtitle: str,
    badge: str = "TeR27 | 280.0 kg | 4WD G=12.5 | ClA=4.68 m^2",
    top_y: float = 0.975,
) -> None:
    """Render a clean engineering header with title, subtitle, and vehicle spec badge."""
    fig.text(
        0.015,
        top_y,
        title,
        ha="left",
        va="top",
        fontsize=13.0,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    fig.text(
        0.015,
        top_y - 0.032,
        subtitle,
        ha="left",
        va="top",
        fontsize=8.8,
        color=PALETTE["muted"],
    )
    fig.text(
        0.985,
        top_y - 0.004,
        badge,
        ha="right",
        va="top",
        fontsize=7.6,
        fontfamily="monospace",
        fontweight="bold",
        color=PALETTE["blue"],
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#EFF6FF",
            "edgecolor": "#BFDBFE",
            "linewidth": 0.9,
        },
    )


def add_kpi_callout(
    ax: Axes,
    text: str,
    loc: str = "upper right",
    fontsize: float = 7.4,
    edgecolor: Optional[str] = None,
) -> None:
    """Attach a crisp monospace KPI callout box inside axes without overflowing."""
    x, y, ha, va = _KPI_LOC_MAP.get(loc, _KPI_LOC_MAP["upper right"])
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontfamily="monospace",
        color=PALETTE["navy"],
        zorder=15,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": PALETTE["bg_box"],
            "edgecolor": edgecolor or PALETTE["light_slate"],
            "linewidth": 0.85,
            "alpha": 0.95,
        },
    )


def add_target_line(
    ax: Axes,
    value: float,
    label: str,
    axis: str = "y",
    color: Optional[str] = None,
    linestyle: str = "--",
    linewidth: float = 1.25,
) -> None:
    """Draw a labeled design target or FSE regulatory threshold line."""
    c = color or PALETTE["crimson"]
    if axis == "y":
        ax.axhline(value, color=c, linestyle=linestyle, linewidth=linewidth, label=label, zorder=4)
    else:
        ax.axvline(value, color=c, linestyle=linestyle, linewidth=linewidth, label=label, zorder=4)


def save_design_fig(
    fig: Figure,
    path: Union[str, Path],
    dpi: int = 300,
    pad_inches: float = 0.16,
    close: bool = True,
) -> Path:
    """Export figure at 300 DPI on pure #FFFFFF canvas and validate repo PNG gates."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        dpi=dpi,
        facecolor="#FFFFFF",
        edgecolor="#FFFFFF",
        bbox_inches="tight",
        pad_inches=pad_inches,
    )
    if close:
        plt.close(fig)

    sz = out.stat().st_size
    assert sz > 20 * 1024, f"{out} size {sz} bytes <= 20 KB"
    with Image.open(out) as im:
        dpi_info = im.info.get("dpi", (0.0, 0.0))
        assert abs(float(dpi_info[0]) - 300.0) <= 1.0 and abs(float(dpi_info[1]) - 300.0) <= 1.0, (
            f"{out} DPI={dpi_info} != 300"
        )
        rgb = im.convert("RGB")
        w, h = rgb.size
        for idx, pt in enumerate([(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]):
            px = rgb.getpixel(pt)
            assert px == (255, 255, 255), f"{out} corner[{idx}]={px} != (255, 255, 255)"
    return out

"""Canonical coordinate frame definitions, corner ordering, and unit enums."""

from __future__ import annotations

from enum import Enum


class FrameId(str, Enum):
    """Supported 3D coordinate frames (all right-handed)."""

    ISO_8855 = "iso_8855"          # +X fwd, +Y left, +Z up (ROS REP-103)
    GODOT_LOCAL = "godot_local"    # +X right, +Y up, -Z fwd
    SAE_J670 = "sae_j670"          # +X fwd, +Y right, +Z down
    OPTIMUM_K = "optimum_k"        # Configurable adapter (defaults to ISO 8855)


class CornerOrder(str, Enum):
    """Canonical 4-corner ordering [FL, FR, RL, RR]."""

    FL = "FL"
    FR = "FR"
    RL = "RL"
    RR = "RR"


CANONICAL_CORNERS: tuple[CornerOrder, ...] = (
    CornerOrder.FL,
    CornerOrder.FR,
    CornerOrder.RL,
    CornerOrder.RR,
)


class LengthUnit(str, Enum):
    M = "m"
    MM = "mm"


class AngleUnit(str, Enum):
    RAD = "rad"
    DEG = "deg"

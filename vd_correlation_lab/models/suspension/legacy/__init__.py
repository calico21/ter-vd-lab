"""
Legacy suspension re-exports for 100% backward compatibility with TeR26,
Championship Control Stack, existing 14-DOF CasADi callers, and Godot 4 LUTs.
"""

from __future__ import annotations

from typing import Optional

from vd_correlation_lab.models.differentiable_casadi.suspension_casadi import (
    SUSPENSION_MODES,
    SuspensionCasADi,
    SuspensionConfigData,
    load_suspension_config,
    normalize_suspension_mode,
)
from vd_correlation_lab.models.kinematics.ter26_double_wishbone_3d import (
    Corner3D,
    FRONT_LEFT_HARDPOINTS_MM,
    REAR_LEFT_HARDPOINTS_MM,
    TER26_VEHICLE_PARAMS,
)


class LegacySuspensionWrapper(SuspensionCasADi):
    """Thin backward-compatible alias over SuspensionCasADi (v1 rigid kinematics)."""

    def __init__(
        self,
        cfg: SuspensionConfigData,
        wheelbase: float,
        track_front: float,
    ) -> None:
        super().__init__(cfg=cfg, wheelbase=wheelbase, track_front=track_front)

    @property
    def is_legacy(self) -> bool:
        return True

    @classmethod
    def from_json(
        cls,
        susp_json_path,
        wheelbase: float = 1.54,
        track_front: float = 1.23,
        mode: str = "3d_double_wishbone_lut",
    ) -> "LegacySuspensionWrapper":
        cfg = load_suspension_config(susp_json_path, mode=mode)
        return cls(cfg=cfg, wheelbase=wheelbase, track_front=track_front)


__all__ = [
    "Corner3D",
    "FRONT_LEFT_HARDPOINTS_MM",
    "LegacySuspensionWrapper",
    "REAR_LEFT_HARDPOINTS_MM",
    "SUSPENSION_MODES",
    "SuspensionCasADi",
    "SuspensionConfigData",
    "TER26_VEHICLE_PARAMS",
    "load_suspension_config",
    "normalize_suspension_mode",
]

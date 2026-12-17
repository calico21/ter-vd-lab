"""
Suspension models package for Mirena / TeR vehicle dynamics.

Subpackages:
  - legacy: Backward-compatible v1 rigid kinematics & LUTs (default for TeR26 & legacy callers)
  - v2:     TeR_Suspension v2 (3D CAD kinematics, 6x6 elastokinematics, 4-way softplus damper +
            Dahl stiction, ISO 8608 roughness & kerbs)
"""

from __future__ import annotations

from vd_correlation_lab.models.suspension import legacy, v2
from vd_correlation_lab.models.suspension.legacy import (
    LegacySuspensionWrapper,
    SUSPENSION_MODES,
    SuspensionCasADi,
    SuspensionConfigData,
    load_suspension_config,
    normalize_suspension_mode,
)
from vd_correlation_lab.models.suspension.v2 import (
    Damper4WayClicks,
    Elastokinematics6x6,
    ISO8608RoadProfile,
    LinkageKinematics3D,
    NonlinearDamper4Way,
    SeriesCoiloverSpringStack,
    SmoothKerbProfile,
    TeRSuspensionV2,
    compute_cplv,
    effective_grip_loss_from_cplv,
)

__all__ = [
    "Damper4WayClicks",
    "Elastokinematics6x6",
    "ISO8608RoadProfile",
    "LegacySuspensionWrapper",
    "LinkageKinematics3D",
    "NonlinearDamper4Way",
    "SUSPENSION_MODES",
    "SeriesCoiloverSpringStack",
    "SmoothKerbProfile",
    "SuspensionCasADi",
    "SuspensionConfigData",
    "TeRSuspensionV2",
    "compute_cplv",
    "effective_grip_loss_from_cplv",
    "legacy",
    "load_suspension_config",
    "normalize_suspension_mode",
    "v2",
]

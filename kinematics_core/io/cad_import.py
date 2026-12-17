"""Contracts for importing CAD / OptimumKinematics hardpoint tables (Phase 1)."""

from __future__ import annotations

from pathlib import Path

from kinematics_core.frames.transforms import OptimumKinematicsAdapter
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema


def import_optimum_kinematics_table(
    source_path: Path,
    adapter: OptimumKinematicsAdapter | None = None,
) -> Hardpoints3DSchema:
    """Import an OptimumKinematics Excel/CSV export into ISO 8855 Hardpoints3DSchema."""
    raise NotImplementedError("Fase 1: pendiente de implementar importador CAD/OptimumKinematics")

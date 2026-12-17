"""Corner 6x6 compliance matrix schema (`compliance.json`)."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from kinematics_core.schemas.provenance import Provenance


class ComplianceMode(str, Enum):
    RIGID_ONLY = "rigid_only"
    ELASTOKINEMATIC = "elastokinematic"


def _zero_6x6() -> List[List[float]]:
    return [[0.0 for _ in range(6)] for _ in range(6)]


class CornerCompliance6x6(BaseModel):
    """Symmetric 6x6 compliance matrix mapping [Fx, Fy, Fz, Mx, My, Mz] -> [dx, dy, dz, rx, ry, rz]."""

    model_config = ConfigDict(extra="forbid")

    matrix_6x6: List[List[float]] = Field(default_factory=_zero_6x6)
    provenance: Provenance = Provenance.ESTIMATED
    notes: Optional[str] = None

    @field_validator("matrix_6x6")
    @classmethod
    def _validate_6x6_shape(cls, v: List[List[float]]) -> List[List[float]]:
        if len(v) != 6 or any(len(row) != 6 for row in v):
            raise ValueError("matrix_6x6 must be a 6x6 matrix")
        return v


class ComplianceSchema(BaseModel):
    """`compliance.json` schema; defaults to `rigid_only`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    mode: ComplianceMode = ComplianceMode.RIGID_ONLY
    units_translation: str = Field(default="m/N", pattern=r"^m/N$")
    units_rotation: str = Field(default="rad/Nm", pattern=r"^rad/Nm$")
    front: CornerCompliance6x6 = Field(default_factory=CornerCompliance6x6)
    rear: CornerCompliance6x6 = Field(default_factory=CornerCompliance6x6)
    notes: Optional[str] = None

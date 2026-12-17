"""Explicit parameter provenance definitions for SSOT validation."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Provenance(str, Enum):
    """Origin / confidence classification of a physical parameter or hardpoint."""

    MEASURED = "measured"
    CAD_NOMINAL = "cad_nominal"
    CALIBRATED = "calibrated"
    ESTIMATED = "estimated"
    ASSUMED = "assumed"


class ProvenanceTag(BaseModel):
    """Structured provenance metadata attached to parameters or hardpoint sets."""

    provenance: Provenance
    source: Optional[str] = Field(
        default=None,
        description="Document, CAD assembly, test run, or file that produced this value.",
    )
    notes: Optional[str] = None

"""Constrained multi-objective kinematic optimization job & candidate schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class OptimizationSolverMode(str, Enum):
    PARETO_NSGA2 = "pareto_nsga2"
    NLP_IFT_IPOPT = "nlp_ift_ipopt"
    HYBRID_PARETO_THEN_IPOPT = "hybrid_pareto_then_ipopt"
    SHIM_ADVISOR = "shim_advisor"


class OptimizationJobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NOT_IMPLEMENTED = "not_implemented"


class DesignVariableSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    axle: str = "front_left"
    hardpoint: str
    axis: str = Field(pattern=r"^(x|y|z)$")
    lower_bound_m: float
    upper_bound_m: float
    symmetry_mirror_y: bool = True


class ObjectiveSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    direction: str = Field(default="minimize", pattern=r"^(minimize|maximize)$")
    weight: float = 1.0
    target: Optional[float] = None


class ConstraintSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str = Field(default="kpi_bound", pattern=r"^(kpi_bound|packaging|jacobian_sigma_min)$")
    lower: Optional[float] = None
    upper: Optional[float] = None


class OptimizationSolverConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: OptimizationSolverMode = OptimizationSolverMode.HYBRID_PARETO_THEN_IPOPT
    poses_grid: Dict[str, Any] = Field(default_factory=dict)
    seed: int = 42
    robustness_k_sigma: float = 2.0
    max_iters: int = Field(default=100, ge=1, le=10000)
    use_telemetry_occupancy_weights: bool = False


class ActiveConstraintStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: float
    limit: float
    lambda_value: float = 0.0
    is_active: bool = False


class OptimizationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    variables: Dict[str, float]
    kpis: Dict[str, float]
    objectives: Dict[str, float]
    feasible: bool
    active_constraints: List[ActiveConstraintStatus] = Field(default_factory=list)
    pareto_rank: int = 1
    synthetic_preview: bool = False


class OptimizationJobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    label: str = "Kinematic optimization"
    tags: List[str] = Field(default_factory=list)
    design_variables: List[DesignVariableSpec]
    objectives: List[ObjectiveSpec]
    constraints: List[ConstraintSpec] = Field(default_factory=list)
    solver_config: OptimizationSolverConfig = Field(default_factory=OptimizationSolverConfig)


class OptimizationJobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    vehicle_id: str
    label: str
    tags: List[str] = Field(default_factory=list)
    status: OptimizationJobStatus
    created_at_iso: str
    updated_at_iso: str
    progress_pct: float = 0.0
    message: Optional[str] = None
    mode: Optional[str] = None
    seed: Optional[int] = None
    current_generation: int = 0
    error_detail: Optional[str] = None
    started_at_iso: Optional[str] = None
    finished_at_iso: Optional[str] = None
    best_summary: Dict[str, Any] = Field(default_factory=dict)
    undefined_packaging_constraints: List[str] = Field(default_factory=list)
    synthetic_preview: bool = False
    request: OptimizationJobCreate
    candidates: List[OptimizationCandidate] = Field(default_factory=list)

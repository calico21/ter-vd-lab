"""Deterministic NumPy NSGA-II backend (no pymoo dependency required).

Implements:
- Deb's feasibility-first dominance & binary tournament selection
- Fast non-dominated sorting & crowding distance
- Simulated Binary Crossover (SBX) & polynomial mutation
- Cooperative cancellation & per-generation feasibility tracking
- Optional 2D hypervolume indicator
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from kinematics_core.optimizer.multi_pose import MultiPoseEvalResult, MultiPoseEvaluator, var_key
from kinematics_core.schemas.optimization import (
    ActiveConstraintStatus,
    OptimizationCandidate,
)


@dataclass
class _Individual:
    x: NDArray[np.float64]
    ev: MultiPoseEvalResult
    rank: int = 1
    crowding: float = 0.0


@dataclass
class Nsga2Report:
    candidates: List[OptimizationCandidate]
    individuals: List[_Individual]
    feasibility_history: List[float]
    hypervolume_2d: Optional[float]
    generations_run: int
    elapsed_s: float
    cancelled: bool = False
    undefined_packaging: List[str] = field(default_factory=list)


def _deb_dominates(a: _Individual, b: _Individual) -> bool:
    """Deb's feasibility-first Pareto dominance (all objectives minimized)."""
    a_f, b_f = a.ev.feasible, b.ev.feasible
    if a_f and not b_f:
        return True
    if b_f and not a_f:
        return False
    if not a_f and not b_f:
        return a.ev.violation_sum < b.ev.violation_sum
    oa, ob = a.ev.objectives_min, b.ev.objectives_min
    return bool(np.all(oa <= ob) and np.any(oa < ob))


def fast_non_dominated_sort(pop: List[_Individual]) -> List[List[int]]:
    n = len(pop)
    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if _deb_dominates(pop[i], pop[j]):
                dom_sets[i].append(j)
                dom_count[j] += 1
            elif _deb_dominates(pop[j], pop[i]):
                dom_sets[j].append(i)
                dom_count[i] += 1
        if dom_count[i] == 0:
            pop[i].rank = 1
            fronts[0].append(i)

    f_idx = 0
    while f_idx < len(fronts) and fronts[f_idx]:
        next_front: List[int] = []
        for i in fronts[f_idx]:
            for j in dom_sets[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    pop[j].rank = f_idx + 2
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        f_idx += 1
    return fronts


def assign_crowding_distance(pop: List[_Individual], front: List[int]) -> None:
    if not front:
        return
    for i in front:
        pop[i].crowding = 0.0
    if len(front) <= 2:
        for i in front:
            pop[i].crowding = float("inf")
        return
    m = len(pop[front[0]].ev.objectives_min)
    for k in range(m):
        order = sorted(front, key=lambda idx: float(pop[idx].ev.objectives_min[k]))
        pop[order[0]].crowding = float("inf")
        pop[order[-1]].crowding = float("inf")
        f_min = float(pop[order[0]].ev.objectives_min[k])
        f_max = float(pop[order[-1]].ev.objectives_min[k])
        span = f_max - f_min
        if span < 1e-12:
            continue
        for pos in range(1, len(order) - 1):
            prev_v = float(pop[order[pos - 1]].ev.objectives_min[k])
            next_v = float(pop[order[pos + 1]].ev.objectives_min[k])
            pop[order[pos]].crowding += (next_v - prev_v) / span


def _binary_tournament(pop: List[_Individual], rng: np.random.Generator) -> _Individual:
    i, j = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
    a, b = pop[i], pop[j]
    if a.rank < b.rank:
        return a
    if b.rank < a.rank:
        return b
    if a.crowding > b.crowding:
        return a
    return b


def _sbx_crossover(
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    lb: NDArray[np.float64],
    ub: NDArray[np.float64],
    rng: np.random.Generator,
    eta: float = 15.0,
    pc: float = 0.9,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    if rng.random() > pc:
        return p1.copy(), p2.copy()
    c1, c2 = p1.copy(), p2.copy()
    for i in range(len(p1)):
        if rng.random() <= 0.5 and abs(p1[i] - p2[i]) > 1e-12:
            u = rng.random()
            if u <= 0.5:
                beta = (2.0 * u) ** (1.0 / (eta + 1.0))
            else:
                beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
            c1[i] = 0.5 * ((1.0 + beta) * p1[i] + (1.0 - beta) * p2[i])
            c2[i] = 0.5 * ((1.0 - beta) * p1[i] + (1.0 + beta) * p2[i])
    return np.clip(c1, lb, ub), np.clip(c2, lb, ub)


def _poly_mutation(
    x: NDArray[np.float64],
    lb: NDArray[np.float64],
    ub: NDArray[np.float64],
    rng: np.random.Generator,
    eta: float = 20.0,
) -> NDArray[np.float64]:
    out = x.copy()
    pm = 1.0 / max(1, len(x))
    for i in range(len(x)):
        if rng.random() <= pm:
            span = max(float(ub[i] - lb[i]), 1e-12)
            u = rng.random()
            if u < 0.5:
                delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
            else:
                delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
            out[i] = np.clip(out[i] + delta * span, lb[i], ub[i])
    return out


def compute_hypervolume_2d(points: NDArray[np.float64], ref: NDArray[np.float64]) -> float:
    """Exact 2D hypervolume for minimization objectives dominated by `ref`."""
    if len(points) == 0 or points.shape[1] < 2:
        return 0.0
    pts = points[:, :2]
    pts = pts[(pts[:, 0] <= ref[0]) & (pts[:, 1] <= ref[1])]
    if len(pts) == 0:
        return 0.0
    order = np.argsort(pts[:, 0])
    pts = pts[order]
    hv = 0.0
    prev_y = float(ref[1])
    for x_v, y_v in pts:
        if y_v < prev_y:
            hv += float(ref[0] - x_v) * (prev_y - float(y_v))
            prev_y = float(y_v)
    return max(0.0, hv)


def individual_to_candidate(
    ind: _Individual,
    evaluator: MultiPoseEvaluator,
    candidate_id: str,
) -> OptimizationCandidate:
    active = [
        ActiveConstraintStatus(
            name=it.name,
            value=float(it.value),
            limit=float(it.limit),
            lambda_value=0.0,
            is_active=bool(-float(it.margin) < 1e-3),
        )
        for it in ind.ev.constraint_items
    ]
    return OptimizationCandidate(
        candidate_id=candidate_id,
        variables={var_key(dv): float(ind.x[i]) for i, dv in enumerate(evaluator.design_variables)},
        kpis=ind.ev.kpis,
        objectives=ind.ev.objectives_raw,
        feasible=ind.ev.feasible,
        active_constraints=active,
        pareto_rank=int(ind.rank),
        synthetic_preview=False,
    )


def run_pareto_nsga2(
    evaluator: MultiPoseEvaluator,
    population_size: int = 24,
    generations: int = 12,
    seed: int = 42,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Nsga2Report:
    """Run deterministic NumPy NSGA-II and return only rank-1 non-dominated candidates."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    pop_n = max(6, int(population_size))
    gen_n = max(1, int(generations))

    # Initialize population including baseline x0
    pop: List[_Individual] = []
    ev0 = evaluator.evaluate(evaluator.x0, use_cache=False)
    pop.append(_Individual(x=evaluator.x0.copy(), ev=ev0))
    while len(pop) < pop_n:
        if cancel_event is not None and cancel_event.is_set():
            return Nsga2Report([], [], [], None, 0, time.perf_counter() - t0, cancelled=True)
        xr = evaluator.lb + rng.random(evaluator.n_vars) * evaluator.var_scale
        pop.append(_Individual(x=xr, ev=evaluator.evaluate(xr, use_cache=False)))

    fronts = fast_non_dominated_sort(pop)
    for f in fronts:
        assign_crowding_distance(pop, f)

    feas_hist: List[float] = []
    cancelled = False
    gens_run = 0

    for g in range(gen_n):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        offspring: List[_Individual] = []
        while len(offspring) < pop_n:
            p1 = _binary_tournament(pop, rng)
            p2 = _binary_tournament(pop, rng)
            c1, c2 = _sbx_crossover(p1.x, p2.x, evaluator.lb, evaluator.ub, rng)
            c1 = _poly_mutation(c1, evaluator.lb, evaluator.ub, rng)
            c2 = _poly_mutation(c2, evaluator.lb, evaluator.ub, rng)
            offspring.append(_Individual(x=c1, ev=evaluator.evaluate(c1, use_cache=False)))
            if len(offspring) < pop_n:
                offspring.append(_Individual(x=c2, ev=evaluator.evaluate(c2, use_cache=False)))

        combined = pop + offspring
        c_fronts = fast_non_dominated_sort(combined)
        next_pop: List[_Individual] = []
        for f in c_fronts:
            assign_crowding_distance(combined, f)
            if len(next_pop) + len(f) <= pop_n:
                next_pop.extend(combined[i] for i in f)
            else:
                remaining = pop_n - len(next_pop)
                sorted_f = sorted(f, key=lambda idx: combined[idx].crowding, reverse=True)
                next_pop.extend(combined[i] for i in sorted_f[:remaining])
                break
        pop = next_pop
        gens_run = g + 1
        feas_rate = sum(1 for ind in pop if ind.ev.feasible) / float(len(pop))
        feas_hist.append(feas_rate)

        if progress_cb is not None:
            pct = 100.0 * (g + 1) / float(gen_n)
            progress_cb(pct, f"NSGA-II gen {g + 1}/{gen_n} · feasible={100.0 * feas_rate:.0f}%")

    final_fronts = fast_non_dominated_sort(pop)
    front1_idx = final_fronts[0] if final_fronts else []
    assign_crowding_distance(pop, front1_idx)
    front1 = [pop[i] for i in front1_idx]
    # Sort deterministically by first objective then second
    front1.sort(key=lambda ind: tuple(float(v) for v in ind.ev.objectives_min))

    hv: Optional[float] = None
    feas_pts = np.array([ind.ev.objectives_min[:2] for ind in front1 if ind.ev.feasible and len(ind.ev.objectives_min) >= 2])
    if len(feas_pts) >= 1:
        ref = np.max(feas_pts, axis=0) + 0.1 * np.maximum(np.ptp(feas_pts, axis=0), 1.0)
        hv = compute_hypervolume_2d(feas_pts, ref)

    cands = [individual_to_candidate(ind, evaluator, f"nsga2_{i:02d}") for i, ind in enumerate(front1, 1)]
    undef = ev0.undefined_packaging
    return Nsga2Report(
        candidates=cands,
        individuals=front1,
        feasibility_history=feas_hist,
        hypervolume_2d=hv,
        generations_run=gens_run,
        elapsed_s=time.perf_counter() - t0,
        cancelled=cancelled,
        undefined_packaging=undef,
    )

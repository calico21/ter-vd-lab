"""Unified Phase 3 optimization dispatcher for all 4 solver modes."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from kinematics_core.optimizer.multi_pose import MultiPoseEvaluator, var_key
from kinematics_core.optimizer.nlp_ipopt import solve_nlp_ipopt
from kinematics_core.optimizer.pareto_nsga2 import (
    _Individual,
    assign_crowding_distance,
    fast_non_dominated_sort,
    individual_to_candidate,
    run_pareto_nsga2,
)
from kinematics_core.schemas.optimization import (
    ActiveConstraintStatus,
    OptimizationCandidate,
    OptimizationJobCreate,
    OptimizationSolverMode,
)
from kinematics_core.schemas.packaging import PackagingConstraintsSchema
from kinematics_core.schemas.subsystems import VehicleSSOTBundle


@dataclass
class Phase3RunSummary:
    candidates: List[OptimizationCandidate]
    mode: OptimizationSolverMode
    elapsed_s: float
    message: str
    undefined_packaging: List[str] = field(default_factory=list)
    cancelled: bool = False
    return_status: Optional[str] = None
    iterations: int = 0
    primal_violation: float = 0.0
    hypervolume_2d: Optional[float] = None
    feasibility_history: List[float] = field(default_factory=list)


def _select_diverse_seeds(individuals: List[_Individual], k: int = 3) -> List[_Individual]:
    if len(individuals) <= k:
        return list(individuals)
    assign_crowding_distance(individuals, list(range(len(individuals))))
    ordered = sorted(individuals, key=lambda ind: float(ind.ev.objectives_min[0]))
    selected: List[_Individual] = [ordered[0], ordered[-1]]
    used = {0, len(ordered) - 1}
    interior = sorted(
        (i for i in range(len(ordered)) if i not in used),
        key=lambda i: ordered[i].crowding,
        reverse=True,
    )
    for i in interior:
        if len(selected) >= k:
            break
        selected.append(ordered[i])
    return selected


def run_phase3_optimization(
    bundle: VehicleSSOTBundle,
    request: OptimizationJobCreate,
    *,
    packaging_override: Optional[PackagingConstraintsSchema] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    shim_step_m: float = 0.0005,
    population_size: Optional[int] = None,
    generations: Optional[int] = None,
    hybrid_k_seeds: int = 3,
) -> Phase3RunSummary:
    """Execute one of the 4 Phase 3 optimization backends on real kinematics_core."""
    t0 = time.perf_counter()
    cfg = request.solver_config
    evaluator = MultiPoseEvaluator(
        bundle=bundle,
        design_variables=request.design_variables,
        objectives=request.objectives,
        constraints=request.constraints,
        poses_grid=cfg.poses_grid,
        packaging_override=packaging_override,
        robustness_k_sigma=cfg.robustness_k_sigma,
    )

    if cfg.mode == OptimizationSolverMode.NLP_IFT_IPOPT:
        rep = solve_nlp_ipopt(
            evaluator,
            x_init=evaluator.x0,
            max_iters=min(cfg.max_iters, 80),
            candidate_id="ipopt_01",
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
        return Phase3RunSummary(
            candidates=[rep.candidate],
            mode=cfg.mode,
            elapsed_s=rep.elapsed_s,
            message=f"IPOPT {rep.return_status} ({rep.iterations} iters, primal_viol={rep.primal_violation:.2e})",
            undefined_packaging=rep.undefined_packaging,
            return_status=rep.return_status,
            iterations=rep.iterations,
            primal_violation=rep.primal_violation,
        )

    if cfg.mode == OptimizationSolverMode.PARETO_NSGA2:
        pop_n = population_size if population_size is not None else max(12, min(40, int(cfg.max_iters // 3) or 18))
        gen_n = generations if generations is not None else max(5, min(25, int(cfg.max_iters // 6) or 10))
        rep = run_pareto_nsga2(
            evaluator,
            population_size=pop_n,
            generations=gen_n,
            seed=cfg.seed,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
        return Phase3RunSummary(
            candidates=rep.candidates,
            mode=cfg.mode,
            elapsed_s=rep.elapsed_s,
            message=(
                f"NSGA-II cancelled at gen {rep.generations_run}"
                if rep.cancelled
                else f"NSGA-II completed ({rep.generations_run} gens, {len(rep.candidates)} non-dominated)"
            ),
            undefined_packaging=rep.undefined_packaging,
            cancelled=rep.cancelled,
            iterations=rep.generations_run,
            hypervolume_2d=rep.hypervolume_2d,
            feasibility_history=rep.feasibility_history,
        )

    if cfg.mode == OptimizationSolverMode.HYBRID_PARETO_THEN_IPOPT:
        pop_n = population_size if population_size is not None else 16
        gen_n = generations if generations is not None else 6
        nsga_rep = run_pareto_nsga2(
            evaluator,
            population_size=pop_n,
            generations=gen_n,
            seed=cfg.seed,
            cancel_event=cancel_event,
            progress_cb=(
                (lambda pct, msg: progress_cb(0.6 * pct, msg)) if progress_cb else None
            ),
        )
        if nsga_rep.cancelled:
            return Phase3RunSummary(
                candidates=nsga_rep.candidates,
                mode=cfg.mode,
                elapsed_s=time.perf_counter() - t0,
                message="Hybrid optimization cancelled during NSGA-II phase",
                undefined_packaging=nsga_rep.undefined_packaging,
                cancelled=True,
                feasibility_history=nsga_rep.feasibility_history,
            )

        seeds = _select_diverse_seeds(nsga_rep.individuals, k=max(1, hybrid_k_seeds))
        combined_inds: List[_Individual] = list(nsga_rep.individuals)
        ipopt_cands: List[OptimizationCandidate] = []
        total_iters = nsga_rep.generations_run
        max_primal = 0.0

        for idx, seed_ind in enumerate(seeds, 1):
            if cancel_event is not None and cancel_event.is_set():
                return Phase3RunSummary(
                    candidates=nsga_rep.candidates + ipopt_cands,
                    mode=cfg.mode,
                    elapsed_s=time.perf_counter() - t0,
                    message="Hybrid optimization cancelled during IPOPT refinement",
                    undefined_packaging=nsga_rep.undefined_packaging,
                    cancelled=True,
                    iterations=total_iters,
                )
            if progress_cb is not None:
                progress_cb(60.0 + 40.0 * (idx - 1) / len(seeds), f"IPOPT refining seed {idx}/{len(seeds)}...")
            irep = solve_nlp_ipopt(
                evaluator,
                x_init=seed_ind.x,
                max_iters=min(40, max(10, cfg.max_iters // 2)),
                candidate_id=f"hybrid_ipopt_{idx:02d}",
                cancel_event=cancel_event,
            )
            total_iters += irep.iterations
            max_primal = max(max_primal, irep.primal_violation)
            ipopt_cands.append(irep.candidate)
            x_ref = np.array([irep.candidate.variables[var_key(dv)] for dv in evaluator.design_variables])
            combined_inds.append(_Individual(x=x_ref, ev=irep.eval_result))

        # Re-filter combined set by non-dominance, keeping IPOPT Lagrange multipliers on refined points
        fronts = fast_non_dominated_sort(combined_inds)
        front1_idx = set(fronts[0]) if fronts else set()
        n_nsga = len(nsga_rep.individuals)
        final_cands: List[OptimizationCandidate] = []
        for idx in sorted(front1_idx):
            if idx < n_nsga:
                final_cands.append(individual_to_candidate(combined_inds[idx], evaluator, f"hybrid_nsga_{idx + 1:02d}"))
            else:
                final_cands.append(ipopt_cands[idx - n_nsga])
        if not final_cands:
            final_cands = ipopt_cands or nsga_rep.candidates

        if progress_cb is not None:
            progress_cb(100.0, f"Hybrid finished: {len(final_cands)} non-dominated ({len(ipopt_cands)} IPOPT-refined)")

        return Phase3RunSummary(
            candidates=final_cands,
            mode=cfg.mode,
            elapsed_s=time.perf_counter() - t0,
            message=f"Hybrid completed: {nsga_rep.generations_run} NSGA-II gens + {len(seeds)} IPOPT refinements → {len(final_cands)} Pareto points",
            undefined_packaging=nsga_rep.undefined_packaging,
            iterations=total_iters,
            primal_violation=max_primal,
            hypervolume_2d=nsga_rep.hypervolume_2d,
            feasibility_history=nsga_rep.feasibility_history,
        )

    # SHIM_ADVISOR: continuous IPOPT followed by discrete shim-step snapping + feasibility check
    step = float(cfg.poses_grid.get("shim_step_m", shim_step_m)) if cfg.poses_grid else shim_step_m
    step = max(1e-4, step)
    ipopt_rep = solve_nlp_ipopt(
        evaluator,
        x_init=evaluator.x0,
        max_iters=min(50, max(10, cfg.max_iters)),
        candidate_id="shim_continuous",
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    x_cont = np.array([ipopt_rep.candidate.variables[var_key(dv)] for dv in evaluator.design_variables])
    # Snap deltas relative to x0 to nearest discrete shim multiple within bounds
    deltas = np.round((x_cont - evaluator.x0) / step) * step
    x_disc = np.clip(evaluator.x0 + deltas, evaluator.lb, evaluator.ub)
    ev_disc = evaluator.evaluate(x_disc, use_cache=False)

    # Simple 1D coordinate local search over +/- 1 shim step if infeasible or improvable
    best_x, best_ev = x_disc, ev_disc
    for i in range(evaluator.n_vars):
        for sgn in (-1.0, 1.0):
            cand_x = best_x.copy()
            cand_x[i] = np.clip(best_x[i] + sgn * step, evaluator.lb[i], evaluator.ub[i])
            cand_ev = evaluator.evaluate(cand_x, use_cache=False)
            if (cand_ev.feasible and not best_ev.feasible) or (
                cand_ev.feasible == best_ev.feasible and cand_ev.scalar_objective < best_ev.scalar_objective - 1e-9
            ):
                best_x, best_ev = cand_x, cand_ev

    active = [
        ActiveConstraintStatus(
            name=it.name,
            value=float(it.value),
            limit=float(it.limit),
            lambda_value=ipopt_rep.candidate.active_constraints[idx].lambda_value
            if idx < len(ipopt_rep.candidate.active_constraints)
            else 0.0,
            is_active=bool(-float(it.margin) < 1e-3),
        )
        for idx, it in enumerate(best_ev.constraint_items)
    ]
    disc_cand = OptimizationCandidate(
        candidate_id="shim_discrete_01",
        variables={var_key(dv): float(best_x[i]) for i, dv in enumerate(evaluator.design_variables)},
        kpis=best_ev.kpis,
        objectives=best_ev.objectives_raw,
        feasible=best_ev.feasible,
        active_constraints=active,
        pareto_rank=1,
        synthetic_preview=False,
    )
    primal_viol = float(np.max(np.maximum(best_ev.g_values, 0.0))) if len(best_ev.g_values) > 0 else 0.0
    return Phase3RunSummary(
        candidates=[disc_cand, ipopt_rep.candidate],
        mode=cfg.mode,
        elapsed_s=time.perf_counter() - t0,
        message=f"Shim advisor completed (step={step * 1000:.2f} mm, feasible={best_ev.feasible})",
        undefined_packaging=best_ev.undefined_packaging,
        return_status=ipopt_rep.return_status,
        iterations=ipopt_rep.iterations,
        primal_violation=primal_viol,
    )

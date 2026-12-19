"""CasADi + IPOPT constrained multi-pose NLP backend using custom Callback + Jacobian."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from kinematics_core.optimizer.multi_pose import MultiPoseEvalResult, MultiPoseEvaluator, var_key
from kinematics_core.schemas.optimization import (
    ActiveConstraintStatus,
    OptimizationCandidate,
)


@dataclass
class IpoptSolveReport:
    candidate: OptimizationCandidate
    return_status: str
    iterations: int
    primal_violation: float
    elapsed_s: float
    eval_result: MultiPoseEvalResult
    undefined_packaging: List[str] = field(default_factory=list)


class _ObjJacobianCallback(ca.Callback):
    def __init__(self, name: str, evaluator: MultiPoseEvaluator, jac_cache: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]):
        super().__init__()
        self._ev = evaluator
        self._cache = jac_cache
        self.construct(name, {"enable_fd": False})

    def get_n_in(self) -> int:
        return 1

    def get_n_out(self) -> int:
        return 1

    def get_sparsity_in(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(self._ev.n_vars, 1)

    def get_sparsity_out(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(1, 1)

    def eval(self, arg) -> List[ca.DM]:
        u = np.asarray(arg[0].full(), dtype=np.float64).reshape(-1)
        x = self._ev.lb + u * self._ev.var_scale
        res = self._ev.evaluate(x, use_cache=True)
        return [ca.DM([[res.scalar_objective]])]

    def has_jacobian(self) -> bool:
        return True

    def get_jacobian(self, name: str, inames, onames, opts):
        self._jac_ref = _ObjJacFunc(name, self._ev, self._cache)
        return self._jac_ref


class _ObjJacFunc(ca.Callback):
    def __init__(self, name: str, evaluator: MultiPoseEvaluator, jac_cache: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]):
        super().__init__()
        self._ev = evaluator
        self._cache = jac_cache
        self.construct(name, {"enable_fd": False})

    def get_n_in(self) -> int:
        return 2  # u, out_f

    def get_n_out(self) -> int:
        return 1  # df/du (1 x n)

    def get_sparsity_in(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(self._ev.n_vars if i == 0 else 1, 1)

    def get_sparsity_out(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(1, self._ev.n_vars)

    def eval(self, arg) -> List[ca.DM]:
        u = np.asarray(arg[0].full(), dtype=np.float64).reshape(-1)
        key = u.tobytes().hex()
        if key not in self._cache:
            x = self._ev.lb + u * self._ev.var_scale
            _, grad_f_x, jac_g_x = self._ev.evaluate_with_jacobian(x)
            self._cache.clear()
            self._cache[key] = (u.copy(), grad_f_x * self._ev.var_scale, jac_g_x * self._ev.var_scale)
        _, grad_f_u, _ = self._cache[key]
        return [ca.DM(grad_f_u.reshape(1, -1))]


class _ConJacobianCallback(ca.Callback):
    def __init__(self, name: str, evaluator: MultiPoseEvaluator, n_con: int, jac_cache: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]):
        super().__init__()
        self._ev = evaluator
        self._m = n_con
        self._cache = jac_cache
        self.construct(name, {"enable_fd": False})

    def get_n_in(self) -> int:
        return 1

    def get_n_out(self) -> int:
        return 1

    def get_sparsity_in(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(self._ev.n_vars, 1)

    def get_sparsity_out(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(self._m, 1)

    def eval(self, arg) -> List[ca.DM]:
        u = np.asarray(arg[0].full(), dtype=np.float64).reshape(-1)
        x = self._ev.lb + u * self._ev.var_scale
        res = self._ev.evaluate(x, use_cache=True)
        g = res.g_values
        if len(g) != self._m:
            g = np.pad(g[: self._m], (0, max(0, self._m - len(g))), constant_values=10.0)
        return [ca.DM(g.reshape(-1, 1))]

    def has_jacobian(self) -> bool:
        return True

    def get_jacobian(self, name: str, inames, onames, opts):
        self._jac_ref = _ConJacFunc(name, self._ev, self._m, self._cache)
        return self._jac_ref


class _ConJacFunc(ca.Callback):
    def __init__(self, name: str, evaluator: MultiPoseEvaluator, n_con: int, jac_cache: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]):
        super().__init__()
        self._ev = evaluator
        self._m = n_con
        self._cache = jac_cache
        self.construct(name, {"enable_fd": False})

    def get_n_in(self) -> int:
        return 2  # u, out_g

    def get_n_out(self) -> int:
        return 1  # dg/du (m x n)

    def get_sparsity_in(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(self._ev.n_vars if i == 0 else self._m, 1)

    def get_sparsity_out(self, i: int) -> ca.Sparsity:
        return ca.Sparsity.dense(self._m, self._ev.n_vars)

    def eval(self, arg) -> List[ca.DM]:
        u = np.asarray(arg[0].full(), dtype=np.float64).reshape(-1)
        key = u.tobytes().hex()
        if key not in self._cache:
            x = self._ev.lb + u * self._ev.var_scale
            _, grad_f_x, jac_g_x = self._ev.evaluate_with_jacobian(x)
            self._cache.clear()
            self._cache[key] = (u.copy(), grad_f_x * self._ev.var_scale, jac_g_x * self._ev.var_scale)
        _, _, jac_g_u = self._cache[key]
        if jac_g_u.shape[0] != self._m:
            out = np.zeros((self._m, self._ev.n_vars), dtype=np.float64)
            rows = min(self._m, jac_g_u.shape[0])
            out[:rows, :] = jac_g_u[:rows, :]
            return [ca.DM(out)]
        return [ca.DM(jac_g_u)]


def solve_nlp_ipopt(
    evaluator: MultiPoseEvaluator,
    x_init: Optional[NDArray[np.float64]] = None,
    max_iters: int = 60,
    tol: float = 1e-4,
    candidate_id: str = "ipopt_01",
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> IpoptSolveReport:
    """Solve the scaled multi-pose constrained NLP via CasADi + IPOPT."""
    t0 = time.perf_counter()
    x0 = np.asarray(x_init if x_init is not None else evaluator.x0, dtype=np.float64).copy()
    x0 = np.clip(x0, evaluator.lb, evaluator.ub)
    u0 = (x0 - evaluator.lb) / evaluator.var_scale

    base = evaluator.evaluate(x0, use_cache=True)
    m = len(base.g_values)
    n = evaluator.n_vars

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("cancelled")

    if progress_cb is not None:
        progress_cb(10.0, "Initializing CasADi/IPOPT NLP...")

    jac_cache: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = {}
    u_sym = ca.MX.sym("u", n)
    f_cb = _ObjJacobianCallback("ter_obj", evaluator, jac_cache)
    g_cb = _ConJacobianCallback("ter_con", evaluator, m, jac_cache)

    nlp: Dict[str, ca.MX] = {"x": u_sym, "f": f_cb(u_sym)}
    if m > 0:
        nlp["g"] = g_cb(u_sym)

    opts = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.max_iter": int(max(5, max_iters)),
        "ipopt.tol": float(tol),
        "ipopt.acceptable_tol": float(max(tol * 10.0, 1e-3)),
        "ipopt.acceptable_iter": 5,
        "ipopt.hessian_approximation": "limited-memory",
    }

    solver = ca.nlpsol("ter_ipopt_nlp", "ipopt", nlp, opts)
    call_kwargs: Dict[str, object] = {
        "x0": ca.DM(u0.reshape(-1, 1)),
        "lbx": ca.DM(np.zeros((n, 1))),
        "ubx": ca.DM(np.ones((n, 1))),
    }
    if m > 0:
        call_kwargs["lbg"] = ca.DM(np.full((m, 1), -1e12))
        call_kwargs["ubg"] = ca.DM(np.zeros((m, 1)))

    sol = solver(**call_kwargs)
    stats = solver.stats()
    return_status = str(stats.get("return_status", "Unknown"))
    iters = int(stats.get("iter_count", 0))

    u_opt = np.asarray(sol["x"].full(), dtype=np.float64).reshape(-1)
    u_opt = np.clip(u_opt, 0.0, 1.0)
    x_opt = evaluator.lb + u_opt * evaluator.var_scale
    lam_g = np.asarray(sol["lam_g"].full(), dtype=np.float64).reshape(-1) if m > 0 else np.zeros(0)

    ev_opt = evaluator.evaluate(x_opt, use_cache=False)
    primal_viol = float(np.max(np.maximum(ev_opt.g_values, 0.0))) if len(ev_opt.g_values) > 0 else 0.0

    active_list: List[ActiveConstraintStatus] = []
    for idx, item in enumerate(ev_opt.constraint_items):
        lam_val = float(lam_g[idx]) if idx < len(lam_g) else 0.0
        slack = -float(item.margin)
        is_act = bool(abs(lam_val) > 1e-4 or slack < 1e-3)
        active_list.append(
            ActiveConstraintStatus(
                name=item.name,
                value=float(item.value),
                limit=float(item.limit),
                lambda_value=lam_val,
                is_active=is_act,
            )
        )

    variables = {var_key(dv): float(x_opt[i]) for i, dv in enumerate(evaluator.design_variables)}
    cand = OptimizationCandidate(
        candidate_id=candidate_id,
        variables=variables,
        kpis=ev_opt.kpis,
        objectives=ev_opt.objectives_raw,
        feasible=ev_opt.feasible,
        active_constraints=active_list,
        pareto_rank=1,
        synthetic_preview=False,
    )

    elapsed = time.perf_counter() - t0
    if progress_cb is not None:
        progress_cb(100.0, f"IPOPT finished: {return_status} ({iters} iters, {elapsed:.2f}s)")

    return IpoptSolveReport(
        candidate=cand,
        return_status=return_status,
        iterations=iters,
        primal_violation=primal_viol,
        elapsed_s=elapsed,
        eval_result=ev_opt,
        undefined_packaging=ev_opt.undefined_packaging,
    )

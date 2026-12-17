"""Target / Constraint Inverse Kinematics & Geometry Solver (SLSQP + Feasibility Restoration + Iso-Curve)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, minimize

from kinematics_core.optimizer.constraints_eval import (
    DEFAULT_SCALES,
    evaluate_condition,
    parse_plane,
)
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.subsystems import VehicleSSOTBundle
from kinematics_core.schemas.targets import (
    ConditionEvaluationResult,
    ConditionSpec,
    FreeVariableSpec,
    ReferenceGeometry,
    TargetSolveRequest,
    TargetSolveResponse,
    Vec3,
)
from kinematics_core.solver.geometry import normalize


@dataclass
class _VarMapping:
    axle_attr: str
    hp_name: str
    axis_idx: Optional[int]  # 0/1/2 for Cartesian, None for manifold
    weight: float
    lower_mm: float
    upper_mm: float
    # Manifold support
    manifold_kind: Optional[str] = None
    manifold_origin: Optional[NDArray[np.float64]] = None
    manifold_basis: Optional[NDArray[np.float64]] = None  # (3, k) where k=1 (line) or 2 (plane)
    manifold_param_idx: int = 0


def _build_var_mappings(
    hp_schema: Hardpoints3DSchema,
    free_vars: List[FreeVariableSpec],
    refs: Dict[str, ReferenceGeometry],
) -> Tuple[List[_VarMapping], Dict[str, Tuple[str, str, NDArray[np.float64]]]]:
    mappings: List[_VarMapping] = []
    base_points: Dict[str, Tuple[str, str, NDArray[np.float64]]] = {}

    for fv in free_vars:
        axle_attr = "front_left" if fv.corner in ("FL", "FR", "front_axle") else "rear_left"
        axle_obj = getattr(hp_schema, axle_attr)
        hp_obj = getattr(axle_obj, fv.hardpoint, None)
        if hp_obj is None or not hp_obj.defined or hp_obj.coords_m is None:
            raise ValueError(f"Free variable '{fv.hardpoint}' on '{fv.corner}' is not defined.")
        key = f"{axle_attr}.{fv.hardpoint}"
        p0 = np.asarray(hp_obj.coords_m, dtype=np.float64)
        base_points[key] = (axle_attr, fv.hardpoint, p0)

        if fv.fixed_manifold == "plane" and fv.manifold_ref_id:
            ref = refs[fv.manifold_ref_id]
            p_pl, n_hat = parse_plane(ref.definition)
            # Project p0 onto plane as local origin
            p_proj = p0 - float(np.dot(n_hat, p0 - p_pl)) * n_hat
            trial = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            t1 = normalize(np.cross(n_hat, trial))
            t2 = normalize(np.cross(n_hat, t1))
            basis = np.column_stack([t1, t2])
            for k_idx in range(2):
                mappings.append(
                    _VarMapping(
                        axle_attr=axle_attr,
                        hp_name=fv.hardpoint,
                        axis_idx=None,
                        weight=fv.step_weight,
                        lower_mm=-100.0,
                        upper_mm=100.0,
                        manifold_kind="plane",
                        manifold_origin=p_proj,
                        manifold_basis=basis,
                        manifold_param_idx=k_idx,
                    )
                )
        elif fv.fixed_manifold == "line" and fv.manifold_ref_id:
            ref = refs[fv.manifold_ref_id]
            o = np.asarray(ref.definition["origin"], dtype=np.float64)
            d = normalize(np.asarray(ref.definition["direction"], dtype=np.float64))
            p_proj = o + float(np.dot(p0 - o, d)) * d
            mappings.append(
                _VarMapping(
                    axle_attr=axle_attr,
                    hp_name=fv.hardpoint,
                    axis_idx=None,
                    weight=fv.step_weight,
                    lower_mm=-100.0,
                    upper_mm=100.0,
                    manifold_kind="line",
                    manifold_origin=p_proj,
                    manifold_basis=d.reshape(3, 1),
                    manifold_param_idx=0,
                )
            )
        else:
            axis_map = {"x": 0, "y": 1, "z": 2}
            for ax in fv.axes:
                b_lo, b_hi = fv.bounds_mm.get(ax, (-50.0, 50.0))
                mappings.append(
                    _VarMapping(
                        axle_attr=axle_attr,
                        hp_name=fv.hardpoint,
                        axis_idx=axis_map[ax],
                        weight=fv.step_weight,
                        lower_mm=float(b_lo),
                        upper_mm=float(b_hi),
                    )
                )
    return mappings, base_points


def _apply_x_to_bundle(
    base_bundle: VehicleSSOTBundle,
    mappings: List[_VarMapping],
    base_points: Dict[str, Tuple[str, str, NDArray[np.float64]]],
    x_mm: NDArray[np.float64],
) -> VehicleSSOTBundle:
    b = base_bundle.model_copy(deep=True)
    coords_by_key: Dict[str, NDArray[np.float64]] = {
        k: v[2].copy() for k, v in base_points.items()
    }
    # Handle manifolds first
    manifold_acc: Dict[str, Tuple[NDArray[np.float64], NDArray[np.float64], List[float]]] = {}
    for idx, m in enumerate(mappings):
        key = f"{m.axle_attr}.{m.hp_name}"
        if m.manifold_kind is not None and m.manifold_origin is not None and m.manifold_basis is not None:
            if key not in manifold_acc:
                k_dim = m.manifold_basis.shape[1]
                manifold_acc[key] = (m.manifold_origin, m.manifold_basis, [0.0] * k_dim)
            manifold_acc[key][2][m.manifold_param_idx] = float(x_mm[idx]) * 1e-3
        elif m.axis_idx is not None:
            coords_by_key[key][m.axis_idx] += float(x_mm[idx]) * 1e-3

    for key, (orig, basis, params) in manifold_acc.items():
        coords_by_key[key] = orig + basis @ np.asarray(params, dtype=np.float64)

    for key, (axle_attr, hp_name, _) in base_points.items():
        axle_obj = getattr(b.hardpoints_3d, axle_attr)
        hp_obj = getattr(axle_obj, hp_name)
        c = coords_by_key[key]
        hp_obj.coords_m = (float(c[0]), float(c[1]), float(c[2]))

    return b


def _cond_scale(cond: ConditionSpec) -> float:
    return cond.scale if cond.scale is not None else DEFAULT_SCALES.get(cond.metric, 1.0)


def _condition_violation(actual: float, cond: ConditionSpec) -> Tuple[float, float, bool]:
    """Return (signed_residual, normalized_violation >= 0, passed)."""
    sc = _cond_scale(cond)
    tol = 1e-5
    if cond.operator == "==":
        tgt = float(cond.target)  # type: ignore[arg-type]
        res = actual - tgt
        return res, abs(res) / sc, (abs(res) / sc) < 1e-4
    if cond.operator == "<=":
        tgt = float(cond.target)  # type: ignore[arg-type]
        res = actual - tgt
        viol = max(0.0, res) / sc
        return res, viol, res <= tol * sc
    if cond.operator == ">=":
        tgt = float(cond.target)  # type: ignore[arg-type]
        res = tgt - actual
        viol = max(0.0, res) / sc
        return actual - tgt, viol, actual >= tgt - tol * sc
    # between
    lo, hi = cond.target  # type: ignore[misc]
    if actual < lo:
        return actual - lo, (lo - actual) / sc, False
    if actual > hi:
        return actual - hi, (actual - hi) / sc, False
    return 0.0, 0.0, True


def solve_targets(
    bundle: VehicleSSOTBundle,
    request: TargetSolveRequest,
) -> TargetSolveResponse:
    """Solve inverse hardpoint search for physical KPIs, Plucker loads, and geometry constraints."""
    t_start = time.perf_counter()
    base_bundle = bundle.model_copy(deep=True)
    if request.hardpoints_override is not None:
        base_bundle.hardpoints_3d = request.hardpoints_override

    refs: Dict[str, ReferenceGeometry] = {r.id: r for r in request.reference_geometries}
    mappings, base_points = _build_var_mappings(
        base_bundle.hardpoints_3d, request.free_variables, refs
    )
    n_vars = len(mappings)
    if n_vars == 0:
        raise ValueError("At least one free variable must be specified.")

    bounds = [(m.lower_mm, m.upper_mm) for m in mappings]
    weights = np.array([m.weight for m in mappings], dtype=np.float64)

    hard_eqs = [c for c in request.conditions if c.hard and c.operator == "=="]
    hard_ineqs = [c for c in request.conditions if c.hard and c.operator != "=="]
    soft_conds = [c for c in request.conditions if not c.hard]

    # Build SciPy constraint functions (cached evaluation per x)
    eval_cache: Dict[bytes, Tuple[Dict[str, float], float]] = {}

    def _eval_all(x: NDArray[np.float64]) -> Tuple[Dict[str, float], float]:
        k = x.tobytes()
        if k in eval_cache:
            return eval_cache[k]
        b_curr = _apply_x_to_bundle(base_bundle, mappings, base_points, x)
        vals: Dict[str, float] = {}
        min_sig = 1.0
        for cond in request.conditions:
            v, sig = evaluate_condition(b_curr, cond, refs)
            vals[cond.id] = v
            min_sig = min(min_sig, sig)
        if len(eval_cache) > 512:
            eval_cache.clear()
        eval_cache[k] = (vals, min_sig)
        return vals, min_sig

    def _obj_min_pert(x: NDArray[np.float64]) -> float:
        val = 0.5 * float(np.sum((weights * x) ** 2))
        if soft_conds:
            vals, _ = _eval_all(x)
            for sc_cond in soft_conds:
                _, viol, _ = _condition_violation(vals[sc_cond.id], sc_cond)
                val += 100.0 * sc_cond.weight * (viol ** 2)
        return val

    scipy_cons: List[Dict[str, Any]] = []
    for c in hard_eqs:
        sc = _cond_scale(c)
        tgt = float(c.target)  # type: ignore[arg-type]
        scipy_cons.append({
            "type": "eq",
            "fun": (lambda x, cid=c.id, t=tgt, s=sc: (_eval_all(x)[0][cid] - t) / s),
        })
    for c in hard_ineqs:
        sc = _cond_scale(c)
        if c.operator == "<=":
            tgt = float(c.target)  # type: ignore[arg-type]
            scipy_cons.append({
                "type": "ineq",
                "fun": (lambda x, cid=c.id, t=tgt, s=sc: (t - _eval_all(x)[0][cid]) / s),
            })
        elif c.operator == ">=":
            tgt = float(c.target)  # type: ignore[arg-type]
            scipy_cons.append({
                "type": "ineq",
                "fun": (lambda x, cid=c.id, t=tgt, s=sc: (_eval_all(x)[0][cid] - t) / s),
            })
        elif c.operator == "between":
            lo, hi = c.target  # type: ignore[misc]
            scipy_cons.append({
                "type": "ineq",
                "fun": (lambda x, cid=c.id, l=lo, s=sc: (_eval_all(x)[0][cid] - l) / s),
            })
            scipy_cons.append({
                "type": "ineq",
                "fun": (lambda x, cid=c.id, h=hi, s=sc: (h - _eval_all(x)[0][cid]) / s),
            })

    x_best = np.zeros(n_vars, dtype=np.float64)
    total_iters = 0
    backend_used = "scipy_slsqp"
    converged = False
    feasible = False

    if request.mode == "best_compromise_lsq":
        backend_used = "scipy_least_squares_trf"
        def _res_fn(x: NDArray[np.float64]) -> NDArray[np.float64]:
            vals, _ = _eval_all(x)
            r = []
            for c in request.conditions:
                _, viol, _ = _condition_violation(vals[c.id], c)
                r.append(math.sqrt(max(c.weight, 1e-3)) * viol)
            for idx_x in range(n_vars):
                r.append(1e-3 * weights[idx_x] * x[idx_x])
            return np.asarray(r, dtype=np.float64)

        lsq = least_squares(
            _res_fn,
            np.zeros(n_vars, dtype=np.float64),
            bounds=([b[0] for b in bounds], [b[1] for b in bounds]),
            max_nfev=request.max_iters * (n_vars + 2),
        )
        x_best = lsq.x
        total_iters = int(lsq.nfev)
        converged = bool(lsq.success)
    elif request.mode == "min_perturbation":
        rng = np.random.default_rng(42)
        best_cost = float("inf")
        for s_idx in range(request.multi_start):
            x0 = (
                np.zeros(n_vars, dtype=np.float64)
                if s_idx == 0
                else rng.uniform(-5.0, 5.0, size=n_vars)
            )
            x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
            opt = minimize(
                _obj_min_pert,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=scipy_cons,
                options={"maxiter": request.max_iters, "ftol": request.tol},
            )
            total_iters += int(opt.nit)
            vals_cand, _ = _eval_all(opt.x)
            all_hard_ok = all(
                _condition_violation(vals_cand[c.id], c)[2]
                for c in request.conditions if c.hard
            )
            if all_hard_ok and float(opt.fun) < best_cost:
                best_cost = float(opt.fun)
                x_best = opt.x.copy()
                converged = True
                feasible = True
                break
            if s_idx == 0:
                x_best = opt.x.copy()
                converged = bool(opt.success)

    # Check feasibility & run Phase-2 Feasibility Restoration if needed
    vals_final, min_sig = _eval_all(x_best)
    hard_viols = [
        _condition_violation(vals_final[c.id], c)[1]
        for c in request.conditions if c.hard
    ]
    feasible = all(
        _condition_violation(vals_final[c.id], c)[2]
        for c in request.conditions if c.hard
    ) and (min_sig > 1e-6)

    if not feasible and request.mode != "best_compromise_lsq":
        backend_used = "scipy_slsqp_feasibility_restoration"
        # Minimize sum of squared normalized hard violations + tiny regularization
        def _restoration_obj(x: NDArray[np.float64]) -> float:
            vals_r, _ = _eval_all(x)
            loss = 1e-4 * float(np.sum((weights * x) ** 2))
            for c in request.conditions:
                _, viol, _ = _condition_violation(vals_r[c.id], c)
                w_c = c.weight if c.hard else 0.1 * c.weight
                loss += w_c * (viol ** 2)
            return loss

        opt_r = minimize(
            _restoration_obj,
            x_best,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": request.max_iters, "ftol": request.tol},
        )
        total_iters += int(opt_r.nit)
        x_best = opt_r.x.copy()
        vals_final, min_sig = _eval_all(x_best)
        feasible = all(
            _condition_violation(vals_final[c.id], c)[2]
            for c in request.conditions if c.hard
        ) and (min_sig > 1e-6)

    # Build final bundles & condition results
    solved_bundle = _apply_x_to_bundle(base_bundle, mappings, base_points, x_best)
    cond_results: List[ConditionEvaluationResult] = []
    conflicts: List[str] = []
    for c in request.conditions:
        act = vals_final[c.id]
        res, norm_res, passed = _condition_violation(act, c)
        slack = 0.0 if passed else norm_res * _cond_scale(c)
        cond_results.append(
            ConditionEvaluationResult(
                id=c.id,
                metric=c.metric,
                operator=c.operator,
                actual=act,
                target=c.target,
                residual=res,
                normalized_residual=norm_res,
                slack=slack,
                lagrange_multiplier=0.0,
                active=(not passed or abs(norm_res) < 1e-3),
                passed=passed,
            )
        )
        if not passed and c.hard:
            conflicts.append(
                f"Condition '{c.id}' ({c.metric} {c.operator} {c.target}) infeasible: "
                f"actual={act:.5g}, slack={slack:.4g}"
            )

    # Rank status via equality Jacobian at solution
    n_eq = len(hard_eqs)
    dof_surplus = n_vars - n_eq
    rank_status: str
    J_eq = np.zeros((n_eq, n_vars), dtype=np.float64)
    if n_eq > 0:
        h_fd = 1e-4  # mm
        for j in range(n_vars):
            xp = x_best.copy(); xm = x_best.copy()
            xp[j] += h_fd; xm[j] -= h_fd
            vp, _ = _eval_all(xp)
            vm, _ = _eval_all(xm)
            for i_eq, c_eq in enumerate(hard_eqs):
                J_eq[i_eq, j] = (vp[c_eq.id] - vm[c_eq.id]) / (2.0 * h_fd * _cond_scale(c_eq))
        svals = np.linalg.svd(J_eq, compute_uv=False)
        if len(svals) > 0 and float(svals[-1]) < 1e-6:
            rank_status = "rank_deficient"
        elif dof_surplus > 0:
            rank_status = "underdetermined"
        elif dof_surplus == 0:
            rank_status = "square"
        else:
            rank_status = "overdetermined"
    else:
        rank_status = "underdetermined" if n_vars > 0 else "square"

    # Optional Iso-Curve tracing via nullspace predictor-corrector
    iso_pts: List[Dict[str, Vec3]] = []
    if request.trace_iso_curve and feasible and n_eq > 0 and dof_surplus >= 1:
        _, _, vt = np.linalg.svd(J_eq, full_matrices=True)
        null_vec = vt[-1, :]  # unit vector in ker(J_eq)
        step_mm = 2.0
        half_n = request.iso_curve_points // 2
        collected: List[Tuple[int, NDArray[np.float64]]] = [(0, x_best.copy())]

        for direction in (1, -1):
            x_curr = x_best.copy()
            for step_idx in range(1, half_n + 1):
                x_pred = x_curr + direction * step_mm * null_vec
                if any(x_pred[k] < bounds[k][0] or x_pred[k] > bounds[k][1] for k in range(n_vars)):
                    break
                # Corrector onto equality constraints
                opt_iso = minimize(
                    lambda x, xp=x_pred: 0.5 * float(np.sum((x - xp) ** 2)),
                    x_pred,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=[c for c in scipy_cons if c["type"] == "eq"],
                    options={"maxiter": 40, "ftol": 1e-8},
                )
                vals_iso, _ = _eval_all(opt_iso.x)
                if all(_condition_violation(vals_iso[c.id], c)[2] for c in hard_eqs):
                    x_curr = opt_iso.x.copy()
                    collected.append((direction * step_idx, x_curr))
                else:
                    break

        collected.sort(key=lambda item: item[0])
        for _, x_pt in collected:
            b_pt = _apply_x_to_bundle(base_bundle, mappings, base_points, x_pt)
            pt_dict: Dict[str, Vec3] = {}
            for key, (axle_attr, hp_name, _) in base_points.items():
                c_m = getattr(getattr(b_pt.hardpoints_3d, axle_attr), hp_name).coords_m
                pt_dict[key] = (float(c_m[0]), float(c_m[1]), float(c_m[2]))
            iso_pts.append(pt_dict)

    # Extract original, solved, and deltas in mm
    orig_map: Dict[str, Vec3] = {}
    solved_map: Dict[str, Vec3] = {}
    deltas_map: Dict[str, Vec3] = {}
    for key, (axle_attr, hp_name, p0) in base_points.items():
        c_new = getattr(getattr(solved_bundle.hardpoints_3d, axle_attr), hp_name).coords_m
        orig_map[key] = (float(p0[0]), float(p0[1]), float(p0[2]))
        solved_map[key] = (float(c_new[0]), float(c_new[1]), float(c_new[2]))
        deltas_map[key] = (
            round((c_new[0] - p0[0]) * 1000.0, 4),
            round((c_new[1] - p0[1]) * 1000.0, 4),
            round((c_new[2] - p0[2]) * 1000.0, 4),
        )

    dt_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    return TargetSolveResponse(
        vehicle_id=bundle.manifest.vehicle_id,
        converged=converged,
        feasible=feasible,
        dof_free=n_vars,
        num_equalities=n_eq,
        dof_surplus=dof_surplus,
        rank_status=rank_status,  # type: ignore[arg-type]
        solve_time_ms=dt_ms,
        iterations=total_iters,
        solver_backend=backend_used,
        min_upright_sigma_min=min_sig,
        original_hardpoints_m=orig_map,
        solved_hardpoints_m=solved_map,
        deltas_mm=deltas_map,
        condition_results=cond_results,
        conflict_diagnosis=conflicts,
        iso_curve_points=iso_pts,
        updated_kpis={
            "before": {c.id: evaluate_condition(base_bundle, c, refs)[0] for c in request.conditions},
            "after": {c.id: vals_final[c.id] for c in request.conditions},
        },
    )

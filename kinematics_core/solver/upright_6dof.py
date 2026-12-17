"""Exact 3D SE(3) 6-DOF Double-Wishbone + Pushrod/Rocker Solver with Analytical Jacobian & IFT."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from kinematics_core.frames.conventions import CornerOrder
from kinematics_core.schemas.hardpoints import AxleHardpoints3D, Hardpoints3DSchema
from kinematics_core.solver.geometry import (
    normalize,
    rot_point_axis,
    skew,
    so3_exp,
    solve_circle_sphere,
)


@dataclass
class CornerModel3D:
    """Extracted 3D corner hardpoints and reference link lengths in ISO 8855 (m)."""

    corner: CornerOrder
    is_front: bool
    is_right: bool
    pushrod_attachment: str
    actuation_topology: str

    # Static hardpoints (m)
    lca_front: NDArray[np.float64]
    lca_rear: NDArray[np.float64]
    lbj_0: NDArray[np.float64]
    uca_front: NDArray[np.float64]
    uca_rear: NDArray[np.float64]
    ubj_0: NDArray[np.float64]
    tie_inner: NDArray[np.float64]
    tie_outer_0: NDArray[np.float64]
    wheel_center_0: NDArray[np.float64]
    contact_patch_0: NDArray[np.float64]

    # Actuation points (optional if not defined)
    pr_wb_0: Optional[NDArray[np.float64]] = None
    pr_rck_0: Optional[NDArray[np.float64]] = None
    rck_piv: Optional[NDArray[np.float64]] = None
    rck_axi: Optional[NDArray[np.float64]] = None
    dm_rck_0: Optional[NDArray[np.float64]] = None
    dm_chas: Optional[NDArray[np.float64]] = None
    arb_rck_0: Optional[NDArray[np.float64]] = None
    arb_tip_0: Optional[NDArray[np.float64]] = None
    arb_piv: Optional[NDArray[np.float64]] = None
    heave_rck_0: Optional[NDArray[np.float64]] = None
    heave_chas: Optional[NDArray[np.float64]] = None
    roll_rck_0: Optional[NDArray[np.float64]] = None
    roll_chas: Optional[NDArray[np.float64]] = None
    nominal_wheel_radius_m: float = 0.2032
    static_spin_outward_0: NDArray[np.float64] = field(
        default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )

    # Link lengths
    len_lca_f: float = field(init=False)
    len_lca_r: float = field(init=False)
    len_uca_f: float = field(init=False)
    len_uca_r: float = field(init=False)
    len_tie: float = field(init=False)
    len_pr: Optional[float] = field(init=False, default=None)
    len_dm_0: Optional[float] = field(init=False, default=None)
    len_arb_link: Optional[float] = field(init=False, default=None)
    len_heave_0: Optional[float] = field(init=False, default=None)
    len_roll_0: Optional[float] = field(init=False, default=None)

    # Upright local coordinates relative to reference p_u0 = wheel_center_0
    p_u0: NDArray[np.float64] = field(init=False)
    lbj_loc: NDArray[np.float64] = field(init=False)
    ubj_loc: NDArray[np.float64] = field(init=False)
    tie_loc: NDArray[np.float64] = field(init=False)
    wc_loc: NDArray[np.float64] = field(init=False)
    cp_loc: NDArray[np.float64] = field(init=False)
    pr_wb_upright_loc: Optional[NDArray[np.float64]] = field(init=False, default=None)
    u_rck: Optional[NDArray[np.float64]] = field(init=False, default=None)
    u_lca: NDArray[np.float64] = field(init=False)
    u_uca: NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.len_lca_f = float(np.linalg.norm(self.lbj_0 - self.lca_front))
        self.len_lca_r = float(np.linalg.norm(self.lbj_0 - self.lca_rear))
        self.len_uca_f = float(np.linalg.norm(self.ubj_0 - self.uca_front))
        self.len_uca_r = float(np.linalg.norm(self.ubj_0 - self.uca_rear))
        self.len_tie = float(np.linalg.norm(self.tie_outer_0 - self.tie_inner))

        self.p_u0 = self.wheel_center_0.copy()
        self.lbj_loc = self.lbj_0 - self.p_u0
        self.ubj_loc = self.ubj_0 - self.p_u0
        self.tie_loc = self.tie_outer_0 - self.p_u0
        self.wc_loc = np.zeros(3, dtype=np.float64)
        self.cp_loc = self.contact_patch_0 - self.p_u0
        self.u_lca = normalize(self.lca_rear - self.lca_front)
        self.u_uca = normalize(self.uca_rear - self.uca_front)

        if self.pr_wb_0 is not None and self.pr_rck_0 is not None:
            self.len_pr = float(np.linalg.norm(self.pr_wb_0 - self.pr_rck_0))
            self.pr_wb_upright_loc = self.pr_wb_0 - self.p_u0
        if self.rck_piv is not None and self.rck_axi is not None:
            self.u_rck = normalize(self.rck_axi - self.rck_piv)
        if self.dm_rck_0 is not None and self.dm_chas is not None:
            self.len_dm_0 = float(np.linalg.norm(self.dm_rck_0 - self.dm_chas))
        if self.arb_rck_0 is not None and self.arb_tip_0 is not None:
            self.len_arb_link = float(np.linalg.norm(self.arb_rck_0 - self.arb_tip_0))
        if self.heave_rck_0 is not None and self.heave_chas is not None:
            self.len_heave_0 = float(np.linalg.norm(self.heave_rck_0 - self.heave_chas))
        if self.roll_rck_0 is not None and self.roll_chas is not None:
            self.len_roll_0 = float(np.linalg.norm(self.roll_rck_0 - self.roll_chas))


def build_corner_model(
    hp_schema: Hardpoints3DSchema,
    corner: CornerOrder,
) -> CornerModel3D:
    """Build CornerModel3D from Hardpoints3DSchema, applying mirror_y for right side."""
    is_front = corner in (CornerOrder.FL, CornerOrder.FR)
    is_right = corner in (CornerOrder.FR, CornerOrder.RR)
    axle: AxleHardpoints3D = hp_schema.front_left if is_front else hp_schema.rear_left

    if not axle.defined:
        raise ValueError(
            f"Hardpoints for {'front' if is_front else 'rear'} axle are not defined (defined=False)."
        )

    def _pt(name: str, required: bool = True) -> Optional[NDArray[np.float64]]:
        hp = getattr(axle, name, None)
        if hp is None or not hp.defined or hp.coords_m is None:
            if required:
                raise ValueError(f"Missing required hardpoint '{name}' on {corner.value}")
            return None
        if is_right and name in axle.right_overrides_m:
            c = axle.right_overrides_m[name]
            return np.array([float(c[0]), float(c[1]), float(c[2])], dtype=np.float64)
        c = hp.coords_m
        y_sgn = -1.0 if is_right else 1.0
        return np.array([float(c[0]), y_sgn * float(c[1]), float(c[2])], dtype=np.float64)

    return CornerModel3D(
        corner=corner,
        is_front=is_front,
        is_right=is_right,
        pushrod_attachment=axle.pushrod_attachment or "upright",
        actuation_topology=axle.actuation_topology.value,
        lca_front=_pt("lca_front"),
        lca_rear=_pt("lca_rear"),
        lbj_0=_pt("lbj"),
        uca_front=_pt("uca_front"),
        uca_rear=_pt("uca_rear"),
        ubj_0=_pt("ubj"),
        tie_inner=_pt("tie_inner"),
        tie_outer_0=_pt("tie_outer"),
        wheel_center_0=_pt("wheel_center"),
        contact_patch_0=_pt("contact_patch"),
        pr_wb_0=_pt("pushrod_wishbone", required=False),
        pr_rck_0=_pt("pushrod_rocker", required=False),
        rck_piv=_pt("rocker_pivot", required=False),
        rck_axi=_pt("rocker_axis_p1", required=False),
        dm_rck_0=_pt("damper_rocker", required=False),
        dm_chas=_pt("damper_chassis", required=False),
        arb_rck_0=_pt("arb_link_rocker", required=False),
        arb_tip_0=_pt("arb_arm_tip", required=False),
        arb_piv=_pt("arb_chassis_piv", required=False),
        heave_rck_0=_pt("heave_rocker_pnt", required=False),
        heave_chas=_pt("heave_chassis_pnt", required=False),
        roll_rck_0=_pt("roll_rocker_pnt", required=False),
        roll_chas=_pt("roll_chassis_pnt", required=False),
        nominal_wheel_radius_m=float(hp_schema.nominal_wheel_radius_m),
        static_spin_outward_0=np.array([0.0, -1.0 if is_right else 1.0, 0.0], dtype=np.float64),
    )


@dataclass
class UprightSolveState:
    """Converged 6-DOF upright pose + exact Jacobian + actuation outputs."""

    p_u: NDArray[np.float64]
    R_u: NDArray[np.float64]
    lbj: NDArray[np.float64]
    ubj: NDArray[np.float64]
    tie_outer: NDArray[np.float64]
    tie_inner_shifted: NDArray[np.float64]
    wheel_center: NDArray[np.float64]
    contact_patch: NDArray[np.float64]
    jacobian: NDArray[np.float64]
    residual_inf_m: float
    sigma_min: float
    kappa_j: float
    converged: bool
    iterations: int
    reason: Optional[str] = None

    # Actuation outputs
    pr_wb: Optional[NDArray[np.float64]] = None
    pr_rck: Optional[NDArray[np.float64]] = None
    rocker_angle_rad: Optional[float] = None
    spring_length_m: Optional[float] = None
    spring_stroke_m: Optional[float] = None
    heave_stroke_m: Optional[float] = None
    roll_stroke_m: Optional[float] = None
    dm_rck: Optional[NDArray[np.float64]] = None
    arb_rck: Optional[NDArray[np.float64]] = None
    heave_rck: Optional[NDArray[np.float64]] = None
    roll_rck: Optional[NDArray[np.float64]] = None


def _eval_constraints_and_jacobian(
    model: CornerModel3D,
    p_u: NDArray[np.float64],
    R_u: NDArray[np.float64],
    z_w: float,
    d_rack: float,
    z_target_mode: str = "contact_patch",
) -> Tuple[NDArray[np.float64], NDArray[np.float64], Dict[str, NDArray[np.float64]]]:
    """Evaluate exact 6 constraints g(xi; u) in meters and analytical 6x6 Jacobian J."""
    r_lbj = R_u @ model.lbj_loc
    r_ubj = R_u @ model.ubj_loc
    r_tie = R_u @ model.tie_loc
    r_cp = R_u @ model.cp_loc

    lbj = p_u + r_lbj
    ubj = p_u + r_ubj
    tie_outer = p_u + r_tie
    wc = p_u.copy()
    cp = p_u + r_cp
    tie_in = model.tie_inner + np.array([0.0, d_rack, 0.0], dtype=np.float64)

    pairs = [
        (lbj, model.lca_front, model.len_lca_f, r_lbj),
        (lbj, model.lca_rear, model.len_lca_r, r_lbj),
        (ubj, model.uca_front, model.len_uca_f, r_ubj),
        (ubj, model.uca_rear, model.len_uca_r, r_ubj),
        (tie_outer, tie_in, model.len_tie, r_tie),
    ]

    g = np.zeros(6, dtype=np.float64)
    J = np.zeros((6, 6), dtype=np.float64)

    for idx, (pt, anchor, L_ref, r_arm) in enumerate(pairs):
        diff = pt - anchor
        dist = float(np.linalg.norm(diff))
        n_hat = diff / max(dist, 1e-15)
        g[idx] = dist - L_ref
        J[idx, 0:3] = n_hat
        J[idx, 3:6] = -n_hat @ skew(r_arm)

    if z_target_mode == "wheel_center":
        g[5] = float(wc[2]) - (float(model.wheel_center_0[2]) + z_w)
        J[5, 2] = 1.0
    elif z_target_mode == "tire_bottom_plane":
        s_vec = normalize(R_u @ model.static_spin_outward_0)
        sz = float(s_vec[2])
        denom_s = math.sqrt(max(1.0 - sz * sz, 1e-12))
        r_w = model.nominal_wheel_radius_m
        z_bottom = float(wc[2]) - r_w * denom_s
        z_bottom_0 = float(model.wheel_center_0[2]) - r_w * math.sqrt(
            max(1.0 - float(model.static_spin_outward_0[2]) ** 2, 1e-12)
        )
        g[5] = z_bottom - (z_bottom_0 + z_w)
        J[5, 2] = 1.0
        # d(z_bottom)/d(theta) = r_w * (sz / denom_s) * [-sy, sx, 0]
        coeff = r_w * (sz / denom_s)
        J[5, 3:6] = np.array([-coeff * float(s_vec[1]), coeff * float(s_vec[0]), 0.0], dtype=np.float64)
        # Update contact_patch to true tire bottom point
        ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        r_down = normalize(-ez + sz * s_vec)
        cp = wc + r_w * r_down
    else:
        g[5] = float(cp[2]) - (float(model.contact_patch_0[2]) + z_w)
        J[5, 2] = 1.0
        J[5, 3:6] = -(np.array([0.0, 0.0, 1.0], dtype=np.float64) @ skew(r_cp))

    pts = {
        "lbj": lbj,
        "ubj": ubj,
        "tie_outer": tie_outer,
        "tie_inner_shifted": tie_in,
        "wheel_center": wc,
        "contact_patch": cp,
    }
    return g, J, pts


def solve_upright_6dof(
    model: CornerModel3D,
    z_w: float,
    d_rack: float = 0.0,
    *,
    p_init: Optional[NDArray[np.float64]] = None,
    R_init: Optional[NDArray[np.float64]] = None,
    theta_rck_ref: float = 0.0,
    z_target_mode: str = "contact_patch",
    tol_m: float = 1e-11,
    max_iter: int = 50,
) -> UprightSolveState:
    """Solve 6-DOF SE(3) upright closure via damped Newton-Raphson + pushrod/rocker closure."""
    p_u = p_init.copy() if p_init is not None else (model.p_u0 + np.array([0.0, 0.0, z_w]))
    R_u = R_init.copy() if R_init is not None else np.eye(3, dtype=np.float64)

    converged = False
    reason: Optional[str] = None
    iters = 0
    g = np.zeros(6, dtype=np.float64)
    J = np.eye(6, dtype=np.float64)
    pts: Dict[str, NDArray[np.float64]] = {}

    for it in range(1, max_iter + 1):
        iters = it
        g, J, pts = _eval_constraints_and_jacobian(
            model, p_u, R_u, z_w, d_rack, z_target_mode=z_target_mode
        )
        res_inf = float(np.max(np.abs(g)))
        if res_inf < tol_m:
            converged = True
            break

        try:
            delta_xi = np.linalg.solve(J, -g)
        except np.linalg.LinAlgError:
            reason = "Singular Jacobian during Newton-Raphson"
            break

        # Backtracking line search in SE(3)
        step = 1.0
        accepted = False
        for _ in range(12):
            p_cand = p_u + step * delta_xi[0:3]
            R_cand = so3_exp(step * delta_xi[3:6]) @ R_u
            g_cand, _, _ = _eval_constraints_and_jacobian(
                model, p_cand, R_cand, z_w, d_rack, z_target_mode=z_target_mode
            )
            if float(np.max(np.abs(g_cand))) < res_inf or step < 1e-3:
                p_u = p_cand
                R_u = R_cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            reason = "Line search failed to reduce residual"
            break

    g, J, pts = _eval_constraints_and_jacobian(
        model, p_u, R_u, z_w, d_rack, z_target_mode=z_target_mode
    )
    res_inf = float(np.max(np.abs(g)))
    if res_inf < tol_m:
        converged = True

    svals = np.linalg.svd(J, compute_uv=False)
    sigma_min = float(svals[-1])
    kappa_j = float(svals[0] / max(sigma_min, 1e-15))
    if not converged and reason is None:
        reason = f"Did not converge within {max_iter} iterations (residual={res_inf:.3e} m)"

    # Pushrod -> Rocker closure
    pr_wb: Optional[NDArray[np.float64]] = None
    pr_rck: Optional[NDArray[np.float64]] = None
    theta_rck: Optional[float] = None
    spring_len: Optional[float] = None
    spring_stroke: Optional[float] = None
    heave_stroke: Optional[float] = None
    roll_stroke: Optional[float] = None
    dm_rck_pt: Optional[NDArray[np.float64]] = None
    arb_rck_pt: Optional[NDArray[np.float64]] = None
    heave_rck_pt: Optional[NDArray[np.float64]] = None
    roll_rck_pt: Optional[NDArray[np.float64]] = None

    if converged and model.pr_wb_0 is not None and model.len_pr is not None:
        if model.pushrod_attachment == "lower_wishbone":
            # Compute rigid rotation of LCA around u_lca from lbj_0 to lbj
            v0 = model.lbj_0 - model.lca_front
            v0_perp = v0 - float(np.dot(v0, model.u_lca)) * model.u_lca
            v1 = pts["lbj"] - model.lca_front
            v1_perp = v1 - float(np.dot(v1, model.u_lca)) * model.u_lca
            ang_wb = math.atan2(
                float(np.dot(model.u_lca, np.cross(v0_perp, v1_perp))),
                float(np.dot(v0_perp, v1_perp)),
            )
            pr_wb = rot_point_axis(model.pr_wb_0, model.lca_front, model.u_lca, ang_wb)
        elif model.pushrod_attachment == "upper_wishbone":
            v0 = model.ubj_0 - model.uca_front
            v0_perp = v0 - float(np.dot(v0, model.u_uca)) * model.u_uca
            v1 = pts["ubj"] - model.uca_front
            v1_perp = v1 - float(np.dot(v1, model.u_uca)) * model.u_uca
            ang_wb = math.atan2(
                float(np.dot(model.u_uca, np.cross(v0_perp, v1_perp))),
                float(np.dot(v0_perp, v1_perp)),
            )
            pr_wb = rot_point_axis(model.pr_wb_0, model.uca_front, model.u_uca, ang_wb)
        else:
            pr_wb = p_u + R_u @ model.pr_wb_upright_loc  # type: ignore[operator]

        if model.pr_rck_0 is not None and model.rck_piv is not None and model.u_rck is not None:
            try:
                theta_rck, pr_rck, _ = solve_circle_sphere(
                    model.pr_rck_0,
                    model.rck_piv,
                    model.u_rck,
                    pr_wb,
                    model.len_pr,
                    theta_ref=theta_rck_ref,
                )
                if model.dm_rck_0 is not None and model.dm_chas is not None and model.len_dm_0 is not None:
                    dm_rck_pt = rot_point_axis(model.dm_rck_0, model.rck_piv, model.u_rck, theta_rck)
                    spring_len = float(np.linalg.norm(dm_rck_pt - model.dm_chas))
                    spring_stroke = model.len_dm_0 - spring_len
                if model.arb_rck_0 is not None:
                    arb_rck_pt = rot_point_axis(model.arb_rck_0, model.rck_piv, model.u_rck, theta_rck)
                if model.heave_rck_0 is not None and model.heave_chas is not None and model.len_heave_0 is not None:
                    heave_rck_pt = rot_point_axis(model.heave_rck_0, model.rck_piv, model.u_rck, theta_rck)
                    heave_stroke = model.len_heave_0 - float(np.linalg.norm(heave_rck_pt - model.heave_chas))
                if model.roll_rck_0 is not None and model.roll_chas is not None and model.len_roll_0 is not None:
                    roll_rck_pt = rot_point_axis(model.roll_rck_0, model.rck_piv, model.u_rck, theta_rck)
                    roll_stroke = model.len_roll_0 - float(np.linalg.norm(roll_rck_pt - model.roll_chas))
            except ValueError as exc:
                converged = False
                reason = str(exc)

    return UprightSolveState(
        p_u=p_u,
        R_u=R_u,
        lbj=pts["lbj"],
        ubj=pts["ubj"],
        tie_outer=pts["tie_outer"],
        tie_inner_shifted=pts["tie_inner_shifted"],
        wheel_center=pts["wheel_center"],
        contact_patch=pts["contact_patch"],
        jacobian=J,
        residual_inf_m=res_inf,
        sigma_min=sigma_min,
        kappa_j=kappa_j,
        converged=converged,
        iterations=iters,
        reason=reason,
        pr_wb=pr_wb,
        pr_rck=pr_rck,
        rocker_angle_rad=theta_rck,
        spring_length_m=spring_len,
        spring_stroke_m=spring_stroke,
        heave_stroke_m=heave_stroke,
        roll_stroke_m=roll_stroke,
        dm_rck=dm_rck_pt,
        arb_rck=arb_rck_pt,
        heave_rck=heave_rck_pt,
        roll_rck=roll_rck_pt,
    )


def compute_ift_pose_derivatives_u(
    model: CornerModel3D,
    state: UprightSolveState,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact Implicit Function Theorem derivatives d(xi*)/d(z_w) and d(xi*)/d(d_rack)."""
    dg_dzw = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    n_tie = normalize(state.tie_outer - state.tie_inner_shifted)
    dg_ddrack = np.array([0.0, 0.0, 0.0, 0.0, -float(n_tie[1]), 0.0], dtype=np.float64)
    rhs = np.column_stack([-dg_dzw, -dg_ddrack])
    sol = np.linalg.solve(state.jacobian, rhs)
    return sol[:, 0], sol[:, 1]


def compute_ift_pose_derivatives_hardpoint(
    model: CornerModel3D,
    state: UprightSolveState,
    hardpoint_name: str,
) -> NDArray[np.float64]:
    """Exact IFT derivative d(xi*)/d(p_k) (6x3) for a chassis hardpoint (including reference length)."""
    dg_dp = np.zeros((6, 3), dtype=np.float64)
    if hardpoint_name == "lca_front":
        dg_dp[0, :] = -normalize(state.lbj - model.lca_front) + normalize(model.lbj_0 - model.lca_front)
    elif hardpoint_name == "lca_rear":
        dg_dp[1, :] = -normalize(state.lbj - model.lca_rear) + normalize(model.lbj_0 - model.lca_rear)
    elif hardpoint_name == "uca_front":
        dg_dp[2, :] = -normalize(state.ubj - model.uca_front) + normalize(model.ubj_0 - model.uca_front)
    elif hardpoint_name == "uca_rear":
        dg_dp[3, :] = -normalize(state.ubj - model.uca_rear) + normalize(model.ubj_0 - model.uca_rear)
    elif hardpoint_name == "tie_inner":
        dg_dp[4, :] = -normalize(state.tie_outer - state.tie_inner_shifted) + normalize(model.tie_outer_0 - model.tie_inner)
    else:
        raise ValueError(f"Unsupported IFT hardpoint sensitivity target: '{hardpoint_name}'")
    return np.linalg.solve(state.jacobian, -dg_dp)

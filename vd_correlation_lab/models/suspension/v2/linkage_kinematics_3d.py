#!/usr/bin/env python3
"""
Pillar 1: Exact 3D Spatial Double-Wishbone + Pushrod + Rocker + Tie-Rod Kinematics
with C-infinity Smooth Surrogates for NumPy, CasADi SX/MX, and Zero-Heap C99.

Pure ASCII. Strict C-infinity smoothness in all surrogate evaluations.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi, sclip
from vd_correlation_lab.models.kinematics.ter26_double_wishbone_3d import Corner3D


def _eval_poly2d(coeffs: Tuple[float, ...], zw: Any, dr: Any) -> Any:
    """
    Evaluate 2D cubic/quadratic smooth polynomial in (zw, dr):
      p(z, d) = c0 + c1*z + c2*z^2 + c3*z^3
              + d*(c4 + c5*z + c6*z^2)
              + d^2*(c7 + c8*z)
              + c9*d^3
    10 coefficients, exact C-infinity for float, NumPy, and CasADi SX/MX.
    """
    z2 = zw * zw
    z3 = z2 * zw
    d2 = dr * dr
    d3 = d2 * dr
    return (
        coeffs[0]
        + coeffs[1] * zw
        + coeffs[2] * z2
        + coeffs[3] * z3
        + dr * (coeffs[4] + coeffs[5] * zw + coeffs[6] * z2)
        + d2 * (coeffs[7] + coeffs[8] * zw)
        + coeffs[9] * d3
    )


def _design_matrix_2d(zw: np.ndarray, dr: np.ndarray) -> np.ndarray:
    """Vandermonde design matrix matching _eval_poly2d (N, 10)."""
    z = np.asarray(zw, dtype=np.float64)
    d = np.asarray(dr, dtype=np.float64)
    return np.column_stack([
        np.ones_like(z),
        z,
        z * z,
        z * z * z,
        d,
        d * z,
        d * z * z,
        d * d,
        d * d * z,
        d * d * d,
    ])


def _fit_poly2d(zw: np.ndarray, dr: np.ndarray, y: np.ndarray) -> Tuple[float, ...]:
    """Least-squares fit of 10-term smooth polynomial."""
    A = _design_matrix_2d(zw, dr)
    c, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64), rcond=None)
    return tuple(float(v) for v in c)


def _eval_poly1d(coeffs: Tuple[float, ...], x: Any) -> Any:
    """Evaluate 1D degree-4 polynomial c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4."""
    x2 = x * x
    return coeffs[0] + coeffs[1] * x + coeffs[2] * x2 + coeffs[3] * x2 * x + coeffs[4] * x2 * x2


def _fit_poly1d(x: np.ndarray, y: np.ndarray) -> Tuple[float, ...]:
    x = np.asarray(x, dtype=np.float64)
    A = np.column_stack([np.ones_like(x), x, x ** 2, x ** 3, x ** 4])
    c, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64), rcond=None)
    return tuple(float(v) for v in c)


def _build_corner3d_from_cfg(
    hp: Dict[str, Any],
    geom: Dict[str, Any],
    is_front: bool,
    is_right: bool,
) -> Corner3D:
    """Construct exact Corner3D solver from axle-local hardpoints in meters."""
    y_sgn = -1.0 if is_right else 1.0

    def _p(key: str) -> np.ndarray:
        v = hp[key]
        return np.array([float(v[0]), y_sgn * float(v[1]), float(v[2])], dtype=np.float64)

    half_track = 0.5 * float(geom["track_front_m"] if is_front else geom["track_rear_m"])
    static_camber = math.radians(float(geom["static_camber_front_deg"] if is_front else geom["static_camber_rear_deg"]))
    static_toe = math.radians(float(geom["static_toe_front_deg"] if is_front else geom["static_toe_rear_deg"]))

    return Corner3D(
        name=f"{'F' if is_front else 'R'}{'R' if is_right else 'L'}",
        is_front=is_front,
        is_right=is_right,
        pushrod_on_lower=bool(hp.get("pushrod_on_lower", False)),
        half_track_m=half_track,
        wheel_radius_m=float(geom["wheel_radius_m"]),
        static_camber_rad=static_camber,
        static_toe_rad=static_toe,
        wheelbase_m=float(geom["wheelbase_m"]),
        h_cg_m=float(geom["h_cg_m"]),
        brake_bias_front=0.65,
        drive_bias_front=0.45,
        lca_front=_p("lca_front"),
        lca_rear=_p("lca_rear"),
        uca_front=_p("uca_front"),
        uca_rear=_p("uca_rear"),
        lbj=_p("lbj"),
        ubj=_p("ubj"),
        tie_inner=_p("tie_inner"),
        tie_outer=_p("tie_outer"),
        pr_wb=_p("pushrod_wishbone"),
        dm_chas=_p("damper_chassis"),
        rck_axi=_p("rocker_axis_p1"),
        rck_piv=_p("rocker_pivot"),
        pr_rck=_p("pushrod_rocker"),
        dm_rck=_p("damper_rocker"),
        arb_rck=_p("arb_link_rocker"),
        arb_tip=_p("arb_arm_tip"),
        arb_piv=_p("arb_chassis_piv"),
    )


@dataclass
class AxleKinematicsSurrogate:
    """C-infinity fitted polynomial surrogate for one axle (front or rear)."""

    is_front: bool
    camber_poly: Tuple[float, ...]     # (zw, d_rack) -> vehicle camber rad (<0 top inward)
    steer_poly: Tuple[float, ...]      # (zw, d_rack) -> ISO steer rad (+ left) for left corner
    damper_disp_poly: Tuple[float, ...] # zw -> damper shaft disp (m)
    mr_damper_poly: Tuple[float, ...]  # zw -> nonlinear MR_damper = d(x_damp)/d(zw)
    mr_heave_poly: Tuple[float, ...]   # zw -> effective MR_heave(zw)
    mr_roll_poly: Tuple[float, ...]    # zw -> effective MR_roll(zw)
    rc_z_poly: Tuple[float, ...]       # zw -> roll center height z_rc(zw) (m)
    anti_geom_poly: Tuple[float, ...]  # zw -> anti-dive (front) or anti-squat (rear) ratio
    caster_poly: Tuple[float, ...]     # (zw, d_rack) -> caster angle (rad)
    scrub_poly: Tuple[float, ...]      # (zw, d_rack) -> scrub radius (m)
    trail_poly: Tuple[float, ...]      # (zw, d_rack) -> mechanical trail (m)
    d_rack_per_steer_cmd: float        # linearized rack travel [m] per wheel steer command [rad]
    mr_0: float
    anti_geom_0: float
    rc_z_0: float
    pot_gain: float                    # pushrod potentiometer m per m wheel travel
    max_closure_err_m: float
    fit_rmse_camber_deg: float
    fit_rmse_steer_deg: float
    fit_rmse_mr: float


class LinkageKinematics3D:
    """
    Exact 3D Double-Wishbone + Pushrod + Rocker + Tie-Rod Spatial Kinematics Engine.

    Generates smooth C-infinity polynomial surrogates from CAD 3D loop closures for
    left corners (and mirrors symmetrically for right corners) supporting:
      - Camber & steer/toe curves vs wheel travel z_w and steering rack d_rack
      - Caster, scrub radius, mechanical trail variations
      - Nonlinear motion ratios MR_heave(z_w), MR_roll(z_w), MR_damper(z_w)
      - Roll-center height migration z_rc_f(z_heave, phi), z_rc_r(z_heave, phi)
      - Anti-dive (56.9% TeR27) and anti-squat (41.2% TeR27) preservation at design height
      - Decoupled heave/roll architecture with 2.1x heave/roll ratio on TeR27
      - Pushrod potentiometer displacement x_pot(z_w)
    """

    def __init__(self, config_dict: Dict[str, Any]) -> None:
        self.cfg = config_dict
        self.geom = config_dict["geometry"]
        self.springs = config_dict["springs_and_decoupling"]
        self.hp = config_dict["hardpoints_axle_local_m"]

        self.wheelbase_m = float(self.geom["wheelbase_m"])
        self.track_front_m = float(self.geom["track_front_m"])
        self.track_rear_m = float(self.geom["track_rear_m"])
        self.wheel_radius_m = float(self.geom["wheel_radius_m"])
        self.h_cg_m = float(self.geom["h_cg_m"])
        self.decoupled_heave_roll_ratio = float(self.springs.get("decoupled_heave_roll_ratio", 2.1))
        self.anti_dive_0 = float(self.geom["anti_dive_ratio_front"])
        self.anti_squat_0 = float(self.geom["anti_squat_ratio_rear"])
        self.rc_z_f_0 = float(self.geom["roll_center_height_front_m"])
        self.rc_z_r_0 = float(self.geom["roll_center_height_rear_m"])

        # Exact 3D left-corner solvers
        self.corner_fl = _build_corner3d_from_cfg(self.hp["front_left"], self.geom, is_front=True, is_right=False)
        self.corner_rl = _build_corner3d_from_cfg(self.hp["rear_left"], self.geom, is_front=False, is_right=False)

        self.front: AxleKinematicsSurrogate = self._fit_axle_surrogate(self.corner_fl, is_front=True)
        self.rear: AxleKinematicsSurrogate = self._fit_axle_surrogate(self.corner_rl, is_front=False)

    @classmethod
    def from_json(cls, path: Path) -> "LinkageKinematics3D":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def _fit_axle_surrogate(self, corner: Corner3D, is_front: bool) -> AxleKinematicsSurrogate:
        zw_min, zw_max = self.geom.get("z_wheel_range_m", [-0.040, 0.040])
        zw_grid = np.linspace(float(zw_min), float(zw_max), 17)
        rack_max = float(self.geom.get("rack_max_m", 0.032)) if is_front else 0.0
        dr_grid = np.linspace(-rack_max, rack_max, 13) if is_front else np.array([0.0], dtype=np.float64)

        sol0 = corner.solve_pose(z_w=0.0, d_rack=0.0)
        cam_0 = float(sol0["camber_rad"])
        rc_raw_0 = float(sol0["roll_center_z_m"])
        svsa_raw_0 = float(sol0["svsa_slope"])
        trail_raw_0 = float(sol0["mechanical_trail_m"])
        scrub_raw_0 = float(sol0["scrub_radius_m"])

        # Estimate rack gain at z_w = 0 via small symmetric perturbation
        if is_front:
            s_p = corner.solve_pose(z_w=0.0, d_rack=0.005)
            s_m = corner.solve_pose(z_w=0.0, d_rack=-0.005)
            d_steer_d_rack = (float(s_p["steer_rad"]) - float(s_m["steer_rad"])) / 0.010
            d_rack_per_steer = 1.0 / max(abs(d_steer_d_rack), 1.0)
            if d_steer_d_rack < 0.0:
                d_rack_per_steer = -d_rack_per_steer
        else:
            d_rack_per_steer = 0.0

        zw_list, dr_list = [], []
        cam_list, str_list, dm_list, cas_list, scr_list, trl_list = [], [], [], [], [], []
        rc_1d, svsa_1d, mr_1d = [], [], []
        max_err = 0.0

        # Anchor targets so z_w = 0 matches configured CAD design spec exactly
        target_rc_0 = self.rc_z_f_0 if is_front else self.rc_z_r_0
        target_anti_0 = self.anti_dive_0 if is_front else self.anti_squat_0
        target_mr_0 = float(self.springs["motion_ratio_front_0" if is_front else "motion_ratio_rear_0"])

        for zw in zw_grid:
            sol_1d = corner.solve_pose(z_w=float(zw), d_rack=0.0)
            sol_p = corner.solve_pose(z_w=float(zw) + 1e-4, d_rack=0.0)
            sol_m = corner.solve_pose(z_w=float(zw) - 1e-4, d_rack=0.0)
            mr_raw = (float(sol_p["damper_disp_m"]) - float(sol_m["damper_disp_m"])) / 2e-4
            mr_1d.append(mr_raw)
            rc_1d.append(target_rc_0 + (float(sol_1d["roll_center_z_m"]) - rc_raw_0))
            svsa_diff = float(sol_1d["svsa_slope"]) - svsa_raw_0
            # Note: positive bump (+zw) raises front lower pivot slightly -> keep anti-geom physically bounded
            svsa_1d.append(float(np.clip(target_anti_0 + svsa_diff, 0.05, 0.90)))

            for dr in dr_grid:
                sol = corner.solve_pose(z_w=float(zw), d_rack=float(dr))
                max_err = max(max_err, float(sol["max_residual_m"]))
                zw_list.append(float(zw))
                dr_list.append(float(dr))
                cam_list.append(float(sol["camber_rad"]))
                str_list.append(float(sol["steer_rad"]))
                dm_list.append(float(sol["damper_disp_m"]))
                cas_list.append(math.radians(float(sol["caster_deg"])))
                # Center scrub/trail at design targets when dr=0, zw=0 while keeping 3D slopes
                scr_list.append(float(self.geom["scrub_radius_front_m"]) + (float(sol["scrub_radius_m"]) - scrub_raw_0))
                trl_list.append(float(self.geom["mechanical_trail_front_m"]) + (float(sol["mechanical_trail_m"]) - trail_raw_0))

        zw_arr = np.asarray(zw_list, dtype=np.float64)
        dr_arr = np.asarray(dr_list, dtype=np.float64)
        cam_arr = np.asarray(cam_list, dtype=np.float64)
        str_arr = np.asarray(str_list, dtype=np.float64)

        cam_poly = _fit_poly2d(zw_arr, dr_arr, cam_arr)
        str_poly = _fit_poly2d(zw_arr, dr_arr, str_arr)
        cas_poly = _fit_poly2d(zw_arr, dr_arr, np.asarray(cas_list, dtype=np.float64))
        scr_poly = _fit_poly2d(zw_arr, dr_arr, np.asarray(scr_list, dtype=np.float64))
        trl_poly = _fit_poly2d(zw_arr, dr_arr, np.asarray(trl_list, dtype=np.float64))

        # Scale raw CAD 3D rocker motion ratio so MR(0) equals calibrated chassis spec mr_0
        # while preserving exact relative progressive curvature MR_3d(zw) / MR_3d(0)
        mr_arr = np.asarray(mr_1d, dtype=np.float64)
        mr_3d_0 = float(np.interp(0.0, zw_grid, mr_arr))
        mr_scale = target_mr_0 / max(abs(mr_3d_0), 1e-3)
        mr_damper_arr = mr_arr * mr_scale

        # Decoupled heave/roll progression:
        # In TeR27 decoupled bellcrank, heave uses 3rd-element spring scaled by sqrt(decoupled_heave_roll_ratio)
        # or progressive bellcrank leverage such that k_heave_eff / k_roll_eff_spring = 2.1x
        sqrt_ratio = math.sqrt(max(self.decoupled_heave_roll_ratio, 0.5))
        mr_heave_arr = mr_damper_arr * sqrt_ratio if self.springs.get("decoupled_heave_roll", True) else mr_damper_arr
        mr_roll_arr = mr_damper_arr

        # Damper displacement integrated coherently around 0
        dm_raw_1d = np.array([
            float(corner.solve_pose(z_w=float(zw), d_rack=0.0)["damper_disp_m"]) for zw in zw_grid
        ], dtype=np.float64) * mr_scale

        dm_poly = _fit_poly1d(zw_grid, dm_raw_1d)
        mr_damp_poly = _fit_poly1d(zw_grid, mr_damper_arr)
        mr_heave_poly = _fit_poly1d(zw_grid, mr_heave_arr)
        mr_roll_poly = _fit_poly1d(zw_grid, mr_roll_arr)
        rc_poly = _fit_poly1d(zw_grid, np.asarray(rc_1d, dtype=np.float64))
        anti_poly = _fit_poly1d(zw_grid, np.asarray(svsa_1d, dtype=np.float64))

        # Anchor exact zero-travel constant term for RC and anti-dive/squat and MR_0
        rc_poly = (target_rc_0,) + rc_poly[1:]
        anti_poly = (target_anti_0,) + anti_poly[1:]
        mr_damp_poly = (target_mr_0,) + mr_damp_poly[1:]

        cam_pred = np.array([_eval_poly2d(cam_poly, z, d) for z, d in zip(zw_arr, dr_arr)])
        str_pred = np.array([_eval_poly2d(str_poly, z, d) for z, d in zip(zw_arr, dr_arr)])
        mr_pred = np.array([_eval_poly1d(mr_damp_poly, z) for z in zw_grid])

        return AxleKinematicsSurrogate(
            is_front=is_front,
            camber_poly=cam_poly,
            steer_poly=str_poly,
            damper_disp_poly=dm_poly,
            mr_damper_poly=mr_damp_poly,
            mr_heave_poly=mr_heave_poly,
            mr_roll_poly=mr_roll_poly,
            rc_z_poly=rc_poly,
            anti_geom_poly=anti_poly,
            caster_poly=cas_poly,
            scrub_poly=scr_poly,
            trail_poly=trl_poly,
            d_rack_per_steer_cmd=float(d_rack_per_steer),
            mr_0=float(target_mr_0),
            anti_geom_0=float(target_anti_0),
            rc_z_0=float(target_rc_0),
            pot_gain=float(target_mr_0),
            max_closure_err_m=max_err,
            fit_rmse_camber_deg=float(math.degrees(np.sqrt(np.mean((cam_pred - cam_arr) ** 2)))),
            fit_rmse_steer_deg=float(math.degrees(np.sqrt(np.mean((str_pred - str_arr) ** 2)))),
            fit_rmse_mr=float(np.sqrt(np.mean((mr_pred - mr_damper_arr) ** 2))),
        )

    def eval_corner_smooth(
        self,
        is_front: bool,
        is_right: bool,
        z_w: Any,
        delta_cmd: Any = 0.0,
        phi: Any = 0.0,
        static_camber_override_rad: Optional[Any] = None,
        static_toe_override_rad: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate strictly C-infinity smooth 3D kinematic quantities for one corner.
        Works transparently with floats, NumPy arrays, or CasADi SX/MX symbols.
        Right corners mirror steering rack sign (-d_rack) cleanly to produce Ackermann.
        """
        ax = self.front if is_front else self.rear
        zw_c = sclip(z_w, -0.055, 0.055, 1e-4)
        d_rack_l = (ax.d_rack_per_steer_cmd * delta_cmd) if is_front else 0.0
        d_rack_sym = (-d_rack_l) if is_right else d_rack_l
        dr_c = sclip(d_rack_sym, -0.040, 0.040, 1e-4) if is_front else 0.0

        cam_veh = _eval_poly2d(ax.camber_poly, zw_c, dr_c)
        if static_camber_override_rad is not None:
            cam0 = math.radians(float(self.geom["static_camber_front_deg" if is_front else "static_camber_rear_deg"]))
            cam_veh = cam_veh + (static_camber_override_rad - cam0)

        steer_l = _eval_poly2d(ax.steer_poly, zw_c, dr_c)
        # Mirroring right side in Y flips steer sign back to ISO +Z left when mirrored rack used
        delta_kin = (-steer_l) if is_right else steer_l
        if static_toe_override_rad is not None:
            toe0 = math.radians(float(self.geom["static_toe_front_deg" if is_front else "static_toe_rear_deg"]))
            d_toe = static_toe_override_rad - toe0
            delta_kin = delta_kin + (d_toe if is_right else -d_toe)

        # Vehicle camber (<0 = top inward) -> ISO gamma relative to ground
        gamma_susp = (-cam_veh) if is_right else cam_veh
        gamma_ground = gamma_susp - phi

        mr_damper = sclip(_eval_poly1d(ax.mr_damper_poly, zw_c), 0.45, 1.45, 1e-4)
        mr_heave = sclip(_eval_poly1d(ax.mr_heave_poly, zw_c), 0.45, 2.20, 1e-4)
        mr_roll = sclip(_eval_poly1d(ax.mr_roll_poly, zw_c), 0.45, 1.45, 1e-4)
        damper_disp = _eval_poly1d(ax.damper_disp_poly, zw_c)
        rc_z = _eval_poly1d(ax.rc_z_poly, zw_c)
        anti_geom = sclip(_eval_poly1d(ax.anti_geom_poly, zw_c), 0.05, 0.90, 1e-4)
        caster = _eval_poly2d(ax.caster_poly, zw_c, dr_c)
        scrub = _eval_poly2d(ax.scrub_poly, zw_c, dr_c)
        trail = _eval_poly2d(ax.trail_poly, zw_c, dr_c)

        return {
            "camber_veh_rad": cam_veh,
            "gamma_kin_rad": gamma_ground,
            "delta_kin_rad": delta_kin,
            "mr_damper": mr_damper,
            "mr_heave": mr_heave,
            "mr_roll": mr_roll,
            "damper_disp_m": damper_disp,
            "pot_travel_m": damper_disp,
            "rc_z_m": rc_z,
            "anti_geom": anti_geom,
            "caster_rad": caster,
            "scrub_radius_m": scrub,
            "mechanical_trail_m": trail,
        }

    def eval_all_corners_smooth(
        self,
        dz_4: Any,
        delta_cmd: Any = 0.0,
        phi: Any = 0.0,
        camber_f_rad: Optional[Any] = None,
        camber_r_rad: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate all 4 corners [FL, FR, RL, RR] plus axle RC / anti-dive / anti-squat
        and pushrod potentiometer displacements.
        """
        out_list = []
        for i in range(4):
            is_f = i < 2
            is_r = (i % 2) == 1
            cam_ovr = camber_f_rad if is_f else camber_r_rad
            out_list.append(
                self.eval_corner_smooth(
                    is_front=is_f,
                    is_right=is_r,
                    z_w=dz_4[i],
                    delta_cmd=delta_cmd,
                    phi=phi,
                    static_camber_override_rad=cam_ovr,
                )
            )

        def _pack(key: str) -> Any:
            vals = [o[key] for o in out_list]
            if any(is_casadi(v) for v in vals):
                return ca.vertcat(*vals)
            return np.array(vals, dtype=np.float64)

        zh_f = 0.5 * (dz_4[0] + dz_4[1])
        zh_r = 0.5 * (dz_4[2] + dz_4[3])
        # Roll-center migration incorporates heave displacement and mild |phi| symmetry
        z_rc_f = _eval_poly1d(self.front.rc_z_poly, sclip(zh_f, -0.05, 0.05, 1e-4)) - 0.015 * (phi * phi)
        z_rc_r = _eval_poly1d(self.rear.rc_z_poly, sclip(zh_r, -0.05, 0.05, 1e-4)) - 0.012 * (phi * phi)
        anti_dive_f = sclip(_eval_poly1d(self.front.anti_geom_poly, sclip(zh_f, -0.05, 0.05, 1e-4)), 0.05, 0.90, 1e-4)
        anti_squat_r = sclip(_eval_poly1d(self.rear.anti_geom_poly, sclip(zh_r, -0.05, 0.05, 1e-4)), 0.05, 0.90, 1e-4)

        return {
            "deltas_kin": _pack("delta_kin_rad"),
            "gammas_kin": _pack("gamma_kin_rad"),
            "cambers_veh": _pack("camber_veh_rad"),
            "mrs_damper": _pack("mr_damper"),
            "mrs_heave": _pack("mr_heave"),
            "mrs_roll": _pack("mr_roll"),
            "pot_travels_m": _pack("pot_travel_m"),
            "scrub_radii_m": _pack("scrub_radius_m"),
            "mech_trails_m": _pack("mechanical_trail_m"),
            "casters_rad": _pack("caster_rad"),
            "z_rc_f_m": z_rc_f,
            "z_rc_r_m": z_rc_r,
            "anti_dive_f": anti_dive_f,
            "anti_squat_r": anti_squat_r,
        }

#!/usr/bin/env python3
"""
Zero-Heap C99 ctypes wrapper & parity/latency verifier for TeR_Suspension v2.

Compiles libter_suspension_v2.so with gcc -O3 -std=c99 -shared -fPIC if needed.
Pure ASCII.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from vd_correlation_lab.models.suspension.v2 import AxleKinematicsSurrogate, TeRSuspensionV2

C99_DIR = Path(__file__).resolve().parent
SO_PATH = C99_DIR / "libter_suspension_v2.so"
SRC_PATH = C99_DIR / "ter_suspension_v2.c"
HDR_PATH = C99_DIR / "ter_suspension_v2.h"


class _CTeRAxleKinPoly(ctypes.Structure):
    _fields_ = [
        ("camber_poly", ctypes.c_double * 10),
        ("steer_poly", ctypes.c_double * 10),
        ("damper_disp_poly", ctypes.c_double * 5),
        ("mr_damper_poly", ctypes.c_double * 5),
        ("mr_heave_poly", ctypes.c_double * 5),
        ("mr_roll_poly", ctypes.c_double * 5),
        ("rc_z_poly", ctypes.c_double * 5),
        ("anti_geom_poly", ctypes.c_double * 5),
        ("caster_poly", ctypes.c_double * 10),
        ("scrub_poly", ctypes.c_double * 10),
        ("trail_poly", ctypes.c_double * 10),
        ("d_rack_per_steer_cmd", ctypes.c_double),
    ]


class _CTeRSuspensionV2Params(ctypes.Structure):
    _fields_ = [
        ("front", _CTeRAxleKinPoly),
        ("rear", _CTeRAxleKinPoly),
        ("C_front", ctypes.c_double * 36),
        ("C_rear", ctypes.c_double * 36),
        ("travel_modulation_per_m", ctypes.c_double),
        ("decoupled_heave_roll", ctypes.c_int),
        ("decoupled_heave_roll_ratio", ctypes.c_double),
        ("k_spring_f0", ctypes.c_double),
        ("k_spring_r0", ctypes.c_double),
        ("k_arb_f0", ctypes.c_double),
        ("k_arb_r0", ctypes.c_double),
        ("bs_start_f", ctypes.c_double),
        ("bs_start_r", ctypes.c_double),
        ("bs_k1_f", ctypes.c_double),
        ("bs_k1_r", ctypes.c_double),
        ("bs_k2_f", ctypes.c_double),
        ("bs_k2_r", ctypes.c_double),
        ("use_series_coilover_springs", ctypes.c_int),
        ("coil_f_k_main", ctypes.c_double),
        ("coil_f_k_series", ctypes.c_double),
        ("coil_f_x_bind", ctypes.c_double),
        ("coil_f_x_cb_start", ctypes.c_double),
        ("coil_f_beta", ctypes.c_double),
        ("coil_f_k_cb", ctypes.c_double),
        ("coil_f_x_eq", ctypes.c_double),
        ("coil_f_f_eq", ctypes.c_double),
        ("coil_r_k_main", ctypes.c_double),
        ("coil_r_k_series", ctypes.c_double),
        ("coil_r_x_bind", ctypes.c_double),
        ("coil_r_x_cb_start", ctypes.c_double),
        ("coil_r_beta", ctypes.c_double),
        ("coil_r_k_cb", ctypes.c_double),
        ("coil_r_x_eq", ctypes.c_double),
        ("coil_r_f_eq", ctypes.c_double),
        ("click_min", ctypes.c_double),
        ("click_max", ctypes.c_double),
        ("c_lsc_min", ctypes.c_double),
        ("c_lsc_max", ctypes.c_double),
        ("c_hsc_min", ctypes.c_double),
        ("c_hsc_max", ctypes.c_double),
        ("c_lsr_min", ctypes.c_double),
        ("c_lsr_max", ctypes.c_double),
        ("c_hsr_min", ctypes.c_double),
        ("c_hsr_max", ctypes.c_double),
        ("v_knee_c_base", ctypes.c_double),
        ("v_knee_r_base", ctypes.c_double),
        ("smooth_beta", ctypes.c_double),
        ("f_stict", ctypes.c_double),
        ("sigma_0", ctypes.c_double),
        ("sigma_1", ctypes.c_double),
        ("eps_v", ctypes.c_double),
        ("clicks_front", ctypes.c_double * 4),
        ("clicks_rear", ctypes.c_double * 4),
    ]


class _CTeRSuspensionV2Input(ctypes.Structure):
    _fields_ = [
        ("dz_4", ctypes.c_double * 4),
        ("dz_dot_4", ctypes.c_double * 4),
        ("z_fr_4", ctypes.c_double * 4),
        ("delta_cmd", ctypes.c_double),
        ("phi", ctypes.c_double),
        ("fx_cp_4", ctypes.c_double * 4),
        ("fy_cp_4", ctypes.c_double * 4),
        ("fz_cp_4", ctypes.c_double * 4),
        ("mz_cp_4", ctypes.c_double * 4),
        ("r_loaded_4", ctypes.c_double * 4),
        ("k_spring_f", ctypes.c_double),
        ("k_spring_r", ctypes.c_double),
        ("k_arb_f", ctypes.c_double),
        ("k_arb_r", ctypes.c_double),
        ("c_damp_f_scale", ctypes.c_double),
        ("c_damp_r_scale", ctypes.c_double),
        ("include_dahl", ctypes.c_int),
    ]


class _CTeRSuspensionV2Output(ctypes.Structure):
    _fields_ = [
        ("f_susp_4", ctypes.c_double * 4),
        ("f_spring_4", ctypes.c_double * 4),
        ("f_damper_4", ctypes.c_double * 4),
        ("f_bumpstop_4", ctypes.c_double * 4),
        ("f_arb_4", ctypes.c_double * 4),
        ("dz_fr_dt_4", ctypes.c_double * 4),
        ("deltas_kin_4", ctypes.c_double * 4),
        ("gammas_kin_4", ctypes.c_double * 4),
        ("mrs_damper_4", ctypes.c_double * 4),
        ("mrs_heave_4", ctypes.c_double * 4),
        ("pot_travels_4", ctypes.c_double * 4),
        ("dx_ek_4", ctypes.c_double * 4),
        ("dy_ek_4", ctypes.c_double * 4),
        ("dz_ek_4", ctypes.c_double * 4),
        ("d_gamma_ek_4", ctypes.c_double * 4),
        ("d_caster_ek_4", ctypes.c_double * 4),
        ("d_delta_ek_4", ctypes.c_double * 4),
        ("z_rc_f", ctypes.c_double),
        ("z_rc_r", ctypes.c_double),
        ("anti_dive_f", ctypes.c_double),
        ("anti_squat_r", ctypes.c_double),
    ]


def ensure_compiled(force: bool = False) -> Path:
    """Compile ter_suspension_v2.c into libter_suspension_v2.so if needed."""
    needs_build = (
        force
        or (not SO_PATH.exists())
        or (SRC_PATH.stat().st_mtime > SO_PATH.stat().st_mtime)
        or (HDR_PATH.stat().st_mtime > SO_PATH.stat().st_mtime)
    )
    if needs_build:
        cmd = [
            "gcc",
            "-O3",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-shared",
            "-fPIC",
            str(SRC_PATH),
            "-o",
            str(SO_PATH),
            "-lm",
        ]
        subprocess.run(cmd, check=True)
    return SO_PATH


def _pack_axle(ax: AxleKinematicsSurrogate) -> _CTeRAxleKinPoly:
    return _CTeRAxleKinPoly(
        camber_poly=(ctypes.c_double * 10)(*ax.camber_poly),
        steer_poly=(ctypes.c_double * 10)(*ax.steer_poly),
        damper_disp_poly=(ctypes.c_double * 5)(*ax.damper_disp_poly),
        mr_damper_poly=(ctypes.c_double * 5)(*ax.mr_damper_poly),
        mr_heave_poly=(ctypes.c_double * 5)(*ax.mr_heave_poly),
        mr_roll_poly=(ctypes.c_double * 5)(*ax.mr_roll_poly),
        rc_z_poly=(ctypes.c_double * 5)(*ax.rc_z_poly),
        anti_geom_poly=(ctypes.c_double * 5)(*ax.anti_geom_poly),
        caster_poly=(ctypes.c_double * 10)(*ax.caster_poly),
        scrub_poly=(ctypes.c_double * 10)(*ax.scrub_poly),
        trail_poly=(ctypes.c_double * 10)(*ax.trail_poly),
        d_rack_per_steer_cmd=float(ax.d_rack_per_steer_cmd),
    )


class C99SuspensionV2:
    """Compiled zero-heap C99 evaluator paired with a TeRSuspensionV2 instance."""

    def __init__(self, susp: TeRSuspensionV2, force_compile: bool = False) -> None:
        ensure_compiled(force=force_compile)
        self.susp = susp
        self.lib = ctypes.CDLL(str(SO_PATH))
        self.lib.ter_suspension_v2_eval_4corners.argtypes = [
            ctypes.POINTER(_CTeRSuspensionV2Params),
            ctypes.POINTER(_CTeRSuspensionV2Input),
            ctypes.POINTER(_CTeRSuspensionV2Output),
        ]
        self.lib.ter_suspension_v2_eval_4corners.restype = None

        self.lib.ter_suspension_v2_benchmark_us.argtypes = [
            ctypes.POINTER(_CTeRSuspensionV2Params),
            ctypes.POINTER(_CTeRSuspensionV2Input),
            ctypes.c_int,
            ctypes.POINTER(_CTeRSuspensionV2Output),
        ]
        self.lib.ter_suspension_v2_benchmark_us.restype = ctypes.c_double

        d = susp.damper
        cf = susp.clicks_front
        cr = susp.clicks_rear
        self.params = _CTeRSuspensionV2Params(
            front=_pack_axle(susp.kinematics.front),
            rear=_pack_axle(susp.kinematics.rear),
            C_front=(ctypes.c_double * 36)(*susp.elasto.C_front.ravel()),
            C_rear=(ctypes.c_double * 36)(*susp.elasto.C_rear.ravel()),
            travel_modulation_per_m=float(susp.elasto.travel_modulation_per_m),
            decoupled_heave_roll=int(susp.decoupled_heave_roll),
            decoupled_heave_roll_ratio=float(susp.decoupled_heave_roll_ratio),
            k_spring_f0=float(susp.k_spring_f0),
            k_spring_r0=float(susp.k_spring_r0),
            k_arb_f0=float(susp.k_arb_f0),
            k_arb_r0=float(susp.k_arb_r0),
            bs_start_f=float(susp.bs_start_f),
            bs_start_r=float(susp.bs_start_r),
            bs_k1_f=float(susp.bs_k1_f),
            bs_k1_r=float(susp.bs_k1_r),
            bs_k2_f=float(susp.bs_k2_f),
            bs_k2_r=float(susp.bs_k2_r),
            use_series_coilover_springs=int(bool(susp.use_series_coilover_springs and susp.coil_front is not None and susp.coil_rear is not None)),
            coil_f_k_main=float(susp.coil_front.k_main) if susp.coil_front else 0.0,
            coil_f_k_series=float(susp.coil_front.k_series) if susp.coil_front else 0.0,
            coil_f_x_bind=float(susp.coil_front.x_bind) if susp.coil_front else 0.0,
            coil_f_x_cb_start=float(susp.coil_front.x_cb_start) if susp.coil_front else 0.0,
            coil_f_beta=float(susp.coil_front.beta) if susp.coil_front else 600.0,
            coil_f_k_cb=float(susp.coil_front.k_cb) if susp.coil_front else 0.0,
            coil_f_x_eq=float(susp.coil_front.x_eq) if susp.coil_front else 0.0,
            coil_f_f_eq=float(susp.coil_front.f_eq) if susp.coil_front else 0.0,
            coil_r_k_main=float(susp.coil_rear.k_main) if susp.coil_rear else 0.0,
            coil_r_k_series=float(susp.coil_rear.k_series) if susp.coil_rear else 0.0,
            coil_r_x_bind=float(susp.coil_rear.x_bind) if susp.coil_rear else 0.0,
            coil_r_x_cb_start=float(susp.coil_rear.x_cb_start) if susp.coil_rear else 0.0,
            coil_r_beta=float(susp.coil_rear.beta) if susp.coil_rear else 600.0,
            coil_r_k_cb=float(susp.coil_rear.k_cb) if susp.coil_rear else 0.0,
            coil_r_x_eq=float(susp.coil_rear.x_eq) if susp.coil_rear else 0.0,
            coil_r_f_eq=float(susp.coil_rear.f_eq) if susp.coil_rear else 0.0,
            click_min=float(d.click_min),
            click_max=float(d.click_max),
            c_lsc_min=float(d.c_lsc_min),
            c_lsc_max=float(d.c_lsc_max),
            c_hsc_min=float(d.c_hsc_min),
            c_hsc_max=float(d.c_hsc_max),
            c_lsr_min=float(d.c_lsr_min),
            c_lsr_max=float(d.c_lsr_max),
            c_hsr_min=float(d.c_hsr_min),
            c_hsr_max=float(d.c_hsr_max),
            v_knee_c_base=float(d.v_knee_c_base),
            v_knee_r_base=float(d.v_knee_r_base),
            smooth_beta=float(d.beta),
            f_stict=float(d.f_stict),
            sigma_0=float(d.sigma_0),
            sigma_1=float(d.sigma_1),
            eps_v=float(d.eps_v),
            clicks_front=(ctypes.c_double * 4)(cf.lsc, cf.hsc, cf.lsr, cf.hsr),
            clicks_rear=(ctypes.c_double * 4)(cr.lsc, cr.hsc, cr.lsr, cr.hsr),
        )

    def _build_input(
        self,
        dz_4: np.ndarray,
        dz_dot_4: np.ndarray,
        z_fr_4: np.ndarray,
        delta_cmd: float,
        phi: float,
        fx_cp_4: np.ndarray,
        fy_cp_4: np.ndarray,
        fz_cp_4: np.ndarray,
        mz_cp_4: np.ndarray,
        r_loaded_4: np.ndarray,
    ) -> _CTeRSuspensionV2Input:
        return _CTeRSuspensionV2Input(
            dz_4=(ctypes.c_double * 4)(*[float(v) for v in dz_4]),
            dz_dot_4=(ctypes.c_double * 4)(*[float(v) for v in dz_dot_4]),
            z_fr_4=(ctypes.c_double * 4)(*[float(v) for v in z_fr_4]),
            delta_cmd=float(delta_cmd),
            phi=float(phi),
            fx_cp_4=(ctypes.c_double * 4)(*[float(v) for v in fx_cp_4]),
            fy_cp_4=(ctypes.c_double * 4)(*[float(v) for v in fy_cp_4]),
            fz_cp_4=(ctypes.c_double * 4)(*[float(v) for v in fz_cp_4]),
            mz_cp_4=(ctypes.c_double * 4)(*[float(v) for v in mz_cp_4]),
            r_loaded_4=(ctypes.c_double * 4)(*[float(v) for v in r_loaded_4]),
            k_spring_f=float(self.susp.k_spring_f0),
            k_spring_r=float(self.susp.k_spring_r0),
            k_arb_f=float(self.susp.k_arb_f0),
            k_arb_r=float(self.susp.k_arb_r0),
            c_damp_f_scale=1.0,
            c_damp_r_scale=1.0,
            include_dahl=1,
        )

    def eval(
        self,
        dz_4: np.ndarray,
        dz_dot_4: np.ndarray,
        z_fr_4: np.ndarray,
        delta_cmd: float,
        phi: float,
        fx_cp_4: np.ndarray,
        fy_cp_4: np.ndarray,
        fz_cp_4: np.ndarray,
        mz_cp_4: np.ndarray,
        r_loaded_4: np.ndarray,
    ) -> Dict[str, np.ndarray | float]:
        cin = self._build_input(dz_4, dz_dot_4, z_fr_4, delta_cmd, phi, fx_cp_4, fy_cp_4, fz_cp_4, mz_cp_4, r_loaded_4)
        cout = _CTeRSuspensionV2Output()
        self.lib.ter_suspension_v2_eval_4corners(ctypes.byref(self.params), ctypes.byref(cin), ctypes.byref(cout))
        return {
            "f_susp": np.array(cout.f_susp_4, dtype=np.float64),
            "f_spring": np.array(cout.f_spring_4, dtype=np.float64),
            "f_damper": np.array(cout.f_damper_4, dtype=np.float64),
            "f_bumpstop": np.array(cout.f_bumpstop_4, dtype=np.float64),
            "f_arb": np.array(cout.f_arb_4, dtype=np.float64),
            "dz_fr_dt": np.array(cout.dz_fr_dt_4, dtype=np.float64),
            "deltas_kin": np.array(cout.deltas_kin_4, dtype=np.float64),
            "gammas_kin": np.array(cout.gammas_kin_4, dtype=np.float64),
            "mrs_damper": np.array(cout.mrs_damper_4, dtype=np.float64),
            "mrs_heave": np.array(cout.mrs_heave_4, dtype=np.float64),
            "pot_travels_m": np.array(cout.pot_travels_4, dtype=np.float64),
            "dx_ek": np.array(cout.dx_ek_4, dtype=np.float64),
            "dy_ek": np.array(cout.dy_ek_4, dtype=np.float64),
            "dz_ek": np.array(cout.dz_ek_4, dtype=np.float64),
            "d_gamma_ek": np.array(cout.d_gamma_ek_4, dtype=np.float64),
            "d_caster_ek": np.array(cout.d_caster_ek_4, dtype=np.float64),
            "d_delta_ek": np.array(cout.d_delta_ek_4, dtype=np.float64),
            "z_rc_f_m": float(cout.z_rc_f),
            "z_rc_r_m": float(cout.z_rc_r),
            "anti_dive_f": float(cout.anti_dive_f),
            "anti_squat_r": float(cout.anti_squat_r),
        }

    def benchmark_latency_us(self, n_iters: int = 50000) -> float:
        cin = self._build_input(
            dz_4=np.array([0.012, -0.008, 0.010, -0.006]),
            dz_dot_4=np.array([0.15, -0.11, 0.09, -0.08]),
            z_fr_4=np.array([2e-4, -1.5e-4, 1e-4, -1e-4]),
            delta_cmd=0.14,
            phi=0.018,
            fx_cp_4=np.array([-500.0, -520.0, 200.0, 220.0]),
            fy_cp_4=np.array([950.0, 1450.0, 880.0, 1380.0]),
            fz_cp_4=np.array([500.0, 1450.0, 550.0, 1500.0]),
            mz_cp_4=np.array([-22.0, -38.0, -18.0, -32.0]),
            r_loaded_4=np.array([0.198, 0.191, 0.197, 0.190]),
        )
        cout = _CTeRSuspensionV2Output()
        return float(
            self.lib.ter_suspension_v2_benchmark_us(
                ctypes.byref(self.params), ctypes.byref(cin), int(n_iters), ctypes.byref(cout)
            )
        )

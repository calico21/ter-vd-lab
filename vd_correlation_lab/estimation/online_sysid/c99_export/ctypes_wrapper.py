#!/usr/bin/env python3
"""
Strict C99 ctypes wrapper for libter_online_sysid.so (zero-heap STM32F405 target).

Pure ASCII only.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

C99_DIR = Path(__file__).resolve().parent
SRC_H = C99_DIR / "ter_online_sysid.h"
SRC_C = C99_DIR / "ter_online_sysid.c"
LIB_SO = C99_DIR / "libter_online_sysid.so"

NUM_PARAMS = 8


class TerOnlineSysIdCfgC(ctypes.Structure):
    _fields_ = [
        ("dt_s", ctypes.c_double),
        ("mass_kg", ctypes.c_double),
        ("m_eff_long_kg", ctypes.c_double),
        ("wheelbase_m", ctypes.c_double),
        ("lf_m", ctypes.c_double),
        ("lr_m", ctypes.c_double),
        ("r_wheel_nom_m", ctypes.c_double),
        ("gravity_ms2", ctypes.c_double),
        ("air_density_kgm3", ctypes.c_double),
        ("cla_nom_m2", ctypes.c_double),
        ("cda_nom_m2", ctypes.c_double),
        ("f_roll_nom_n", ctypes.c_double),
        ("c_alpha_f_nom_nrad", ctypes.c_double),
        ("c_alpha_r_nom_nrad", ctypes.c_double),
        ("k_pushrod_f_nm", ctypes.c_double),
        ("k_pushrod_r_nm", ctypes.c_double),
        ("pushrod_f_static_m", ctypes.c_double),
        ("pushrod_r_static_m", ctypes.c_double),
        ("k_brk_n_per_bar", ctypes.c_double),
        ("init_params", ctypes.c_double * NUM_PARAMS),
        ("lo_bounds", ctypes.c_double * NUM_PARAMS),
        ("hi_bounds", ctypes.c_double * NUM_PARAMS),
        ("p_init", ctypes.c_double * NUM_PARAMS),
        ("p_min", ctypes.c_double * NUM_PARAMS),
        ("p_max", ctypes.c_double * NUM_PARAMS),
        ("lam_min", ctypes.c_double * NUM_PARAMS),
        ("lam_max", ctypes.c_double * NUM_PARAMS),
        ("phi_ref", ctypes.c_double * NUM_PARAMS),
        ("huber_norm", ctypes.c_double * NUM_PARAMS),
        ("vff_err_norm", ctypes.c_double * NUM_PARAMS),
    ]


class TerOnlineSysIdInC(ctypes.Structure):
    _fields_ = [
        ("t_s", ctypes.c_double),
        ("vx_ms", ctypes.c_double),
        ("vy_ms", ctypes.c_double),
        ("wz_rads", ctypes.c_double),
        ("ax_ms2", ctypes.c_double),
        ("ay_ms2", ctypes.c_double),
        ("az_ms2", ctypes.c_double),
        ("delta_rad", ctypes.c_double),
        ("throttle", ctypes.c_double),
        ("brake", ctypes.c_double),
        ("p_brake_bar", ctypes.c_double),
        ("omega_fl_rads", ctypes.c_double),
        ("omega_fr_rads", ctypes.c_double),
        ("omega_rl_rads", ctypes.c_double),
        ("omega_rr_rads", ctypes.c_double),
        ("t_axle_cmd_nm", ctypes.c_double),
        ("pushrod_f_m", ctypes.c_double),
        ("pushrod_r_m", ctypes.c_double),
        ("t_tire_c", ctypes.c_double),
        ("has_front_wheel_speed", ctypes.c_uint8),
        ("has_brake_pressure", ctypes.c_uint8),
        ("has_pushrod_pots", ctypes.c_uint8),
        ("has_ir_tire_temp", ctypes.c_uint8),
        ("has_steering_angle", ctypes.c_uint8),
        ("steer_saturated", ctypes.c_uint8),
        ("valid_active", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class TerOnlineSysIdStateC(ctypes.Structure):
    _fields_ = [
        ("vx_hat_ms", ctypes.c_double),
        ("vy_hat_ms", ctypes.c_double),
        ("wz_hat_rads", ctypes.c_double),
        ("beta_hat_rad", ctypes.c_double),
        ("theta_hat", ctypes.c_double * NUM_PARAMS),
        ("cov_p", ctypes.c_double * NUM_PARAMS),
        ("fisher_info", ctypes.c_double * NUM_PARAMS),
        ("pe_gate_counts", ctypes.c_uint32 * NUM_PARAMS),
        ("outlier_reject_counts", ctypes.c_uint32 * NUM_PARAMS),
        ("initialized", ctypes.c_uint8),
        ("step_count", ctypes.c_uint32),
    ]


class TerOnlineSysIdOutC(ctypes.Structure):
    _fields_ = [
        ("vx_hat_ms", ctypes.c_double),
        ("vy_hat_ms", ctypes.c_double),
        ("wz_hat_rads", ctypes.c_double),
        ("beta_hat_rad", ctypes.c_double),
        ("theta_hat", ctypes.c_double * NUM_PARAMS),
        ("fisher_trace", ctypes.c_double),
        ("alpha_eff_deg", ctypes.c_double),
        ("kappa_eff", ctypes.c_double),
        ("pe_gates", ctypes.c_uint8 * NUM_PARAMS),
        ("flops_step", ctypes.c_uint32),
    ]


def ensure_c99_compiled(force: bool = False) -> Path:
    if force or (not LIB_SO.exists()) or (SRC_C.stat().st_mtime > LIB_SO.stat().st_mtime) or (SRC_H.stat().st_mtime > LIB_SO.stat().st_mtime):
        cmd = [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(SRC_C), "-o", str(LIB_SO), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"GCC compile failed:\n{res.stderr}\n{res.stdout}")
    return LIB_SO


def _load_lib() -> ctypes.CDLL:
    lib_path = ensure_c99_compiled()
    lib = ctypes.CDLL(str(lib_path))
    lib.ter_online_sysid_cfg_default.argtypes = [ctypes.POINTER(TerOnlineSysIdCfgC), ctypes.c_uint8]
    lib.ter_online_sysid_cfg_default.restype = None

    lib.ter_online_sysid_init.argtypes = [ctypes.POINTER(TerOnlineSysIdStateC), ctypes.POINTER(TerOnlineSysIdCfgC)]
    lib.ter_online_sysid_init.restype = None

    lib.ter_online_sysid_step.argtypes = [
        ctypes.POINTER(TerOnlineSysIdStateC),
        ctypes.POINTER(TerOnlineSysIdCfgC),
        ctypes.POINTER(TerOnlineSysIdInC),
        ctypes.POINTER(TerOnlineSysIdOutC),
    ]
    lib.ter_online_sysid_step.restype = None

    lib.ter_online_sysid_sizeof_state.argtypes = []
    lib.ter_online_sysid_sizeof_state.restype = ctypes.c_size_t
    lib.ter_online_sysid_sizeof_cfg.argtypes = []
    lib.ter_online_sysid_sizeof_cfg.restype = ctypes.c_size_t
    return lib


class C99OnlineSysID:
    """Thin Python wrapper around compiled zero-heap C99 libter_online_sysid.so."""

    def __init__(self, is_ter27_4wd: bool = True, init_params: Optional[Sequence[float]] = None) -> None:
        self.lib = _load_lib()
        assert self.lib.ter_online_sysid_sizeof_state() == ctypes.sizeof(TerOnlineSysIdStateC)
        assert self.lib.ter_online_sysid_sizeof_cfg() == ctypes.sizeof(TerOnlineSysIdCfgC)
        self.cfg = TerOnlineSysIdCfgC()
        self.lib.ter_online_sysid_cfg_default(ctypes.byref(self.cfg), 1 if is_ter27_4wd else 0)
        if init_params is not None:
            for j, val in enumerate(init_params):
                self.cfg.init_params[j] = float(val)
        self.state = TerOnlineSysIdStateC()
        self.lib.ter_online_sysid_init(ctypes.byref(self.state), ctypes.byref(self.cfg))
        self._in = TerOnlineSysIdInC()
        self._out = TerOnlineSysIdOutC()

    def reset(self) -> None:
        self.lib.ter_online_sysid_init(ctypes.byref(self.state), ctypes.byref(self.cfg))

    def step_dict(self, **kw: float | bool) -> TerOnlineSysIdOutC:
        inp = self._in
        inp.t_s = float(kw.get("t_s", 0.0))
        inp.vx_ms = float(kw.get("vx_ms", 0.0))
        inp.vy_ms = float(kw.get("vy_ms", 0.0))
        inp.wz_rads = float(kw.get("wz_rads", 0.0))
        inp.ax_ms2 = float(kw.get("ax_ms2", 0.0))
        inp.ay_ms2 = float(kw.get("ay_ms2", 0.0))
        inp.az_ms2 = float(kw.get("az_ms2", 9.81))
        inp.delta_rad = float(kw.get("delta_rad", 0.0))
        inp.throttle = float(kw.get("throttle", 0.0))
        inp.brake = float(kw.get("brake", 0.0))
        inp.p_brake_bar = float(kw.get("p_brake_bar", 0.0))
        inp.omega_fl_rads = float(kw.get("omega_fl_rads", 0.0))
        inp.omega_fr_rads = float(kw.get("omega_fr_rads", 0.0))
        inp.omega_rl_rads = float(kw.get("omega_rl_rads", 0.0))
        inp.omega_rr_rads = float(kw.get("omega_rr_rads", 0.0))
        inp.t_axle_cmd_nm = float(kw.get("t_axle_cmd_nm", 0.0))
        inp.pushrod_f_m = float(kw.get("pushrod_f_m", 0.0))
        inp.pushrod_r_m = float(kw.get("pushrod_r_m", 0.0))
        inp.t_tire_c = float(kw.get("t_tire_c", 20.0))
        inp.has_front_wheel_speed = 1 if kw.get("has_front_wheel_speed", True) else 0
        inp.has_brake_pressure = 1 if kw.get("has_brake_pressure", False) else 0
        inp.has_pushrod_pots = 1 if kw.get("has_pushrod_pots", False) else 0
        inp.has_ir_tire_temp = 1 if kw.get("has_ir_tire_temp", False) else 0
        inp.has_steering_angle = 1 if kw.get("has_steering_angle", True) else 0
        inp.steer_saturated = 1 if kw.get("steer_saturated", False) else 0
        inp.valid_active = 1 if kw.get("valid_active", True) else 0
        self.lib.ter_online_sysid_step(
            ctypes.byref(self.state), ctypes.byref(self.cfg), ctypes.byref(inp), ctypes.byref(self._out)
        )
        return self._out

    @property
    def theta_hat(self) -> np.ndarray:
        return np.array(list(self.state.theta_hat), dtype=np.float64)

    @property
    def state_bytes(self) -> int:
        return int(ctypes.sizeof(self.state))

    @property
    def cfg_bytes(self) -> int:
        return int(ctypes.sizeof(self.cfg))

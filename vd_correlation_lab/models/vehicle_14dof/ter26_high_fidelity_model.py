#!/usr/bin/env python3
"""
High-Fidelity Smooth C^2 CasADi RWD Vehicle Model for Tecnun eRacing TeR26.

Couples:
  - Exact 3D double-wishbone spatial kinematics C^2 cubic B-Spline LUTs from
    `ter26_kinematics_casadi_loader.py` (camber, Ackermann delta_FL/FR, bump-steer,
    spring MR, U-bar ARB MR, roll center heights h_RC_f/r, anti-dive/anti-squat
    SVSA slopes, instantaneous axle roll stiffnesses K_phi_f/r, mechanical LLTD).
  - Hoosier 16.0x7.5-10 R20 Pacejka MF 6.2 combined-slip tire model (smooth C^2).
  - First-order tire lateral relaxation length (sigma_y).
  - Steering column/rack compliance (k_steer_comp) from pneumatic + mechanical trail.
  - Thermal grip coupling (per-corner tire temperature multiplier).
  - RWD powertrain (open/locked rear drive torque distribution, hydraulic brake bias).
  - Parametric SysID vector (11 physical parameters) for CasADi + IPOPT Multiple-Shooting.

Coordinate convention: ISO 8855 / ROS REP-103 (+x forward, +y left, +z up).
Wheel order: [0: FL, 1: FR, 2: RL, 3: RR].
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import casadi as ca
import numpy as np

from vd_correlation_lab.config.paths import (
    MF62_DIR,
    TER26_CONFIG_DIR as CONFIG_DIR,
    load_vehicle_legacy_view,
)

CORE_DIR = Path(__file__).resolve().parent
LAB_DIR = CORE_DIR.parents[1]
REPO_ROOT = LAB_DIR.parent
KIN_DIR = LAB_DIR / "models" / "kinematics"

for _p in (str(REPO_ROOT), str(CORE_DIR), str(KIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vd_correlation_lab.models.vehicle_14dof.ter27_physics import PacejkaMF62  # noqa: E402
from vd_correlation_lab.models.vehicle_14dof.ter27_casadi_model import (  # noqa: E402
    sabs,
    sclip,
    smax,
    smin,
    sneg,
    spos,
    ssign,
    thermal_grip_multiplier_smooth,
)
from ter26_kinematics_casadi_loader import TeR26KinematicsCasADi, load_ter26_kinematics  # noqa: E402


# Ordered 11-parameter SysID vector
SYSID_PARAM_NAMES: Tuple[str, ...] = (
    "mu_x_scale",       # Longitudinal peak grip multiplier (scales lambda_mux)
    "mu_y_scale",       # Lateral peak grip multiplier (scales lambda_muy)
    "kya_scale",        # Cornering stiffness scale (scales MF6.2 PKY1 / K_y_alpha)
    "camber_scale",     # Camber thrust & sensitivity scale
    "h_cg",             # CG height [m] (CAD nominal 0.270 m)
    "i_zz",             # Total yaw moment of inertia [kg*m^2]
    "cl_a",             # Aerodynamic downforce CL*A [m^2]
    "cd_a",             # Aerodynamic drag CD*A [m^2]
    "c_damp_scale",     # Effective yaw/roll damping & load-transfer damping scale
    "k_steer_comp",     # Steering compliance stiffness [Nm/rad]
    "sigma_y",          # Tire lateral relaxation length [m]
)


@dataclass
class TeR26Params:
    """Nominal TeR26 physical parameters combining repo JSONs and exact 3D kinematics CAD."""

    mass: float = 300.0
    sprung_mass: float = 269.0
    unsprung_mass_front: float = 7.74
    unsprung_mass_rear: float = 7.76
    unsprung_mass_total: float = 31.0
    gravity: float = 9.80665

    wheelbase: float = 1.550
    track_front: float = 1.200
    track_rear: float = 1.180
    front_weight_dist: float = 0.46  # CAD/brief nominal (46% F / 54% R)
    a_cog: float = 0.837             # L * (1 - 0.46)
    b_cog: float = 0.713             # L * 0.46
    h_cg: float = 0.270              # CAD/brief nominal
    h_sprung_cg: float = 0.2777      # (m*h_cg - m_u*r_w) / m_s

    i_xx: float = 13.8
    i_yy: float = 74.5
    i_zz: float = 73.0

    # Suspension springs & U-bars from TER21 FINAL.xlsx kinematics
    k_spring_f: float = 44000.0      # N/m (44 N/mm)
    k_spring_r: float = 53000.0      # N/m (53 N/mm)
    k_ubar_f_nm_rad: float = 5.0 * 180.0 / math.pi  # 5.0 Nm/deg
    k_ubar_r_nm_rad: float = 5.0 * 180.0 / math.pi  # 5.0 Nm/deg
    k_tire_z_f: float = 67020.0      # N/m
    k_tire_z_r: float = 93700.0      # N/m
    c_damp_f: float = 2323.8         # Ns/m
    c_damp_r: float = 3201.6         # Ns/m

    # Steering & Brakes
    max_steer_rad: float = 0.38
    steer_ratio: float = 1.255
    k_steer_comp: float = 9500.0     # Nm/rad
    brake_bias_front: float = 0.68
    brake_mu: float = 1.15
    f_brk_max_n: float = 3300.0    # Loaded from brakes.json
    brake_tau_apply_s: float = 0.018
    brake_tau_release_s: float = 0.055
    brake_deadband: float = 0.02

    # Aero
    air_density: float = 1.18
    cd_a: float = 1.35
    cl_a: float = 4.554
    aero_balance_front: float = 0.45

    # Tires (Hoosier 16.0x7.5-10 R20)
    wheel_radius: float = 0.2032
    tire_effective_radius_coeff: float = 1.0 / 3.0
    wheel_inertia: float = 0.35
    wheel_assembly_inertia: float = 0.30
    motor_rotor_inertia: float = 0.0014
    wheel_inertia_rear_eff: float = 0.48515
    rolling_resistance_coeff: float = 0.01
    slip_regularization_speed: float = 0.5
    tire_compound: str = "R20"
    lambda_mux_base: float = 0.78
    lambda_muy_base: float = 0.64
    lambda_kya_base: float = 1.0
    lambda_camber_base: float = 1.0
    p_infl_kpa: float = 82.737       # 12 psi nominal Hoosier R20
    sigma_y_nom: float = 0.22        # Lateral relaxation length [m]
    sigma_fz_gamma: float = 0.35     # Load-dependent relaxation exponent (Fz/Fz_nom)^gamma

    # Powertrain (RWD + Mechanical LSD)
    power_limit_watts: float = 80000.0
    motor_peak_torque: float = 21.0
    motor_max_rpm: float = 20000.0
    base_speed_rpm: float = 8800.0
    gear_ratio: float = 11.5
    drivetrain_efficiency: float = 0.95
    default_trq_limit_nm: float = 120.0
    lift_off_regen_nm: float = 0.15
    f_coast_n: float = 140.0
    driveline_viscous_nms: float = 0.0
    throttle_gamma: float = 1.0
    lsd_preload_nm: float = 15.0
    lsd_ramp_drive: float = 0.35
    lsd_ramp_coast: float = 0.20
    lsd_omega_eps: float = 2.0

    # Suspension geometry & IMU lever arm
    motion_ratio_front: float = 0.870323
    motion_ratio_rear: float = 0.863458
    imu_lever_arm_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)


def load_ter26_params(config_dir: Path = CONFIG_DIR, use_cad_3d: bool = True) -> TeR26Params:
    """Load TeR26 parameters from repo config JSONs, optionally applying 3D CAD nominal specs."""
    if (config_dir / "manifest.json").exists():
        view = load_vehicle_legacy_view(config_dir.name)
        veh = view["vehicle"]
        aero = view["aero"]
        pt = view["powertrain"]
        susp = view["suspension"]
        tires = view["tires"]
        brakes = view["brakes"]
    else:
        veh = json.loads((config_dir / "vehicle.json").read_text(encoding="utf-8"))
        aero = json.loads((config_dir / "aero.json").read_text(encoding="utf-8"))
        pt = json.loads((config_dir / "powertrain.json").read_text(encoding="utf-8"))
        susp = json.loads((config_dir / "suspension.json").read_text(encoding="utf-8"))
        tires = json.loads((config_dir / "tires.json").read_text(encoding="utf-8"))
        brakes = json.loads((config_dir / "brakes.json").read_text(encoding="utf-8"))

    mass = float(veh["mass"])
    m_s = float(veh["sprung_mass"])
    m_u_tot = float(veh["unsprung_mass_total"])
    r_w = float(tires["wheel_radius"])
    L = float(veh["wheelbase"])

    if use_cad_3d:
        fwd = 0.46
        h_cg = 0.270
        k_sf = 44000.0
        k_sr = 53000.0
        bb_f = 0.70
    else:
        fwd = float(veh["front_weight_distribution"])
        h_cg = float(veh["cg_height"])
        k_sf = float(susp["spring_stiffness_front"])
        k_sr = float(susp["spring_stiffness_rear"])
        bb_f = float(brakes["brake_bias_front"])

    h_s = max((mass * h_cg - m_u_tot * r_w) / max(m_s, 1.0), 0.15)
    g_val = float(veh.get("gravity", 9.81))
    b_mu = float(brakes.get("brake_mu", 1.15))
    f_brk_cfg = float(brakes["f_brk_max_n"]) if "f_brk_max_n" in brakes else (b_mu * mass * g_val)
    c_rr = float(tires.get("rolling_resistance_coeff", 0.01))
    f_coast_cfg = float(pt["coast_drag_n"]) if "coast_drag_n" in pt else (c_rr * mass * g_val)
    g_ratio = float(pt.get("gear_ratio", 11.5))
    j_whl = float(pt.get("wheel_assembly_inertia", tires.get("wheel_inertia", 0.30)))
    j_mot = float(pt.get("motor_rotor_inertia", 0.0014))
    j_rear_eff = max(j_whl + (g_ratio ** 2) * j_mot, 1e-4)

    imu_arm = (0.0, 0.0, 0.0)
    cal_rel = str(veh.get("sensor_hygiene_calibration_file", "")).strip()
    if cal_rel:
        cal_path = Path(cal_rel) if Path(cal_rel).is_absolute() else (REPO_ROOT / cal_rel)
        if cal_path.is_file():
            cal_d = json.loads(cal_path.read_text(encoding="utf-8"))
            arm_raw = cal_d.get("parameters", {}).get("imu_lever_arm_m", [])
            if isinstance(arm_raw, list) and len(arm_raw) >= 3:
                imu_arm = (float(arm_raw[0]), float(arm_raw[1]), float(arm_raw[2]))

    return TeR26Params(
        mass=mass,
        sprung_mass=m_s,
        unsprung_mass_front=float(veh.get("unsprung_mass_front", 7.74)),
        unsprung_mass_rear=float(veh.get("unsprung_mass_rear", 7.76)),
        unsprung_mass_total=m_u_tot,
        gravity=g_val,
        wheelbase=L,
        track_front=float(veh["track_front"]),
        track_rear=float(veh["track_rear"]),
        front_weight_dist=fwd,
        a_cog=L * (1.0 - fwd),
        b_cog=L * fwd,
        h_cg=h_cg,
        h_sprung_cg=h_s,
        i_xx=float(veh["inertia"]["ixx"]),
        i_yy=float(veh["inertia"]["iyy"]),
        i_zz=float(veh["inertia"]["izz"]),
        k_spring_f=k_sf,
        k_spring_r=k_sr,
        k_ubar_f_nm_rad=5.0 * 180.0 / math.pi,
        k_ubar_r_nm_rad=5.0 * 180.0 / math.pi,
        k_tire_z_f=float(tires.get("tire_vertical_stiffness_front", 67020.0)),
        k_tire_z_r=float(tires.get("tire_vertical_stiffness_rear", 93700.0)),
        c_damp_f=float(susp.get("damping_compression_front", 2323.8)),
        c_damp_r=float(susp.get("damping_compression_rear", 3201.6)),
        max_steer_rad=float(veh.get("max_steer_angle", 0.38)),
        steer_ratio=float(veh.get("steering_ratio", 1.255)),
        k_steer_comp=float(susp.get("steering_compliance_stiffness_nm_rad", 9500.0)),
        brake_bias_front=bb_f,
        brake_mu=b_mu,
        f_brk_max_n=f_brk_cfg,
        brake_tau_apply_s=float(brakes.get("brake_tau_apply_s", 0.018)),
        brake_tau_release_s=float(brakes.get("brake_tau_release_s", 0.055)),
        brake_deadband=float(brakes.get("brake_deadband", 0.02)),
        air_density=float(aero.get("air_density", 1.18)),
        cd_a=float(aero.get("cd_a", 1.35)),
        cl_a=float(aero.get("cl_a", 4.554)),
        aero_balance_front=float(aero.get("aero_balance_front", 0.45)),
        wheel_radius=r_w,
        tire_effective_radius_coeff=float(tires.get("tire_effective_radius_coeff", 1.0 / 3.0)),
        wheel_inertia=float(tires.get("wheel_inertia", 0.35)),
        wheel_assembly_inertia=j_whl,
        motor_rotor_inertia=j_mot,
        wheel_inertia_rear_eff=j_rear_eff,
        rolling_resistance_coeff=c_rr,
        slip_regularization_speed=float(tires.get("slip_regularization_speed", 0.5)),
        tire_compound=str(tires.get("tire_compound", "R20")),
        lambda_mux_base=float(tires.get("lambda_mux", 0.78)),
        lambda_muy_base=float(tires.get("lambda_muy", 0.64)),
        lambda_kya_base=float(tires.get("lambda_kya", 1.0)),
        lambda_camber_base=float(tires.get("lambda_camber", 1.0)),
        sigma_y_nom=float(tires.get("tire_relaxation_sigma_y", 0.22)) if float(tires.get("tire_relaxation_sigma_y", -1.0)) > 0.0 else 0.22,
        sigma_fz_gamma=float(tires.get("tire_relaxation_fz_gamma", 0.35)),
        power_limit_watts=float(pt.get("power_limit_watts", 80000.0)),
        motor_peak_torque=float(pt.get("motor_peak_torque", 21.0)),
        motor_max_rpm=float(pt.get("motor_max_rpm", 20000.0)),
        base_speed_rpm=float(pt.get("base_speed_rpm", 8800.0)),
        gear_ratio=g_ratio,
        drivetrain_efficiency=float(pt.get("drivetrain_efficiency", 0.95)),
        lift_off_regen_nm=float(pt.get("lift_off_regen_nm", 0.15)),
        f_coast_n=f_coast_cfg,
        driveline_viscous_nms=float(pt.get("driveline_viscous_nms", 0.0)),
        throttle_gamma=float(pt.get("throttle_gamma", 1.0)),
        lsd_preload_nm=float(pt.get("lsd_preload_nm", 15.0)),
        lsd_ramp_drive=float(pt.get("lsd_ramp_drive", 0.35)),
        lsd_ramp_coast=float(pt.get("lsd_ramp_coast", 0.20)),
        lsd_omega_eps=float(pt.get("lsd_omega_eps", 2.0)),
        motion_ratio_front=float(susp.get("motion_ratio_front", 0.870323)),
        motion_ratio_rear=float(susp.get("motion_ratio_rear", 0.863458)),
        imu_lever_arm_m=imu_arm,
    )


def default_sysid_theta(params: Optional[TeR26Params] = None) -> Dict[str, float]:
    """Return nominal values for the 11 SysID parameters."""
    p = load_ter26_params(use_cad_3d=True) if params is None else params
    return {
        "mu_x_scale": 1.0,
        "mu_y_scale": 1.0,
        "kya_scale": 1.0,
        "camber_scale": 1.0,
        "h_cg": float(p.h_cg),
        "i_zz": float(p.i_zz),
        "cl_a": float(p.cl_a),
        "cd_a": float(p.cd_a),
        "c_damp_scale": 1.0,
        "k_steer_comp": float(p.k_steer_comp),
        "sigma_y": float(p.sigma_y_nom),
    }


def theta_dict_to_vec(d: Dict[str, float]) -> np.ndarray:
    return np.array([float(d[k]) for k in SYSID_PARAM_NAMES], dtype=np.float64)


def theta_vec_to_dict(v: np.ndarray) -> Dict[str, float]:
    return {k: float(v[i]) for i, k in enumerate(SYSID_PARAM_NAMES)}


class TeR26HighFidelityCasADi:
    """
    Smooth C^2 CasADi RWD TeR26 vehicle dynamics model coupled with exact 3D
    double-wishbone B-Spline kinematics and Hoosier MF 6.2 tires.
    """

    def __init__(
        self,
        params: Optional[TeR26Params] = None,
        kinematics: Optional[TeR26KinematicsCasADi] = None,
        use_3d_kinematics: bool = True,
        use_thermal_coupling: bool = True,
        use_universal_tire: bool = False,
    ) -> None:
        self.params = load_ter26_params(use_cad_3d=use_3d_kinematics) if params is None else params
        self.kin = load_ter26_kinematics() if (kinematics is None and use_3d_kinematics) else kinematics
        self.use_3d_kinematics = bool(use_3d_kinematics and self.kin is not None)
        self.use_thermal_coupling = bool(use_thermal_coupling)
        self.use_universal_tire = bool(use_universal_tire)

        self.tire = PacejkaMF62(self.params.tire_compound)
        self.universal_tire = None
        if self.use_universal_tire:
            from vd_correlation_lab.models.tire_mf62_pinn.universal import TireConfig, UniversalHybridTire
            self.universal_tire = UniversalHybridTire(TireConfig.for_compound(self.params.tire_compound), use_pinn=True)

        p = self.params
        self.x_w = np.array([p.a_cog, p.a_cog, -p.b_cog, -p.b_cog], dtype=np.float64)
        self.y_w = np.array([0.5 * p.track_front, -0.5 * p.track_front, 0.5 * p.track_rear, -0.5 * p.track_rear], dtype=np.float64)
        self.side_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

        self.smoothing = {
            "eps_fz_n": 15.0,
            "eps_dfz": 0.05,
            "eps_gamma_rad": 2e-3,
            "eps_camber_f": 0.02,
            "eps_sign_slip": 5e-3,
            "eps_e_clip": 0.05,
            "eps_g_floor": 0.01,
            "eps_speed_ms": 0.5,
            "eps_alpha_eq_sq": 1e-6,
        }

        # Build compiled CasADi functions
        self._build_casadi_functions()

    @staticmethod
    def _shape_cos(b: Any, c: Any, e: Any, x: Any) -> Any:
        bx = b * x
        return ca.cos(c * ca.atan(bx - e * (bx - ca.atan(bx))))

    def eval_tire_mf62_symbolic(
        self,
        kappa: Any,
        alpha: Any,
        fz: Any,
        gamma: Any,
        side: Any,
        mu_x_scale: Any,
        mu_y_scale: Any,
        kya_scale: Any,
        camber_scale: Any,
        mu_thermal: Any = 1.0,
    ) -> Tuple[Any, Any, Any]:
        """Smooth C^2 Pacejka MF 6.2 (or UniversalHybridTire) combined-slip evaluator with SysID scale factors."""
        if self.use_universal_tire and self.universal_tire is not None:
            from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead
            p = self.params
            ad = TrackAdaptationHead(
                lambda_mux=p.lambda_mux_base * mu_x_scale * mu_thermal,
                lambda_muy=p.lambda_muy_base * mu_y_scale * mu_thermal,
                lambda_kx=1.0,
                lambda_ky=kya_scale,
                lambda_mz=1.0,
                lambda_therm=0.0,
            )
            u_out = self.universal_tire.evaluate(
                kappa=kappa,
                alpha=alpha,
                fz_n=fz,
                gamma=gamma * camber_scale,
                p_hot_pa=p.p_infl_kpa * 1000.0,
                side=side,
                adaptation=ad,
            )
            return u_out["Fx"], u_out["Fy"], u_out["Mz"]

        t = self.tire
        s = self.smoothing
        p = self.params

        fz_pos = spos(fz, s["eps_fz_n"])
        dfz_raw = (fz_pos - t.fnomin) / t.fnomin
        dfz = smin(dfz_raw, t.dfz_max, s["eps_dfz"]) if math.isfinite(t.dfz_max) else dfz_raw
        dpi = (p.p_infl_kpa - t.pinom) / t.pinom

        gamma_eff = gamma * (camber_scale * p.lambda_camber_base)
        abs_gamma = sabs(gamma_eff, s["eps_gamma_rad"])
        gamma_sq = gamma_eff * gamma_eff

        lmux_eff = p.lambda_mux_base * mu_x_scale * mu_thermal
        lmuy_eff = p.lambda_muy_base * mu_y_scale * mu_thermal

        # Pure lateral Fy0
        cy = t.PCY1
        camber_f_y = smax(1.0 - t.PDY3 * gamma_sq, 0.25, s["eps_camber_f"])
        mu_y = (
            (t.PDY1 + t.PDY2 * dfz)
            * (1.0 + t.PPY3 * dpi + t.PPY4 * dpi * dpi)
            * camber_f_y
            * lmuy_eff
        )
        dy = mu_y * fz_pos
        shy = side * (t.PHY1 + t.PHY2 * dfz) + t.PHY3 * gamma_eff
        svy = side * fz_pos * (t.PVY1 + t.PVY2 * dfz) + fz_pos * (t.PVY3 + t.PVY4 * dfz) * gamma_eff
        alpha_y = alpha + shy
        kya = (
            (kya_scale * p.lambda_kya_base)
            * t.PKY1
            * t.fnomin
            * (1.0 + t.PPY1 * dpi)
            * (1.0 - t.PKY3 * abs_gamma)
            * ca.sin(2.0 * ca.atan(fz_pos / (t.PKY2 * t.fnomin * (1.0 + t.PPY2 * dpi) + 1e-4)))
        )
        by = kya / (cy * dy + 1e-4)
        ey_raw = (t.PEY1 + t.PEY2 * dfz) * (
            1.0 + t.PEY5 * gamma_sq - (t.PEY3 + t.PEY4 * gamma_eff) * ssign(alpha_y, s["eps_sign_slip"])
        )
        ey = sclip(ey_raw, -10.0, 1.0, s["eps_e_clip"])
        y = by * alpha_y
        fy0 = dy * ca.sin(cy * ca.atan(y - ey * (y - ca.atan(y)))) + svy

        # Pure longitudinal Fx0
        cx = t.PCX1
        camber_f_x = smax(1.0 - t.PDX3 * gamma_sq, 0.25, s["eps_camber_f"])
        mu_x = (
            (t.PDX1 + t.PDX2 * dfz)
            * (1.0 + t.PPX3 * dpi + t.PPX4 * dpi * dpi)
            * camber_f_x
            * lmux_eff
        )
        dx = mu_x * fz_pos
        kx = kappa + t.PHX1 + t.PHX2 * dfz
        svx = fz_pos * (t.PVX1 + t.PVX2 * dfz)
        kxk = (
            fz_pos
            * (t.PKX1 + t.PKX2 * dfz)
            * ca.exp(t.PKX3 * dfz)
            * (1.0 + t.PPX1 * dpi + t.PPX2 * dpi * dpi)
        )
        bx = kxk / (cx * dx + 1e-4)
        ex_raw = (t.PEX1 + t.PEX2 * dfz + t.PEX3 * dfz * dfz) * (
            1.0 - t.PEX4 * ssign(kx, s["eps_sign_slip"])
        )
        ex = sclip(ex_raw, -10.0, 1.0, s["eps_e_clip"])
        x = bx * kx
        fx0 = dx * ca.sin(cx * ca.atan(x - ex * (x - ca.atan(x)))) + svx

        # Combined slip weighting
        bxa = (t.RBX1 + t.RBX3 * gamma_sq) * ca.cos(ca.atan(t.RBX2 * kappa))
        exa = sclip(t.REX1 + t.REX2 * dfz, -10.0, 1.0, s["eps_e_clip"])
        gxa_den = smax(self._shape_cos(bxa, t.RCX1, exa, t.RHX1), 1e-4, 1e-5)
        gxa = smax(self._shape_cos(bxa, t.RCX1, exa, alpha + t.RHX1) / gxa_den, 0.0, s["eps_g_floor"])

        byk = (t.RBY1 + t.RBY4 * gamma_sq) * ca.cos(ca.atan(t.RBY2 * (alpha - t.RBY3)))
        eyk = sclip(t.REY1 + t.REY2 * dfz, -10.0, 1.0, s["eps_e_clip"])
        shyk = t.RHY1 + t.RHY2 * dfz
        gyk_den = smax(self._shape_cos(byk, t.RCY1, eyk, shyk), 1e-4, 1e-5)
        gyk = smax(self._shape_cos(byk, t.RCY1, eyk, kappa + shyk) / gyk_den, 0.0, s["eps_g_floor"])

        dvyk = (
            mu_y
            * fz_pos
            * (t.RVY1 + t.RVY2 * dfz + t.RVY3 * gamma_eff)
            * ca.cos(ca.atan(t.RVY4 * alpha))
        )
        svyk = dvyk * ca.sin(t.RVY5 * ca.atan(t.RVY6 * kappa))

        fx = gxa * fx0
        fy = gyk * fy0 + svyk

        # Pneumatic trail & self-aligning torque Mz
        sht = t.QHZ1 + t.QHZ2 * dfz + (t.QHZ3 + t.QHZ4 * dfz) * gamma_eff
        alpha_t = alpha + sht
        kx_eq = (kxk / (kya + 1e-3)) * kappa
        alpha_t_mag = ca.sqrt(alpha_t * alpha_t + kx_eq * kx_eq + s["eps_alpha_eq_sq"])
        alpha_t_signed = ssign(alpha_t, s["eps_sign_slip"]) * alpha_t_mag
        dt_t = (
            (fz_pos / t.fnomin)
            * t.r0
            * (t.QDZ1 + t.QDZ2 * dfz)
            * (1.0 + t.PPZ1 * dpi)
            * (1.0 + t.QDZ3 * abs_gamma + t.QDZ4 * gamma_sq)
        )
        ct = t.QCZ1
        bt = (t.QBZ1 + t.QBZ2 * dfz + t.QBZ3 * dfz * dfz) * (
            1.0 + t.QBZ4 * gamma_eff + t.QBZ5 * abs_gamma
        )
        t_arg = bt * alpha_t_mag
        et_raw = (t.QEZ1 + t.QEZ2 * dfz + t.QEZ3 * dfz * dfz) * (
            1.0 + (t.QEZ4 + t.QEZ5 * gamma_eff) * (2.0 / math.pi) * ca.atan(bt * ct * alpha_t_signed)
        )
        et = sclip(et_raw, -10.0, 1.0, s["eps_e_clip"])
        trail = dt_t * ca.cos(ct * ca.atan(t_arg - et * (t_arg - ca.atan(t_arg)))) * ca.cos(alpha)
        mz = -trail * (fy - svyk)
        return fx, fy, mz

    def eval_dynamics_symbolic(
        self,
        vx: Any,
        vy: Any,
        wz: Any,
        alpha_f_state: Any,
        alpha_r_state: Any,
        delta_cmd: Any,
        ax_cmd_drive: Any,
        ax_lt: Any,
        ay_lt: Any,
        t_tire_4: Any,
        theta: Any,
    ) -> Dict[str, Any]:
        """Legacy 5-state interface wrapping the full 13-state physics with equilibrium roll/wheel/brake states."""
        p = self.params
        h_rc_cg_approx = 0.05
        k_phi_approx = 36000.0
        phi_eq = (p.sprung_mass * ay_lt * max(p.h_sprung_cg - h_rc_cg_approx, 0.05)) / max(
            k_phi_approx - p.sprung_mass * p.gravity * 0.2, 1000.0
        )
        vx_s = smax(vx, 0.5, 0.1)
        w_eq = ca.vertcat(
            vx_s / p.wheel_radius,
            vx_s / p.wheel_radius,
            vx_s / p.wheel_radius,
            vx_s / p.wheel_radius,
        )
        f_brk = spos(-p.mass * ax_cmd_drive, 20.0)
        p_brk_eq = sclip(f_brk / max(p.f_brk_max_n, 100.0), 0.0, 1.5, 0.01)
        return self.eval_dynamics_symbolic_full(
            vx=vx,
            vy=vy,
            wz=wz,
            alpha_f_state=alpha_f_state,
            alpha_r_state=alpha_r_state,
            phi=phi_eq,
            phi_dot=0.0,
            theta_pitch=0.0,
            theta_dot=0.0,
            omega_4=w_eq,
            p_brk_2=ca.vertcat(p_brk_eq, p_brk_eq),
            delta_cmd=delta_cmd,
            thr_or_ax=ax_cmd_drive,
            brk_cmd=0.0,
            trq_limit_nm=p.default_trq_limit_nm,
            pedal_mode=0.0,
            t_tire_4=t_tire_4,
            theta=theta,
        )

    def eval_dynamics_symbolic_full(
        self,
        vx: Any,
        vy: Any,
        wz: Any,
        alpha_f_state: Any,
        alpha_r_state: Any,
        phi: Any,
        phi_dot: Any,
        theta_pitch: Any,
        theta_dot: Any,
        omega_4: Any,
        p_brk_2: Any,
        delta_cmd: Any,
        thr_or_ax: Any,
        brk_cmd: Any,
        trq_limit_nm: Any,
        pedal_mode: Any,
        t_tire_4: Any,
        theta: Any,
    ) -> Dict[str, Any]:
        """
        Evaluate full 13-state 4-corner forces, wheel spin + LSD, 2nd-order roll ODE,
        asymmetric hydraulic brakes, and 6-DOF IMU body accelerations (ax_imu, ay_imu).
        """
        p = self.params
        s = self.smoothing

        mu_x_scale = theta[0]
        mu_y_scale = theta[1]
        kya_scale = theta[2]
        camber_scale = theta[3]
        h_cg = theta[4]
        i_zz = theta[5]
        cl_a = theta[6]
        cd_a = theta[7]
        c_damp_scale = theta[8]
        k_steer_comp = theta[9]
        sigma_y = theta[10]

        # 1. Aerodynamics (coast drag applied in Step 4b when off-throttle/off-brake)
        v_sq = vx * vx + vy * vy
        speed = ca.sqrt(v_sq + s["eps_speed_ms"] ** 2)
        q_dyn = 0.5 * p.air_density * v_sq
        f_drag_x = -0.5 * p.air_density * cd_a * speed * vx
        f_drag_y = -0.5 * p.air_density * cd_a * speed * vy
        f_down_f = q_dyn * cl_a * p.aero_balance_front
        f_down_r = q_dyn * cl_a * (1.0 - p.aero_balance_front)
        thr_in = sclip(thr_or_ax, 0.0, 1.0, 1e-3)
        brk_in = sclip(brk_cmd, 0.0, 1.0, 1e-3)
        off_thr = 0.5 * (1.0 - ca.tanh((thr_in - 0.03) / 0.015))
        off_brk = 0.5 * (1.0 - ca.tanh((brk_in - 0.03) / 0.015))
        spd_gate = 0.5 * (1.0 + ca.tanh((vx - 1.0) / 0.3))
        f_coast_x = 0.0

        # 2. Static loads & baseline suspension roll stiffness / damping
        mg = p.mass * p.gravity
        fz_f_stat = mg * (p.b_cog / p.wheelbase)
        fz_r_stat = mg * (p.a_cog / p.wheelbase)
        m_s = p.sprung_mass
        m_u_f = 2.0 * p.unsprung_mass_front
        m_u_r = 2.0 * p.unsprung_mass_rear
        h_s = p.h_sprung_cg + (h_cg - p.h_cg)

        if self.use_3d_kinematics and self.kin is not None:
            st_f = self.kin.static_summary["front"]
            st_r = self.kin.static_summary["rear"]
            mr_sp_f0 = st_f["mr_spring"]
            mr_sp_r0 = st_r["mr_spring"]
            kw_f0 = p.k_spring_f * (mr_sp_f0 ** 2)
            kw_r0 = p.k_spring_r * (mr_sp_r0 ** 2)
            karb_f0 = p.k_ubar_f_nm_rad * (st_f["mr_arb_rad_per_m"] ** 2)
            karb_r0 = p.k_ubar_r_nm_rad * (st_r["mr_arb_rad_per_m"] ** 2)
            h_rc_f0 = st_f["roll_center_height_mm"] * 1e-3
            h_rc_r0 = st_r["roll_center_height_mm"] * 1e-3
            ad_0 = st_f["anti_dive_pct_at_70pct_bb"] * 0.01
            as_0 = st_r["anti_squat_pct_rwd"] * 0.01
        else:
            mr_sp_f0 = p.motion_ratio_front
            mr_sp_r0 = p.motion_ratio_rear
            kw_f0 = p.k_spring_f * (mr_sp_f0 ** 2)
            kw_r0 = p.k_spring_r * (mr_sp_r0 ** 2)
            karb_f0 = 332.8
            karb_r0 = 3718.0
            h_rc_f0 = 0.040
            h_rc_r0 = 0.06028
            ad_0 = 0.52
            as_0 = 0.45

        ktot_f0 = ((kw_f0 + 2.0 * karb_f0) * p.k_tire_z_f) / (kw_f0 + 2.0 * karb_f0 + p.k_tire_z_f)
        ktot_r0 = ((kw_r0 + 2.0 * karb_r0) * p.k_tire_z_r) / (kw_r0 + 2.0 * karb_r0 + p.k_tire_z_r)
        k_phi_f0 = 0.5 * p.track_front * p.track_front * ktot_f0
        k_phi_r0 = 0.5 * p.track_rear * p.track_rear * ktot_r0
        c_phi_f0 = 0.5 * p.track_front * p.track_front * (p.c_damp_f * mr_sp_f0 * mr_sp_f0) * c_damp_scale
        c_phi_r0 = 0.5 * p.track_rear * p.track_rear * (p.c_damp_r * mr_sp_r0 * mr_sp_r0) * c_damp_scale

        # 3. Helper to evaluate 4-wheel kinematics, slips, and MF6.2 forces for given (fz_4, re_4, deltas_4, gammas_4)
        vx_safe = smax(vx, 1.5, 0.3)
        v_slip_eps = max(p.slip_regularization_speed, 0.25)

        def _eval_tires(fz_vec: Any, re_vec: Any, d_list: List[Any], g_list: List[Any]) -> Dict[str, Any]:
            alpha_kin_l = []
            v_wx_l = []
            kap_l = []
            fx_w_l = []
            fy_w_l = []
            mz_w_l = []
            for idx_w in range(4):
                v_ix = vx - wz * self.y_w[idx_w]
                v_iy = vy + wz * self.x_w[idx_w]
                cd = ca.cos(d_list[idx_w])
                sd = ca.sin(d_list[idx_w])
                v_wx = v_ix * cd + v_iy * sd
                v_wy = -v_ix * sd + v_iy * cd
                u_den = smax(sabs(v_wx, 0.2), v_slip_eps, 0.2)
                alpha_kin_i = -ca.atan2(v_wy, u_den)
                alpha_kin_l.append(alpha_kin_i)
                v_wx_l.append(v_wx)

            alpha_f_kin_v = 0.5 * (alpha_kin_l[0] + alpha_kin_l[1])
            alpha_r_kin_v = 0.5 * (alpha_kin_l[2] + alpha_kin_l[3])
            d_af = alpha_f_state - alpha_f_kin_v
            d_ar = alpha_r_state - alpha_r_kin_v
            alp_eff = [
                alpha_kin_l[0] + d_af,
                alpha_kin_l[1] + d_af,
                alpha_kin_l[2] + d_ar,
                alpha_kin_l[3] + d_ar,
            ]

            fx_b_tot = 0.0
            fy_b_tot = 0.0
            mz_b_tot = 0.0
            for idx_w in range(4):
                u_den = smax(sabs(v_wx_l[idx_w], 0.2), v_slip_eps, 0.2)
                # Dynamic longitudinal slip ratio from rotational state omega_i and effective radius r_e_i
                kap_i = (omega_4[idx_w] * re_vec[idx_w] - v_wx_l[idx_w]) / u_den
                mu_th_i = thermal_grip_multiplier_smooth(t_tire_4[idx_w]) if self.use_thermal_coupling else 1.0
                fx_i, fy_i, mz_i = self.eval_tire_mf62_symbolic(
                    kappa=kap_i,
                    alpha=alp_eff[idx_w],
                    fz=fz_vec[idx_w],
                    gamma=g_list[idx_w],
                    side=self.side_sign[idx_w],
                    mu_x_scale=mu_x_scale,
                    mu_y_scale=mu_y_scale,
                    kya_scale=kya_scale,
                    camber_scale=camber_scale,
                    mu_thermal=mu_th_i,
                )
                cd = ca.cos(d_list[idx_w])
                sd = ca.sin(d_list[idx_w])
                fx_b = fx_i * cd - fy_i * sd
                fy_b = fx_i * sd + fy_i * cd
                fx_b_tot = fx_b_tot + fx_b
                fy_b_tot = fy_b_tot + fy_b
                mz_b_tot = mz_b_tot + (self.x_w[idx_w] * fy_b - self.y_w[idx_w] * fx_b) + mz_i
                fx_w_l.append(fx_i)
                fy_w_l.append(fy_i)
                mz_w_l.append(mz_i)
                kap_l.append(kap_i)

            return {
                "fx_b_tot": fx_b_tot,
                "fy_b_tot": fy_b_tot,
                "mz_b_tot": mz_b_tot,
                "fx_w": fx_w_l,
                "fy_w": fy_w_l,
                "mz_w": mz_w_l,
                "kappa": kap_l,
                "alphas": alp_eff,
                "alpha_f_kin": alpha_f_kin_v,
                "alpha_r_kin": alpha_r_kin_v,
            }

        def _compute_re(fz_vec: Any) -> Any:
            r0 = p.wheel_radius
            c_re = p.tire_effective_radius_coeff
            kz_arr = [p.k_tire_z_f, p.k_tire_z_f, p.k_tire_z_r, p.k_tire_z_r]
            re_l = []
            for idx_w in range(4):
                fz_pos = spos(fz_vec[idx_w], s["eps_fz_n"])
                rho_i = smin(fz_pos / max(kz_arr[idx_w], 1.0), 0.5 * r0, 0.005)
                re_l.append(r0 - c_re * rho_i)
            return ca.vertcat(*re_l)

        # Pass 1: estimate longitudinal & lateral load transfer from static/aero + elastic roll state (phi, phi_dot)
        fz_f0_tot = spos(fz_f_stat + f_down_f, s["eps_fz_n"])
        fz_r0_tot = spos(fz_r_stat + f_down_r, s["eps_fz_n"])
        dfz_lat0_f = sclip((k_phi_f0 * phi + c_phi_f0 * phi_dot) / p.track_front, -0.5 * fz_f0_tot, 0.5 * fz_f0_tot, s["eps_fz_n"])
        dfz_lat0_r = sclip((k_phi_r0 * phi + c_phi_r0 * phi_dot) / p.track_rear, -0.5 * fz_r0_tot, 0.5 * fz_r0_tot, s["eps_fz_n"])
        fz0 = ca.vertcat(
            spos(0.5 * fz_f0_tot - dfz_lat0_f, s["eps_fz_n"]),
            spos(0.5 * fz_f0_tot + dfz_lat0_f, s["eps_fz_n"]),
            spos(0.5 * fz_r0_tot - dfz_lat0_r, s["eps_fz_n"]),
            spos(0.5 * fz_r0_tot + dfz_lat0_r, s["eps_fz_n"]),
        )
        re0 = _compute_re(fz0)
        delta_clamped = sclip(delta_cmd, -0.48, 0.48, 1e-3)
        d0_l = [delta_clamped, delta_clamped, 0.0, 0.0]
        g0_l = [math.radians(-0.5) - phi, math.radians(0.5) - phi, math.radians(-1.0) - phi, math.radians(1.0) - phi]
        t_pass1 = _eval_tires(fz0, re0, d0_l, g0_l)
        ax_est = (t_pass1["fx_b_tot"] + f_drag_x + f_coast_x) / p.mass
        ay_est = (t_pass1["fy_b_tot"] + f_drag_y) / p.mass

        # Full longitudinal load transfer + pitch heave + roll bump -> 3D B-Spline lookup
        dfz_long = (p.mass * ax_est * h_cg) / p.wheelbase
        fz_f_tot = spos(fz_f_stat - dfz_long + f_down_f, s["eps_fz_n"])
        fz_r_tot = spos(fz_r_stat + dfz_long + f_down_r, s["eps_fz_n"])

        k_heave_f = (kw_f0 * p.k_tire_z_f) / max(kw_f0 + p.k_tire_z_f, 1.0)
        k_heave_r = (kw_r0 * p.k_tire_z_r) / max(kw_r0 + p.k_tire_z_r, 1.0)
        z_heave_mean = 0.5 * ((0.5 * f_down_f) / max(k_heave_f, 1000.0) + (0.5 * f_down_r) / max(k_heave_r, 1000.0))
        z_heave_f = z_heave_mean + p.a_cog * theta_pitch
        z_heave_r = z_heave_mean - p.b_cog * theta_pitch

        z_fl = sclip(z_heave_f - 0.5 * p.track_front * phi, -0.036, 0.036, 1e-3)
        z_fr = sclip(z_heave_f + 0.5 * p.track_front * phi, -0.036, 0.036, 1e-3)
        z_rl = sclip(z_heave_r - 0.5 * p.track_rear * phi, -0.036, 0.036, 1e-3)
        z_rr = sclip(z_heave_r + 0.5 * p.track_rear * phi, -0.036, 0.036, 1e-3)

        if self.use_3d_kinematics and self.kin is not None:
            d_rack0 = sclip(self.kin.rack_from_mean_steer_m(delta_clamped), -0.042, 0.042, 1e-4)
            mr_sp_f = 0.5 * (self.kin.fl_mr_spring(z_fl, d_rack0) + self.kin.fr_mr_spring(z_fr, d_rack0))
            mr_sp_r = 0.5 * (self.kin.rear_mr_spring(z_rl) + self.kin.rear_mr_spring(z_rr))
            mr_arb_f = 0.5 * (self.kin.fl_mr_arb_rad_m(z_fl, d_rack0) + self.kin.fr_mr_arb_rad_m(z_fr, d_rack0))
            mr_arb_r = 0.5 * (self.kin.rear_mr_arb_rad_m(z_rl) + self.kin.rear_mr_arb_rad_m(z_rr))
            h_rc_f = 0.5 * (self.kin.fl_rc_z_m(z_fl, d_rack0) + self.kin.fr_rc_z_m(z_fr, d_rack0))
            h_rc_r = 0.5 * (self.kin.rear_rc_z_m(z_rl) + self.kin.rear_rc_z_m(z_rr))
            trail_mech_f = 0.5 * (
                self.kin.fl_mech_trail_mm(z_fl, d_rack0) + self.kin.fl_mech_trail_mm(z_fr, -d_rack0)
            ) * 1e-3

            kw_f = p.k_spring_f * mr_sp_f * mr_sp_f
            kw_r = p.k_spring_r * mr_sp_r * mr_sp_r
            karb_f = p.k_ubar_f_nm_rad * mr_arb_f * mr_arb_f
            karb_r = p.k_ubar_r_nm_rad * mr_arb_r * mr_arb_r

            ktot_f = ((kw_f + 2.0 * karb_f) * p.k_tire_z_f) / (kw_f + 2.0 * karb_f + p.k_tire_z_f)
            ktot_r = ((kw_r + 2.0 * karb_r) * p.k_tire_z_r) / (kw_r + 2.0 * karb_r + p.k_tire_z_r)
            k_phi_f = 0.5 * p.track_front * p.track_front * ktot_f
            k_phi_r = 0.5 * p.track_rear * p.track_rear * ktot_r
            c_phi_f = 0.5 * p.track_front * p.track_front * (p.c_damp_f * mr_sp_f * mr_sp_f) * c_damp_scale
            c_phi_r = 0.5 * p.track_rear * p.track_rear * (p.c_damp_r * mr_sp_r * mr_sp_r) * c_damp_scale
        else:
            h_rc_f = h_rc_f0
            h_rc_r = h_rc_r0
            k_phi_f = k_phi_f0
            k_phi_r = k_phi_r0
            c_phi_f = c_phi_f0
            c_phi_r = c_phi_r0
            trail_mech_f = 0.013

        k_phi_tot = k_phi_f + k_phi_r
        c_phi_tot = c_phi_f + c_phi_r
        h_rc_cg = h_rc_f + (h_rc_r - h_rc_f) * (p.a_cog / p.wheelbase)
        h_roll_arm = smax(h_s - h_rc_cg, 0.01, 1e-4)

        dfz_lat_f_raw = (
            (k_phi_f * phi + c_phi_f * phi_dot) / p.track_front
            + (m_s * (p.b_cog / p.wheelbase) * ay_est * h_rc_f) / p.track_front
            + (m_u_f * ay_est * p.wheel_radius) / p.track_front
        )
        dfz_lat_r_raw = (
            (k_phi_r * phi + c_phi_r * phi_dot) / p.track_rear
            + (m_s * (p.a_cog / p.wheelbase) * ay_est * h_rc_r) / p.track_rear
            + (m_u_r * ay_est * p.wheel_radius) / p.track_rear
        )
        dfz_lat_f = sclip(dfz_lat_f_raw, -0.5 * fz_f_tot, 0.5 * fz_f_tot, s["eps_fz_n"])
        dfz_lat_r = sclip(dfz_lat_r_raw, -0.5 * fz_r_tot, 0.5 * fz_r_tot, s["eps_fz_n"])

        fz = ca.vertcat(
            spos(0.5 * fz_f_tot - dfz_lat_f, s["eps_fz_n"]),
            spos(0.5 * fz_f_tot + dfz_lat_f, s["eps_fz_n"]),
            spos(0.5 * fz_r_tot - dfz_lat_r, s["eps_fz_n"]),
            spos(0.5 * fz_r_tot + dfz_lat_r, s["eps_fz_n"]),
        )
        re_w = _compute_re(fz)

        # Steering compliance + 3D Ackermann / camber (per-wheel kingpin torque matching SuspensionSystem.gd)
        fy_f_wheel_est = 0.5 * p.mass * (p.b_cog / p.wheelbase) * ay_est
        tau_steer_est = fy_f_wheel_est * (trail_mech_f + 0.015)
        delta_comp = sclip(tau_steer_est / smax(k_steer_comp, 1000.0, 50.0), -0.06, 0.06, 1e-4)
        delta_eff = sclip(delta_cmd - delta_comp, -0.48, 0.48, 1e-3)

        if self.use_3d_kinematics and self.kin is not None:
            d_rack = sclip(self.kin.rack_from_mean_steer_m(delta_eff), -0.042, 0.042, 1e-4)
            delta_fl = self.kin.fl_steer_rad(z_fl, d_rack)
            delta_fr = self.kin.fr_steer_rad(z_fr, d_rack)
            delta_rl = -self.kin.rear_toe_rad(z_rl)
            delta_rr = self.kin.rear_toe_rad(z_rr)
            g_fl = self.kin.fl_camber_rad(z_fl, d_rack) - phi
            g_fr = -self.kin.fr_camber_rad(z_fr, d_rack) - phi
            g_rl = self.kin.rear_camber_rad(z_rl) - phi
            g_rr = -self.kin.rear_camber_rad(z_rr) - phi
        else:
            ack_k = -0.1
            delta_fl = delta_eff * (1.0 + ack_k * 0.1 * delta_eff)
            delta_fr = delta_eff * (1.0 - ack_k * 0.1 * delta_eff)
            delta_rl = 0.0
            delta_rr = 0.0
            cam_f0 = math.radians(-2.1)
            cam_r0 = math.radians(-1.4)
            g_fl = cam_f0 - phi
            g_fr = -cam_f0 - phi
            g_rl = cam_r0 - phi
            g_rr = -cam_r0 - phi

        deltas = [delta_fl, delta_fr, delta_rl, delta_rr]
        gammas = [g_fl, g_fr, g_rl, g_rr]

        # Pass 2: exact 4-corner MF6.2 forces with converged fz, effective radii re_w, and dynamic omega_i
        t_out = _eval_tires(fz, re_w, deltas, gammas)
        fz_nom = 0.25 * p.mass * p.gravity
        fz_f_avg = 0.5 * (fz[0] + fz[1])
        fz_r_avg = 0.5 * (fz[2] + fz[3])
        sig_y_f = smax(sigma_y * ca.power(smax(fz_f_avg / max(fz_nom, 100.0), 0.15, 0.05), p.sigma_fz_gamma), 0.02, 0.005)
        sig_y_r = smax(sigma_y * ca.power(smax(fz_r_avg / max(fz_nom, 100.0), 0.15, 0.05), p.sigma_fz_gamma), 0.02, 0.005)
        alpha_f_dot = (vx_safe / sig_y_f) * (t_out["alpha_f_kin"] - alpha_f_state)
        alpha_r_dot = (vx_safe / sig_y_r) * (t_out["alpha_r_kin"] - alpha_r_state)

        c_yaw_eff = 18.0 * (c_damp_scale - 1.0)
        mz_body_tot = t_out["mz_b_tot"] - c_yaw_eff * wz
        fx_tot = t_out["fx_b_tot"] + f_drag_x + f_coast_x
        fy_tot = t_out["fy_b_tot"] + f_drag_y

        ax_body = fx_tot / p.mass
        ay_body = fy_tot / p.mass

        # Rigid-body planar accelerations
        vx_dot = ax_body + wz * vy
        vy_dot = ay_body - wz * vx
        wz_dot = mz_body_tot / smax(i_zz, 20.0, 1.0)

        # 2nd-order roll ODE: I_xx * phi_ddot + c_phi * phi_dot + (k_phi - m_s*g*h_roll)*phi = m_s * ay * h_roll
        phi_ddot = (
            m_s * ay_body * h_roll_arm
            - c_phi_tot * phi_dot
            - (k_phi_tot - m_s * p.gravity * h_roll_arm) * phi
        ) / smax(p.i_xx, 2.0, 0.2)

        # 2nd-order pitch ODE: I_yy * theta_ddot + c_theta * theta_dot + (k_theta - m_s*g*h_s)*theta = -m_s * ax * h_s * (1 - anti) + tau_aero
        k_theta = 2.0 * k_heave_f * (p.a_cog ** 2) + 2.0 * k_heave_r * (p.b_cog ** 2)
        cw_f0 = p.c_damp_f * (mr_sp_f0 ** 2) * c_damp_scale
        cw_r0 = p.c_damp_r * (mr_sp_r0 ** 2) * c_damp_scale
        c_theta = 2.0 * cw_f0 * (p.a_cog ** 2) + 2.0 * cw_r0 * (p.b_cog ** 2)
        w_brk_p = 0.5 * (1.0 - ca.tanh(ax_body / 0.5))
        anti_pitch_eff = w_brk_p * (0.5 * ad_0) + (1.0 - w_brk_p) * (0.5 * as_0)
        tau_aero_pitch = f_down_f * p.a_cog - f_down_r * p.b_cog
        theta_ddot = (
            -m_s * ax_body * h_s * (1.0 - anti_pitch_eff)
            + tau_aero_pitch
            - c_theta * theta_dot
            - (k_theta - m_s * p.gravity * h_s) * theta_pitch
        ) / smax(p.i_yy, 5.0, 0.5)

        # Asymmetric hydraulic brake pressure dynamics + FSE BSPD + piston deadband
        bspd_cut = 0.5 * (1.0 + ca.tanh((thr_in - 0.25) / 0.02)) * 0.5 * (1.0 + ca.tanh((brk_in - 0.25) / 0.02))
        thr_eff = thr_in * (1.0 - bspd_cut)

        db = max(p.brake_deadband, 0.0)
        p_brk_tgt_pedal = sclip(spos(brk_in - db, 0.004) / max(1.0 - db, 1e-3), 0.0, 1.0, 1e-3)
        f_cmd_ax = p.mass * thr_or_ax
        p_brk_tgt_ax = sclip(spos(-f_cmd_ax, 20.0) / max(p.f_brk_max_n, 100.0), 0.0, 1.5, 0.01)
        p_brk_tgt = pedal_mode * p_brk_tgt_pedal + (1.0 - pedal_mode) * p_brk_tgt_ax

        tau_app = max(p.brake_tau_apply_s, 1e-3)
        tau_rel = max(p.brake_tau_release_s, 1e-3)
        p_brk_dots = []
        for idx_a in range(2):
            dp = p_brk_tgt - p_brk_2[idx_a]
            w_app = 0.5 * (1.0 + ca.tanh(dp / 0.02))
            tau_a = w_app * tau_app + (1.0 - w_app) * tau_rel
            p_brk_dots.append(dp / tau_a)

        # Drivetrain torque + mechanical rear LSD + wheel spin dynamics (I_w_eff * d(omega)/dt)
        w_r_avg = smax(0.5 * (omega_4[2] + omega_4[3]), 1.0, 0.2)
        t_motor_max_w = 2.0 * p.motor_peak_torque * p.gear_ratio * p.drivetrain_efficiency
        t_pwr_w = (p.power_limit_watts * p.drivetrain_efficiency) / w_r_avg
        t_avail_w = smin(t_motor_max_w, t_pwr_w, 20.0)
        trq_sc = sclip(trq_limit_nm / max(p.default_trq_limit_nm, 1.0), 0.2, 1.5, 0.02)

        t_liftoff = -2.0 * p.lift_off_regen_nm * p.gear_ratio * p.drivetrain_efficiency * off_thr * off_brk * spd_gate
        w_r_avg_abs = 0.5 * (sabs(omega_4[2], 0.2) + sabs(omega_4[3], 0.2))
        f_coast_eff = off_thr * off_brk * spd_gate * p.f_coast_n + spd_gate * p.driveline_viscous_nms * w_r_avg_abs
        t_coast_rear = -f_coast_eff * (0.5 * (re_w[2] + re_w[3])) * ssign(vx, 0.3)
        thr_shaped = ca.power(spos(thr_eff, 1e-6), p.throttle_gamma)
        t_in_pedal = thr_shaped * t_avail_w * trq_sc + t_liftoff + t_coast_rear
        t_in_ax = spos(f_cmd_ax, 20.0) * (0.5 * (re_w[2] + re_w[3]))
        t_in_rear = pedal_mode * t_in_pedal + (1.0 - pedal_mode) * t_in_ax

        d_omega_r = omega_4[2] - omega_4[3]
        w_drv_lsd = 0.5 * (1.0 + ca.tanh(t_in_rear / 5.0))
        k_ramp = w_drv_lsd * p.lsd_ramp_drive + (1.0 - w_drv_lsd) * p.lsd_ramp_coast
        t_lock = ca.tanh(d_omega_r / max(p.lsd_omega_eps, 1e-3)) * (
            p.lsd_preload_nm + k_ramp * sabs(t_in_rear, 1.0)
        )
        t_drv_4 = [0.0, 0.0, 0.5 * t_in_rear - 0.5 * t_lock, 0.5 * t_in_rear + 0.5 * t_lock]

        f_brk_f_ax = p.f_brk_max_n * p.brake_bias_front * p_brk_2[0]
        f_brk_r_ax = p.f_brk_max_n * (1.0 - p.brake_bias_front) * p_brk_2[1]
        f_brk_corner = [0.5 * f_brk_f_ax, 0.5 * f_brk_f_ax, 0.5 * f_brk_r_ax, 0.5 * f_brk_r_ax]
        i_w_eff_4 = [p.wheel_assembly_inertia, p.wheel_assembly_inertia, p.wheel_inertia_rear_eff, p.wheel_inertia_rear_eff]

        omega_dots = []
        for idx_w in range(4):
            sgn_w = ssign(omega_4[idx_w], 0.4)
            t_brk_w = f_brk_corner[idx_w] * re_w[idx_w] * sgn_w
            t_rr_w = p.rolling_resistance_coeff * fz[idx_w] * re_w[idx_w] * sgn_w
            net_w_trq = t_drv_4[idx_w] - t_brk_w - t_out["fx_w"][idx_w] * re_w[idx_w] - t_rr_w
            omega_dots.append(net_w_trq / max(i_w_eff_4[idx_w], 1e-4))

        # 6-DOF IMU body specific accelerations: gravity projection (+g sin(phi), -g sin(theta)) + lever arm r_IMU
        ax_cg_spec = ax_body * ca.cos(theta_pitch) - p.gravity * ca.sin(theta_pitch)
        ay_cg_spec = ay_body * ca.cos(phi) + p.gravity * ca.cos(theta_pitch) * ca.sin(phi)
        rx, ry, rz = p.imu_lever_arm_m
        wxr_x = theta_dot * rz - wz * ry
        wxr_y = wz * rx - phi_dot * rz
        wxr_z = phi_dot * ry - theta_dot * rx
        cent_x = theta_dot * wxr_z - wz * wxr_y
        cent_y = wz * wxr_x - phi_dot * wxr_z
        tang_x = theta_ddot * rz - wz_dot * ry
        tang_y = wz_dot * rx - phi_ddot * rz
        ax_imu = ax_cg_spec + tang_x + cent_x
        ay_imu = ay_cg_spec + tang_y + cent_y

        return {
            "vx_dot": vx_dot,
            "vy_dot": vy_dot,
            "wz_dot": wz_dot,
            "alpha_f_dot": alpha_f_dot,
            "alpha_r_dot": alpha_r_dot,
            "phi_dot": phi_dot,
            "phi_ddot": phi_ddot,
            "theta_dot": theta_dot,
            "theta_ddot": theta_ddot,
            "omega_dots": ca.vertcat(*omega_dots),
            "p_brk_dots": ca.vertcat(*p_brk_dots),
            "ax": ax_body,
            "ay": ay_body,
            "ax_imu": ax_imu,
            "ay_imu": ay_imu,
            "mz": mz_body_tot,
            "fz": fz,
            "phi": phi,
            "z_w": ca.vertcat(z_fl, z_fr, z_rl, z_rr),
            "deltas": ca.vertcat(*deltas),
            "gammas": ca.vertcat(*gammas),
            "fx_w": ca.vertcat(*t_out["fx_w"]),
            "fy_w": ca.vertcat(*t_out["fy_w"]),
            "kappa": ca.vertcat(*t_out["kappa"]),
            "alphas": ca.vertcat(*t_out["alphas"]),
            "re_w": re_w,
            "lltd_elastic": k_phi_f / smax(k_phi_tot, 1.0, 0.1),
        }

    def _build_casadi_functions(self) -> None:
        """Compile CasADi MX functions for 15-state RK4 simulation and legacy 5-state callers."""
        # Full 15-state graph:
        # x15 = [vx, vy, wz, alpha_f, alpha_r, phi, phi_dot, theta_pitch, theta_dot, omega_fl, omega_fr, omega_rl, omega_rr, p_brk_f, p_brk_r]
        # u5  = [delta_cmd, thr_or_ax, brk_cmd, trq_limit_nm, pedal_mode]
        x15 = ca.MX.sym("x15", 15)
        u5 = ca.MX.sym("u5", 5)
        t4 = ca.MX.sym("t_tire", 4)
        th = ca.MX.sym("theta", len(SYSID_PARAM_NAMES))

        res_full = self.eval_dynamics_symbolic_full(
            vx=x15[0], vy=x15[1], wz=x15[2],
            alpha_f_state=x15[3], alpha_r_state=x15[4],
            phi=x15[5], phi_dot=x15[6],
            theta_pitch=x15[7], theta_dot=x15[8],
            omega_4=x15[9:13], p_brk_2=x15[13:15],
            delta_cmd=u5[0], thr_or_ax=u5[1], brk_cmd=u5[2],
            trq_limit_nm=u5[3], pedal_mode=u5[4],
            t_tire_4=t4, theta=th,
        )
        xdot15 = ca.vertcat(
            res_full["vx_dot"], res_full["vy_dot"], res_full["wz_dot"],
            res_full["alpha_f_dot"], res_full["alpha_r_dot"],
            res_full["phi_dot"], res_full["phi_ddot"],
            res_full["theta_dot"], res_full["theta_ddot"],
            res_full["omega_dots"], res_full["p_brk_dots"],
        )
        y_obs6 = ca.vertcat(
            res_full["ax"], res_full["ay"], res_full["mz"],
            res_full["phi"], res_full["ax_imu"], res_full["ay_imu"],
        )

        self.fn_ode_full = ca.Function(
            "ter26_ode_full",
            [x15, u5, t4, th],
            [xdot15, y_obs6],
            ["x", "u", "t_tire", "theta"],
            ["xdot", "y_obs"],
        )
        self.fn_full_diag_full = ca.Function(
            "ter26_full_diag_15",
            [x15, u5, t4, th],
            [
                xdot15, res_full["ax"], res_full["ay"], res_full["mz"], res_full["phi"],
                res_full["fz"], res_full["z_w"], res_full["deltas"], res_full["gammas"],
                res_full["fx_w"], res_full["fy_w"], res_full["kappa"], res_full["alphas"],
                res_full["lltd_elastic"], res_full["ax_imu"], res_full["ay_imu"], res_full["re_w"],
            ],
        )

        # Single RK4 substep function (invoked n_sub times for unconditional stability of stiff wheel spin, roll & pitch)
        h_sym = ca.MX.sym("h")
        k1_f, y1_f = self.fn_ode_full(x15, u5, t4, th)
        k2_f, _ = self.fn_ode_full(x15 + 0.5 * h_sym * k1_f, u5, t4, th)
        k3_f, _ = self.fn_ode_full(x15 + 0.5 * h_sym * k2_f, u5, t4, th)
        k4_f, _ = self.fn_ode_full(x15 + h_sym * k3_f, u5, t4, th)
        x_sub = x15 + (h_sym / 6.0) * (k1_f + 2.0 * k2_f + 2.0 * k3_f + k4_f)
        self._fn_rk4_sub_15 = ca.Function(
            "ter26_rk4_sub_15", [x15, u5, t4, th, h_sym], [x_sub, y1_f]
        )

        dt = ca.MX.sym("dt")
        n_sub = 16
        h_step = dt / float(n_sub)
        x_cur = x15
        y_first = y1_f
        for idx_sub in range(n_sub):
            x_cur, y_tmp = self._fn_rk4_sub_15(x_cur, u5, t4, th, h_step)
            if idx_sub == 0:
                y_first = y_tmp
        self.fn_rk4_full = ca.Function(
            "ter26_rk4_full",
            [x15, u5, t4, th, dt],
            [x_cur, y_first],
            ["x", "u", "t_tire", "theta", "dt"],
            ["x_next", "y_obs"],
        )

        # Backward-compatible 5-state graph for legacy callers (fn_ode, fn_rk4)
        x = ca.MX.sym("x", 5)
        u = ca.MX.sym("u", 4)
        res = self.eval_dynamics_symbolic(
            vx=x[0], vy=x[1], wz=x[2],
            alpha_f_state=x[3], alpha_r_state=x[4],
            delta_cmd=u[0], ax_cmd_drive=u[1], ax_lt=u[2], ay_lt=u[3],
            t_tire_4=t4, theta=th,
        )
        xdot = ca.vertcat(
            res["vx_dot"], res["vy_dot"], res["wz_dot"],
            res["alpha_f_dot"], res["alpha_r_dot"],
        )
        y_obs = ca.vertcat(res["ax"], res["ay"], res["mz"], res["phi"])
        self.fn_ode = ca.Function(
            "ter26_ode", [x, u, t4, th], [xdot, y_obs],
            ["x", "u", "t_tire", "theta"], ["xdot", "y_obs"],
        )
        self.fn_full_diag = ca.Function(
            "ter26_full_diag", [x, u, t4, th],
            [
                xdot, res["ax"], res["ay"], res["mz"], res["phi"],
                res["fz"], res["z_w"], res["deltas"], res["gammas"],
                res["fx_w"], res["fy_w"], res["kappa"], res["alphas"],
                res["lltd_elastic"],
            ],
        )

        def _step_alpha_exact(x_in: Any, u_in: Any, th_in: Any, dt_in: Any) -> Tuple[Any, Any]:
            vx_s = smax(x_in[0], 1.5, 0.3)
            sig_y = smax(th_in[10], 0.03, 0.005)
            decay = ca.exp(-dt_in * vx_s / sig_y)
            v_f_y = x_in[1] + self.params.a_cog * x_in[2]
            v_r_y = x_in[1] - self.params.b_cog * x_in[2]
            af_kin = u_in[0] - ca.atan2(v_f_y, vx_s)
            ar_kin = -ca.atan2(v_r_y, vx_s)
            af_next = af_kin + (x_in[3] - af_kin) * decay
            ar_next = ar_kin + (x_in[4] - ar_kin) * decay
            return af_next, ar_next

        k1, y1 = self.fn_ode(x, u, t4, th)
        af_half, ar_half = _step_alpha_exact(x, u, th, 0.5 * dt)
        x2 = ca.vertcat(x[0:3] + 0.5 * dt * k1[0:3], af_half, ar_half)
        k2, _ = self.fn_ode(x2, u, t4, th)
        x3 = ca.vertcat(x[0:3] + 0.5 * dt * k2[0:3], af_half, ar_half)
        k3, _ = self.fn_ode(x3, u, t4, th)
        af_full, ar_full = _step_alpha_exact(x, u, th, dt)
        x4 = ca.vertcat(x[0:3] + dt * k3[0:3], af_full, ar_full)
        k4, _ = self.fn_ode(x4, u, t4, th)
        x_next = ca.vertcat(
            x[0:3] + (dt / 6.0) * (k1[0:3] + 2.0 * k2[0:3] + 2.0 * k3[0:3] + k4[0:3]),
            af_full, ar_full,
        )
        self.fn_rk4 = ca.Function(
            "ter26_rk4", [x, u, t4, th, dt], [x_next, y1],
            ["x", "u", "t_tire", "theta", "dt"], ["x_next", "y_obs"],
        )

    def map_pedals_to_ax_cmd(
        self,
        vx_ms: float,
        throttle: float,
        brake: float,
        trq_limit_nm: float = 120.0,
    ) -> float:
        """Map conditioned telemetry pedals (throttle, brake, trq_limit_nm) to net longitudinal cmd [m/s^2]."""
        p = self.params
        v_safe = max(vx_ms, 0.5)
        omega_w = v_safe / p.wheel_radius
        t_wheel_max_pwr = (p.power_limit_watts * p.drivetrain_efficiency) / max(omega_w, 1.0)
        t_wheel_cmd = min(2.0 * p.motor_peak_torque * p.gear_ratio * p.drivetrain_efficiency, t_wheel_max_pwr)
        trq_scale = min(max(trq_limit_nm / max(p.default_trq_limit_nm, 1.0), 0.2), 1.5)
        # FSE BSPD / APPS-BPPS plausibility + smooth coasting + viscous driveline drag
        bspd_cut = (brake > 0.25) and (throttle > 0.25)
        thr_eff = 0.0 if bspd_cut else float(np.clip(throttle, 0.0, 1.0))
        thr_shaped = thr_eff ** p.throttle_gamma if thr_eff > 0.0 else 0.0
        brk_c = float(np.clip(brake, 0.0, 1.0))
        brk_eff = max(brk_c - p.brake_deadband, 0.0) / max(1.0 - p.brake_deadband, 1e-3)
        f_drive = thr_shaped * (t_wheel_cmd * trq_scale) / p.wheel_radius
        f_brake = brk_eff * p.f_brk_max_n
        off_thr = float(np.clip(1.0 - thr_eff / 0.06, 0.0, 1.0))
        off_brk = float(np.clip(1.0 - brk_c / 0.06, 0.0, 1.0))
        spd_gate = float(np.clip((vx_ms - 0.5) / 1.0, 0.0, 1.0))
        f_coast = off_thr * off_brk * spd_gate * p.f_coast_n + spd_gate * p.driveline_viscous_nms * omega_w
        return (f_drive - f_brake - f_coast) / p.mass

    def map_pedals_to_ax_cmd_array(
        self,
        vx_ms: np.ndarray,
        throttle: np.ndarray,
        brake: np.ndarray,
        trq_limit_nm: np.ndarray,
    ) -> np.ndarray:
        """Vectorized pedal-to-longitudinal-command mapping [m/s^2]."""
        p = self.params
        v_safe = np.maximum(vx_ms, 0.5)
        omega_w = v_safe / p.wheel_radius
        t_wheel_max_pwr = (p.power_limit_watts * p.drivetrain_efficiency) / np.maximum(omega_w, 1.0)
        t_wheel_nom = 2.0 * p.motor_peak_torque * p.gear_ratio * p.drivetrain_efficiency
        t_wheel_cmd = np.minimum(t_wheel_nom, t_wheel_max_pwr)
        trq_scale = np.clip(trq_limit_nm / max(p.default_trq_limit_nm, 1.0), 0.2, 1.5)
        thr_c = np.clip(throttle, 0.0, 1.0)
        brk_c = np.clip(brake, 0.0, 1.0)
        thr_eff = np.where((thr_c > 0.25) & (brk_c > 0.25), 0.0, thr_c)
        thr_shaped = np.power(np.maximum(thr_eff, 0.0), p.throttle_gamma)
        brk_eff = np.clip((brk_c - p.brake_deadband) / max(1.0 - p.brake_deadband, 1e-3), 0.0, 1.0)
        f_drive = thr_shaped * (t_wheel_cmd * trq_scale) / p.wheel_radius
        f_brake = brk_eff * p.f_brk_max_n
        off_thr = np.clip(1.0 - thr_eff / 0.06, 0.0, 1.0)
        off_brk = np.clip(1.0 - brk_c / 0.06, 0.0, 1.0)
        spd_gate = np.clip((vx_ms - 0.5) / 1.0, 0.0, 1.0)
        f_coast = off_thr * off_brk * spd_gate * p.f_coast_n + spd_gate * p.driveline_viscous_nms * omega_w
        return (f_drive - f_brake - f_coast) / p.mass

    def simulate_trajectory(
        self,
        t_s: np.ndarray,
        delta_rad: np.ndarray,
        ax_cmd_drive: np.ndarray,
        vx_meas: np.ndarray,
        wz_meas: np.ndarray,
        t_tire_4: Optional[np.ndarray] = None,
        theta: Optional[Union[Dict[str, float], np.ndarray]] = None,
        horizon_reset_s: float = 0.0,
        horizon_observer_tau_s: float = 0.0,
        use_measured_vx: bool = False,
        throttle: Optional[np.ndarray] = None,
        brake: Optional[np.ndarray] = None,
        trq_limit_nm: Optional[np.ndarray] = None,
        omega_init: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Forward-simulate the 15-state TeR26 model along a telemetry time series using sub-stepped RK4.
        States: [vx, vy, wz, alpha_f, alpha_r, phi, phi_dot, theta_pitch, theta_dot, omega_fl, omega_fr, omega_rl, omega_rr, p_brk_f, p_brk_r].
        """
        n = len(t_s)
        if theta is None:
            th_vec = theta_dict_to_vec(default_sysid_theta(self.params))
        elif isinstance(theta, dict):
            th_vec = theta_dict_to_vec(theta)
        else:
            th_vec = np.asarray(theta, dtype=np.float64)

        if t_tire_4 is None:
            t4_arr = np.full((n, 4), 55.0, dtype=np.float64)
        else:
            t4_arr = np.asarray(t_tire_4, dtype=np.float64)

        pedal_mode = (throttle is not None) and (brake is not None)
        thr_arr = np.asarray(throttle, dtype=np.float64) if throttle is not None else np.zeros(n, dtype=np.float64)
        brk_arr = np.asarray(brake, dtype=np.float64) if brake is not None else np.zeros(n, dtype=np.float64)
        trq_arr = (
            np.asarray(trq_limit_nm, dtype=np.float64)
            if trq_limit_nm is not None
            else np.full(n, self.params.default_trq_limit_nm, dtype=np.float64)
        )
        omega_meas_arr = np.asarray(omega_init, dtype=np.float64) if omega_init is not None else None

        vx_sim = np.zeros(n, dtype=np.float64)
        vy_sim = np.zeros(n, dtype=np.float64)
        wz_sim = np.zeros(n, dtype=np.float64)
        ax_sim = np.zeros(n, dtype=np.float64)
        ay_sim = np.zeros(n, dtype=np.float64)
        ax_imu = np.zeros(n, dtype=np.float64)
        ay_imu = np.zeros(n, dtype=np.float64)
        phi_sim = np.zeros(n, dtype=np.float64)
        phi_dot_sim = np.zeros(n, dtype=np.float64)
        fz_sim = np.zeros((n, 4), dtype=np.float64)
        zw_sim = np.zeros((n, 4), dtype=np.float64)
        kappa_sim = np.zeros((n, 4), dtype=np.float64)
        fx_w_sim = np.zeros((n, 4), dtype=np.float64)
        fy_w_sim = np.zeros((n, 4), dtype=np.float64)
        alphas_sim = np.zeros((n, 4), dtype=np.float64)
        omega_sim = np.zeros((n, 4), dtype=np.float64)
        wheel_rpm_sim = np.zeros((n, 4), dtype=np.float64)
        re_sim = np.zeros((n, 4), dtype=np.float64)
        p_brk_sim = np.zeros((n, 2), dtype=np.float64)

        def _make_init_state(idx: int) -> np.ndarray:
            v0 = max(float(vx_meas[idx]), 0.5)
            w_z0 = float(wz_meas[idx])
            if omega_meas_arr is not None:
                w4 = np.maximum(omega_meas_arr[idx], 0.0)
            else:
                w4 = np.maximum((v0 - w_z0 * self.y_w) / self.params.wheel_radius, 0.0)
            return np.array(
                [v0, 0.0, w_z0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(w4[0]), float(w4[1]), float(w4[2]), float(w4[3]), 0.0, 0.0],
                dtype=np.float64,
            )

        x_curr = _make_init_state(0)
        last_reset_t = float(t_s[0])

        for k in range(n):
            if horizon_reset_s > 0.0 and (float(t_s[k]) - last_reset_t) >= horizon_reset_s:
                x_curr = _make_init_state(k)
                last_reset_t = float(t_s[k])
            if use_measured_vx:
                x_curr[0] = max(float(vx_meas[k]), 0.5)

            if pedal_mode:
                u_k = np.array([float(delta_rad[k]), float(thr_arr[k]), float(brk_arr[k]), float(trq_arr[k]), 1.0], dtype=np.float64)
            else:
                u_k = np.array([float(delta_rad[k]), float(ax_cmd_drive[k]), 0.0, self.params.default_trq_limit_nm, 0.0], dtype=np.float64)
            t4_k = t4_arr[k]

            diag = self.fn_full_diag_full(x_curr, u_k, t4_k, th_vec)
            ax_k = float(diag[1])
            ay_k = float(diag[2])
            phi_k = float(diag[4])
            fz_k = np.asarray(diag[5], dtype=np.float64).ravel()
            zw_k = np.asarray(diag[6], dtype=np.float64).ravel()
            fx_wk = np.asarray(diag[9], dtype=np.float64).ravel()
            fy_wk = np.asarray(diag[10], dtype=np.float64).ravel()
            kap_k = np.asarray(diag[11], dtype=np.float64).ravel()
            alp_k = np.asarray(diag[12], dtype=np.float64).ravel()
            ax_imu_k = float(diag[14])
            ay_imu_k = float(diag[15])
            re_k = np.asarray(diag[16], dtype=np.float64).ravel()

            vx_sim[k] = x_curr[0]
            vy_sim[k] = x_curr[1]
            wz_sim[k] = x_curr[2]
            ax_sim[k] = ax_k
            ay_sim[k] = ay_k
            ax_imu[k] = ax_imu_k
            ay_imu[k] = ay_imu_k
            phi_sim[k] = phi_k
            phi_dot_sim[k] = x_curr[6]
            fz_sim[k] = fz_k
            zw_sim[k] = zw_k
            fx_w_sim[k] = fx_wk
            fy_w_sim[k] = fy_wk
            kappa_sim[k] = kap_k
            alphas_sim[k] = alp_k
            omega_sim[k] = x_curr[9:13]
            wheel_rpm_sim[k] = x_curr[9:13] * (60.0 / (2.0 * math.pi))
            re_sim[k] = re_k
            p_brk_sim[k] = x_curr[13:15]

            if k + 1 < n:
                dt_k = float(t_s[k + 1] - t_s[k])
                if dt_k <= 0.0 or dt_k > 0.25:
                    x_curr = _make_init_state(k + 1)
                    last_reset_t = float(t_s[k + 1])
                else:
                    x_next, _ = self.fn_rk4_full(x_curr, u_k, t4_k, th_vec, dt_k)
                    x_curr = np.asarray(x_next, dtype=np.float64).ravel()
                    if horizon_observer_tau_s > 0.0:
                        alpha_h = 1.0 - math.exp(-dt_k / horizon_observer_tau_s)
                        x_curr[0] += (max(float(vx_meas[k + 1]), 0.5) - x_curr[0]) * alpha_h
                    x_curr[0] = float(np.clip(x_curr[0], 0.5, 45.0))
                    x_curr[1] = float(np.clip(x_curr[1], -10.0, 10.0))
                    x_curr[2] = float(np.clip(x_curr[2], -4.0, 4.0))
                    x_curr[3] = float(np.clip(x_curr[3], -0.45, 0.45))
                    x_curr[4] = float(np.clip(x_curr[4], -0.45, 0.45))
                    x_curr[5] = float(np.clip(x_curr[5], -0.25, 0.25))
                    x_curr[6] = float(np.clip(x_curr[6], -3.0, 3.0))
                    x_curr[7] = float(np.clip(x_curr[7], -0.15, 0.15))
                    x_curr[8] = float(np.clip(x_curr[8], -3.0, 3.0))
                    x_curr[9:13] = np.clip(x_curr[9:13], 0.0, 300.0)
                    x_curr[13:15] = np.clip(x_curr[13:15], 0.0, 1.5)

        return {
            "vx_sim": vx_sim,
            "vy_sim": vy_sim,
            "wz_sim": wz_sim,
            "ax_sim": ax_sim,
            "ay_sim": ay_sim,
            "ax_cg_sim": ax_sim,
            "ay_cg_sim": ay_sim,
            "ax_imu": ax_imu,
            "ay_imu": ay_imu,
            "phi_sim": phi_sim,
            "phi_dot_sim": phi_dot_sim,
            "fz_sim": fz_sim,
            "zw_sim": zw_sim,
            "fx_w_sim": fx_w_sim,
            "fy_w_sim": fy_w_sim,
            "kappa_sim": kappa_sim,
            "alphas_sim": alphas_sim,
            "omega_sim": omega_sim,
            "wheel_rpm_sim": wheel_rpm_sim,
            "re_sim": re_sim,
            "p_brk_sim": p_brk_sim,
        }


def _self_test() -> None:
    print("[TeR26HighFidelityCasADi] Running self-test (15-state 3D kinematics + C^2 derivatives)...", flush=True)
    model = TeR26HighFidelityCasADi(use_3d_kinematics=True, use_thermal_coupling=True)
    th0 = theta_dict_to_vec(default_sysid_theta(model.params))
    w0 = 15.0 / model.params.wheel_radius
    x0 = np.array([15.0, -0.2, 0.8, 0.05, 0.04, 0.02, 0.0, 0.0, 0.0, w0, w0, w0 + 1.0, w0 - 1.0, 0.0, 0.0], dtype=np.float64)
    u0 = np.array([math.radians(6.0), 0.5, 0.0, 120.0, 1.0], dtype=np.float64)
    t4 = np.array([58.0, 62.0, 60.0, 65.0], dtype=np.float64)

    xdot, yobs = model.fn_ode_full(x0, u0, t4, th0)
    print(
        f"  ODE eval (15-state): ax={float(yobs[0]):.3f}, ay={float(yobs[1]):.3f}, "
        f"ax_imu={float(yobs[4]):.3f}, ay_imu={float(yobs[5]):.3f}, Mz={float(yobs[2]):.2f}",
        flush=True,
    )

    x_s = ca.MX.sym("x15", 15)
    u_s = ca.MX.sym("u5", 5)
    t_s = ca.MX.sym("t4", 4)
    th_s = ca.MX.sym("th", len(SYSID_PARAM_NAMES))
    _, y_s = model.fn_ode_full(x_s, u_s, t_s, th_s)
    cost = y_s[4] ** 2 + y_s[5] ** 2 + 1e-4 * y_s[2] ** 2
    jac_fn = ca.Function("jac_th", [x_s, u_s, t_s, th_s], [ca.jacobian(cost, th_s)])
    hes_fn = ca.Function("hes_th", [x_s, u_s, t_s, th_s], [ca.hessian(cost, th_s)[0]])
    j_val = np.asarray(jac_fn(x0, u0, t4, th0), dtype=np.float64)
    h_val = np.asarray(hes_fn(x0, u0, t4, th0), dtype=np.float64)
    assert np.all(np.isfinite(j_val)), "Non-finite Jacobian!"
    assert np.all(np.isfinite(h_val)), "Non-finite Hessian!"
    print(f"  C^2 Jacobian & Hessian wrt 11 SysID params: PASS (||J||={np.linalg.norm(j_val):.3e}, ||H||={np.linalg.norm(h_val):.3e})", flush=True)

    t_arr = np.arange(0.0, 2.0, 0.01)
    del_arr = np.radians(5.0) * np.sin(2.0 * np.pi * 0.5 * t_arr)
    ax_arr = np.full_like(t_arr, 1.0)
    vx_arr = np.full_like(t_arr, 14.0)
    wz_arr = np.zeros_like(t_arr)
    sim = model.simulate_trajectory(t_arr, del_arr, ax_arr, vx_arr, wz_arr)
    assert np.all(np.isfinite(sim["ax_imu"])) and np.all(np.isfinite(sim["omega_sim"])), "Non-finite trajectory!"
    print(
        f"  2.0s sine-steer sim: max |ay|={np.max(np.abs(sim['ay_sim'])):.2f} m/s^2, "
        f"max |ay_imu|={np.max(np.abs(sim['ay_imu'])):.2f} m/s^2, max |wz|={np.max(np.abs(sim['wz_sim'])):.3f} rad/s, "
        f"min Fz={np.min(sim['fz_sim']):.1f} N",
        flush=True,
    )
    print("[TeR26HighFidelityCasADi] Self-test PASSED.", flush=True)


if __name__ == "__main__":
    _self_test()

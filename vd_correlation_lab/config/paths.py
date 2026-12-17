#!/usr/bin/env python3
"""
Centralized repository path configuration and executable discovery for
Tecnun eRacing Vehicle Dynamics (`vd_correlation_lab`).

All paths are derived dynamically from `Path(__file__).resolve()` so that
every script, benchmark, test, and Godot probe works regardless of working
directory or host machine layout.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Core repository roots & decoupled environment resolution
# ---------------------------------------------------------------------------
CONFIG_DIR: Path = Path(__file__).resolve().parent
VD_LAB_DIR: Path = CONFIG_DIR.parent
REPO_ROOT: Path = VD_LAB_DIR.parent


def _resolve_env_path(var_name: str, default: Path) -> Path:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return default.resolve()
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()


VEHICLES_DIR: Path = _resolve_env_path("VEHICLES_DIR", REPO_ROOT / "vehicles")
DATASETS_DIR: Path = _resolve_env_path("DATASETS_DIR", REPO_ROOT.parent / "datasets")
GODOT_REPO_PATH: Path = _resolve_env_path("GODOT_REPO_PATH", REPO_ROOT.parent / "vehicle-dynamics")

# ---------------------------------------------------------------------------
# Data directories
# ---------------------------------------------------------------------------
DATA_DIR: Path = (REPO_ROOT / "data") if (REPO_ROOT / "data").is_dir() else DATASETS_DIR
TTC_TIRE_DIR: Path = DATA_DIR / "ttc_tire" if (DATA_DIR / "ttc_tire").is_dir() else DATASETS_DIR / "ttc"
TELEMETRY_TER26_DIR: Path = (
    DATA_DIR / "telemetry_ter26" if (DATA_DIR / "telemetry_ter26").is_dir() else DATASETS_DIR / "telemetry" / "ter26"
)
TRACKS_DATA_DIR: Path = DATA_DIR / "tracks" if (DATA_DIR / "tracks").is_dir() else DATASETS_DIR / "tracks"

RAW_BAGS_DIR: Path = TELEMETRY_TER26_DIR / "raw_bags"
KINEMATICS_SOURCE_DIR: Path = TELEMETRY_TER26_DIR / "kinematics_source"
PROCESSED_DIR: Path = TELEMETRY_TER26_DIR / "processed"

TER26_GROUND_TRUTH_PARQUET: Path = PROCESSED_DIR / "ter26_clean_ground_truth.parquet"
TER26_GROUND_TRUTH_CSV: Path = PROCESSED_DIR / "ter26_clean_ground_truth.csv"

# ---------------------------------------------------------------------------
# SSOT Vehicle Configs & Optional Sibling Godot Repo (MirenaSim)
# ---------------------------------------------------------------------------
MIRENA_SIM_DIR: Path = GODOT_REPO_PATH / "src" / "mirena_sim"
VEHICLES_CONFIG_DIR: Path = VEHICLES_DIR
TER26_CONFIG_DIR: Path = VEHICLES_DIR / "ter26_rwd"
TER27_CONFIG_DIR: Path = VEHICLES_DIR / "ter27_4wd"
SHARED_TIRES_DIR: Path = (
    (VEHICLES_DIR / "_shared_tires")
    if (VEHICLES_DIR / "_shared_tires").is_dir()
    else (MIRENA_SIM_DIR / "Scenes" / "Vehicle" / "Dynamics" / "Tires" / "MF62")
)
MF62_DIR: Path = SHARED_TIRES_DIR
TESTS_DIR: Path = REPO_ROOT / "tests"

# ---------------------------------------------------------------------------
# vd_correlation_lab domain packages
# ---------------------------------------------------------------------------
MODELS_DIR: Path = VD_LAB_DIR / "models"
VEHICLE_14DOF_DIR: Path = MODELS_DIR / "vehicle_14dof"
TIRE_MF62_PINN_DIR: Path = MODELS_DIR / "tire_mf62_pinn"
KINEMATICS_DIR: Path = MODELS_DIR / "kinematics"

CONTROL_DIR: Path = VD_LAB_DIR / "control"
TORQUE_VECTORING_DIR: Path = CONTROL_DIR / "torque_vectoring"
SKIDPAD_CONTROL_DIR: Path = CONTROL_DIR / "skidpad"
SENSORS_EKF_DIR: Path = CONTROL_DIR / "sensors_ekf"
HUMAN_CONTROLS_DIR: Path = CONTROL_DIR / "human_controls"

OPTIMIZATION_DIR: Path = VD_LAB_DIR / "optimization"
LAP_TIME_SIM_DIR: Path = OPTIMIZATION_DIR / "lap_time_sim"
SKIDPAD_OPT_DIR: Path = OPTIMIZATION_DIR / "skidpad"
TRACKSIDE_SETUP_DIR: Path = OPTIMIZATION_DIR / "trackside_setup"

ANALYSIS_DIR: Path = VD_LAB_DIR / "analysis"
BENCHMARKS_DIR: Path = ANALYSIS_DIR / "benchmarks"
VALIDATION_VAULT_TOOLS_DIR: Path = ANALYSIS_DIR / "validation_vault"
VISUALIZATION_DIR: Path = ANALYSIS_DIR / "visualization"

CODEGEN_DIR: Path = VD_LAB_DIR / "codegen"
LAB_TESTS_DIR: Path = VD_LAB_DIR / "tests"
DBC_PATH: Path = VD_LAB_DIR / "dbc" / "TER.dbc"
VEHICLES_LAB_DIR: Path = VD_LAB_DIR / "vehicles"

# Aliases for compatibility with internal scripts
CORE_DIR: Path = VEHICLE_14DOF_DIR
TELEMETRY_DIR: Path = SENSORS_EKF_DIR
CORRELATION_DIR: Path = BENCHMARKS_DIR
VIZ_DIR: Path = VISUALIZATION_DIR
LTS_DIR: Path = LAP_TIME_SIM_DIR
YMD_DIR: Path = BENCHMARKS_DIR

RESULTS_DIR: Path = VD_LAB_DIR / "results"
CASADI_SUITE_DIR: Path = RESULTS_DIR / "casadi_suite"
TER26_CORR_DIR: Path = RESULTS_DIR / "ter26_extended_correlation"
LTS_RESULTS_DIR: Path = RESULTS_DIR / "lts"
YMD_RESULTS_DIR: Path = RESULTS_DIR / "ymd"
TV_OPT_RESULTS_DIR: Path = RESULTS_DIR / "tv_ocp"

# ---------------------------------------------------------------------------
# Outputs & Validation Vault (10 structured output folders)
# ---------------------------------------------------------------------------
OUTPUTS_DIR: Path = REPO_ROOT / "outputs"
DIL_SESSIONS_DIR: Path = OUTPUTS_DIR / "dil_sessions"
CASADI_CACHE_DIR: Path = OUTPUTS_DIR / "casadi_cache"
VAULT_DIR: Path = OUTPUTS_DIR / "validation_vault"
VALIDATION_VAULT_ROOT: Path = VAULT_DIR

VAULT_01_TER26: Path = VAULT_DIR / "01_ter26_sim_to_real"
VAULT_02_MANEUVERS: Path = VAULT_DIR / "02_ter27_maneuvers_and_handling"
VAULT_03_TV_MAPS: Path = VAULT_DIR / "03_ter27_torque_vectoring_and_maps"
VAULT_04_FULL_LAP: Path = VAULT_DIR / "04_ter27_full_lap_and_endurance"
VAULT_05_TIRES_THERMAL: Path = VAULT_DIR / "05_tires_and_thermal_analysis"
VAULT_06_KINEMATICS_FEA: Path = VAULT_DIR / "06_suspension_kinematics_and_fea"
VAULT_07_DESIGN_POINTS: Path = VAULT_DIR / "07_design_tradeoffs_and_fs_points"
VAULT_08_CODEGEN_PARITY: Path = VAULT_DIR / "08_codegen_sil_and_godot_parity"
VAULT_09_SKIDPAD_DEEP_DIVE: Path = VAULT_DIR / "09_ter27_skidpad_deep_dive"
VAULT_10_DIL_SENSOR_REALISM: Path = VAULT_DIR / "10_ter27_dil_and_sensor_realism"

VAULT_DIRS: Dict[str, Path] = {
    "01": VAULT_01_TER26,
    "02": VAULT_02_MANEUVERS,
    "03": VAULT_03_TV_MAPS,
    "04": VAULT_04_FULL_LAP,
    "05": VAULT_05_TIRES_THERMAL,
    "06": VAULT_06_KINEMATICS_FEA,
    "07": VAULT_07_DESIGN_POINTS,
    "08": VAULT_08_CODEGEN_PARITY,
    "09": VAULT_09_SKIDPAD_DEEP_DIVE,
    "10": VAULT_10_DIL_SENSOR_REALISM,
}


# ---------------------------------------------------------------------------
# Executable discovery (Godot 4 & Python venv)
# ---------------------------------------------------------------------------
def discover_godot_bin() -> Path:
    """Locate the Godot 4 headless executable."""
    env_bin = os.environ.get("GODOT_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.exists():
            return p

    which_bin = shutil.which("godot") or shutil.which("godot4")
    if which_bin:
        return Path(which_bin)

    candidates = [
        Path.home() / ".gemini" / "antigravity" / "bin" / "godot",
        Path("/usr/local/bin/godot"),
        Path("/usr/bin/godot"),
        Path("/usr/bin/godot4"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    return candidates[0]


def discover_python_bin() -> Path:
    """Locate the project_gp_env Python 3 interpreter (with CasADi/SciPy/Matplotlib)."""
    env_bin = os.environ.get("PROJECT_GP_PYTHON", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.exists():
            return p

    candidates = [
        Path.home() / "project_gp_env" / "bin" / "python3",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    return Path(sys.executable)


GODOT_BIN: Path = discover_godot_bin()
PYTHON_BIN: Path = discover_python_bin()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_vault_dirs() -> Dict[str, Path]:
    """Ensure all 10 Validation Vault output directories exist and return them."""
    for path in VAULT_DIRS.values():
        path.mkdir(parents=True, exist_ok=True)
    return dict(VAULT_DIRS)


def resolve_raw_bags_dir() -> Path:
    """Return `data/telemetry_ter26/raw_bags` if populated, falling back to `bags/real_bags`."""
    if RAW_BAGS_DIR.exists() and any(RAW_BAGS_DIR.glob("*.log")):
        return RAW_BAGS_DIR
    legacy = REPO_ROOT / "bags" / "real_bags"
    if legacy.exists():
        return legacy
    return RAW_BAGS_DIR


def resolve_ter26_ground_truth(ext: str = "parquet") -> Path:
    """Resolve `ter26_clean_ground_truth.<ext>` from `data/telemetry_ter26/processed/` first."""
    filename = f"ter26_clean_ground_truth.{ext.lstrip('.')}"
    primary = PROCESSED_DIR / filename
    if primary.exists():
        return primary
    legacy = TER26_CORR_DIR / filename
    if legacy.exists():
        return legacy
    return primary


def ensure_repo_in_syspath(extra_dirs: Optional[tuple[Path, ...]] = None) -> None:
    """Insert REPO_ROOT and VD_LAB_DIR into `sys.path` if not already present."""
    dirs = [REPO_ROOT, VD_LAB_DIR]
    if extra_dirs:
        dirs.extend(extra_dirs)
    for d in dirs:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)


def resolve_vehicle_config_dir(vehicle_id: str) -> Path:
    """Map legacy or canonical vehicle IDs to `Scenes/Vehicle/configs/<car_id>`."""
    vid = str(vehicle_id).strip().lower()
    if vid in ("ter26", "ter26_rwd", "rwd"):
        return TER26_CONFIG_DIR
    if vid in ("ter27", "ter27_4wd", "4wd"):
        return TER27_CONFIG_DIR
    return VEHICLES_CONFIG_DIR / vid


def load_mf62_dict(compound: str = "R20") -> Dict[str, Any]:
    """Load pure MF 6.2 coefficient dictionary from `MF62_DIR`."""
    comp = str(compound).strip().lower()
    if (SHARED_TIRES_DIR / "hoosier_16x7.5_10_r20.json").exists():
        fname = "hoosier_16x7.5_10_r25b.json" if "r25" in comp else "hoosier_16x7.5_10_r20.json"
        path = SHARED_TIRES_DIR / fname
    else:
        fname = "hoosier_16x7.5_10_r25b_mf62.json" if "r25" in comp else "hoosier_16x7.5_10_r20_mf62.json"
        path = MF62_DIR / fname
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data.get("mf62"), dict):
        mf = dict(data["mf62"])
        mf.setdefault("COMPOUND", "R25B" if "r25" in comp else "R20")
        return mf
    return data


def load_vehicle_legacy_view(vehicle_id: str) -> Dict[str, Dict[str, Any]]:
    """
    Build legacy-compatible config dicts (`vehicle`, `aero`, `powertrain`,
    `suspension`, `tires`, `brakes`, `tv_4wd_config`) from modular `configs/`
    or `Config/vehicles/`.
    """
    cfg_dir = resolve_vehicle_config_dir(vehicle_id)
    if not (cfg_dir / "chassis" / "vehicle.json").exists():
        tv_path = cfg_dir / "tv_4wd_config.json"
        return {
            "vehicle": json.loads((cfg_dir / "vehicle.json").read_text(encoding="utf-8")),
            "aero": json.loads((cfg_dir / "aero.json").read_text(encoding="utf-8")),
            "powertrain": json.loads((cfg_dir / "powertrain.json").read_text(encoding="utf-8")),
            "suspension": json.loads((cfg_dir / "suspension.json").read_text(encoding="utf-8")),
            "tires": json.loads((cfg_dir / "tires.json").read_text(encoding="utf-8")),
            "brakes": json.loads((cfg_dir / "brakes.json").read_text(encoding="utf-8")),
            "tv_4wd_config": json.loads(tv_path.read_text(encoding="utf-8")) if tv_path.exists() else {},
        }
    manifest = json.loads((cfg_dir / "manifest.json").read_text(encoding="utf-8"))
    ch = json.loads((cfg_dir / "chassis" / "vehicle.json").read_text(encoding="utf-8"))
    kin = json.loads((cfg_dir / "suspension" / "kinematics.json").read_text(encoding="utf-8"))
    sd = json.loads((cfg_dir / "suspension" / "springs_dampers.json").read_text(encoding="utf-8"))
    elasto_path = cfg_dir / "suspension" / "elastokinematics.json"
    elasto = json.loads(elasto_path.read_text(encoding="utf-8")) if elasto_path.exists() else {}
    pt = json.loads((cfg_dir / "powertrain" / "drivetrain.json").read_text(encoding="utf-8"))
    ecu = json.loads((cfg_dir / "powertrain" / "ecu_control.json").read_text(encoding="utf-8"))
    aero = json.loads((cfg_dir / "aero" / "aero_map.json").read_text(encoding="utf-8"))
    brakes = json.loads((cfg_dir / "brakes" / "brakes.json").read_text(encoding="utf-8"))

    veh_out = dict(ch)
    if "max_steer_angle" not in veh_out and "max_steer_angle_rad" in veh_out:
        veh_out["max_steer_angle"] = float(veh_out["max_steer_angle_rad"])
    if "fs_steer_wheel_max_deg" not in veh_out and "fs_steer_wheel_max_rad" in veh_out:
        veh_out["fs_steer_wheel_max_deg"] = math.degrees(float(veh_out["fs_steer_wheel_max_rad"]))

    ti = ch.get("tire_interface", {})
    default_comp = str(manifest.get("default_tire_compound", "hoosier_16x7.5_10_r20"))
    comp_short = "R25B" if "r25" in default_comp.lower() else "R20"
    tires_out: Dict[str, Any] = {
        "tire_compound": comp_short,
        "wheel_radius": float(ti.get("wheel_radius_m", 0.2032)),
        "wheel_inertia": float(ti.get("wheel_inertia_kgm2", 0.35)),
        "tire_vertical_stiffness": float(ti.get("tire_vertical_stiffness_n_m", 115000.0)),
        "tire_vertical_stiffness_front": float(ti.get("tire_vertical_stiffness_front_n_m", ti.get("tire_vertical_stiffness_n_m", 115000.0))),
        "tire_vertical_stiffness_rear": float(ti.get("tire_vertical_stiffness_rear_n_m", ti.get("tire_vertical_stiffness_n_m", 115000.0))),
        "rolling_resistance_coeff": float(ti.get("rolling_resistance_coeff", 0.015)),
        "slip_regularization_speed": float(ti.get("slip_regularization_speed_ms", 0.5)),
        "lambda_mux": float(ti.get("lambda_mux", 0.68)),
        "lambda_muy": float(ti.get("lambda_muy", 0.47)),
        "lambda_kya": float(ti.get("lambda_kya", 1.0)),
        "lambda_camber": float(ti.get("lambda_camber", 1.0)),
        "tire_relaxation_sigma_y": float(ti.get("tire_relaxation_sigma_y_m", 0.24)),
        "track_temp_c": float(ti.get("track_temp_c", 28.0)),
        "tire_initial_temp_c": float(ti.get("tire_initial_temp_c", 55.0)),
    }

    dig = sd.get("digressive_damper", {})
    bs = sd.get("bumpstop", {})

    def _tbl_rad_to_deg(tbl: Any) -> list:
        return [[float(r[0]), math.degrees(float(r[1]))] for r in (tbl or [])]

    susp_out: Dict[str, Any] = {
        "spring_stiffness_front": float(sd.get("spring_stiffness_front_n_m", 35000.0)),
        "spring_stiffness_rear": float(sd.get("spring_stiffness_rear_n_m", 48000.0)),
        "motion_ratio_front": float(sd.get("motion_ratio_front", 0.884956)),
        "motion_ratio_rear": float(sd.get("motion_ratio_rear", 0.884956)),
        "arb_stiffness_front": float(sd.get("arb_stiffness_front_n_m", 4500.0)),
        "arb_stiffness_rear": float(sd.get("arb_stiffness_rear_n_m", 5500.0)),
        "damping_compression_front": float(sd.get("damping_compression_front_ns_m", 2000.0)),
        "damping_relaxation_front": float(sd.get("damping_relaxation_front_ns_m", 3000.0)),
        "damping_compression_rear": float(sd.get("damping_compression_rear_ns_m", 2000.0)),
        "damping_relaxation_rear": float(sd.get("damping_relaxation_rear_ns_m", 3000.0)),
        "damper_knee_velocity": float(dig.get("knee_velocity_ms", 0.05)) if dig.get("enabled", True) else 0.0,
        "damper_comp_low": float(dig.get("comp_low_ns_m", 2600.0)),
        "damper_reb_low": float(dig.get("reb_low_ns_m", 3800.0)),
        "damper_comp_high": float(dig.get("comp_high_ns_m", 1100.0)),
        "damper_reb_high": float(dig.get("reb_high_ns_m", 1600.0)),
        "bumpstop_start_front": float(bs.get("start_front_m", 0.025)),
        "bumpstop_start_rear": float(bs.get("start_rear_m", 0.025)),
        "bumpstop_stiffness_front": float(bs.get("stiffness_front_n_m", 120000.0)),
        "bumpstop_stiffness_rear": float(bs.get("stiffness_rear_n_m", 150000.0)),
        "bumpstop_quadratic_front": float(bs.get("quadratic_front_n_m2", 2000000.0)),
        "bumpstop_quadratic_rear": float(bs.get("quadratic_rear_n_m2", 2500000.0)),
        "anti_dive_ratio_front": float(kin.get("anti_dive_ratio_front", 0.5)),
        "anti_squat_ratio_rear": float(kin.get("anti_squat_ratio_rear", 0.4)),
        "jacking_coeff_front": float(kin.get("jacking_coeff_front", 0.03)),
        "jacking_coeff_rear": float(kin.get("jacking_coeff_rear", 0.06)),
        "mechanical_trail_front": float(kin.get("mechanical_trail_front_m", 0.018)),
        "scrub_radius_front": float(kin.get("scrub_radius_front_m", 0.012)),
        "steering_compliance_stiffness_nm_rad": float(elasto.get("steering_compliance_stiffness_nm_rad", 9500.0)),
        "caster_angle_deg": math.degrees(float(kin.get("caster_angle_rad", math.radians(5.0)))),
        "kpi_angle_deg": math.degrees(float(kin.get("kpi_angle_rad", math.radians(10.0)))),
        "static_camber_front_deg": math.degrees(float(kin.get("static_camber_front_rad", math.radians(-2.0)))),
        "static_camber_rear_deg": math.degrees(float(kin.get("static_camber_rear_rad", math.radians(-1.5)))),
        "toe_front_deg": math.degrees(float(kin.get("static_toe_front_rad", 0.0))),
        "toe_rear_deg": math.degrees(float(kin.get("static_toe_rear_rad", 0.0))),
        "camber_table_front_deg": _tbl_rad_to_deg(kin.get("camber_table_front_rad")),
        "camber_table_rear_deg": _tbl_rad_to_deg(kin.get("camber_table_rear_rad")),
        "toe_table_front_deg": _tbl_rad_to_deg(kin.get("toe_table_front_rad")),
        "toe_table_rear_deg": _tbl_rad_to_deg(kin.get("toe_table_rear_rad")),
        "double_wishbone_kinematics": kin.get("double_wishbone_kinematics", {}),
    }

    return {
        "vehicle": veh_out,
        "aero": aero,
        "powertrain": pt,
        "suspension": susp_out,
        "tires": tires_out,
        "brakes": brakes,
        "tv_4wd_config": ecu,
    }

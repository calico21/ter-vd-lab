"""
Unit and integration tests for Universal Hybrid Tire Model (v2),
TeR26 Telemetry Hygiene, Legacy v1 Compatibility, and C99 Export.

Pure ASCII only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import casadi as ca
import numpy as np
import pandas as pd

from vd_correlation_lab.data_ingestion.ter26_log_cleaner import (
    swap_ir_tire_temp_channels,
)
from vd_correlation_lab.models.tire_mf62_pinn import (
    LegacyTireMF62PINN,
    TireConfig,
    TrackAdaptationHead,
    UniversalHybridTire,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_package_reorganization_and_configs_exist() -> None:
    tire_dir = REPO_ROOT / "vd_correlation_lab" / "models" / "tire_mf62_pinn"
    assert (tire_dir / "legacy" / "Training").is_dir()
    assert (tire_dir / "legacy" / "Validation").is_dir()
    assert (tire_dir / "Training").exists()
    assert (tire_dir / "Validation").exists()
    assert (tire_dir / "Validation" / "inference_benchmark.json").exists()

    for cfg_name in (
        "hoosier_16x75_10_r20.json",
        "hoosier_16x75_10_r25b.json",
        "generic_13in_fsae.json",
        "pinn_2x64_weights_r20.json",
        "pinn_2x64_weights_r25b.json",
    ):
        assert (tire_dir / "universal" / "configs" / cfg_name).is_file()


def test_ter26_hygiene_and_ir_swap() -> None:
    df_syn = pd.DataFrame(
        {
            "T_tire_fl_c": [45.0, 46.0],
            "T_tire_fr_c": [60.0, 61.0],
            "T_tire_rl_c": [50.0, 51.0],
            "T_tire_rr_c": [65.0, 66.0],
        }
    )
    swapped = swap_ir_tire_temp_channels(df_syn)
    assert np.allclose(swapped["T_tire_fl_c"], [45.0, 46.0])
    assert np.allclose(swapped["T_tire_fr_c"], [50.0, 51.0])
    assert np.allclose(swapped["T_tire_rl_c"], [60.0, 61.0])
    assert np.allclose(swapped["T_tire_rr_c"], [65.0, 66.0])

    corr_dir = REPO_ROOT / "data" / "telemetry_ter26_corrected"
    audit_path = corr_dir / "HYGIENE_AUDIT_REPORT.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["total_files_processed"] == 5
    assert audit["sanity_gates"]["all_gates_passed"] is True
    assert audit["ir_tire_temp_remap"]["swap_function_self_check_passed"] is True


def test_universal_physics_invariants_and_casadi_parity() -> None:
    tire = UniversalHybridTire(TireConfig.for_compound("R20"), use_pinn=True)

    # 1. C-infinity smoothed zero-load invariant: Fz = 0 => Fx, Fy, Mz, Mx, My < 0.01 N (mN residual from eps=0.5 N smoothing)
    z_out = tire.evaluate(kappa=0.12, alpha=0.15, fz_n=0.0, gamma=0.03, v_cx_ms=15.0)
    assert abs(float(z_out["Fx"])) < 0.01
    assert abs(float(z_out["Fy"])) < 0.01
    assert abs(float(z_out["Mz"])) < 0.01
    assert abs(float(z_out["Mx"])) < 0.01
    assert abs(float(z_out["My"])) < 0.01

    # 2. Dissipation passivity across combined-slip grid: Fx*v_sx + Fy*v_sy <= 0
    kk, aa = np.meshgrid(np.linspace(-0.25, 0.25, 17), np.linspace(-0.25, 0.25, 17))
    v_cx = 16.0
    out_grid = tire.evaluate(kappa=kk.ravel(), alpha=aa.ravel(), fz_n=800.0, v_cx_ms=v_cx)
    diss = out_grid["Fx"] * (-kk.ravel() * v_cx) + out_grid["Fy"] * (-np.tan(aa.ravel()) * v_cx)
    assert float(np.max(diss)) <= 1e-3

    # 3. CasADi SX vs NumPy exact parity
    fn = tire.build_casadi_function()
    p_hot = float(tire.thermo.hot_pressure_pa(55.0))
    ad = TrackAdaptationHead(lambda_mux=0.85, lambda_muy=0.62, lambda_kx=0.95, lambda_ky=0.90, lambda_mz=1.0, lambda_therm=1.0)
    ca_res = fn(0.06, 0.09, 850.0, -0.02, p_hot, 58.0, 55.0, 18.0, *ad.as_vector())
    np_res = tire.evaluate(0.06, 0.09, 850.0, -0.02, p_hot_pa=p_hot, t_s_c=58.0, t_b_c=55.0, v_cx_ms=18.0, adaptation=ad)
    assert abs(float(ca_res[0]) - float(np_res["Fx"])) < 1e-7
    assert abs(float(ca_res[1]) - float(np_res["Fy"])) < 1e-7
    assert abs(float(ca_res[2]) - float(np_res["Mz"])) < 1e-7
    assert abs(float(ca_res[5]) - float(np_res["R_e"])) < 1e-8

    # 4. Thermodynamics & stable exponential transient stepping
    st = {"kappa_t": 0.0, "alpha_t": 0.0, "T_s_c": 25.0, "T_b_c": 25.0}
    p0 = tire.thermo.hot_pressure_pa(25.0)
    for _ in range(50):
        st = tire.step_dynamics(0.1, st["kappa_t"], st["alpha_t"], st["T_s_c"], st["T_b_c"], 0.06, 0.10, 900.0, v_cx_ms=18.0)
    assert math.isfinite(st["Fy"]) and st["T_s_c"] > 25.0 and st["T_b_c"] > 25.0
    assert st["P_hot_pa"] > p0


def test_ttc_improvement_c99_and_outputs() -> None:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2"
    report_path = out_dir / "UNIVERSAL_TIRE_REPORT.json"
    assert report_path.is_file()
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    # Universal v2 beats Legacy v1 on TTC R20, R25B, and 18x6 Fx
    ttc = rep["ttc_validation_comparison"]
    assert ttc["R20_16x75_10_val"]["universal_v2"]["fy_rmse_n"] < ttc["R20_16x75_10_val"]["legacy_v1"]["fy_rmse_n"]
    assert ttc["R20_16x75_10_val"]["universal_v2"]["mz_rmse_nm"] < ttc["R20_16x75_10_val"]["legacy_v1"]["mz_rmse_nm"]
    assert ttc["R25B_16x75_10_val"]["universal_v2"]["fy_rmse_n"] < ttc["R25B_16x75_10_val"]["legacy_v1"]["fy_rmse_n"]
    assert ttc["R20_18x6_combined_val"]["universal_v2"]["fx_rmse_n"] < ttc["R20_18x6_combined_val"]["legacy_v1"]["fx_rmse_n"]

    # C99 zero-heap latency < 2.0 us/wheel & tight numerical parity
    c99 = rep["c99_zero_heap_benchmark"]["precision_modes"]
    assert c99["float64"]["us_per_wheel"] < 2.0
    assert c99["float32"]["us_per_wheel"] < 2.0
    assert c99["float64"]["max_parity_err_fy_n"] < 1e-5

    # 4 white-background 300 DPI PNGs and master_dataset sync
    for fig in rep["figures"]:
        fp = REPO_ROOT / fig
        assert fp.is_file() and fp.stat().st_size > 10000

    master = json.loads((REPO_ROOT / "exports" / "ai_studio_bundle" / "master_dataset.json").read_text(encoding="utf-8"))
    assert "universal_tire_model" in master

    # Legacy wrapper sanity
    leg = LegacyTireMF62PINN("R20")
    out_leg = leg.evaluate(0.0, 0.08, 800.0)
    assert np.isfinite(float(out_leg["Fy"]))


def test_sysid_observability_freezes_and_interior_bounds() -> None:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2"
    sysid_path = out_dir / "ter26_sysid_results.json"
    assert sysid_path.is_file()
    sysid = json.loads(sysid_path.read_text(encoding="utf-8"))

    # Unobservable parameters must be strictly frozen to 1.0
    lam = sysid["identified_lambda_track"]
    obs = sysid["observability"]
    if obs["freeze_lambda_kx"]:
        assert lam["lambda_kx"] == 1.0
    if obs["freeze_lambda_mz"]:
        assert lam["lambda_mz"] == 1.0
    if obs["freeze_lambda_therm"]:
        assert lam["lambda_therm"] == 1.0

    # No free parameter saturated on artificial bounds
    assert sysid["any_free_lambda_at_bound"] is False
    for k, meta in sysid["parameter_bound_audit"].items():
        assert meta["at_bound"] is False, f"Parameter {k} hit bound: {meta}"


def test_universal_14dof_casadi_and_cpp_parity() -> None:
    from vd_correlation_lab.models.differentiable_casadi.vehicle_14dof_casadi import (
        DifferentiableVehicle14Dof,
        NX,
    )
    from vd_correlation_lab.models.differentiable_casadi.codegen import (
        DEFAULT_UNIVERSAL_SO_PATH,
        load_compiled_14dof_library,
    )

    model = DifferentiableVehicle14Dof(
        vehicle_id="ter27_4wd",
        suspension_mode="3d_double_wishbone_lut",
        use_pinn=True,
        use_universal_tire=True,
        include_thermal_states=True,
        dt=0.005,
        rk4_substeps=2,
    )
    assert model.nx_eff == NX + 8  # 32 + 8 slow thermal states = 40
    x = model.default_state(vx=18.0, vy=0.35, wz=0.30)
    u = model.inputs_from_driver(delta_cmd=0.07, throttle=0.5, brake=0.0)
    th = model.default_theta()
    w = model.default_disturbance(t_tire_c=35.0)
    xn, yn = model.step(x, u, th, w)
    ax, bu, st, gw = model.jacobians(x, u, th, w)
    assert xn.shape == (40,) and np.all(np.isfinite(xn)) and np.all(np.isfinite(yn))
    assert ax.shape == (40, 40) and np.all(np.isfinite(ax))
    assert np.all(np.isfinite(bu)) and np.all(np.isfinite(st)) and np.all(np.isfinite(gw))

    assert DEFAULT_UNIVERSAL_SO_PATH.is_file()
    lib = load_compiled_14dof_library(DEFAULT_UNIVERSAL_SO_PATH)
    xn_c, yn_c = lib.step(x, u, th, w)
    ax_c, bu_c, _, _ = lib.jacobians(x, u, th, w)
    assert np.max(np.abs(xn - xn_c)) < 1e-8
    assert np.max(np.abs(yn - yn_c)) < 1e-8
    assert np.max(np.abs(ax - ax_c)) < 1e-8
    assert np.max(np.abs(bu - bu_c)) < 1e-8


def test_realistic_transferability_and_global_14dof_correlation() -> None:
    out_dir = REPO_ROOT / "vd_correlation_lab" / "results" / "01_tire_universal_v2"
    tr = json.loads((out_dir / "transferability_results.json").read_text(encoding="utf-8"))
    assert tr["max_track_speed_kmh"] <= 105.0
    for key, env in tr["realistic_track_envelopes"].items():
        assert max(env["speeds_kmh"]) <= 105.01
        assert max(env["peak_ay_g"]) <= 2.2, f"Unrealistic track ay for {key}: {env['peak_ay_g']}"
        assert env["physics_invariants"]["passivity_satisfied"] is True

    rep_14 = json.loads((out_dir / "global_14dof_correlation.json").read_text(encoding="utf-8"))
    for mkey in ("legacy_v1_14dof", "universal_v2_14dof"):
        blk = rep_14[mkey]["all_track_runs"]
        for ch in ("wz_rads", "ay_ms2", "ax_propulsion_ms2", "vx_ms"):
            assert math.isfinite(blk[ch]["r"]) and blk[ch]["r"] > 0.5

    phi_u_path = out_dir / "phi_calibrated_universal.json"
    assert phi_u_path.is_file()
    phi_u = json.loads(phi_u_path.read_text(encoding="utf-8"))
    assert phi_u["held_out_val_run_id"] not in phi_u["calib_run_ids"]
    assert phi_u["any_tire_lambda_at_bound"] is False
    lam14 = phi_u["identified_lambda_track_14dof"]
    assert lam14["lambda_kx"] == 1.0 and lam14["lambda_mz"] == 1.0 and lam14["lambda_therm"] == 1.0

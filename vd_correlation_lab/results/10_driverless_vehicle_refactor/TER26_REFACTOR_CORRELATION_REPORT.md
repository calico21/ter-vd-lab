# TeR26 Blind Telemetry Correlation & Latency Report (Refactored Godot 4 Architecture)

- **Generated (UTC):** `2026-12-06T11:15:10Z`
- **Blind Validation Run:** `20261004T095356.855Z` (`567.98 s`, `56799` samples @ 100 Hz, `47872` active samples with `is_active & valid_for_sysid & vx_ref_ms > 1.5`)
- **Signal Conditioning:** `4th-order zero-phase Butterworth (scipy.signal.butter(..., 12.0, fs=200.0) + filtfilt)`
- **IR Sensor Permutation Check:** `raw_RL <-> real_FR (FL, RR unchanged)` (function self-check passed: `True`; October logs IR CAN frames absent: `True`)
- **Vehicle & Compound:** `ter26` (RWD) + `hoosier_16x7.5_10_r20` | Track surface grip `mu_scale = 0.495282` (`ter26/chassis/vehicle.json -> tire_interface.lambda_muy`)
- **Replay Sync Protocol:** Standstill reset when `vx_ref_ms < 1.0 m/s`, gentle `vx` observer anchor `tau = 1.5 s` (matching `run_vehicle_complexity_comparison.py`), zero-drift open-loop ablation also measured below.

## 1. Vehicle Model Comparison (`ter26` + `mf62_pinn_transient` + `hoosier_16x7.5_10_r20`)

| Vehicle Model | Tire Model | Step (us @ 400 Hz eq) | 100 Hz Sample (us) | RT Factor | `wz` R | `wz` R^2 | `wz` RMSE (rad/s) | `ay` R | `ay` RMSE (m/s^2) | `ax` R | `ax` RMSE (m/s^2) | `vx` R | `vx` RMSE (m/s) | `omega_rear` R | `omega_rear` RMSE (rad/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kinematic_bicycle` | `none_internal_friction_clamp` | 62.2 | 248.8 | 40.20x | 0.9741 | 0.9048 | 0.2548 | 0.9384 | 3.312 | 0.9634 | 0.849 | 0.9898 | 0.637 | 0.9870 | 4.611 |
| `planar_7dof` | `mf62_pinn_transient` | 1237.3 | 4949.2 | 2.02x | 0.9751 | 0.9467 | 0.1906 | 0.9360 | 2.407 | 0.9162 | 1.396 | 0.9891 | 0.526 | 0.9843 | 4.488 |
| `rigidbody_modular` | `mf62_pinn_transient` | 1244.9 | 4979.6 | 2.01x | 0.9750 | 0.9462 | 0.1916 | 0.9366 | 2.396 | 0.9166 | 1.395 | 0.9890 | 0.529 | 0.9842 | 4.485 |
| `native_14dof` | `mf62_pinn_transient` | 3076.6 | 12306.2 | 0.81x | 0.9740 | 0.9425 | 0.1980 | 0.9351 | 2.419 | 0.9163 | 1.397 | 0.9888 | 0.532 | 0.9838 | 4.468 |

### Compiled CasADi C-Codegen Reference (`outputs/casadi_cache/libter_diff_14dof.so`)

- **Note:** `Compiled CasADi C-Codegen 14-DOF reference (configured for ter27_4wd at dt=0.005 s with 2x RK4 substeps; latency benchmark only).`
- **`step_dynamics` (dt = 5 ms, 2x RK4 substeps):** `44.29 us`
- **`step_jacobians` (AD A_x, B_u, S_theta, G_w):** `1149.03 us`

## 2. Tire Model Comparison on `native_14dof` (`ter26` + `hoosier_16x7.5_10_r20`)

| Tire Model | Step (us @ 400 Hz eq) | 100 Hz Sample (us) | RT Factor | `wz` R | `wz` R^2 | `wz` RMSE | `wz` Bias | `ay` R | `ay` RMSE | `ay` Bias | `ax` R | `ax` RMSE | `omega_rl` R | `omega_rr` R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_saturated` | 536.4 | 2145.7 | 4.66x | 0.9772 | 0.9548 | 0.1756 | -0.0075 | 0.9431 | 2.333 | -0.301 | 0.9120 | 1.428 | 0.9717 | 0.9877 |
| `pacejka_mf62` | 651.0 | 2603.9 | 3.84x | 0.9773 | 0.9550 | 0.1752 | -0.0008 | 0.9427 | 2.320 | -0.224 | 0.9118 | 1.430 | 0.9717 | 0.9878 |
| `mf62_pinn_hybrid` | 2959.2 | 11837.0 | 0.84x | 0.9771 | 0.9544 | 0.1763 | -0.0035 | 0.9387 | 2.394 | -0.253 | 0.9102 | 1.443 | 0.9720 | 0.9881 |
| `mf62_pinn_transient` | 3076.6 | 12306.2 | 0.81x | 0.9740 | 0.9425 | 0.1980 | 0.0026 | 0.9351 | 2.419 | -0.234 | 0.9163 | 1.397 | 0.9716 | 0.9879 |

## 3. Tire Model Comparison on `rigidbody_modular` (`ter26` + `hoosier_16x7.5_10_r20`)

| Tire Model | Step (us @ 400 Hz eq) | 100 Hz Sample (us) | RT Factor | `wz` R | `wz` R^2 | `wz` RMSE | `wz` Bias | `ay` R | `ay` RMSE | `ay` Bias | `ax` R | `ax` RMSE | `omega_rl` R | `omega_rr` R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_saturated` | 236.8 | 947.3 | 10.56x | 0.9771 | 0.9546 | 0.1759 | -0.0103 | 0.9435 | 2.334 | -0.322 | 0.9128 | 1.423 | 0.9724 | 0.9879 |
| `pacejka_mf62` | 280.3 | 1121.1 | 8.92x | 0.9772 | 0.9550 | 0.1752 | -0.0013 | 0.9439 | 2.306 | -0.224 | 0.9131 | 1.422 | 0.9723 | 0.9879 |
| `mf62_pinn_hybrid` | 1200.1 | 4800.5 | 2.08x | 0.9772 | 0.9548 | 0.1755 | -0.0040 | 0.9417 | 2.349 | -0.273 | 0.9122 | 1.434 | 0.9727 | 0.9883 |
| `mf62_pinn_transient` | 1244.9 | 4979.6 | 2.01x | 0.9750 | 0.9462 | 0.1916 | 0.0002 | 0.9366 | 2.396 | -0.250 | 0.9166 | 1.395 | 0.9724 | 0.9881 |

## 4. Detailed Per-Channel Metrics (MAE, Bias, RMSE, R, R^2)

| Config | Channel | N | R | R^2 | RMSE | MAE | Bias (sim - real) |
|---|---|---:|---:|---:|---:|---:|---:|
| `native_14dof__mf62_pinn_transient` | `wz_rads` | 47872 | 0.9740 | 0.9425 | 0.1980 | 0.1258 | 0.0026 |
| `native_14dof__mf62_pinn_transient` | `ay_cg_ms2` | 47872 | 0.9351 | 0.8732 | 2.4192 | 1.5974 | -0.2344 |
| `native_14dof__mf62_pinn_transient` | `ax_cg_ms2` | 47872 | 0.9163 | 0.7181 | 1.3974 | 1.1559 | -0.8766 |
| `native_14dof__mf62_pinn_transient` | `vx_ms` | 47872 | 0.9888 | 0.9705 | 0.5319 | 0.4243 | 0.0524 |
| `native_14dof__mf62_pinn_transient` | `omega_rl_rads` | 47872 | 0.9716 | 0.8767 | 4.9153 | 3.9334 | 3.6319 |
| `native_14dof__mf62_pinn_transient` | `omega_rr_rads` | 47872 | 0.9879 | 0.9210 | 4.3595 | 3.6741 | 3.6195 |
| `native_14dof__mf62_pinn_transient` | `omega_rear_mean_rads` | 47872 | 0.9838 | 0.9056 | 4.4681 | 3.7502 | 3.6257 |
| `native_14dof__mf62_pinn_hybrid` | `wz_rads` | 47872 | 0.9771 | 0.9544 | 0.1763 | 0.1062 | -0.0035 |
| `native_14dof__mf62_pinn_hybrid` | `ay_cg_ms2` | 47872 | 0.9387 | 0.8758 | 2.3944 | 1.5711 | -0.2534 |
| `native_14dof__mf62_pinn_hybrid` | `ax_cg_ms2` | 47872 | 0.9102 | 0.6996 | 1.4426 | 1.1878 | -0.9163 |
| `native_14dof__mf62_pinn_hybrid` | `vx_ms` | 47872 | 0.9890 | 0.9709 | 0.5282 | 0.4253 | 0.0378 |
| `native_14dof__mf62_pinn_hybrid` | `omega_rl_rads` | 47872 | 0.9720 | 0.8794 | 4.8622 | 3.8962 | 3.5809 |
| `native_14dof__mf62_pinn_hybrid` | `omega_rr_rads` | 47872 | 0.9881 | 0.9237 | 4.2834 | 3.6101 | 3.5480 |
| `native_14dof__mf62_pinn_hybrid` | `omega_rear_mean_rads` | 47872 | 0.9840 | 0.9081 | 4.4087 | 3.6952 | 3.5645 |
| `rigidbody_modular__mf62_pinn_transient` | `wz_rads` | 47872 | 0.9750 | 0.9462 | 0.1916 | 0.1206 | 0.0002 |
| `rigidbody_modular__mf62_pinn_transient` | `ay_cg_ms2` | 47872 | 0.9366 | 0.8757 | 2.3958 | 1.5792 | -0.2499 |
| `rigidbody_modular__mf62_pinn_transient` | `ax_cg_ms2` | 47872 | 0.9166 | 0.7192 | 1.3946 | 1.1531 | -0.8768 |
| `rigidbody_modular__mf62_pinn_transient` | `vx_ms` | 47872 | 0.9890 | 0.9708 | 0.5294 | 0.4210 | 0.0603 |
| `rigidbody_modular__mf62_pinn_transient` | `omega_rl_rads` | 47872 | 0.9724 | 0.8766 | 4.9188 | 3.9735 | 3.6773 |
| `rigidbody_modular__mf62_pinn_transient` | `omega_rr_rads` | 47872 | 0.9881 | 0.9204 | 4.3761 | 3.7109 | 3.6591 |
| `rigidbody_modular__mf62_pinn_transient` | `omega_rear_mean_rads` | 47872 | 0.9842 | 0.9049 | 4.4851 | 3.7894 | 3.6682 |
| `rigidbody_modular__mf62_pinn_hybrid` | `wz_rads` | 47872 | 0.9772 | 0.9548 | 0.1755 | 0.1047 | -0.0040 |
| `rigidbody_modular__mf62_pinn_hybrid` | `ay_cg_ms2` | 47872 | 0.9417 | 0.8805 | 2.3487 | 1.5341 | -0.2733 |
| `rigidbody_modular__mf62_pinn_hybrid` | `ax_cg_ms2` | 47872 | 0.9122 | 0.7032 | 1.4339 | 1.1815 | -0.9163 |
| `rigidbody_modular__mf62_pinn_hybrid` | `vx_ms` | 47872 | 0.9892 | 0.9715 | 0.5227 | 0.4200 | 0.0391 |
| `rigidbody_modular__mf62_pinn_hybrid` | `omega_rl_rads` | 47872 | 0.9727 | 0.8803 | 4.8438 | 3.9039 | 3.5919 |
| `rigidbody_modular__mf62_pinn_hybrid` | `omega_rr_rads` | 47872 | 0.9883 | 0.9235 | 4.2891 | 3.6297 | 3.5704 |
| `rigidbody_modular__mf62_pinn_hybrid` | `omega_rear_mean_rads` | 47872 | 0.9844 | 0.9082 | 4.4045 | 3.7086 | 3.5812 |
| `planar_7dof__mf62_pinn_transient` | `wz_rads` | 47872 | 0.9751 | 0.9467 | 0.1906 | 0.1201 | -0.0019 |
| `planar_7dof__mf62_pinn_transient` | `ay_cg_ms2` | 47872 | 0.9360 | 0.8745 | 2.4072 | 1.5916 | -0.2683 |
| `planar_7dof__mf62_pinn_transient` | `ax_cg_ms2` | 47872 | 0.9162 | 0.7187 | 1.3960 | 1.1542 | -0.8761 |
| `planar_7dof__mf62_pinn_transient` | `vx_ms` | 47872 | 0.9891 | 0.9711 | 0.5262 | 0.4175 | 0.0630 |
| `planar_7dof__mf62_pinn_transient` | `omega_rl_rads` | 47872 | 0.9726 | 0.8762 | 4.9249 | 3.9895 | 3.6962 |
| `planar_7dof__mf62_pinn_transient` | `omega_rr_rads` | 47872 | 0.9882 | 0.9204 | 4.3747 | 3.7173 | 3.6661 |
| `planar_7dof__mf62_pinn_transient` | `omega_rear_mean_rads` | 47872 | 0.9843 | 0.9047 | 4.4879 | 3.8010 | 3.6812 |
| `native_14dof__pacejka_mf62` | `wz_rads` | 47872 | 0.9773 | 0.9550 | 0.1752 | 0.1043 | -0.0008 |
| `native_14dof__pacejka_mf62` | `ay_cg_ms2` | 47872 | 0.9427 | 0.8834 | 2.3198 | 1.5006 | -0.2245 |
| `native_14dof__pacejka_mf62` | `ax_cg_ms2` | 47872 | 0.9118 | 0.7049 | 1.4296 | 1.1801 | -0.9053 |
| `native_14dof__pacejka_mf62` | `vx_ms` | 47872 | 0.9890 | 0.9713 | 0.5247 | 0.4274 | 0.0114 |
| `native_14dof__pacejka_mf62` | `omega_rl_rads` | 47872 | 0.9717 | 0.8852 | 4.7430 | 3.7388 | 3.4009 |
| `native_14dof__pacejka_mf62` | `omega_rr_rads` | 47872 | 0.9878 | 0.9274 | 4.1783 | 3.4794 | 3.4022 |
| `native_14dof__pacejka_mf62` | `omega_rear_mean_rads` | 47872 | 0.9837 | 0.9129 | 4.2916 | 3.5435 | 3.4015 |
| `native_14dof__linear_saturated` | `wz_rads` | 47872 | 0.9772 | 0.9548 | 0.1756 | 0.1028 | -0.0075 |
| `native_14dof__linear_saturated` | `ay_cg_ms2` | 47872 | 0.9431 | 0.8821 | 2.3328 | 1.5199 | -0.3006 |
| `native_14dof__linear_saturated` | `ax_cg_ms2` | 47872 | 0.9120 | 0.7056 | 1.4281 | 1.1787 | -0.9046 |
| `native_14dof__linear_saturated` | `vx_ms` | 47872 | 0.9890 | 0.9712 | 0.5251 | 0.4292 | 0.0021 |
| `native_14dof__linear_saturated` | `omega_rl_rads` | 47872 | 0.9717 | 0.8856 | 4.7358 | 3.7312 | 3.3902 |
| `native_14dof__linear_saturated` | `omega_rr_rads` | 47872 | 0.9877 | 0.9287 | 4.1421 | 3.4357 | 3.3500 |
| `native_14dof__linear_saturated` | `omega_rear_mean_rads` | 47872 | 0.9836 | 0.9137 | 4.2718 | 3.5178 | 3.3701 |
| `rigidbody_modular__pacejka_mf62` | `wz_rads` | 47872 | 0.9772 | 0.9550 | 0.1752 | 0.1034 | -0.0013 |
| `rigidbody_modular__pacejka_mf62` | `ay_cg_ms2` | 47872 | 0.9439 | 0.8848 | 2.3064 | 1.4941 | -0.2241 |
| `rigidbody_modular__pacejka_mf62` | `ax_cg_ms2` | 47872 | 0.9131 | 0.7081 | 1.4219 | 1.1748 | -0.9022 |
| `rigidbody_modular__pacejka_mf62` | `vx_ms` | 47872 | 0.9892 | 0.9720 | 0.5184 | 0.4212 | 0.0120 |
| `rigidbody_modular__pacejka_mf62` | `omega_rl_rads` | 47872 | 0.9723 | 0.8862 | 4.7233 | 3.7436 | 3.4074 |
| `rigidbody_modular__pacejka_mf62` | `omega_rr_rads` | 47872 | 0.9879 | 0.9273 | 4.1833 | 3.4958 | 3.4194 |
| `rigidbody_modular__pacejka_mf62` | `omega_rear_mean_rads` | 47872 | 0.9840 | 0.9132 | 4.2851 | 3.5529 | 3.4134 |
| `rigidbody_modular__linear_saturated` | `wz_rads` | 47872 | 0.9771 | 0.9546 | 0.1759 | 0.1021 | -0.0103 |
| `rigidbody_modular__linear_saturated` | `ay_cg_ms2` | 47872 | 0.9435 | 0.8820 | 2.3344 | 1.5263 | -0.3216 |
| `rigidbody_modular__linear_saturated` | `ax_cg_ms2` | 47872 | 0.9128 | 0.7077 | 1.4228 | 1.1747 | -0.9031 |
| `rigidbody_modular__linear_saturated` | `vx_ms` | 47872 | 0.9891 | 0.9718 | 0.5201 | 0.4233 | 0.0080 |
| `rigidbody_modular__linear_saturated` | `omega_rl_rads` | 47872 | 0.9724 | 0.8854 | 4.7393 | 3.7652 | 3.4329 |
| `rigidbody_modular__linear_saturated` | `omega_rr_rads` | 47872 | 0.9879 | 0.9279 | 4.1637 | 3.4695 | 3.3915 |
| `rigidbody_modular__linear_saturated` | `omega_rear_mean_rads` | 47872 | 0.9840 | 0.9130 | 4.2885 | 3.5542 | 3.4122 |
| `kinematic_bicycle__mf62_pinn_transient` | `wz_rads` | 47872 | 0.9741 | 0.9048 | 0.2548 | 0.1493 | -0.0399 |
| `kinematic_bicycle__mf62_pinn_transient` | `ay_cg_ms2` | 47872 | 0.9384 | 0.7624 | 3.3122 | 2.2892 | -0.5871 |
| `kinematic_bicycle__mf62_pinn_transient` | `ax_cg_ms2` | 47872 | 0.9634 | 0.8960 | 0.8489 | 0.7113 | -0.4116 |
| `kinematic_bicycle__mf62_pinn_transient` | `vx_ms` | 47872 | 0.9898 | 0.9577 | 0.6370 | 0.4889 | 0.3494 |
| `kinematic_bicycle__mf62_pinn_transient` | `omega_rl_rads` | 47872 | 0.9617 | 0.8528 | 5.3716 | 4.0838 | 3.7544 |
| `kinematic_bicycle__mf62_pinn_transient` | `omega_rr_rads` | 47872 | 0.9826 | 0.8859 | 5.2387 | 4.1344 | 4.0605 |
| `kinematic_bicycle__mf62_pinn_transient` | `omega_rear_mean_rads` | 47872 | 0.9870 | 0.8994 | 4.6108 | 4.0063 | 3.9074 |

## 5. Pure Open-Loop Zero-Drift Check (`vx_observer_tau = 0.0 s`, standstill reset only at `vx_ref < 1.0 m/s`)

- **Config:** `planar_7dof + pacejka_mf62` | `nan_count = 0`
- **`wz_rads`:** R = `0.97265`, R^2 = `0.94562`, RMSE = `0.19258 rad/s`, bias = `0.00544 rad/s`
- **`ay_cg_ms2`:** R = `0.92961`, R^2 = `0.85597`, RMSE = `2.57876 m/s^2`, bias = `-0.14446 m/s^2`
- **`vx_ms`:** R = `0.92897`, RMSE = `1.14882 m/s`, bias = `0.01132 m/s`

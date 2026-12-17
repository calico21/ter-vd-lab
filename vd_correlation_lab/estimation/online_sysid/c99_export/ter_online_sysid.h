#ifndef TER_ONLINE_SYSID_H
#define TER_ONLINE_SYSID_H

/*
 * TeR_OnlineSysID -- 200 Hz Zero-Heap Real-Time Self-Calibration Engine (Strict ISO C99)
 * Target MCU: STM32F405 @ 168 MHz (single/double deterministic arithmetic, zero malloc/free)
 *
 * Formulates:
 *   1. 4-State Augmented Kinematic Observer / IEKF (vx_hat, vy_hat, wz_hat, beta_hat)
 *   2. 8-Parameter Persistence-of-Excitation (PE) Gated Dimensionless VFF-RLS with
 *      smooth Huber/Cauchy outlier rejection, Fisher information tracking, and C^inf
 *      bounded parameter projection.
 *
 * Estimated Parameter Vector theta_hat[8]:
 *   [0] mu_peak_hat     in [0.45, 1.65]  Tire-road peak friction coefficient
 *   [1] lambda_ca_hat   in [0.65, 1.35]  Cornering stiffness multiplier
 *   [2] lambda_cla_hat  in [0.70, 1.25]  Aero downforce ClA multiplier (requires pushrods)
 *   [3] re_scale_f_hat  in [0.95, 1.05]  Front loaded rolling radius scale (requires FL/FR)
 *   [4] re_scale_r_hat  in [0.95, 1.06]  Rear loaded rolling radius scale
 *   [5] brake_gain_hat  in [0.70, 1.30]  Hydraulic brake gain multiplier (requires P_brk)
 *   [6] drag_scale_hat  in [0.70, 1.40]  Aero + rolling resistance scale (coast gate)
 *   [7] pedal_gain_hat  in [0.75, 1.30]  Effective pedal-to-torque scale (drive gate)
 *
 * Strict Zero-Heap, 100% Pure ASCII.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TER_OSYS_NUM_PARAMS 8U

#define TER_OSYS_IDX_MU_PEAK    0U
#define TER_OSYS_IDX_LAMBDA_CA  1U
#define TER_OSYS_IDX_LAMBDA_CLA 2U
#define TER_OSYS_IDX_RE_F       3U
#define TER_OSYS_IDX_RE_R       4U
#define TER_OSYS_IDX_BRK_GAIN   5U
#define TER_OSYS_IDX_DRAG_SCALE 6U
#define TER_OSYS_IDX_PEDAL_GAIN 7U

typedef struct {
    double dt_s;
    double mass_kg;
    double m_eff_long_kg;
    double wheelbase_m;
    double lf_m;
    double lr_m;
    double r_wheel_nom_m;
    double gravity_ms2;
    double air_density_kgm3;
    double cla_nom_m2;
    double cda_nom_m2;
    double f_roll_nom_n;
    double c_alpha_f_nom_nrad;
    double c_alpha_r_nom_nrad;
    double k_pushrod_f_nm;
    double k_pushrod_r_nm;
    double pushrod_f_static_m;
    double pushrod_r_static_m;
    double k_brk_n_per_bar;

    double init_params[TER_OSYS_NUM_PARAMS];
    double lo_bounds[TER_OSYS_NUM_PARAMS];
    double hi_bounds[TER_OSYS_NUM_PARAMS];
    double p_init[TER_OSYS_NUM_PARAMS];
    double p_min[TER_OSYS_NUM_PARAMS];
    double p_max[TER_OSYS_NUM_PARAMS];
    double lam_min[TER_OSYS_NUM_PARAMS];
    double lam_max[TER_OSYS_NUM_PARAMS];
    double phi_ref[TER_OSYS_NUM_PARAMS];
    double huber_norm[TER_OSYS_NUM_PARAMS];
    double vff_err_norm[TER_OSYS_NUM_PARAMS];
} ter_online_sysid_cfg_t;

typedef struct {
    double t_s;
    double vx_ms;
    double vy_ms;
    double wz_rads;
    double ax_ms2;
    double ay_ms2;
    double az_ms2;
    double delta_rad;
    double throttle;
    double brake;
    double p_brake_bar;
    double omega_fl_rads;
    double omega_fr_rads;
    double omega_rl_rads;
    double omega_rr_rads;
    double t_axle_cmd_nm;
    double pushrod_f_m;
    double pushrod_r_m;
    double t_tire_c;

    uint8_t has_front_wheel_speed;
    uint8_t has_brake_pressure;
    uint8_t has_pushrod_pots;
    uint8_t has_ir_tire_temp;
    uint8_t has_steering_angle;
    uint8_t steer_saturated;
    uint8_t valid_active;
    uint8_t _pad;
} ter_online_sysid_in_t;

typedef struct {
    double vx_hat_ms;
    double vy_hat_ms;
    double wz_hat_rads;
    double beta_hat_rad;

    double theta_hat[TER_OSYS_NUM_PARAMS];
    double cov_p[TER_OSYS_NUM_PARAMS];
    double fisher_info[TER_OSYS_NUM_PARAMS];
    uint32_t pe_gate_counts[TER_OSYS_NUM_PARAMS];
    uint32_t outlier_reject_counts[TER_OSYS_NUM_PARAMS];
    uint8_t initialized;
    uint32_t step_count;
} ter_online_sysid_state_t;

typedef struct {
    double vx_hat_ms;
    double vy_hat_ms;
    double wz_hat_rads;
    double beta_hat_rad;

    double theta_hat[TER_OSYS_NUM_PARAMS];
    double fisher_trace;
    double alpha_eff_deg;
    double kappa_eff;
    uint8_t pe_gates[TER_OSYS_NUM_PARAMS];
    uint32_t flops_step;
} ter_online_sysid_out_t;

void ter_online_sysid_cfg_default(ter_online_sysid_cfg_t *cfg, uint8_t is_ter27_4wd);

void ter_online_sysid_init(
    ter_online_sysid_state_t *st,
    const ter_online_sysid_cfg_t *cfg
);

void ter_online_sysid_step(
    ter_online_sysid_state_t *st,
    const ter_online_sysid_cfg_t *cfg,
    const ter_online_sysid_in_t *in,
    ter_online_sysid_out_t *out
);

/* Flat ABI helpers for ctypes parity verification */
size_t ter_online_sysid_sizeof_state(void);
size_t ter_online_sysid_sizeof_cfg(void);

#ifdef __cplusplus
}
#endif

#endif /* TER_ONLINE_SYSID_H */

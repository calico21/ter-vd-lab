#ifndef TER27_CHAMPIONSHIP_CTRL_H
#define TER27_CHAMPIONSHIP_CTRL_H

/*
 * TeR27 200 Hz Championship VCU Control Core (Strict C99, float32, Zero Heap)
 * Target MCU: STM32F405 @ 168 MHz (Cortex-M4F, single-precision FPU)
 *
 * Modules:
 *   1. CAN 125 ms Ring Buffer Latency Compensator (20..30 configurable steps)
 *   2. MTTE/DOB Traction Limiter (tau_f in [8, 15] ms + aero drag + T_m_dot)
 *   3. Deterministic BSPD Guard (FSAE EV 2.3 / T 11.6, 20 ms LPF + +/-2 bar hyst)
 *   4. 500 ms (100-sample @ 200 Hz) Moving-Average DC Power Supervisor
 *   5. Dimensionless Conic-AL-QP (16-iter warm-start) + Explicit KKT Fast-Path
 *      (1-to-1 mathematical parity with Python ConicTorqueAllocator)
 *
 * Standards:
 *   - Strict ISO C99, 100% pure ASCII, zero malloc/free/heap allocation.
 *   - Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror ... -lm
 *   - Wheel order: [0: FL, 1: FR, 2: RL, 3: RR] (ISO 8855: +x fwd, +y left, +z up)
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TER27_NUM_WHEELS        4
#define TER27_CAN_BUF_CAP       32
#define TER27_CAN_MIN_DELAY     20
#define TER27_CAN_MAX_DELAY     30
#define TER27_PWR_WINDOW        100
#define TER27_ALQP_MAX_ITERS    16
#define TER27_NUM_LIN_INEQ      5

/* BSPD States (matches Python DeterministicBspdGuard) */
#define TER27_BSPD_OFF          0U
#define TER27_BSPD_LIGHT_TRAIL  1U
#define TER27_BSPD_HARD_BRAKE   2U

/* -------------------------------------------------------------------------
 * Configuration Parameters (all static float32, TeR27 280 kg defaults)
 * ------------------------------------------------------------------------- */
typedef struct {
    /* Timing */
    float dt_s;                 /* Control period [s], default 0.005 (200 Hz) */

    /* Vehicle geometry & inertia (TeR27 280 kg) */
    float mass_kg;              /* Total mass with driver [kg], 280.0 */
    float izz_kgm2;             /* Yaw inertia [kg*m^2], 79.58 */
    float wheelbase_m;          /* Wheelbase L [m], 1.540 */
    float front_weight_dist;    /* Front static weight fraction [-], 0.45 */
    float track_f_m;            /* Front track width [m], 1.230 */
    float track_r_m;            /* Rear track width [m], 1.230 */
    float h_cog_m;              /* CG height [m], 0.290 */
    float r_wheel_m;            /* Effective tire radius [m], 0.2032 */
    float gravity_ms2;          /* Gravity [m/s^2], 9.81 */
    float j_wheel_kgm2;         /* Equivalent wheel+motor inertia at wheel [kg*m^2] */

    /* Aerodynamics & suspension anti-geometry */
    float air_density;          /* Air density [kg/m^3], 1.225 */
    float cl_a_m2;              /* Downforce area ClA [m^2], 4.68 */
    float cd_a_m2;              /* Drag area CdA [m^2], 1.50 */
    float base_cop_front;       /* Base aero CoP front fraction [-], 0.48 */
    float anti_dive_f;          /* Front anti-dive [-], 0.569 */
    float anti_squat_r;         /* Rear anti-squat [-], 0.412 */
    float anti_lift_r;          /* Rear anti-lift [-], 0.150 */
    float anti_lift_f;          /* Front anti-lift [-], 0.080 */
    float k_wheel_f_nm;         /* Front wheel rate [N/m], 27410.0 */
    float k_wheel_r_nm;         /* Rear wheel rate [N/m], 37591.0 */
    float static_rh_f_m;        /* Static front ride height [m], 0.035 */
    float static_rh_r_m;        /* Static rear ride height [m], 0.035 */
    float min_rh_f_m;           /* Minimum protected front ride height [m], 0.010 */
    float pitch_vx_ramp_start_ms; /* 12.0 m/s */
    float pitch_vx_full_ms;     /* 18.0 m/s */

    /* In-hub PMSM + inverter electrical parameters */
    float gear_ratio;           /* Planetary reduction G [-], 12.5 */
    float t_motor_peak_nm;      /* Peak motor torque [Nm], 25.0 */
    float t_nom_wheel_nm;       /* Dimensionless scaling nominal wheel torque [Nm], 312.5 */
    float kt_nm_per_arms;       /* Motor torque constant [Nm/A_rms], 0.26 */
    float base_speed_rpm;       /* Base speed at v_dc_nom [rpm], 9500.0 */
    float motor_max_rpm;        /* Mechanical max speed [rpm], 18600.0 */
    float v_dc_nom_v;           /* Nominal HV DC bus voltage [V], 540.0 */
    float r_phase_25c_ohm;      /* Stator phase resistance at 25 C [Ohm], 0.135 */
    float alpha_cu_per_k;       /* Copper temp coeff [1/K], 0.00393 */
    float t_ref_c;              /* Reference copper temp [C], 25.0 */
    float v_ce0_v;              /* Inverter threshold voltage [V], 0.85 */
    float r_on_ohm;             /* Inverter leg on-resistance [Ohm], 0.012 */
    float f_sw_hz;              /* Switching frequency [Hz], 16000.0 */
    float k_sw_j_per_a;         /* Switching energy coeff [J/A_rms], 1.85e-4 */
    float id_max_arms;          /* Max field-weakening d-axis current [A_rms], 55.0 */
    float k_fw_gain;            /* Field-weakening gain [-], 1.0 */
    float c_iron_w_per_rads2;   /* Iron loss coeff [W/(rad/s)^2], 1.2e-4 */
    float eta_gear;             /* Planetary gear efficiency [-], 0.965 */
    float temp_derate_start_c;  /* Thermal derate onset [C], 135.0 */
    float temp_derate_end_c;    /* Thermal derate end [C], 155.0 */

    /* CAN delay compensator */
    int32_t can_delay_steps;    /* Configurable in [20, 30], default 25 (125 ms) */
    float c_alpha_f_n_rad;      /* Linearized front axle cornering stiffness [N/rad] */
    float c_alpha_r_n_rad;      /* Linearized rear axle cornering stiffness [N/rad] */

    /* MTTE / DOB traction limiter */
    float mtte_tau_f_s;         /* Identical DOB filter time constant in [0.008, 0.015] s */
    float mtte_alpha_relax;     /* MTTE relaxation factor [-], 1.08 */
    float mtte_k_tmdot;         /* T_m_dot feedforward gain [s], 0.004 */
    float mtte_min_launch_nm;   /* Low-speed launch torque floor [Nm], 45.0 */

    /* BSPD Guard (FSAE EV 2.3 / T 11.6) */
    float bspd_p_hard_bar;      /* Hard braking reference [bar], 30.0 (65% = 19.5 bar) */
    float bspd_hard_frac;       /* Hard threshold fraction [-], 0.65 */
    float bspd_p_light_bar;     /* Light trail-braking threshold [bar], 3.0 */
    float bspd_hyst_bar;        /* Release hysteresis [bar], 2.0 (+/- 2 bar) */
    float bspd_tau_s;           /* Brake pressure LPF time constant [s], 0.020 */
    float bspd_light_p_max_w;   /* Max DC power during light trail-braking [W], 2500.0 */
    float bspd_trip_p_dc_w;     /* Hardware trip threshold [W], 5000.0 */

    /* 500 ms Moving-Average DC Power Supervisor */
    float p_dc_avg_max_w;       /* FSAE EV 2.2.1 / D 10.4 limit [W], 80000.0 */
    float p_dc_avg_target_w;    /* Internal supervisor target [W], 79920.0 */
    float p_dc_inst_max_w;      /* Instantaneous DC cap [W], 79950.0 */
    float p_dc_regen_limit_w;   /* Regen charge magnitude limit [W], 25000.0 */
    float p_dc_regen_target_w;  /* Internal regen target magnitude [W], 24950.0 */

    /* Yaw reference, steering-rate feedforward & Beal-Gerdes CBF */
    float k_u_low_s2_m;         /* 0.0012 */
    float k_u_high_s2_m;        /* 0.0028 */
    float vx_ku_low_ms;         /* 8.0 */
    float vx_ku_high_ms;        /* 28.0 */
    float kp_yaw_nm_per_rads;   /* 420.0 */
    float kff_delta_dot_nm_s_rad; /* 45.0 */
    float alpha_peak_deg;       /* 6.2 deg */
    float cbf_gamma_r;          /* 12.0 */
    float cbf_gamma_beta;       /* 10.0 */
    float cbf_r_margin;         /* 0.96 */

    /* Conic-AL-QP weights & solver parameters */
    float w_fx;                 /* 14.0 */
    float w_mz;                 /* 20.0 */
    float w_pitch;              /* 6.0 */
    float w_elec;               /* 1.2 */
    float w_reg;                /* 0.25 */
    float rho_box;              /* 6.0 */
    float rho_ineq;             /* 8.0 */
    float kkt_primal_tol;       /* 2.0e-3 */
    float kkt_dual_tol;         /* 2.0e-3 */
} ter27_params_t;

/* -------------------------------------------------------------------------
 * 1. CAN 125 ms Ring Buffer Compensator State
 * ------------------------------------------------------------------------- */
typedef struct {
    float fx_cmd_n;
    float mz_cmd_nm;
    float delta_rad;
} ter27_can_frame_t;

typedef struct {
    ter27_can_frame_t ring[TER27_CAN_BUF_CAP];
    int32_t head;
    int32_t count;
    int32_t delay_steps;
    float vx_comp_ms;
    float vy_comp_ms;
    float r_comp_rads;
} ter27_can_comp_t;

/* -------------------------------------------------------------------------
 * 2. MTTE / DOB Traction Limiter State
 * ------------------------------------------------------------------------- */
typedef struct {
    float t_filt[TER27_NUM_WHEELS];
    float omega_filt[TER27_NUM_WHEELS];
    float t_prev[TER27_NUM_WHEELS];
    float t_mdot_filt[TER27_NUM_WHEELS];
    float t_d_hat[TER27_NUM_WHEELS];
    float t_upper_lim[TER27_NUM_WHEELS];
    uint8_t initialized;
} ter27_mtte_dob_t;

/* -------------------------------------------------------------------------
 * 3. Deterministic BSPD Guard State (FSAE EV 2.3 / T 11.6)
 * ------------------------------------------------------------------------- */
typedef struct {
    float p_brake_filt_bar;
    uint8_t state;              /* 0=OFF, 1=LIGHT_TRAIL, 2=HARD_BRAKE */
} ter27_bspd_guard_t;

/* -------------------------------------------------------------------------
 * 4. 500 ms (100-sample @ 200 Hz) Moving-Average DC Power Supervisor State
 * ------------------------------------------------------------------------- */
typedef struct {
    float p_dc_ring_w[TER27_PWR_WINDOW];
    int32_t idx;
    float sum_w;
    float last_p_dc_w;
    float avg_500ms_w;
} ter27_pwr_sup_t;

/* -------------------------------------------------------------------------
 * 5. Dimensionless Conic-AL-QP + KKT Active-Set Fast-Path State
 * ------------------------------------------------------------------------- */
typedef struct {
    float x_prev[TER27_NUM_WHEELS];
    float z_box_prev[TER27_NUM_WHEELS];
    float y_box_prev[TER27_NUM_WHEELS];
    float z_ineq_prev[TER27_NUM_LIN_INEQ];
    float y_ineq_prev[TER27_NUM_LIN_INEQ];
    uint16_t active_set_mask;   /* 13-bit mask: 0..3 LB, 4..7 UB, 8..12 lin ineqs */
    uint8_t has_prev;
} ter27_conic_qp_t;

/* -------------------------------------------------------------------------
 * Master Static VCU Control Context (ZERO Heap Allocation)
 * ------------------------------------------------------------------------- */
typedef struct {
    ter27_params_t params;
    ter27_can_comp_t can_comp;
    ter27_mtte_dob_t mtte_dob;
    ter27_bspd_guard_t bspd;
    ter27_pwr_sup_t pwr_sup;
    ter27_conic_qp_t conic_qp;
} ter27_ctrl_ctx_t;

/* -------------------------------------------------------------------------
 * Per-Cycle Inputs & Outputs
 * ------------------------------------------------------------------------- */
typedef struct {
    /* Sensor measurements (from CAN bus) */
    float vx_meas_ms;
    float vy_meas_ms;
    float r_meas_rads;
    float omega_w_rads[TER27_NUM_WHEELS];
    float fz_n[TER27_NUM_WHEELS];
    float fy_n[TER27_NUM_WHEELS];
    float mu_est[TER27_NUM_WHEELS];
    float temp_motor_c[TER27_NUM_WHEELS];
    float v_dc_v;

    /* Driver / high-level commands */
    float fx_req_n;
    float mz_req_nm;
    uint8_t use_mz_req_override; /* 1 = use mz_req_nm, 0 = compute from K_u(vx) & r_ref */
    float delta_rad;
    float delta_dot_rads;
    float p_brake_bar;
    float fx_hyd_brake_front_n;
    float fx_hyd_brake_rear_n;
    float beta_dot_rads;
    float mz_nom_nm;

    /* Optional wheel availability mask (bit i = 1 enabled, 0 = faulted/3WD limp-home) */
    uint8_t wheel_enable_mask;
    /* Optional dynamic CAN delay override (0 = use ctx.params.can_delay_steps) */
    int32_t can_delay_override;
} ter27_ctrl_in_t;

typedef struct {
    float t_wheel_nm[TER27_NUM_WHEELS];
    float p_dc_w;
    float p_dc_avg_500ms_w;
    float p_loss_w;
    float vx_comp_ms;
    float vy_comp_ms;
    float r_comp_rads;
    float front_rh_m;
    float kappa_h_est;
    uint32_t flops_this_cycle;
    uint16_t active_set_mask;
    uint8_t fast_path_used;
    uint8_t alqp_iters;
    uint8_t bspd_state;
    uint8_t bspd_trip_flag;
    uint8_t pwr_500ms_violation;
} ter27_ctrl_out_t;

/* -------------------------------------------------------------------------
 * Public API
 * ------------------------------------------------------------------------- */

void ter27_params_init_default(ter27_params_t *p);
void ter27_ctrl_init(ter27_ctrl_ctx_t *ctx, const ter27_params_t *params);

/* Module 1: CAN 125 ms Ring Buffer Latency Compensator */
void ter27_can_comp_step(
    ter27_can_comp_t *comp,
    const ter27_params_t *p,
    float vx_meas,
    float vy_meas,
    float r_meas,
    float fx_cmd_now,
    float mz_cmd_now,
    float delta_now,
    int32_t delay_override,
    uint32_t *flops_out
);

/* Module 2: MTTE / DOB Traction Limiter */
void ter27_mtte_dob_step(
    ter27_mtte_dob_t *mtte,
    const ter27_params_t *p,
    const float omega_w[TER27_NUM_WHEELS],
    const float t_applied_prev[TER27_NUM_WHEELS],
    float vx_ms,
    float t_upper_out[TER27_NUM_WHEELS],
    uint32_t *flops_out
);

/* Electrical power & loss evaluator */
float ter27_eval_dc_power_w(
    const ter27_params_t *p,
    const float t_wheel[TER27_NUM_WHEELS],
    const float omega_w[TER27_NUM_WHEELS],
    const float temp_c[TER27_NUM_WHEELS],
    float v_dc_v,
    float *p_mech_out_w,
    float *p_loss_out_w,
    uint32_t *flops_out
);

/* Module 3: BSPD Guard state update */
uint8_t ter27_bspd_update_state(
    ter27_bspd_guard_t *bspd,
    const ter27_params_t *p,
    float p_brake_bar,
    float fx_req_n,
    uint32_t *flops_out
);

/* Module 4: 500 ms Power Supervisor budget & recording */
float ter27_pwr_sup_budget_w(
    const ter27_pwr_sup_t *sup,
    const ter27_params_t *p,
    uint32_t *flops_out
);

uint8_t ter27_pwr_sup_record_w(
    ter27_pwr_sup_t *sup,
    const ter27_params_t *p,
    float p_dc_w,
    float *avg_500ms_out_w,
    uint32_t *flops_out
);

/* Module 5 (+ integrated BSPD + 500ms Supervisor): Unified Conic-AL-QP + KKT Fast-Path
 * Exact 1-to-1 mathematical parity with Python ConicTorqueAllocator.step() */
void ter27_conic_alloc_step(
    ter27_ctrl_ctx_t *ctx,
    const ter27_ctrl_in_t *in,
    const float *t_max_ext_4,   /* NULL or 4-element MTTE upper bound [Nm] */
    ter27_ctrl_out_t *out,
    uint32_t *flops_out
);

/* Full 200 Hz VCU control pipeline (CAN Comp -> MTTE/DOB -> Conic-AL-QP + BSPD + 500ms Sup) */
void ter27_ctrl_step(
    ter27_ctrl_ctx_t *ctx,
    const ter27_ctrl_in_t *in,
    ter27_ctrl_out_t *out
);

/* Flat C ABI helpers for ctypes Python-vs-C99 parity certification (static internal ctx) */
void ter27_parity_reset(void);
void ter27_parity_step_alloc(
    float fx_req_n,
    float mz_req_nm,
    int32_t use_mz_override,
    float vx_ms,
    float vy_ms,
    float r_rads,
    float delta_rad,
    float delta_dot_rads,
    const float omega_4[4],
    const float fz_4[4],
    const float fy_4[4],
    const float mu_4[4],
    const float temp_4[4],
    float v_dc_v,
    float p_brake_bar,
    float fx_hyd_f_n,
    float fx_hyd_r_n,
    uint8_t wheel_enable_mask,
    float t_wheel_out[4],
    float *p_dc_out_w,
    float *p_dc_avg_out_w,
    float *rh_f_out_m,
    float *kappa_h_out,
    uint8_t *fast_path_out,
    uint8_t *bspd_trip_out,
    uint8_t *pwr_viol_out
);

/* Query static struct footprint in bytes (for STM32 SRAM certification) */
size_t ter27_ctrl_sizeof_ctx(void);

/* Real-time coupling with TeR_OnlineSysID: updates live cornering stiffness,
 * aero downforce ClA, drag CdA, and wheel rolling radius without breaking defaults. */
void ter27_apply_online_sysid(
    ter27_params_t *p,
    float lambda_ca_hat,
    float lambda_cla_hat,
    float re_scale_f_hat,
    float re_scale_r_hat,
    float drag_scale_hat
);

#ifdef __cplusplus
}
#endif

#endif /* TER27_CHAMPIONSHIP_CTRL_H */

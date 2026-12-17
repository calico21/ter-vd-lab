#ifndef TER_SUSPENSION_V2_H
#define TER_SUSPENSION_V2_H

#ifdef __cplusplus
extern "C" {
#endif

/* Pure C99 Zero-Heap Parameter & Evaluation Structs for TeR_Suspension v2 */

typedef struct {
    double camber_poly[10];
    double steer_poly[10];
    double damper_disp_poly[5];
    double mr_damper_poly[5];
    double mr_heave_poly[5];
    double mr_roll_poly[5];
    double rc_z_poly[5];
    double anti_geom_poly[5];
    double caster_poly[10];
    double scrub_poly[10];
    double trail_poly[10];
    double d_rack_per_steer_cmd;
} TeRAxleKinPoly;

typedef struct {
    TeRAxleKinPoly front;
    TeRAxleKinPoly rear;

    /* 6x6 wheel-center compliance matrices (row-major 36 doubles) */
    double C_front[36];
    double C_rear[36];
    double travel_modulation_per_m;

    /* Decoupling & spring/bumpstop constants */
    int decoupled_heave_roll;
    double decoupled_heave_roll_ratio;
    double k_spring_f0;
    double k_spring_r0;
    double k_arb_f0;
    double k_arb_r0;
    double bs_start_f;
    double bs_start_r;
    double bs_k1_f;
    double bs_k1_r;
    double bs_k2_f;
    double bs_k2_r;

    /* Series Main + Helper Coilover Spring Stack */
    int use_series_coilover_springs;
    double coil_f_k_main;
    double coil_f_k_series;
    double coil_f_x_bind;
    double coil_f_x_cb_start;
    double coil_f_beta;
    double coil_f_k_cb;
    double coil_f_x_eq;
    double coil_f_f_eq;
    double coil_r_k_main;
    double coil_r_k_series;
    double coil_r_x_bind;
    double coil_r_x_cb_start;
    double coil_r_beta;
    double coil_r_k_cb;
    double coil_r_x_eq;
    double coil_r_f_eq;

    /* 4-way nonlinear damper + Dahl friction parameters */
    double click_min;
    double click_max;
    double c_lsc_min;
    double c_lsc_max;
    double c_hsc_min;
    double c_hsc_max;
    double c_lsr_min;
    double c_lsr_max;
    double c_hsr_min;
    double c_hsr_max;
    double v_knee_c_base;
    double v_knee_r_base;
    double smooth_beta;
    double f_stict;
    double sigma_0;
    double sigma_1;
    double eps_v;

    /* Front/rear clicks: [lsc, hsc, lsr, hsr] */
    double clicks_front[4];
    double clicks_rear[4];
} TeRSuspensionV2Params;

typedef struct {
    double dz_4[4];
    double dz_dot_4[4];
    double z_fr_4[4];
    double delta_cmd;
    double phi;
    double fx_cp_4[4];
    double fy_cp_4[4];
    double fz_cp_4[4];
    double mz_cp_4[4];
    double r_loaded_4[4];
    double k_spring_f;
    double k_spring_r;
    double k_arb_f;
    double k_arb_r;
    double c_damp_f_scale;
    double c_damp_r_scale;
    int include_dahl;
} TeRSuspensionV2Input;

typedef struct {
    double f_susp_4[4];
    double f_spring_4[4];
    double f_damper_4[4];
    double f_bumpstop_4[4];
    double f_arb_4[4];
    double dz_fr_dt_4[4];
    double deltas_kin_4[4];
    double gammas_kin_4[4];
    double mrs_damper_4[4];
    double mrs_heave_4[4];
    double pot_travels_4[4];
    double dx_ek_4[4];
    double dy_ek_4[4];
    double dz_ek_4[4];
    double d_gamma_ek_4[4];
    double d_caster_ek_4[4];
    double d_delta_ek_4[4];
    double z_rc_f;
    double z_rc_r;
    double anti_dive_f;
    double anti_squat_r;
} TeRSuspensionV2Output;

void ter_suspension_v2_eval_4corners(
    const TeRSuspensionV2Params *p,
    const TeRSuspensionV2Input *in,
    TeRSuspensionV2Output *out
);

/* Run n_iters evaluations in pure C loop and return average microseconds per 4-corner call */
double ter_suspension_v2_benchmark_us(
    const TeRSuspensionV2Params *p,
    const TeRSuspensionV2Input *in,
    int n_iters,
    TeRSuspensionV2Output *out_last
);

#ifdef __cplusplus
}
#endif

#endif /* TER_SUSPENSION_V2_H */

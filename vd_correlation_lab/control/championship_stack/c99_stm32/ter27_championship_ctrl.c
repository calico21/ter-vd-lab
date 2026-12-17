#include "ter27_championship_ctrl.h"

#include <math.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Internal Float32 Helpers (Pure ASCII, Strict C99, Zero Heap)
 * ------------------------------------------------------------------------- */

#define TER27_PI_F 3.14159265358979323846f

static inline float clampf(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static inline float maxf(float a, float b) {
    return (a > b) ? a : b;
}

static inline float minf(float a, float b) {
    return (a < b) ? a : b;
}

static inline float sanitizef(float x, float fallback) {
    return isfinite(x) ? x : fallback;
}

static inline void add_flops(uint32_t *acc, uint32_t n) {
    if (acc != NULL) {
        *acc += n;
    }
}

/*
 * Deterministic small-matrix Cholesky factorization (n <= 4): A = L * L^T.
 * Returns 1 on success, 0 if not positive definite.
 */
static int chol_factor_n(int n, const float A[4][4], float L[4][4], uint32_t *flops) {
    int i, j, k;
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            L[i][j] = 0.0f;
        }
    }
    for (i = 0; i < n; ++i) {
        for (j = 0; j <= i; ++j) {
            float s = A[i][j];
            for (k = 0; k < j; ++k) {
                s -= L[i][k] * L[j][k];
            }
            if (i == j) {
                if (s <= 1e-7f) {
                    return 0;
                }
                L[i][j] = sqrtf(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    add_flops(flops, (uint32_t)(n * n * n / 3 + n * n));
    return 1;
}

/*
 * Solve (L * L^T) * x = b for n <= 4 given lower-triangular Cholesky factor L.
 */
static void chol_solve_n(int n, const float L[4][4], const float b[4], float x[4], uint32_t *flops) {
    float y[4];
    int i, k;

    for (i = 0; i < n; ++i) {
        float s = b[i];
        for (k = 0; k < i; ++k) {
            s -= L[i][k] * y[k];
        }
        y[i] = s / L[i][i];
    }
    for (i = n - 1; i >= 0; --i) {
        float s = y[i];
        for (k = i + 1; k < n; ++k) {
            s -= L[k][i] * x[k];
        }
        x[i] = s / L[i][i];
    }
    add_flops(flops, (uint32_t)(2 * n * n + 2 * n));
}

/*
 * Exact spectral condition number kappa(H) = lam_max / lam_min for 4x4 SPD H
 * via cyclic Jacobi eigenvalue sweeps (6 sweeps = 36 rotations).
 */
static float compute_kappa_4x4(const float H[4][4]) {
    float A[4][4];
    int i, j, sweep, p, q;

    for (i = 0; i < 4; ++i) {
        for (j = 0; j < 4; ++j) {
            A[i][j] = 0.5f * (H[i][j] + H[j][i]);
        }
    }

    for (sweep = 0; sweep < 6; ++sweep) {
        for (p = 0; p < 3; ++p) {
            for (q = p + 1; q < 4; ++q) {
                float apq = A[p][q];
                if (fabsf(apq) < 1e-10f) {
                    continue;
                }
                float app = A[p][p];
                float aqq = A[q][q];
                float tau = (aqq - app) / (2.0f * apq);
                float t = (tau >= 0.0f)
                    ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                    : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
                float c = 1.0f / sqrtf(1.0f + t * t);
                float s = t * c;

                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0f;
                A[q][p] = 0.0f;

                for (i = 0; i < 4; ++i) {
                    if (i != p && i != q) {
                        float aip = A[i][p];
                        float aiq = A[i][q];
                        A[i][p] = c * aip - s * aiq;
                        A[p][i] = A[i][p];
                        A[i][q] = s * aip + c * aiq;
                        A[q][i] = A[i][q];
                    }
                }
            }
        }
    }

    float lmin = A[0][0];
    float lmax = A[0][0];
    for (i = 1; i < 4; ++i) {
        if (A[i][i] < lmin) {
            lmin = A[i][i];
        }
        if (A[i][i] > lmax) {
            lmax = A[i][i];
        }
    }
    if (lmin <= 1e-9f) {
        return 1e9f;
    }
    return lmax / lmin;
}

/* -------------------------------------------------------------------------
 * Initialization
 * ------------------------------------------------------------------------- */

void ter27_params_init_default(ter27_params_t *p) {
    if (p == NULL) {
        return;
    }
    memset(p, 0, sizeof(*p));

    p->dt_s = 0.005f;

    /* TeR27 280 kg total mass with driver */
    p->mass_kg = 280.0f;
    p->izz_kgm2 = 79.58f;
    p->wheelbase_m = 1.540f;
    p->front_weight_dist = 0.45f;
    p->track_f_m = 1.230f;
    p->track_r_m = 1.230f;
    p->h_cog_m = 0.290f;
    p->r_wheel_m = 0.2032f;
    p->gravity_ms2 = 9.81f;
    p->j_wheel_kgm2 = 0.5075f; /* 0.32 + 0.0012 * 12.5^2 */

    /* Aero & suspension anti-geometry */
    p->air_density = 1.225f;
    p->cl_a_m2 = 4.68f;
    p->cd_a_m2 = 1.50f;
    p->base_cop_front = 0.48f;
    p->anti_dive_f = 0.569f;
    p->anti_squat_r = 0.412f;
    p->anti_lift_r = 0.150f;
    p->anti_lift_f = 0.080f;
    p->k_wheel_f_nm = 27410.0f;
    p->k_wheel_r_nm = 37591.0f;
    p->static_rh_f_m = 0.035f;
    p->static_rh_r_m = 0.035f;
    p->min_rh_f_m = 0.010f;
    p->pitch_vx_ramp_start_ms = 12.0f;
    p->pitch_vx_full_ms = 18.0f;

    /* In-hub PMSM + inverter */
    p->gear_ratio = 12.5f;
    p->t_motor_peak_nm = 25.0f;
    p->t_nom_wheel_nm = 312.5f;
    p->kt_nm_per_arms = 0.26f;
    p->base_speed_rpm = 9500.0f;
    p->motor_max_rpm = 18600.0f;
    p->v_dc_nom_v = 540.0f;
    p->r_phase_25c_ohm = 0.135f;
    p->alpha_cu_per_k = 0.00393f;
    p->t_ref_c = 25.0f;
    p->v_ce0_v = 0.85f;
    p->r_on_ohm = 0.012f;
    p->f_sw_hz = 16000.0f;
    p->k_sw_j_per_a = 1.85e-4f;
    p->id_max_arms = 55.0f;
    p->k_fw_gain = 1.0f;
    p->c_iron_w_per_rads2 = 1.2e-4f;
    p->eta_gear = 0.965f;
    p->temp_derate_start_c = 135.0f;
    p->temp_derate_end_c = 155.0f;

    /* CAN delay compensator */
    p->can_delay_steps = 25;
    p->c_alpha_f_n_rad = 32000.0f;
    p->c_alpha_r_n_rad = 36000.0f;

    /* MTTE / DOB traction limiter */
    p->mtte_tau_f_s = 0.012f;
    p->mtte_alpha_relax = 1.08f;
    p->mtte_k_tmdot = 0.004f;
    p->mtte_min_launch_nm = 45.0f;

    /* BSPD Guard (FSAE EV 2.3 / T 11.6) */
    p->bspd_p_hard_bar = 30.0f;
    p->bspd_hard_frac = 0.65f;
    p->bspd_p_light_bar = 3.0f;
    p->bspd_hyst_bar = 2.0f;
    p->bspd_tau_s = 0.020f;
    p->bspd_light_p_max_w = 2500.0f;
    p->bspd_trip_p_dc_w = 5000.0f;

    /* 500 ms Moving-Average DC Power Supervisor */
    p->p_dc_avg_max_w = 80000.0f;
    p->p_dc_avg_target_w = 79920.0f;
    p->p_dc_inst_max_w = 79950.0f;
    p->p_dc_regen_limit_w = 25000.0f;
    p->p_dc_regen_target_w = 24950.0f;

    /* Yaw reference & Beal-Gerdes CBF */
    p->k_u_low_s2_m = 0.0012f;
    p->k_u_high_s2_m = 0.0028f;
    p->vx_ku_low_ms = 8.0f;
    p->vx_ku_high_ms = 28.0f;
    p->kp_yaw_nm_per_rads = 420.0f;
    p->kff_delta_dot_nm_s_rad = 45.0f;
    p->alpha_peak_deg = 6.2f;
    p->cbf_gamma_r = 12.0f;
    p->cbf_gamma_beta = 10.0f;
    p->cbf_r_margin = 0.96f;

    /* Conic-AL-QP weights & solver params */
    p->w_fx = 14.0f;
    p->w_mz = 20.0f;
    p->w_pitch = 6.0f;
    p->w_elec = 1.2f;
    p->w_reg = 0.25f;
    p->rho_box = 6.0f;
    p->rho_ineq = 8.0f;
    p->kkt_primal_tol = 2.0e-3f;
    p->kkt_dual_tol = 2.0e-3f;
}

void ter27_ctrl_init(ter27_ctrl_ctx_t *ctx, const ter27_params_t *params) {
    if (ctx == NULL) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    if (params != NULL) {
        ctx->params = *params;
    } else {
        ter27_params_init_default(&ctx->params);
    }
    ctx->can_comp.delay_steps = ctx->params.can_delay_steps;
}

size_t ter27_ctrl_sizeof_ctx(void) {
    return sizeof(ter27_ctrl_ctx_t);
}

/* -------------------------------------------------------------------------
 * Module 1: 25-step CAN 125 ms Ring Buffer Latency Compensator
 * ------------------------------------------------------------------------- */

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
) {
    int32_t n_delay = (delay_override > 0) ? delay_override : p->can_delay_steps;
    if (n_delay < TER27_CAN_MIN_DELAY) {
        n_delay = TER27_CAN_MIN_DELAY;
    }
    if (n_delay > TER27_CAN_MAX_DELAY) {
        n_delay = TER27_CAN_MAX_DELAY;
    }
    comp->delay_steps = n_delay;

    comp->ring[comp->head].fx_cmd_n = sanitizef(fx_cmd_now, 0.0f);
    comp->ring[comp->head].mz_cmd_nm = sanitizef(mz_cmd_now, 0.0f);
    comp->ring[comp->head].delta_rad = sanitizef(delta_now, 0.0f);
    comp->head = (comp->head + 1) & (TER27_CAN_BUF_CAP - 1);
    if (comp->count < TER27_CAN_BUF_CAP) {
        comp->count++;
    }

    int32_t steps = (comp->count < n_delay) ? comp->count : n_delay;
    float vx = sanitizef(vx_meas, 0.0f);
    float vy = sanitizef(vy_meas, 0.0f);
    float r = sanitizef(r_meas, 0.0f);

    float dt = p->dt_s;
    float inv_m = 1.0f / maxf(p->mass_kg, 50.0f);
    float inv_izz = 1.0f / maxf(p->izz_kgm2, 20.0f);
    float lf = p->wheelbase_m * (1.0f - p->front_weight_dist);
    float lr = p->wheelbase_m * p->front_weight_dist;
    float drag_k = 0.5f * p->air_density * p->cd_a_m2;
    float caf = p->c_alpha_f_n_rad;
    float car = p->c_alpha_r_n_rad;

    add_flops(flops_out, 12U);

    int32_t start_idx = (comp->head - steps + TER27_CAN_BUF_CAP) & (TER27_CAN_BUF_CAP - 1);
    for (int32_t s = 0; s < steps; ++s) {
        int32_t idx = (start_idx + s) & (TER27_CAN_BUF_CAP - 1);
        float fx_c = comp->ring[idx].fx_cmd_n;
        float mz_c = comp->ring[idx].mz_cmd_nm;
        float del = comp->ring[idx].delta_rad;

        float vx_safe = maxf(vx, 1.5f);
        float inv_vx = 1.0f / vx_safe;
        float alpha_f = clampf(del - (vy + lf * r) * inv_vx, -0.25f, 0.25f);
        float alpha_r = clampf(-(vy - lr * r) * inv_vx, -0.25f, 0.25f);

        float fy_f = caf * alpha_f;
        float fy_r = car * alpha_r;
        float f_drag = drag_k * vx * fabsf(vx);

        float vx_dot = (fx_c - f_drag) * inv_m + vy * r;
        float vy_dot = (fy_f + fy_r) * inv_m - vx * r;
        float r_dot = (lf * fy_f - lr * fy_r + mz_c) * inv_izz;

        vx = clampf(vx + dt * vx_dot, 0.0f, 50.0f);
        vy = clampf(vy + dt * vy_dot, -12.0f, 12.0f);
        r = clampf(r + dt * r_dot, -5.0f, 5.0f);

        add_flops(flops_out, 36U);
    }

    comp->vx_comp_ms = vx;
    comp->vy_comp_ms = vy;
    comp->r_comp_rads = r;
}

/* -------------------------------------------------------------------------
 * Module 2: MTTE / DOB Traction Limiter (tau_f in [8, 15] ms + aero + T_m_dot)
 * ------------------------------------------------------------------------- */

void ter27_mtte_dob_step(
    ter27_mtte_dob_t *mtte,
    const ter27_params_t *p,
    const float omega_w[TER27_NUM_WHEELS],
    const float t_applied_prev[TER27_NUM_WHEELS],
    float vx_ms,
    float t_upper_out[TER27_NUM_WHEELS],
    uint32_t *flops_out
) {
    float tau_f = clampf(p->mtte_tau_f_s, 0.008f, 0.015f);
    float dt = p->dt_s;
    float alpha_f = 1.0f - expf(-dt / tau_f);
    float inv_tau = 1.0f / tau_f;
    float inv_dt = 1.0f / maxf(dt, 1e-4f);

    float t_peak_w = p->t_motor_peak_nm * p->gear_ratio;
    float f_drag = 0.5f * p->air_density * p->cd_a_m2 * maxf(vx_ms, 0.0f) * maxf(vx_ms, 0.0f);
    float t_drag_per_wheel = 0.25f * f_drag * p->r_wheel_m;

    add_flops(flops_out, 14U);

    if (!mtte->initialized) {
        for (int i = 0; i < TER27_NUM_WHEELS; ++i) {
            mtte->omega_filt[i] = sanitizef(omega_w[i], 0.0f);
            mtte->t_filt[i] = sanitizef(t_applied_prev[i], 0.0f);
            mtte->t_prev[i] = mtte->t_filt[i];
            mtte->t_mdot_filt[i] = 0.0f;
            mtte->t_d_hat[i] = mtte->t_filt[i];
            mtte->t_upper_lim[i] = t_peak_w;
            t_upper_out[i] = t_peak_w;
        }
        mtte->initialized = 1U;
        return;
    }

    for (int i = 0; i < TER27_NUM_WHEELS; ++i) {
        float om = sanitizef(omega_w[i], 0.0f);
        float t_in = sanitizef(t_applied_prev[i], 0.0f);

        /* Identical LPF Q(s) = 1 / (tau_f * s + 1) */
        mtte->t_filt[i] += alpha_f * (t_in - mtte->t_filt[i]);
        float om_dot_filt = (om - mtte->omega_filt[i]) * inv_tau;
        mtte->omega_filt[i] += alpha_f * (om - mtte->omega_filt[i]);

        /* Road reaction torque estimate T_d_hat */
        float t_d = mtte->t_filt[i] - p->j_wheel_kgm2 * om_dot_filt;
        mtte->t_d_hat[i] = t_d;

        /* T_m_dot compensation */
        float t_mdot_raw = (t_in - mtte->t_prev[i]) * inv_dt;
        mtte->t_mdot_filt[i] += alpha_f * (t_mdot_raw - mtte->t_mdot_filt[i]);
        mtte->t_prev[i] = t_in;

        float omega_ref = maxf(vx_ms, 0.5f) / maxf(p->r_wheel_m, 0.1f);
        float excess_spin = om - omega_ref * 1.04f;
        float t_lim = t_peak_w;
        if (excess_spin > 0.0f && t_in > 5.0f) {
            float t_mtte = p->mtte_alpha_relax * maxf(t_d, 0.0f)
                         + t_drag_per_wheel
                         + p->mtte_k_tmdot * mtte->t_mdot_filt[i];
            float floor_nm = (vx_ms < 2.0f) ? p->mtte_min_launch_nm : 10.0f;
            t_lim = clampf(t_mtte, floor_nm, t_peak_w);
        }
        mtte->t_upper_lim[i] = t_lim;
        t_upper_out[i] = t_lim;

        add_flops(flops_out, 26U);
    }
}

/* -------------------------------------------------------------------------
 * Electrical Power & Loss Evaluator (1-to-1 with ConicTorqueAllocator)
 * ------------------------------------------------------------------------- */

float ter27_eval_dc_power_w(
    const ter27_params_t *p,
    const float t_wheel[TER27_NUM_WHEELS],
    const float omega_w[TER27_NUM_WHEELS],
    const float temp_c[TER27_NUM_WHEELS],
    float v_dc_v,
    float *p_mech_out_w,
    float *p_loss_out_w,
    uint32_t *flops_out
) {
    const float two_pi_over_60 = 2.0f * TER27_PI_F / 60.0f;
    float inv_ng_kt = 1.0f / (p->gear_ratio * p->kt_nm_per_arms);
    float a1_inv = 3.0f * p->v_ce0_v + p->k_sw_j_per_a * p->f_sw_hz;
    float c0_gear = 1.0f - p->eta_gear;
    float v_ratio = maxf(v_dc_v / p->v_dc_nom_v, 0.5f);
    float om_base = p->base_speed_rpm * two_pi_over_60 * v_ratio;

    float p_dc_tot = 0.0f;
    float p_mech_tot = 0.0f;
    float p_loss_tot = 0.0f;

    add_flops(flops_out, 10U);

    for (int i = 0; i < TER27_NUM_WHEELS; ++i) {
        float tw = sanitizef(t_wheel[i], 0.0f);
        float om = sanitizef(omega_w[i], 0.0f);
        float om_m = fabsf(om) * p->gear_ratio;
        float iq = fabsf(tw) * inv_ng_kt;

        float id_fw = 0.0f;
        if (om_m > om_base) {
            float fw_frac = maxf(0.0f, 1.0f - om_base / maxf(om_m, 1.0f));
            id_fw = p->k_fw_gain * fw_frac * p->id_max_arms;
        }
        float i_rms_sq = iq * iq + id_fw * id_fw;
        float i_rms = sqrtf(i_rms_sq);

        float tc = clampf(sanitizef(temp_c[i], 55.0f), -20.0f, 180.0f);
        float r_ph = p->r_phase_25c_ohm * (1.0f + p->alpha_cu_per_k * (tc - p->t_ref_c));

        float p_cu = 3.0f * i_rms_sq * r_ph;
        float p_inv = a1_inv * i_rms + 3.0f * p->r_on_ohm * i_rms_sq;
        float p_mech = tw * om;
        float p_iron_gear = p->c_iron_w_per_rads2 * (om_m * om_m) + c0_gear * fabsf(p_mech);
        float p_loss = p_cu + p_inv + p_iron_gear;

        p_mech_tot += p_mech;
        p_loss_tot += p_loss;
        p_dc_tot += (p_mech + p_loss);

        add_flops(flops_out, 30U);
    }

    if (p_mech_out_w != NULL) {
        *p_mech_out_w = p_mech_tot;
    }
    if (p_loss_out_w != NULL) {
        *p_loss_out_w = p_loss_tot;
    }
    return p_dc_tot;
}

/* -------------------------------------------------------------------------
 * Module 3: Deterministic BSPD Guard (FSAE EV 2.3 / T 11.6)
 * ------------------------------------------------------------------------- */

uint8_t ter27_bspd_update_state(
    ter27_bspd_guard_t *bspd,
    const ter27_params_t *p,
    float p_brake_bar,
    float fx_req_n,
    uint32_t *flops_out
) {
    float p_raw = maxf(0.0f, sanitizef(p_brake_bar, 0.0f));
    float alpha = p->dt_s / (p->bspd_tau_s + p->dt_s);
    bspd->p_brake_filt_bar += alpha * (p_raw - bspd->p_brake_filt_bar);

    float hard_eng = p->bspd_hard_frac * p->bspd_p_hard_bar;
    float hard_rel = maxf(0.0f, hard_eng - p->bspd_hyst_bar);
    float light_eng = p->bspd_p_light_bar;
    float light_rel = maxf(0.0f, light_eng - p->bspd_hyst_bar);

    if (bspd->state == TER27_BSPD_HARD_BRAKE) {
        if (bspd->p_brake_filt_bar < hard_rel && p_raw < hard_rel) {
            if (bspd->p_brake_filt_bar >= light_rel || p_raw >= light_eng) {
                bspd->state = TER27_BSPD_LIGHT_TRAIL;
            } else {
                bspd->state = TER27_BSPD_OFF;
            }
        }
    } else if (bspd->state == TER27_BSPD_LIGHT_TRAIL) {
        if (p_raw > hard_eng || bspd->p_brake_filt_bar > hard_eng) {
            bspd->state = TER27_BSPD_HARD_BRAKE;
        } else if (bspd->p_brake_filt_bar < light_rel && p_raw < light_rel) {
            bspd->state = TER27_BSPD_OFF;
        }
    } else {
        if (p_raw > hard_eng || bspd->p_brake_filt_bar > hard_eng) {
            bspd->state = TER27_BSPD_HARD_BRAKE;
        } else if (p_raw > light_eng || bspd->p_brake_filt_bar > light_eng) {
            bspd->state = TER27_BSPD_LIGHT_TRAIL;
        }
    }

    if (fx_req_n < -150.0f && bspd->state == TER27_BSPD_OFF && p_raw > 0.5f) {
        bspd->state = TER27_BSPD_LIGHT_TRAIL;
    }

    add_flops(flops_out, 12U);
    return bspd->state;
}

/* -------------------------------------------------------------------------
 * Module 4: 500 ms (100-sample @ 200 Hz) Moving-Average DC Power Supervisor
 * ------------------------------------------------------------------------- */

float ter27_pwr_sup_budget_w(
    const ter27_pwr_sup_t *sup,
    const ter27_params_t *p,
    uint32_t *flops_out
) {
    /* O(1) running sum minus oldest entry (re-synced every 100 steps) */
    float oldest = sup->p_dc_ring_w[sup->idx];
    float sum_prev = sup->sum_w - oldest;
    float budget_avg = (float)TER27_PWR_WINDOW * p->p_dc_avg_target_w - sum_prev;
    add_flops(flops_out, 4U);
    return clampf(budget_avg, 0.0f, p->p_dc_inst_max_w);
}

uint8_t ter27_pwr_sup_record_w(
    ter27_pwr_sup_t *sup,
    const ter27_params_t *p,
    float p_dc_w,
    float *avg_500ms_out_w,
    uint32_t *flops_out
) {
    float oldest = sup->p_dc_ring_w[sup->idx];
    sup->p_dc_ring_w[sup->idx] = p_dc_w;
    sup->idx = (sup->idx + 1) % TER27_PWR_WINDOW;

    if (sup->idx == 0) {
        /* Exact periodic refresh once per 500 ms window to prevent float32 drift */
        float sum_all = 0.0f;
        for (int i = 0; i < TER27_PWR_WINDOW; ++i) {
            sum_all += sup->p_dc_ring_w[i];
        }
        sup->sum_w = sum_all;
        add_flops(flops_out, (uint32_t)(TER27_PWR_WINDOW + 1));
    } else {
        sup->sum_w = sup->sum_w - oldest + p_dc_w;
        add_flops(flops_out, 3U);
    }

    float avg_w = sup->sum_w / (float)TER27_PWR_WINDOW;
    sup->last_p_dc_w = p_dc_w;
    sup->avg_500ms_w = avg_w;
    if (avg_500ms_out_w != NULL) {
        *avg_500ms_out_w = avg_w;
    }
    return (avg_w > p->p_dc_avg_max_w + 1e-3f) ? 1U : 0U;
}

/* -------------------------------------------------------------------------
 * Module 5: Explicit KKT Fast-Path & 16-Iter Warm-Start Conic-AL-QP
 *   Exact 1-to-1 mathematical parity with ConicTorqueAllocator
 * ------------------------------------------------------------------------- */

static int try_kkt_fast_path(
    const ter27_params_t *p,
    const float H[4][4],
    const float g[4],
    const float u_lo[4],
    const float u_hi[4],
    const float A[TER27_NUM_LIN_INEQ][4],
    const float b[TER27_NUM_LIN_INEQ],
    uint16_t mask,
    float x_out[4],
    uint32_t *flops_out
) {
    int fixed_idx[4];
    int free_idx[4];
    float fixed_vals[4];
    int fixed_type[4]; /* -1=lb, +1=ub, 0=eq */
    int n_fixed = 0;
    int n_free = 0;

    for (int i = 0; i < 4; ++i) {
        uint8_t lb_act = (uint8_t)((mask >> i) & 1U);
        uint8_t ub_act = (uint8_t)((mask >> (i + 4)) & 1U);
        if ((u_hi[i] - u_lo[i]) <= 1e-6f) {
            fixed_idx[n_fixed] = i;
            fixed_vals[n_fixed] = 0.5f * (u_lo[i] + u_hi[i]);
            fixed_type[n_fixed] = 0;
            n_fixed++;
        } else if (lb_act && ub_act) {
            return 0;
        } else if (lb_act) {
            fixed_idx[n_fixed] = i;
            fixed_vals[n_fixed] = u_lo[i];
            fixed_type[n_fixed] = -1;
            n_fixed++;
        } else if (ub_act) {
            fixed_idx[n_fixed] = i;
            fixed_vals[n_fixed] = u_hi[i];
            fixed_type[n_fixed] = +1;
            n_fixed++;
        } else {
            free_idx[n_free++] = i;
        }
    }

    int lin_idx[TER27_NUM_LIN_INEQ];
    int m_lin = 0;
    for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
        if ((mask >> (j + 8)) & 1U) {
            lin_idx[m_lin++] = j;
        }
    }
    if (m_lin > n_free) {
        return 0;
    }

    float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < n_fixed; ++k) {
        x[fixed_idx[k]] = fixed_vals[k];
    }

    float lam_lin[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (n_free > 0) {
        float H_ff[4][4];
        float L_ff[4][4];
        float rhs_f[4];
        float x_0[4];

        for (int a = 0; a < n_free; ++a) {
            int ia = free_idx[a];
            float rhs = -g[ia];
            for (int k = 0; k < n_fixed; ++k) {
                rhs -= H[ia][fixed_idx[k]] * fixed_vals[k];
            }
            rhs_f[a] = rhs;
            for (int b_i = 0; b_i < n_free; ++b_i) {
                H_ff[a][b_i] = H[ia][free_idx[b_i]];
            }
        }

        if (!chol_factor_n(n_free, H_ff, L_ff, flops_out)) {
            return 0;
        }
        chol_solve_n(n_free, L_ff, rhs_f, x_0, flops_out);

        float x_free[4];
        if (m_lin == 0) {
            for (int a = 0; a < n_free; ++a) {
                x_free[a] = x_0[a];
            }
        } else {
            float A_act_f[4][4];
            float b_act[4];
            float Hinv_AT[4][4]; /* n_free x m_lin */
            float S[4][4];
            float L_S[4][4];
            float res_lin[4];

            for (int c = 0; c < m_lin; ++c) {
                int j = lin_idx[c];
                float bj = b[j];
                for (int k = 0; k < n_fixed; ++k) {
                    bj -= A[j][fixed_idx[k]] * fixed_vals[k];
                }
                b_act[c] = bj;
                float col_rhs[4];
                float col_sol[4];
                for (int a = 0; a < n_free; ++a) {
                    A_act_f[c][a] = A[j][free_idx[a]];
                    col_rhs[a] = A_act_f[c][a];
                }
                chol_solve_n(n_free, L_ff, col_rhs, col_sol, flops_out);
                for (int a = 0; a < n_free; ++a) {
                    Hinv_AT[a][c] = col_sol[a];
                }
            }

            for (int r = 0; r < m_lin; ++r) {
                float r_val = -b_act[r];
                for (int a = 0; a < n_free; ++a) {
                    r_val += A_act_f[r][a] * x_0[a];
                }
                res_lin[r] = r_val;
                for (int c = 0; c < m_lin; ++c) {
                    float s_rc = 0.0f;
                    for (int a = 0; a < n_free; ++a) {
                        s_rc += A_act_f[r][a] * Hinv_AT[a][c];
                    }
                    S[r][c] = s_rc;
                }
            }

            if (!chol_factor_n(m_lin, S, L_S, flops_out)) {
                return 0;
            }
            chol_solve_n(m_lin, L_S, res_lin, lam_lin, flops_out);

            for (int a = 0; a < n_free; ++a) {
                float val = x_0[a];
                for (int c = 0; c < m_lin; ++c) {
                    val -= Hinv_AT[a][c] * lam_lin[c];
                }
                x_free[a] = val;
            }
            add_flops(flops_out, (uint32_t)(2 * m_lin * m_lin * n_free + 4 * m_lin * n_free));
        }

        for (int a = 0; a < n_free; ++a) {
            x[free_idx[a]] = x_free[a];
        }
    }

    /* 1. Dual feasibility for active linear inequalities */
    float tol_d = p->kkt_dual_tol;
    for (int c = 0; c < m_lin; ++c) {
        if (lam_lin[c] < -tol_d) {
            return 0;
        }
    }

    /* 2. Dual feasibility for active box bounds */
    float grad_L[4];
    for (int i = 0; i < 4; ++i) {
        float gi = g[i];
        for (int j = 0; j < 4; ++j) {
            gi += H[i][j] * x[j];
        }
        for (int c = 0; c < m_lin; ++c) {
            gi += A[lin_idx[c]][i] * lam_lin[c];
        }
        grad_L[i] = gi;
    }

    for (int k = 0; k < n_fixed; ++k) {
        int wi = fixed_idx[k];
        if (fixed_type[k] == -1 && grad_L[wi] < -tol_d) {
            return 0;
        }
        if (fixed_type[k] == +1 && (-grad_L[wi]) < -tol_d) {
            return 0;
        }
    }

    /* 3. Primal feasibility (box + all 5 linear inequalities) */
    float tol_p = p->kkt_primal_tol;
    for (int i = 0; i < 4; ++i) {
        if (x[i] < u_lo[i] - tol_p || x[i] > u_hi[i] + tol_p) {
            return 0;
        }
    }
    for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
        float ax = 0.0f;
        for (int i = 0; i < 4; ++i) {
            ax += A[j][i] * x[i];
        }
        if (ax > b[j] + tol_p) {
            return 0;
        }
    }

    add_flops(flops_out, 72U);

    for (int i = 0; i < 4; ++i) {
        x_out[i] = clampf(x[i], u_lo[i], u_hi[i]);
    }
    return 1;
}

static uint16_t solve_conic_alqp(
    ter27_conic_qp_t *qp,
    const ter27_params_t *p,
    const float H[4][4],
    const float g[4],
    const float u_lo[4],
    const float u_hi[4],
    const float A[TER27_NUM_LIN_INEQ][4],
    const float b[TER27_NUM_LIN_INEQ],
    float x_out[4],
    uint32_t *flops_out
) {
    float rho_b = p->rho_box;
    float rho_i = p->rho_ineq;

    /* Pre-factor P = H + rho_b * I + rho_i * A^T A once per cycle */
    float P[4][4];
    float L[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float ata = 0.0f;
            for (int r = 0; r < TER27_NUM_LIN_INEQ; ++r) {
                ata += A[r][i] * A[r][j];
            }
            P[i][j] = H[i][j] + rho_i * ata;
        }
        P[i][i] += rho_b;
    }
    add_flops(flops_out, 180U);

    if (!chol_factor_n(4, P, L, flops_out)) {
        for (int i = 0; i < 4; ++i) {
            P[i][i] += 1e-3f;
        }
        chol_factor_n(4, P, L, flops_out);
    }

    float z_box[4];
    float y_box[4];
    float z_ineq[TER27_NUM_LIN_INEQ];
    float y_ineq[TER27_NUM_LIN_INEQ];

    if (qp->has_prev) {
        for (int i = 0; i < 4; ++i) {
            z_box[i] = clampf(qp->z_box_prev[i], u_lo[i], u_hi[i]);
            y_box[i] = qp->y_box_prev[i];
        }
        for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
            z_ineq[j] = minf(qp->z_ineq_prev[j], b[j]);
            y_ineq[j] = qp->y_ineq_prev[j];
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            z_box[i] = clampf(0.0f, u_lo[i], u_hi[i]);
            y_box[i] = 0.0f;
        }
        for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
            z_ineq[j] = minf(0.0f, b[j]);
            y_ineq[j] = 0.0f;
        }
    }

    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = z_box[i];
    }

    for (int iter = 0; iter < TER27_ALQP_MAX_ITERS; ++iter) {
        float rhs[4];
        float diff_ineq[TER27_NUM_LIN_INEQ];
        for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
            diff_ineq[j] = z_ineq[j] - y_ineq[j];
        }
        for (int i = 0; i < 4; ++i) {
            float at_d = 0.0f;
            for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
                at_d += A[j][i] * diff_ineq[j];
            }
            rhs[i] = -g[i] + rho_b * (z_box[i] - y_box[i]) + rho_i * at_d;
        }

        chol_solve_n(4, L, rhs, x, flops_out);

        for (int i = 0; i < 4; ++i) {
            z_box[i] = clampf(x[i] + y_box[i], u_lo[i], u_hi[i]);
            y_box[i] += (x[i] - z_box[i]);
        }

        for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
            float ax = 0.0f;
            for (int i = 0; i < 4; ++i) {
                ax += A[j][i] * x[i];
            }
            z_ineq[j] = minf(ax + y_ineq[j], b[j]);
            y_ineq[j] += (ax - z_ineq[j]);
        }

        add_flops(flops_out, 118U);
    }

    for (int i = 0; i < 4; ++i) {
        qp->x_prev[i] = x[i];
        qp->z_box_prev[i] = z_box[i];
        qp->y_box_prev[i] = y_box[i];
        x_out[i] = z_box[i];
    }
    for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
        qp->z_ineq_prev[j] = z_ineq[j];
        qp->y_ineq_prev[j] = y_ineq[j];
    }

    uint16_t mask = 0U;
    const float eps_act = 1.5e-3f;
    for (int i = 0; i < 4; ++i) {
        if ((u_hi[i] - u_lo[i]) <= 1e-6f) {
            mask |= (uint16_t)(1U << i);
        } else if (x_out[i] <= u_lo[i] + eps_act && y_box[i] < -1e-4f) {
            mask |= (uint16_t)(1U << i);
        } else if (x_out[i] >= u_hi[i] - eps_act && y_box[i] > 1e-4f) {
            mask |= (uint16_t)(1U << (i + 4));
        }
    }
    for (int j = 0; j < TER27_NUM_LIN_INEQ; ++j) {
        float ax = 0.0f;
        for (int i = 0; i < 4; ++i) {
            ax += A[j][i] * x_out[i];
        }
        if (ax >= b[j] - eps_act && y_ineq[j] > 1e-4f) {
            mask |= (uint16_t)(1U << (j + 8));
        }
    }
    return mask;
}

/* -------------------------------------------------------------------------
 * Unified Conic-AL-QP + BSPD + 500 ms Power Supervisor Step
 * ------------------------------------------------------------------------- */

void ter27_conic_alloc_step(
    ter27_ctrl_ctx_t *ctx,
    const ter27_ctrl_in_t *in,
    const float *t_max_ext_4,
    ter27_ctrl_out_t *out,
    uint32_t *flops_out
) {
    const ter27_params_t *p = &ctx->params;
    const float two_pi_over_60 = 2.0f * TER27_PI_F / 60.0f;

    float lf = p->wheelbase_m * (1.0f - p->front_weight_dist);
    float lr = p->wheelbase_m * p->front_weight_dist;
    float k_pitch = 2.0f * p->k_wheel_f_nm * lf * lf + 2.0f * p->k_wheel_r_nm * lr * lr;
    float k_heave = 2.0f * (p->k_wheel_f_nm + p->k_wheel_r_nm);
    float inv_ng_kt = 1.0f / (p->gear_ratio * p->kt_nm_per_arms);

    float fx_scale = 4.0f * p->t_nom_wheel_nm / p->r_wheel_m;
    float mz_scale = 2.0f * (0.5f * p->track_f_m) * (p->t_nom_wheel_nm / p->r_wheel_m);
    float mpitch_scale = fx_scale * p->h_cog_m;
    float p_scale = p->p_dc_avg_max_w;

    float vx_s = maxf(sanitizef(in->vx_meas_ms, 0.1f), 0.1f);
    float delta = sanitizef(in->delta_rad, 0.0f);
    float cos_d = cosf(delta);
    float sin_d = sinf(delta);

    float om_4[4], fz_4[4], fy_4[4], mu_4[4], temps_4[4];
    float mu_eff = 0.0f;
    for (int i = 0; i < 4; ++i) {
        om_4[i] = sanitizef(in->omega_w_rads[i], 0.0f);
        fz_4[i] = maxf(sanitizef(in->fz_n[i], 500.0f), 20.0f);
        fy_4[i] = sanitizef(in->fy_n[i], 0.0f);
        mu_4[i] = maxf(sanitizef(in->mu_est[i], 1.0f), 0.10f);
        temps_4[i] = sanitizef(in->temp_motor_c[i], 55.0f);
        mu_eff += mu_4[i];
    }
    mu_eff *= 0.25f;

    /* 1. BSPD state update */
    uint8_t bspd_state = ter27_bspd_update_state(&ctx->bspd, p, in->p_brake_bar, in->fx_req_n, flops_out);

    /* 2. 500 ms DC Power Supervisor budget */
    float p_dc_budget_w = ter27_pwr_sup_budget_w(&ctx->pwr_sup, p, flops_out);
    if (bspd_state == TER27_BSPD_LIGHT_TRAIL) {
        p_dc_budget_w = minf(p_dc_budget_w, p->bspd_light_p_max_w);
    } else if (bspd_state == TER27_BSPD_HARD_BRAKE) {
        p_dc_budget_w = 0.0f;
    }

    /* 3. Exact SOC friction-ellipse projection + motor FW/thermal ceiling */
    float v_ratio = maxf(in->v_dc_v / p->v_dc_nom_v, 0.5f);
    float om_base = p->base_speed_rpm * two_pi_over_60 * v_ratio;
    float om_max = p->motor_max_rpm * two_pi_over_60;
    float om_taper = 0.96f * om_max;

    float t_lo_4[4], t_hi_4[4], u_lo[4], u_hi[4];
    uint8_t en_mask = (in->wheel_enable_mask == 0U) ? 0x0FU : in->wheel_enable_mask;

    for (int i = 0; i < 4; ++i) {
        float rmax = maxf(mu_4[i] * fz_4[i], 1.0f);
        float uy = minf(fabsf(fy_4[i]) / rmax, 1.0f);
        float fx_cap = rmax * sqrtf(maxf(0.0f, 1.0f - uy * uy));
        float t_soc = fx_cap * p->r_wheel_m;

        float om_m = fabsf(om_4[i]) * p->gear_ratio;
        float t_fw = (om_m <= om_base)
            ? p->t_nom_wheel_nm
            : p->t_nom_wheel_nm * (om_base / maxf(om_m, 1.0f));
        float speed_scale = (om_m <= om_taper)
            ? 1.0f
            : clampf((om_max - om_m) / maxf(om_max - om_taper, 1.0f), 0.0f, 1.0f);
        float therm_scale = (temps_4[i] <= p->temp_derate_start_c)
            ? 1.0f
            : clampf((p->temp_derate_end_c - temps_4[i])
                     / maxf(p->temp_derate_end_c - p->temp_derate_start_c, 1.0f), 0.2f, 1.0f);
        float t_fw_cap = t_fw * speed_scale * therm_scale;

        float t_hi = minf(t_soc, t_fw_cap);
        float t_lo = -t_hi;

        if (t_max_ext_4 != NULL) {
            t_hi = minf(t_hi, t_max_ext_4[i]);
        }
        if (bspd_state == TER27_BSPD_HARD_BRAKE) {
            t_hi = minf(t_hi, 0.0f);
        }
        if ((en_mask & (uint8_t)(1U << i)) == 0U) {
            t_hi = 0.0f;
            t_lo = 0.0f;
        }
        if (t_lo > t_hi) {
            t_lo = t_hi;
        }
        t_lo_4[i] = t_lo;
        t_hi_4[i] = t_hi;
        u_lo[i] = t_lo / p->t_nom_wheel_nm;
        u_hi[i] = t_hi / p->t_nom_wheel_nm;
    }

    /* 4. Reference yaw rate K_u(vx), steering-rate feedforward & Beal-Gerdes CBF */
    float vx_y = maxf(vx_s, 0.5f);
    float ku_frac = clampf((vx_y - p->vx_ku_low_ms) / maxf(p->vx_ku_high_ms - p->vx_ku_low_ms, 0.5f), 0.0f, 1.0f);
    float k_u = p->k_u_low_s2_m + ku_frac * (p->k_u_high_s2_m - p->k_u_low_s2_m);
    float r_kin = (vx_y / (p->wheelbase_m + k_u * vx_y * vx_y)) * delta;
    float r_lim = p->cbf_r_margin * maxf(mu_eff, 0.2f) * p->gravity_ms2 / maxf(vx_y, 2.0f);
    float r_ref = clampf(r_kin, -r_lim, r_lim);
    float v_ff_scale = minf(vx_y / 10.0f, 1.5f);
    float mz_ff = p->kff_delta_dot_nm_s_rad * in->delta_dot_rads * v_ff_scale;
    float mz_target = in->use_mz_req_override
        ? (in->mz_req_nm + mz_ff)
        : (p->kp_yaw_nm_per_rads * (r_ref - in->r_meas_rads) + mz_ff);

    float vx_cbf = maxf(vx_s, 2.5f);
    float beta = atan2f(in->vy_meas_ms, vx_cbf);
    float alpha_r = beta - (lr * in->r_meas_rads) / vx_cbf;
    float alpha_max = p->alpha_peak_deg * (TER27_PI_F / 180.0f);
    float r_max_cbf = p->cbf_r_margin * maxf(mu_eff, 0.2f) * p->gravity_ms2 / vx_cbf;

    float mz_hi_r = p->izz_kgm2 * p->cbf_gamma_r * (r_max_cbf - in->r_meas_rads) - in->mz_nom_nm;
    float mz_lo_r = -p->izz_kgm2 * p->cbf_gamma_r * (r_max_cbf + in->r_meas_rads) - in->mz_nom_nm;
    float gain_ar = p->izz_kgm2 * vx_cbf / lr;
    float mz_lo_ar = -gain_ar * (p->cbf_gamma_beta * (alpha_max - alpha_r) - in->beta_dot_rads) - in->mz_nom_nm;
    float mz_hi_ar = gain_ar * (p->cbf_gamma_beta * (alpha_max + alpha_r) + in->beta_dot_rads) - in->mz_nom_nm;

    float mz_cbf_lo = maxf(mz_lo_r, mz_lo_ar);
    float mz_cbf_hi = minf(mz_hi_r, mz_hi_ar);
    if (mz_cbf_lo > mz_cbf_hi) {
        float mid = 0.5f * (mz_cbf_lo + mz_cbf_hi);
        mz_cbf_lo = mid - 5.0f;
        mz_cbf_hi = mid + 5.0f;
    }

    /* 5. Dimensionless allocation rows b_fx, b_mz, b_pitch */
    float k_force = p->t_nom_wheel_nm / p->r_wheel_m;
    float b_fx_raw[4] = { cos_d * k_force, cos_d * k_force, k_force, k_force };
    float b_mz_raw[4] = {
        (-0.5f * p->track_f_m * cos_d + lf * sin_d) * k_force,
        ( 0.5f * p->track_f_m * cos_d + lf * sin_d) * k_force,
        (-0.5f * p->track_r_m) * k_force,
        ( 0.5f * p->track_r_m) * k_force
    };

    float q_dyn = 0.5f * p->air_density * vx_s * vx_s;
    float fz_aero = q_dyn * p->cl_a_m2;
    float dz_heave = fz_aero / maxf(k_heave, 1.0f);
    float m_aero = fz_aero * (p->base_cop_front * lf - (1.0f - p->base_cop_front) * lr);

    float cf, cr;
    if (in->fx_req_n < 0.0f) {
        cf = k_force * p->h_cog_m * (1.0f - p->anti_dive_f);
        cr = k_force * p->h_cog_m * (1.0f - p->anti_lift_r);
    } else {
        cf = k_force * p->h_cog_m * (1.0f - p->anti_lift_f);
        cr = k_force * p->h_cog_m * (1.0f - p->anti_squat_r);
    }
    float m_hyd = in->fx_hyd_brake_front_n * p->h_cog_m * (1.0f - p->anti_dive_f)
                + in->fx_hyd_brake_rear_n * p->h_cog_m * (1.0f - p->anti_lift_r);
    float c_pitch_nm[4] = { cf, cf, cr, cr };
    float v_pitch_gate = clampf(
        (vx_s - p->pitch_vx_ramp_start_ms) / maxf(p->pitch_vx_full_ms - p->pitch_vx_ramp_start_ms, 0.5f),
        0.0f, 1.0f
    );

    float b_fx[4], b_mz[4], b_pitch[4];
    for (int i = 0; i < 4; ++i) {
        b_fx[i] = b_fx_raw[i] / fx_scale;
        b_mz[i] = b_mz_raw[i] / mz_scale;
        b_pitch[i] = c_pitch_nm[i] / mpitch_scale;
    }

    /* 6. Electrothermal diagonal Hessian H_elec & assemble H, g */
    float h_elec_diag[4];
    float t_inv_ng_kt_sq = (p->t_nom_wheel_nm * inv_ng_kt) * (p->t_nom_wheel_nm * inv_ng_kt);
    for (int i = 0; i < 4; ++i) {
        float tc = clampf(temps_4[i], -20.0f, 180.0f);
        float r_ph = p->r_phase_25c_ohm * (1.0f + p->alpha_cu_per_k * (tc - p->t_ref_c));
        float a2_cu = 3.0f * (r_ph + p->r_on_ohm);
        h_elec_diag[i] = p->w_elec * 2.0f * a2_cu * t_inv_ng_kt_sq / p_scale;
    }

    float w_pitch_eff = p->w_pitch * v_pitch_gate;
    float H[4][4];
    float g[4];
    float fx_ref_nd = in->fx_req_n / fx_scale;
    float mz_ref_nd = mz_target / mz_scale;
    float m_pitch_bias_nd = (m_hyd - m_aero) / mpitch_scale;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            H[i][j] = p->w_fx * b_fx[i] * b_fx[j]
                    + p->w_mz * b_mz[i] * b_mz[j]
                    + w_pitch_eff * b_pitch[i] * b_pitch[j];
        }
        H[i][i] += h_elec_diag[i] + p->w_reg;
        g[i] = -p->w_fx * fx_ref_nd * b_fx[i]
               - p->w_mz * mz_ref_nd * b_mz[i]
               + w_pitch_eff * m_pitch_bias_nd * b_pitch[i];
    }

    /* 7. Assemble 5 dimensionless linear inequality constraints A x <= b */
    float A[TER27_NUM_LIN_INEQ][4];
    float b_vec[TER27_NUM_LIN_INEQ];

    float rh_f_base = p->static_rh_f_m - dz_heave + ((m_hyd - m_aero) / maxf(k_pitch, 1.0f)) * lf;

    for (int i = 0; i < 4; ++i) {
        A[0][i] =  b_mz[i];
        A[1][i] = -b_mz[i];
        A[2][i] = -b_pitch[i];
        float om_pos = maxf(om_4[i], 0.0f);
        A[3][i] =  om_pos * p->t_nom_wheel_nm * 1.08f / p_scale;
        A[4][i] = -om_pos * p->t_nom_wheel_nm * 0.90f / p_scale;
    }
    b_vec[0] = mz_cbf_hi / mz_scale;
    b_vec[1] = -mz_cbf_lo / mz_scale;
    b_vec[2] = (rh_f_base - p->min_rh_f_m) * k_pitch / (lf * mpitch_scale);
    b_vec[3] = p_dc_budget_w / p_scale;
    b_vec[4] = p->p_dc_regen_target_w / p_scale;

    add_flops(flops_out, 210U);

    float kappa_h = compute_kappa_4x4(H);

    /* 8. Try Explicit KKT Active-Set Fast-Path first */
    float x_sol[4];
    uint8_t fast_hit = 0U;
    uint8_t iters_used = 0U;
    uint16_t new_mask = ctx->conic_qp.active_set_mask;

    if (ctx->conic_qp.has_prev) {
        if (try_kkt_fast_path(p, H, g, u_lo, u_hi, A, b_vec, ctx->conic_qp.active_set_mask, x_sol, flops_out)) {
            fast_hit = 1U;
            iters_used = 1U;
            for (int i = 0; i < 4; ++i) {
                ctx->conic_qp.x_prev[i] = x_sol[i];
                ctx->conic_qp.z_box_prev[i] = x_sol[i];
            }
        }
    }

    /* 9. Fallback to 16-iteration warm-start Conic-AL-QP */
    if (!fast_hit) {
        new_mask = solve_conic_alqp(&ctx->conic_qp, p, H, g, u_lo, u_hi, A, b_vec, x_sol, flops_out);
        iters_used = TER27_ALQP_MAX_ITERS;
        ctx->conic_qp.active_set_mask = new_mask;
        ctx->conic_qp.has_prev = 1U;
    }

    /* 10. Convert to physical wheel torques [Nm] & apply deterministic final guards */
    float t_wheel[4];
    for (int i = 0; i < 4; ++i) {
        t_wheel[i] = clampf(x_sol[i] * p->t_nom_wheel_nm, t_lo_4[i], t_hi_4[i]);
    }
    if (bspd_state == TER27_BSPD_HARD_BRAKE) {
        for (int i = 0; i < 4; ++i) {
            if (t_wheel[i] > 0.0f) {
                t_wheel[i] = 0.0f;
            }
        }
    }

    /* Deterministic front ride-height anti-dive projection (rear regen first, then front) */
    {
        float m_el = m_hyd;
        for (int i = 0; i < 4; ++i) {
            m_el += c_pitch_nm[i] * (t_wheel[i] / p->t_nom_wheel_nm);
        }
        float rh_f_now = p->static_rh_f_m - dz_heave + ((m_el - m_aero) / maxf(k_pitch, 1.0f)) * lf;
        if (rh_f_now < p->min_rh_f_m && (t_wheel[0] < 0.0f || t_wheel[1] < 0.0f || t_wheel[2] < 0.0f || t_wheel[3] < 0.0f)) {
            if (t_wheel[2] < 0.0f || t_wheel[3] < 0.0f) {
                float t_nr[4] = { t_wheel[0], t_wheel[1], maxf(t_wheel[2], 0.0f), maxf(t_wheel[3], 0.0f) };
                float m_nr = m_hyd;
                for (int i = 0; i < 4; ++i) {
                    m_nr += c_pitch_nm[i] * (t_nr[i] / p->t_nom_wheel_nm);
                }
                float rh_nr = p->static_rh_f_m - dz_heave + ((m_nr - m_aero) / maxf(k_pitch, 1.0f)) * lf;
                if (rh_nr >= p->min_rh_f_m) {
                    float frac = clampf((p->min_rh_f_m - rh_f_now) / maxf(rh_nr - rh_f_now, 1e-12f), 0.0f, 1.0f);
                    t_wheel[2] += frac * (t_nr[2] - t_wheel[2]);
                    t_wheel[3] += frac * (t_nr[3] - t_wheel[3]);
                    rh_f_now = p->min_rh_f_m;
                } else {
                    t_wheel[2] = t_nr[2];
                    t_wheel[3] = t_nr[3];
                    rh_f_now = rh_nr;
                }
            }
            if (rh_f_now < p->min_rh_f_m && (t_wheel[0] < 0.0f || t_wheel[1] < 0.0f)) {
                float t_nf[4] = { maxf(t_wheel[0], 0.0f), maxf(t_wheel[1], 0.0f), t_wheel[2], t_wheel[3] };
                float m_nf = m_hyd;
                for (int i = 0; i < 4; ++i) {
                    m_nf += c_pitch_nm[i] * (t_nf[i] / p->t_nom_wheel_nm);
                }
                float rh_nf = p->static_rh_f_m - dz_heave + ((m_nf - m_aero) / maxf(k_pitch, 1.0f)) * lf;
                if (rh_nf >= p->min_rh_f_m) {
                    float frac = clampf((p->min_rh_f_m - rh_f_now) / maxf(rh_nf - rh_f_now, 1e-12f), 0.0f, 1.0f);
                    t_wheel[0] += frac * (t_nf[0] - t_wheel[0]);
                    t_wheel[1] += frac * (t_nf[1] - t_wheel[1]);
                } else {
                    t_wheel[0] = t_nf[0];
                    t_wheel[1] = t_nf[1];
                }
            }
            add_flops(flops_out, 40U);
        }
    }

    /* Exact nonlinear DC power projection (both +budget and -25 kW regen) */
    float p_mech_w = 0.0f;
    float p_loss_w = 0.0f;
    float p_dc_w = ter27_eval_dc_power_w(p, t_wheel, om_4, temps_4, in->v_dc_v, &p_mech_w, &p_loss_w, flops_out);

    if (p_dc_w > p_dc_budget_w && (t_wheel[0] > 0.0f || t_wheel[1] > 0.0f || t_wheel[2] > 0.0f || t_wheel[3] > 0.0f)) {
        float t_base[4] = { t_wheel[0], t_wheel[1], t_wheel[2], t_wheel[3] };
        float t_try[4];
        float lo_s = 0.0f;
        float hi_s = 1.0f;
        for (int iter = 0; iter < 16; ++iter) {
            float mid_s = 0.5f * (lo_s + hi_s);
            for (int i = 0; i < 4; ++i) {
                t_try[i] = (t_base[i] > 0.0f) ? (t_base[i] * mid_s) : t_base[i];
            }
            float p_try = ter27_eval_dc_power_w(p, t_try, om_4, temps_4, in->v_dc_v, NULL, NULL, flops_out);
            if (p_try <= p_dc_budget_w) {
                lo_s = mid_s;
            } else {
                hi_s = mid_s;
            }
        }
        for (int i = 0; i < 4; ++i) {
            t_wheel[i] = (t_base[i] > 0.0f) ? (t_base[i] * lo_s) : t_base[i];
        }
        p_dc_w = ter27_eval_dc_power_w(p, t_wheel, om_4, temps_4, in->v_dc_v, &p_mech_w, &p_loss_w, flops_out);
    }

    /* Low-speed regen copper-loss BSPD guard: if braking at very low speed draws
     * net positive DC power exceeding p_dc_budget_w (I^2*R > |T*omega|), taper
     * negative regen torque toward 0 so hardware BSPD never trips. */
    if (p_dc_w > p_dc_budget_w && bspd_state != TER27_BSPD_OFF
        && (t_wheel[0] < 0.0f || t_wheel[1] < 0.0f || t_wheel[2] < 0.0f || t_wheel[3] < 0.0f)) {
        float t_base[4] = { t_wheel[0], t_wheel[1], t_wheel[2], t_wheel[3] };
        float t_try[4];
        float lo_s = 0.0f;
        float hi_s = 1.0f;
        for (int iter = 0; iter < 12; ++iter) {
            float mid_s = 0.5f * (lo_s + hi_s);
            for (int i = 0; i < 4; ++i) {
                t_try[i] = (t_base[i] < 0.0f) ? (t_base[i] * mid_s) : t_base[i];
            }
            float p_try = ter27_eval_dc_power_w(p, t_try, om_4, temps_4, in->v_dc_v, NULL, NULL, flops_out);
            if (p_try <= p_dc_budget_w) {
                lo_s = mid_s;
            } else {
                hi_s = mid_s;
            }
        }
        for (int i = 0; i < 4; ++i) {
            t_wheel[i] = (t_base[i] < 0.0f) ? (t_base[i] * lo_s) : t_base[i];
        }
        p_dc_w = ter27_eval_dc_power_w(p, t_wheel, om_4, temps_4, in->v_dc_v, &p_mech_w, &p_loss_w, flops_out);
    }

    if (p_dc_w < -p->p_dc_regen_target_w && (t_wheel[0] < 0.0f || t_wheel[1] < 0.0f || t_wheel[2] < 0.0f || t_wheel[3] < 0.0f)) {
        float t_base[4] = { t_wheel[0], t_wheel[1], t_wheel[2], t_wheel[3] };
        float t_try[4];
        float lo_s = 0.0f;
        float hi_s = 1.0f;
        for (int iter = 0; iter < 16; ++iter) {
            float mid_s = 0.5f * (lo_s + hi_s);
            for (int i = 0; i < 4; ++i) {
                t_try[i] = (t_base[i] < 0.0f) ? (t_base[i] * mid_s) : t_base[i];
            }
            float p_try = ter27_eval_dc_power_w(p, t_try, om_4, temps_4, in->v_dc_v, NULL, NULL, flops_out);
            if (p_try >= -p->p_dc_regen_target_w) {
                lo_s = mid_s;
            } else {
                hi_s = mid_s;
            }
        }
        for (int i = 0; i < 4; ++i) {
            t_wheel[i] = (t_base[i] < 0.0f) ? (t_base[i] * lo_s) : t_base[i];
        }
        p_dc_w = ter27_eval_dc_power_w(p, t_wheel, om_4, temps_4, in->v_dc_v, &p_mech_w, &p_loss_w, flops_out);
    }

    /* Final BSPD check */
    uint8_t any_pos = (uint8_t)((t_wheel[0] > 1e-6f) || (t_wheel[1] > 1e-6f)
                             || (t_wheel[2] > 1e-6f) || (t_wheel[3] > 1e-6f));
    uint8_t bspd_trip = (uint8_t)((in->p_brake_bar > p->bspd_hard_frac * p->bspd_p_hard_bar)
                               && (p_dc_w > p->bspd_trip_p_dc_w || any_pos));

    /* Record in 500 ms ring buffer */
    float p_dc_avg_w = 0.0f;
    uint8_t pwr_viol = ter27_pwr_sup_record_w(&ctx->pwr_sup, p, p_dc_w, &p_dc_avg_w, flops_out);

    /* Achieved front ride height */
    float m_el_final = m_hyd;
    for (int i = 0; i < 4; ++i) {
        m_el_final += c_pitch_nm[i] * (t_wheel[i] / p->t_nom_wheel_nm);
        out->t_wheel_nm[i] = t_wheel[i];
    }
    float theta_rad = (m_el_final - m_aero) / maxf(k_pitch, 1.0f);

    out->p_dc_w = p_dc_w;
    out->p_dc_avg_500ms_w = p_dc_avg_w;
    out->p_loss_w = p_loss_w;
    out->front_rh_m = p->static_rh_f_m - dz_heave + theta_rad * lf;
    out->kappa_h_est = kappa_h;
    out->active_set_mask = new_mask;
    out->fast_path_used = fast_hit;
    out->alqp_iters = iters_used;
    out->bspd_state = bspd_state;
    out->bspd_trip_flag = bspd_trip;
    out->pwr_500ms_violation = pwr_viol;
}

/* -------------------------------------------------------------------------
 * Full 200 Hz VCU Control Pipeline
 * ------------------------------------------------------------------------- */

void ter27_ctrl_step(
    ter27_ctrl_ctx_t *ctx,
    const ter27_ctrl_in_t *in,
    ter27_ctrl_out_t *out
) {
    if (ctx == NULL || in == NULL || out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    uint32_t flops = 0U;

    /* 1. CAN 125 ms Ring Buffer Latency Compensator */
    ter27_can_comp_step(
        &ctx->can_comp,
        &ctx->params,
        in->vx_meas_ms,
        in->vy_meas_ms,
        in->r_meas_rads,
        in->fx_req_n,
        in->mz_req_nm,
        in->delta_rad,
        in->can_delay_override,
        &flops
    );

    /* 2. MTTE / DOB Traction Limiter */
    float t_prev_nm[TER27_NUM_WHEELS];
    for (int i = 0; i < TER27_NUM_WHEELS; ++i) {
        t_prev_nm[i] = ctx->conic_qp.x_prev[i] * ctx->params.t_nom_wheel_nm;
    }
    float t_mtte_upper[TER27_NUM_WHEELS];
    ter27_mtte_dob_step(
        &ctx->mtte_dob,
        &ctx->params,
        in->omega_w_rads,
        t_prev_nm,
        ctx->can_comp.vx_comp_ms,
        t_mtte_upper,
        &flops
    );

    /* 3-5. Unified Conic-AL-QP + KKT Fast-Path + BSPD + 500 ms Power Supervisor */
    ter27_ctrl_in_t comp_in = *in;
    comp_in.vx_meas_ms = ctx->can_comp.vx_comp_ms;
    comp_in.vy_meas_ms = ctx->can_comp.vy_comp_ms;
    comp_in.r_meas_rads = ctx->can_comp.r_comp_rads;

    ter27_conic_alloc_step(ctx, &comp_in, t_mtte_upper, out, &flops);

    out->vx_comp_ms = ctx->can_comp.vx_comp_ms;
    out->vy_comp_ms = ctx->can_comp.vy_comp_ms;
    out->r_comp_rads = ctx->can_comp.r_comp_rads;
    out->flops_this_cycle = flops;
}

/* -------------------------------------------------------------------------
 * Flat C ABI for ctypes Python-vs-C99 Parity Verification (Zero Heap)
 * ------------------------------------------------------------------------- */

static ter27_ctrl_ctx_t g_parity_ctx;
static uint8_t g_parity_inited = 0U;

void ter27_parity_reset(void) {
    ter27_ctrl_init(&g_parity_ctx, NULL);
    g_parity_inited = 1U;
}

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
) {
    if (!g_parity_inited) {
        ter27_parity_reset();
    }
    ter27_ctrl_in_t inp;
    ter27_ctrl_out_t out;
    memset(&inp, 0, sizeof(inp));
    memset(&out, 0, sizeof(out));

    inp.fx_req_n = fx_req_n;
    inp.mz_req_nm = mz_req_nm;
    inp.use_mz_req_override = (use_mz_override != 0) ? 1U : 0U;
    inp.vx_meas_ms = vx_ms;
    inp.vy_meas_ms = vy_ms;
    inp.r_meas_rads = r_rads;
    inp.delta_rad = delta_rad;
    inp.delta_dot_rads = delta_dot_rads;
    for (int i = 0; i < 4; ++i) {
        inp.omega_w_rads[i] = omega_4[i];
        inp.fz_n[i] = fz_4[i];
        inp.fy_n[i] = fy_4[i];
        inp.mu_est[i] = mu_4[i];
        inp.temp_motor_c[i] = temp_4[i];
    }
    inp.v_dc_v = v_dc_v;
    inp.p_brake_bar = p_brake_bar;
    inp.fx_hyd_brake_front_n = fx_hyd_f_n;
    inp.fx_hyd_brake_rear_n = fx_hyd_r_n;
    inp.wheel_enable_mask = wheel_enable_mask;

    uint32_t flops = 0U;
    ter27_conic_alloc_step(&g_parity_ctx, &inp, NULL, &out, &flops);

    for (int i = 0; i < 4; ++i) {
        t_wheel_out[i] = out.t_wheel_nm[i];
    }
    if (p_dc_out_w != NULL) {
        *p_dc_out_w = out.p_dc_w;
    }
    if (p_dc_avg_out_w != NULL) {
        *p_dc_avg_out_w = out.p_dc_avg_500ms_w;
    }
    if (rh_f_out_m != NULL) {
        *rh_f_out_m = out.front_rh_m;
    }
    if (kappa_h_out != NULL) {
        *kappa_h_out = out.kappa_h_est;
    }
    if (fast_path_out != NULL) {
        *fast_path_out = out.fast_path_used;
    }
    if (bspd_trip_out != NULL) {
        *bspd_trip_out = out.bspd_trip_flag;
    }
    if (pwr_viol_out != NULL) {
        *pwr_viol_out = out.pwr_500ms_violation;
    }
}

void ter27_apply_online_sysid(
    ter27_params_t *p,
    float lambda_ca_hat,
    float lambda_cla_hat,
    float re_scale_f_hat,
    float re_scale_r_hat,
    float drag_scale_hat
) {
    if (p == NULL) {
        return;
    }
    float lca = clampf(lambda_ca_hat, 0.65f, 1.35f);
    float lcla = clampf(lambda_cla_hat, 0.70f, 1.25f);
    float ref = clampf(re_scale_f_hat, 0.95f, 1.05f);
    float rer = clampf(re_scale_r_hat, 0.95f, 1.06f);
    float ldrg = clampf(drag_scale_hat, 0.70f, 1.40f);

    p->c_alpha_f_n_rad = 32000.0f * lca;
    p->c_alpha_r_n_rad = 36000.0f * lca;
    p->cl_a_m2 = 4.68f * lcla;
    p->cd_a_m2 = 1.50f * ldrg;
    p->r_wheel_m = 0.2032f * 0.5f * (ref + rer);
}

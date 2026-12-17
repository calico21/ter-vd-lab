#define _POSIX_C_SOURCE 200809L
#include "ter_suspension_v2.h"

#include <math.h>
#include <time.h>

static inline double s_abs(double x, double eps) {
    return sqrt(x * x + eps * eps);
}

static inline double s_pos(double x, double eps) {
    return 0.5 * (x + sqrt(x * x + eps * eps));
}

static inline double s_max(double a, double b, double eps) {
    double d = a - b;
    return 0.5 * (a + b + sqrt(d * d + eps * eps));
}

static inline double s_min(double a, double b, double eps) {
    double d = a - b;
    return 0.5 * (a + b - sqrt(d * d + eps * eps));
}

static inline double s_clip(double x, double lo, double hi, double eps) {
    return s_min(s_max(x, lo, eps), hi, eps);
}

static inline double s_softplus(double x, double beta) {
    double inv_b = 1.0 / (beta > 1.0 ? beta : 1.0);
    double eps = inv_b * 1e-3;
    double pos = s_pos(x, eps);
    double ax = s_abs(x, eps);
    return pos + (1.0 / beta) * log1p(exp(-beta * ax));
}

static inline double eval_poly2d(const double c[10], double zw, double dr) {
    double z2 = zw * zw;
    double z3 = z2 * zw;
    double d2 = dr * dr;
    double d3 = d2 * dr;
    return c[0]
        + c[1] * zw
        + c[2] * z2
        + c[3] * z3
        + dr * (c[4] + c[5] * zw + c[6] * z2)
        + d2 * (c[7] + c[8] * zw)
        + c[9] * d3;
}

static inline double eval_poly1d(const double c[5], double x) {
    double x2 = x * x;
    return c[0] + c[1] * x + c[2] * x2 + c[3] * x2 * x + c[4] * x2 * x2;
}

static inline double eval_series_coil_force(
    double x_total, double k_main, double k_series, double x_bind,
    double x_cb_start, double beta, double k_cb
) {
    double dk = k_main - k_series;
    return k_series * s_softplus(x_total, beta)
        + dk * s_softplus(x_total - x_bind, beta)
        + k_cb * s_softplus(x_total - x_cb_start, beta);
}

static inline double eval_smooth_bumpstop(double dz, double start, double k1, double k2) {
    double ex = s_pos(dz - start, 1e-4);
    return k1 * ex + k2 * ex * ex;
}

static double eval_damper_hyd_raw(
    double v, double c_lsc, double c_hsc, double c_lsr, double c_hsr,
    double v_kc, double v_kr, double beta
) {
    double sp_c0 = s_softplus(v, beta);
    double sp_ck = s_softplus(v - v_kc, beta);
    double sp_r0 = s_softplus(-v, beta);
    double sp_rk = s_softplus(-v - v_kr, beta);
    return c_lsc * sp_c0 - (c_lsc - c_hsc) * sp_ck - c_lsr * sp_r0 + (c_lsr - c_hsr) * sp_rk;
}

void ter_suspension_v2_eval_4corners(
    const TeRSuspensionV2Params *p,
    const TeRSuspensionV2Input *in,
    TeRSuspensionV2Output *out
) {
    int i;
    double f_spring[4];
    double f_damper[4];
    double f_bump[4];
    double f_arb[4];

    for (i = 0; i < 4; ++i) {
        int is_front = (i < 2);
        int is_right = ((i & 1) == 1);
        const TeRAxleKinPoly *ax = is_front ? &p->front : &p->rear;
        double zw = s_clip(in->dz_4[i], -0.055, 0.055, 1e-4);
        double d_rack_l = is_front ? (ax->d_rack_per_steer_cmd * in->delta_cmd) : 0.0;
        double d_rack_sym = is_right ? -d_rack_l : d_rack_l;
        double dr = is_front ? s_clip(d_rack_sym, -0.040, 0.040, 1e-4) : 0.0;

        double cam_veh = eval_poly2d(ax->camber_poly, zw, dr);
        double steer_l = eval_poly2d(ax->steer_poly, zw, dr);
        double delta_kin = is_right ? -steer_l : steer_l;
        double gamma_susp = is_right ? -cam_veh : cam_veh;
        double gamma_ground = gamma_susp - in->phi;

        double mr_damper = s_clip(eval_poly1d(ax->mr_damper_poly, zw), 0.45, 1.45, 1e-4);
        double mr_heave = s_clip(eval_poly1d(ax->mr_heave_poly, zw), 0.45, 2.20, 1e-4);
        double dm_disp = eval_poly1d(ax->damper_disp_poly, zw);
        double scrub = eval_poly2d(ax->scrub_poly, zw, dr);
        double trail = eval_poly2d(ax->trail_poly, zw, dr);

        out->deltas_kin_4[i] = delta_kin;
        out->gammas_kin_4[i] = gamma_ground;
        out->mrs_damper_4[i] = mr_damper;
        out->mrs_heave_4[i] = mr_heave;
        out->pot_travels_4[i] = dm_disp;

        /* 6x6 Elastokinematics */
        double zw_ek = s_clip(in->dz_4[i], -0.05, 0.05, 1e-4);
        double scale = 1.0 + p->travel_modulation_per_m * (zw_ek * zw_ek * 8.0);
        double scrub_s = is_right ? -scrub : scrub;
        double fx_cp = in->fx_cp_4[i];
        double fy_cp = in->fy_cp_4[i];
        double fz_cp = in->fz_cp_4[i];
        double mz_cp = in->mz_cp_4[i];
        double rl = in->r_loaded_4[i];
        double W[6] = {
            fx_cp,
            fy_cp,
            fz_cp,
            fy_cp * rl,
            -fx_cp * rl,
            mz_cp - fy_cp * trail + fx_cp * scrub_s
        };
        const double *C0 = is_front ? p->C_front : p->C_rear;
        double q[6];
        int r, c;
        for (r = 0; r < 6; ++r) {
            double acc = 0.0;
            const double *row = C0 + 6 * r;
            for (c = 0; c < 6; ++c) {
                acc += row[c] * W[c];
            }
            q[r] = scale * acc;
        }
        out->dx_ek_4[i] = q[0];
        out->dy_ek_4[i] = q[1];
        out->dz_ek_4[i] = q[2];
        out->d_gamma_ek_4[i] = -s_clip(q[3], -0.05, 0.05, 1e-4);
        out->d_caster_ek_4[i] = s_clip(q[4], -0.05, 0.05, 1e-4);
        out->d_delta_ek_4[i] = s_clip(q[5], -0.08, 0.08, 1e-4);

        /* 4-way nonlinear damper + Dahl friction */
        const double *clk = is_front ? p->clicks_front : p->clicks_rear;
        double span = (p->click_max - p->click_min) > 1.0 ? (p->click_max - p->click_min) : 1.0;
        double u0 = s_clip((clk[0] - p->click_min) / span, 0.0, 1.0, 1e-4);
        double u1 = s_clip((clk[1] - p->click_min) / span, 0.0, 1.0, 1e-4);
        double u2 = s_clip((clk[2] - p->click_min) / span, 0.0, 1.0, 1e-4);
        double u3 = s_clip((clk[3] - p->click_min) / span, 0.0, 1.0, 1e-4);

        double c_lsc = p->c_lsc_min + u0 * (p->c_lsc_max - p->c_lsc_min);
        double c_hsc = p->c_hsc_min + u1 * (p->c_hsc_max - p->c_hsc_min);
        double c_lsr = p->c_lsr_min + u2 * (p->c_lsr_max - p->c_lsr_min);
        double c_hsr = p->c_hsr_min + u3 * (p->c_hsr_max - p->c_hsr_min);
        double v_kc = p->v_knee_c_base * (0.75 + 0.50 * u1);
        double v_kr = p->v_knee_r_base * (0.75 + 0.50 * u3);

        double v_d = mr_damper * in->dz_dot_4[i];
        double c_scale = is_front ? in->c_damp_f_scale : in->c_damp_r_scale;
        double f_hyd = c_scale * (
            eval_damper_hyd_raw(v_d, c_lsc, c_hsc, c_lsr, c_hsr, v_kc, v_kr, p->smooth_beta)
            - eval_damper_hyd_raw(0.0, c_lsc, c_hsc, c_lsr, c_hsr, v_kc, v_kr, p->smooth_beta)
        );
        double dz_fr_dt = 0.0;
        double f_stict_out = 0.0;
        if (in->include_dahl) {
            double v_abs = s_abs(v_d, p->eps_v);
            double f_st = p->f_stict > 1e-3 ? p->f_stict : 1e-3;
            dz_fr_dt = v_d - (p->sigma_0 * v_abs / f_st) * in->z_fr_4[i];
            f_stict_out = p->sigma_0 * in->z_fr_4[i] + p->sigma_1 * dz_fr_dt;
        }
        out->dz_fr_dt_4[i] = dz_fr_dt;
        f_damper[i] = mr_damper * (f_hyd + f_stict_out);

        /* Spring baseline: exact C-infinity series main + helper coilover stack when active */
        if (p->use_series_coilover_springs) {
            double x_sh = mr_damper * in->dz_4[i];
            double f_st = is_front
                ? eval_series_coil_force(p->coil_f_x_eq + x_sh, p->coil_f_k_main, p->coil_f_k_series,
                    p->coil_f_x_bind, p->coil_f_x_cb_start, p->coil_f_beta, p->coil_f_k_cb) - p->coil_f_f_eq
                : eval_series_coil_force(p->coil_r_x_eq + x_sh, p->coil_r_k_main, p->coil_r_k_series,
                    p->coil_r_x_bind, p->coil_r_x_cb_start, p->coil_r_beta, p->coil_r_k_cb) - p->coil_r_f_eq;
            f_spring[i] = mr_damper * f_st;
        } else {
            double ks = is_front ? in->k_spring_f : in->k_spring_r;
            f_spring[i] = ks * (mr_heave * mr_heave) * in->dz_4[i];
        }

        /* Bumpstop */
        if (is_front) {
            f_bump[i] = eval_smooth_bumpstop(in->dz_4[i], p->bs_start_f, p->bs_k1_f, p->bs_k2_f);
        } else {
            f_bump[i] = eval_smooth_bumpstop(in->dz_4[i], p->bs_start_r, p->bs_k1_r, p->bs_k2_r);
        }
    }

    if (p->decoupled_heave_roll && !p->use_series_coilover_springs) {
        double zh_f = 0.5 * (in->dz_4[0] + in->dz_4[1]);
        double zr_f = 0.5 * (in->dz_4[0] - in->dz_4[1]);
        double zh_r = 0.5 * (in->dz_4[2] + in->dz_4[3]);
        double zr_r = 0.5 * (in->dz_4[2] - in->dz_4[3]);

        double mr_f_m = 0.5 * (out->mrs_damper_4[0] + out->mrs_damper_4[1]);
        double mr_r_m = 0.5 * (out->mrs_damper_4[2] + out->mrs_damper_4[3]);
        double k_hf = 2.0 * in->k_spring_f * (mr_f_m * mr_f_m) * p->decoupled_heave_roll_ratio;
        double k_hr = 2.0 * in->k_spring_r * (mr_r_m * mr_r_m) * p->decoupled_heave_roll_ratio;
        double k_rf = 2.0 * in->k_spring_f * (mr_f_m * mr_f_m);
        double k_rr = 2.0 * in->k_spring_r * (mr_r_m * mr_r_m);

        f_spring[0] = 0.5 * k_hf * zh_f + 0.5 * k_rf * zr_f;
        f_spring[1] = 0.5 * k_hf * zh_f - 0.5 * k_rf * zr_f;
        f_spring[2] = 0.5 * k_hr * zh_r + 0.5 * k_rr * zr_r;
        f_spring[3] = 0.5 * k_hr * zh_r - 0.5 * k_rr * zr_r;
    }

    double f_arb_fl = in->k_arb_f * (in->dz_4[0] - in->dz_4[1]);
    double f_arb_rl = in->k_arb_r * (in->dz_4[2] - in->dz_4[3]);
    f_arb[0] = f_arb_fl;
    f_arb[1] = -f_arb_fl;
    f_arb[2] = f_arb_rl;
    f_arb[3] = -f_arb_rl;

    for (i = 0; i < 4; ++i) {
        out->f_spring_4[i] = f_spring[i];
        out->f_damper_4[i] = f_damper[i];
        out->f_bumpstop_4[i] = f_bump[i];
        out->f_arb_4[i] = f_arb[i];
        out->f_susp_4[i] = f_spring[i] + f_damper[i] + f_bump[i] + f_arb[i];
    }

    double zh_f_c = s_clip(0.5 * (in->dz_4[0] + in->dz_4[1]), -0.05, 0.05, 1e-4);
    double zh_r_c = s_clip(0.5 * (in->dz_4[2] + in->dz_4[3]), -0.05, 0.05, 1e-4);
    out->z_rc_f = eval_poly1d(p->front.rc_z_poly, zh_f_c) - 0.015 * (in->phi * in->phi);
    out->z_rc_r = eval_poly1d(p->rear.rc_z_poly, zh_r_c) - 0.012 * (in->phi * in->phi);
    out->anti_dive_f = s_clip(eval_poly1d(p->front.anti_geom_poly, zh_f_c), 0.05, 0.90, 1e-4);
    out->anti_squat_r = s_clip(eval_poly1d(p->rear.anti_geom_poly, zh_r_c), 0.05, 0.90, 1e-4);
}

double ter_suspension_v2_benchmark_us(
    const TeRSuspensionV2Params *p,
    const TeRSuspensionV2Input *in,
    int n_iters,
    TeRSuspensionV2Output *out_last
) {
    struct timespec t0, t1;
    volatile double sink = 0.0;
    TeRSuspensionV2Output tmp;
    int k;
    int n = n_iters > 0 ? n_iters : 1;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (k = 0; k < n; ++k) {
        ter_suspension_v2_eval_4corners(p, in, &tmp);
        sink += tmp.f_susp_4[0] + tmp.d_delta_ek_4[1];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (out_last != NULL) {
        *out_last = tmp;
    }
    (void)sink;
    double elapsed_ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
    return (elapsed_ns / 1000.0) / (double)n;
}

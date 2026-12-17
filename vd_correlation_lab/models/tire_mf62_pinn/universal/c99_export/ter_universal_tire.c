/*
 * ter_universal_tire.c
 * Zero-heap C99 implementation of Universal Hybrid Tire Model (Layers 1-4).
 */

#include "ter_universal_tire.h"
#include <math.h>

#ifdef TER_TIRE_USE_FLOAT32
#define TER_SQRT(x) sqrtf(x)
#define TER_TANH(x) tanhf(x)
#define TER_SIN(x)  sinf(x)
#define TER_COS(x)  cosf(x)
#define TER_TAN(x)  tanf(x)
#define TER_ATAN(x) atanf(x)
#define TER_EXP(x)  expf(x)
#define TER_POW(a,b) powf((a),(b))
#else
#define TER_SQRT(x) sqrt(x)
#define TER_TANH(x) tanh(x)
#define TER_SIN(x)  sin(x)
#define TER_COS(x)  cos(x)
#define TER_TAN(x)  tan(x)
#define TER_ATAN(x) atan(x)
#define TER_EXP(x)  exp(x)
#define TER_POW(a,b) pow((a),(b))
#endif

#define TER_PI TER_C(3.14159265358979323846)

static inline ter_real_t _spos(ter_real_t x, ter_real_t eps) {
    return TER_C(0.5) * (x + TER_SQRT(x * x + eps * eps));
}

static inline ter_real_t _sabs(ter_real_t x, ter_real_t eps) {
    return TER_SQRT(x * x + eps * eps);
}

static inline ter_real_t _smax(ter_real_t a, ter_real_t b, ter_real_t eps) {
    ter_real_t d = a - b;
    return TER_C(0.5) * (a + b + TER_SQRT(d * d + eps * eps));
}

static inline ter_real_t _smin(ter_real_t a, ter_real_t b, ter_real_t eps) {
    ter_real_t d = a - b;
    return TER_C(0.5) * (a + b - TER_SQRT(d * d + eps * eps));
}

static inline ter_real_t _sclip(ter_real_t x, ter_real_t lo, ter_real_t hi, ter_real_t eps) {
    return _smin(_smax(x, lo, eps), hi, eps);
}

static inline ter_real_t _ssign(ter_real_t x, ter_real_t eps) {
    return x / TER_SQRT(x * x + eps * eps);
}

static inline ter_real_t _shape_cos(ter_real_t b, ter_real_t c, ter_real_t e, ter_real_t x) {
    ter_real_t bx = b * x;
    return TER_COS(c * TER_ATAN(bx - e * (bx - TER_ATAN(bx))));
}

void ter_tire_eval(
    const TerUniversalTireParams *p,
    const TerTrackAdaptation *ad,
    ter_real_t kappa,
    ter_real_t alpha,
    ter_real_t fz_n,
    ter_real_t gamma,
    ter_real_t p_hot_pa,
    ter_real_t t_s_c,
    ter_real_t t_b_c,
    ter_real_t v_cx_ms,
    ter_real_t omega_rads,
    ter_real_t side,
    TerTireOutput *out
) {
    /* Layer 2: Thermodynamics grip & stiffness */
    ter_real_t dt_norm = (t_s_c - p->t_opt_c) / (p->t_spread_c > TER_C(5.0) ? p->t_spread_c : TER_C(5.0));
    ter_real_t w_hot = TER_C(0.5) * (TER_C(1.0) + TER_TANH(TER_C(2.0) * dt_norm));
    ter_real_t floor_mu = p->mu_cold_floor * (TER_C(1.0) - w_hot) + p->mu_overheat_floor * w_hot;
    ter_real_t dt2 = dt_norm * dt_norm;
    ter_real_t bell = floor_mu + (TER_C(1.0) - floor_mu) / (TER_C(1.0) + dt2 + TER_C(0.15) * dt2 * dt2);
    ter_real_t mu_therm = TER_C(1.0) + ad->lambda_therm * (bell - TER_C(1.0));

    ter_real_t dpi = (p_hot_pa - p->p0_pa) / (p->p0_pa > TER_C(10000.0) ? p->p0_pa : TER_C(10000.0));
    ter_real_t k_stiff_raw = TER_C(1.0) + p->k_stiff_temp * (t_b_c - p->t_opt_c) + p->k_stiff_press * dpi;
    ter_real_t k_stiff = TER_C(0.5) + _spos(k_stiff_raw - TER_C(0.5), TER_C(0.05));

    /* Layer 1: Buckingham-Pi + Pacejka MF 6.2 */
    ter_real_t fz_pos = _spos(fz_n, TER_C(0.5));
    ter_real_t dfz_raw = (fz_pos - p->fz0) / (p->fz0 > TER_C(1.0) ? p->fz0 : TER_C(1.0));
    ter_real_t dfz = _smin(dfz_raw, p->dfz_max, TER_C(1e-3));
    ter_real_t fz_gate = TER_TANH(fz_pos / (p->fz_min_gate_n > TER_C(1.0) ? p->fz_min_gate_n : TER_C(1.0)));

    ter_real_t abs_gamma = _sabs(gamma, TER_C(1e-5));
    ter_real_t gamma_sq = gamma * gamma;

    /* Pure Fy0 */
    ter_real_t cy = p->pcy1;
    ter_real_t camber_f_y = _smax(TER_C(1.0) - p->pdy3 * gamma_sq, TER_C(0.2), TER_C(1e-4));
    ter_real_t mu_y = _spos(
        (p->pdy1 + p->pdy2 * dfz)
        * (TER_C(1.0) + p->ppy3 * dpi + p->ppy4 * dpi * dpi)
        * camber_f_y * mu_therm,
        TER_C(0.05)
    );
    ter_real_t dy = mu_y * fz_pos;
    ter_real_t shy = side * (p->phy1 + p->phy2 * dfz) + p->phy3 * gamma;
    ter_real_t svy = (side * fz_pos * (p->pvy1 + p->pvy2 * dfz) + fz_pos * (p->pvy3 + p->pvy4 * dfz) * gamma) * fz_gate;
    ter_real_t tan_alpha = TER_TAN(_sclip(alpha, TER_C(-1.35), TER_C(1.35), TER_C(1e-3)));
    ter_real_t alpha_y = alpha + shy;
    ter_real_t kya = ad->lambda_ky * k_stiff * p->pky1 * p->fz0 * (TER_C(1.0) + p->ppy1 * dpi)
                   * (TER_C(1.0) - p->pky3 * abs_gamma)
                   * TER_SIN(TER_C(2.0) * TER_ATAN(fz_pos / (p->pky2 * p->fz0 * (TER_C(1.0) + p->ppy2 * dpi) + TER_C(1e-3))));
    ter_real_t by = kya / _spos(cy * dy, TER_C(1.0));
    ter_real_t ey_raw = (p->pey1 + p->pey2 * dfz)
                      * (TER_C(1.0) + p->pey5 * gamma_sq - (p->pey3 + p->pey4 * gamma) * _ssign(alpha_y, TER_C(1e-4)));
    ter_real_t ey = _sclip(ey_raw, TER_C(-10.0), TER_C(1.0), TER_C(1e-4));
    ter_real_t y_arg = by * alpha_y;
    ter_real_t fy0 = dy * TER_SIN(cy * TER_ATAN(y_arg - ey * (y_arg - TER_ATAN(y_arg)))) + svy;

    /* Pure Fx0 */
    ter_real_t cx = p->pcx1;
    ter_real_t camber_f_x = _smax(TER_C(1.0) - p->pdx3 * gamma_sq, TER_C(0.2), TER_C(1e-4));
    ter_real_t mu_x = _spos(
        (p->pdx1 + p->pdx2 * dfz)
        * (TER_C(1.0) + p->ppx3 * dpi + p->ppx4 * dpi * dpi)
        * camber_f_x * mu_therm,
        TER_C(0.05)
    );
    ter_real_t dx = mu_x * fz_pos;
    ter_real_t kx = kappa + p->phx1 + p->phx2 * dfz;
    ter_real_t svx = fz_pos * (p->pvx1 + p->pvx2 * dfz) * fz_gate;
    ter_real_t kxk = ad->lambda_kx * k_stiff * fz_pos * (p->pkx1 + p->pkx2 * dfz)
                   * TER_EXP(_sclip(p->pkx3 * dfz, TER_C(-5.0), TER_C(5.0), TER_C(1e-3)))
                   * (TER_C(1.0) + p->ppx1 * dpi + p->ppx2 * dpi * dpi);
    ter_real_t bx = kxk / _spos(cx * dx, TER_C(1.0));
    ter_real_t ex_raw = (p->pex1 + p->pex2 * dfz + p->pex3 * dfz * dfz)
                      * (TER_C(1.0) - p->pex4 * _ssign(kx, TER_C(1e-4)));
    ter_real_t ex = _sclip(ex_raw, TER_C(-10.0), TER_C(1.0), TER_C(1e-4));
    ter_real_t x_arg = bx * kx;
    ter_real_t fx0 = dx * TER_SIN(cx * TER_ATAN(x_arg - ex * (x_arg - TER_ATAN(x_arg)))) + svx;

    /* Combined slip weighting */
    ter_real_t bxa = (p->rbx1 + p->rbx3 * gamma_sq) * TER_COS(TER_ATAN(p->rbx2 * kappa));
    ter_real_t exa = _sclip(p->rex1 + p->rex2 * dfz, TER_C(-10.0), TER_C(1.0), TER_C(1e-4));
    ter_real_t gxa_den = _smax(_shape_cos(bxa, p->rcx1, exa, p->rhx1), TER_C(1e-4), TER_C(1e-5));
    ter_real_t gxa = _smax(_shape_cos(bxa, p->rcx1, exa, alpha + p->rhx1) / gxa_den, TER_C(0.0), TER_C(1e-5));

    ter_real_t byk = (p->rby1 + p->rby4 * gamma_sq) * TER_COS(TER_ATAN(p->rby2 * (alpha - p->rby3)));
    ter_real_t eyk = _sclip(p->rey1 + p->rey2 * dfz, TER_C(-10.0), TER_C(1.0), TER_C(1e-4));
    ter_real_t shyk = p->rhy1 + p->rhy2 * dfz;
    ter_real_t gyk_den = _smax(_shape_cos(byk, p->rcy1, eyk, shyk), TER_C(1e-4), TER_C(1e-5));
    ter_real_t gyk = _smax(_shape_cos(byk, p->rcy1, eyk, kappa + shyk) / gyk_den, TER_C(0.0), TER_C(1e-5));

    ter_real_t dvyk = mu_y * fz_pos * (p->rvy1 + p->rvy2 * dfz + p->rvy3 * gamma) * TER_COS(TER_ATAN(p->rvy4 * alpha));
    ter_real_t svyk = dvyk * TER_SIN(p->rvy5 * TER_ATAN(p->rvy6 * kappa)) * fz_gate;

    ter_real_t fx_mf = gxa * fx0 * fz_gate;
    ter_real_t fy_mf = (gyk * fy0 + svyk) * fz_gate;

    /* Moments Mz, Mx, My */
    ter_real_t shf = shy + svy / _spos(kya, TER_C(1.0));
    ter_real_t sht = p->qhz1 + p->qhz2 * dfz + (p->qhz3 + p->qhz4 * dfz) * gamma;
    ter_real_t alpha_t = alpha + sht;
    ter_real_t alpha_r = alpha + shf;
    ter_real_t kx_eq = (kxk / _spos(kya, TER_C(1.0))) * kappa;
    ter_real_t alpha_t_mag = TER_SQRT(alpha_t * alpha_t + kx_eq * kx_eq + TER_C(1e-10));
    ter_real_t alpha_r_mag = TER_SQRT(alpha_r * alpha_r + kx_eq * kx_eq + TER_C(1e-10));
    ter_real_t alpha_t_signed = _ssign(alpha_t, TER_C(1e-4)) * alpha_t_mag;

    ter_real_t dt = (fz_pos / p->fz0) * p->r0_m * (p->qdz1 + p->qdz2 * dfz)
                  * (TER_C(1.0) + p->ppz1 * dpi) * (TER_C(1.0) + p->qdz3 * abs_gamma + p->qdz4 * gamma_sq);
    ter_real_t ct = p->qcz1;
    ter_real_t bt = (p->qbz1 + p->qbz2 * dfz + p->qbz3 * dfz * dfz)
                  * (TER_C(1.0) + p->qbz4 * gamma + p->qbz5 * abs_gamma);
    ter_real_t t_arg = bt * alpha_t_mag;
    ter_real_t et_raw = (p->qez1 + p->qez2 * dfz + p->qez3 * dfz * dfz)
                      * (TER_C(1.0) + (p->qez4 + p->qez5 * gamma) * (TER_C(2.0) / TER_PI) * TER_ATAN(bt * ct * alpha_t_signed));
    ter_real_t et = _sclip(et_raw, TER_C(-10.0), TER_C(1.0), TER_C(1e-4));
    ter_real_t trail = dt * TER_COS(ct * TER_ATAN(t_arg - et * (t_arg - TER_ATAN(t_arg)))) * TER_COS(alpha);
    ter_real_t mz_prime = -trail * (fy_mf - svyk);

    ter_real_t dr = fz_pos * p->r0_m * (side * (p->qdz6 + p->qdz7 * dfz)
                  + (p->qdz8 + p->qdz9 * dfz) * (TER_C(1.0) + p->ppz2 * dpi) * gamma) * TER_COS(alpha);
    ter_real_t br = p->qbz9 + p->qbz10 * by * cy;
    ter_real_t mzr = dr * TER_COS(TER_ATAN(br * alpha_r_mag));
    ter_real_t s_arm = p->r0_m * (p->ssz1 + p->ssz2 * (fy_mf / p->fz0) + (p->ssz3 + p->ssz4 * dfz) * gamma);
    ter_real_t mz_mf = (mz_prime + mzr + s_arm * fx_mf) * fz_gate;

    /* Layer 4: 6->64->64->3 Tanh PINN Residual */
    ter_real_t d_fx = TER_C(0.0);
    ter_real_t d_fy = TER_C(0.0);
    ter_real_t d_mz = TER_C(0.0);
    if (p->pinn_enabled) {
        ter_real_t kappa_tilde = (kxk / _spos(mu_x * fz_pos, TER_C(10.0))) * kappa;
        ter_real_t alpha_tilde = (kya / _spos(mu_y * fz_pos, TER_C(10.0))) * tan_alpha;
        ter_real_t gamma_sc = gamma / p->gamma_scale_rad;
        ter_real_t slip_sq = kappa_tilde * kappa_tilde + alpha_tilde * alpha_tilde;
        ter_real_t slip_gate = TER_C(1.0) - TER_EXP(-slip_sq / p->slip_gate_scale);
        ter_real_t slip_mag = TER_SQRT(slip_sq + TER_C(1e-6));
        ter_real_t high_slip_gate = TER_C(1.0) / (TER_C(1.0) + TER_EXP(_sclip((slip_mag - TER_C(2.8)) / TER_C(0.4), TER_C(-30.0), TER_C(30.0), TER_C(1e-2))));

        ter_real_t x_raw[TER_PINN_IN_DIM];
        x_raw[0] = kappa_tilde;
        x_raw[1] = alpha_tilde;
        x_raw[2] = dfz;
        x_raw[3] = dpi;
        x_raw[4] = gamma_sc;
        x_raw[5] = dt_norm;

        ter_real_t x_norm[TER_PINN_IN_DIM];
        for (int i = 0; i < TER_PINN_IN_DIM; ++i) {
            x_norm[i] = TER_C(6.0) * TER_TANH(((x_raw[i] - p->x_mean[i]) / p->x_std[i]) / TER_C(6.0));
        }

        ter_real_t h1[TER_PINN_H1_DIM];
        for (int i = 0; i < TER_PINN_H1_DIM; ++i) {
            ter_real_t acc = p->b1[i];
            for (int j = 0; j < TER_PINN_IN_DIM; ++j) {
                acc += p->w1[i][j] * x_norm[j];
            }
            h1[i] = TER_TANH(acc);
        }

        ter_real_t h2[TER_PINN_H2_DIM];
        for (int i = 0; i < TER_PINN_H2_DIM; ++i) {
            ter_real_t acc = p->b2[i];
            for (int j = 0; j < TER_PINN_H1_DIM; ++j) {
                acc += p->w2[i][j] * h1[j];
            }
            h2[i] = TER_TANH(acc);
        }

        ter_real_t raw_out[TER_PINN_OUT_DIM];
        for (int i = 0; i < TER_PINN_OUT_DIM; ++i) {
            ter_real_t acc = p->b3[i];
            for (int j = 0; j < TER_PINN_H2_DIM; ++j) {
                acc += p->w3[i][j] * h2[j];
            }
            raw_out[i] = acc;
        }

        ter_real_t sg = fz_gate * slip_gate * high_slip_gate;
        d_fx = sg * fz_pos * mu_x * p->clip_fx_mu * TER_TANH(raw_out[0] / p->clip_fx_mu);
        d_fy = sg * fz_pos * mu_y * p->clip_fy_mu * TER_TANH(raw_out[1] / p->clip_fy_mu);
        d_mz = sg * fz_pos * p->r0_m * p->clip_mz_norm * TER_TANH(raw_out[2] / p->clip_mz_norm);
    }

    ter_real_t fx_tot = ad->lambda_mux * (fx_mf + d_fx);
    ter_real_t fy_tot = ad->lambda_muy * (fy_mf + d_fy);
    ter_real_t mz_tot = ad->lambda_mz * (mz_mf + d_mz);

    /* Mx, My */
    ter_real_t mx_tot = p->r0_m * fz_pos * (TER_C(1.0) + p->ppmx1 * dpi)
                      * (p->qsx1 - p->qsx2 * gamma + p->qsx3 * (fy_mf / p->fz0)) * fz_gate;
    ter_real_t v_norm = _sabs(v_cx_ms, TER_C(0.5)) / (p->v0_ms > TER_C(1.0) ? p->v0_ms : TER_C(1.0));
    ter_real_t v2 = v_norm * v_norm;
    ter_real_t qsy_sum = p->qsy1 + p->qsy2 * (fx_mf / p->fz0) + p->qsy3 * v_norm + p->qsy4 * v2 * v2;
    ter_real_t my_tot = -p->r0_m * fz_pos * qsy_sum * TER_TANH(v_cx_ms / TER_C(0.5)) * fz_gate;

    /* Layer 3: Footprint geometry */
    ter_real_t v_rot = omega_rads * p->r0_m / (p->v0_ms > TER_C(1.0) ? p->v0_ms : TER_C(1.0));
    ter_real_t r_omega = p->r0_m * (TER_C(1.0) + p->q_v1 * v_rot * v_rot);
    ter_real_t dpi_kpa = (p_hot_pa - p->p0_pa) / TER_C(1000.0);
    ter_real_t k_z = _smax(p->k_z0 + p->k_zp * dpi_kpa, TER_C(20000.0), TER_C(100.0));
    ter_real_t rho_z_lin = fz_pos / k_z;
    ter_real_t rho_z = rho_z_lin / (TER_C(1.0) + TER_C(1.5) * rho_z_lin / p->r0_m);
    ter_real_t r_l = _smax(r_omega - rho_z, TER_C(0.5) * p->r0_m, TER_C(1e-3));
    ter_real_t rho_f0 = p->fz0 / k_z;
    ter_real_t rho_norm = rho_z / _smax(rho_f0, TER_C(1e-4), TER_C(1e-5));
    ter_real_t r_e = _sclip(
        r_omega - rho_f0 * (p->d_re * TER_ATAN(p->b_re * rho_norm) + p->f_re * rho_norm),
        TER_C(0.55) * p->r0_m,
        TER_C(1.05) * r_omega,
        TER_C(1e-4)
    );

    out->fx = fx_tot;
    out->fy = fy_tot;
    out->mz = mz_tot;
    out->mx = mx_tot;
    out->my = my_tot;
    out->mu_x = mu_x * ad->lambda_mux;
    out->mu_y = mu_y * ad->lambda_muy;
    out->mu_therm = mu_therm;
    out->p_hot_pa = p_hot_pa;
    out->r_e = r_e;
    out->r_l = r_l;
}

void ter_tire_step(
    const TerUniversalTireParams *p,
    const TerTrackAdaptation *ad,
    TerTireState *state,
    ter_real_t dt_s,
    ter_real_t kappa_ss,
    ter_real_t alpha_ss,
    ter_real_t fz_n,
    ter_real_t gamma,
    ter_real_t v_cx_ms,
    ter_real_t omega_rads,
    ter_real_t q_brake_rim_w,
    ter_real_t side,
    TerTireOutput *out
) {
    ter_real_t t_b_k = _spos(state->t_b_c + TER_C(273.15), TER_C(1.0));
    ter_real_t t_c_k = p->t_cold_c + TER_C(273.15);
    ter_real_t p_hot = p->p_cold_pa * (t_b_k / (t_c_k > TER_C(200.0) ? t_c_k : TER_C(200.0)));

    ter_real_t fz_ratio = _spos(fz_n / p->fz0, TER_C(0.05));
    ter_real_t p_ratio = _spos(p_hot / p->p0_pa, TER_C(0.1));
    ter_real_t scale = TER_POW(fz_ratio, p->sigma_load_exp) * TER_POW(p_ratio, p->sigma_press_exp);
    ter_real_t sig_k = _sclip(p->sigma_kappa0 * scale, TER_C(0.04), TER_C(0.80), TER_C(1e-3));
    ter_real_t sig_a = _sclip(p->sigma_alpha0 * scale, TER_C(0.06), TER_C(1.20), TER_C(1e-3));
    ter_real_t v_eff = TER_SQRT(v_cx_ms * v_cx_ms + p->v_low_ms * p->v_low_ms);

    ter_real_t decay_k = TER_EXP(-dt_s * v_eff / sig_k);
    ter_real_t decay_a = TER_EXP(-dt_s * v_eff / sig_a);
    state->kappa_t = kappa_ss + (state->kappa_t - kappa_ss) * decay_k;
    state->alpha_t = alpha_ss + (state->alpha_t - alpha_ss) * decay_a;

    ter_tire_eval(p, ad, state->kappa_t, state->alpha_t, fz_n, gamma, p_hot, state->t_s_c, state->t_b_c, v_cx_ms, omega_rads, side, out);

    ter_real_t v_sx = -state->kappa_t * _sabs(v_cx_ms, TER_C(0.01));
    ter_real_t v_sy = -TER_TAN(_sclip(state->alpha_t, TER_C(-1.2), TER_C(1.2), TER_C(1e-3))) * _sabs(v_cx_ms, TER_C(0.01));
    ter_real_t slip_pow = _sabs(out->fx * v_sx + out->fy * v_sy, TER_C(1.0));
    ter_real_t fz_pos = _spos(fz_n, TER_C(10.0));
    ter_real_t acp = TER_POW(_spos(fz_pos / p->fz0, TER_C(0.02)), TER_C(0.7)) * TER_POW(p_ratio, TER_C(-0.5));
    ter_real_t v_pos = _spos(v_cx_ms, TER_C(0.2));
    ter_real_t q_cond = p->h_sb * (state->t_s_c - state->t_b_c);
    ter_real_t q_road = p->h_road_base * acp * (state->t_s_c - p->t_road_c) * (TER_C(1.0) + TER_C(0.08) * v_pos);
    ter_real_t q_air_s = (p->h_air_base + p->h_air_vel * v_pos) * (state->t_s_c - p->t_amb_c);
    ter_real_t d_ts = (p->eta_s * slip_pow - q_cond - q_road - q_air_s) / p->c_s;

    ter_real_t om_abs = _sabs(omega_rads, TER_C(0.5));
    ter_real_t f_mag = _sabs(out->fx, TER_C(5.0)) + _sabs(out->fy, TER_C(5.0));
    ter_real_t q_hyst = p->k_hyst * om_abs * f_mag;
    ter_real_t q_rim = p->k_brake_rim * _spos(q_brake_rim_w, TER_C(1.0));
    ter_real_t q_air_b = p->h_b_amb * (TER_C(1.0) + TER_C(0.04) * v_pos) * (state->t_b_c - p->t_amb_c);
    ter_real_t d_tb = (q_hyst + q_cond + q_rim - q_air_b) / p->c_b;

    state->t_s_c += dt_s * d_ts;
    state->t_b_c += dt_s * d_tb;
    state->p_hot_pa = p->p_cold_pa * (_spos(state->t_b_c + TER_C(273.15), TER_C(1.0)) / t_c_k);
}

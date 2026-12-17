/*
 * TeR_OnlineSysID -- Strict ISO C99 Zero-Heap Implementation
 * Exact 1-to-1 mathematical parity with Python TeROnlineSysID.
 * Zero malloc/free/heap calls. Pure ASCII only.
 */

#include "ter_online_sysid.h"
#include <math.h>
#include <string.h>

static double _clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void _vff_rls_scalar_step(
    uint32_t idx,
    uint8_t gate,
    double y_meas,
    double phi_reg,
    const ter_online_sysid_cfg_t *cfg,
    ter_online_sysid_state_t *st,
    uint8_t *gate_out,
    uint32_t *flops
) {
    double lo, hi, span, pref, y_n, phi_n, th, err, wh, h_lim, e_norm;
    double lmin, lmax, lam, p, phi2, denom, k_gain, p_new, raw_step;
    double pos_w, dist_hi, dist_lo, barrier, th_next;

    *gate_out = gate;
    if (!gate || !isfinite(y_meas) || !isfinite(phi_reg)) {
        return;
    }

    pref = cfg->phi_ref[idx];
    if (fabs(phi_reg) < 1e-6 * pref) {
        *gate_out = 0U;
        return;
    }

    lo = cfg->lo_bounds[idx];
    hi = cfg->hi_bounds[idx];
    span = hi - lo;
    y_n = y_meas / pref;
    phi_n = phi_reg / pref;
    th = st->theta_hat[idx];
    p = st->cov_p[idx];

    /* Innovation error */
    err = y_n - phi_n * th;
    h_lim = cfg->huber_norm[idx];

    /* Hard chi-squared outlier guard (> 4.5x Huber scale) */
    if (fabs(err) > 4.5 * h_lim) {
        st->outlier_reject_counts[idx] += 1U;
        *flops += 10U;
        return;
    }

    /* Smooth C^inf Huber/Cauchy weight + adaptive VFF lambda */
    wh = 1.0 / (1.0 + (err / h_lim) * (err / h_lim));
    e_norm = (err / cfg->vff_err_norm[idx]);
    e_norm = e_norm * e_norm;
    if (e_norm > 16.0) e_norm = 16.0;
    lmin = cfg->lam_min[idx];
    lmax = cfg->lam_max[idx];
    lam = lmax - (lmax - lmin) * (e_norm / (1.0 + e_norm));

    phi2 = wh * phi_n * phi_n;
    denom = lam + phi2 * p;
    k_gain = (p * wh * phi_n) / denom;
    p_new = _clamp_d((p - k_gain * phi_n * p) / lam, cfg->p_min[idx], cfg->p_max[idx]);

    /* C^inf smooth bounded step projection inside (lo, hi) */
    raw_step = k_gain * err;
    pos_w = 0.5 * (1.0 + tanh(raw_step / 1e-5));
    dist_hi = (hi > th) ? (hi - th) / span : 0.0;
    dist_lo = (th > lo) ? (th - lo) / span : 0.0;
    barrier = pos_w * (1.0 - exp(-12.0 * dist_hi)) + (1.0 - pos_w) * (1.0 - exp(-12.0 * dist_lo));
    th_next = _clamp_d(th + barrier * raw_step, lo + 1e-6, hi - 1e-6);

    st->theta_hat[idx] = th_next;
    st->cov_p[idx] = p_new;
    st->fisher_info[idx] = st->fisher_info[idx] * lam + phi2;
    st->pe_gate_counts[idx] += 1U;
    *flops += 38U;
}

void ter_online_sysid_cfg_default(ter_online_sysid_cfg_t *cfg, uint8_t is_ter27_4wd) {
    uint32_t j;
    static const double init_d[8] = {1.15, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00};
    static const double lo_d[8]   = {0.45, 0.65, 0.70, 0.95, 0.95, 0.70, 0.70, 0.75};
    static const double hi_d[8]   = {1.65, 1.35, 1.25, 1.05, 1.06, 1.30, 1.40, 1.30};
    static const double p0_d[8]   = {0.10, 0.18, 0.09, 0.06, 0.06, 0.12, 0.12, 0.06};
    static const double pmin_d[8] = {0.0025, 0.0012, 0.0015, 0.0005, 0.0005, 0.0020, 0.0020, 0.0015};
    static const double pmax_d[8] = {0.16, 0.22, 0.12, 0.08, 0.08, 0.16, 0.16, 0.10};
    static const double lmin_d[8] = {0.850, 0.935, 0.945, 0.960, 0.960, 0.925, 0.935, 0.955};
    static const double lmax_d[8] = {0.9960, 0.9980, 0.9980, 0.9990, 0.9990, 0.9975, 0.9980, 0.9985};
    static const double pref_d[8] = {9.81, 1500.0, 600.0, 12.0, 12.0, 2200.0, 200.0, 1000.0};
    static const double hub_d[8]  = {0.42, 0.45, 0.35, 0.08, 0.08, 0.35, 0.40, 0.40};
    static const double verr_d[8] = {0.20, 0.22, 0.16, 0.03, 0.03, 0.16, 0.18, 0.18};

    memset(cfg, 0, sizeof(*cfg));
    cfg->dt_s = 0.005;
    cfg->gravity_ms2 = 9.81;
    cfg->air_density_kgm3 = 1.225;
    cfg->r_wheel_nom_m = 0.2032;
    cfg->wheelbase_m = 1.540;
    cfg->pushrod_f_static_m = 0.0;
    cfg->pushrod_r_static_m = 0.0;
    cfg->k_brk_n_per_bar = 180.0;

    if (is_ter27_4wd) {
        cfg->mass_kg = 280.0;
        cfg->m_eff_long_kg = 280.0 + (4.0 * 0.35) / (0.2032 * 0.2032);
        cfg->lf_m = 0.847;
        cfg->lr_m = 0.693;
        cfg->cla_nom_m2 = 4.68;
        cfg->cda_nom_m2 = 1.42;
        cfg->f_roll_nom_n = 42.0;
        cfg->c_alpha_f_nom_nrad = 22000.0;
        cfg->c_alpha_r_nom_nrad = 26000.0;
        cfg->k_pushrod_f_nm = 56000.0;
        cfg->k_pushrod_r_nm = 76000.0;
    } else {
        cfg->mass_kg = 240.0;
        cfg->m_eff_long_kg = 240.0;
        cfg->lf_m = 0.770;
        cfg->lr_m = 0.770;
        cfg->cla_nom_m2 = 2.10;
        cfg->cda_nom_m2 = 1.15;
        cfg->f_roll_nom_n = 36.0;
        cfg->c_alpha_f_nom_nrad = 6600.0;
        cfg->c_alpha_r_nom_nrad = 6800.0;
        cfg->k_pushrod_f_nm = 50000.0;
        cfg->k_pushrod_r_nm = 62000.0;
    }

    for (j = 0U; j < TER_OSYS_NUM_PARAMS; ++j) {
        cfg->init_params[j] = init_d[j];
        cfg->lo_bounds[j] = lo_d[j];
        cfg->hi_bounds[j] = hi_d[j];
        cfg->p_init[j] = p0_d[j];
        cfg->p_min[j] = pmin_d[j];
        cfg->p_max[j] = pmax_d[j];
        cfg->lam_min[j] = lmin_d[j];
        cfg->lam_max[j] = lmax_d[j];
        cfg->phi_ref[j] = pref_d[j];
        cfg->huber_norm[j] = hub_d[j];
        cfg->vff_err_norm[j] = verr_d[j];
    }
}

void ter_online_sysid_init(
    ter_online_sysid_state_t *st,
    const ter_online_sysid_cfg_t *cfg
) {
    uint32_t j;
    memset(st, 0, sizeof(*st));
    for (j = 0U; j < TER_OSYS_NUM_PARAMS; ++j) {
        st->theta_hat[j] = _clamp_d(cfg->init_params[j], cfg->lo_bounds[j] + 1e-6, cfg->hi_bounds[j] - 1e-6);
        st->cov_p[j] = cfg->p_init[j];
        st->fisher_info[j] = 1.0;
    }
    st->initialized = 1U;
}

void ter_online_sysid_step(
    ter_online_sysid_state_t *st,
    const ter_online_sysid_cfg_t *cfg,
    const ter_online_sysid_in_t *in,
    ter_online_sysid_out_t *out
) {
    uint32_t flops = 0U;
    uint32_t j;
    double dt = cfg->dt_s;
    double vx_pred, vy_pred, wz_f, vx_f, vy_f, v_safe;
    double af, ar, alpha_eff_rad, alpha_eff_deg;
    double re_f, re_r, om_f_mean, om_r_mean, kap_f, kap_r, kap_eff;
    double fz_aero_nom, fz_ratio, a_comb, s_norm, eta_sat;
    double f_drag_nom, f_brk_meas, f_brk_nom, fz_pr_dyn;
    uint8_t active, g_mu, g_ca, g_cla, g_ref, g_rer, g_brk, g_drg, g_ped;
    double fy_meas, fy_nom_slope;

    if (!st->initialized) {
        ter_online_sysid_init(st, cfg);
    }
    memset(out, 0, sizeof(*out));

    /* 1. 4-State Augmented Kinematic Observer / Complementary IEKF (vx, vy, wz, beta) */
    wz_f = (st->step_count == 0U)
        ? in->wz_rads
        : (st->wz_hat_rads + 0.55 * (in->wz_rads - st->wz_hat_rads));
    vx_pred = st->vx_hat_ms + (in->ax_ms2 + wz_f * st->vy_hat_ms) * dt;
    if (vx_pred < 0.0) vx_pred = 0.0;
    vx_f = (st->step_count == 0U)
        ? ((in->vx_ms > 0.0) ? in->vx_ms : 0.0)
        : (vx_pred + 0.28 * (in->vx_ms - vx_pred));
    if (vx_f < 0.0) vx_f = 0.0;

    vy_pred = st->vy_hat_ms * (1.0 - 1.2 * dt) + (in->ay_ms2 - wz_f * vx_f) * dt;
    vy_f = (st->step_count == 0U)
        ? in->vy_ms
        : (vy_pred + 0.35 * (in->vy_ms - vy_pred));

    st->vx_hat_ms = vx_f;
    st->vy_hat_ms = vy_f;
    st->wz_hat_rads = wz_f;
    v_safe = (vx_f > 2.0) ? vx_f : 2.0;
    st->beta_hat_rad = atan2(vy_f, v_safe);
    flops += 28U;

    /* 2. Slip Angles & Wheel Slip Ratios */
    af = in->delta_rad - atan2(vy_f + cfg->lf_m * wz_f, v_safe);
    ar = -atan2(vy_f - cfg->lr_m * wz_f, v_safe);
    alpha_eff_rad = 0.5 * (fabs(af) + fabs(ar));
    alpha_eff_deg = alpha_eff_rad * 57.29577951308232;

    re_f = cfg->r_wheel_nom_m * st->theta_hat[TER_OSYS_IDX_RE_F];
    re_r = cfg->r_wheel_nom_m * st->theta_hat[TER_OSYS_IDX_RE_R];
    om_f_mean = 0.5 * (in->omega_fl_rads + in->omega_fr_rads);
    om_r_mean = 0.5 * (in->omega_rl_rads + in->omega_rr_rads);
    kap_f = in->has_front_wheel_speed ? ((om_f_mean * re_f - vx_f) / v_safe) : 0.0;
    kap_r = (om_r_mean * re_r - vx_f) / v_safe;
    kap_eff = (fabs(kap_r) > fabs(kap_f)) ? fabs(kap_r) : fabs(kap_f);
    flops += 24U;

    /* 3. Dynamic Normal Load & Aero Force Terms */
    fz_aero_nom = 0.5 * cfg->air_density_kgm3 * cfg->cla_nom_m2 * (vx_f * vx_f);
    fz_ratio = 1.0 + (st->theta_hat[TER_OSYS_IDX_LAMBDA_CLA] * fz_aero_nom) / (cfg->mass_kg * cfg->gravity_ms2);
    f_drag_nom = 0.5 * cfg->air_density_kgm3 * cfg->cda_nom_m2 * (vx_f * vx_f) + cfg->f_roll_nom_n;
    a_comb = sqrt(in->ax_ms2 * in->ax_ms2 + in->ay_ms2 * in->ay_ms2);
    flops += 16U;

    /* 4. Persistent Excitation (PE) + Observability Gating across all 8 channels */
    active = (in->valid_active != 0U) ? 1U : 0U;

    /* [0] mu_peak_hat: combined slip exceeds linear limit, clean active turn/launch */
    s_norm = sqrt((alpha_eff_rad / 0.078) * (alpha_eff_rad / 0.078) + (kap_eff / 0.085) * (kap_eff / 0.085));
    eta_sat = tanh(1.03 * s_norm);
    g_mu = (active && in->has_steering_angle && !in->steer_saturated && (vx_f > 6.5) &&
            ((alpha_eff_deg > 3.8 && (a_comb / (cfg->gravity_ms2 * fz_ratio) > 0.55)) ||
             (kap_eff > 0.045 && (a_comb / (cfg->gravity_ms2 * fz_ratio) > 0.55))) &&
            (eta_sat > 0.50)) ? 1U : 0U;
    _vff_rls_scalar_step(
        TER_OSYS_IDX_MU_PEAK, g_mu,
        a_comb, cfg->gravity_ms2 * fz_ratio * eta_sat,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_MU_PEAK], &flops
    );

    /* [1] lambda_ca_hat: clean linear cornering (0.30 g < |ay| < 0.75 g, vx > 7 m/s, |delta| < 20 deg) */
    g_ca = (active && in->has_steering_angle && !in->steer_saturated &&
            fabs(in->delta_rad) < 0.34906585 &&
            vx_f > 7.0 && fabs(in->ay_ms2) > 2.943 && fabs(in->ay_ms2) < 7.358 &&
            kap_eff < 0.05) ? 1U : 0U;
    fy_meas = cfg->mass_kg * in->ay_ms2;
    fy_nom_slope = (cfg->c_alpha_f_nom_nrad * af + cfg->c_alpha_r_nom_nrad * ar) * fz_ratio;
    _vff_rls_scalar_step(
        TER_OSYS_IDX_LAMBDA_CA, g_ca,
        fy_meas, fy_nom_slope,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_LAMBDA_CA], &flops
    );

    /* [2] lambda_cla_hat: straight/gentle high-speed compression on pushrod pots */
    g_cla = (active && in->has_pushrod_pots &&
             vx_f > 15.0 && fabs(in->ax_ms2) < 2.4525 && fabs(in->ay_ms2) < 4.905) ? 1U : 0U;
    fz_pr_dyn = cfg->k_pushrod_f_nm * (in->pushrod_f_m - cfg->pushrod_f_static_m) +
                cfg->k_pushrod_r_nm * (in->pushrod_r_m - cfg->pushrod_r_static_m);
    _vff_rls_scalar_step(
        TER_OSYS_IDX_LAMBDA_CLA, g_cla,
        fz_pr_dyn, fz_aero_nom,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_LAMBDA_CLA], &flops
    );

    /* [3] re_scale_f_hat and [4] re_scale_r_hat: low-torque free-rolling wheel radius */
    g_rer = (active && vx_f > 6.5 && fabs(in->t_axle_cmd_nm) < 20.0 &&
             kap_eff < 0.08 && fabs(in->ax_ms2) < 1.5 && om_r_mean > 20.0) ? 1U : 0U;
    g_ref = (g_rer && in->has_front_wheel_speed && om_f_mean > 20.0) ? 1U : 0U;
    _vff_rls_scalar_step(
        TER_OSYS_IDX_RE_F, g_ref,
        vx_f, om_f_mean * cfg->r_wheel_nom_m,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_RE_F], &flops
    );
    _vff_rls_scalar_step(
        TER_OSYS_IDX_RE_R, g_rer,
        vx_f, om_r_mean * cfg->r_wheel_nom_m,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_RE_R], &flops
    );

    /* [5] brake_gain_hat: clean braking without wheel lock (requires pressure transducer) */
    g_brk = (active && in->has_brake_pressure && in->p_brake_bar > 8.0 &&
             kap_eff < 0.12 && vx_f > 4.0 && in->ax_ms2 < -1.5) ? 1U : 0U;
    f_brk_meas = -cfg->m_eff_long_kg * in->ax_ms2 - st->theta_hat[TER_OSYS_IDX_DRAG_SCALE] * f_drag_nom;
    if (f_brk_meas < 0.0) f_brk_meas = 0.0;
    f_brk_nom = cfg->k_brk_n_per_bar * in->p_brake_bar;
    _vff_rls_scalar_step(
        TER_OSYS_IDX_BRK_GAIN, g_brk,
        f_brk_meas, f_brk_nom,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_BRK_GAIN], &flops
    );

    /* [6] drag_scale_hat: decoupled straight coast/cruise gate */
    g_drg = (active && in->has_steering_angle && fabs(in->delta_rad) < 0.043633 &&
             fabs(in->t_axle_cmd_nm) < 12.0 && in->p_brake_bar < 1.0 && in->brake < 0.02 &&
             in->throttle < 0.03 && vx_f > 10.0) ? 1U : 0U;
    _vff_rls_scalar_step(
        TER_OSYS_IDX_DRAG_SCALE, g_drg,
        -cfg->m_eff_long_kg * in->ax_ms2 + in->t_axle_cmd_nm / re_r, f_drag_nom,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_DRAG_SCALE], &flops
    );

    /* [7] pedal_gain_hat: decoupled straight traction gate */
    g_ped = (active && in->has_steering_angle && fabs(in->delta_rad) < 0.043633 &&
             in->throttle > 0.25 && in->p_brake_bar < 1.0 && in->brake < 0.02 &&
             kap_eff < 0.035 && vx_f > 6.5 && in->t_axle_cmd_nm > 15.0) ? 1U : 0U;
    _vff_rls_scalar_step(
        TER_OSYS_IDX_PEDAL_GAIN, g_ped,
        cfg->m_eff_long_kg * in->ax_ms2 + st->theta_hat[TER_OSYS_IDX_DRAG_SCALE] * f_drag_nom,
        in->t_axle_cmd_nm / re_r,
        cfg, st, &out->pe_gates[TER_OSYS_IDX_PEDAL_GAIN], &flops
    );

    st->step_count += 1U;
    out->vx_hat_ms = st->vx_hat_ms;
    out->vy_hat_ms = st->vy_hat_ms;
    out->wz_hat_rads = st->wz_hat_rads;
    out->beta_hat_rad = st->beta_hat_rad;
    out->alpha_eff_deg = alpha_eff_deg;
    out->kappa_eff = kap_eff;
    for (j = 0U; j < TER_OSYS_NUM_PARAMS; ++j) {
        out->theta_hat[j] = st->theta_hat[j];
        out->fisher_trace += st->fisher_info[j];
    }
    out->flops_step = flops;
}

size_t ter_online_sysid_sizeof_state(void) {
    return sizeof(ter_online_sysid_state_t);
}

size_t ter_online_sysid_sizeof_cfg(void) {
    return sizeof(ter_online_sysid_cfg_t);
}

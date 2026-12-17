#include "ter27_championship_ctrl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * STM32F405 @ 168 MHz Budget & 10,000-Cycle Stress Certification Harness
 * Strict C99, 100% pure ASCII, zero heap allocation in control core.
 */

#define STM32F405_EFF_MFLOPS    30.0f
#define SRAM_BUDGET_BYTES       69632U  /* 68.0 KB */
#define WCET_BUDGET_MS          2.19f   /* < 45% of 5.0 ms cycle */
#define STRESS_CYCLES           10000

static ter27_ctrl_ctx_t g_ctx;
static ter27_ctrl_in_t g_in;
static ter27_ctrl_out_t g_out;

static int check_finite_out(const ter27_ctrl_out_t *o) {
    for (int i = 0; i < TER27_NUM_WHEELS; ++i) {
        if (!isfinite(o->t_wheel_nm[i])) {
            return 0;
        }
    }
    if (!isfinite(o->p_dc_w) || !isfinite(o->p_dc_avg_500ms_w) || !isfinite(o->p_loss_w)) {
        return 0;
    }
    if (!isfinite(o->vx_comp_ms) || !isfinite(o->vy_comp_ms) || !isfinite(o->r_comp_rads)) {
        return 0;
    }
    if (!isfinite(o->front_rh_m) || !isfinite(o->kappa_h_est)) {
        return 0;
    }
    return 1;
}

int main(void) {
    ter27_params_t params;
    ter27_params_init_default(&params);
    ter27_ctrl_init(&g_ctx, &params);

    /* 1. Exact Static SRAM Footprint Audit */
    size_t sz_params = sizeof(ter27_params_t);
    size_t sz_can    = sizeof(ter27_can_comp_t);
    size_t sz_mtte   = sizeof(ter27_mtte_dob_t);
    size_t sz_bspd   = sizeof(ter27_bspd_guard_t);
    size_t sz_pwr    = sizeof(ter27_pwr_sup_t);
    size_t sz_qp     = sizeof(ter27_conic_qp_t);
    size_t sz_ctx    = ter27_ctrl_sizeof_ctx();
    size_t sz_io     = sizeof(ter27_ctrl_in_t) + sizeof(ter27_ctrl_out_t);
    size_t sz_total  = sz_ctx + sz_io;

    printf("=== TeR27 Championship C99 STM32F405 Certification ===\n");
    printf("[SRAM] ter27_params_t   : %zu bytes\n", sz_params);
    printf("[SRAM] ter27_can_comp_t : %zu bytes\n", sz_can);
    printf("[SRAM] ter27_mtte_dob_t : %zu bytes\n", sz_mtte);
    printf("[SRAM] ter27_bspd_t     : %zu bytes\n", sz_bspd);
    printf("[SRAM] ter27_pwr_sup_t  : %zu bytes\n", sz_pwr);
    printf("[SRAM] ter27_conic_qp_t : %zu bytes\n", sz_qp);
    printf("[SRAM] ter27_ctrl_ctx_t : %zu bytes\n", sz_ctx);
    printf("[SRAM] I/O structs      : %zu bytes\n", sz_io);
    printf("[SRAM] Total Static     : %zu bytes (%.3f KB) / limit 68.000 KB (%u bytes)\n",
           sz_total, (double)sz_total / 1024.0, SRAM_BUDGET_BYTES);

    /* 2. 10,000-Cycle Stress Test Battery */
    uint32_t nan_inf_count = 0U;
    uint32_t bspd_trip_count = 0U;
    uint32_t pwr_avg_viol_count = 0U;
    uint32_t pwr_regen_viol_count = 0U;
    uint32_t fast_path_hits = 0U;
    uint32_t max_flops = 0U;
    uint32_t max_fast_flops = 0U;
    uint32_t max_alqp_flops = 0U;
    uint64_t sum_flops = 0ULL;
    float max_kappa_h = 0.0f;
    float max_p_dc_avg_kw = 0.0f;
    float min_p_dc_kw = 0.0f;

    clock_t t0 = clock();

    for (int step = 0; step < STRESS_CYCLES; ++step) {
        memset(&g_in, 0, sizeof(g_in));
        float phase_t = (float)(step % 2000) * 0.005f;
        int regime = step / 1667; /* 6 regimes across 10,000 steps */

        g_in.v_dc_v = 540.0f;
        g_in.wheel_enable_mask = 0x0FU;
        g_in.can_delay_override = 25;
        g_in.use_mz_req_override = 1U;
        for (int i = 0; i < 4; ++i) {
            g_in.fz_n[i] = 750.0f;
            g_in.fy_n[i] = 0.0f;
            g_in.mu_est[i] = 1.45f;
            g_in.temp_motor_c[i] = (i < 2) ? 75.0f : 125.0f;
        }

        if (regime == 0) {
            /* Regime 0: Launch 0 -> 28 m/s with wheel spin & 80 kW ceiling */
            float vx = fminf(28.0f, 1.5f + 2.8f * phase_t);
            g_in.vx_meas_ms = vx;
            g_in.vy_meas_ms = 0.05f * sinf(phase_t);
            g_in.r_meas_rads = 0.02f * sinf(phase_t);
            float om = vx / params.r_wheel_m;
            for (int i = 0; i < 4; ++i) {
                g_in.omega_w_rads[i] = om * ((i >= 2 && step % 50 < 15) ? 1.12f : 1.02f);
                g_in.fz_n[i] = (i < 2) ? 550.0f : 980.0f;
            }
            g_in.fx_req_n = 4800.0f;
            g_in.mz_req_nm = 40.0f * sinf(phase_t);
            g_in.delta_rad = 0.02f * sinf(phase_t);
            g_in.delta_dot_rads = 0.02f * cosf(phase_t);
            g_in.p_brake_bar = 0.0f;
        } else if (regime == 1) {
            /* Regime 1: Hard braking from 30 m/s (-2.2 g), BSPD > 65% hard threshold */
            float vx = fmaxf(2.0f, 30.0f - 3.5f * phase_t);
            g_in.vx_meas_ms = vx;
            g_in.vy_meas_ms = 0.0f;
            g_in.r_meas_rads = 0.0f;
            float om = vx / params.r_wheel_m;
            for (int i = 0; i < 4; ++i) {
                g_in.omega_w_rads[i] = om * 0.94f;
                g_in.fz_n[i] = (i < 2) ? 1250.0f : 420.0f;
            }
            g_in.fx_req_n = -5200.0f;
            g_in.mz_req_nm = 0.0f;
            g_in.delta_rad = 0.0f;
            g_in.p_brake_bar = 24.0f; /* > 19.5 bar (65% of 30 bar) */
            g_in.fx_hyd_brake_front_n = -1600.0f;
            g_in.fx_hyd_brake_rear_n = -200.0f;
        } else if (regime == 2) {
            /* Regime 2: Light trail-braking + cornering (BSPD <= +2.5 kW) */
            float vx = 20.0f - 1.0f * sinf(phase_t);
            g_in.vx_meas_ms = vx;
            g_in.vy_meas_ms = 0.8f * sinf(0.5f * phase_t);
            g_in.r_meas_rads = 0.9f * sinf(0.5f * phase_t);
            float om = vx / params.r_wheel_m;
            for (int i = 0; i < 4; ++i) {
                g_in.omega_w_rads[i] = om;
                g_in.fy_n[i] = 450.0f * sinf(0.5f * phase_t);
            }
            g_in.fx_req_n = 600.0f; /* Deliberate positive drive under light brake */
            g_in.mz_req_nm = 320.0f * sinf(0.5f * phase_t);
            g_in.delta_rad = 0.12f * sinf(0.5f * phase_t);
            g_in.delta_dot_rads = 0.06f * cosf(0.5f * phase_t);
            g_in.p_brake_bar = 9.0f; /* Light trail-braking zone */
        } else if (regime == 3) {
            /* Regime 3: Split-mu (0.57 left / 0.40 right) + high yaw rate CBF test */
            float vx = 22.0f;
            g_in.vx_meas_ms = vx;
            g_in.vy_meas_ms = 1.6f;
            g_in.r_meas_rads = 1.8f;
            float om = vx / params.r_wheel_m;
            for (int i = 0; i < 4; ++i) {
                g_in.omega_w_rads[i] = om;
                g_in.mu_est[i] = (i == 0 || i == 2) ? 0.57f : 0.40f;
                g_in.fy_n[i] = 180.0f;
            }
            g_in.fx_req_n = 2400.0f;
            g_in.mz_req_nm = 250.0f;
            g_in.delta_rad = 0.14f;
            g_in.delta_dot_rads = 0.10f;
            g_in.p_brake_bar = 0.0f;
        } else if (regime == 4) {
            /* Regime 4: 3WD Limp-Home (FR motor disabled: mask = 0x0D) */
            float vx = 18.0f;
            g_in.vx_meas_ms = vx;
            g_in.vy_meas_ms = 0.3f;
            g_in.r_meas_rads = 0.4f;
            float om = vx / params.r_wheel_m;
            for (int i = 0; i < 4; ++i) {
                g_in.omega_w_rads[i] = om;
                g_in.fy_n[i] = 220.0f;
            }
            g_in.fx_req_n = 2200.0f;
            g_in.mz_req_nm = 120.0f;
            g_in.delta_rad = 0.08f;
            g_in.wheel_enable_mask = 0x0DU; /* Disable FR */
            g_in.p_brake_bar = 0.0f;
        } else {
            /* Regime 5: Steady high-speed cornering + CAN delay jitter (20..30 steps) */
            float vx = 25.0f;
            g_in.vx_meas_ms = vx;
            g_in.vy_meas_ms = 0.4f;
            g_in.r_meas_rads = 0.6f;
            float om = vx / params.r_wheel_m;
            for (int i = 0; i < 4; ++i) {
                g_in.omega_w_rads[i] = om;
                g_in.fy_n[i] = 350.0f;
            }
            g_in.fx_req_n = 1800.0f;
            g_in.mz_req_nm = 140.0f;
            g_in.delta_rad = 0.07f;
            g_in.can_delay_override = 20 + (step % 11); /* Jitter 20..30 */
            g_in.p_brake_bar = 0.0f;
        }

        ter27_ctrl_step(&g_ctx, &g_in, &g_out);

        if (!check_finite_out(&g_out)) {
            nan_inf_count++;
        }

        /* Verify BSPD compliance */
        if (g_out.bspd_trip_flag) {
            bspd_trip_count++;
        }
        if (g_out.bspd_state == TER27_BSPD_HARD_BRAKE) {
            for (int i = 0; i < 4; ++i) {
                if (g_out.t_wheel_nm[i] > 1e-4f) {
                    bspd_trip_count++;
                }
            }
        } else if (g_out.bspd_state == TER27_BSPD_LIGHT_TRAIL) {
            if (g_out.p_dc_w > params.bspd_light_p_max_w + 1.0f) {
                bspd_trip_count++;
            }
        }

        /* Verify 500 ms moving average <= 80.0 kW and regen >= -25.0 kW */
        if (g_out.pwr_500ms_violation || g_out.p_dc_avg_500ms_w > params.p_dc_avg_max_w + 1.0f) {
            pwr_avg_viol_count++;
        }
        if (g_out.p_dc_w < -params.p_dc_regen_limit_w - 1.0f) {
            pwr_regen_viol_count++;
        }

        if (g_out.fast_path_used) {
            fast_path_hits++;
            if (g_out.flops_this_cycle > max_fast_flops) {
                max_fast_flops = g_out.flops_this_cycle;
            }
        } else {
            if (g_out.flops_this_cycle > max_alqp_flops) {
                max_alqp_flops = g_out.flops_this_cycle;
            }
        }
        if (g_out.flops_this_cycle > max_flops) {
            max_flops = g_out.flops_this_cycle;
        }
        sum_flops += g_out.flops_this_cycle;

        if (g_out.kappa_h_est > max_kappa_h) {
            max_kappa_h = g_out.kappa_h_est;
        }
        if (g_out.p_dc_avg_500ms_w * 1e-3f > max_p_dc_avg_kw) {
            max_p_dc_avg_kw = g_out.p_dc_avg_500ms_w * 1e-3f;
        }
        if (g_out.p_dc_w * 1e-3f < min_p_dc_kw) {
            min_p_dc_kw = g_out.p_dc_w * 1e-3f;
        }
    }

    clock_t t1 = clock();
    double host_total_ms = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    double host_us_per_step = (host_total_ms * 1000.0) / (double)STRESS_CYCLES;

    /* Isolated KKT fast-path QP FLOP measurement */
    uint32_t kkt_qp_flops = 0U;
    uint8_t kkt_iso_hit = 0U;
    {
        static ter27_ctrl_ctx_t iso_ctx;
        ter27_ctrl_in_t iso_in;
        ter27_ctrl_out_t iso_out;
        ter27_ctrl_init(&iso_ctx, &params);
        memset(&iso_in, 0, sizeof(iso_in));
        iso_in.vx_meas_ms = 20.0f;
        iso_in.vy_meas_ms = 0.2f;
        iso_in.r_meas_rads = 0.3f;
        iso_in.fx_req_n = 1800.0f;
        iso_in.mz_req_nm = 120.0f;
        iso_in.use_mz_req_override = 1U;
        iso_in.delta_rad = 0.06f;
        iso_in.delta_dot_rads = 0.01f;
        iso_in.v_dc_v = 540.0f;
        iso_in.wheel_enable_mask = 0x0FU;
        for (int i = 0; i < 4; ++i) {
            iso_in.omega_w_rads[i] = 100.0f;
            iso_in.fz_n[i] = 750.0f;
            iso_in.fy_n[i] = 200.0f;
            iso_in.mu_est[i] = 1.45f;
            iso_in.temp_motor_c[i] = 85.0f;
        }
        uint32_t fl_warm = 0U;
        ter27_conic_alloc_step(&iso_ctx, &iso_in, NULL, &iso_out, &fl_warm);
        iso_in.fx_req_n = 1810.0f;
        iso_in.mz_req_nm = 122.0f;
        ter27_conic_alloc_step(&iso_ctx, &iso_in, NULL, &iso_out, &kkt_qp_flops);
        kkt_iso_hit = iso_out.fast_path_used;
    }

    /* Conservative STM32F405 WCET calculation @ 30 MFLOP/s effective */
    float wcet_total_ms = (float)max_flops / (STM32F405_EFF_MFLOPS * 1000.0f);
    float wcet_kkt_qp_us = (float)kkt_qp_flops / STM32F405_EFF_MFLOPS;
    float avg_flops = (float)sum_flops / (float)STRESS_CYCLES;
    float hit_rate_pct = 100.0f * (float)fast_path_hits / (float)STRESS_CYCLES;

    printf("[FLOP] Avg FLOPs/cycle  : %.1f\n", (double)avg_flops);
    printf("[FLOP] Max Fast-Path    : %u FLOPs (full pipeline)\n", max_fast_flops);
    printf("[FLOP] Max AL-QP 16-it  : %u FLOPs (worst-case pipeline)\n", max_alqp_flops);
    printf("[FLOP] Worst-Case Total : %u FLOPs\n", max_flops);
    printf("[WCET] STM32F405 @ 30 MFLOP/s : %.4f ms (%.2f%% of 5.0 ms) / limit %.2f ms\n",
           (double)wcet_total_ms, (double)(wcet_total_ms / 5.0f * 100.0f), (double)WCET_BUDGET_MS);
    printf("[KKT ] Isolated KKT Allocator : %u FLOPs -> %.2f us (limit < 20.0 us)\n",
           kkt_qp_flops, (double)wcet_kkt_qp_us);
    printf("[KKT ] Fast-Path Hit Rate     : %.2f%% (%u / %d)\n",
           (double)hit_rate_pct, fast_path_hits, STRESS_CYCLES);
    printf("[HOST] x86_64 Wall Time       : %.2f us/cycle (%.2f ms for %d cycles)\n",
           host_us_per_step, host_total_ms, STRESS_CYCLES);
    printf("[SAFE] NaNs/Infs              : %u\n", nan_inf_count);
    printf("[SAFE] BSPD Trips             : %u\n", bspd_trip_count);
    printf("[SAFE] 500ms >80kW Violations : %u (peak 500ms avg = %.3f kW)\n",
           pwr_avg_viol_count, (double)max_p_dc_avg_kw);
    printf("[SAFE] Regen <-25kW Violations: %u (min P_DC = %.3f kW)\n",
           pwr_regen_viol_count, (double)min_p_dc_kw);
    printf("[COND] Max Hessian kappa(H)   : %.2f (limit < 1000.0)\n", (double)max_kappa_h);

    int pass = 1;
    if (sz_total > SRAM_BUDGET_BYTES) {
        fprintf(stderr, "FAIL: SRAM budget exceeded!\n");
        pass = 0;
    }
    if (wcet_total_ms > WCET_BUDGET_MS) {
        fprintf(stderr, "FAIL: WCET budget exceeded!\n");
        pass = 0;
    }
    if (nan_inf_count > 0U || bspd_trip_count > 0U || pwr_avg_viol_count > 0U || pwr_regen_viol_count > 0U) {
        fprintf(stderr, "FAIL: Safety invariant violated!\n");
        pass = 0;
    }
    if (max_kappa_h >= 1000.0f) {
        fprintf(stderr, "FAIL: Condition number kappa(H) >= 1000!\n");
        pass = 0;
    }
    if (!kkt_iso_hit || wcet_kkt_qp_us >= 20.0f) {
        fprintf(stderr, "FAIL: KKT fast-path not hit or >= 20 us!\n");
        pass = 0;
    }

    printf("[CERT] STATUS: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

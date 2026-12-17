/*
 * benchmark_c99.c
 * Measures single-wheel evaluation latency over 1,000,000 calls and prints JSON.
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
#include "ter_universal_tire.h"
#include "ter_universal_tire_data.h"

int main(void) {
    const int n_iters = 1000000;
    TerTireOutput out;
    volatile ter_real_t sink = TER_C(0.0);

    const ter_real_t cases[4][10] = {
        {0.05, 0.08, 850.0, -0.02, 83000.0, 58.0, 52.0, 18.0, 88.0, 1.0},
        {-0.12, -0.15, 1100.0, -0.03, 92000.0, 68.0, 60.0, 22.0, 108.0, 1.0},
        {0.0, 0.0, 0.0, 0.0, 83000.0, 55.0, 55.0, 15.0, 73.8, 1.0},
        {0.10, -0.05, 450.0, 0.01, 76000.0, 42.0, 38.0, 12.0, 60.0, 1.0}
    };

    /* Warmup */
    for (int i = 0; i < 1000; ++i) {
        ter_tire_eval(&TER_TIRE_PARAMS, &TER_TIRE_PARAMS_ADAPT,
                      0.05, 0.08, 850.0, -0.02, 83000.0, 58.0, 52.0, 18.0, 88.0, 1.0, &out);
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < n_iters; ++i) {
        ter_real_t kap = TER_C(0.02) + TER_C(0.0001) * (ter_real_t)(i & 255);
        ter_real_t alp = TER_C(-0.10) + TER_C(0.0008) * (ter_real_t)(i & 255);
        ter_real_t fz  = TER_C(400.0) + TER_C(3.0) * (ter_real_t)(i & 255);
        ter_tire_eval(&TER_TIRE_PARAMS, &TER_TIRE_PARAMS_ADAPT,
                      kap, alp, fz, TER_C(-0.02), TER_C(83000.0), TER_C(56.0), TER_C(52.0),
                      TER_C(18.0), TER_C(88.0), TER_C(1.0), &out);
        sink += out.fx + out.fy + out.mz;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed_s = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    double us_per_call = (elapsed_s * 1e6) / (double)n_iters;
    double evals_per_sec = (double)n_iters / elapsed_s;

    printf("{\n");
    printf("  \"n_iters\": %d,\n", n_iters);
    printf("  \"elapsed_s\": %.6f,\n", elapsed_s);
    printf("  \"us_per_wheel\": %.6f,\n", us_per_call);
    printf("  \"evals_per_sec\": %.1f,\n", evals_per_sec);
    printf("  \"checksum\": %.6f,\n", (double)sink);
    printf("  \"samples\": [\n");
    for (int c = 0; c < 4; ++c) {
        ter_tire_eval(&TER_TIRE_PARAMS, &TER_TIRE_PARAMS_ADAPT,
                      cases[c][0], cases[c][1], cases[c][2], cases[c][3], cases[c][4],
                      cases[c][5], cases[c][6], cases[c][7], cases[c][8], cases[c][9], &out);
        printf("    {\"fx\": %.8f, \"fy\": %.8f, \"mz\": %.8f}%s\n",
               (double)out.fx, (double)out.fy, (double)out.mz, (c < 3) ? "," : "");
    }
    printf("  ]\n}\n");
    return 0;
}

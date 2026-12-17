/*
 * ter_universal_tire.h
 * Zero-heap C99 Universal Hybrid Tire Model (Layers 1-4):
 *   - Layer 1: Buckingham-Pi dimensionless normalization + Pacejka MF 6.2
 *   - Layer 2: Identifiable 2-state flash/bulk thermodynamics + ideal-gas P_hot
 *   - Layer 3: Transient carcass relaxation + centrifugal/deflected footprint geometry
 *   - Layer 4: 6->64->64->3 Tanh PINN residual + 6-scalar track adaptation head
 *
 * Configurable precision: define TER_TIRE_USE_FLOAT32 before including to use float.
 * Pure C99, zero dynamic memory allocation (no malloc/free).
 */

#ifndef TER_UNIVERSAL_TIRE_H
#define TER_UNIVERSAL_TIRE_H

#ifdef __cplusplus
extern "C" {
#endif

#ifdef TER_TIRE_USE_FLOAT32
typedef float ter_real_t;
#define TER_C(x) ((ter_real_t)(x##f))
#else
typedef double ter_real_t;
#define TER_C(x) ((ter_real_t)(x))
#endif

#define TER_PINN_IN_DIM  6
#define TER_PINN_H1_DIM  64
#define TER_PINN_H2_DIM  64
#define TER_PINN_OUT_DIM 3

typedef struct {
    ter_real_t lambda_mux;
    ter_real_t lambda_muy;
    ter_real_t lambda_kx;
    ter_real_t lambda_ky;
    ter_real_t lambda_mz;
    ter_real_t lambda_therm;
} TerTrackAdaptation;

typedef struct {
    ter_real_t kappa_t;
    ter_real_t alpha_t;
    ter_real_t t_s_c;
    ter_real_t t_b_c;
    ter_real_t p_hot_pa;
} TerTireState;

typedef struct {
    ter_real_t fx;
    ter_real_t fy;
    ter_real_t mz;
    ter_real_t mx;
    ter_real_t my;
    ter_real_t mu_x;
    ter_real_t mu_y;
    ter_real_t mu_therm;
    ter_real_t p_hot_pa;
    ter_real_t r_e;
    ter_real_t r_l;
} TerTireOutput;

typedef struct {
    /* Nominal scaling */
    ter_real_t fz0;
    ter_real_t p0_pa;
    ter_real_t r0_m;
    ter_real_t v0_ms;
    ter_real_t fz_min_gate_n;
    ter_real_t dfz_max;

    /* MF 6.2 Lateral */
    ter_real_t pcy1, pdy1, pdy2, pdy3;
    ter_real_t pey1, pey2, pey3, pey4, pey5;
    ter_real_t pky1, pky2, pky3;
    ter_real_t phy1, phy2, phy3;
    ter_real_t pvy1, pvy2, pvy3, pvy4;
    ter_real_t ppy1, ppy2, ppy3, ppy4;

    /* MF 6.2 Longitudinal */
    ter_real_t pcx1, pdx1, pdx2, pdx3;
    ter_real_t pex1, pex2, pex3, pex4;
    ter_real_t pkx1, pkx2, pkx3;
    ter_real_t phx1, phx2, pvx1, pvx2;
    ter_real_t ppx1, ppx2, ppx3, ppx4;

    /* Combined slip */
    ter_real_t rbx1, rbx2, rbx3, rcx1, rex1, rex2, rhx1;
    ter_real_t rby1, rby2, rby3, rby4, rcy1, rey1, rey2, rhy1, rhy2;
    ter_real_t rvy1, rvy2, rvy3, rvy4, rvy5, rvy6;

    /* Moments Mz, Mx, My */
    ter_real_t qdz1, qdz2, qdz3, qdz4, qdz6, qdz7, qdz8, qdz9;
    ter_real_t qbz1, qbz2, qbz3, qbz4, qbz5, qbz9, qbz10, qcz1;
    ter_real_t qez1, qez2, qez3, qez4, qez5;
    ter_real_t qhz1, qhz2, qhz3, qhz4, ppz1, ppz2;
    ter_real_t ssz1, ssz2, ssz3, ssz4;
    ter_real_t qsx1, qsx2, qsx3, ppmx1;
    ter_real_t qsy1, qsy2, qsy3, qsy4;

    /* Thermodynamics (Layer 2) */
    ter_real_t t_opt_c, t_spread_c, mu_cold_floor, mu_overheat_floor;
    ter_real_t c_s, c_b, eta_s, h_sb, h_road_base, h_air_base, h_air_vel;
    ter_real_t k_hyst, k_brake_rim, h_b_amb;
    ter_real_t p_cold_pa, t_cold_c, t_amb_c, t_road_c;
    ter_real_t k_stiff_temp, k_stiff_press;

    /* Transient & Footprint (Layer 3) */
    ter_real_t sigma_kappa0, sigma_alpha0, sigma_load_exp, sigma_press_exp;
    ter_real_t v_low_ms, q_v1, k_z0, k_zp, b_re, d_re, f_re;

    /* 2x64 PINN Residual (Layer 4) */
    int pinn_enabled;
    ter_real_t clip_fx_mu, clip_fy_mu, clip_mz_norm, slip_gate_scale, gamma_scale_rad;
    ter_real_t x_mean[TER_PINN_IN_DIM];
    ter_real_t x_std[TER_PINN_IN_DIM];
    ter_real_t w1[TER_PINN_H1_DIM][TER_PINN_IN_DIM];
    ter_real_t b1[TER_PINN_H1_DIM];
    ter_real_t w2[TER_PINN_H2_DIM][TER_PINN_H1_DIM];
    ter_real_t b2[TER_PINN_H2_DIM];
    ter_real_t w3[TER_PINN_OUT_DIM][TER_PINN_H2_DIM];
    ter_real_t b3[TER_PINN_OUT_DIM];
} TerUniversalTireParams;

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
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* TER_UNIVERSAL_TIRE_H */

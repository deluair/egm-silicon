/*
 * Optimization-matched 2x4 Blocked NEON-Intrinsics C baseline for Carroll (2006) EGM,
 * Young (2010) Non-Stochastic Lottery Wealth Distribution, and Aiyagari (1994) GE.
 *
 * Implements the EXACT SAME microarchitectural kernels as `dist/egm_arm64` in C using
 * <arm_neon.h> intrinsics:
 *   1. 2-row x 4-vector register-blocked D_new = P^T @ M fused with NaN-propagating sup-norm
 *   2. 4-vector register-blocked Euler expectation B = beta*R * P @ u'
 *   3. Branch-free 2-element NEON lottery scatter with exact 8-byte forwarding updates
 *   4. Branchless 2-wide NEON FP64 pow_2d (Cody-Waite log_2d + degree-13 exp_2d, zero libm in hot loops)
 *   5. Identical input validation, NaN/Inf/bracket/convergence guards, and budget reconciliation
 *
 * Compile: clang -O3 -mcpu=native baselines/c/egm_c_simd.c -lm -o baselines/c/egm_c_simd
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_EGMSIL01 UINT64_C(0x31304C49534D4745)

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

/* Exact match to dist/egm_arm64 `_pow_2d` (Cody-Waite ln2 split, degree-19 log, degree-13 exp) */
static inline float64x2_t neon_pow_2d(float64x2_t x, float64x2_t p) {
    const uint64x2_t u1023 = vdupq_n_u64(1023ULL);
    const uint64x2_t mant_mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const uint64x2_t one_bits = vdupq_n_u64(0x3FF0000000000000ULL);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_half = vdupq_n_f64(0.5);
    const float64x2_t v_sqrt2 = vdupq_n_f64(1.4142135623730950488016887242097);
    const float64x2_t v_ln2_hi = vdupq_n_f64(0x1.62e42fee00000p-1);
    const float64x2_t v_ln2_lo = vdupq_n_f64(6.93147180559945309417232121458176568e-1 - 0x1.62e42fee00000p-1);
    const float64x2_t v_inv_ln2 = vdupq_n_f64(1.44269504088896340735992468100189214);
    const float64x2_t v_clo = vdupq_n_f64(-700.0);
    const float64x2_t v_chi = vdupq_n_f64(700.0);

    uint64x2_t bits = vreinterpretq_u64_f64(x);
    int64x2_t ei = vreinterpretq_s64_u64(vsubq_u64(vshrq_n_u64(bits, 52), u1023));
    float64x2_t e = vcvtq_f64_s64(ei);

    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(bits, mant_mask), one_bits));
    uint64x2_t mask = vcgeq_f64(m, v_sqrt2);
    m = vbslq_f64(mask, vmulq_f64(m, v_half), m);
    e = vbslq_f64(mask, vaddq_f64(e, v_one), e);

    float64x2_t t = vdivq_f64(vsubq_f64(m, v_one), vaddq_f64(m, v_one));
    float64x2_t s = vmulq_f64(t, t);

    float64x2_t acc = vdupq_n_f64(1.0 / 19.0);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), acc, s);
    acc = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), acc, s);
    acc = vfmaq_f64(v_one, acc, s);

    float64x2_t lnx = vmulq_f64(vaddq_f64(t, t), acc);
    lnx = vfmaq_f64(lnx, e, v_ln2_lo);
    lnx = vfmaq_f64(lnx, e, v_ln2_hi);

    float64x2_t y = vmulq_f64(lnx, p);
    y = vmaxq_f64(y, v_clo);
    y = vminq_f64(y, v_chi);

    int64x2_t ki = vcvtnq_s64_f64(vmulq_f64(y, v_inv_ln2));
    float64x2_t kf = vcvtq_f64_s64(ki);
    float64x2_t r = vfmsq_f64(y, kf, v_ln2_hi);
    r = vfmsq_f64(r, kf, v_ln2_lo);

    float64x2_t ex = vdupq_n_f64(1.0 / 6227020800.0);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), ex, r);
    ex = vfmaq_f64(vdupq_n_f64(1.0 / 2.0), ex, r);
    ex = vfmaq_f64(v_one, ex, r);
    ex = vfmaq_f64(v_one, ex, r);

    int64x2_t scaled = vaddq_s64(vreinterpretq_s64_f64(ex), vshlq_n_s64(ki, 52));
    return vreinterpretq_f64_s64(scaled);
}

static inline double neon_pow_f64(double x, double p) {
    return vgetq_lane_f64(neon_pow_2d(vdupq_n_f64(x), vdupq_n_f64(p)), 0);
}

typedef struct {
    uint64_t econ_idx;
    double gamma;
    double a_min;
    double r_star;
    double w_star;
    double K_star;
    double A_star;
    double excess;
    double Y_star;
    double C_star;
    double gini;
    double top10;
    double top1;
    double constr;
    double mass_amin;
    double mean_mpc;
    uint64_t ge_iters;
    uint64_t egm_iters;
    uint64_t dist_iters;
    uint64_t inter_nonconv;
} EconResult;

typedef struct {
    size_t n_a;
    size_t n_z;
    uint64_t max_egm;
    uint64_t max_dist;
    uint64_t max_ge;
    double tol_egm;
    double tol_dist;
    double tol_ge;
    const double *z_grid;
    const double *pi_stat;
    const double *P;
    double *PT;

    double *c;
    double *c_new;
    double *up;
    double *c_endo;
    double *a_endo;
    double *ap;
    double *D;
    double *D_new;
    double *M;
    uint32_t *lot_idx;
    double *lot_whi;
    double *marg;
    double *mpc;

    double beta;
    double gamma;
    double alpha;
    double delta;
    double a_min;
    double a_max;
    double r_lo;
    double r_hi;
    double L_agg;
    const double *a_grid;
    int gamma_mode;
    double neg_gamma;
    double neg_inv_gamma;
    double inv_one_minus_alpha;

    double cur_r;
    double cur_w;
    double cur_K;
    double cur_A;
    double cur_excess;
    uint64_t ge_evals;
    uint64_t egm_iters_total;
    uint64_t dist_iters_total;
    int egm_conv;
    int dist_conv;
    int ge_conv;
    uint64_t inter_nonconv;
} SolverCtx;

static void *xaligned_alloc(size_t nbytes) {
    void *p = NULL;
    size_t sz = (nbytes < 64) ? 64 : ((nbytes + 63) & ~(size_t)63);
    if (posix_memalign(&p, 64, sz) != 0 || !p) {
        fprintf(stderr, "Out of memory allocating %zu bytes\n", sz);
        exit(3);
    }
    return p;
}

static uint64_t solve_egm(SolverCtx *ctx) {
    const size_t n_a = ctx->n_a;
    const size_t n_z = ctx->n_z;
    const size_t N = n_a * n_z;
    const double r = ctx->cur_r;
    const double w = ctx->cur_w;
    const double R = 1.0 + r;
    const double inv_R = 1.0 / R;
    const double beta_R = ctx->beta * R;
    const double a_min = ctx->a_min;
    const double a_max = ctx->a_max;
    const double *restrict a_grid = ctx->a_grid;
    const double *restrict z_grid = ctx->z_grid;
    const double *restrict P = ctx->P;
    const int gmode = ctx->gamma_mode;
    const float64x2_t v_ng = vdupq_n_f64(ctx->neg_gamma);
    const float64x2_t v_nig = vdupq_n_f64(ctx->neg_inv_gamma);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_r = vdupq_n_f64(r);
    const float64x2_t v_R = vdupq_n_f64(R);
    const float64x2_t v_invR = vdupq_n_f64(inv_R);
    const float64x2_t v_amin = vdupq_n_f64(a_min);
    const float64x2_t v_amax = vdupq_n_f64(a_max);
    const float64x2_t v_005 = vdupq_n_f64(0.05);

    double *restrict c = ctx->c;
    double *restrict c_new = ctx->c_new;
    double *restrict up = ctx->up;
    double *restrict c_endo = ctx->c_endo;
    double *restrict a_endo = ctx->a_endo;

    for (size_t j = 0; j < n_z; ++j) {
        const float64x2_t v_wz = vdupq_n_f64(w * z_grid[j]);
        const float64x2_t v_fl = vmulq_f64(v_wz, v_005);
        double *restrict cj = c + j * n_a;
        for (size_t i = 0; i < n_a; i += 2) {
            float64x2_t va = vld1q_f64(a_grid + i);
            float64x2_t vv = vfmaq_f64(v_wz, vsubq_f64(va, v_amin), v_r);
            vst1q_f64(cj + i, vmaxq_f64(vv, v_fl));
        }
    }

    uint64_t iters = 0;
    int converged = 0;
    for (uint64_t it = 1; it <= ctx->max_egm; ++it) {
        iters = it;

        /* Step A: Marginal utility (128-bit NEON 2D) */
        if (gmode == 2) {
            for (size_t k = 0; k < N; k += 2) {
                float64x2_t vc = vld1q_f64(c + k);
                vst1q_f64(up + k, vdivq_f64(v_one, vmulq_f64(vc, vc)));
            }
        } else if (gmode == 1) {
            for (size_t k = 0; k < N; k += 2) {
                vst1q_f64(up + k, vdivq_f64(v_one, vld1q_f64(c + k)));
            }
        } else {
            for (size_t k = 0; k < N; k += 2) {
                vst1q_f64(up + k, neon_pow_2d(vld1q_f64(c + k), v_ng));
            }
        }

        /* Step B & C: 4-vector register-blocked Euler expectation, inverse u', interp */
        for (size_t j = 0; j < n_z; ++j) {
            const double *restrict Pj = P + j * n_z;
            size_t i = 0;
            for (; i + 8 <= n_a; i += 8) {
                const float64x2_t w0 = vdupq_n_f64(beta_R * Pj[0]);
                const double *restrict u0 = up + i;
                float64x2_t b0 = vmulq_f64(vld1q_f64(u0 + 0), w0);
                float64x2_t b1 = vmulq_f64(vld1q_f64(u0 + 2), w0);
                float64x2_t b2 = vmulq_f64(vld1q_f64(u0 + 4), w0);
                float64x2_t b3 = vmulq_f64(vld1q_f64(u0 + 6), w0);
                for (size_t jp = 1; jp < n_z; ++jp) {
                    const float64x2_t wjp = vdupq_n_f64(beta_R * Pj[jp]);
                    const double *restrict ujp = up + jp * n_a + i;
                    b0 = vfmaq_f64(b0, vld1q_f64(ujp + 0), wjp);
                    b1 = vfmaq_f64(b1, vld1q_f64(ujp + 2), wjp);
                    b2 = vfmaq_f64(b2, vld1q_f64(ujp + 4), wjp);
                    b3 = vfmaq_f64(b3, vld1q_f64(ujp + 6), wjp);
                }
                vst1q_f64(c_endo + i + 0, b0);
                vst1q_f64(c_endo + i + 2, b1);
                vst1q_f64(c_endo + i + 4, b2);
                vst1q_f64(c_endo + i + 6, b3);
            }
            for (; i < n_a; i += 2) {
                const float64x2_t w0 = vdupq_n_f64(beta_R * Pj[0]);
                float64x2_t b0 = vmulq_f64(vld1q_f64(up + i), w0);
                for (size_t jp = 1; jp < n_z; ++jp) {
                    const float64x2_t wjp = vdupq_n_f64(beta_R * Pj[jp]);
                    b0 = vfmaq_f64(b0, vld1q_f64(up + jp * n_a + i), wjp);
                }
                vst1q_f64(c_endo + i, b0);
            }

            const double wz = w * z_grid[j];
            const float64x2_t v_wz = vdupq_n_f64(wz);
            if (gmode == 2) {
                for (size_t k = 0; k < n_a; k += 2) {
                    float64x2_t ce = vdivq_f64(v_one, vsqrtq_f64(vld1q_f64(c_endo + k)));
                    vst1q_f64(c_endo + k, ce);
                    float64x2_t ae = vmulq_f64(vsubq_f64(vaddq_f64(ce, vld1q_f64(a_grid + k)), v_wz), v_invR);
                    vst1q_f64(a_endo + k, ae);
                }
            } else if (gmode == 1) {
                for (size_t k = 0; k < n_a; k += 2) {
                    float64x2_t ce = vdivq_f64(v_one, vld1q_f64(c_endo + k));
                    vst1q_f64(c_endo + k, ce);
                    float64x2_t ae = vmulq_f64(vsubq_f64(vaddq_f64(ce, vld1q_f64(a_grid + k)), v_wz), v_invR);
                    vst1q_f64(a_endo + k, ae);
                }
            } else {
                for (size_t k = 0; k < n_a; k += 2) {
                    float64x2_t ce = neon_pow_2d(vld1q_f64(c_endo + k), v_nig);
                    vst1q_f64(c_endo + k, ce);
                    float64x2_t ae = vmulq_f64(vsubq_f64(vaddq_f64(ce, vld1q_f64(a_grid + k)), v_wz), v_invR);
                    vst1q_f64(a_endo + k, ae);
                }
            }

            double *restrict cnj = c_new + j * n_a;
            const double ae0 = a_endo[0];
            const double wz_minus_amin = wz - a_min;
            size_t p = 0;
            for (size_t m = 0; m < n_a; ++m) {
                const double am = a_grid[m];
                if (am <= ae0) {
                    cnj[m] = R * am + wz_minus_amin;
                } else {
                    while (p < n_a - 2 && a_endo[p + 1] < am) {
                        ++p;
                    }
                    const double a0 = a_endo[p];
                    const double a1 = a_endo[p + 1];
                    const double c0 = c_endo[p];
                    const double c1 = c_endo[p + 1];
                    const double t = (am - a0) / (a1 - a0);
                    cnj[m] = c0 + t * (c1 - c0);
                }
            }
        }

        /* Step D: NaN-propagating NEON sup-norm + O(1) swap */
        float64x2_t vmax = vdupq_n_f64(0.0);
        for (size_t k = 0; k < N; k += 2) {
            float64x2_t d = vabsq_f64(vsubq_f64(vld1q_f64(c_new + k), vld1q_f64(c + k)));
            vmax = vmaxq_f64(vmax, d);
        }
        double diff = vpmaxqd_f64(vmax);
        if (!isfinite(diff)) {
            fprintf(stderr, "Non-finite EGM residual detected\n");
            exit(6);
        }
        double *tmp = c;
        c = c_new;
        c_new = tmp;
        ctx->c = c;
        ctx->c_new = c_new;
        if (diff < ctx->tol_egm) {
            converged = 1;
            break;
        }
    }

    ctx->egm_conv = converged;
    if (!converged) {
        ctx->inter_nonconv += 1;
    }

    /* Step E: Clipped savings + exact household budget reconciliation (NEON 2D) */
    double *restrict ap = ctx->ap;
    for (size_t j = 0; j < n_z; ++j) {
        const float64x2_t v_wz = vdupq_n_f64(w * z_grid[j]);
        double *restrict cj = c + j * n_a;
        double *restrict apj = ap + j * n_a;
        for (size_t i = 0; i < n_a; i += 2) {
            float64x2_t cash = vfmaq_f64(v_wz, vld1q_f64(a_grid + i), v_R);
            float64x2_t v = vsubq_f64(cash, vld1q_f64(cj + i));
            v = vmaxq_f64(v, v_amin);
            v = vminq_f64(v, v_amax);
            vst1q_f64(cj + i, vsubq_f64(cash, v));
            vst1q_f64(apj + i, v);
        }
    }
    return iters;
}

static uint64_t solve_young_dist(SolverCtx *ctx) {
    const size_t n_a = ctx->n_a;
    const size_t n_z = ctx->n_z;
    const size_t N = n_a * n_z;
    const double *restrict a_grid = ctx->a_grid;
    const double *restrict ap = ctx->ap;
    const double *restrict PT = ctx->PT;
    uint32_t *restrict lot_idx = ctx->lot_idx;
    double *restrict lot_whi = ctx->lot_whi;

    /* Step 1: Precompute lottery bracket idx and weights */
    for (size_t j = 0; j < n_z; ++j) {
        const double *restrict apj = ap + j * n_a;
        uint32_t *restrict idxj = lot_idx + j * n_a;
        double *restrict whij = lot_whi + j * n_a;
        size_t p = 0;
        for (size_t i = 0; i < n_a; ++i) {
            const double v = apj[i];
            while (p < n_a - 2 && a_grid[p + 1] <= v) ++p;
            while (p > 0 && a_grid[p] > v) --p;
            double wh = (v - a_grid[p]) / (a_grid[p + 1] - a_grid[p]);
            if (wh < 0.0) wh = 0.0;
            if (wh > 1.0) wh = 1.0;
            idxj[i] = (uint32_t)p;
            whij[i] = wh;
        }
    }

    /* Step 2: Initialize D[j, i] = pi_stat[j] / n_a */
    double *restrict D = ctx->D;
    double *restrict D_new = ctx->D_new;
    double *restrict M = ctx->M;
    const double inv_na = 1.0 / (double)n_a;
    for (size_t j = 0; j < n_z; ++j) {
        const float64x2_t v_init = vdupq_n_f64(ctx->pi_stat[j] * inv_na);
        double *restrict Dj = D + j * n_a;
        for (size_t i = 0; i < n_a; i += 2) vst1q_f64(Dj + i, v_init);
    }

    /* Step 3: Stationary distribution iteration (matched 2x4 blocked + fused sup-norm) */
    uint64_t iters = 0;
    int converged = 0;
    for (uint64_t it = 1; it <= ctx->max_dist; ++it) {
        iters = it;
        memset(M, 0, N * sizeof(double));

        /* Branch-free 2-element NEON lottery scatter with exact 8-byte forwarding updates */
        for (size_t j = 0; j < n_z; ++j) {
            const double *restrict Dj = D + j * n_a;
            double *restrict Mj = M + j * n_a;
            const uint32_t *restrict idxj = lot_idx + j * n_a;
            const double *restrict whij = lot_whi + j * n_a;
            for (size_t i = 0; i < n_a; i += 2) {
                float64x2_t vd = vld1q_f64(Dj + i);
                float64x2_t vw = vld1q_f64(whij + i);
                float64x2_t vmhi = vmulq_f64(vd, vw);
                float64x2_t vmlo = vsubq_f64(vd, vmhi);
                const uint32_t l0 = idxj[i];
                const uint32_t l1 = idxj[i + 1];
                Mj[l0] += vgetq_lane_f64(vmlo, 0);
                Mj[l0 + 1] += vgetq_lane_f64(vmhi, 0);
                Mj[l1] += vgetq_lane_f64(vmlo, 1);
                Mj[l1 + 1] += vgetq_lane_f64(vmhi, 1);
            }
        }

        /* 2-row x 4-vector register-blocked P^T @ M fused with NaN-propagating sup-norm */
        float64x2_t maxA = vdupq_n_f64(0.0);
        float64x2_t maxB = vdupq_n_f64(0.0);
        size_t jp = 0;
        for (; jp + 1 < n_z; jp += 2) {
            const double *restrict pt0 = PT + jp * n_z;
            const double *restrict pt1 = PT + (jp + 1) * n_z;
            double *restrict dn0 = D_new + jp * n_a;
            double *restrict dn1 = D_new + (jp + 1) * n_a;
            const double *restrict d0p = D + jp * n_a;
            const double *restrict d1p = D + (jp + 1) * n_a;

            size_t i = 0;
            for (; i + 8 <= n_a; i += 8) {
                const float64x2_t w0 = vdupq_n_f64(pt0[0]);
                const float64x2_t w1 = vdupq_n_f64(pt1[0]);
                const double *restrict m0 = M + i;
                float64x2_t mv0 = vld1q_f64(m0 + 0);
                float64x2_t mv1 = vld1q_f64(m0 + 2);
                float64x2_t mv2 = vld1q_f64(m0 + 4);
                float64x2_t mv3 = vld1q_f64(m0 + 6);
                float64x2_t a0 = vmulq_f64(mv0, w0), a1 = vmulq_f64(mv1, w0);
                float64x2_t a2 = vmulq_f64(mv2, w0), a3 = vmulq_f64(mv3, w0);
                float64x2_t b0 = vmulq_f64(mv0, w1), b1 = vmulq_f64(mv1, w1);
                float64x2_t b2 = vmulq_f64(mv2, w1), b3 = vmulq_f64(mv3, w1);

                for (size_t j = 1; j < n_z; ++j) {
                    const float64x2_t pw0 = vdupq_n_f64(pt0[j]);
                    const float64x2_t pw1 = vdupq_n_f64(pt1[j]);
                    const double *restrict mj = M + j * n_a + i;
                    mv0 = vld1q_f64(mj + 0);
                    mv1 = vld1q_f64(mj + 2);
                    mv2 = vld1q_f64(mj + 4);
                    mv3 = vld1q_f64(mj + 6);
                    a0 = vfmaq_f64(a0, mv0, pw0);
                    a1 = vfmaq_f64(a1, mv1, pw0);
                    a2 = vfmaq_f64(a2, mv2, pw0);
                    a3 = vfmaq_f64(a3, mv3, pw0);
                    b0 = vfmaq_f64(b0, mv0, pw1);
                    b1 = vfmaq_f64(b1, mv1, pw1);
                    b2 = vfmaq_f64(b2, mv2, pw1);
                    b3 = vfmaq_f64(b3, mv3, pw1);
                }

                vst1q_f64(dn0 + i + 0, a0);
                vst1q_f64(dn0 + i + 2, a1);
                vst1q_f64(dn0 + i + 4, a2);
                vst1q_f64(dn0 + i + 6, a3);
                vst1q_f64(dn1 + i + 0, b0);
                vst1q_f64(dn1 + i + 2, b1);
                vst1q_f64(dn1 + i + 4, b2);
                vst1q_f64(dn1 + i + 6, b3);

                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(a0, vld1q_f64(d0p + i + 0))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(a1, vld1q_f64(d0p + i + 2))));
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(a2, vld1q_f64(d0p + i + 4))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(a3, vld1q_f64(d0p + i + 6))));
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(b0, vld1q_f64(d1p + i + 0))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(b1, vld1q_f64(d1p + i + 2))));
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(b2, vld1q_f64(d1p + i + 4))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(b3, vld1q_f64(d1p + i + 6))));
            }
            for (; i < n_a; i += 2) {
                float64x2_t mv = vld1q_f64(M + i);
                float64x2_t a0 = vmulq_f64(mv, vdupq_n_f64(pt0[0]));
                float64x2_t b0 = vmulq_f64(mv, vdupq_n_f64(pt1[0]));
                for (size_t j = 1; j < n_z; ++j) {
                    mv = vld1q_f64(M + j * n_a + i);
                    a0 = vfmaq_f64(a0, mv, vdupq_n_f64(pt0[j]));
                    b0 = vfmaq_f64(b0, mv, vdupq_n_f64(pt1[j]));
                }
                vst1q_f64(dn0 + i, a0);
                vst1q_f64(dn1 + i, b0);
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(a0, vld1q_f64(d0p + i))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(b0, vld1q_f64(d1p + i))));
            }
        }
        if (jp < n_z) {
            const double *restrict pt0 = PT + jp * n_z;
            double *restrict dn0 = D_new + jp * n_a;
            const double *restrict d0p = D + jp * n_a;
            size_t i = 0;
            for (; i + 8 <= n_a; i += 8) {
                const float64x2_t w0 = vdupq_n_f64(pt0[0]);
                const double *restrict m0 = M + i;
                float64x2_t a0 = vmulq_f64(vld1q_f64(m0 + 0), w0);
                float64x2_t a1 = vmulq_f64(vld1q_f64(m0 + 2), w0);
                float64x2_t a2 = vmulq_f64(vld1q_f64(m0 + 4), w0);
                float64x2_t a3 = vmulq_f64(vld1q_f64(m0 + 6), w0);
                for (size_t j = 1; j < n_z; ++j) {
                    const float64x2_t pw0 = vdupq_n_f64(pt0[j]);
                    const double *restrict mj = M + j * n_a + i;
                    a0 = vfmaq_f64(a0, vld1q_f64(mj + 0), pw0);
                    a1 = vfmaq_f64(a1, vld1q_f64(mj + 2), pw0);
                    a2 = vfmaq_f64(a2, vld1q_f64(mj + 4), pw0);
                    a3 = vfmaq_f64(a3, vld1q_f64(mj + 6), pw0);
                }
                vst1q_f64(dn0 + i + 0, a0);
                vst1q_f64(dn0 + i + 2, a1);
                vst1q_f64(dn0 + i + 4, a2);
                vst1q_f64(dn0 + i + 6, a3);
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(a0, vld1q_f64(d0p + i + 0))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(a1, vld1q_f64(d0p + i + 2))));
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(a2, vld1q_f64(d0p + i + 4))));
                maxB = vmaxq_f64(maxB, vabsq_f64(vsubq_f64(a3, vld1q_f64(d0p + i + 6))));
            }
            for (; i < n_a; i += 2) {
                float64x2_t a0 = vmulq_f64(vld1q_f64(M + i), vdupq_n_f64(pt0[0]));
                for (size_t j = 1; j < n_z; ++j) {
                    a0 = vfmaq_f64(a0, vld1q_f64(M + j * n_a + i), vdupq_n_f64(pt0[j]));
                }
                vst1q_f64(dn0 + i, a0);
                maxA = vmaxq_f64(maxA, vabsq_f64(vsubq_f64(a0, vld1q_f64(d0p + i))));
            }
        }

        double diff = vpmaxqd_f64(vmaxq_f64(maxA, maxB));
        if (!isfinite(diff)) {
            fprintf(stderr, "Non-finite Young distribution residual detected\n");
            exit(6);
        }
        double *tmp = D;
        D = D_new;
        D_new = tmp;
        ctx->D = D;
        ctx->D_new = D_new;
        if (diff < ctx->tol_dist) {
            converged = 1;
            break;
        }
    }

    ctx->dist_conv = converged;
    if (!converged) {
        ctx->inter_nonconv += 1;
    }

    float64x2_t vsum = vdupq_n_f64(0.0);
    for (size_t k = 0; k < N; k += 2) vsum = vaddq_f64(vsum, vld1q_f64(D + k));
    double sumD = vaddvq_f64(vsum);
    if (!isfinite(sumD) || sumD <= 0.0) {
        fprintf(stderr, "Invalid distribution total mass\n");
        exit(6);
    }
    const float64x2_t v_inv = vdupq_n_f64(1.0 / sumD);
    for (size_t k = 0; k < N; k += 2) vst1q_f64(D + k, vmulq_f64(vld1q_f64(D + k), v_inv));

    return iters;
}

static double eval_excess(SolverCtx *ctx, double r) {
    ctx->cur_r = r;
    const double K_over_L = neon_pow_f64(ctx->alpha / (r + ctx->delta), ctx->inv_one_minus_alpha);
    const double K = ctx->L_agg * K_over_L;
    const double w = (1.0 - ctx->alpha) * neon_pow_f64(K_over_L, ctx->alpha);
    ctx->cur_K = K;
    ctx->cur_w = w;

    ctx->egm_iters_total += solve_egm(ctx);
    ctx->dist_iters_total += solve_young_dist(ctx);
    ctx->ge_evals += 1;

    float64x2_t vacc = vdupq_n_f64(0.0);
    for (size_t j = 0; j < ctx->n_z; ++j) {
        const double *restrict Dj = ctx->D + j * ctx->n_a;
        const double *restrict ag = ctx->a_grid;
        for (size_t i = 0; i < ctx->n_a; i += 2) {
            vacc = vfmaq_f64(vacc, vld1q_f64(Dj + i), vld1q_f64(ag + i));
        }
    }
    const double A = vaddvq_f64(vacc);
    const double ex = A - K;
    if (!isfinite(ex)) {
        fprintf(stderr, "Non-finite excess supply detected\n");
        exit(6);
    }
    ctx->cur_A = A;
    ctx->cur_excess = ex;
    return ex;
}

static void brent_ge(SolverCtx *ctx) {
    ctx->ge_conv = 0;
    double a = ctx->r_lo;
    double b = ctx->r_hi;
    double fa = eval_excess(ctx, a);
    if (fa == 0.0) {
        ctx->ge_conv = 1;
        b = a;
        goto finalize;
    }
    double fb = eval_excess(ctx, b);
    if (fb == 0.0) {
        ctx->ge_conv = 1;
        goto finalize;
    }
    if ((fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0)) {
        fprintf(stderr, "Invalid Brent bracket: f(r_lo)=%.6e and f(r_hi)=%.6e have same sign\n", fa, fb);
        exit(7);
    }

    double c = b, fc = fb;
    double d = b - a, e = d;
    const double eps = 2.220446049250313e-16;

    for (uint64_t iter = 0; iter < ctx->max_ge; ++iter) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if (fabs(fc) < fabs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const double tol1 = 2.0 * eps * fabs(b) + 0.5 * ctx->tol_ge;
        const double xm = 0.5 * (c - b);
        if (fabs(xm) <= tol1 || fb == 0.0) {
            ctx->ge_conv = 1;
            break;
        }

        if (fabs(e) >= tol1 && fabs(fa) > fabs(fb)) {
            const double s = fb / fa;
            double p, q;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                const double r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = fabs(p);
            const double min1 = 3.0 * xm * q - fabs(tol1 * q);
            const double min2 = fabs(e * q);
            if (2.0 * p < (min1 < min2 ? min1 : min2)) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if (fabs(d) > tol1) {
            b += d;
        } else {
            b += (xm >= 0.0 ? tol1 : -tol1);
        }
        fb = eval_excess(ctx, b);
    }

finalize:
    if (!ctx->ge_conv) {
        fprintf(stderr, "Brent root-finder did not converge within max_ge iterations\n");
        exit(8);
    }
    if (ctx->cur_r != b) {
        eval_excess(ctx, b);
    }
    if (!ctx->egm_conv || !ctx->dist_conv) {
        fprintf(stderr, "Final equilibrium did not converge (egm_conv=%d, dist_conv=%d)\n",
                ctx->egm_conv, ctx->dist_conv);
        exit(8);
    }
}

static void compute_stats(SolverCtx *ctx, uint64_t econ_idx, EconResult *res) {
    const size_t n_a = ctx->n_a;
    const size_t n_z = ctx->n_z;
    const size_t N = n_a * n_z;
    const double *restrict a_grid = ctx->a_grid;
    const double *restrict D = ctx->D;
    const double *restrict c = ctx->c;
    const double *restrict ap = ctx->ap;
    double *restrict marg = ctx->marg;
    double *restrict mpc = ctx->mpc;

    for (size_t i = 0; i < n_a; i += 2) vst1q_f64(marg + i, vld1q_f64(D + i));
    for (size_t j = 1; j < n_z; ++j) {
        const double *restrict Dj = D + j * n_a;
        for (size_t i = 0; i < n_a; i += 2) {
            vst1q_f64(marg + i, vaddq_f64(vld1q_f64(marg + i), vld1q_f64(Dj + i)));
        }
    }

    const double A = ctx->cur_A;
    double W_cum = 0.0, gini_sum = 0.0, F_cum = 0.0;
    double top10 = 0.0, top1 = 0.0;
    int found90 = 0, found99 = 0;
    for (size_t i = 0; i < n_a; ++i) {
        const double mi = marg[i];
        const double ai = a_grid[i];
        const double F_next = F_cum + mi;
        const double W_next = W_cum + mi * ai;
        gini_sum += mi * (W_cum + W_next);
        if (!found90 && F_next >= 0.90) {
            found90 = 1;
            const double Wp = W_cum + (0.90 - F_cum) * ai;
            top10 = 1.0 - Wp / A;
        }
        if (!found99 && F_next >= 0.99) {
            found99 = 1;
            const double Wp = W_cum + (0.99 - F_cum) * ai;
            top1 = 1.0 - Wp / A;
        }
        F_cum = F_next;
        W_cum = W_next;
    }

    const float64x2_t v_amin_tol = vdupq_n_f64(ctx->a_min + 1e-12);
    float64x2_t v_constr = vdupq_n_f64(0.0);
    float64x2_t v_C = vdupq_n_f64(0.0);
    for (size_t k = 0; k < N; k += 2) {
        float64x2_t vd = vld1q_f64(D + k);
        uint64x2_t mask = vcleq_f64(vld1q_f64(ap + k), v_amin_tol);
        v_constr = vaddq_f64(v_constr, vreinterpretq_f64_u64(vandq_u64(mask, vreinterpretq_u64_f64(vd))));
        v_C = vfmaq_f64(v_C, vd, vld1q_f64(c + k));
    }
    const double constr = vaddvq_f64(v_constr);
    const double C_star = vaddvq_f64(v_C);
    const double Y_star = neon_pow_f64(ctx->cur_K, ctx->alpha) * neon_pow_f64(ctx->L_agg, 1.0 - ctx->alpha);

    const double inv_R = 1.0 / (1.0 + ctx->cur_r);
    double mean_mpc = 0.0;
    for (size_t j = 0; j < n_z; ++j) {
        const double *restrict cj = c + j * n_a;
        const double *restrict Dj = D + j * n_a;
        double *restrict mpcj = mpc + j * n_a;
        for (size_t i = 0; i < n_a - 1; ++i) {
            const double val = ((cj[i + 1] - cj[i]) / (a_grid[i + 1] - a_grid[i])) * inv_R;
            mpcj[i] = val;
            mean_mpc += Dj[i] * val;
        }
        mpcj[n_a - 1] = mpcj[n_a - 2];
        mean_mpc += Dj[n_a - 1] * mpcj[n_a - 1];
    }

    res->econ_idx = econ_idx;
    res->gamma = ctx->gamma;
    res->a_min = ctx->a_min;
    res->r_star = ctx->cur_r;
    res->w_star = ctx->cur_w;
    res->K_star = ctx->cur_K;
    res->A_star = A;
    res->excess = ctx->cur_excess;
    res->Y_star = Y_star;
    res->C_star = C_star;
    res->gini = 1.0 - gini_sum / A;
    res->top10 = top10;
    res->top1 = top1;
    res->constr = constr;
    res->mass_amin = marg[0];
    res->mean_mpc = mean_mpc;
    res->ge_iters = ctx->ge_evals;
    res->egm_iters = ctx->egm_iters_total;
    res->dist_iters = ctx->dist_iters_total;
    res->inter_nonconv = ctx->inter_nonconv;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin> [output_policy.bin]\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 96) {
        close(fd);
        return 2;
    }
    const uint64_t file_size = (uint64_t)st.st_size;
    const uint8_t *raw = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (raw == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)raw;
    if (hdr[0] != MAGIC_EGMSIL01) {
        fprintf(stderr, "Bad magic\n");
        return 2;
    }
    const uint64_t n_econ = hdr[1];
    const uint64_t n_a_u64 = hdr[2];
    const uint64_t n_z_u64 = hdr[3];
    const uint64_t max_egm = hdr[4];
    const uint64_t max_dist = hdr[5];
    const uint64_t max_ge = hdr[6];

    if (n_econ < 1 || n_econ > 1000000 ||
        n_a_u64 < 4 || (n_a_u64 & 1) != 0 || n_a_u64 > 1000000 ||
        n_z_u64 < 2 || n_z_u64 > 65536 ||
        max_egm < 1 || max_dist < 1 || max_ge < 1) {
        fprintf(stderr, "Invalid header dimensions\n");
        return 2;
    }

    const double *tols = (const double *)(raw + 64);
    for (int k = 0; k < 3; ++k) {
        if (!isfinite(tols[k]) || tols[k] <= 0.0) return 2;
    }

    uint64_t nz2 = 0, markov_elems = 0, markov_bytes = 0, hdr_markov = 0;
    uint64_t per_econ = 0, econ_total = 0, expected = 0;
    if (__builtin_mul_overflow(n_z_u64, n_z_u64, &nz2) ||
        __builtin_add_overflow(nz2, 2 * n_z_u64, &markov_elems) ||
        __builtin_mul_overflow(markov_elems, (uint64_t)8, &markov_bytes) ||
        __builtin_add_overflow((uint64_t)96, markov_bytes, &hdr_markov) ||
        __builtin_mul_overflow(n_a_u64, (uint64_t)8, &per_econ) ||
        __builtin_add_overflow(per_econ, (uint64_t)96, &per_econ) ||
        __builtin_mul_overflow(n_econ, per_econ, &econ_total) ||
        __builtin_add_overflow(hdr_markov, econ_total, &expected) ||
        file_size != expected) {
        fprintf(stderr, "Input file size mismatch or overflow\n");
        return 2;
    }

    const size_t n_a = (size_t)n_a_u64;
    const size_t n_z = (size_t)n_z_u64;
    const size_t N = n_a * n_z;

    const double *z_grid = (const double *)(raw + 96);
    const double *pi_stat = z_grid + n_z;
    const double *P = pi_stat + n_z;
    const uint8_t *econ_base = (const uint8_t *)(P + n_z * n_z);

    for (size_t j = 0; j < n_z; ++j) {
        if (!isfinite(z_grid[j]) || z_grid[j] <= 0.0) return 2;
        if (!isfinite(pi_stat[j]) || pi_stat[j] < 0.0) return 2;
    }
    for (size_t k = 0; k < n_z * n_z; ++k) {
        if (!isfinite(P[k]) || P[k] < 0.0) return 2;
    }
    {
        const uint8_t *cur = econ_base;
        for (uint64_t e = 0; e < n_econ; ++e) {
            const double *ep = (const double *)cur;
            for (int k = 0; k < 9; ++k) {
                if (!isfinite(ep[k])) return 2;
            }
            if (!(ep[0] > 0.0 && ep[0] < 1.0)) return 2;
            if (!(ep[1] > 0.0)) return 2;
            if (!(ep[2] > 0.0 && ep[2] < 1.0)) return 2;
            if (!(ep[3] >= 0.0)) return 2;
            if (!(ep[5] > ep[4])) return 2;
            if (!(ep[7] > ep[6])) return 2;
            if (!isfinite(ep[6] + ep[3]) || !(ep[6] + ep[3] > 0.0)) return 2;
            if (!(ep[8] > 0.0)) return 2;
            const double *ag = (const double *)(cur + 96);
            if (!isfinite(ag[0]) || ag[0] != ep[4]) return 2;
            for (size_t i = 1; i < n_a; ++i) {
                if (!isfinite(ag[i]) || !(ag[i] > ag[i - 1])) return 2;
            }
            if (ag[n_a - 1] != ep[5]) return 2;
            cur += 96 + n_a * sizeof(double);
        }
    }

    SolverCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_a = n_a;
    ctx.n_z = n_z;
    ctx.max_egm = max_egm;
    ctx.max_dist = max_dist;
    ctx.max_ge = max_ge;
    ctx.tol_egm = tols[0];
    ctx.tol_dist = tols[1];
    ctx.tol_ge = tols[2];
    ctx.z_grid = z_grid;
    ctx.pi_stat = pi_stat;
    ctx.P = P;

    ctx.PT = (double *)xaligned_alloc(n_z * n_z * sizeof(double));
    ctx.c = (double *)xaligned_alloc(N * sizeof(double));
    ctx.c_new = (double *)xaligned_alloc(N * sizeof(double));
    ctx.up = (double *)xaligned_alloc(N * sizeof(double));
    ctx.c_endo = (double *)xaligned_alloc(n_a * sizeof(double));
    ctx.a_endo = (double *)xaligned_alloc(n_a * sizeof(double));
    ctx.ap = (double *)xaligned_alloc(N * sizeof(double));
    ctx.D = (double *)xaligned_alloc(N * sizeof(double));
    ctx.D_new = (double *)xaligned_alloc(N * sizeof(double));
    ctx.M = (double *)xaligned_alloc(N * sizeof(double));
    ctx.lot_idx = (uint32_t *)xaligned_alloc(N * sizeof(uint32_t));
    ctx.lot_whi = (double *)xaligned_alloc(N * sizeof(double));
    ctx.marg = (double *)xaligned_alloc(n_a * sizeof(double));
    ctx.mpc = (double *)xaligned_alloc(N * sizeof(double));

    double *snap_buf = (argc >= 3) ? (double *)xaligned_alloc(4 * N * sizeof(double)) : NULL;
    EconResult *results = (EconResult *)xaligned_alloc(n_econ * sizeof(EconResult));

    for (size_t j = 0; j < n_z; ++j) {
        for (size_t jp = 0; jp < n_z; ++jp) {
            ctx.PT[jp * n_z + j] = P[j * n_z + jp];
        }
    }

    const uint8_t *econ_cursor = econ_base;
    const uint64_t freq_hz = read_cntfrq();
    const uint64_t t_start = read_cntvct();

    for (uint64_t e = 0; e < n_econ; ++e) {
        const double *ep = (const double *)econ_cursor;
        ctx.beta = ep[0];
        ctx.gamma = ep[1];
        ctx.alpha = ep[2];
        ctx.delta = ep[3];
        ctx.a_min = ep[4];
        ctx.a_max = ep[5];
        ctx.r_lo = ep[6];
        ctx.r_hi = ep[7];
        ctx.L_agg = ep[8];
        ctx.a_grid = (const double *)(econ_cursor + 96);
        econ_cursor += 96 + n_a * sizeof(double);

        ctx.neg_gamma = -ctx.gamma;
        ctx.neg_inv_gamma = -1.0 / ctx.gamma;
        ctx.inv_one_minus_alpha = 1.0 / (1.0 - ctx.alpha);
        ctx.gamma_mode = (ctx.gamma == 2.0) ? 2 : ((ctx.gamma == 1.0) ? 1 : 0);
        ctx.ge_evals = 0;
        ctx.egm_iters_total = 0;
        ctx.dist_iters_total = 0;
        ctx.inter_nonconv = 0;

        brent_ge(&ctx);
        compute_stats(&ctx, e, &results[e]);

        if (e == 0 && snap_buf != NULL) {
            memcpy(snap_buf, ctx.c, N * sizeof(double));
            memcpy(snap_buf + N, ctx.ap, N * sizeof(double));
            memcpy(snap_buf + 2 * N, ctx.D, N * sizeof(double));
            memcpy(snap_buf + 3 * N, ctx.mpc, N * sizeof(double));
        }
    }

    const uint64_t t_end = read_cntvct();
    const uint64_t ticks = t_end - t_start;
    const double secs = (double)ticks / (double)freq_hz;
    const double compute_ms = secs * 1e3;
    const uint64_t compute_ns = (uint64_t)(secs * 1e9);

    if (argc >= 3 && snap_buf != NULL) {
        FILE *fp = fopen(argv[2], "wb");
        if (!fp) return 4;
        if (fwrite(snap_buf, sizeof(double), 4 * N, fp) != 4 * N) {
            fclose(fp);
            return 5;
        }
        fclose(fp);
    }

    for (uint64_t e = 0; e < n_econ; ++e) {
        const EconResult *r = &results[e];
        printf(
            "ECON %llu gamma=%.16e a_min=%.16e r_star=%.16e w_star=%.16e "
            "K_star=%.16e A_star=%.16e excess=%.16e Y_star=%.16e C_star=%.16e "
            "gini=%.16e top10=%.16e top1=%.16e constr=%.16e mass_amin=%.16e "
            "mean_mpc=%.16e ge_iters=%llu egm_iters=%llu dist_iters=%llu "
            "inter_nonconv=%llu\n",
            (unsigned long long)r->econ_idx,
            r->gamma,
            r->a_min,
            r->r_star,
            r->w_star,
            r->K_star,
            r->A_star,
            r->excess,
            r->Y_star,
            r->C_star,
            r->gini,
            r->top10,
            r->top1,
            r->constr,
            r->mass_amin,
            r->mean_mpc,
            (unsigned long long)r->ge_iters,
            (unsigned long long)r->egm_iters,
            (unsigned long long)r->dist_iters,
            (unsigned long long)r->inter_nonconv);
    }
    printf(
        "TIMING compute_ms=%.16e compute_ns=%llu ticks=%llu freq_hz=%llu\n",
        compute_ms,
        (unsigned long long)compute_ns,
        (unsigned long long)ticks,
        (unsigned long long)freq_hz);

    return 0;
}

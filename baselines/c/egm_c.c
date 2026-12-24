/*
 * Scalar-Loop C + libm baseline for Carroll (2006) EGM, Young (2010) Non-Stochastic
 * Lottery Wealth Distribution, and Aiyagari (1994) General Equilibrium.
 *
 * Implements the same algorithm, binary input format (EGMSIL01), fast paths
 * (gamma == 2.0 -> 1/(c*c) & 1/sqrt(B); gamma == 1.0 -> 1/c & 1/B; general -> libm pow),
 * Brent root-finder, tolerances, budget reconciliation, convergence/NaN/bounds guards,
 * and monotonic compute-only timing as `dist/egm_arm64`, using standard scalar C loops
 * and scalar libm `pow()` (see `baselines/c/egm_c_simd.c` for the optimization-matched
 * 2x4 blocked NEON-intrinsics C baseline).
 *
 * Compile: clang -O3 -mcpu=native baselines/c/egm_c.c -lm -o baselines/c/egm_c
 */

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

    /* Working buffers */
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

    /* Current economy */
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

static void *xmalloc(size_t nbytes) {
    void *p = malloc(nbytes);
    if (!p) {
        fprintf(stderr, "Out of memory allocating %zu bytes\n", nbytes);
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
    const double ng = ctx->neg_gamma;
    const double nig = ctx->neg_inv_gamma;

    double *restrict c = ctx->c;
    double *restrict c_new = ctx->c_new;
    double *restrict up = ctx->up;
    double *restrict c_endo = ctx->c_endo;
    double *restrict a_endo = ctx->a_endo;

    /* Deterministic strictly positive initial consumption guess */
    for (size_t j = 0; j < n_z; ++j) {
        const double wz = w * z_grid[j];
        const double floor_c = 0.05 * wz;
        double *restrict cj = c + j * n_a;
        for (size_t i = 0; i < n_a; ++i) {
            double v = r * (a_grid[i] - a_min) + wz;
            cj[i] = (v > floor_c) ? v : floor_c;
        }
    }

    uint64_t iters = 0;
    int converged = 0;
    for (uint64_t it = 1; it <= ctx->max_egm; ++it) {
        iters = it;

        /* Step A: Marginal utility */
        if (gmode == 2) {
            for (size_t k = 0; k < N; ++k) {
                double ck = c[k];
                up[k] = 1.0 / (ck * ck);
            }
        } else if (gmode == 1) {
            for (size_t k = 0; k < N; ++k) {
                up[k] = 1.0 / c[k];
            }
        } else {
            for (size_t k = 0; k < N; ++k) {
                up[k] = pow(c[k], ng);
            }
        }

        /* Step B & C: Euler expectation, inverse u', endogenous grid & monotone interp */
        for (size_t j = 0; j < n_z; ++j) {
            const double *restrict Pj = P + j * n_z;
            const double w0 = beta_R * Pj[0];
            const double *restrict u0 = up;
            for (size_t i = 0; i < n_a; ++i) {
                c_endo[i] = w0 * u0[i];
            }
            for (size_t jp = 1; jp < n_z; ++jp) {
                const double wjp = beta_R * Pj[jp];
                const double *restrict ujp = up + jp * n_a;
                for (size_t i = 0; i < n_a; ++i) {
                    c_endo[i] += wjp * ujp[i];
                }
            }

            const double wz = w * z_grid[j];
            if (gmode == 2) {
                for (size_t i = 0; i < n_a; ++i) {
                    double ce = 1.0 / sqrt(c_endo[i]);
                    c_endo[i] = ce;
                    a_endo[i] = (ce + a_grid[i] - wz) * inv_R;
                }
            } else if (gmode == 1) {
                for (size_t i = 0; i < n_a; ++i) {
                    double ce = 1.0 / c_endo[i];
                    c_endo[i] = ce;
                    a_endo[i] = (ce + a_grid[i] - wz) * inv_R;
                }
            } else {
                for (size_t i = 0; i < n_a; ++i) {
                    double ce = pow(c_endo[i], nig);
                    c_endo[i] = ce;
                    a_endo[i] = (ce + a_grid[i] - wz) * inv_R;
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

        /* Step D: NaN-safe sup-norm convergence + O(1) swap */
        double diff = 0.0;
        for (size_t k = 0; k < N; ++k) {
            double d = fabs(c_new[k] - c[k]);
            if (!(d <= diff)) diff = d; /* propagates NaN! */
        }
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

    /* Step E: Clipped savings policy + exact household budget reconciliation */
    double *restrict ap = ctx->ap;
    for (size_t j = 0; j < n_z; ++j) {
        const double wz = w * z_grid[j];
        double *restrict cj = c + j * n_a;
        double *restrict apj = ap + j * n_a;
        for (size_t i = 0; i < n_a; ++i) {
            const double cash = R * a_grid[i] + wz;
            double v = cash - cj[i];
            if (v < a_min) v = a_min;
            if (v > a_max) v = a_max;
            apj[i] = v;
            cj[i] = cash - v;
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
        const double init_v = ctx->pi_stat[j] * inv_na;
        double *restrict Dj = D + j * n_a;
        for (size_t i = 0; i < n_a; ++i) Dj[i] = init_v;
    }

    /* Step 3: Stationary distribution iteration */
    uint64_t iters = 0;
    int converged = 0;
    for (uint64_t it = 1; it <= ctx->max_dist; ++it) {
        iters = it;
        memset(M, 0, N * sizeof(double));

        for (size_t j = 0; j < n_z; ++j) {
            const double *restrict Dj = D + j * n_a;
            double *restrict Mj = M + j * n_a;
            const uint32_t *restrict idxj = lot_idx + j * n_a;
            const double *restrict whij = lot_whi + j * n_a;
            for (size_t i = 0; i < n_a; ++i) {
                const double d = Dj[i];
                if (d == 0.0) continue;
                const uint32_t l = idxj[i];
                const double mhi = d * whij[i];
                Mj[l] += (d - mhi);
                Mj[l + 1] += mhi;
            }
        }

        for (size_t jp = 0; jp < n_z; ++jp) {
            const double *restrict PTjp = PT + jp * n_z;
            double *restrict Dnj = D_new + jp * n_a;
            const double w0 = PTjp[0];
            const double *restrict M0 = M;
            for (size_t i = 0; i < n_a; ++i) {
                Dnj[i] = w0 * M0[i];
            }
            for (size_t j = 1; j < n_z; ++j) {
                const double wj = PTjp[j];
                const double *restrict Mj = M + j * n_a;
                for (size_t i = 0; i < n_a; ++i) {
                    Dnj[i] += wj * Mj[i];
                }
            }
        }

        double diff = 0.0;
        for (size_t k = 0; k < N; ++k) {
            double d = fabs(D_new[k] - D[k]);
            if (!(d <= diff)) diff = d; /* propagates NaN! */
        }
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

    double sumD = 0.0;
    for (size_t k = 0; k < N; ++k) sumD += D[k];
    if (!isfinite(sumD) || sumD <= 0.0) {
        fprintf(stderr, "Invalid distribution total mass\n");
        exit(6);
    }
    const double inv_sum = 1.0 / sumD;
    for (size_t k = 0; k < N; ++k) D[k] *= inv_sum;

    return iters;
}

static double eval_excess(SolverCtx *ctx, double r) {
    ctx->cur_r = r;
    const double K_over_L = pow(ctx->alpha / (r + ctx->delta), ctx->inv_one_minus_alpha);
    const double K = ctx->L_agg * K_over_L;
    const double w = (1.0 - ctx->alpha) * pow(K_over_L, ctx->alpha);
    ctx->cur_K = K;
    ctx->cur_w = w;

    ctx->egm_iters_total += solve_egm(ctx);
    ctx->dist_iters_total += solve_young_dist(ctx);
    ctx->ge_evals += 1;

    double A = 0.0;
    for (size_t j = 0; j < ctx->n_z; ++j) {
        const double *restrict Dj = ctx->D + j * ctx->n_a;
        for (size_t i = 0; i < ctx->n_a; ++i) {
            A += Dj[i] * ctx->a_grid[i];
        }
    }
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

    for (size_t i = 0; i < n_a; ++i) marg[i] = D[i];
    for (size_t j = 1; j < n_z; ++j) {
        const double *restrict Dj = D + j * n_a;
        for (size_t i = 0; i < n_a; ++i) marg[i] += Dj[i];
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

    /* True binding borrowing-constraint share P(a' <= a_min + 1e-12) vs mass at lowest node P(a == a_min) */
    const double amin_tol = ctx->a_min + 1e-12;
    double constr = 0.0;
    for (size_t k = 0; k < N; ++k) {
        if (ap[k] <= amin_tol) constr += D[k];
    }

    double C_star = 0.0;
    for (size_t k = 0; k < N; ++k) C_star += D[k] * c[k];
    const double Y_star = pow(ctx->cur_K, ctx->alpha) * pow(ctx->L_agg, 1.0 - ctx->alpha);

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
        if (!isfinite(tols[k]) || tols[k] <= 0.0) {
            fprintf(stderr, "Invalid tolerance\n");
            return 2;
        }
    }

    /* Overflow-checked exact payload length check */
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

    /* Validate shared Markov process & all per-economy parameters/grids before timing */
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
            if (!(ep[0] > 0.0 && ep[0] < 1.0)) return 2; /* beta */
            if (!(ep[1] > 0.0)) return 2;                /* gamma */
            if (!(ep[2] > 0.0 && ep[2] < 1.0)) return 2; /* alpha */
            if (!(ep[3] >= 0.0)) return 2;               /* delta */
            if (!(ep[5] > ep[4])) return 2;              /* a_max > a_min */
            if (!(ep[7] > ep[6])) return 2;              /* r_hi > r_lo */
            if (!isfinite(ep[6] + ep[3]) || !(ep[6] + ep[3] > 0.0)) return 2;
            if (!(ep[8] > 0.0)) return 2;                /* L_agg */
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

    ctx.PT = (double *)xmalloc(n_z * n_z * sizeof(double));
    ctx.c = (double *)xmalloc(N * sizeof(double));
    ctx.c_new = (double *)xmalloc(N * sizeof(double));
    ctx.up = (double *)xmalloc(N * sizeof(double));
    ctx.c_endo = (double *)xmalloc(n_a * sizeof(double));
    ctx.a_endo = (double *)xmalloc(n_a * sizeof(double));
    ctx.ap = (double *)xmalloc(N * sizeof(double));
    ctx.D = (double *)xmalloc(N * sizeof(double));
    ctx.D_new = (double *)xmalloc(N * sizeof(double));
    ctx.M = (double *)xmalloc(N * sizeof(double));
    ctx.lot_idx = (uint32_t *)xmalloc(N * sizeof(uint32_t));
    ctx.lot_whi = (double *)xmalloc(N * sizeof(double));
    ctx.marg = (double *)xmalloc(n_a * sizeof(double));
    ctx.mpc = (double *)xmalloc(N * sizeof(double));

    double *snap_buf = (argc >= 3) ? (double *)xmalloc(4 * N * sizeof(double)) : NULL;
    EconResult *results = (EconResult *)xmalloc(n_econ * sizeof(EconResult));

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

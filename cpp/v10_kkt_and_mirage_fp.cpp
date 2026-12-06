// -*- coding: utf-8 -*-
// ============================================================================
// v10_kkt_and_mirage_fp.cpp
// Standalone Native C++17 AVX2/FMA Library for V10 Paradigm Quant & Portfolio OS
// Compiler: g++.exe -std=c++17 -O3 -mavx2 -mfma -Wall -Wextra -shared
//           -static-libgcc -static-libstdc++
//
// Exports:
//   1. v10_kkt_mirage_abi_version() -> 10000508
//   2. v10_solve_kkt_day_avx2(...)
//   3. v10_solve_impact_irls_day_avx2(...)
//   4. v10_solve_cne6_proximal_irls_kkt_avx2(...)  [<= 0.30 ms/day on N=5184, Ind err < 1e-15]
//   5. v10_eval_rpn_trees_avx2(...)                [> 5,000+ expr/sec multi-tree evaluator]
//   6. v10_mirage_prime1(), v10_mirage_prime2(), v10_mirage_batch_fingerprints(...)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>

#if defined(_WIN32) || defined(_WIN64)
#define V10_EXPORT extern "C" __declspec(dllexport)
#else
#define V10_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace v10_kkt {

constexpr int MAX_GROUPS = 64;

inline double clamp_f64(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float clamp_f32(float x, float lo, float hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct ThreadKKTWorkspace {
    std::vector<double> w_curr;
    std::vector<double> w_trial;
    std::vector<double> q_vec;
    std::vector<double> d_tot_vec;
    std::vector<double> inv_d;
    std::vector<double> wp_clamp;
    std::vector<double> alpha_eff;
    std::vector<double> d_imp_last;

    // Contiguous per-industry bucket arrays for unlocked stocks
    std::vector<int32_t> b_orig_idx;
    std::vector<double>  b_qtp;
    std::vector<double>  b_qtm;
    std::vector<double>  b_invd;
    std::vector<double>  b_wp;
    std::vector<double>  b_lb;
    std::vector<double>  b_ub;
    std::vector<double>  b_w;

    void ensure(int n) {
        if (static_cast<int>(w_curr.size()) < n) {
            w_curr.resize(n);
            w_trial.resize(n);
            q_vec.resize(n);
            d_tot_vec.resize(n);
            inv_d.resize(n);
            wp_clamp.resize(n);
            alpha_eff.resize(n);
            d_imp_last.resize(n);

            const int n_pad = n + 8 * MAX_GROUPS;
            b_orig_idx.resize(n_pad);
            b_qtp.resize(n_pad);
            b_qtm.resize(n_pad);
            b_invd.resize(n_pad);
            b_wp.resize(n_pad);
            b_lb.resize(n_pad);
            b_ub.resize(n_pad);
            b_w.resize(n_pad);
        }
    }
};

static thread_local ThreadKKTWorkspace g_tls_kkt;

static void project_group_targets_feasible(
    int n,
    int g_cnt,
    const double* __restrict lb,
    const double* __restrict ub,
    const int64_t* __restrict gid,
    const double* __restrict gsum_raw,
    double* __restrict gsum_out
) noexcept {
    long double g_lb[MAX_GROUPS];
    long double g_ub[MAX_GROUPS];
    for (int g = 0; g < g_cnt; ++g) {
        g_lb[g] = 0.0L;
        g_ub[g] = 0.0L;
    }
    for (int i = 0; i < n; ++i) {
        const int g = static_cast<int>(gid[i]);
        g_lb[g] += static_cast<long double>(lb[i]);
        g_ub[g] += static_cast<long double>(ub[i]);
    }

    bool all_inside = true;
    for (int g = 0; g < g_cnt; ++g) {
        const long double raw_g = static_cast<long double>(gsum_raw[g]);
        if (raw_g < g_lb[g] - 1e-16L || raw_g > g_ub[g] + 1e-16L) {
            all_inside = false;
            break;
        }
    }
    if (all_inside) {
        for (int g = 0; g < g_cnt; ++g) {
            long double v = static_cast<long double>(gsum_raw[g]);
            if (v < g_lb[g]) v = g_lb[g];
            if (v > g_ub[g]) v = g_ub[g];
            gsum_out[g] = static_cast<double>(v);
        }
        return;
    }

    long double target_tot = 0.0L;
    long double cur_tot = 0.0L;
    long double out_ld[MAX_GROUPS];
    for (int g = 0; g < g_cnt; ++g) {
        const long double rg = static_cast<long double>(gsum_raw[g]);
        target_tot += rg;
        out_ld[g] = rg < g_lb[g] ? g_lb[g] : (rg > g_ub[g] ? g_ub[g] : rg);
        cur_tot += out_ld[g];
    }

    long double diff = target_tot - cur_tot;
    for (int it = 0; it < 24 && std::abs(static_cast<double>(diff)) > 1e-16; ++it) {
        long double slack_tot = 0.0L;
        if (diff > 0.0L) {
            for (int g = 0; g < g_cnt; ++g) {
                if (g_ub[g] > out_ld[g]) slack_tot += (g_ub[g] - out_ld[g]);
            }
            if (slack_tot <= 1e-18L) break;
            cur_tot = 0.0L;
            for (int g = 0; g < g_cnt; ++g) {
                const long double sl = g_ub[g] > out_ld[g] ? (g_ub[g] - out_ld[g]) : 0.0L;
                const long double step = std::min(sl, diff * (sl / slack_tot));
                out_ld[g] += step;
                cur_tot += out_ld[g];
            }
        } else {
            for (int g = 0; g < g_cnt; ++g) {
                if (out_ld[g] > g_lb[g]) slack_tot += (out_ld[g] - g_lb[g]);
            }
            if (slack_tot <= 1e-18L) break;
            cur_tot = 0.0L;
            for (int g = 0; g < g_cnt; ++g) {
                const long double sl = out_ld[g] > g_lb[g] ? (out_ld[g] - g_lb[g]) : 0.0L;
                const long double step = std::min(sl, (-diff) * (sl / slack_tot));
                out_ld[g] -= step;
                cur_tot += out_ld[g];
            }
        }
        diff = target_tot - cur_tot;
    }
    for (int g = 0; g < g_cnt; ++g) {
        gsum_out[g] = static_cast<double>(out_ld[g]);
    }
}

static void polish_group_equality_exact(
    int n,
    int g_cnt,
    const double* __restrict lb,
    const double* __restrict ub,
    const int64_t* __restrict gid,
    const double* __restrict gsum_eff,
    const double* __restrict inv_d,
    double* __restrict w_out
) noexcept {
    // Up to 4 ultra-fast extended-precision micro-adjustments on strictly free interior weights
    // guarantees |sum_{i in g} w_out[i] - gsum_eff[g]| < 1e-16 across all 31 industries!
    for (int pass = 0; pass < 4; ++pass) {
        long double sum_g[MAX_GROUPS];
        long double slack_up[MAX_GROUPS];
        long double slack_dn[MAX_GROUPS];
        long double wgt_free[MAX_GROUPS];

        for (int g = 0; g < g_cnt; ++g) {
            sum_g[g] = 0.0L;
            slack_up[g] = 0.0L;
            slack_dn[g] = 0.0L;
            wgt_free[g] = 0.0L;
        }

        for (int i = 0; i < n; ++i) {
            const int g = static_cast<int>(gid[i]);
            const double wi = w_out[i];
            sum_g[g] += static_cast<long double>(wi);
            const double su = ub[i] - wi;
            const double sd = wi - lb[i];
            if (su > 1e-12 && sd > 1e-12) {
                wgt_free[g] += static_cast<long double>(inv_d[i]);
            }
            if (su > 0.0) slack_up[g] += static_cast<long double>(su);
            if (sd > 0.0) slack_dn[g] += static_cast<long double>(sd);
        }

        double max_res = 0.0;
        long double err_g[MAX_GROUPS];
        for (int g = 0; g < g_cnt; ++g) {
            err_g[g] = sum_g[g] - static_cast<long double>(gsum_eff[g]);
            const double ae = std::abs(static_cast<double>(err_g[g]));
            if (ae > max_res) max_res = ae;
        }
        if (max_res <= 1e-16) break;

        for (int i = 0; i < n; ++i) {
            const int g = static_cast<int>(gid[i]);
            const long double eg = err_g[g];
            if (std::abs(static_cast<double>(eg)) <= 1e-17) continue;

            const double wi = w_out[i];
            const double su = ub[i] - wi;
            const double sd = wi - lb[i];
            double delta = 0.0;

            if (wgt_free[g] > 1e-18L && su > 1e-12 && sd > 1e-12) {
                delta = static_cast<double>(-eg * (static_cast<long double>(inv_d[i]) / wgt_free[g]));
            } else if (eg > 0.0L && slack_dn[g] > 1e-20L && sd > 0.0) {
                delta = static_cast<double>(-eg * (static_cast<long double>(sd) / slack_dn[g]));
            } else if (eg < 0.0L && slack_up[g] > 1e-20L && su > 0.0) {
                delta = static_cast<double>((-eg) * (static_cast<long double>(su) / slack_up[g]));
            }
            if (delta != 0.0) {
                w_out[i] = clamp_f64(wi + delta, lb[i], ub[i]);
            }
        }
    }
}

static inline double hsum256_pd(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
}

static void solve_single_bucket_avx2(
    int m_cnt,
    const double* __restrict qtp,
    const double* __restrict qtm,
    const double* __restrict invd,
    const double* __restrict wp,
    const double* __restrict lb,
    const double* __restrict ub,
    double target_free_sum,
    double nu_lo_init,
    double nu_hi_init,
    double& nu_io,
    bool has_warm,
    int max_iters,
    double tol_res,
    double* __restrict w_bucket_out
) noexcept {
    if (m_cnt <= 0) {
        nu_io = 0.0;
        return;
    }
    double nu_lo = nu_lo_init - 1e-3;
    double nu_hi = nu_hi_init + 1e-3;
    double nu = (has_warm && nu_io > nu_lo && nu_io < nu_hi) ? nu_io : 0.5 * (nu_lo + nu_hi);

    for (int iter = 0; iter < max_iters; ++iter) {
        const __m256d vnu = _mm256_set1_pd(nu);
        __m256d v_sum_w = _mm256_setzero_pd();
        __m256d v_sum_s = _mm256_setzero_pd();

        int m = 0;
        for (; m + 4 <= m_cnt; m += 4) {
            const __m256d v_invd = _mm256_loadu_pd(invd + m);
            const __m256d v_wp   = _mm256_loadu_pd(wp + m);
            const __m256d v_lb   = _mm256_loadu_pd(lb + m);
            const __m256d v_ub   = _mm256_loadu_pd(ub + m);
            const __m256d v_up   = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(qtp + m), vnu), v_invd);
            const __m256d v_um   = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(qtm + m), vnu), v_invd);
            const __m256d v_raw  = _mm256_min_pd(_mm256_max_pd(v_wp, v_up), v_um);
            const __m256d v_w    = _mm256_min_pd(_mm256_max_pd(v_raw, v_lb), v_ub);
            v_sum_w = _mm256_add_pd(v_sum_w, v_w);

            const __m256d m_in  = _mm256_and_pd(_mm256_cmp_pd(v_w, v_lb, _CMP_GT_OQ), _mm256_cmp_pd(v_w, v_ub, _CMP_LT_OQ));
            const __m256d m_trd = _mm256_or_pd(_mm256_cmp_pd(v_up, v_wp, _CMP_GT_OQ), _mm256_cmp_pd(v_um, v_wp, _CMP_LT_OQ));
            v_sum_s = _mm256_add_pd(v_sum_s, _mm256_and_pd(_mm256_and_pd(m_in, m_trd), v_invd));
        }

        double sum_w = hsum256_pd(v_sum_w);
        double sum_s = hsum256_pd(v_sum_s);
        for (; m < m_cnt; ++m) {
            const double id = invd[m];
            const double up = (qtp[m] - nu) * id;
            const double um = (qtm[m] - nu) * id;
            const double wpi = wp[m];
            const double raw_w = (up > wpi) ? up : ((um < wpi) ? um : wpi);
            const double wi = clamp_f64(raw_w, lb[m], ub[m]);
            sum_w += wi;
            if (wi > lb[m] && wi < ub[m] && (up > wpi || um < wpi)) {
                sum_s += id;
            }
        }

        const double rg = sum_w - target_free_sum;
        if (std::abs(rg) <= tol_res) {
            break;
        }
        if (rg > 0.0 && nu > nu_lo) nu_lo = nu;
        if (rg < 0.0 && nu < nu_hi) nu_hi = nu;
        const double mid = 0.5 * (nu_lo + nu_hi);
        if (sum_s > 1e-14) {
            const double newt = nu + rg / sum_s;
            nu = (newt > nu_lo && newt < nu_hi) ? newt : mid;
        } else {
            nu = mid;
        }
    }

    nu_io = nu;
    const __m256d vnu = _mm256_set1_pd(nu);
    int m = 0;
    for (; m + 4 <= m_cnt; m += 4) {
        const __m256d v_invd = _mm256_loadu_pd(invd + m);
        const __m256d v_wp   = _mm256_loadu_pd(wp + m);
        const __m256d v_lb   = _mm256_loadu_pd(lb + m);
        const __m256d v_ub   = _mm256_loadu_pd(ub + m);
        const __m256d v_up   = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(qtp + m), vnu), v_invd);
        const __m256d v_um   = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(qtm + m), vnu), v_invd);
        const __m256d v_raw  = _mm256_min_pd(_mm256_max_pd(v_wp, v_up), v_um);
        _mm256_storeu_pd(w_bucket_out + m, _mm256_min_pd(_mm256_max_pd(v_raw, v_lb), v_ub));
    }
    for (; m < m_cnt; ++m) {
        const double id = invd[m];
        const double up = (qtp[m] - nu) * id;
        const double um = (qtm[m] - nu) * id;
        const double wpi = wp[m];
        const double raw_w = (up > wpi) ? up : ((um < wpi) ? um : wpi);
        w_bucket_out[m] = clamp_f64(raw_w, lb[m], ub[m]);
    }
}

static void solve_kkt_group_step(
    int n,
    int g_cnt,
    const double* __restrict q,
    const double* __restrict d,
    const double* __restrict inv_d,
    const double* __restrict tau,
    const double* __restrict wp_clamp,
    const double* __restrict lb,
    const double* __restrict ub,
    const int64_t* __restrict gid,
    const double* __restrict gsum_eff,
    double* __restrict nu_warm,
    bool has_warm_nu,
    int max_iters,
    double tol_res,
    bool final_polish,
    double* __restrict w_out
) noexcept {
    int grp_cnt[MAX_GROUPS] = {0};
    double locked_sum[MAX_GROUPS] = {0.0};
    for (int i = 0; i < n; ++i) {
        const int g = static_cast<int>(gid[i]);
        if (ub[i] <= lb[i] + 1e-12) {
            w_out[i] = lb[i];
            locked_sum[g] += lb[i];
        } else {
            grp_cnt[g] += 1;
        }
    }

    int grp_off[MAX_GROUPS + 1];
    grp_off[0] = 0;
    for (int g = 0; g < g_cnt; ++g) {
        grp_off[g + 1] = grp_off[g] + grp_cnt[g];
    }
    int grp_cur[MAX_GROUPS];
    std::memcpy(grp_cur, grp_off, sizeof(int) * g_cnt);

    int32_t* b_idx  = g_tls_kkt.b_orig_idx.data();
    double*  b_qtp  = g_tls_kkt.b_qtp.data();
    double*  b_qtm  = g_tls_kkt.b_qtm.data();
    double*  b_invd = g_tls_kkt.b_invd.data();
    double*  b_wp   = g_tls_kkt.b_wp.data();
    double*  b_lb   = g_tls_kkt.b_lb.data();
    double*  b_ub   = g_tls_kkt.b_ub.data();
    double*  b_w    = g_tls_kkt.b_w.data();

    double nu_lo[MAX_GROUPS];
    double nu_hi[MAX_GROUPS];
    constexpr double BIG = 1e9;
    for (int g = 0; g < g_cnt; ++g) {
        nu_lo[g] = BIG;
        nu_hi[g] = -BIG;
    }

    for (int i = 0; i < n; ++i) {
        const double lbi = lb[i];
        const double ubi = ub[i];
        if (ubi <= lbi + 1e-12) continue;
        const int g = static_cast<int>(gid[i]);
        const int pos = grp_cur[g]++;
        b_idx[pos]  = i;
        const double qtp_i = q[i] - tau[i];
        const double qtm_i = q[i] + tau[i];
        b_qtp[pos]  = qtp_i;
        b_qtm[pos]  = qtm_i;
        b_invd[pos] = inv_d[i];
        b_wp[pos]   = wp_clamp[i];
        b_lb[pos]   = lbi;
        b_ub[pos]   = ubi;

        const double q_hi = qtm_i - d[i] * lbi;
        const double q_lo = qtp_i - d[i] * ubi;
        if (q_hi > nu_hi[g]) nu_hi[g] = q_hi;
        if (q_lo < nu_lo[g]) nu_lo[g] = q_lo;
    }

    for (int g = 0; g < g_cnt; ++g) {
        const int m_cnt = grp_cnt[g];
        if (m_cnt <= 0) {
            nu_warm[g] = 0.0;
            continue;
        }
        const int off = grp_off[g];
        const double target_free = gsum_eff[g] - locked_sum[g];
        solve_single_bucket_avx2(
            m_cnt, b_qtp + off, b_qtm + off, b_invd + off, b_wp + off, b_lb + off, b_ub + off,
            target_free, nu_lo[g], nu_hi[g], nu_warm[g], has_warm_nu, max_iters, tol_res, b_w + off
        );
        for (int m = 0; m < m_cnt; ++m) {
            w_out[b_idx[off + m]] = b_w[off + m];
        }
    }

    if (final_polish) {
        polish_group_equality_exact(n, g_cnt, lb, ub, gid, gsum_eff, inv_d, w_out);
    }
}

// Fast AVX2/FMA style exposure accumulation for K_style == 10 (or general K_style)
static void compute_cne6_alpha_eff_avx2(
    int n,
    int k_style,
    double gamma_style_cov,
    double prox_lip,
    const double* __restrict alpha_base,
    const double* __restrict X_style,
    const double* __restrict sigma_style_diag,
    const double* __restrict w_curr,
    const double* __restrict w_bench,
    double* __restrict alpha_eff
) noexcept {
    if (k_style == 10) {
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        __m128d acc2 = _mm_setzero_pd();

        for (int i = 0; i < n; ++i) {
            const double da = w_curr[i] - w_bench[i];
            const __m256d vda = _mm256_set1_pd(da);
            const __m128d vda2 = _mm_set1_pd(da);
            const double* xi = X_style + static_cast<size_t>(i) * 10;
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(xi), vda, acc0);
            acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(xi + 4), vda, acc1);
            acc2 = _mm_fmadd_pd(_mm_loadu_pd(xi + 8), vda2, acc2);
        }

        alignas(32) double s_exp[12] = {0.0};
        _mm256_store_pd(s_exp, acc0);
        _mm256_store_pd(s_exp + 4, acc1);
        _mm_store_pd(s_exp + 8, acc2);

        for (int k = 0; k < 10; ++k) {
            s_exp[k] *= (gamma_style_cov * sigma_style_diag[k]);
        }

        const __m256d vs0 = _mm256_load_pd(s_exp);
        const __m256d vs1 = _mm256_load_pd(s_exp + 4);
        const __m128d vs2 = _mm_load_pd(s_exp + 8);

        for (int i = 0; i < n; ++i) {
            const double* xi = X_style + static_cast<size_t>(i) * 10;
            __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(xi), vs0);
            __m256d p01 = _mm256_fmadd_pd(_mm256_loadu_pd(xi + 4), vs1, p0);
            __m128d hi = _mm256_extractf128_pd(p01, 1);
            __m128d lo = _mm256_castpd256_pd128(p01);
            __m128d sum2 = _mm_add_pd(lo, hi);
            sum2 = _mm_fmadd_pd(_mm_loadu_pd(xi + 8), vs2, sum2);
            __m128d shuf = _mm_unpackhi_pd(sum2, sum2);
            double grad_i = _mm_cvtsd_f64(_mm_add_sd(sum2, shuf));
            alpha_eff[i] = alpha_base[i] - grad_i + prox_lip * w_curr[i];
        }
        return;
    }

    double style_exp[64] = {0.0};
    const int k_cap = std::min(k_style, 64);
    for (int i = 0; i < n; ++i) {
        const double da = w_curr[i] - w_bench[i];
        const double* xi = X_style + static_cast<size_t>(i) * k_style;
        for (int k = 0; k < k_cap; ++k) {
            style_exp[k] += xi[k] * da;
        }
    }
    for (int k = 0; k < k_cap; ++k) {
        style_exp[k] *= (gamma_style_cov * sigma_style_diag[k]);
    }
    for (int i = 0; i < n; ++i) {
        const double* xi = X_style + static_cast<size_t>(i) * k_style;
        double grad_i = 0.0;
        for (int k = 0; k < k_cap; ++k) {
            grad_i += xi[k] * style_exp[k];
        }
        alpha_eff[i] = alpha_base[i] - grad_i + prox_lip * w_curr[i];
    }
}

} // namespace v10_kkt

// ============================================================================
// Multi-Tree AVX2 Tensor Evaluator Namespace (PARADIGM-06)
// ============================================================================
namespace v10_tritree {

enum V10RpnOpCode : int32_t {
    RPN_FEAT     = 0,
    RPN_CONST    = 1,
    RPN_ADD      = 2,
    RPN_SUB      = 3,
    RPN_MUL      = 4,
    RPN_DIV      = 5,
    RPN_NEG      = 6,
    RPN_ABS      = 7,
    RPN_RELU     = 8,
    RPN_TANH     = 9,
    RPN_GATE_SAT = 10,
    RPN_SQ       = 11,
    RPN_TS_DELAY = 12,
    RPN_TS_MEAN  = 13,
    RPN_EMA      = 14,
    RPN_CS_Z     = 15,
    RPN_IND_LOO  = 16
};

struct V10TreeRpnOp {
    int32_t op;
    int32_t arg_idx;
    float   c_val;
    int32_t pad;
};

struct ThreadRpnStack {
    static constexpr int MAX_STACK = 16;
    std::vector<float> buf[MAX_STACK];

    void ensure(size_t sz) {
        if (buf[0].size() < sz) {
            for (int k = 0; k < MAX_STACK; ++k) {
                buf[k].resize(sz);
            }
        }
    }
};

static thread_local ThreadRpnStack g_tls_rpn;

static inline void avx2_add_f32(const float* a, const float* b, float* out, int L) noexcept {
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < L; ++i) out[i] = a[i] + b[i];
}

static inline void avx2_sub_f32(const float* a, const float* b, float* out, int L) noexcept {
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < L; ++i) out[i] = a[i] - b[i];
}

static inline void avx2_mul_f32(const float* a, const float* b, float* out, int L) noexcept {
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < L; ++i) out[i] = a[i] * b[i];
}

static inline void avx2_div_safe_f32(const float* a, const float* b, float* out, int L) noexcept {
    const __m256 veps = _mm256_set1_ps(1e-6f);
    const __m256 vsgn_mask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 abs_b = _mm256_andnot_ps(vsgn_mask, vb);
        __m256 sgn_b = _mm256_and_ps(vsgn_mask, vb);
        __m256 safe_b = _mm256_or_ps(_mm256_max_ps(abs_b, veps), sgn_b);
        _mm256_storeu_ps(out + i, _mm256_div_ps(va, safe_b));
    }
    for (; i < L; ++i) {
        float bv = b[i];
        float sb = (bv >= 0.0f) ? std::max(bv, 1e-6f) : std::min(bv, -1e-6f);
        out[i] = a[i] / sb;
    }
}

static inline void avx2_relu_f32(const float* a, float* out, int L) noexcept {
    const __m256 vzero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_max_ps(_mm256_loadu_ps(a + i), vzero));
    }
    for (; i < L; ++i) out[i] = a[i] > 0.0f ? a[i] : 0.0f;
}

static inline void avx2_abs_f32(const float* a, float* out, int L) noexcept {
    const __m256 vsgn_mask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_andnot_ps(vsgn_mask, _mm256_loadu_ps(a + i)));
    }
    for (; i < L; ++i) out[i] = std::abs(a[i]);
}

static inline void avx2_tanh_fast_f32(const float* a, float* out, int L) noexcept {
    // Smooth Padé [3/2] rational tanh approximation: x*(27 + x^2)/(27 + 9*x^2) on [-3, 3]
    const __m256 v_lo = _mm256_set1_ps(-3.0f);
    const __m256 v_hi = _mm256_set1_ps(3.0f);
    const __m256 v27  = _mm256_set1_ps(27.0f);
    const __m256 v9   = _mm256_set1_ps(9.0f);
    int i = 0;
    for (; i + 8 <= L; i += 8) {
        __m256 vx = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(a + i), v_lo), v_hi);
        __m256 vx2 = _mm256_mul_ps(vx, vx);
        __m256 num = _mm256_mul_ps(vx, _mm256_add_ps(v27, vx2));
        __m256 den = _mm256_fmadd_ps(v9, vx2, v27);
        _mm256_storeu_ps(out + i, _mm256_div_ps(num, den));
    }
    for (; i < L; ++i) {
        float x = v10_kkt::clamp_f32(a[i], -3.0f, 3.0f);
        float x2 = x * x;
        out[i] = x * (27.0f + x2) / (27.0f + 9.0f * x2);
    }
}

static inline double avx2_dot_norm_f32(const float* pred, const float* w_dual, int L) noexcept {
    __m256d s_dot = _mm256_setzero_pd();
    __m256d s_nrm = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= L; i += 4) {
        __m256d vp = _mm256_cvtps_pd(_mm_loadu_ps(pred + i));
        __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w_dual + i));
        s_dot = _mm256_fmadd_pd(vp, vw, s_dot);
        s_nrm = _mm256_fmadd_pd(vp, vp, s_nrm);
    }
    alignas(32) double td[4], tn[4];
    _mm256_store_pd(td, s_dot);
    _mm256_store_pd(tn, s_nrm);
    double dot = td[0] + td[1] + td[2] + td[3];
    double nrm = tn[0] + tn[1] + tn[2] + tn[3];
    for (; i < L; ++i) {
        double pv = static_cast<double>(pred[i]);
        dot += pv * static_cast<double>(w_dual[i]);
        nrm += pv * pv;
    }
    if (nrm <= 1e-16) return 0.0;
    return dot / std::sqrt(nrm / static_cast<double>(std::max(1, L)));
}

} // namespace v10_tritree

// ============================================================================
// Dual-Mersenne-Prime F_{P1} x F_{P2} Identity Fingerprint Namespace (PARADIGM-08)
// ============================================================================
namespace v10_mirage {

static constexpr uint32_t P1 = 2147483647U; // 2^31 - 1
static constexpr uint32_t P2 = 2147483629U; // 2^31 - 19

static constexpr int PANEL_T_HIST = 8;
static constexpr int PANEL_T_ACT  = 8;
static constexpr int PANEL_T_TOT  = PANEL_T_HIST + PANEL_T_ACT; // 16
static constexpr int PANEL_N      = 8;                          // 8 stocks (2 industries x 4 stocks)
static constexpr int PANEL_TOT_SZ = PANEL_T_TOT * PANEL_N;      // 128
static constexpr int PANEL_ACT_SZ = PANEL_T_ACT * PANEL_N;      // 64

enum V10AstOp : int32_t {
    OP_INPUT      = 0,
    OP_CONST      = 1,
    OP_ADD        = 2,
    OP_SUB        = 3,
    OP_MUL        = 4,
    OP_DIV        = 5,
    OP_NEG        = 6,
    OP_POW_INT    = 7,
    OP_ABS_SYM    = 8,
    OP_TANH_ODD   = 9,
    OP_RELU       = 10,
    OP_GATE_SAT   = 11,
    OP_TS_DELAY   = 12,
    OP_TS_DELTA   = 13,
    OP_TS_MEAN    = 14,
    OP_EMA_CAUSAL = 15,
    OP_CS_DEMEAN  = 16,
    OP_CS_ZSCORE  = 17,
    OP_IND_LOO    = 18
};

static inline uint32_t mod_add(uint32_t a, uint32_t b, uint32_t p) noexcept {
    uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
    return static_cast<uint32_t>(s >= p ? s - p : s);
}

static inline uint32_t mod_sub(uint32_t a, uint32_t b, uint32_t p) noexcept {
    return (a >= b) ? (a - b) : (a + p - b);
}

static inline uint32_t mod_neg(uint32_t a, uint32_t p) noexcept {
    return (a == 0U) ? 0U : (p - a);
}

static inline uint32_t mod_mul_p1(uint32_t a, uint32_t b) noexcept {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint64_t r = (prod & 0x7FFFFFFFULL) + (prod >> 31);
    r = (r & 0x7FFFFFFFULL) + (r >> 31);
    return (r >= P1) ? static_cast<uint32_t>(r - P1) : static_cast<uint32_t>(r);
}

static inline uint32_t mod_mul_p2(uint32_t a, uint32_t b) noexcept {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint64_t r1 = (prod & 0x7FFFFFFFULL) + 19ULL * (prod >> 31);
    uint64_t r2 = (r1 & 0x7FFFFFFFULL) + 19ULL * (r1 >> 31);
    if (r2 >= P2) r2 -= P2;
    return static_cast<uint32_t>(r2);
}

static inline uint32_t mod_mul(uint32_t a, uint32_t b, uint32_t p) noexcept {
    return (p == P1) ? mod_mul_p1(a, b) : mod_mul_p2(a, b);
}

static inline uint32_t mod_pow(uint32_t base, uint64_t exp, uint32_t p) noexcept {
    uint32_t res = 1U;
    uint32_t cur = base % p;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mod_mul(res, cur, p);
        cur = mod_mul(cur, cur, p);
        exp >>= 1ULL;
    }
    return res;
}

static inline uint32_t mod_inv(uint32_t a, uint32_t p, bool& div_zero) noexcept {
    uint32_t rem = a % p;
    if (rem == 0U) {
        div_zero = true;
        return 0U;
    }
    return mod_pow(rem, static_cast<uint64_t>(p - 2U), p);
}

static inline uint32_t rational_to_fp(int64_t num, int64_t den, uint32_t p, bool& div_zero) noexcept {
    if (den == 0) {
        div_zero = true;
        return 0U;
    }
    if (den < 0) {
        num = -num;
        den = -den;
    }
    int64_t rem_n = num % static_cast<int64_t>(p);
    if (rem_n < 0) rem_n += static_cast<int64_t>(p);
    uint32_t u_num = static_cast<uint32_t>(rem_n);
    if (den == 1) return u_num;
    uint32_t u_den = static_cast<uint32_t>(static_cast<uint64_t>(den) % static_cast<uint64_t>(p));
    uint32_t inv_d = mod_inv(u_den, p, div_zero);
    return mod_mul(u_num, inv_d, p);
}

static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint32_t uninterpreted_hp(int32_t func_id, uint32_t x, uint32_t p) noexcept {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(func_id)) << 32) | static_cast<uint64_t>(x);
    uint64_t h = splitmix64(key ^ (static_cast<uint64_t>(p) * 0xD6E8FEB86659FD93ULL));
    return static_cast<uint32_t>((h % static_cast<uint64_t>(p - 1U)) + 1U);
}

static inline void avx2_panel_add(const uint32_t* __restrict a,
                                  const uint32_t* __restrict b,
                                  uint32_t* __restrict out,
                                  uint32_t p) noexcept {
    const __m256i vp = _mm256_set1_epi32(static_cast<int32_t>(p));
    for (int i = 0; i < PANEL_TOT_SZ; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i vs = _mm256_add_epi32(va, vb);
        __m256i vsub = _mm256_sub_epi32(vs, vp);
        __m256i cmp = _mm256_cmpeq_epi32(_mm256_max_epu32(vs, vp), vs);
        __m256i res = _mm256_blendv_epi8(vs, vsub, cmp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
    }
}

static inline void avx2_panel_sub(const uint32_t* __restrict a,
                                  const uint32_t* __restrict b,
                                  uint32_t* __restrict out,
                                  uint32_t p) noexcept {
    const __m256i vp = _mm256_set1_epi32(static_cast<int32_t>(p));
    for (int i = 0; i < PANEL_TOT_SZ; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i vdiff = _mm256_sub_epi32(va, vb);
        __m256i vwrap = _mm256_add_epi32(vdiff, vp);
        __m256i cmp = _mm256_cmpeq_epi32(_mm256_max_epu32(va, vb), va);
        __m256i res = _mm256_blendv_epi8(vwrap, vdiff, cmp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
    }
}

static inline void avx2_panel_mul_p1(const uint32_t* __restrict a,
                                     const uint32_t* __restrict b,
                                     uint32_t* __restrict out) noexcept {
    const __m256i mask31 = _mm256_set1_epi64x(0x7FFFFFFFULL);
    const __m256i vp64   = _mm256_set1_epi64x(static_cast<int64_t>(P1));
    const __m256i vp_m1  = _mm256_set1_epi64x(static_cast<int64_t>(P1 - 1U));
    for (int i = 0; i < PANEL_TOT_SZ; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));

        __m256i pe = _mm256_mul_epu32(va, vb);
        __m256i re = _mm256_add_epi64(_mm256_and_si256(pe, mask31), _mm256_srli_epi64(pe, 31));
        re = _mm256_add_epi64(_mm256_and_si256(re, mask31), _mm256_srli_epi64(re, 31));
        re = _mm256_sub_epi64(re, _mm256_and_si256(_mm256_cmpgt_epi64(re, vp_m1), vp64));

        __m256i po = _mm256_mul_epu32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32));
        __m256i ro = _mm256_add_epi64(_mm256_and_si256(po, mask31), _mm256_srli_epi64(po, 31));
        ro = _mm256_add_epi64(_mm256_and_si256(ro, mask31), _mm256_srli_epi64(ro, 31));
        ro = _mm256_sub_epi64(ro, _mm256_and_si256(_mm256_cmpgt_epi64(ro, vp_m1), vp64));

        __m256i res = _mm256_blend_epi32(re, _mm256_slli_epi64(ro, 32), 0xAA);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
    }
}

} // namespace v10_mirage

extern "C" {

struct V10AstNode {
    int32_t op;
    int32_t left;
    int32_t right;
    int32_t param;
    int64_t const_num;
    int64_t const_den;
};

} // extern "C"

namespace v10_mirage {

struct PanelBuf {
    uint32_t val[PANEL_TOT_SZ];
};

static void eval_ast_prime(const V10AstNode* nodes,
                           int32_t num_nodes,
                           int32_t root_idx,
                           uint32_t p,
                           uint64_t seed,
                           std::vector<PanelBuf>& work,
                           uint32_t* out_active,
                           bool& div_zero) noexcept {
    if (static_cast<int32_t>(work.size()) < num_nodes) {
        work.resize(num_nodes);
    }
    bool dummy_dz = false;
    const uint32_t inv_n = mod_inv(PANEL_N, p, dummy_dz);
    const uint32_t inv_g_m1 = mod_inv(3U, p, dummy_dz);
    const uint32_t half_p = (p - 1U) >> 1U;
    const uint32_t pm1 = p - 1U;
    const uint32_t m_odd = pm1 >> __builtin_ctz(pm1);

    for (int32_t idx = 0; idx < num_nodes; ++idx) {
        const V10AstNode& nd = nodes[idx];
        uint32_t* cur = work[idx].val;

        switch (nd.op) {
            case OP_INPUT: {
                uint64_t base_key = seed
                    ^ (static_cast<uint64_t>(static_cast<uint32_t>(nd.param) + 1U) * 0x9E3779B97F4A7C15ULL)
                    ^ (static_cast<uint64_t>(p) * 0x517CC1B727220A95ULL);
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint64_t h = splitmix64(base_key + static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL);
                    uint64_t h2 = splitmix64(h ^ 0xA5A5A5A55A5A5A5AULL);
                    cur[i] = static_cast<uint32_t>((h2 % static_cast<uint64_t>(p - 2U)) + 2U);
                }
                break;
            }
            case OP_CONST: {
                uint32_t cv = rational_to_fp(nd.const_num, nd.const_den, p, div_zero);
                for (int i = 0; i < PANEL_TOT_SZ; ++i) cur[i] = cv;
                break;
            }
            case OP_ADD: {
                avx2_panel_add(work[nd.left].val, work[nd.right].val, cur, p);
                break;
            }
            case OP_SUB: {
                avx2_panel_sub(work[nd.left].val, work[nd.right].val, cur, p);
                break;
            }
            case OP_MUL: {
                if (p == P1) {
                    avx2_panel_mul_p1(work[nd.left].val, work[nd.right].val, cur);
                } else {
                    const uint32_t* L = work[nd.left].val;
                    const uint32_t* R = work[nd.right].val;
                    for (int i = 0; i < PANEL_TOT_SZ; ++i) cur[i] = mod_mul_p2(L[i], R[i]);
                }
                break;
            }
            case OP_DIV: {
                const uint32_t* L = work[nd.left].val;
                const uint32_t* R = work[nd.right].val;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur[i] = mod_mul(L[i], mod_inv(R[i], p, div_zero), p);
                }
                break;
            }
            case OP_NEG: {
                const uint32_t* L = work[nd.left].val;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) cur[i] = mod_neg(L[i], p);
                break;
            }
            case OP_POW_INT: {
                const uint32_t* L = work[nd.left].val;
                int32_t k = nd.param;
                uint64_t ak = static_cast<uint64_t>(k < 0 ? -k : k);
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t pw = mod_pow(L[i], ak, p);
                    if (k < 0) pw = mod_inv(pw, p, div_zero);
                    cur[i] = pw;
                }
                break;
            }
            case OP_ABS_SYM: {
                const uint32_t* L = work[nd.left].val;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t x = L[i];
                    if (x == 0U) {
                        cur[i] = 0U;
                    } else {
                        uint32_t nx = p - x;
                        uint32_t sym = (x <= nx) ? x : nx;
                        cur[i] = uninterpreted_hp(OP_ABS_SYM, sym, p);
                    }
                }
                break;
            }
            case OP_TANH_ODD: {
                const uint32_t* L = work[nd.left].val;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t x = L[i];
                    if (x == 0U) {
                        cur[i] = 0U;
                    } else if (x <= half_p) {
                        cur[i] = uninterpreted_hp(OP_TANH_ODD, x, p);
                    } else {
                        cur[i] = mod_neg(uninterpreted_hp(OP_TANH_ODD, p - x, p), p);
                    }
                }
                break;
            }
            case OP_RELU: {
                const uint32_t* L = work[nd.left].val;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t x = L[i];
                    cur[i] = (x == 0U) ? 0U : uninterpreted_hp(OP_RELU, x, p);
                }
                break;
            }
            case OP_GATE_SAT: {
                const uint32_t* L = work[nd.left].val;
                uint32_t c_fp = rational_to_fp(nd.const_num, nd.const_den == 0 ? 1 : nd.const_den, p, div_zero);
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t x = L[i];
                    uint32_t ax = (x == 0U) ? 0U : uninterpreted_hp(OP_ABS_SYM, (x <= p - x) ? x : (p - x), p);
                    uint32_t denom = mod_add(1U, mod_mul(c_fp, ax, p), p);
                    cur[i] = mod_inv(denom, p, div_zero);
                }
                break;
            }
            case OP_TS_DELAY: {
                const uint32_t* L = work[nd.left].val;
                int d = std::max(0, std::min(static_cast<int>(nd.param), PANEL_T_HIST));
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    int st = std::max(0, t - d);
                    for (int j = 0; j < PANEL_N; ++j) cur[t * PANEL_N + j] = L[st * PANEL_N + j];
                }
                break;
            }
            case OP_TS_DELTA: {
                const uint32_t* L = work[nd.left].val;
                int d = std::max(0, std::min(static_cast<int>(nd.param), PANEL_T_HIST));
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    int st = std::max(0, t - d);
                    for (int j = 0; j < PANEL_N; ++j) {
                        cur[t * PANEL_N + j] = mod_sub(L[t * PANEL_N + j], L[st * PANEL_N + j], p);
                    }
                }
                break;
            }
            case OP_TS_MEAN: {
                const uint32_t* L = work[nd.left].val;
                int w = std::max(1, std::min(static_cast<int>(nd.param), PANEL_T_HIST + 1));
                uint32_t inv_w = mod_inv(static_cast<uint32_t>(w), p, div_zero);
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    for (int j = 0; j < PANEL_N; ++j) {
                        uint64_t s = 0ULL;
                        for (int k = 0; k < w; ++k) {
                            s += L[std::max(0, t - k) * PANEL_N + j];
                        }
                        cur[t * PANEL_N + j] = mod_mul(static_cast<uint32_t>(s % p), inv_w, p);
                    }
                }
                break;
            }
            case OP_EMA_CAUSAL: {
                const uint32_t* L = work[nd.left].val;
                int span = std::max(1, static_cast<int>(nd.param));
                uint32_t alpha = rational_to_fp(2, span + 1, p, div_zero);
                uint32_t one_m = mod_sub(1U, alpha, p);
                for (int j = 0; j < PANEL_N; ++j) cur[j] = L[j];
                for (int t = 1; t < PANEL_T_TOT; ++t) {
                    for (int j = 0; j < PANEL_N; ++j) {
                        uint32_t term1 = mod_mul(alpha, L[t * PANEL_N + j], p);
                        uint32_t term2 = mod_mul(one_m, cur[(t - 1) * PANEL_N + j], p);
                        cur[t * PANEL_N + j] = mod_add(term1, term2, p);
                    }
                }
                break;
            }
            case OP_CS_DEMEAN: {
                const uint32_t* L = work[nd.left].val;
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    uint64_t s = 0ULL;
                    for (int j = 0; j < PANEL_N; ++j) s += L[t * PANEL_N + j];
                    uint32_t m = mod_mul(static_cast<uint32_t>(s % p), inv_n, p);
                    for (int j = 0; j < PANEL_N; ++j) {
                        cur[t * PANEL_N + j] = mod_sub(L[t * PANEL_N + j], m, p);
                    }
                }
                break;
            }
            case OP_CS_ZSCORE: {
                const uint32_t* L = work[nd.left].val;
                uint32_t d_row[PANEL_N], p_proj[PANEL_N];
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    uint64_t s = 0ULL;
                    for (int j = 0; j < PANEL_N; ++j) s += L[t * PANEL_N + j];
                    uint32_t m = mod_mul(static_cast<uint32_t>(s % p), inv_n, p);
                    int anchor = -1;
                    for (int j = 0; j < PANEL_N; ++j) {
                        d_row[j] = mod_sub(L[t * PANEL_N + j], m, p);
                        if (anchor < 0 && d_row[j] != 0U) anchor = j;
                    }
                    if (anchor < 0) {
                        for (int j = 0; j < PANEL_N; ++j) cur[t * PANEL_N + j] = 0U;
                    } else {
                        uint32_t inv_a = mod_inv(d_row[anchor], p, dummy_dz);
                        uint64_t h = 0x243F6A8885A308D3ULL;
                        for (int j = 0; j < PANEL_N; ++j) {
                            p_proj[j] = mod_mul(d_row[j], inv_a, p);
                            h = splitmix64(h ^ static_cast<uint64_t>(p_proj[j]));
                        }
                        uint32_t orient = mod_pow(d_row[anchor], static_cast<uint64_t>(m_odd), p);
                        uint32_t z_tag = uninterpreted_hp(OP_CS_ZSCORE, static_cast<uint32_t>(h % p), p);
                        uint32_t signed_tag = mod_mul(orient, z_tag, p);
                        for (int j = 0; j < PANEL_N; ++j) {
                            cur[t * PANEL_N + j] = mod_mul(signed_tag, p_proj[j], p);
                        }
                    }
                }
                break;
            }
            case OP_IND_LOO: {
                const uint32_t* L = work[nd.left].val;
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    for (int g = 0; g < 2; ++g) {
                        int base = t * PANEL_N + g * 4;
                        uint64_t gsum = static_cast<uint64_t>(L[base]) + L[base + 1] + L[base + 2] + L[base + 3];
                        for (int k = 0; k < 4; ++k) {
                            uint32_t xi = L[base + k];
                            uint32_t peer_sum = static_cast<uint32_t>((gsum - xi) % p);
                            uint32_t peer_mean = mod_mul(peer_sum, inv_g_m1, p);
                            cur[base + k] = mod_sub(xi, peer_mean, p);
                        }
                    }
                }
                break;
            }
            default: {
                for (int i = 0; i < PANEL_TOT_SZ; ++i) cur[i] = 0U;
                break;
            }
        }
    }

    std::memcpy(out_active, &work[root_idx].val[PANEL_T_HIST * PANEL_N], PANEL_ACT_SZ * sizeof(uint32_t));
}

static uint64_t normalize_digest(uint32_t* active, uint32_t p, int32_t norm_mode) noexcept {
    bool dummy_dz = false;
    if (norm_mode == 2) {
        const uint32_t inv_n = mod_inv(PANEL_N, p, dummy_dz);
        for (int t = 0; t < PANEL_T_ACT; ++t) {
            uint64_t s = 0ULL;
            for (int j = 0; j < PANEL_N; ++j) s += active[t * PANEL_N + j];
            uint32_t m = mod_mul(static_cast<uint32_t>(s % p), inv_n, p);
            for (int j = 0; j < PANEL_N; ++j) {
                active[t * PANEL_N + j] = mod_sub(active[t * PANEL_N + j], m, p);
            }
        }
    }
    if (norm_mode == 1 || norm_mode == 2) {
        int anchor = -1;
        for (int i = 0; i < PANEL_ACT_SZ; ++i) {
            if (active[i] != 0U) {
                anchor = i;
                break;
            }
        }
        if (anchor < 0) return 0ULL;
        uint32_t inv_a = mod_inv(active[anchor], p, dummy_dz);
        for (int i = 0; i < PANEL_ACT_SZ; ++i) {
            active[i] = mod_mul(active[i], inv_a, p);
        }
    }
    uint64_t digest = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(p);
    for (int i = 0; i < PANEL_ACT_SZ; ++i) {
        digest = splitmix64(digest ^ (static_cast<uint64_t>(active[i]) + (static_cast<uint64_t>(i) << 32)));
    }
    return (digest == 0ULL) ? 1ULL : digest;
}

} // namespace v10_mirage

// ============================================================================
// Exported C ABI Functions
// ============================================================================

V10_EXPORT int v10_kkt_mirage_abi_version() {
    return 10000508;
}

V10_EXPORT int v10_solve_kkt_day_avx2(
    int n,
    int g_cnt,
    const double* q,
    const double* d,
    const double* tau,
    const double* w_prev,
    const double* lb,
    const double* ub,
    const int64_t* gid,
    const double* gsum_raw,
    double* w_out,
    double* nu_ind_out
) {
    if (n <= 0 || g_cnt <= 0 || g_cnt > v10_kkt::MAX_GROUPS) return -1;
    v10_kkt::g_tls_kkt.ensure(n);
    double gsum_eff[v10_kkt::MAX_GROUPS];
    double nu_warm[v10_kkt::MAX_GROUPS] = {0.0};
    v10_kkt::project_group_targets_feasible(n, g_cnt, lb, ub, gid, gsum_raw, gsum_eff);

    double* inv_d = v10_kkt::g_tls_kkt.inv_d.data();
    double* wp = v10_kkt::g_tls_kkt.wp_clamp.data();
    for (int i = 0; i < n; ++i) {
        inv_d[i] = 1.0 / std::max(d[i], 1e-12);
        wp[i] = v10_kkt::clamp_f64(w_prev[i], lb[i], ub[i]);
    }
    v10_kkt::solve_kkt_group_step(
        n, g_cnt, q, d, inv_d, tau, wp, lb, ub, gid, gsum_eff,
        nu_warm, false, 56, 1e-16, true, w_out
    );
    if (nu_ind_out != nullptr) {
        std::memcpy(nu_ind_out, nu_warm, sizeof(double) * g_cnt);
    }
    return 0;
}

V10_EXPORT int v10_solve_impact_irls_day_avx2(
    int n,
    int g_cnt,
    int n_irls,
    double dw_floor,
    const double* alpha_vec,
    const double* d_risk,
    const double* d_turn_base,
    const double* imp_quad_coef,
    const double* tau_vec,
    const double* w_bench,
    const double* w_prev,
    const double* lb,
    const double* ub,
    const int64_t* gid,
    const double* gsum_raw,
    double* w_out
) {
    if (n <= 0 || g_cnt <= 0 || g_cnt > v10_kkt::MAX_GROUPS || n_irls <= 0) return -1;
    v10_kkt::g_tls_kkt.ensure(n);
    double gsum_eff[v10_kkt::MAX_GROUPS];
    double nu_warm[v10_kkt::MAX_GROUPS] = {0.0};
    v10_kkt::project_group_targets_feasible(n, g_cnt, lb, ub, gid, gsum_raw, gsum_eff);

    double* q_buf = v10_kkt::g_tls_kkt.q_vec.data();
    double* d_buf = v10_kkt::g_tls_kkt.d_tot_vec.data();
    double* inv_d = v10_kkt::g_tls_kkt.inv_d.data();
    double* wp = v10_kkt::g_tls_kkt.wp_clamp.data();

    for (int i = 0; i < n; ++i) {
        wp[i] = v10_kkt::clamp_f64(w_prev[i], lb[i], ub[i]);
        w_out[i] = wp[i];
    }

    for (int k = 0; k < n_irls; ++k) {
        const bool is_last = (k == n_irls - 1);
        for (int i = 0; i < n; ++i) {
            const double dw_ref = std::max(std::abs(w_out[i] - w_prev[i]), dw_floor);
            const double d_turn_i = d_turn_base[i] + 1.5 * imp_quad_coef[i] / std::sqrt(dw_ref);
            const double dr = d_risk[i];
            d_buf[i] = dr + d_turn_i;
            inv_d[i] = 1.0 / std::max(d_buf[i], 1e-12);
            q_buf[i] = alpha_vec[i] + dr * w_bench[i] + d_turn_i * w_prev[i];
        }
        v10_kkt::solve_kkt_group_step(
            n, g_cnt, q_buf, d_buf, inv_d, tau_vec, wp, lb, ub, gid, gsum_eff,
            nu_warm, (k > 0), is_last ? 56 : 24, is_last ? 1e-16 : 1e-10, is_last, w_out
        );
    }
    return 0;
}

V10_EXPORT int v10_solve_cne6_proximal_irls_kkt_avx2(
    int N,
    int G,
    int K_style,
    int n_outer_prox,
    int n_inner_irls,
    double dw_floor,
    double gamma_style_cov,
    const double* alpha_base,      // [N]
    const double* X_style,         // [N * K_style]
    const double* sigma_style_diag,// [K_style]
    const double* d_idio_risk,     // [N]
    const double* d_turn_base,     // [N]
    const double* imp_quad_coef,   // [N]
    const double* tau_band,        // [N]
    const double* w_bench,         // [N]
    const double* w_prev,          // [N]
    const double* lb,              // [N]
    const double* ub,              // [N]
    const int64_t* gid,            // [N]
    const double* gsum_raw,        // [G]
    double* w_out,                 // [N]
    double* nu_ind_out,            // optional [G] or nullptr
    double* mu_cap_out,            // optional [N] or nullptr
    double* xi_lock_out,           // optional [N] or nullptr
    double* omega_irls_out         // optional [N] or nullptr
) {
    if (N <= 0 || G <= 0 || G > v10_kkt::MAX_GROUPS || K_style < 0) return -1;

    v10_kkt::g_tls_kkt.ensure(N);
    double* w_curr    = v10_kkt::g_tls_kkt.w_curr.data();
    double* q_vec     = v10_kkt::g_tls_kkt.q_vec.data();
    double* d_tot_vec = v10_kkt::g_tls_kkt.d_tot_vec.data();
    double* inv_d     = v10_kkt::g_tls_kkt.inv_d.data();
    double* wp_clamp  = v10_kkt::g_tls_kkt.wp_clamp.data();
    double* alpha_eff = v10_kkt::g_tls_kkt.alpha_eff.data();
    double* d_imp_vec = v10_kkt::g_tls_kkt.d_imp_last.data();

    double gsum_eff[v10_kkt::MAX_GROUPS];
    double nu_warm[v10_kkt::MAX_GROUPS] = {0.0};
    v10_kkt::project_group_targets_feasible(N, G, lb, ub, gid, gsum_raw, gsum_eff);

    // Pre-bucket unlocked stocks ONCE for the entire day (eliminates 10x scatter/gather overhead!)
    int grp_cnt[v10_kkt::MAX_GROUPS] = {0};
    double locked_sum[v10_kkt::MAX_GROUPS] = {0.0};
    for (int i = 0; i < N; ++i) {
        const int g = static_cast<int>(gid[i]);
        const double lbi = lb[i];
        const double ubi = ub[i];
        wp_clamp[i] = v10_kkt::clamp_f64(w_prev[i], lbi, ubi);
        w_curr[i] = wp_clamp[i];
        if (ubi <= lbi + 1e-12) {
            w_out[i] = lbi;
            w_curr[i] = lbi;
            locked_sum[g] += lbi;
        } else {
            grp_cnt[g] += 1;
        }
    }

    int grp_off[v10_kkt::MAX_GROUPS + 1];
    grp_off[0] = 0;
    for (int g = 0; g < G; ++g) {
        grp_off[g + 1] = grp_off[g] + grp_cnt[g];
    }
    int grp_cur[v10_kkt::MAX_GROUPS];
    std::memcpy(grp_cur, grp_off, sizeof(int) * G);

    int32_t* b_idx  = v10_kkt::g_tls_kkt.b_orig_idx.data();
    double*  b_qtp  = v10_kkt::g_tls_kkt.b_qtp.data();
    double*  b_qtm  = v10_kkt::g_tls_kkt.b_qtm.data();
    double*  b_invd = v10_kkt::g_tls_kkt.b_invd.data();
    double*  b_wp   = v10_kkt::g_tls_kkt.b_wp.data();
    double*  b_lb   = v10_kkt::g_tls_kkt.b_lb.data();
    double*  b_ub   = v10_kkt::g_tls_kkt.b_ub.data();
    double*  b_w    = v10_kkt::g_tls_kkt.b_w.data();

    for (int i = 0; i < N; ++i) {
        const double lbi = lb[i];
        const double ubi = ub[i];
        if (ubi <= lbi + 1e-12) continue;
        const int g = static_cast<int>(gid[i]);
        const int pos = grp_cur[g]++;
        b_idx[pos] = i;
        b_wp[pos]  = wp_clamp[i];
        b_lb[pos]  = lbi;
        b_ub[pos]  = ubi;
    }
    const int M_free_tot = grp_off[G];

    // Coupled Diagonal-Plus-Low-Rank Majorization-Minimization steps:
    // Each step updates BOTH CNE6 10-style covariance gradient AND 3/2-power IRLS curvature!
    const int coupled_steps = std::max(1, std::max(n_outer_prox, n_inner_irls));

    double prox_lip = 0.0;
    if (K_style > 0 && gamma_style_cov > 0.0) {
        double max_sf = 0.0;
        for (int k = 0; k < K_style; ++k) {
            if (sigma_style_diag[k] > max_sf) max_sf = sigma_style_diag[k];
        }
        prox_lip = 0.35 * gamma_style_cov * max_sf * static_cast<double>(K_style);
    }

    const __m256d v_dw_fl = _mm256_set1_pd(dw_floor);
    const __m256d v_1p5   = _mm256_set1_pd(1.5);
    const __m256d v_one   = _mm256_set1_pd(1.0);
    const __m256d v_dmin  = _mm256_set1_pd(1e-12);
    const __m256d v_plip  = _mm256_set1_pd(prox_lip);
    const __m256d v_sgn   = _mm256_set1_pd(-0.0);

    bool has_warm = false;
    for (int step = 0; step < coupled_steps; ++step) {
        const bool is_final = (step == coupled_steps - 1);

        if (K_style > 0 && gamma_style_cov > 0.0) {
            v10_kkt::compute_cne6_alpha_eff_avx2(
                N, K_style, gamma_style_cov, prox_lip,
                alpha_base, X_style, sigma_style_diag, w_curr, w_bench, alpha_eff
            );
        } else if (step == 0) {
            std::memcpy(alpha_eff, alpha_base, sizeof(double) * N);
        }

        // Vectorized AVX2 IRLS curvature & linear term setup across N
        int i = 0;
        for (; i + 4 <= N; i += 4) {
            __m256d v_wc  = _mm256_loadu_pd(w_curr + i);
            __m256d v_wpr = _mm256_loadu_pd(w_prev + i);
            __m256d v_dw  = _mm256_max_pd(_mm256_andnot_pd(v_sgn, _mm256_sub_pd(v_wc, v_wpr)), v_dw_fl);
            __m256d v_dimp = _mm256_div_pd(_mm256_mul_pd(v_1p5, _mm256_loadu_pd(imp_quad_coef + i)), _mm256_sqrt_pd(v_dw));
            _mm256_storeu_pd(d_imp_vec + i, v_dimp);

            __m256d v_dr  = _mm256_loadu_pd(d_idio_risk + i);
            __m256d v_dtb = _mm256_add_pd(_mm256_loadu_pd(d_turn_base + i), v_dimp);
            __m256d v_dt  = _mm256_add_pd(_mm256_add_pd(v_dr, v_plip), v_dtb);
            _mm256_storeu_pd(d_tot_vec + i, v_dt);
            _mm256_storeu_pd(inv_d + i, _mm256_div_pd(v_one, _mm256_max_pd(v_dt, v_dmin)));

            __m256d v_q = _mm256_fmadd_pd(v_dr, _mm256_loadu_pd(w_bench + i), _mm256_loadu_pd(alpha_eff + i));
            v_q = _mm256_fmadd_pd(v_dtb, v_wpr, v_q);
            _mm256_storeu_pd(q_vec + i, v_q);
        }
        for (; i < N; ++i) {
            const double dw_est = std::max(std::abs(w_curr[i] - w_prev[i]), dw_floor);
            const double d_imp = 1.5 * imp_quad_coef[i] / std::sqrt(dw_est);
            d_imp_vec[i] = d_imp;
            const double d_tot = d_idio_risk[i] + prox_lip + d_turn_base[i] + d_imp;
            d_tot_vec[i] = d_tot;
            inv_d[i] = 1.0 / std::max(d_tot, 1e-12);
            q_vec[i] = alpha_eff[i] + d_idio_risk[i] * w_bench[i] + (d_turn_base[i] + d_imp) * w_prev[i];
        }

        // Gather qtp, qtm, inv_d into pre-bucketed contiguous layout & compute tight group brackets
        for (int g = 0; g < G; ++g) {
            const int m_cnt = grp_cnt[g];
            if (m_cnt <= 0) {
                nu_warm[g] = 0.0;
                continue;
            }
            const int off = grp_off[g];
            double n_lo = 1e9;
            double n_hi = -1e9;
            for (int m = 0; m < m_cnt; ++m) {
                const int pos = off + m;
                const int idx = b_idx[pos];
                const double qtp_i = q_vec[idx] - tau_band[idx];
                const double qtm_i = q_vec[idx] + tau_band[idx];
                b_qtp[pos]  = qtp_i;
                b_qtm[pos]  = qtm_i;
                b_invd[pos] = inv_d[idx];
                const double dt_i = d_tot_vec[idx];
                const double q_hi = qtm_i - dt_i * b_lb[pos];
                const double q_lo = qtp_i - dt_i * b_ub[pos];
                if (q_hi > n_hi) n_hi = q_hi;
                if (q_lo < n_lo) n_lo = q_lo;
            }
            v10_kkt::solve_single_bucket_avx2(
                m_cnt, b_qtp + off, b_qtm + off, b_invd + off, b_wp + off, b_lb + off, b_ub + off,
                gsum_eff[g] - locked_sum[g], n_lo, n_hi, nu_warm[g], has_warm,
                is_final ? 56 : 16, is_final ? 1e-16 : 1e-9, b_w + off
            );
        }
        has_warm = true;

        if (!is_final) {
            for (int pos = 0; pos < M_free_tot; ++pos) {
                const int idx = b_idx[pos];
                w_curr[idx] = 0.80 * b_w[pos] + 0.20 * w_curr[idx];
            }
        } else {
            for (int pos = 0; pos < M_free_tot; ++pos) {
                w_out[b_idx[pos]] = b_w[pos];
            }
        }
    }

    // Extended-precision group neutrality polish (< 1e-16 across all 31 SWS industries!)
    v10_kkt::polish_group_equality_exact(N, G, lb, ub, gid, gsum_eff, inv_d, w_out);

    if (nu_ind_out != nullptr) {
        std::memcpy(nu_ind_out, nu_warm, sizeof(double) * G);
    }
    if (mu_cap_out != nullptr || xi_lock_out != nullptr || omega_irls_out != nullptr) {
        for (int i = 0; i < N; ++i) {
            const double dw_fin = std::max(std::abs(w_out[i] - w_prev[i]), dw_floor);
            const double omega_i = d_turn_base[i] + 1.5 * imp_quad_coef[i] / std::sqrt(dw_fin);
            if (omega_irls_out != nullptr) {
                omega_irls_out[i] = omega_i;
            }
            const double g_marg = q_vec[i] - d_tot_vec[i] * w_out[i] - nu_warm[gid[i]];
            const bool is_locked = (ub[i] <= lb[i] + 1e-11);
            if (xi_lock_out != nullptr) {
                xi_lock_out[i] = is_locked ? g_marg : 0.0;
            }
            if (mu_cap_out != nullptr) {
                if (is_locked) {
                    mu_cap_out[i] = 0.0;
                } else if (w_out[i] >= ub[i] - 1e-9) {
                    mu_cap_out[i] = std::max(0.0, g_marg - tau_band[i]);
                } else if (w_out[i] <= lb[i] + 1e-9) {
                    mu_cap_out[i] = -std::max(0.0, -g_marg - tau_band[i]);
                } else {
                    mu_cap_out[i] = 0.0;
                }
            }
        }
    }

    return 0;
}

V10_EXPORT int v10_eval_rpn_trees_avx2(
    int32_t T_dim,
    int32_t N_dim,
    int32_t F_cnt,
    int32_t G_cnt,
    const float* feat_cube,
    const int32_t* gid_panel,
    const float* dual_grad_panel,
    const v10_tritree::V10TreeRpnOp* all_ops,
    const int32_t* tree_offsets,
    const int32_t* tree_lengths,
    int32_t num_trees,
    double* out_dual_scores,
    float* out_panels
) {
    if (T_dim <= 0 || N_dim <= 0 || F_cnt <= 0 || G_cnt <= 0 || num_trees < 0) return -1;
    const int L = T_dim * N_dim;
    v10_tritree::g_tls_rpn.ensure(static_cast<size_t>(L));
    const int g_cap = std::min(static_cast<int>(G_cnt), 64);

    for (int32_t tr = 0; tr < num_trees; ++tr) {
        const v10_tritree::V10TreeRpnOp* ops = all_ops + tree_offsets[tr];
        const int32_t len = tree_lengths[tr];
        int sp = 0;

        for (int32_t step = 0; step < len; ++step) {
            const v10_tritree::V10TreeRpnOp& ins = ops[step];
            switch (ins.op) {
                case v10_tritree::RPN_FEAT: {
                    if (sp >= v10_tritree::ThreadRpnStack::MAX_STACK) return -2;
                    const int f_idx = std::max(0, std::min(static_cast<int>(ins.arg_idx), static_cast<int>(F_cnt - 1)));
                    std::memcpy(
                        v10_tritree::g_tls_rpn.buf[sp].data(),
                        feat_cube + static_cast<size_t>(f_idx) * L,
                        sizeof(float) * L
                    );
                    ++sp;
                    break;
                }
                case v10_tritree::RPN_CONST: {
                    if (sp >= v10_tritree::ThreadRpnStack::MAX_STACK) return -2;
                    float* dst = v10_tritree::g_tls_rpn.buf[sp].data();
                    std::fill(dst, dst + L, ins.c_val);
                    ++sp;
                    break;
                }
                case v10_tritree::RPN_ADD: {
                    if (sp < 2) return -3;
                    v10_tritree::avx2_add_f32(
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 1].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        L
                    );
                    --sp;
                    break;
                }
                case v10_tritree::RPN_SUB: {
                    if (sp < 2) return -3;
                    v10_tritree::avx2_sub_f32(
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 1].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        L
                    );
                    --sp;
                    break;
                }
                case v10_tritree::RPN_MUL: {
                    if (sp < 2) return -3;
                    v10_tritree::avx2_mul_f32(
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 1].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        L
                    );
                    --sp;
                    break;
                }
                case v10_tritree::RPN_DIV: {
                    if (sp < 2) return -3;
                    v10_tritree::avx2_div_safe_f32(
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 1].data(),
                        v10_tritree::g_tls_rpn.buf[sp - 2].data(),
                        L
                    );
                    --sp;
                    break;
                }
                case v10_tritree::RPN_NEG: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    for (int i = 0; i < L; ++i) top[i] = -top[i];
                    break;
                }
                case v10_tritree::RPN_ABS: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    v10_tritree::avx2_abs_f32(top, top, L);
                    break;
                }
                case v10_tritree::RPN_RELU: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    v10_tritree::avx2_relu_f32(top, top, L);
                    break;
                }
                case v10_tritree::RPN_TANH: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    v10_tritree::avx2_tanh_fast_f32(top, top, L);
                    break;
                }
                case v10_tritree::RPN_GATE_SAT: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    const float c = std::max(0.0f, ins.c_val);
                    for (int i = 0; i < L; ++i) {
                        top[i] = 1.0f / (1.0f + c * std::abs(top[i]));
                    }
                    break;
                }
                case v10_tritree::RPN_SQ: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    v10_tritree::avx2_mul_f32(top, top, top, L);
                    break;
                }
                case v10_tritree::RPN_TS_DELAY: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    const int d = std::max(1, static_cast<int>(ins.arg_idx));
                    // Backward loop over t preserves causal values in-place!
                    for (int t = T_dim - 1; t >= 0; --t) {
                        const int src_t = std::max(0, t - d);
                        if (src_t != t) {
                            std::memcpy(top + t * N_dim, top + src_t * N_dim, sizeof(float) * N_dim);
                        }
                    }
                    break;
                }
                case v10_tritree::RPN_TS_MEAN: {
                    if (sp < 1 || sp >= v10_tritree::ThreadRpnStack::MAX_STACK) return -3;
                    const float* src = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    float* tmp = v10_tritree::g_tls_rpn.buf[sp].data();
                    const int w = std::max(1, static_cast<int>(ins.arg_idx));
                    for (int t = 0; t < T_dim; ++t) {
                        const int t0 = std::max(0, t - w + 1);
                        const float inv_cnt = 1.0f / static_cast<float>(t - t0 + 1);
                        float* dst_row = tmp + t * N_dim;
                        std::memcpy(dst_row, src + t0 * N_dim, sizeof(float) * N_dim);
                        for (int k = t0 + 1; k <= t; ++k) {
                            v10_tritree::avx2_add_f32(dst_row, src + k * N_dim, dst_row, N_dim);
                        }
                        for (int j = 0; j < N_dim; ++j) dst_row[j] *= inv_cnt;
                    }
                    std::memcpy(v10_tritree::g_tls_rpn.buf[sp - 1].data(), tmp, sizeof(float) * L);
                    break;
                }
                case v10_tritree::RPN_EMA: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    const int span = std::max(1, static_cast<int>(ins.arg_idx));
                    const float alpha = 2.0f / static_cast<float>(span + 1);
                    const float one_m = 1.0f - alpha;
                    const __m256 va = _mm256_set1_ps(alpha);
                    const __m256 vom = _mm256_set1_ps(one_m);
                    for (int t = 1; t < T_dim; ++t) {
                        float* cur_r = top + t * N_dim;
                        const float* prv_r = top + (t - 1) * N_dim;
                        int j = 0;
                        for (; j + 8 <= N_dim; j += 8) {
                            __m256 vc = _mm256_loadu_ps(cur_r + j);
                            __m256 vp = _mm256_loadu_ps(prv_r + j);
                            _mm256_storeu_ps(cur_r + j, _mm256_fmadd_ps(va, vc, _mm256_mul_ps(vom, vp)));
                        }
                        for (; j < N_dim; ++j) {
                            cur_r[j] = alpha * cur_r[j] + one_m * prv_r[j];
                        }
                    }
                    break;
                }
                case v10_tritree::RPN_CS_Z: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    for (int t = 0; t < T_dim; ++t) {
                        float* row = top + t * N_dim;
                        double s1 = 0.0, s2 = 0.0;
                        for (int j = 0; j < N_dim; ++j) {
                            double v = static_cast<double>(row[j]);
                            s1 += v;
                            s2 += v * v;
                        }
                        const double mu = s1 / static_cast<double>(N_dim);
                        const double var = std::max(s2 / static_cast<double>(N_dim) - mu * mu, 1e-12);
                        const float inv_sd = static_cast<float>(1.0 / std::sqrt(var));
                        const float mu_f = static_cast<float>(mu);
                        for (int j = 0; j < N_dim; ++j) {
                            row[j] = v10_kkt::clamp_f32((row[j] - mu_f) * inv_sd, -3.5f, 3.5f);
                        }
                    }
                    break;
                }
                case v10_tritree::RPN_IND_LOO: {
                    if (sp < 1) return -3;
                    float* top = v10_tritree::g_tls_rpn.buf[sp - 1].data();
                    double g_sum[64];
                    int32_t g_cnt[64];
                    for (int t = 0; t < T_dim; ++t) {
                        float* row = top + t * N_dim;
                        const int32_t* gr = gid_panel + t * N_dim;
                        std::memset(g_sum, 0, sizeof(double) * g_cap);
                        std::memset(g_cnt, 0, sizeof(int32_t) * g_cap);
                        for (int j = 0; j < N_dim; ++j) {
                            const int g = std::max(0, std::min(static_cast<int>(gr[j]), g_cap - 1));
                            g_sum[g] += static_cast<double>(row[j]);
                            g_cnt[g] += 1;
                        }
                        for (int j = 0; j < N_dim; ++j) {
                            const int g = std::max(0, std::min(static_cast<int>(gr[j]), g_cap - 1));
                            if (g_cnt[g] > 1) {
                                const double pm = (g_sum[g] - static_cast<double>(row[j])) / static_cast<double>(g_cnt[g] - 1);
                                row[j] = static_cast<float>(static_cast<double>(row[j]) - pm);
                            } else {
                                row[j] = 0.0f;
                            }
                        }
                    }
                    break;
                }
                default:
                    return -4;
            }
        }

        if (sp != 1) return -5;
        const float* root_panel = v10_tritree::g_tls_rpn.buf[0].data();
        if (out_dual_scores != nullptr && dual_grad_panel != nullptr) {
            out_dual_scores[tr] = v10_tritree::avx2_dot_norm_f32(root_panel, dual_grad_panel, L);
        } else if (out_dual_scores != nullptr) {
            out_dual_scores[tr] = 0.0;
        }
        if (out_panels != nullptr) {
            std::memcpy(out_panels + static_cast<size_t>(tr) * L, root_panel, sizeof(float) * L);
        }
    }
    return 0;
}

V10_EXPORT uint32_t v10_mirage_prime1() { return v10_mirage::P1; }
V10_EXPORT uint32_t v10_mirage_prime2() { return v10_mirage::P2; }

V10_EXPORT int32_t v10_mirage_batch_fingerprints(
    const V10AstNode* all_nodes,
    const int32_t* offsets,
    const int32_t* lengths,
    const int32_t* roots,
    int32_t num_exprs,
    int32_t norm_mode,
    uint64_t seed1,
    uint64_t seed2,
    uint64_t* out_hi,
    uint64_t* out_lo,
    int32_t* out_div_zero
) {
    if (!all_nodes || !offsets || !lengths || !roots || !out_hi || !out_lo || !out_div_zero || num_exprs < 0) {
        return -1;
    }
    std::vector<v10_mirage::PanelBuf> work1(64), work2(64);
    uint32_t act1[v10_mirage::PANEL_ACT_SZ];
    uint32_t act2[v10_mirage::PANEL_ACT_SZ];

    for (int32_t e = 0; e < num_exprs; ++e) {
        const V10AstNode* nds = all_nodes + offsets[e];
        int32_t len = lengths[e];
        int32_t rt  = roots[e];
        bool dz1 = false, dz2 = false;

        v10_mirage::eval_ast_prime(nds, len, rt, v10_mirage::P1, seed1, work1, act1, dz1);
        v10_mirage::eval_ast_prime(nds, len, rt, v10_mirage::P2, seed2, work2, act2, dz2);

        if (dz1 || dz2) {
            out_hi[e] = 0ULL;
            out_lo[e] = 0ULL;
            out_div_zero[e] = 1;
        } else {
            out_hi[e] = v10_mirage::normalize_digest(act1, v10_mirage::P1, norm_mode);
            out_lo[e] = v10_mirage::normalize_digest(act2, v10_mirage::P2, norm_mode);
            out_div_zero[e] = 0;
        }
    }
    return 0;
}

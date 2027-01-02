// Strict IEEE-754 C++ kernel for Experiment R-J25:
// Compact O(log M) Carry-Coupled Bit-Oscillator Multiplication on Living Foundation.CLR + R-J23 Reset.
// Zero neural networks, zero training, pure coupled-oscillator physics.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <thread>
#include <vector>

namespace {

inline double r0_bessel(double K) {
    if (K <= 1e-14) return 0.0;
    // 18-stage Gauss CF (<= 6.7e-16 across [0, 10], exact match to R-J21..R-J23)
    const double invK = 1.0 / K;
    double cf = 0.0;
    for (int m = 18; m >= 1; --m) {
        cf = 1.0 / (2.0 * static_cast<double>(m) * invK + cf);
    }
    return cf;
}

}  // namespace

extern "C" {

// Mode codes:
//   0 = frozen_K
//   1 = living_no_reset
//   2 = living_reset (R-J23 uniform K <- K* every reset_every steps)
//   3 = living_mem_dual (CLR ridge-melting on bits/carries + self-amplifying clause pressure on Kcol)
//   4 = living_reset_free_carry (carry_w = 0 ablation testing fractional-carry parity leakage)
//
// Deterministic SplitMix64 + Box-Muller PRNG seeded identically per (noise_seed, b)
// inside both C++ and the pure-Python reference so all modes share bit-identical thermal draws.
static inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double u01_from_u64(uint64_t x) {
    // Open interval (0, 1) strictly positive for log()
    return (static_cast<double>(x >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline void box_muller(uint64_t &state, double &z0, double &z1) {
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    double u1 = u01_from_u64(splitmix64(state));
    double u2 = u01_from_u64(splitmix64(state));
    double r = std::sqrt(-2.0 * std::log(u1));
    double ang = TWO_PI * u2;
    z0 = r * std::cos(ang);
    z1 = r * std::sin(ang);
}

void simulate_bit_oscillators_batch(
    uint64_t M_val,
    int n,
    int B,
    int mode,
    int n_steps,
    int reset_every,
    double dt,
    double eta_x,
    double eta_c,
    double eta_K,
    double r_eff,
    double kstar,
    double bit_w,
    double carry_w,
    double col_w,
    double noise_amp,
    uint64_t noise_seed,
    const double *th_p0,   // (B, n)
    const double *th_q0,   // (B, n)
    const double *c0,      // (B, 2n - 1)
    // Outputs:
    int32_t *out_solved,       // (B,) 0 or 1
    uint64_t *out_factor,      // (B,) min(p, q) if solved else 0
    int32_t *out_final_res_l1, // (B,) sum |Delta_t| on rounded final bits & carries
    int32_t *out_final_ham,    // (B,) popcount((p*q) ^ M) on final bits
    double *out_k_col_min_pre, // scalar
    double *out_k_bit_min_pre, // scalar
    double *out_k_col_mean_end,// scalar
    double *out_k_bit_mean_pre // scalar
) {
    constexpr double PI = 3.1415926535897932384626433832795;
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    constexpr double K_FLOOR = 1e-6;

    const int n_cols = 2 * n;
    const int n_carries = 2 * n - 1;
    const double eff_carry_w = (mode == 4) ? 0.0 : carry_w;
    const bool is_living = (mode == 1 || mode == 2 || mode == 3 || mode == 4);
    const bool do_reset = (mode == 2 || mode == 4);
    const bool mem_dual = (mode == 3);

    std::vector<double> m_bits(n_cols);
    for (int t = 0; t < n_cols; ++t) {
        m_bits[t] = static_cast<double>((M_val >> t) & 1ULL);
    }

    double global_kcol_min_pre = kstar;
    double global_kbit_min_pre = kstar;
    double sum_kcol_end = 0.0;
    double sum_kbit_pre = 0.0;
    int64_t cnt_kbit_pre = 0;

    const double sqrt_dt = std::sqrt(dt);

    // Precompute deterministic step schedules outside the trajectory loop
    std::vector<double> sig_sched(n_steps), s2_sched(n_steps), qramp_sched(n_steps), T_sched(n_steps);
    for (int s = 0; s < n_steps; ++s) {
        const double frac = (n_steps > 1) ? (static_cast<double>(s) / static_cast<double>(n_steps - 1)) : 0.0;
        sig_sched[s] = 2.0 * std::pow(0.35 / 2.0, frac);
        s2_sched[s] = sig_sched[s] * sig_sched[s];
        qramp_sched[s] = 0.5 + 1.0 * frac;
        T_sched[s] = noise_amp * (1.0 - 0.85 * frac);
    }

    // Per-trajectory diagnostic accumulators for 100% bit-exact deterministic reduction across threads
    std::vector<double> b_kcol_min_pre(B, kstar);
    std::vector<double> b_kbit_min_pre(B, kstar);
    std::vector<double> b_sum_kcol_end(B, 0.0);
    std::vector<double> b_sum_kbit_pre(B, 0.0);

    auto worker = [&](int b_start, int b_end) {
        std::vector<double> th_p(n), th_q(n), c(n_carries);
        std::vector<double> Kp(n), Kq(n), Kc(n_carries), Kcol(n_cols);
        std::vector<double> bp(n), bq(n), dbp(n), dbq(n);
        std::vector<double> Delta(n_cols), c_col(n_cols), wcol(n_cols);
        std::vector<double> gp(n), gq(n), gc(n_carries);

        for (int b = b_start; b < b_end; ++b) {
            for (int i = 0; i < n; ++i) {
                th_p[i] = th_p0[b * n + i];
                th_q[i] = th_q0[b * n + i];
                Kp[i] = kstar;
                Kq[i] = kstar;
            }
            th_p[0] = PI;
            th_p[n - 1] = PI;
            th_q[0] = PI;
            th_q[n - 1] = PI;

            for (int u = 0; u < n_carries; ++u) {
                c[u] = c0[b * n_carries + u];
                Kc[u] = kstar;
            }
            for (int t = 0; t < n_cols; ++t) {
                Kcol[t] = kstar;
            }

            uint64_t seed_tmp = noise_seed;
            uint64_t base_state = splitmix64(seed_tmp);
            uint64_t rng_state = base_state + (static_cast<uint64_t>(b) * 0x0001000000000001ULL) * 0x9e3779b97f4a7c15ULL;
            int32_t solved = 0;
            uint64_t fac_found = 0;
            double local_kcol_min = 1e30;
            double local_kbit_min = 1e30;
            double local_kbit_sum = 0.0;

            auto check_sol = [&]() {
                uint64_t pv = 0, qv = 0;
                for (int i = 0; i < n; ++i) {
                    int bi = (i == 0 || i == n - 1) ? 1 : ((0.5 * (1.0 - std::cos(th_p[i])) >= 0.5) ? 1 : 0);
                    int bj = (i == 0 || i == n - 1) ? 1 : ((0.5 * (1.0 - std::cos(th_q[i])) >= 0.5) ? 1 : 0);
                    if (bi) pv |= (1ULL << i);
                    if (bj) qv |= (1ULL << i);
                }
                if (pv > 1ULL && qv > 1ULL && pv * qv == M_val) {
                    if (!solved) {
                        solved = 1;
                        fac_found = (pv < qv) ? pv : qv;
                    }
                }
            };

            for (int s = 0; s < n_steps; ++s) {
                const double sigma = sig_sched[s];
                const double s2 = s2_sched[s];
                const double q_ramp = qramp_sched[s];
                const double T_noise = T_sched[s];

                for (int i = 0; i < n; ++i) {
                    const double cp = std::cos(th_p[i]);
                    const double sp = std::sin(th_p[i]);
                    const double cq = std::cos(th_q[i]);
                    const double sq = std::sin(th_q[i]);
                    bp[i] = 0.5 * (1.0 - cp);
                    bq[i] = 0.5 * (1.0 - cq);
                    dbp[i] = 0.5 * sp;
                    dbq[i] = 0.5 * sq;
                    gp[i] = -q_ramp * bit_w * 4.0 * Kp[i] * sp * cp;
                    gq[i] = -q_ramp * bit_w * 4.0 * Kq[i] * sq * cq;
                }
                for (int u = 0; u < n_carries; ++u) {
                    gc[u] = (eff_carry_w > 0.0)
                        ? (-q_ramp * eff_carry_w * TWO_PI * Kc[u] * std::sin(TWO_PI * c[u]))
                        : 0.0;
                }

                for (int t = 0; t < n_cols; ++t) {
                    double S_t = 0.0;
                    const int i_lo = std::max(0, t - (n - 1));
                    const int i_hi = std::min(n - 1, t);
                    for (int i = i_lo; i <= i_hi; ++i) {
                        S_t += bp[i] * bq[t - i];
                    }
                    const double c_in = (t >= 1) ? c[t - 1] : 0.0;
                    const double c_out = (t < n_carries) ? c[t] : 0.0;
                    const double d = S_t + c_in - m_bits[t] - 2.0 * c_out;
                    Delta[t] = d;
                    const double d2 = d * d;
                    c_col[t] = (s2 - d2) / (s2 + d2);

                    const double ad = std::abs(d);
                    const double se = (0.5 * ad > sigma) ? (0.5 * ad) : sigma;
                    const double se2 = se * se;
                    const double de = se2 + d2;
                    const double dcol_dd = -4.0 * se2 * d / (de * de);
                    const double wt = col_w * Kcol[t] * dcol_dd;
                    wcol[t] = wt;

                    for (int i = i_lo; i <= i_hi; ++i) {
                        const int j = t - i;
                        gp[i] += wt * (dbp[i] * bq[j]);
                        gq[j] += wt * (bp[i] * dbq[j]);
                    }
                    if (t >= 1) gc[t - 1] += wt;
                    if (t < n_carries) gc[t] -= 2.0 * wt;
                }

                gp[0] = 0.0;
                gp[n - 1] = 0.0;
                gq[0] = 0.0;
                gq[n - 1] = 0.0;

                double gn2 = 0.0;
                for (int i = 1; i < n - 1; ++i) gn2 += gp[i] * gp[i] + gq[i] * gq[i];
                for (int u = 0; u < n_carries; ++u) gn2 += gc[u] * gc[u];
                const double gn = std::sqrt((gn2 > 1e-12) ? gn2 : 1e-12);
                const double sc = (gn > 25.0) ? (25.0 / gn) : 1.0;

                for (int i = 1; i < n - 1; ++i) {
                    double z0 = 0.0, z1 = 0.0;
                    if (T_noise > 0.0) box_muller(rng_state, z0, z1);
                    th_p[i] += dt * eta_x * (gp[i] * sc) + sqrt_dt * T_noise * z0;
                    th_q[i] += dt * eta_x * (gq[i] * sc) + sqrt_dt * T_noise * z1;
                }
                for (int u = 0; u < n_carries; ++u) {
                    double z0 = 0.0, z1 = 0.0;
                    if (T_noise > 0.0 && (u % 2 == 0)) {
                        box_muller(rng_state, z0, z1);
                        double c_next = c[u] + dt * eta_c * (gc[u] * sc) + sqrt_dt * (0.5 * T_noise) * z0;
                        c[u] = std::max(-0.5, std::min(static_cast<double>(n) + 0.5, c_next));
                        if (u + 1 < n_carries) {
                            double c_next1 = c[u + 1] + dt * eta_c * (gc[u + 1] * sc) + sqrt_dt * (0.5 * T_noise) * z1;
                            c[u + 1] = std::max(-0.5, std::min(static_cast<double>(n) + 0.5, c_next1));
                        }
                    } else if (T_noise <= 0.0) {
                        double c_next = c[u] + dt * eta_c * (gc[u] * sc);
                        c[u] = std::max(-0.5, std::min(static_cast<double>(n) + 0.5, c_next));
                    }
                }

                if (is_living) {
                    for (int i = 1; i < n - 1; ++i) {
                        const double cp2 = std::cos(th_p[i]);
                        const double cq2 = std::cos(th_q[i]);
                        const double cbp = 2.0 * cp2 * cp2 - 1.0;
                        const double cbq = 2.0 * cq2 * cq2 - 1.0;
                        Kp[i] = std::max(K_FLOOR, Kp[i] + dt * eta_K * (cbp * r0_bessel(Kp[i]) - 2.0 * Kp[i] / r_eff));
                        Kq[i] = std::max(K_FLOOR, Kq[i] + dt * eta_K * (cbq * r0_bessel(Kq[i]) - 2.0 * Kq[i] / r_eff));
                    }
                    if (eff_carry_w > 0.0) {
                        for (int u = 0; u < n_carries; ++u) {
                            const double ccc = std::cos(TWO_PI * c[u]);
                            Kc[u] = std::max(K_FLOOR, Kc[u] + dt * eta_K * (ccc * r0_bessel(Kc[u]) - 2.0 * Kc[u] / r_eff));
                        }
                    }
                    if (!mem_dual) {
                        for (int t = 0; t < n_cols; ++t) {
                            Kcol[t] = std::max(K_FLOOR, Kcol[t] + dt * eta_K * (c_col[t] * r0_bessel(Kcol[t]) - 2.0 * Kcol[t] / r_eff));
                        }
                    } else {
                        for (int t = 0; t < n_cols; ++t) {
                            const double viol = 0.5 * (1.0 - c_col[t]);
                            const double kn = Kcol[t] + dt * eta_K * (4.0 * viol * kstar - 0.6 * (Kcol[t] - kstar));
                            Kcol[t] = std::max(0.5 * kstar, std::min(8.0 * kstar, kn));
                        }
                    }

                    if (s == reset_every - 1) {
                        for (int t = 0; t < n_cols; ++t) {
                            if (Kcol[t] < local_kcol_min) local_kcol_min = Kcol[t];
                        }
                        for (int i = 1; i < n - 1; ++i) {
                            if (Kp[i] < local_kbit_min) local_kbit_min = Kp[i];
                            if (Kq[i] < local_kbit_min) local_kbit_min = Kq[i];
                            local_kbit_sum += Kp[i] + Kq[i];
                        }
                    }

                    if (do_reset && reset_every > 0 && ((s + 1) % reset_every == 0) && (s + 1) < n_steps) {
                        for (int i = 0; i < n; ++i) {
                            Kp[i] = kstar;
                            Kq[i] = kstar;
                        }
                        for (int u = 0; u < n_carries; ++u) Kc[u] = kstar;
                        for (int t = 0; t < n_cols; ++t) Kcol[t] = kstar;
                    }
                } else if (s == reset_every - 1) {
                    for (int t = 0; t < n_cols; ++t) {
                        if (Kcol[t] < local_kcol_min) local_kcol_min = Kcol[t];
                    }
                    for (int i = 1; i < n - 1; ++i) {
                        if (Kp[i] < local_kbit_min) local_kbit_min = Kp[i];
                        if (Kq[i] < local_kbit_min) local_kbit_min = Kq[i];
                        local_kbit_sum += Kp[i] + Kq[i];
                    }
                }

                if (((s + 1) % 20 == 0) || (s == n_steps - 1)) {
                    check_sol();
                }
            }

            uint64_t pv = 0, qv = 0;
            std::vector<int> bp_i(n), bq_i(n), c_i(n_carries);
            for (int i = 0; i < n; ++i) {
                bp_i[i] = (i == 0 || i == n - 1) ? 1 : ((0.5 * (1.0 - std::cos(th_p[i])) >= 0.5) ? 1 : 0);
                bq_i[i] = (i == 0 || i == n - 1) ? 1 : ((0.5 * (1.0 - std::cos(th_q[i])) >= 0.5) ? 1 : 0);
                if (bp_i[i]) pv |= (1ULL << i);
                if (bq_i[i]) qv |= (1ULL << i);
            }
            for (int u = 0; u < n_carries; ++u) {
                c_i[u] = static_cast<int>(std::llround(c[u]));
            }
            int32_t res_l1 = 0;
            for (int t = 0; t < n_cols; ++t) {
                int S_t = 0;
                const int i_lo = std::max(0, t - (n - 1));
                const int i_hi = std::min(n - 1, t);
                for (int i = i_lo; i <= i_hi; ++i) S_t += bp_i[i] * bq_i[t - i];
                int c_in = (t >= 1) ? c_i[t - 1] : 0;
                int c_out = (t < n_carries) ? c_i[t] : 0;
                int m_t = static_cast<int>((M_val >> t) & 1ULL);
                res_l1 += std::abs(S_t + c_in - m_t - 2 * c_out);
            }
            uint64_t x = (pv * qv) ^ M_val;
            int32_t ham = 0;
            while (x) {
                ham += static_cast<int32_t>(x & 1ULL);
                x >>= 1;
            }
            double local_kcol_sum = 0.0;
            for (int t = 0; t < n_cols; ++t) local_kcol_sum += Kcol[t];

            out_solved[b] = solved;
            out_factor[b] = fac_found;
            out_final_res_l1[b] = res_l1;
            out_final_ham[b] = ham;
            b_kcol_min_pre[b] = local_kcol_min;
            b_kbit_min_pre[b] = local_kbit_min;
            b_sum_kcol_end[b] = local_kcol_sum;
            b_sum_kbit_pre[b] = local_kbit_sum;
        }
    };

    const int n_threads = (B >= 64) ? 4 : 1;
    if (n_threads == 1) {
        worker(0, B);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (int tid = 0; tid < n_threads; ++tid) {
            const int b0 = (tid * B) / n_threads;
            const int b1 = ((tid + 1) * B) / n_threads;
            threads.emplace_back(worker, b0, b1);
        }
        for (auto &th : threads) th.join();
    }

    // Strict ordered deterministic reduction over b = 0..B-1 (0.0 diff vs single-threaded!)
    const bool has_pre_snap = (reset_every >= 1 && reset_every <= n_steps);
    global_kcol_min_pre = has_pre_snap ? 1e30 : kstar;
    global_kbit_min_pre = has_pre_snap ? 1e30 : kstar;
    for (int b = 0; b < B; ++b) {
        if (has_pre_snap) {
            if (b_kcol_min_pre[b] < global_kcol_min_pre) global_kcol_min_pre = b_kcol_min_pre[b];
            if (b_kbit_min_pre[b] < global_kbit_min_pre) global_kbit_min_pre = b_kbit_min_pre[b];
            sum_kbit_pre += b_sum_kbit_pre[b];
            cnt_kbit_pre += 2 * (n - 2);
        }
        sum_kcol_end += b_sum_kcol_end[b];
    }

    *out_k_col_min_pre = global_kcol_min_pre;
    *out_k_bit_min_pre = global_kbit_min_pre;
    *out_k_col_mean_end = sum_kcol_end / static_cast<double>(B * n_cols);
    *out_k_bit_mean_pre = (cnt_kbit_pre > 0) ? (sum_kbit_pre / static_cast<double>(cnt_kbit_pre)) : kstar;
}

}  // extern "C"

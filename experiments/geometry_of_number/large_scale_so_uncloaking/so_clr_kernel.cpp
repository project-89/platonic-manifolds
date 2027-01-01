// Strict IEEE-754 (-O3 -std=c++17 -ffp-contract=off) Riemannian SO(D) + Foundation.CLR CSR kernel
// for Experiment R-J22.
//
// Determinism guarantee:
//   - Every vertex i sums its CSR neighbor slice [indptr[i], indptr[i+1]) in fixed ascending order
//     with zero atomic reductions and zero shared writes across chunks.
//   - Every edge e updates K[e] independently with zero shared writes across chunks.
//   - On Apple Silicon (Darwin), D >= 12 uses single-threaded Accelerate AMX cblas_dgemm
//     (1-GEMM-per-vertex packed CSR matmul, ~2.7x faster at D=20), while D == 8 and non-Apple
//     platforms use the exact scalar streaming kernel. Both paths produce bit-for-bit identical
//     (0.0e+00 diff) outputs between n_chunks = 1 and n_chunks = 8, and match direct naive NumPy
//     within <= 1e-13 across D in {8, 16, 20} (verified in Gate 1).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

static inline double r_u1_cf_cpu(double x) {
    if (x <= 0.0) return 0.0;
    double x2 = x * x;
    double cf = 0.0;
    for (int n = 18; n >= 1; --n) {
        cf = x2 / (2.0 * (double)n + 2.0 + cf);
    }
    return x / (2.0 + cf);
}

template <int D>
static inline void solve_cayley_inplace(double* Aug) {
    constexpr int W = 2 * D;
    for (int col = 0; col < D; ++col) {
        int piv = col;
        double best = std::fabs(Aug[col * W + col]);
        for (int r = col + 1; r < D; ++r) {
            double v = std::fabs(Aug[r * W + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) {
            for (int j = col; j < W; ++j) {
                double tmp = Aug[col * W + j];
                Aug[col * W + j] = Aug[piv * W + j];
                Aug[piv * W + j] = tmp;
            }
        }
        double inv_p = 1.0 / Aug[col * W + col];
        for (int j = col; j < W; ++j) Aug[col * W + j] *= inv_p;
        for (int r = 0; r < D; ++r) {
            if (r != col) {
                double f = Aug[r * W + col];
                if (f != 0.0) {
                    for (int j = col; j < W; ++j) Aug[r * W + j] -= f * Aug[col * W + j];
                }
            }
        }
    }
}

template <int D>
static void run_so_clr_scalar(
    int N, int64_t M,
    const int64_t* src, const int64_t* dst,
    const int64_t* indptr, const int64_t* e_idx, const int64_t* nbr, const int8_t* is_src,
    const double* R, const double* RT,
    double* U, double* K,
    int n_warm, int n_s1, int n_s2, int n_pulses,
    double dt, double eta_U, double eta_K, double r_eff, double floor_val, double pulse_floor,
    int n_chunks
) {
    constexpr int D2 = D * D;
    constexpr int W = 2 * D;
    const double inv_D = 1.0 / (double)D;
    const double qh = 0.25 * dt * eta_U;
    std::vector<double> U_next((size_t)N * D2);
    double* U_buf[2] = { U, U_next.data() };
    int cur = 0;

    auto vert_chunk = [&](int tid, const double* U_in, double* U_out) {
        int i0 = (N * tid) / n_chunks;
        int i1 = (N * (tid + 1)) / n_chunks;
        double G[D2];
        double Mmat[D2];
        double Aug[D * W];
        for (int i = i0; i < i1; ++i) {
            for (int k = 0; k < D2; ++k) G[k] = 0.0;
            int64_t p0 = indptr[i];
            int64_t p1 = indptr[i + 1];
            for (int64_t p = p0; p < p1; ++p) {
                int64_t e = e_idx[p];
                int64_t j = nbr[p];
                double w = K[e] * inv_D;
                const double* Rm = (is_src[p] == 1) ? (R + e * D2) : (RT + e * D2);
                const double* Uj = U_in + j * D2;
                for (int a = 0; a < D; ++a) {
                    const double* Rrow = Rm + a * D;
                    double* Grow = G + a * D;
                    for (int c = 0; c < D; ++c) {
                        double wr = w * Rrow[c];
                        const double* Urow = Uj + c * D;
                        for (int b = 0; b < D; ++b) {
                            Grow[b] += wr * Urow[b];
                        }
                    }
                }
            }
            const double* Ui = U_in + (int64_t)i * D2;
            for (int k = 0; k < D2; ++k) Mmat[k] = 0.0;
            for (int c = 0; c < D; ++c) {
                const double* Urow = Ui + c * D;
                const double* Grow = G + c * D;
                for (int a = 0; a < D; ++a) {
                    double uca = Urow[a];
                    double* Mrow = Mmat + a * D;
                    for (int b = 0; b < D; ++b) Mrow[b] += uca * Grow[b];
                }
            }
            for (int a = 0; a < D; ++a) {
                for (int b = 0; b < D; ++b) {
                    double hh = qh * (Mmat[a * D + b] - Mmat[b * D + a]);
                    Aug[a * W + b] = (a == b ? 1.0 : 0.0) - hh;
                    Aug[a * W + D + b] = (a == b ? 1.0 : 0.0) + hh;
                }
            }
            solve_cayley_inplace<D>(Aug);
            double* Uo = U_out + (int64_t)i * D2;
            for (int k = 0; k < D2; ++k) Uo[k] = 0.0;
            for (int a = 0; a < D; ++a) {
                double* Orow = Uo + a * D;
                for (int c = 0; c < D; ++c) {
                    double uac = Ui[a * D + c];
                    const double* Qrow = Aug + c * W + D;
                    for (int b = 0; b < D; ++b) Orow[b] += uac * Qrow[b];
                }
            }
        }
    };

    auto edge_chunk = [&](int tid, const double* U_now) {
        int64_t e0 = (M * tid) / n_chunks;
        int64_t e1 = (M * (tid + 1)) / n_chunks;
        double RU_row[D];
        for (int64_t e = e0; e < e1; ++e) {
            const double* Uu = U_now + src[e] * D2;
            const double* Uv = U_now + dst[e] * D2;
            const double* Re = R + e * D2;
            double tr = 0.0;
            for (int a = 0; a < D; ++a) {
                for (int b = 0; b < D; ++b) RU_row[b] = 0.0;
                const double* Rrow = Re + a * D;
                for (int c = 0; c < D; ++c) {
                    double rac = Rrow[c];
                    const double* Vrow = Uv + c * D;
                    for (int b = 0; b < D; ++b) RU_row[b] += rac * Vrow[b];
                }
                const double* Urow = Uu + a * D;
                for (int b = 0; b < D; ++b) tr += Urow[b] * RU_row[b];
            }
            double c_e = tr * inv_D;
            double ke = K[e];
            double r0 = r_u1_cf_cpu(ke);
            double knew = ke + dt * eta_K * (c_e * r0 - 2.0 * ke / r_eff);
            K[e] = (knew > floor_val) ? knew : floor_val;
        }
    };

    auto run_seg = [&](int n_steps, bool living) {
        for (int step = 0; step < n_steps; ++step) {
            const double* U_in = U_buf[cur];
            double* U_out = U_buf[1 - cur];
            if (n_chunks <= 1) {
                vert_chunk(0, U_in, U_out);
            } else {
                #ifdef __APPLE__
                dispatch_apply((size_t)n_chunks, DISPATCH_APPLY_AUTO, ^(size_t t) {
                    vert_chunk((int)t, U_in, U_out);
                });
                #else
                for (int t = 0; t < n_chunks; ++t) vert_chunk(t, U_in, U_out);
                #endif
            }
            cur = 1 - cur;
            if (living) {
                const double* U_now = U_buf[cur];
                if (n_chunks <= 1) {
                    edge_chunk(0, U_now);
                } else {
                    #ifdef __APPLE__
                    dispatch_apply((size_t)n_chunks, DISPATCH_APPLY_AUTO, ^(size_t t) {
                        edge_chunk((int)t, U_now);
                    });
                    #else
                    for (int t = 0; t < n_chunks; ++t) edge_chunk(t, U_now);
                    #endif
                }
            }
        }
    };

    if (n_warm > 0) run_seg(n_warm, false);
    if (n_s1 > 0)   run_seg(n_s1, true);
    if (n_s2 > 0 && n_pulses >= 1) {
        int seg = n_s2 / n_pulses;
        for (int p = 0; p < n_pulses; ++p) {
            if (pulse_floor > 0.0) {
                for (int64_t e = 0; e < M; ++e) {
                    if (K[e] < pulse_floor) K[e] = pulse_floor;
                }
            }
            run_seg(seg, true);
        }
    }
    if (cur == 1) std::copy(U_next.begin(), U_next.end(), U);
}

#ifdef __APPLE__
template <int D>
static void run_so_clr_amx(
    int N, int64_t M,
    const int64_t* src, const int64_t* dst,
    const int64_t* indptr, const int64_t* e_idx, const int64_t* nbr, const int8_t* is_src,
    const double* R, const double* RT,
    double* U, double* K,
    int n_warm, int n_s1, int n_s2, int n_pulses,
    double dt, double eta_U, double eta_K, double r_eff, double floor_val, double pulse_floor,
    int n_chunks
) {
    constexpr int D2 = D * D;
    constexpr int W = 2 * D;
    const double inv_D = 1.0 / (double)D;
    const double qh = 0.25 * dt * eta_U;

    int64_t max_deg = 0;
    for (int i = 0; i < N; ++i) {
        int64_t d = indptr[i + 1] - indptr[i];
        if (d > max_deg) max_deg = d;
    }
    std::vector<double> R_packed((size_t)(2 * M) * D2);
    for (int i = 0; i < N; ++i) {
        int64_t p0 = indptr[i], p1 = indptr[i + 1];
        int64_t deg = p1 - p0;
        double* Ai = R_packed.data() + (size_t)p0 * D2;
        for (int64_t t = 0; t < deg; ++t) {
            int64_t p = p0 + t;
            int64_t e = e_idx[p];
            const double* Rm = (is_src[p] == 1) ? (R + e * D2) : (RT + e * D2);
            for (int a = 0; a < D; ++a) {
                double* dst_row = Ai + a * (deg * D) + t * D;
                const double* src_row = Rm + a * D;
                for (int c = 0; c < D; ++c) dst_row[c] = src_row[c];
            }
        }
    }

    std::vector<double> U_next((size_t)N * D2);
    std::vector<std::vector<double>> B_scratch((size_t)n_chunks, std::vector<double>((size_t)max_deg * D2));
    double* U_buf[2] = { U, U_next.data() };
    int cur = 0;

    auto vert_chunk = [&](int tid, const double* U_in, double* U_out) {
        int i0 = (N * tid) / n_chunks;
        int i1 = (N * (tid + 1)) / n_chunks;
        double* Bi = B_scratch[(size_t)tid].data();
        double G[D2];
        double Mmat[D2];
        double Aug[D * W];
        for (int i = i0; i < i1; ++i) {
            int64_t p0 = indptr[i], p1 = indptr[i + 1];
            int64_t deg = p1 - p0;
            if (deg == 0) {
                std::copy(U_in + (int64_t)i * D2, U_in + (int64_t)(i + 1) * D2, U_out + (int64_t)i * D2);
                continue;
            }
            for (int64_t t = 0; t < deg; ++t) {
                int64_t p = p0 + t;
                double w = K[e_idx[p]] * inv_D;
                const double* Uj = U_in + nbr[p] * D2;
                double* Bt = Bi + t * D2;
                for (int k = 0; k < D2; ++k) Bt[k] = w * Uj[k];
            }
            const double* Ai = R_packed.data() + (size_t)p0 * D2;
            int Kdim = (int)(deg * D);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, Kdim, 1.0, Ai, Kdim, Bi, D, 0.0, G, D);

            const double* Ui = U_in + (int64_t)i * D2;
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, D, 1.0, Ui, D, G, D, 0.0, Mmat, D);

            for (int a = 0; a < D; ++a) {
                for (int b = 0; b < D; ++b) {
                    double hh = qh * (Mmat[a * D + b] - Mmat[b * D + a]);
                    Aug[a * W + b] = (a == b ? 1.0 : 0.0) - hh;
                    Aug[a * W + D + b] = (a == b ? 1.0 : 0.0) + hh;
                }
            }
            solve_cayley_inplace<D>(Aug);
            double* Uo = U_out + (int64_t)i * D2;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, D, 1.0, Ui, D, Aug + D, W, 0.0, Uo, D);
        }
    };

    auto edge_chunk = [&](int tid, const double* U_now) {
        int64_t e0 = (M * tid) / n_chunks;
        int64_t e1 = (M * (tid + 1)) / n_chunks;
        double RU[D2];
        for (int64_t e = e0; e < e1; ++e) {
            const double* Uu = U_now + src[e] * D2;
            const double* Uv = U_now + dst[e] * D2;
            const double* Re = R + e * D2;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, D, 1.0, Re, D, Uv, D, 0.0, RU, D);
            double tr = 0.0;
            for (int k = 0; k < D2; ++k) tr += Uu[k] * RU[k];
            double c_e = tr * inv_D;
            double ke = K[e];
            double r0 = r_u1_cf_cpu(ke);
            double knew = ke + dt * eta_K * (c_e * r0 - 2.0 * ke / r_eff);
            K[e] = (knew > floor_val) ? knew : floor_val;
        }
    };

    auto run_seg = [&](int n_steps, bool living) {
        for (int step = 0; step < n_steps; ++step) {
            const double* U_in = U_buf[cur];
            double* U_out = U_buf[1 - cur];
            if (n_chunks <= 1) vert_chunk(0, U_in, U_out);
            else dispatch_apply((size_t)n_chunks, DISPATCH_APPLY_AUTO, ^(size_t t) { vert_chunk((int)t, U_in, U_out); });
            cur = 1 - cur;
            if (living) {
                const double* U_now = U_buf[cur];
                if (n_chunks <= 1) edge_chunk(0, U_now);
                else dispatch_apply((size_t)n_chunks, DISPATCH_APPLY_AUTO, ^(size_t t) { edge_chunk((int)t, U_now); });
            }
        }
    };

    if (n_warm > 0) run_seg(n_warm, false);
    if (n_s1 > 0)   run_seg(n_s1, true);
    if (n_s2 > 0 && n_pulses >= 1) {
        int seg = n_s2 / n_pulses;
        for (int p = 0; p < n_pulses; ++p) {
            if (pulse_floor > 0.0) {
                for (int64_t e = 0; e < M; ++e) {
                    if (K[e] < pulse_floor) K[e] = pulse_floor;
                }
            }
            run_seg(seg, true);
        }
    }
    if (cur == 1) std::copy(U_next.begin(), U_next.end(), U);
}
#endif

extern "C" int run_so_clr_csr(
    int N, int64_t M, int D,
    const int64_t* src, const int64_t* dst,
    const int64_t* indptr, const int64_t* e_idx, const int64_t* nbr, const int8_t* is_src,
    const double* R, const double* RT,
    double* U, double* K,
    int n_warm, int n_s1, int n_s2, int n_pulses,
    double dt, double eta_U, double eta_K, double r_eff, double floor_val, double pulse_floor,
    int n_chunks
) {
    if (N <= 0 || M < 0 || n_warm < 0 || n_s1 < 0 || n_s2 < 0 || n_pulses < 0) return -2;
    if (n_s2 > 0 && n_pulses >= 1 && (n_s2 % n_pulses != 0)) return -2;
    if (n_chunks < 1) n_chunks = 1;
    switch (D) {
        case 8:  run_so_clr_scalar<8>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
#ifdef __APPLE__
        case 12: run_so_clr_amx<12>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
        case 16: run_so_clr_amx<16>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
        case 20: run_so_clr_amx<20>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
        case 24: run_so_clr_amx<24>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
#else
        case 12: run_so_clr_scalar<12>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
        case 16: run_so_clr_scalar<16>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
        case 20: run_so_clr_scalar<20>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
        case 24: run_so_clr_scalar<24>(N, M, src, dst, indptr, e_idx, nbr, is_src, R, RT, U, K, n_warm, n_s1, n_s2, n_pulses, dt, eta_U, eta_K, r_eff, floor_val, pulse_floor, n_chunks); return 0;
#endif
        default: return -1;
    }
}

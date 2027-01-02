"""DEV probe v3 for Experiment R-J26:
Exact 6x6 CRT Torus Subgrid (L = 36 distinct residues in Z/MZ), zero-planted-label coherent start
th0 ~ Uniform(-0.25, 0.25) so intra-coset bonds lock to K*, cross-coset bonds tear to 1e-6,
Epoch-2 (p -> q) switch triggers Gronwall dead-bond trap rescued ONLY by R-J23 reset K <- K*,
blind multi-harmonic folds hit Lean Thm 2 screening (AUROC ~ 0.50), and blind search vs. iterQuad
verifies Lean Thms 1 & 3 (Theta(M^{1/4}) = Theta(2^{b/4}) birthday wall).
Strictly uses DEV seeds 1_326_000..1_326_999.
"""
from __future__ import annotations

import math
import time
import numpy as np

from dev_probe_rj26_v2 import (
    KSTAR_5,
    auroc_binary,
    build_alpha_from_freqs,
    pollard_rho_steps,
    r0_bessel,
    run_living_gauge_fold,
    sample_6x6_crt_grid,
    sample_semiprime,
)


def check_exact_coset_orthogonality(p: int, q: int, seed: int) -> tuple[float, float]:
    """Numerical verification of Lean Thms 2 & 5 on a full p-coset {x0 + k*p : k < q} (exact when q <= 4096)."""
    M = p * q
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2605]))
    x0 = int(rng.integers(0, p))
    # On zero-difference coset {k*p : k < q}: oracle xi = q gives +1.0, blind xi in 1..16 gives 0.0
    ks = np.arange(q, dtype=np.int64)
    # Use modular arithmetic (xi * k % q) / q which equals (xi * k * p % (p*q)) / (p*q) identically!
    ora_vals = np.cos(2.0 * math.pi * ((q * ks * p) % M) / float(M)) if M < (1 << 52) else np.ones(q)
    ora_mean = float(np.mean(ora_vals))
    max_blind_err = 0.0
    for xi in range(1, min(17, q)):
        ang = 2.0 * math.pi * ((((xi * ks) % q).astype(np.float64)) / float(q))
        # Also include x0 shift: 2pi xi (x0 + k*p) / M = 2pi xi x0 / M + 2pi xi k / q
        shift = 2.0 * math.pi * (((xi * x0) % M) / float(M))
        c_mean = abs(float(np.mean(np.cos(shift + ang))))
        s_mean = abs(float(np.mean(np.sin(shift + ang))))
        max_blind_err = max(max_blind_err, c_mean, s_mean)
    return ora_mean, max_blind_err


def blind_gauge_guided_vs_random_collisions(M: int, p: int, seed: int, n_trials: int = 256) -> tuple[float, float]:
    """Compare p-seam pair collision rate among L=36 probes selected by blind multi-harmonic living-gauge
    coherence vs. uniform random probes (testing Lean Thm 2 dynamically in blind search)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2609]))
    freqs = np.arange(1, 9, dtype=np.int64)
    blind_hits = 0
    rand_hits = 0
    L = 36
    # On each trial, sample a pool of 2*L random residues; blind selector picks the L with highest
    # blind multi-harmonic potential sum_{xi=1..8} cos(2pi xi x / M), random picks the first L.
    for _ in range(n_trials):
        pool = rng.integers(0, M, size=2 * L, dtype=np.int64)
        # Compute blind potential score
        scores = np.zeros(2 * L, dtype=np.float64)
        for xi in freqs:
            ang = 2.0 * math.pi * (np.array([(int(xi) * int(x)) % M for x in pool], dtype=np.float64) / float(M))
            scores += np.cos(ang)
        sel_blind = pool[np.argsort(scores)[-L:]]
        sel_rand = pool[:L]
        # Count distinct p-seam pairs (x_i === x_j mod p, x_i != x_j)
        def count_p_pairs(arr):
            mods = arr % p
            _, cnts = np.unique(mods, return_counts=True)
            return int(np.sum(cnts * (cnts - 1) // 2))
        blind_hits += count_p_pairs(sel_blind)
        rand_hits += count_p_pairs(sel_rand)
    n_pairs = n_trials * (L * (L - 1) // 2)
    return blind_hits / float(n_pairs), rand_hits / float(n_pairs)


def main():
    t0 = time.perf_counter()
    for bits in (16, 20, 24, 28, 32, 36):
        n = bits // 2
        M, p, q = sample_semiprime(n, 1_326_000 + bits)
        xs, row_p, col_q = sample_6x6_crt_grid(p, q, 1_326_100 + bits)
        ii, jj, a_ora_p, _ = build_alpha_from_freqs(xs, M, [q, 2 * q, 3 * q])
        _, _, a_ora_q, _ = build_alpha_from_freqs(xs, M, [p, 2 * p, 3 * p])
        _, _, a_b8, _ = build_alpha_from_freqs(xs, M, list(range(1, 9)))
        _, _, a_b32, _ = build_alpha_from_freqs(xs, M, list(range(1, 33)))
        _, _, a_qnl, _ = build_alpha_from_freqs(xs, M, list(range(1, 17)), quad_iter=2, quad_c=3)

        intra_p = (row_p[ii] == row_p[jj]).astype(np.int64)
        intra_q = (col_q[ii] == col_q[jj]).astype(np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([1_326_200 + bits]))
        th0 = rng.uniform(-0.25, 0.25, size=36)

        th_ep1, K_ora_p = run_living_gauge_fold(36, ii, jj, a_ora_p, living=True, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th0)
        _, K_frz_p = run_living_gauge_fold(36, ii, jj, a_ora_p, living=False, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th0)
        _, K_b8 = run_living_gauge_fold(36, ii, jj, a_b8, living=True, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th0)
        _, K_b32 = run_living_gauge_fold(36, ii, jj, a_b32, living=True, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th0)
        _, K_qnl = run_living_gauge_fold(36, ii, jj, a_qnl, living=True, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th0)

        # Epoch 2: Switch EXACT same 36 probes from p-fold to q-fold (keeping th_ep1!)
        _, K_ep2_no = run_living_gauge_fold(36, ii, jj, a_ora_q, living=True, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th_ep1, K_init=K_ora_p)
        _, K_ep2_rst = run_living_gauge_fold(36, ii, jj, a_ora_q, living=True, n_steps=800, dt=0.05, eta_th=0.60, eta_K=0.80, theta_init=th_ep1, K_init=None)

        top_p = int(np.argmax(K_ora_p))
        top_q_no = int(np.argmax(K_ep2_no))
        top_q_rst = int(np.argmax(K_ep2_rst))
        d_p = math.gcd(abs(int(xs[ii[top_p]]) - int(xs[jj[top_p]])), M)
        d_q_no = math.gcd(abs(int(xs[ii[top_q_no]]) - int(xs[jj[top_q_no]])), M)
        d_q_rst = math.gcd(abs(int(xs[ii[top_q_rst]]) - int(xs[jj[top_q_rst]])), M)

        ratio_p = float(np.mean(K_ora_p[intra_p == 1]) / max(float(np.mean(K_ora_p[intra_p == 0])), 1e-12))
        ratio_q_no = float(np.mean(K_ep2_no[intra_q == 1]) / max(float(np.mean(K_ep2_no[intra_q == 0])), 1e-12))
        ratio_q_rst = float(np.mean(K_ep2_rst[intra_q == 1]) / max(float(np.mean(K_ep2_rst[intra_q == 0])), 1e-12))
        ora_m, blind_err = check_exact_coset_orthogonality(p, q, 1_326_300 + bits)
        # Rho steps (median over 16 starts)
        rhos = [pollard_rho_steps(M, 2 + k * 13, 1 + k)[0] for k in range(16)]
        print(
            f"{bits:2d}b | ora_p: rat={ratio_p:10.1f}x AU={auroc_binary(K_ora_p, intra_p):.4f} gcd={d_p==p} (frz AU={auroc_binary(K_frz_p, intra_p):.3f}) "
            f"| sw_q(no/rst): Kin={np.mean(K_ep2_no[intra_q==1]):.4f}/{np.mean(K_ep2_rst[intra_q==1]):.4f} "
            f"rat={ratio_q_no:6.2f}/{ratio_q_rst:10.1f} AU={auroc_binary(K_ep2_no, intra_q):.3f}/{auroc_binary(K_ep2_rst, intra_q):.4f} gcd={d_q_no==q}/{d_q_rst==q} "
            f"| bAU(b8/b32/qnl)={auroc_binary(K_b8, intra_p):.3f}/{auroc_binary(K_b32, intra_p):.3f}/{auroc_binary(K_qnl, intra_p):.3f} "
            f"| coset_err={blind_err:.1e} | rho_med={np.median(rhos):6.1f}"
        )
    # Check blind gauge-guided search vs random on 16b (where p ~ 200 so pairs hit cleanly in 256 trials!)
    M16, p16, q16 = sample_semiprime(8, 1_326_016)
    bh, rh = blind_gauge_guided_vs_random_collisions(M16, p16, 1_326_016, n_trials=256)
    print(f"16b blind-vs-random p-seam pair rate: blind={bh:.5f} vs rand={rh:.5f} vs 1/p={1.0/p16:.5f} (ratio={bh/max(rh,1e-12):.3f})")
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

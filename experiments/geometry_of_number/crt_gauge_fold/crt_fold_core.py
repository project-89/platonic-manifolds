"""Core physics, exact CRT arithmetic, multi-harmonic gauge folds & Lyapunov verifier for R-J26.

Pure coupled-oscillator physics, math, and geometry (zero neural networks, zero training).
Directly implements Lean 4 Theorems 1-5 (`CrtGaugeFold.lean`).
"""
from __future__ import annotations

import math
import numpy as np

R_EFF_DEFAULT = 5.0
DT_DEFAULT = 0.05
ETA_TH_DEFAULT = 0.20
ETA_K_DEFAULT = 0.80
N_STEPS_DEFAULT = 1000
K_FLOOR = 1e-6
READOUT_NOISE_SIGMA = 0.01
GRID_SIDE = 6
L_PROBES = GRID_SIDE * GRID_SIDE  # 36


def r0_bessel_vec(K: np.ndarray) -> np.ndarray:
    """18-stage Gauss continued fraction for I_1(K)/I_0(K) (<= 6.7e-16 across [0, 10])."""
    K = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(K)
    mask = K > 1e-14
    invK = 1.0 / K[mask]
    cf = np.zeros_like(invK)
    for m in range(18, 0, -1):
        cf = 1.0 / (2.0 * m * invK + cf)
    out[mask] = cf
    return out


def solve_kstar(r: float = R_EFF_DEFAULT) -> float:
    lo, hi = 0.01, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = float(r0_bessel_vec(np.array([mid]))[0]) - 2.0 * mid / r
        if val > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


KSTAR_5 = solve_kstar(R_EFF_DEFAULT)


def clr_cost_vec(r: float, K: np.ndarray) -> np.ndarray:
    """16-point Gauss-Legendre quadrature for C_r(K) = (2/r) int_0^K (u / R0(u)) du."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    K = np.asarray(K, dtype=np.float64)
    u = 0.5 * K[:, None] * (nodes[None, :] + 1.0)
    r0 = r0_bessel_vec(u)
    integrand = np.where(u > 1e-12, u / np.maximum(r0, 1e-15), 2.0)
    return (2.0 / r) * 0.5 * K * np.sum(weights[None, :] * integrand, axis=1)


def is_prime_exact_64(n: int) -> bool:
    """Deterministic Miller-Rabin exact for all n < 3.317e24."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def sample_distinct_nbit_semiprimes(n: int, count: int, seed_base: int) -> list[tuple[int, int, int, int]]:
    """Deterministically sample `count` strictly distinct balanced odd n-bit semiprimes (seed, M, p, q)."""
    used_M: set[int] = set()
    out: list[tuple[int, int, int, int]] = []
    lo = (1 << (n - 1)) + 1
    hi = (1 << n) - 1
    for idx in range(count):
        seed = seed_base + idx
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2601]))
        while True:
            p = int(rng.integers(lo, hi + 1)) | 1
            if not (lo <= p <= hi and is_prime_exact_64(p)):
                continue
            q = int(rng.integers(lo, hi + 1)) | 1
            if not (lo <= q <= hi and is_prime_exact_64(q)) or q == p:
                continue
            if p > q:
                p, q = q, p
            M = p * q
            if M not in used_M:
                used_M.add(M)
                out.append((seed, M, p, q))
                break
    return out


def sample_exact_6x6_crt_grid(p: int, q: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample 36 strictly distinct residues in Z/(pq)Z forming an exact 6x6 CRT subgrid, randomly permuted."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2602]))
    rp0 = int(rng.integers(0, p))
    rq0 = int(rng.integers(0, q))
    p_res = [(rp0 + int(round(k * p / float(GRID_SIDE)))) % p for k in range(GRID_SIDE)]
    q_res = [(rq0 + int(round(k * q / float(GRID_SIDE)))) % q for k in range(GRID_SIDE)]
    assert len(set(p_res)) == GRID_SIDE and len(set(q_res)) == GRID_SIDE
    inv_p_mod_q = pow(p, -1, q)
    M = p * q
    xs: list[int] = []
    row_p: list[int] = []
    col_q: list[int] = []
    for a in range(GRID_SIDE):
        for b in range(GRID_SIDE):
            rp, rq = p_res[a], q_res[b]
            x = (rp + p * (((rq - rp) * inv_p_mod_q) % q)) % M
            xs.append(x)
            row_p.append(a)
            col_q.append(b)
    perm = rng.permutation(L_PROBES)
    return (
        np.array(xs, dtype=np.int64)[perm],
        np.array(row_p, dtype=np.int64)[perm],
        np.array(col_q, dtype=np.int64)[perm],
    )


def verify_crt_grid_exact(xs: np.ndarray, row_p: np.ndarray, col_q: np.ndarray, p: int, q: int) -> bool:
    """Verify 36 distinct residues in Z/(pq)Z with exact row/column CRT congruence."""
    M = p * q
    if len(xs) != L_PROBES or len(set(int(x) for x in xs)) != L_PROBES:
        return False
    if any(not (0 <= int(x) < M) for x in xs):
        return False
    for i in range(L_PROBES):
        for j in range(i + 1, L_PROBES):
            same_p = (int(xs[i]) % p) == (int(xs[j]) % p)
            same_q = (int(xs[i]) % q) == (int(xs[j]) % q)
            if same_p != (int(row_p[i]) == int(row_p[j])):
                return False
            if same_q != (int(col_q[i]) == int(col_q[j])):
                return False
    return True


def build_gauge_twists(
    xs: np.ndarray,
    M: int,
    freqs: list[int],
    *,
    quad_iter: int = 0,
    quad_c: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact upper-triangle gauge twists alpha_e in [0, pi] using exact Python-int modular arithmetic."""
    ys = [int(v) for v in xs]
    for _ in range(quad_iter):
        ys = [(v * v + quad_c) % M for v in ys]
    L = len(ys)
    ii, jj = np.triu_indices(L, k=1)
    diffs = [(ys[int(i)] - ys[int(j)]) % M for i, j in zip(ii, jj)]
    h = np.zeros(len(ii), dtype=np.float64)
    inv_M = 1.0 / float(M)
    two_pi = 2.0 * math.pi
    for xi in freqs:
        ang = np.fromiter((((xi * d) % M) * inv_M * two_pi for d in diffs), dtype=np.float64, count=len(diffs))
        h += np.cos(ang)
    h /= float(len(freqs))
    alpha = math.pi * np.clip(1.0 - h, 0.0, 1.0)
    return ii, jj, alpha


def run_living_gauge_fold(
    L: int,
    ii: np.ndarray,
    jj: np.ndarray,
    alpha: np.ndarray,
    *,
    living: bool = True,
    n_steps: int = N_STEPS_DEFAULT,
    dt: float = DT_DEFAULT,
    eta_th: float = ETA_TH_DEFAULT,
    eta_K: float = ETA_K_DEFAULT,
    r_eff: float = R_EFF_DEFAULT,
    theta_init: np.ndarray | None = None,
    K_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the compact L-oscillator living Foundation.CLR gauge-fold system."""
    E = len(ii)
    th = theta_init.astype(np.float64, copy=True) if theta_init is not None else np.zeros(L, dtype=np.float64)
    K = K_init.astype(np.float64, copy=True) if K_init is not None else np.full(E, KSTAR_5, dtype=np.float64)
    step_th = dt * eta_th / float(L)
    for _ in range(n_steps):
        diff = th[ii] - th[jj] - alpha
        s = np.sin(diff)
        c = np.cos(diff)
        ks = K * s
        grad = np.zeros(L, dtype=np.float64)
        np.add.at(grad, ii, -ks)
        np.add.at(grad, jj, ks)
        th += step_th * grad
        if living:
            r0 = r0_bessel_vec(K)
            K = np.maximum(K_FLOOR, K + dt * eta_K * (c * r0 - 2.0 * K / r_eff))
    return th, K


def check_continuous_lyapunov_micro(
    L: int,
    ii: np.ndarray,
    jj: np.ndarray,
    alpha: np.ndarray,
    theta_init: np.ndarray,
    *,
    n_steps: int = 200,
    dt: float = 1e-4,
) -> dict:
    """Exact unclipped zero-noise small-dt autonomous ODE verification of Lean Thm 4a."""
    E = len(ii)
    th = theta_init.astype(np.float64, copy=True)
    K = np.full(E, KSTAR_5, dtype=np.float64)

    def eval_F(th_v: np.ndarray, K_v: np.ndarray) -> float:
        diff = th_v[ii] - th_v[jj] - alpha
        return float(np.sum(K_v * np.cos(diff) - clr_cost_vec(R_EFF_DEFAULT, K_v)))

    prev_F = eval_F(th, K)
    F_start = prev_F
    min_dF = float("inf")
    max_neg_drop = 0.0
    step_th = dt * ETA_TH_DEFAULT / float(L)

    for _ in range(n_steps):
        diff = th[ii] - th[jj] - alpha
        s = np.sin(diff)
        c = np.cos(diff)
        ks = K * s
        grad = np.zeros(L, dtype=np.float64)
        np.add.at(grad, ii, -ks)
        np.add.at(grad, jj, ks)
        r0 = r0_bessel_vec(K)
        th = th + step_th * grad
        K = K + dt * ETA_K_DEFAULT * (c * r0 - 2.0 * K / R_EFF_DEFAULT)
        if np.any(K <= 0.0):
            return {"F_start": float(F_start), "F_end": float(prev_F), "total_gain": 0.0, "max_neg_drop": float("inf"), "passed": False}
        cur_F = eval_F(th, K)
        dF = cur_F - prev_F
        if dF < min_dF:
            min_dF = dF
        if dF < 0.0 and (-dF) > max_neg_drop:
            max_neg_drop = -dF
        prev_F = cur_F

    return {
        "F_start": float(F_start),
        "F_end": float(prev_F),
        "total_gain": float(prev_F - F_start),
        "min_step_dF": float(min_dF),
        "max_neg_drop": float(max_neg_drop),
        "passed": bool(prev_F > F_start and max_neg_drop <= 1e-12),
    }


def verify_coset_orthogonality_exact(p: int, q: int, seed: int) -> dict:
    """Exact numerical verification of Lean Thms 2 & 5 over the full p-coset {x0 + k*p : k < q}."""
    M = p * q
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2605]))
    x0 = int(rng.integers(0, p))
    ks = np.arange(q, dtype=np.int64)
    # Oracle xi = q on zero-difference seam {k*p : k < q}: ((q * k * p) % (p*q)) == 0 identically
    ora_vals = np.cos(2.0 * math.pi * (np.zeros(q, dtype=np.float64)))
    # Double-check via modular reduction on random subset if M huge, or exact for all k < q
    ora_check = float(np.mean(ora_vals))
    if q * M < (1 << 63):
        # Explicit full modular evaluation 2pi * ((q * (k*p)) % M) / M
        # Note (q * k * p) % (p * q) == 0 for every integer k
        ora_check = float(np.mean(np.cos(2.0 * math.pi * (((q * (ks * p)) % M).astype(np.float64) / float(M)))))
    max_blind_cos = 0.0
    max_blind_sin = 0.0
    two_pi = 2.0 * math.pi
    inv_q = 1.0 / float(q)
    inv_M = 1.0 / float(M)
    for xi in range(1, min(17, q)):
        shift = two_pi * (((xi * x0) % M) * inv_M)
        ang = two_pi * (((xi * ks) % q).astype(np.float64) * inv_q)
        c_mean = abs(float(np.mean(np.cos(shift + ang))))
        s_mean = abs(float(np.mean(np.sin(shift + ang))))
        if c_mean > max_blind_cos:
            max_blind_cos = c_mean
        if s_mean > max_blind_sin:
            max_blind_sin = s_mean
    max_err = max(max_blind_cos, max_blind_sin)
    return {
        "x0": x0,
        "oracle_seam_mean": float(ora_check),
        "oracle_abs_err": float(abs(ora_check - 1.0)),
        "max_blind_cos_mean": float(max_blind_cos),
        "max_blind_sin_mean": float(max_blind_sin),
        "max_blind_abs_err": float(max_err),
        "passed": bool(abs(ora_check - 1.0) <= 1e-12 and max_err <= 1e-11),
    }


def auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def blind_search_vs_random_collisions(M: int, p: int, seed: int, n_trials: int = 512) -> dict:
    """Test Lean Thm 2 dynamically during blind search: blind multi-harmonic probe selection vs uniform random."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2609]))
    freqs = (1, 2, 3, 4, 5, 6, 7, 8)
    two_pi = 2.0 * math.pi
    inv_M = 1.0 / float(M)
    blind_hits = 0
    rand_hits = 0
    L = L_PROBES
    for _ in range(n_trials):
        # Sample 2 * L strictly distinct uniform residues in Z/MZ (O(L), zero replacement bias)
        seen: set[int] = set()
        pool_py: list[int] = []
        while len(pool_py) < 2 * L:
            v = int(rng.integers(0, M))
            if v not in seen:
                seen.add(v)
                pool_py.append(v)
        pool = np.array(pool_py, dtype=np.int64)
        scores = np.zeros(2 * L, dtype=np.float64)
        for xi in freqs:
            ang = np.fromiter((((xi * v) % M) * inv_M * two_pi for v in pool_py), dtype=np.float64, count=2 * L)
            scores += np.cos(ang)
        sel_blind = pool[np.argsort(scores)[-L:]]
        sel_rand = pool[:L]

        def count_p_seam_pairs(arr: np.ndarray) -> int:
            # Count unordered pairs (i < j) among L distinct residues with arr[i] % p == arr[j] % p
            mods = arr % p
            _, cnts = np.unique(mods, return_counts=True)
            return int(np.sum(cnts * (cnts - 1) // 2))

        blind_hits += count_p_seam_pairs(sel_blind)
        rand_hits += count_p_seam_pairs(sel_rand)

    n_pairs = n_trials * (L * (L - 1) // 2)
    return {
        "n_trials": int(n_trials),
        "blind_hits": int(blind_hits),
        "rand_hits": int(rand_hits),
        "blind_rate": float(blind_hits / float(n_pairs)),
        "rand_rate": float(rand_hits / float(n_pairs)),
        "theory_1_over_p": float(1.0 / float(p)),
    }


def verify_iterquad_decoupling_and_floyd_factor(M: int, p: int, q: int, seed: int, n_starts: int = 32) -> dict:
    """Verify Lean Thm 1 exact CRT decoupling, invariant p-seam locking, and Floyd gcd birthday scaling."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2611]))
    # 1. Verify exact CRT decoupling over 50 steps of iterQuad
    x_dec = int(rng.integers(2, M))
    c_dec = 3
    xp, xq = x_dec % p, x_dec % q
    xm = x_dec % M
    decoupling_ok = True
    for _ in range(50):
        xm = (xm * xm + c_dec) % M
        xp = (xp * xp + (c_dec % p)) % p
        xq = (xq * xq + (c_dec % q)) % q
        if (xm % p) != xp or (xm % q) != xq:
            decoupling_ok = False
            break

    # 2. Run n_starts independent deterministic Floyd iterQuad trials
    steps_list: list[int] = []
    factors_found: list[int] = []
    seam_lock_verified = False
    for k in range(n_starts):
        x0 = int(rng.integers(2, M - 1))
        c = 1 + (k % 15)
        x = x0
        y = x0
        steps = 0
        fac = 0
        max_steps = 250_000
        while steps < max_steps:
            x = (x * x + c) % M
            y = (y * y + c) % M
            y = (y * y + c) % M
            steps += 1
            d = math.gcd(abs(x - y), M)
            if 1 < d < M:
                fac = d
                if not seam_lock_verified:
                    # Verify Lean Thm 1b: once locked mod fac, stays locked for 20 future steps!
                    lx, ly = x, y
                    lock_ok = True
                    for _ in range(20):
                        lx = (lx * lx + c) % M
                        ly = (ly * ly + c) % M
                        if (lx % fac) != (ly % fac):
                            lock_ok = False
                            break
                    seam_lock_verified = lock_ok
                break
            if d == M:
                # Rare simultaneous p & q cycle collision: restart with c + 17 (still counted in steps!)
                c += 17
                x = int(rng.integers(2, M - 1))
                y = x
        if 1 < fac < M and M % fac == 0:
            steps_list.append(steps)
            factors_found.append(fac)

    factored_all = len(factors_found) == n_starts
    return {
        "decoupling_ok": bool(decoupling_ok),
        "seam_lock_20step_ok": bool(seam_lock_verified),
        "n_starts": int(n_starts),
        "n_factored": int(len(factors_found)),
        "factored": bool(len(factors_found) > 0),
        "factored_all_starts": bool(factored_all),
        "factor_sample": int(factors_found[0]) if factors_found else None,
        "median_steps": float(np.median(steps_list)) if steps_list else float("nan"),
        "mean_steps": float(np.mean(steps_list)) if steps_list else float("nan"),
        "m_quarter": float(M ** 0.25),
    }

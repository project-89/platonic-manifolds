"""DEV Exploratory Physics Probe for Experiment R-J25:
Compact O(log M) Carry-Coupled Bit-Oscillator Multiplication on Living Foundation.CLR + R-J23 Reset.

Zero prime base, zero LLL, zero smoothness sieve, zero neural networks!
Only 4n - 5 continuous oscillators for a 2n-bit balanced semiprime M = p * q (p, q odd n-bit primes):
  - p_1..p_{n-2}, q_1..q_{n-2} via smooth U(1) phase map b(theta) = (1 - cos theta) / 2 in [0, 1]
    (with fixed odd/MSB boundary bits p_0 = q_0 = p_{n-1} = q_{n-1} = 1)
  - interior carries c_1..c_{2n-1} in R (with fixed c_0 = c_{2n} = 0)
  - 2n exact column-conservation residuals Delta_t = S_t(p, q) + c_t - m_t - 2*c_{t+1}

Tests 5 methods head-to-head on matched parallel trajectories (B = 512) across 8 -> 24+ bits:
  1. frozen_K        : Fixed K_bit = K_carry = K_col = K* (dK/dt = 0)
  2. living_no_reset : Living Foundation.CLR (dK/dt != 0) without reset (tests Lean Thm 5b clause starvation!)
  3. living_reset    : Living Foundation.CLR + periodic R-J23 uniform equilibrium resets K <- K*
  4. living_mem_dual : Living CLR ridge-melting on (K_bit, K_carry) + self-amplifying clause pressure on K_col
  5. discrete_sa     : Matched-step discrete bit+carry simulated annealing baseline
"""
from __future__ import annotations

import math
import time
import numpy as np


def r0_bessel_vec(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(K)
    mask = K > 1e-14
    km = K[mask]
    cf = np.zeros_like(km)
    for m in range(28, 0, -1):
        cf = 1.0 / (2.0 * m / km + cf)
    out[mask] = cf
    return out


def solve_kstar(r: float = 5.0) -> float:
    lo, hi = 0.01, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = float(r0_bessel_vec(np.array([mid]))[0]) - 2.0 * mid / r
        if val > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


KSTAR_5 = solve_kstar(5.0)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def make_nbit_semiprime(n: int, seed: int) -> tuple[int, int, int]:
    """Generate M = p * q with p, q distinct exact n-bit odd primes (p < q, so p_0=p_{n-1}=1)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2501]))
    lo = (1 << (n - 1)) + 1
    hi = (1 << n) - 1

    def sample_p() -> int:
        while True:
            cand = int(rng.integers(lo, hi + 1)) | 1
            if cand >= lo and cand <= hi and is_prime(cand):
                return cand

    p = sample_p()
    q = sample_p()
    while q == p:
        q = sample_p()
    if p > q:
        p, q = q, p
    return p * q, p, q


def int_to_bits(val: int, length: int) -> np.ndarray:
    return np.array([(val >> t) & 1 for t in range(length)], dtype=np.float64)


def run_continuous_bit_oscillators(
    M: int,
    n: int,
    theta_p0: np.ndarray,
    theta_q0: np.ndarray,
    c0: np.ndarray,
    *,
    mode: str,  # 'frozen_K' | 'living_no_reset' | 'living_reset' | 'living_mem_dual'
    n_steps: int = 1600,
    reset_every: int = 320,
    dt: float = 0.04,
    eta_x: float = 0.25,
    eta_K: float = 0.80,
    r_eff: float = 5.0,
    bit_w: float = 0.25,
    carry_w: float = 0.12,
    col_w: float = 2.5,
    noise_amp: float = 0.08,
    rng: np.random.Generator | None = None,
) -> dict:
    """Vectorized B-trajectory integration of Lean Thms 1-5 on 4n - 5 oscillators."""
    B = theta_p0.shape[0]
    m_bits = int_to_bits(M, 2 * n)  # (2n,)
    th_p = theta_p0.copy()  # (B, n), cols 0 and n-1 clamped to pi (bit = 1)
    th_q = theta_q0.copy()
    th_p[:, 0] = np.pi
    th_p[:, n - 1] = np.pi
    th_q[:, 0] = np.pi
    th_q[:, n - 1] = np.pi
    c = c0.copy()  # (B, 2n - 1), representing c_1..c_{2n-1}

    # Precompute convolution index pairs for fast vectorized column sums & gradients
    n_cols = 2 * n
    n_carries = 2 * n - 1
    pair_i = [np.array([i for i in range(n) if 0 <= t - i < n], dtype=np.int64) for t in range(n_cols)]
    pair_j = [np.array([t - i for i in range(n) if 0 <= t - i < n], dtype=np.int64) for t in range(n_cols)]

    Kp = np.full((B, n), KSTAR_5, dtype=np.float64)
    Kq = np.full((B, n), KSTAR_5, dtype=np.float64)
    Kc = np.full((B, n_carries), KSTAR_5, dtype=np.float64)
    Kcol = np.full((B, n_cols), KSTAR_5, dtype=np.float64)
    K_floor = 1e-6

    solved_mask = np.zeros(B, dtype=bool)
    first_solve_step = np.full(B, -1, dtype=np.int64)
    found_factor = None

    # Precompute powers of 2 for fast exact integer factoring check
    pow2 = (1 << np.arange(n, dtype=np.int64))

    def check_solutions(step_idx: int):
        nonlocal found_factor
        bp = (0.5 * (1.0 - np.cos(th_p)) >= 0.5).astype(np.int64)
        bq = (0.5 * (1.0 - np.cos(th_q)) >= 0.5).astype(np.int64)
        bp[:, 0] = 1
        bp[:, n - 1] = 1
        bq[:, 0] = 1
        bq[:, n - 1] = 1
        # Exact Python int check via object or int64 (safe up to n <= 30)
        p_vals = bp @ pow2
        q_vals = bq @ pow2
        hits = (p_vals * q_vals == M) & (p_vals > 1) & (q_vals > 1)
        newly = hits & (~solved_mask)
        if np.any(newly):
            solved_mask[newly] = True
            first_solve_step[newly] = step_idx
            if found_factor is None:
                idx0 = int(np.argmax(newly))
                found_factor = int(min(p_vals[idx0], q_vals[idx0]))

    k_col_min_pre = KSTAR_5
    k_bit_min_pre = KSTAR_5
    k_col_mean_end = KSTAR_5

    for s in range(n_steps):
        frac = s / max(n_steps - 1, 1)
        # Smooth Lorentzian width schedule: wide enough to pull from big mismatches, tight enough to distinguish |Delta|=1
        sigma = 2.0 * ((0.35 / 2.0) ** frac)
        # Gradually ramp quantization weight slightly so early phase glides smoothly, late phase locks bits
        q_ramp = 0.5 + 1.0 * frac
        T_noise = noise_amp * (1.0 - 0.85 * frac)

        bp = 0.5 * (1.0 - np.cos(th_p))  # (B, n)
        bq = 0.5 * (1.0 - np.cos(th_q))  # (B, n)
        dbp = 0.5 * np.sin(th_p)
        dbq = 0.5 * np.sin(th_q)

        # Compute column residuals Delta_t (B, 2n)
        Delta = np.empty((B, n_cols), dtype=np.float64)
        for t in range(n_cols):
            S_t = np.sum(bp[:, pair_i[t]] * bq[:, pair_j[t]], axis=1)
            c_in = c[:, t - 1] if t >= 1 else 0.0
            c_out = c[:, t] if t < n_carries else 0.0
            Delta[:, t] = S_t + c_in - m_bits[t] - 2.0 * c_out

        # Lorentzian alignment & derivative
        s2 = sigma * sigma
        denom = s2 + Delta * Delta
        c_col = (s2 - Delta * Delta) / denom
        # Adaptive trust-region slope when |Delta| >> sigma so far-off columns still pull strongly
        s_eff = np.maximum(sigma, 0.5 * np.abs(Delta))
        se2 = s_eff * s_eff
        d_eff = se2 + Delta * Delta
        dcol_dDelta = -4.0 * se2 * Delta / (d_eff * d_eff)

        wcol = col_w * Kcol * dcol_dDelta  # (B, 2n)

        # Coordinate gradients
        gp = -q_ramp * bit_w * 2.0 * Kp * np.sin(2.0 * th_p)
        gq = -q_ramp * bit_w * 2.0 * Kq * np.sin(2.0 * th_q)
        gc = -q_ramp * carry_w * (2.0 * np.pi) * Kc * np.sin(2.0 * np.pi * c)

        # Accumulate column forces back to p, q, c
        for t in range(n_cols):
            wt = wcol[:, t : t + 1]  # (B, 1)
            ii = pair_i[t]
            jj = pair_j[t]
            gp[:, ii] += wt * (dbp[:, ii] * bq[:, jj])
            gq[:, jj] += wt * (bp[:, ii] * dbq[:, jj])
            if t >= 1:
                gc[:, t - 1] += wcol[:, t]
            if t < n_carries:
                gc[:, t] -= 2.0 * wcol[:, t]

        # Clamp boundary bits (p_0 = p_{n-1} = q_0 = q_{n-1} = 1)
        gp[:, 0] = 0.0
        gp[:, n - 1] = 0.0
        gq[:, 0] = 0.0
        gq[:, n - 1] = 0.0

        # Mild per-trajectory gradient clipping for explicit Euler stability
        gn2 = np.sum(gp * gp, axis=1) + np.sum(gq * gq, axis=1) + np.sum(gc * gc, axis=1)
        scale = np.minimum(1.0, 25.0 / np.sqrt(np.maximum(gn2, 1e-12)))[:, None]

        # Zero-mean matched thermal nudge if noise_amp > 0 (identical RNG draws across methods if seeded!)
        if rng is not None and T_noise > 0.0:
            np_n = rng.normal(0.0, T_noise, size=(B, n))
            nq_n = rng.normal(0.0, T_noise, size=(B, n))
            nc_n = rng.normal(0.0, T_noise * 0.5, size=(B, n_carries))
            np_n[:, 0] = 0.0
            np_n[:, n - 1] = 0.0
            nq_n[:, 0] = 0.0
            nq_n[:, n - 1] = 0.0
        else:
            np_n = nq_n = nc_n = 0.0

        th_p = th_p + dt * eta_x * (gp * scale) + np.sqrt(dt) * np_n
        th_q = th_q + dt * eta_x * (gq * scale) + np.sqrt(dt) * nq_n
        c = np.clip(c + dt * eta_x * (gc * scale) + np.sqrt(dt) * nc_n, -0.5, float(n) + 0.5)

        # Living bond updates
        if mode in ("living_no_reset", "living_reset", "living_mem_dual"):
            c_bp = np.cos(2.0 * th_p)
            c_bq = np.cos(2.0 * th_q)
            c_cc = np.cos(2.0 * np.pi * c)
            Kp = np.maximum(K_floor, Kp + dt * eta_K * (c_bp * r0_bessel_vec(Kp) - 2.0 * Kp / r_eff))
            Kq = np.maximum(K_floor, Kq + dt * eta_K * (c_bq * r0_bessel_vec(Kq) - 2.0 * Kq / r_eff))
            Kc = np.maximum(K_floor, Kc + dt * eta_K * (c_cc * r0_bessel_vec(Kc) - 2.0 * Kc / r_eff))

            if mode in ("living_no_reset", "living_reset"):
                # Standard Foundation.CLR on Kcol (will starve violated columns without reset — Lean Thm 5b!)
                Kcol = np.maximum(K_floor, Kcol + dt * eta_K * (c_col * r0_bessel_vec(Kcol) - 2.0 * Kcol / r_eff))
            else:
                # Dual-channel living MemComputing-style clause pressure:
                # Violated columns (1 - c_col > 0) GROW Kcol up to 6*K*, satisfied columns relax back to K*!
                viol = 0.5 * (1.0 - c_col)  # in [0, 1)
                Kcol = np.clip(Kcol + dt * eta_K * (4.0 * viol * KSTAR_5 - 0.6 * (Kcol - KSTAR_5)), 0.5 * KSTAR_5, 8.0 * KSTAR_5)

            if s == reset_every - 1:
                k_col_min_pre = float(np.min(Kcol))
                k_bit_min_pre = float(min(np.min(Kp[:, 1:-1]), np.min(Kq[:, 1:-1])))

            if mode == "living_reset" and reset_every > 0 and (s + 1) % reset_every == 0 and (s + 1) < n_steps:
                # R-J23 Zero-Knob Uniform Equilibrium Reset (preserving relaxed phases & carries!)
                Kp[:, :] = KSTAR_5
                Kq[:, :] = KSTAR_5
                Kc[:, :] = KSTAR_5
                Kcol[:, :] = KSTAR_5

        if (s + 1) % 20 == 0 or s == n_steps - 1:
            check_solutions(s + 1)

    # Final integer residual check
    bp_f = (0.5 * (1.0 - np.cos(th_p)) >= 0.5).astype(np.int64)
    bq_f = (0.5 * (1.0 - np.cos(th_q)) >= 0.5).astype(np.int64)
    bp_f[:, 0] = bp_f[:, n - 1] = 1
    bq_f[:, 0] = bq_f[:, n - 1] = 1
    c_f = np.rint(c).astype(np.int64)
    res_l1 = np.zeros(B, dtype=np.int64)
    for t in range(n_cols):
        S_t = np.sum(bp_f[:, pair_i[t]] * bq_f[:, pair_j[t]], axis=1)
        c_in = c_f[:, t - 1] if t >= 1 else 0
        c_out = c_f[:, t] if t < n_carries else 0
        res_l1 += np.abs(S_t + c_in - int(m_bits[t]) - 2 * c_out)

    k_col_mean_end = float(np.mean(Kcol))
    return {
        "n_solved": int(np.sum(solved_mask)),
        "solve_rate": float(np.mean(solved_mask)),
        "factor": found_factor,
        "med_res_l1": float(np.median(res_l1)),
        "min_res_l1": int(np.min(res_l1)),
        "k_col_min_pre": k_col_min_pre,
        "k_bit_min_pre": k_bit_min_pre,
        "k_col_mean_end": k_col_mean_end,
    }


def run_discrete_sa_baseline(M: int, n: int, B: int, n_steps: int, seed: int) -> dict:
    """Matched-budget vectorized discrete bit-flip simulated annealing on sum |Delta_t| (exact optimal carries)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 999]))
    bp = rng.integers(0, 2, size=(B, n), dtype=np.int64)
    bq = rng.integers(0, 2, size=(B, n), dtype=np.int64)
    bp[:, 0] = bp[:, n - 1] = 1
    bq[:, 0] = bq[:, n - 1] = 1
    pow2 = (1 << np.arange(n, dtype=np.int64))
    m_bits = int_to_bits(M, 2 * n).astype(np.int64)

    def energy(p_b: np.ndarray, q_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pv = p_b @ pow2
        qv = q_b @ pow2
        prod = pv * qv
        # Hamming distance of binary product from M (local bit-column error with exact carries!)
        xor_val = prod ^ M
        # Vectorized popcount up to 2n <= 60 bits
        e = np.zeros(B, dtype=np.int64)
        for bit in range(2 * n + 1):
            e += (xor_val >> bit) & 1
        return e, (prod == M) & (pv > 1) & (qv > 1)

    cur_e, hits = energy(bp, bq)
    solved = hits.copy()
    free_n = n - 2
    for s in range(n_steps):
        frac = s / max(n_steps - 1, 1)
        temp = 1.5 * ((0.08 / 1.5) ** frac)
        # Flip 1 random interior bit in p or q per trajectory
        which = rng.integers(0, 2 * free_n, size=B)
        is_p = which < free_n
        idx = 1 + (which % free_n)
        bp_new = bp.copy()
        bq_new = bq.copy()
        rows_p = np.where(is_p)[0]
        rows_q = np.where(~is_p)[0]
        bp_new[rows_p, idx[rows_p]] ^= 1
        bq_new[rows_q, idx[rows_q]] ^= 1
        new_e, new_hits = energy(bp_new, bq_new)
        dE = new_e - cur_e
        accept = (dE <= 0) | (rng.random(B) < np.exp(-np.maximum(dE, 0) / temp))
        bp[accept] = bp_new[accept]
        bq[accept] = bq_new[accept]
        cur_e[accept] = new_e[accept]
        solved |= new_hits
    return {"n_solved": int(np.sum(solved)), "solve_rate": float(np.mean(solved)), "med_ham": float(np.median(cur_e))}


def main():
    print("=" * 116)
    print("EXPERIMENT R-J25 DEV PROBE: COMPACT O(log M) CARRY-COUPLED BIT-OSCILLATOR CLR + R-J23 RESET (8 -> 24 BITS)")
    print("=" * 116)
    # n = factor bits (total semiprime bits = 2n, free oscillators = 4n - 5)
    for n, B, n_steps in [(4, 512, 1200), (5, 512, 1400), (6, 512, 1600), (7, 512, 1800), (8, 512, 2000), (10, 512, 2400), (12, 512, 2800)]:
        seed = 1_325_000 + n
        M, p_true, q_true = make_nbit_semiprime(n, seed)
        n_osc = 4 * n - 5
        rng_init = np.random.default_rng(np.random.SeedSequence([seed, 17]))
        th_p0 = rng_init.uniform(0.15, np.pi - 0.15, size=(B, n))
        th_q0 = rng_init.uniform(0.15, np.pi - 0.15, size=(B, n))
        c0 = rng_init.uniform(0.0, float(n) * 0.4, size=(B, 2 * n - 1))

        print(f"\n--- {2*n}-bit M = {M} ({p_true} x {q_true}) | factor n={n} bits | {n_osc} compact oscillators | B={B} traj ---")
        for mode in ("frozen_K", "living_no_reset", "living_reset", "living_mem_dual"):
            t0 = time.perf_counter()
            rng_run = np.random.default_rng(np.random.SeedSequence([seed, 42]))
            out = run_continuous_bit_oscillators(
                M, n, th_p0, th_q0, c0, mode=mode, n_steps=n_steps, reset_every=n_steps // 5, rng=rng_run
            )
            dt_s = time.perf_counter() - t0
            print(
                f"  {mode:<16} | solved={out['n_solved']:>3}/{B} ({100*out['solve_rate']:>5.1f}%) | "
                f"fac={str(out['factor']):>5} | med/min |Delta|1={out['med_res_l1']:>4.1f}/{out['min_res_l1']:<2} | "
                f"Kcol(pre/end)={out['k_col_min_pre']:.3f}/{out['k_col_mean_end']:.3f} | Kbit_pre={out['k_bit_min_pre']:.3f} | {dt_s:.2f}s"
            )
        t0 = time.perf_counter()
        sa = run_discrete_sa_baseline(M, n, B, n_steps, seed)
        print(
            f"  {'discrete_sa':<16} | solved={sa['n_solved']:>3}/{B} ({100*sa['solve_rate']:>5.1f}%) | "
            f"med_ham={sa['med_ham']:>4.1f} | {time.perf_counter()-t0:.2f}s"
        )


if __name__ == "__main__":
    main()

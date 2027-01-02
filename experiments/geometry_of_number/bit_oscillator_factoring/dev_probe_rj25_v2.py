"""DEV Probe v2 for Experiment R-J25:
Testing the Carry-Slider Breakthrough (fast adiabatic real carries c_t with carry_w = 0 during
search, eliminating artificial integer-carry pinning while preserving exact telescoping P(x)*P(y) = M
via Lean Thms 1 & 2!) + exact comparison of:
  1. frozen_K        : Fixed K_bit = K_col = K* (dK/dt = 0)
  2. living_no_reset : Living Foundation.CLR without reset (tests Lean Thm 5b clause starvation!)
  3. living_reset    : Living Foundation.CLR + periodic R-J23 uniform resets K <- K*
  4. living_mem_dual : Living CLR ridge-melting on bits + self-amplifying clause pressure on K_col
  5. discrete_sa     : Matched-step discrete bit-flip simulated annealing

Runs fast across 8 -> 28 bits (B = 512 trajectories) to map the exact scaling law!
"""
from __future__ import annotations

import time
import numpy as np

from dev_probe_rj25 import (
    KSTAR_5,
    int_to_bits,
    make_nbit_semiprime,
    r0_bessel_vec,
    run_discrete_sa_baseline,
)


def run_fast_carry_slider(
    M: int,
    n: int,
    theta_p0: np.ndarray,
    theta_q0: np.ndarray,
    *,
    mode: str,  # 'frozen_K' | 'living_no_reset' | 'living_reset' | 'living_mem_dual'
    n_steps: int = 1200,
    reset_every: int = 240,
    dt: float = 0.04,
    eta_x: float = 0.35,
    eta_c: float = 2.5,
    eta_K: float = 0.90,
    r_eff: float = 5.0,
    bit_w: float = 0.30,
    col_w: float = 3.0,
    noise_amp: float = 0.14,
    rng: np.random.Generator | None = None,
) -> dict:
    """Carry-slider living bit-oscillator integrator:
    - Bits p_1..p_{n-2}, q_1..q_{n-2} evolve via U(1) phase oscillators b(theta) = (1 - cos theta)/2
      with living Foundation.CLR bit-quantization bonds Kp, Kq.
    - Carries c_1..c_{2n-1} are FAST continuous real sliders (carry_w = 0, eta_c >> eta_x),
      following exact linear tridiagonal carry-conservation equilibrium (or fast gradient flow)
      so flipping a bit never gets trapped by artificial carry-integer pinning!
    - By Lean Thm 1a (telescoping over R) + Thm 2, Delta_t = 0 for all t with binary p, q forces
      p * q = M AND automatically forces c_t to be exact integers in {0, ..., n}!
    """
    B = theta_p0.shape[0]
    m_bits = int_to_bits(M, 2 * n)
    th_p = theta_p0.copy()
    th_q = theta_q0.copy()
    th_p[:, 0] = th_p[:, n - 1] = np.pi
    th_q[:, 0] = th_q[:, n - 1] = np.pi

    n_cols = 2 * n
    n_carries = 2 * n - 1
    pair_i = [np.array([i for i in range(n) if 0 <= t - i < n], dtype=np.int64) for t in range(n_cols)]
    pair_j = [np.array([t - i for i in range(n) if 0 <= t - i < n], dtype=np.int64) for t in range(n_cols)]

    # Initialize carries from exact forward propagation of initial bits!
    bp0 = 0.5 * (1.0 - np.cos(th_p))
    bq0 = 0.5 * (1.0 - np.cos(th_q))
    c = np.zeros((B, n_carries), dtype=np.float64)
    for t in range(n_carries):
        S_t = np.sum(bp0[:, pair_i[t]] * bq0[:, pair_j[t]], axis=1)
        c_in = c[:, t - 1] if t >= 1 else 0.0
        c[:, t] = np.clip(0.5 * (S_t + c_in - m_bits[t]), 0.0, float(n))

    Kp = np.full((B, n), KSTAR_5, dtype=np.float64)
    Kq = np.full((B, n), KSTAR_5, dtype=np.float64)
    Kcol = np.full((B, n_cols), KSTAR_5, dtype=np.float64)
    K_floor = 1e-6

    solved_mask = np.zeros(B, dtype=bool)
    found_factor = None
    pow2 = (1 << np.arange(n, dtype=np.int64))

    def check_solutions():
        nonlocal found_factor
        bp = (0.5 * (1.0 - np.cos(th_p)) >= 0.5).astype(np.int64)
        bq = (0.5 * (1.0 - np.cos(th_q)) >= 0.5).astype(np.int64)
        bp[:, 0] = bp[:, n - 1] = 1
        bq[:, 0] = bq[:, n - 1] = 1
        pv = bp @ pow2
        qv = bq @ pow2
        hits = (pv * qv == M) & (pv > 1) & (qv > 1)
        newly = hits & (~solved_mask)
        if np.any(newly):
            solved_mask[newly] = True
            if found_factor is None:
                i0 = int(np.argmax(newly))
                found_factor = int(min(pv[i0], qv[i0]))

    k_col_min_pre = KSTAR_5
    k_bit_min_pre = KSTAR_5

    for s in range(n_steps):
        frac = s / max(n_steps - 1, 1)
        sigma = 1.6 * ((0.30 / 1.6) ** frac)
        q_ramp = 0.35 + 1.2 * frac
        T_noise = noise_amp * (1.0 - 0.90 * frac)

        bp = 0.5 * (1.0 - np.cos(th_p))
        bq = 0.5 * (1.0 - np.cos(th_q))
        dbp = 0.5 * np.sin(th_p)
        dbq = 0.5 * np.sin(th_q)

        # Exact column residuals
        Delta = np.empty((B, n_cols), dtype=np.float64)
        for t in range(n_cols):
            S_t = np.sum(bp[:, pair_i[t]] * bq[:, pair_j[t]], axis=1)
            c_in = c[:, t - 1] if t >= 1 else 0.0
            c_out = c[:, t] if t < n_carries else 0.0
            Delta[:, t] = S_t + c_in - m_bits[t] - 2.0 * c_out

        s2 = sigma * sigma
        c_col = (s2 - Delta * Delta) / (s2 + Delta * Delta)
        s_eff = np.maximum(sigma, 0.5 * np.abs(Delta))
        se2 = s_eff * s_eff
        d_eff = se2 + Delta * Delta
        dcol_dDelta = -4.0 * se2 * Delta / (d_eff * d_eff)

        wcol = col_w * Kcol * dcol_dDelta

        gp = -q_ramp * bit_w * 2.0 * Kp * np.sin(2.0 * th_p)
        gq = -q_ramp * bit_w * 2.0 * Kq * np.sin(2.0 * th_q)
        gc = np.zeros((B, n_carries), dtype=np.float64)

        for t in range(n_cols):
            wt = wcol[:, t : t + 1]
            ii = pair_i[t]
            jj = pair_j[t]
            gp[:, ii] += wt * (dbp[:, ii] * bq[:, jj])
            gq[:, jj] += wt * (bp[:, ii] * dbq[:, jj])
            if t >= 1:
                gc[:, t - 1] += wcol[:, t]
            if t < n_carries:
                gc[:, t] -= 2.0 * wcol[:, t]

        gp[:, 0] = gp[:, n - 1] = 0.0
        gq[:, 0] = gq[:, n - 1] = 0.0

        gn_b = np.sqrt(np.maximum(np.sum(gp * gp, axis=1) + np.sum(gq * gq, axis=1), 1e-12))
        sc_b = np.minimum(1.0, 20.0 / gn_b)[:, None]
        gn_c = np.sqrt(np.maximum(np.sum(gc * gc, axis=1), 1e-12))
        sc_c = np.minimum(1.0, 30.0 / gn_c)[:, None]

        if rng is not None and T_noise > 0.0:
            np_n = rng.normal(0.0, T_noise, size=(B, n))
            nq_n = rng.normal(0.0, T_noise, size=(B, n))
            np_n[:, 0] = np_n[:, n - 1] = 0.0
            nq_n[:, 0] = nq_n[:, n - 1] = 0.0
        else:
            np_n = nq_n = 0.0

        th_p = th_p + dt * eta_x * (gp * sc_b) + np.sqrt(dt) * np_n
        th_q = th_q + dt * eta_x * (gq * sc_b) + np.sqrt(dt) * nq_n
        # Fast continuous carry slider (carry_w = 0, no artificial integer carry trapping!)
        c = np.clip(c + dt * eta_c * (gc * sc_c), -0.5, float(n) + 0.5)

        if mode in ("living_no_reset", "living_reset", "living_mem_dual"):
            Kp = np.maximum(K_floor, Kp + dt * eta_K * (np.cos(2.0 * th_p) * r0_bessel_vec(Kp) - 2.0 * Kp / r_eff))
            Kq = np.maximum(K_floor, Kq + dt * eta_K * (np.cos(2.0 * th_q) * r0_bessel_vec(Kq) - 2.0 * Kq / r_eff))
            if mode in ("living_no_reset", "living_reset"):
                Kcol = np.maximum(K_floor, Kcol + dt * eta_K * (c_col * r0_bessel_vec(Kcol) - 2.0 * Kcol / r_eff))
            else:
                viol = 0.5 * (1.0 - c_col)
                Kcol = np.clip(Kcol + dt * eta_K * (4.0 * viol * KSTAR_5 - 0.6 * (Kcol - KSTAR_5)), 0.5 * KSTAR_5, 8.0 * KSTAR_5)

            if s == reset_every - 1:
                k_col_min_pre = float(np.min(Kcol))
                k_bit_min_pre = float(min(np.min(Kp[:, 1:-1]), np.min(Kq[:, 1:-1])))

            if mode == "living_reset" and reset_every > 0 and (s + 1) % reset_every == 0 and (s + 1) < n_steps:
                Kp[:, :] = KSTAR_5
                Kq[:, :] = KSTAR_5
                Kcol[:, :] = KSTAR_5

        if (s + 1) % 20 == 0 or s == n_steps - 1:
            check_solutions()

    # Exact bit-product Hamming error at end
    bp_f = (0.5 * (1.0 - np.cos(th_p)) >= 0.5).astype(np.int64)
    bq_f = (0.5 * (1.0 - np.cos(th_q)) >= 0.5).astype(np.int64)
    bp_f[:, 0] = bp_f[:, n - 1] = 1
    bq_f[:, 0] = bq_f[:, n - 1] = 1
    xor_v = (bp_f @ pow2) * (bq_f @ pow2) ^ M
    ham = np.zeros(B, dtype=np.int64)
    for b in range(2 * n + 1):
        ham += (xor_v >> b) & 1

    return {
        "n_solved": int(np.sum(solved_mask)),
        "solve_rate": float(np.mean(solved_mask)),
        "factor": found_factor,
        "med_ham": float(np.median(ham)),
        "min_ham": int(np.min(ham)),
        "k_col_min_pre": k_col_min_pre,
        "k_col_mean_end": float(np.mean(Kcol)),
        "k_bit_min_pre": k_bit_min_pre,
    }


def main():
    print("=" * 116)
    print("EXPERIMENT R-J25 DEV PROBE v2: FAST CARRY-SLIDER LIVING CLR + R-J23 RESET vs MEM-DUAL vs DISCRETE SA (8 -> 24 BITS)")
    print("=" * 116)
    for n, B, n_steps in [(4, 512, 800), (5, 512, 1000), (6, 512, 1200), (7, 512, 1400), (8, 512, 1600), (10, 512, 2000), (12, 512, 2400)]:
        seed = 1_326_000 + n
        M, p_true, q_true = make_nbit_semiprime(n, seed)
        rng_init = np.random.default_rng(np.random.SeedSequence([seed, 19]))
        th_p0 = rng_init.uniform(0.15, np.pi - 0.15, size=(B, n))
        th_q0 = rng_init.uniform(0.15, np.pi - 0.15, size=(B, n))

        print(f"\n--- {2*n}-bit M = {M} ({p_true} x {q_true}) | factor n={n} bits | {4*n-5} oscillators | B={B} traj ---")
        for mode in ("frozen_K", "living_no_reset", "living_reset", "living_mem_dual"):
            t0 = time.perf_counter()
            rng_run = np.random.default_rng(np.random.SeedSequence([seed, 42]))
            out = run_fast_carry_slider(M, n, th_p0, th_q0, mode=mode, n_steps=n_steps, reset_every=n_steps // 5, rng=rng_run)
            print(
                f"  {mode:<16} | solved={out['n_solved']:>3}/{B} ({100*out['solve_rate']:>5.1f}%) | "
                f"fac={str(out['factor']):>5} | med/min ham={out['med_ham']:>4.1f}/{out['min_ham']:<2} | "
                f"Kcol(pre/end)={out['k_col_min_pre']:.3f}/{out['k_col_mean_end']:.3f} | {time.perf_counter()-t0:.2f}s"
            )
        t0 = time.perf_counter()
        sa = run_discrete_sa_baseline(M, n, B, n_steps, seed)
        print(
            f"  {'discrete_sa':<16} | solved={sa['n_solved']:>3}/{B} ({100*sa['solve_rate']:>5.1f}%) | "
            f"med_ham={sa['med_ham']:>4.1f} | {time.perf_counter()-t0:.2f}s"
        )


if __name__ == "__main__":
    main()

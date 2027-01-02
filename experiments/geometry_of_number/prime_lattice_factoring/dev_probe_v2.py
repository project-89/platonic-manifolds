"""DEV Probe v2 for Experiment R-J24:
1. Calibrate Schnorr C_scale & factor-base size k so real factorizations happen at 20..44 bits.
2. Fix the K_int vs grad_log stiffness balance in living Foundation.CLR + R-J23 reset so the
   oscillators actually glide along the log hyperplane sum(x_i log p_i) = log M BEFORE locking
   into integer lattice cells!
3. Test head-to-head:
   - lll_babai        (Schnorr LLL + Babai CVP across random basis permutations)
   - lll_living_clr   (Unimodular LLL basis + living Foundation.CLR ridge-softening + R-J23 K<-K* reset)
   - lll_frozen       (Matched unimodular LLL basis + frozen-K continuous descent, dK/dt = 0)
   - raw_living_clr   (ZERO LLL: pure living Foundation.CLR hyperplane glide + R-J23 K<-K* reset)
   - raw_frozen       (ZERO LLL: frozen-K continuous descent)
"""
from __future__ import annotations

import math
import time
import numpy as np

from dev_probe import (
    KSTAR_5,
    babai_nearest_plane,
    build_schnorr_basis,
    eval_exponent_vector,
    extract_factor_gf2,
    first_k_primes,
    lll_reduce,
    make_balanced_semiprime,
    r0_bessel_vec,
)


def run_hyperplane_living_lattice(
    log_p: np.ndarray,
    log_M: float,
    x0: np.ndarray,
    *,
    living: bool,
    reset_pulse: bool,
    U_basis: np.ndarray | None = None,
    r_eff: float = 5.0,
    mu_norm: float = 0.05,
    log_stiff: float = 40.0,
    int_weight: float = 0.25,
    eta_x: float = 0.015,
    eta_K: float = 0.35,
    dt: float = 0.02,
    n_stage1: int = 300,
    n_stage2: int = 200,
    sigma_log: float = 0.15,
) -> tuple[np.ndarray, float]:
    """Balanced living Foundation.CLR prime-base lattice integrator (Lean Thms 4 & 5).

    Key physical fix from v1:
    - Keeps log-clash scale sigma_log wide enough during Stage 1 that grad_log never vanishes
      (avoiding flat-tail Lorentzian extinction), then tightens in Stage 2 after R-J23 K <- K* reset.
    - Balances integer quantization weight `int_weight` against `log_stiff` so coordinates actually
      glide across half-integer ridges (where living CLR softens K_int via Thm 5a!) to shrink
      BOTH |delta| and ||x||^2 before locking onto integer lattice points.
    """
    k = len(log_p)
    if U_basis is not None:
        U_f = U_basis.astype(np.float64)
        eff_log = U_f @ log_p
        G_norm = U_f @ U_f.T
    else:
        eff_log = log_p
        G_norm = None

    eff_log_norm2 = float(np.dot(eff_log, eff_log)) + 1e-12
    z = x0.astype(np.float64, copy=True)

    # Start with living bonds at equilibrium K*
    K_int = np.full(k, KSTAR_5, dtype=np.float64)
    K_log = np.array([KSTAR_5], dtype=np.float64)
    K_floor = 1e-12

    def integrate(n_steps: int, sig_hi: float, sig_lo: float, int_scale: float):
        nonlocal z, K_int, K_log
        for s in range(n_steps):
            frac = s / max(n_steps - 1, 1)
            sigma = sig_hi * ((sig_lo / sig_hi) ** frac)
            delta = float(np.dot(z, eff_log) - log_M)
            # Adaptive-scale normalized Lorentzian alignment (bounded in (-1, 1], peak at delta=0)
            s_eff = max(sigma, 0.5 * abs(delta)) if s < n_steps // 3 else sigma
            denom = s_eff * s_eff + delta * delta
            c_log = (s_eff * s_eff - delta * delta) / denom
            dclog_ddelta = -4.0 * s_eff * s_eff * delta / (denom * denom)

            c_int = np.cos(2.0 * np.pi * z)
            grad_int = -int_scale * (2.0 * np.pi) * K_int * np.sin(2.0 * np.pi * z)
            # Scale log gradient by 1 / ||eff_log||^2 so step size is dimension-invariant
            grad_log = (log_stiff / eff_log_norm2) * K_log[0] * dclog_ddelta * eff_log
            if G_norm is not None:
                grad_norm = -mu_norm * (G_norm @ z)
            else:
                grad_norm = -mu_norm * z

            grad_z = grad_int + grad_log + grad_norm
            gnorm = float(np.linalg.norm(grad_z))
            if gnorm > 40.0:
                grad_z = grad_z * (40.0 / gnorm)
            z = z + dt * eta_x * grad_z

            if living:
                r0_i = r0_bessel_vec(K_int)
                K_int = np.maximum(K_floor, K_int + dt * eta_K * (c_int * r0_i - 2.0 * K_int / r_eff))
                r0_l = r0_bessel_vec(K_log)
                K_log = np.maximum(K_floor, K_log + dt * eta_K * (c_log * r0_l - 2.0 * K_log / r_eff))

    # Stage 1: glide + soften ridges (living CLR drops K_int at half-integers!)
    integrate(n_stage1, sigma_log, sigma_log * 0.05, int_weight)
    if reset_pulse and living:
        # R-J23 Zero-Knob Uniform Equilibrium Reset (preserving relaxed coordinates z)
        K_int[:] = KSTAR_5
        K_log[:] = KSTAR_5
    # Stage 2: lock onto sharp integer lattice cell on the hyperplane
    integrate(n_stage2, sigma_log * 0.05, sigma_log * 0.005, int_weight * 2.0)

    z_int = np.rint(z).astype(np.int64)
    e_int = (z_int @ U_basis) if U_basis is not None else z_int
    final_delta = abs(float(np.dot(e_int.astype(np.float64), log_p) - log_M))
    return e_int, final_delta


def main():
    print("=" * 100)
    print("PART 1: OPTIMAL C_SCALE SWEEP FOR SCHNORR LLL ON 20-BIT & 28-BIT SEMIPRIMES")
    print("=" * 100)
    for bits, k in [(20, 22), (28, 30), (36, 42)]:
        M, p_true, q_true = make_balanced_semiprime(bits, 1_311_000 + bits)
        primes = first_k_primes(k)
        log_M = math.log(M)
        print(f"\n  [{bits}-bit M={M} ({p_true}x{q_true}), k={k} (p_max={primes[-1]})]")
        for C_scale in [10.0, 50.0, 200.0, 1000.0, 5000.0, 25000.0, 1e5]:
            rng = np.random.default_rng(np.random.SeedSequence([1_311_000 + bits, int(C_scale)]))
            rels = []
            seen = set()
            log_ws, clashes, l1s = [], [], []
            for _ in range(80):
                B, _ = build_schnorr_basis(primes, C_scale, rng)
                B_red, U = lll_reduce(B, delta=0.99)
                target = np.zeros(k + 1, dtype=np.float64)
                target[k] = C_scale * log_M
                c = babai_nearest_plane(B_red, target)
                ev = eval_exponent_vector(c @ U, primes, M)
                if ev is None:
                    continue
                log_ws.append(ev["log_w"])
                clashes.append(ev["log_clash"])
                l1s.append(ev["l1"])
                if ev["smooth"] and ev["e"] not in seen:
                    seen.add(ev["e"])
                    rels.append(ev)
            fac = extract_factor_gf2(rels, primes, M)
            print(
                f"    C={C_scale:>8.0f} | smooth={len(rels):>2}/{k+1:<2} ({100*len(rels)/80:>5.1f}%) | "
                f"med log2|w|={np.median(log_ws):>5.2f} (min {np.min(log_ws):>5.2f}) | "
                f"med |d_log|={np.median(clashes):.2e} | med ||e||1={np.median(l1s):>4.1f} | fac={fac}"
            )

    print("\n" + "=" * 100)
    print("PART 2: HEAD-TO-HEAD — LLL/BABAI vs LIVING CLR + R-J23 RESET vs FROZEN (20 -> 44 BITS)")
    print("=" * 100)
    configs = [
        (20, 22, 120, 500.0),
        (28, 30, 180, 2500.0),
        (36, 40, 220, 10000.0),
        (44, 48, 220, 40000.0),
    ]
    for bits, k, n_trials, C_scale in configs:
        seed = 1_312_000 + bits
        M, p_true, q_true = make_balanced_semiprime(bits, seed)
        primes = first_k_primes(k)
        assert p_true > primes[-1] and q_true > primes[-1]
        log_p = np.log(np.array(primes, dtype=np.float64))
        log_M = math.log(M)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 303]))
        print(f"\n--- {bits}-bit M = {M} ({p_true} x {q_true}) | dim k = {k} (p_max = {primes[-1]}) ---")

        methods = ("lll_babai", "raw_frozen", "raw_living_reset", "red_frozen", "red_living_reset")
        res = {m: {"rels": [], "seen": set(), "log_ws": [], "clashes": [], "l1s": [], "time": 0.0} for m in methods}

        def rec(m: str, e_vec: np.ndarray):
            ev = eval_exponent_vector(e_vec, primes, M)
            if ev is None:
                return
            res[m]["log_ws"].append(ev["log_w"])
            res[m]["clashes"].append(ev["log_clash"])
            res[m]["l1s"].append(ev["l1"])
            if ev["smooth"] and ev["e"] not in res[m]["seen"]:
                res[m]["seen"].add(ev["e"])
                res[m]["rels"].append(ev)

        # 1. LLL + Babai (also collect reduced bases + continuous preimages for red_* methods)
        t0 = time.perf_counter()
        red_seeds = []
        for t in range(n_trials):
            B, _ = build_schnorr_basis(primes, C_scale, rng)
            B_red, U = lll_reduce(B, delta=0.99)
            target = np.zeros(k + 1, dtype=np.float64)
            target[k] = C_scale * log_M
            c = babai_nearest_plane(B_red, target)
            rec("lll_babai", c @ U)
            if t < 10:
                z_ls, *_ = np.linalg.lstsq(B_red.T, target, rcond=None)
                red_seeds.append((U, z_ls))
        res["lll_babai"]["time"] = time.perf_counter() - t0

        # 2 & 3. Raw hyperplane starts (ZERO LLL)
        raw_starts = []
        for _ in range(n_trials):
            x0 = rng.normal(0.0, 0.5, size=k)
            x0 += ((log_M - float(np.dot(x0, log_p))) / float(np.dot(log_p, log_p))) * log_p
            raw_starts.append(x0)

        for m, liv, rst in [("raw_frozen", False, False), ("raw_living_reset", True, True)]:
            t0 = time.perf_counter()
            for x0 in raw_starts:
                e_vec, _ = run_hyperplane_living_lattice(
                    log_p, log_M, x0, living=liv, reset_pulse=rst, U_basis=None,
                    mu_norm=0.08, log_stiff=60.0, int_weight=0.18, sigma_log=0.40,
                )
                rec(m, e_vec)
            res[m]["time"] = time.perf_counter() - t0

        # 4 & 5. Reduced unimodular basis starts (perturb around z_ls across the 10 reduced bases)
        red_inits = []
        for t in range(n_trials):
            U_b, z_ls = red_seeds[t % len(red_seeds)]
            z0 = z_ls + rng.normal(0.0, 0.55, size=k)
            red_inits.append((U_b, z0))

        for m, liv, rst in [("red_frozen", False, False), ("red_living_reset", True, True)]:
            t0 = time.perf_counter()
            for U_b, z0 in red_inits:
                e_vec, _ = run_hyperplane_living_lattice(
                    log_p, log_M, z0, living=liv, reset_pulse=rst, U_basis=U_b,
                    mu_norm=0.015, log_stiff=40.0, int_weight=0.20, sigma_log=0.15,
                )
                rec(m, e_vec)
            res[m]["time"] = time.perf_counter() - t0

        print(f"  {'Method':<18} | {'Smooth':>7} | {'Yield':>6} | {'Med log2|w| (min)':>18} | {'Med |d_log|':>11} | {'Med ||e||1':>10} | {'Factored?':>14} | {'Time':>5}")
        print("  " + "-" * 102)
        for m in methods:
            d = res[m]
            n_sm = len(d["rels"])
            fac = extract_factor_gf2(d["rels"], primes, M)
            fac_str = f"YES ({fac})" if fac else "no"
            med_w = float(np.median(d["log_ws"])) if d["log_ws"] else float("nan")
            min_w = float(np.min(d["log_ws"])) if d["log_ws"] else float("nan")
            med_c = float(np.median(d["clashes"])) if d["clashes"] else float("nan")
            med_l1 = float(np.median(d["l1s"])) if d["l1s"] else float("nan")
            print(
                f"  {m:<18} | {n_sm:>3}/{k+1:<3} | {100*n_sm/n_trials:>5.1f}% | "
                f"{med_w:>6.2f} ({min_w:>6.2f})   | {med_c:>11.2e} | {med_l1:>10.1f} | {fac_str:>14} | {d['time']:>4.1f}s"
            )


if __name__ == "__main__":
    main()

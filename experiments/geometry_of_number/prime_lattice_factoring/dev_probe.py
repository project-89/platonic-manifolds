"""DEV Exploratory Physics Probe for Experiment R-J24:
Compact Logarithmic Prime-Base Lattice Factoring on Living Foundation.CLR.

Compares head-to-head across balanced semiprimes M = p * q (20 to 60 bits,
with p, q strictly above the factor base so trial division gets 0%):
  1. lll_babai        : Discrete Schnorr LLL + Babai CVP rounding (random basis perms)
  2. raw_frozen       : Frozen-K (dK/dt = 0) continuous ascent in raw R^k
  3. raw_living_reset : Living Foundation.CLR (dK/dt != 0) + R-J23 K <- K* reset in raw R^k
  4. red_frozen       : Frozen-K continuous ascent in unimodular LLL-reduced coords
  5. red_living_reset : Living Foundation.CLR + R-J23 K <- K* reset in reduced coords

Zero neural networks, zero training, pure physics/math/geometry.
"""
from __future__ import annotations

import math
import time
import numpy as np


# ==============================================================================
# 1. Number Theory Helpers (Exact Python int arithmetic)
# ==============================================================================

def first_k_primes(k: int) -> list[int]:
    primes: list[int] = []
    n = 2
    while len(primes) < k:
        is_p = True
        for p in primes:
            if p * p > n:
                break
            if n % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(n)
        n += 1 if n == 2 else 2
    return primes


def is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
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


def make_balanced_semiprime(bits: int, seed: int) -> tuple[int, int, int]:
    """Generate a balanced semiprime M = p * q of exact bit-length `bits` (or bits-1..bits)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    half = bits // 2
    lo = 1 << (half - 1)
    hi = (1 << half) - 1

    def next_prime(rng_obj) -> int:
        while True:
            cand = int(rng_obj.integers(lo, hi, dtype=np.int64)) | 1
            if is_probable_prime(cand):
                return cand

    p = next_prime(rng)
    q = next_prime(rng)
    while q == p:
        q = next_prime(rng)
    if p > q:
        p, q = q, p
    return p * q, p, q


def factor_over_base(val: int, primes: list[int]) -> list[int] | None:
    """Exact trial division over compact prime base. Returns exponent vector iff val is p_k-smooth."""
    if val <= 0:
        return None
    exps = [0] * len(primes)
    rem = val
    for i, p in enumerate(primes):
        while rem % p == 0:
            rem //= p
            exps[i] += 1
        if rem == 1:
            return exps
    return exps if rem == 1 else None


def eval_exponent_vector(e: np.ndarray, primes: list[int], M: int) -> dict | None:
    """Evaluate integer exponent vector e in Z^k for smooth relation u - v*M = s*w."""
    e_int = [int(v) for v in e]
    if all(v == 0 for v in e_int):
        return None
    l1 = sum(abs(v) for v in e_int)
    # Guard against astronomically huge exponent vectors (> 500 bits)
    if l1 > 400:
        return None
    u = 1
    v = 1
    pos_e = [0] * len(primes)
    for i, (ei, p) in enumerate(zip(e_int, primes)):
        if ei > 0:
            u *= p ** ei
            pos_e[i] = ei
        elif ei < 0:
            v *= p ** (-ei)
    diff = u - v * M
    if diff == 0:
        return None
    sign_bit = 1 if diff < 0 else 0
    w = abs(diff)
    if w == u:
        return None
    # Quick exact gcd check (lucky direct factor!)
    g = math.gcd(w, M)
    if 1 < g < M:
        return {
            "e": tuple(e_int),
            "u": u,
            "v": v,
            "w": w,
            "sign_bit": sign_bit,
            "smooth": True,
            "direct_factor": g,
            "f_exps": None,
            "pos_e": pos_e,
            "log_w": math.log2(w),
            "log_clash": abs(math.log(u) - math.log(v) - math.log(M)),
            "l1": l1,
        }
    f_exps = factor_over_base(w, primes)
    return {
        "e": tuple(e_int),
        "u": u,
        "v": v,
        "w": w,
        "sign_bit": sign_bit,
        "smooth": f_exps is not None,
        "direct_factor": None,
        "f_exps": f_exps,
        "pos_e": pos_e,
        "log_w": math.log2(w),
        "log_clash": abs(math.log(u) - math.log(v) - math.log(M)),
        "l1": l1,
    }


def extract_factor_gf2(rels: list[dict], primes: list[int], M: int) -> int | None:
    """Exact GF(2) Gaussian elimination over collected smooth relations (Lean Thms 1 & 2)."""
    for r in rels:
        if r.get("direct_factor") is not None:
            return r["direct_factor"]
    if not rels:
        return None
    k = len(primes)
    # Build parity rows as Python bitmasks: bit 0 = sign_bit, bits 1..k = (pos_e[i] + f_exps[i]) % 2
    n_rels = len(rels)
    pivots: dict[int, tuple[int, int]] = {}  # pivot_bit -> (row_mask, comb_mask)
    null_vecs: list[int] = []
    for idx, r in enumerate(rels):
        row = r["sign_bit"]
        pos_e = r["pos_e"]
        f_e = r["f_exps"]
        for i in range(k):
            if (pos_e[i] + f_e[i]) & 1:
                row |= 1 << (i + 1)
        comb = 1 << idx
        while row:
            msb = row.bit_length() - 1
            if msb in pivots:
                p_row, p_comb = pivots[msb]
                row ^= p_row
                comb ^= p_comb
            else:
                pivots[msb] = (row, comb)
                break
        else:
            null_vecs.append(comb)

    # Test every nullspace vector for nontrivial gcd(X - Y, M)
    for comb in null_vecs:
        tot_e = [0] * k
        Y = 1
        c = comb
        idx = 0
        while c:
            if c & 1:
                r = rels[idx]
                for i in range(k):
                    tot_e[i] += r["pos_e"][i] + r["f_exps"][i]
                Y = (Y * (r["w"] % M)) % M
            c >>= 1
            idx += 1
        X = 1
        for i, p in enumerate(primes):
            assert tot_e[i] % 2 == 0
            if tot_e[i] > 0:
                X = (X * pow(p, tot_e[i] // 2, M)) % M
        for cand in (abs(X - Y), X + Y):
            g = math.gcd(cand, M)
            if 1 < g < M:
                return g
    return None


# ==============================================================================
# 2. Foundation Bessel R0(K) & Exact LLL Lattice Reduction
# ==============================================================================

def r0_bessel_vec(K: np.ndarray) -> np.ndarray:
    """18-stage Gauss continued fraction for I_1(K)/I_0(K) (<= 1e-15 accuracy)."""
    K = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(K)
    mask = K > 1e-14
    km = K[mask]
    # Use continued fraction I_1(K)/I_0(K) = 1 / (2/K + 1 / (4/K + ...))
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


def lll_reduce(B_in: np.ndarray, delta: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """Standard LLL reduction returning (B_red, U_unimodular) with B_red = U @ B_in (rows are basis vectors)."""
    B = np.array(B_in, dtype=np.float64, copy=True)
    n = B.shape[0]
    U = np.eye(n, dtype=np.int64)

    def gram_schmidt(mat: np.ndarray):
        Bstar = np.zeros_like(mat)
        mu = np.zeros((n, n), dtype=np.float64)
        norm2 = np.zeros(n, dtype=np.float64)
        for i in range(n):
            v = mat[i].copy()
            for j in range(i):
                if norm2[j] > 1e-30:
                    mu[i, j] = float(np.dot(mat[i], Bstar[j]) / norm2[j])
                    v -= mu[i, j] * Bstar[j]
            Bstar[i] = v
            norm2[i] = float(np.dot(v, v))
        return Bstar, mu, norm2

    Bstar, mu, norm2 = gram_schmidt(B)
    k = 1
    max_iters = 50000
    iters = 0
    while k < n and iters < max_iters:
        iters += 1
        # Size-reduce
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(round(mu[k, j]))
                if q != 0:
                    B[k] -= q * B[j]
                    U[k] -= q * U[j]
                    mu[k, :j + 1] -= q * mu[j, :j + 1]
        # Lovasz condition
        if norm2[k] >= (delta - mu[k, k - 1] ** 2) * norm2[k - 1]:
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            U[[k, k - 1]] = U[[k - 1, k]]
            Bstar, mu, norm2 = gram_schmidt(B)
            k = max(k - 1, 1)
    return B, U


def babai_nearest_plane(B_red: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Babai nearest-plane CVP returning integer coeffs c in Z^n minimizing ||c @ B_red - target||."""
    n = B_red.shape[0]
    Bstar = np.zeros_like(B_red)
    norm2 = np.zeros(n, dtype=np.float64)
    for i in range(n):
        v = B_red[i].copy()
        for j in range(i):
            if norm2[j] > 1e-30:
                mu = float(np.dot(B_red[i], Bstar[j]) / norm2[j])
                v -= mu * Bstar[j]
        Bstar[i] = v
        norm2[i] = float(np.dot(v, v))
    rem = target.copy()
    coeffs = np.zeros(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        if norm2[i] > 1e-30:
            ci = int(round(float(np.dot(rem, Bstar[i]) / norm2[i])))
            coeffs[i] = ci
            rem -= ci * B_red[i]
    return coeffs


def build_schnorr_basis(primes: list[int], C_scale: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Schnorr prime-base lattice: k rows in R^{k+1}, diag weights = sqrt(f_i * log p_i), last col = C * log p_i."""
    k = len(primes)
    log_p = np.log(np.array(primes, dtype=np.float64))
    # Random permutation / slight diagonal weighting per Schnorr (2021)
    w = np.sqrt(log_p) * rng.uniform(0.85, 1.15, size=k)
    B = np.zeros((k, k + 1), dtype=np.float64)
    for i in range(k):
        B[i, i] = w[i]
        B[i, k] = C_scale * log_p[i]
    return B, log_p


# ==============================================================================
# 3. Living Foundation.CLR Prime-Base Lattice Integrator (Lean Thms 4 & 5)
# ==============================================================================

def run_continuous_prime_lattice(
    log_p: np.ndarray,
    log_M: float,
    x0: np.ndarray,
    *,
    living: bool,
    reset_pulse: bool,
    U_basis: np.ndarray | None = None,
    r_eff: float = 5.0,
    mu_norm: float = 0.015,
    sigma_start: float = 0.25,
    sigma_end: float = 0.002,
    eta_x: float = 0.025,
    eta_K: float = 0.35,
    dt: float = 0.025,
    n_steps_stage1: int = 360,
    n_steps_stage2: int = 240,
) -> tuple[np.ndarray, float]:
    """Pure-physics continuous-time ascent on primeLatticeCapital (Lean Thm 4 & 5).

    If U_basis (k x k unimodular integer matrix, rows are basis vectors) is supplied,
    coordinates `z` live in the unimodular reduced basis so `x = z @ U_basis`, preserving Z^k exactly!
    """
    k = len(log_p)
    if U_basis is not None:
        U_f = U_basis.astype(np.float64)
        eff_log = U_f @ log_p  # delta(z) = z . eff_log - log_M
        # Gram matrix of physical x = z @ U_f for ||x||^2 restraint
        G_norm = U_f @ U_f.T
        z = x0.astype(np.float64, copy=True)
    else:
        U_f = None
        eff_log = log_p
        G_norm = None
        z = x0.astype(np.float64, copy=True)

    K_int = np.full(k, KSTAR_5, dtype=np.float64)
    K_log = np.array([KSTAR_5], dtype=np.float64)
    K_floor = 1e-12
    total_steps = n_steps_stage1 + n_steps_stage2

    # Scale log-channel strength so grad_log competes cleanly with 2*pi*K_int
    log_weight = 4.0

    def step_phase(n_steps: int, step_offset: int, sigma_cool: bool):
        nonlocal z, K_int, K_log
        for s in range(n_steps):
            frac = (step_offset + s) / max(total_steps - 1, 1)
            if sigma_cool:
                sigma = sigma_start * ((sigma_end / sigma_start) ** frac)
            else:
                sigma = sigma_end
            delta = float(np.dot(z, eff_log) - log_M)
            denom = sigma * sigma + delta * delta
            c_log = (sigma * sigma - delta * delta) / denom
            dclog_ddelta = -4.0 * sigma * sigma * delta / (denom * denom)

            c_int = np.cos(2.0 * np.pi * z)
            grad_int = -(2.0 * np.pi) * K_int * np.sin(2.0 * np.pi * z)
            grad_log = log_weight * K_log[0] * dclog_ddelta * eff_log
            if G_norm is not None:
                grad_norm = -mu_norm * (G_norm @ z)
            else:
                grad_norm = -mu_norm * z

            grad_z = grad_int + grad_log + grad_norm
            # Mild norm clipping purely for explicit Euler stability when sigma is tiny
            gnorm = float(np.linalg.norm(grad_z))
            if gnorm > 50.0:
                grad_z = grad_z * (50.0 / gnorm)
            z = z + dt * eta_x * grad_z

            if living:
                r0_i = r0_bessel_vec(K_int)
                K_int = np.maximum(K_floor, K_int + dt * eta_K * (c_int * r0_i - 2.0 * K_int / r_eff))
                r0_l = r0_bessel_vec(K_log)
                K_log = np.maximum(K_floor, K_log + dt * eta_K * (c_log * r0_l - 2.0 * K_log / r_eff))

    step_phase(n_steps_stage1, 0, sigma_cool=True)
    if reset_pulse and living:
        # R-J23 Zero-Knob Uniform Equilibrium Reset (preserving relaxed coordinates z!)
        K_int[:] = KSTAR_5
        K_log[:] = KSTAR_5
    step_phase(n_steps_stage2, n_steps_stage1, sigma_cool=False)

    z_int = np.rint(z).astype(np.int64)
    e_int = (z_int @ U_basis) if U_basis is not None else z_int
    final_delta = abs(float(np.dot(e_int.astype(np.float64), log_p) - log_M))
    return e_int, final_delta


# ==============================================================================
# 4. Head-to-Head Scaling Ladder Across 20 -> 60 Bits
# ==============================================================================

def run_ladder():
    print("=" * 100)
    print("EXPERIMENT R-J24 DEV PROBE: COMPACT POLYNOMIAL-IN-log(M) SCHNORR PRIME-BASE LATTICE")
    print("=" * 100)

    # (bits, k_primes, n_trials_per_method, C_scale)
    ladder = [
        (20, 14, 60, 40.0),
        (28, 18, 80, 120.0),
        (36, 22, 100, 400.0),
        (44, 26, 120, 1400.0),
        (52, 30, 120, 5000.0),
        (60, 34, 120, 18000.0),
    ]

    for idx, (bits, k, n_trials, C_scale) in enumerate(ladder):
        seed = 1_310_000 + idx * 100
        M, p_true, q_true = make_balanced_semiprime(bits, seed)
        primes = first_k_primes(k)
        assert p_true > primes[-1] and q_true > primes[-1], "Factor in base!"
        log_p = np.log(np.array(primes, dtype=np.float64))
        log_M = math.log(M)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 202]))

        print(f"\n--- {bits}-bit Semiprime M = {M} ({p_true} x {q_true}) | Compact dim k = {k} (p_max = {primes[-1]}) ---")

        # Build ONE LLL-reduced basis (and also vary basis per trial for LLL-Babai)
        results = {
            m: {"rels": [], "seen_e": set(), "log_ws": [], "clashes": [], "l1s": [], "time": 0.0}
            for m in ("lll_babai", "raw_frozen", "raw_living_reset", "red_frozen", "red_living_reset")
        }

        def record(method: str, e_vec: np.ndarray):
            ev = eval_exponent_vector(e_vec, primes, M)
            if ev is None:
                return
            results[method]["log_ws"].append(ev["log_w"])
            results[method]["clashes"].append(ev["log_clash"])
            results[method]["l1s"].append(ev["l1"])
            if ev["smooth"] and ev["e"] not in results[method]["seen_e"]:
                results[method]["seen_e"].add(ev["e"])
                results[method]["rels"].append(ev)

        # 1. Discrete LLL + Babai CVP (Schnorr random basis permutations)
        t0 = time.perf_counter()
        B_ref, U_ref = None, None
        c_ref = None
        for t in range(n_trials):
            B, _ = build_schnorr_basis(primes, C_scale, rng)
            B_red, U = lll_reduce(B, delta=0.99)
            target = np.zeros(k + 1, dtype=np.float64)
            target[k] = C_scale * log_M
            c = babai_nearest_plane(B_red, target)
            e_vec = c @ U
            record("lll_babai", e_vec)
            if t == 0:
                B_ref, U_ref, c_ref = B_red, U, c
        results["lll_babai"]["time"] = time.perf_counter() - t0

        # 2 & 3. Raw R^k Frozen vs Living CLR + Reset (ZERO LLL preprocessing!)
        # Initialize on the log hyperplane sum(x * log_p) = log_M with small random coords
        raw_starts = []
        for t in range(n_trials):
            x0 = rng.normal(0.0, 0.7, size=k)
            # Project onto hyperplane sum(x * log_p) = log_M
            x0 += ((log_M - float(np.dot(x0, log_p))) / float(np.dot(log_p, log_p))) * log_p
            raw_starts.append(x0)

        for method, liv, rst in [("raw_frozen", False, False), ("raw_living_reset", True, True)]:
            t0 = time.perf_counter()
            for x0 in raw_starts:
                e_vec, _ = run_continuous_prime_lattice(
                    log_p, log_M, x0, living=liv, reset_pulse=rst, U_basis=None,
                    sigma_start=0.5, sigma_end=0.005, mu_norm=0.03,
                )
                record(method, e_vec)
            results[method]["time"] = time.perf_counter() - t0

        # 4 & 5. Unimodular LLL-Reduced Coords Frozen vs Living CLR + Reset
        # Start from perturbed Babai continuous preimages in unimodular reduced coords
        assert U_ref is not None and c_ref is not None
        # Compute continuous target coords in reduced basis (solve B_ref^T z ~ target)
        target_ref = np.zeros(k + 1, dtype=np.float64)
        target_ref[k] = C_scale * log_M
        z_ls, *_ = np.linalg.lstsq(B_ref.T, target_ref, rcond=None)
        red_starts = [z_ls + rng.normal(0.0, 0.65, size=k) for _ in range(n_trials)]

        for method, liv, rst in [("red_frozen", False, False), ("red_living_reset", True, True)]:
            t0 = time.perf_counter()
            for z0 in red_starts:
                e_vec, _ = run_continuous_prime_lattice(
                    log_p, log_M, z0, living=liv, reset_pulse=rst, U_basis=U_ref,
                    sigma_start=0.25, sigma_end=1e-4, mu_norm=0.008,
                )
                record(method, e_vec)
            results[method]["time"] = time.perf_counter() - t0

        print(f"  {'Method':<18} | {'Smooth':>7} | {'Yield':>7} | {'Med log2|w|':>11} | {'Med |d_log|':>11} | {'Med ||e||1':>10} | {'Factored?':>12} | {'Time':>6}")
        print("  " + "-" * 96)
        for m in ("lll_babai", "raw_frozen", "raw_living_reset", "red_frozen", "red_living_reset"):
            d = results[m]
            n_sm = len(d["rels"])
            fac = extract_factor_gf2(d["rels"], primes, M)
            fac_str = f"YES ({fac})" if fac else "no"
            med_w = float(np.median(d["log_ws"])) if d["log_ws"] else float("nan")
            med_c = float(np.median(d["clashes"])) if d["clashes"] else float("nan")
            med_l1 = float(np.median(d["l1s"])) if d["l1s"] else float("nan")
            print(
                f"  {m:<18} | {n_sm:>3}/{k+1:<3} | {100*n_sm/n_trials:>6.1f}% | "
                f"{med_w:>11.2f} | {med_c:>11.2e} | {med_l1:>10.1f} | {fac_str:>12} | {d['time']:>5.1f}s"
            )


if __name__ == "__main__":
    run_ladder()

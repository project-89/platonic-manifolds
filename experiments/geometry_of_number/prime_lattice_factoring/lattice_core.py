"""Core physics, exact arithmetic, and SymPy ZZ LLL engine for Experiment R-J24.

Pure coupled-oscillator physics, math, and geometry (zero neural networks, zero training).
Directly implements Lean 4 Theorems 1-5 (`PrimeLatticeFactoring.lean`):
  - Exact compact prime-base arithmetic & GF(2) congruence-of-squares factor extraction (Thms 1 & 2)
  - Exact arbitrary-precision SymPy ZZ LLL (`delta = 99/100`) + 60-digit mpmath clash anchor (Thm 3)
  - Vectorized living Foundation.CLR (`dK/dt != 0`) + R-J23 uniform equilibrium reset K <- K* (Thms 4 & 5)
"""
from __future__ import annotations

import math
import mpmath
import numpy as np
from sympy import QQ, ZZ
from sympy.polys.matrices import DomainMatrix

mpmath.mp.dps = 60

# Locked physical constants (matches Foundation.CLR & R-J23)
R_EFF_DEFAULT = 5.0
MU_NORM_DEFAULT = 2.0
INT_WEIGHT_STAGE1 = 0.45
INT_WEIGHT_STAGE2 = 0.90
LOG_WEIGHT_DEFAULT = 8.0
ETA_X_DEFAULT = 0.025
ETA_K_DEFAULT = 0.90
DT_DEFAULT = 0.02
N_STAGE1_DEFAULT = 280
N_STAGE2_DEFAULT = 180
K_FLOOR = 1e-12
GRAD_CLIP_NORM = 40.0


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


def is_prime_exact_64(n: int) -> bool:
    """Deterministic Miller-Rabin primality test exact for all n < 3.317e24."""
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


def make_balanced_semiprime(bits: int, seed: int, p_base_max: int) -> tuple[int, int, int]:
    """Deterministically sample balanced semiprime M = p * q with p < q, both prime > p_base_max."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    half = bits // 2
    lo = max(1 << (half - 1), p_base_max + 2)
    hi = (1 << half) - 1
    if lo >= hi:
        raise ValueError(f"Invalid prime range [{lo}, {hi}] for bits={bits}, p_base_max={p_base_max}")

    def sample_prime() -> int:
        while True:
            cand = int(rng.integers(lo, hi, dtype=np.int64)) | 1
            if cand > p_base_max and is_prime_exact_64(cand):
                return cand

    p = sample_prime()
    q = sample_prime()
    while q == p:
        q = sample_prime()
    if p > q:
        p, q = q, p
    return p * q, p, q


def factor_over_base(val: int, primes: list[int]) -> list[int] | None:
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


def verify_smooth_relation_exact(rel: dict, primes: list[int], M: int) -> bool:
    """Exact Python int verification of u = prod p^pos, v = prod p^neg, |u - vM| = w = prod p^f_i."""
    u = 1
    v = 1
    for ei, p in zip(rel["e"], primes):
        if ei > 0:
            u *= p ** ei
        elif ei < 0:
            v *= p ** (-ei)
    diff = u - v * M
    if diff == 0:
        return False
    w = abs(diff)
    if rel["u"] != u or rel["v"] != v or rel["w"] != w:
        return False
    if rel["direct_factor"] is not None:
        g = rel["direct_factor"]
        return 1 < g < M and M % g == 0 and w % g == 0
    if rel["f_exps"] is None:
        return False
    prod_w = 1
    for fi, p in zip(rel["f_exps"], primes):
        if fi < 0:
            return False
        if fi > 0:
            prod_w *= p ** fi
    return prod_w == w


def eval_exponent_vector(e: np.ndarray, primes: list[int], M: int) -> dict | None:
    """Evaluate integer exponent vector e in Z^k for smooth relation u - v*M = s*w."""
    e_int = [int(v) for v in e]
    if all(v == 0 for v in e_int):
        return None
    l1 = sum(abs(v) for v in e_int)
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
    log_clash = None
    vm = v * M
    if 2 * w <= vm:
        # Exact cancellation-free log(|u / (v*M)|) via log1p (avoids Float64 2^-47 quantization at 44b!)
        ratio = float(mpmath.mpf(w) / mpmath.mpf(vm))
        log_clash = math.log1p(ratio) if diff > 0 else -math.log1p(-ratio)
    else:
        log_clash = abs(math.log(u) - math.log(vm))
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
            "log_clash": log_clash,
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
        "log_clash": log_clash,
        "l1": l1,
    }


def extract_factor_gf2(rels: list[dict], primes: list[int], M: int) -> int | None:
    """Exact GF(2) parity-kernel congruence-of-squares factor extraction (Lean Thms 1 & 2)."""
    for r in rels:
        df = r.get("direct_factor")
        if df is not None and 1 < df < M and M % df == 0:
            return int(df)
    if not rels:
        return None
    k = len(primes)
    pivots: dict[int, tuple[int, int]] = {}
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
            if tot_e[i] % 2 != 0:
                raise RuntimeError("GF(2) parity invariant violated!")
            if tot_e[i] > 0:
                X = (X * pow(p, tot_e[i] // 2, M)) % M
        for cand in (abs(X - Y), X + Y):
            g = math.gcd(cand, M)
            if 1 < g < M and M % g == 0:
                return int(g)
    return None


def r0_bessel_vec(K: np.ndarray) -> np.ndarray:
    """28-stage Gauss continued fraction for I_1(K)/I_0(K) (<= 1e-15 accuracy)."""
    K = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(K)
    mask = K > 1e-14
    km = K[mask]
    cf = np.zeros_like(km)
    for m in range(28, 0, -1):
        cf = 1.0 / (2.0 * m / km + cf)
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


def clr_cost_scalar(r: float, K: float) -> float:
    """Foundation.CLR bond cost Phi_r(K) = (2/r) * integral_0^K (u / R_0(u)) du via Gauss-Legendre."""
    # Exact numerical quadrature on [0, K] (16-point Gauss-Legendre, exact to ~1e-14 for K <= 5)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    u = 0.5 * K * (nodes + 1.0)
    r0 = r0_bessel_vec(u)
    integrand = np.where(u > 1e-12, u / np.maximum(r0, 1e-15), 2.0)
    return float((2.0 / r) * 0.5 * K * np.sum(weights * integrand))


def check_continuous_lyapunov_micro(
    eff_log: np.ndarray,
    U_f: np.ndarray,
    log_p: np.ndarray,
    G_w: np.ndarray,
    Gc_exact: np.ndarray,
    scale_g: float,
    e_anchor: np.ndarray,
    z0: np.ndarray,
    c_anchor: np.ndarray,
    delta_anc: float,
    *,
    n_steps: int = 200,
    dt: float = 1e-4,
) -> dict:
    """Unclipped fixed-sigma small-dt empirical verification of Lean Thm 4b (dF/dt >= 0).

    Uses cancellation-free physical exponent representation e(dz) = e_anchor + dz @ U_f
    so ||W e||^2 and Gc_exact have full Float64 precision even when ||c_anchor|| ~ 1e11!
    """
    k = len(eff_log)
    dz = (z0 - c_anchor).astype(np.float64, copy=True)
    sigma = 0.5 * float(np.linalg.norm(eff_log)) + 1e-12
    K_int = np.full(k, KSTAR_5, dtype=np.float64)
    K_log = KSTAR_5
    w_norm = log_p / scale_g
    e_anc_f = e_anchor.astype(np.float64)

    def eval_capital(dz_v: np.ndarray, Ki: np.ndarray, Kl: float) -> float:
        delta = delta_anc + float(np.dot(dz_v, eff_log))
        c_log = (sigma * sigma - delta * delta) / (sigma * sigma + delta * delta)
        c_int = np.cos(2.0 * np.pi * dz_v)
        e_vec = e_anc_f + dz_v @ U_f
        cap_int = sum(float(Ki[i] * c_int[i]) - clr_cost_scalar(R_EFF_DEFAULT, float(Ki[i])) for i in range(k))
        cap_log = float(Kl * c_log) - clr_cost_scalar(R_EFF_DEFAULT, float(Kl))
        cap_norm = -0.5 * MU_NORM_DEFAULT * float(np.sum(w_norm * (e_vec * e_vec)))
        return cap_int + cap_log + cap_norm

    prev_F = eval_capital(dz, K_int, K_log)
    F_start = prev_F
    min_dF = float("inf")
    max_neg_drop = 0.0
    for _ in range(n_steps):
        delta = delta_anc + float(np.dot(dz, eff_log))
        denom = sigma * sigma + delta * delta
        c_log = (sigma * sigma - delta * delta) / denom
        dclog_dd = -4.0 * sigma * sigma * delta / (denom * denom)
        c_int = np.cos(2.0 * np.pi * dz)
        grad_z = (
            -(2.0 * np.pi) * K_int * np.sin(2.0 * np.pi * dz)
            + K_log * dclog_dd * eff_log
            - MU_NORM_DEFAULT * (G_w @ dz + Gc_exact)
        )
        r0_i = r0_bessel_vec(K_int)
        r0_l = float(r0_bessel_vec(np.array([K_log]))[0])
        dz = dz + dt * ETA_X_DEFAULT * grad_z
        K_int = np.maximum(K_FLOOR, K_int + dt * ETA_K_DEFAULT * (c_int * r0_i - 2.0 * K_int / R_EFF_DEFAULT))
        K_log = max(K_FLOOR, K_log + dt * ETA_K_DEFAULT * (c_log * r0_l - 2.0 * K_log / R_EFF_DEFAULT))
        cur_F = eval_capital(dz, K_int, K_log)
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
        "passed": bool(prev_F >= F_start and max_neg_drop <= 1e-12),
    }


def exact_schnorr_lll(
    primes: list[int],
    M: int,
    C_scale: int,
    rng: np.random.Generator,
    *,
    verify_unimodular: bool = True,
) -> dict:
    """Exact arbitrary-precision SymPy ZZ LLL (`delta = 99/100`) + 60-digit mpmath Babai/preimage."""
    k = len(primes)
    scale_w = 1000
    mp_log_p = [mpmath.log(p) for p in primes]
    mp_log_M = mpmath.log(M)

    w_diag = np.sqrt(np.log(np.array(primes, dtype=np.float64))) * rng.uniform(0.85, 1.15, size=k)
    rows: list[list[int]] = []
    for i in range(k):
        row = [0] * (k + 1)
        row[i] = int(round(scale_w * w_diag[i]))
        row[k] = int(mpmath.nint(mpmath.mpf(scale_w) * mpmath.mpf(C_scale) * mp_log_p[i]))
        rows.append(row)

    dm = DomainMatrix(rows, (k, k + 1), ZZ)
    B_red_dm, U_dm = dm.lll_transform(delta=QQ(99, 100))

    unimodular_ok = True
    if verify_unimodular:
        # Exact ZZ identity: U_dm * dm == B_red_dm and |det(U_dm)| == 1
        prod_dm = U_dm.matmul(dm)
        det_u = int(U_dm.det())
        unimodular_ok = (prod_dm == B_red_dm) and (abs(det_u) == 1)

    U_list = [[int(x) for x in row] for row in U_dm.to_Matrix().tolist()]
    B_list = [[int(x) for x in row] for row in B_red_dm.to_Matrix().tolist()]
    U = np.array(U_list, dtype=np.int64)
    B_red_f = np.array(B_list, dtype=np.float64) / float(scale_w)

    eff_log_mp = []
    for i in range(k):
        s = mpmath.mpf(0)
        ui = U_list[i]
        for j in range(k):
            if ui[j]:
                s += ui[j] * mp_log_p[j]
        eff_log_mp.append(s)
    eff_log = np.array([float(v) for v in eff_log_mp], dtype=np.float64)

    # Gram-Schmidt of reduced B_red_f (all entries O(10))
    Bstar = np.zeros_like(B_red_f)
    norm2 = np.zeros(k, dtype=np.float64)
    for i in range(k):
        v = B_red_f[i].copy()
        for j in range(i):
            if norm2[j] > 1e-30:
                v -= (float(np.dot(B_red_f[i], Bstar[j])) / norm2[j]) * Bstar[j]
        Bstar[i] = v
        norm2[i] = float(np.dot(v, v))

    rem_head = np.zeros(k, dtype=np.float64)
    rem_last_mp = mpmath.mpf(C_scale) * mp_log_M
    B_last_mp = [mpmath.mpf(B_list[i][k]) / mpmath.mpf(scale_w) for i in range(k)]

    c_babai = np.zeros(k, dtype=np.int64)
    for i in range(k - 1, -1, -1):
        if norm2[i] > 1e-30:
            dot_val = float(np.dot(rem_head, Bstar[i, :k])) + float(rem_last_mp) * float(Bstar[i, k])
            ci = int(round(dot_val / norm2[i]))
            c_babai[i] = ci
            rem_head -= ci * B_red_f[i, :k]
            rem_last_mp -= ci * B_last_mp[i]

    rem_vec = np.empty(k + 1, dtype=np.float64)
    rem_vec[:k] = rem_head
    rem_vec[k] = float(rem_last_mp)
    dz_ls, *_ = np.linalg.lstsq(B_red_f.T, rem_vec, rcond=None)
    z_ls = c_babai.astype(np.float64) + dz_ls

    e_babai = c_babai @ U
    delta_anc = float(sum(int(e_babai[j]) * mp_log_p[j] for j in range(k)) - mp_log_M)

    return {
        "B_red_f": B_red_f,
        "U": U,
        "eff_log": eff_log,
        "z_ls": z_ls,
        "c_babai": c_babai,
        "e_babai": e_babai,
        "delta_anc": delta_anc,
        "unimodular_ok": unimodular_ok,
    }


def build_ridge_starts(
    z_ls: np.ndarray,
    c_babai: np.ndarray,
    B_per: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministic matched-start initial batch centered on c_babai with 1- and 2-mode ridge kicks."""
    k = len(z_ls)
    z0 = np.repeat(c_babai.astype(np.float64)[None, :], B_per, axis=0)
    z0[0] = z_ls
    for b in range(1, B_per):
        if b < 2 * k + 1:
            idx = (b - 1) // 2
            sgn = 1.0 if (b % 2 == 1) else -1.0
            z0[b, idx] += sgn * rng.uniform(0.45, 0.75)
        else:
            idxs = rng.choice(k, size=2, replace=False)
            z0[b, idxs] += rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.45, 0.75, size=2)
        z0[b] += rng.normal(0.0, 0.05, size=k)
    return z0


def integrate_living_lattice(
    eff_log: np.ndarray,
    G_w: np.ndarray,
    Gc_exact: np.ndarray,
    z0_batch: np.ndarray,
    c_anchor: np.ndarray,
    delta_anc: float,
    *,
    living: bool,
    reset_pulse: bool,
    r_eff: float = R_EFF_DEFAULT,
    mu_norm: float = MU_NORM_DEFAULT,
    int_w1: float = INT_WEIGHT_STAGE1,
    int_w2: float = INT_WEIGHT_STAGE2,
    log_weight: float = LOG_WEIGHT_DEFAULT,
    eta_x: float = ETA_X_DEFAULT,
    eta_K: float = ETA_K_DEFAULT,
    dt: float = DT_DEFAULT,
    n_stage1: int = N_STAGE1_DEFAULT,
    n_stage2: int = N_STAGE2_DEFAULT,
) -> tuple[np.ndarray, dict]:
    """Vectorized living Foundation.CLR + R-J23 K <- K* reset integrator (Lean Thms 4 & 5).

    Uses exact cancellation-free `Gc_exact = U @ diag(w_norm) @ e_anchor` instead of `G_w @ c_anchor`.
    """
    B_sz, k = z0_batch.shape
    dz = (z0_batch - c_anchor[None, :]).astype(np.float64, copy=True)
    eff_norm = float(np.linalg.norm(eff_log)) + 1e-30
    sig_start = 1.0 * eff_norm
    sig_mid = 0.20 * eff_norm
    sig_end = 0.04 * eff_norm

    kstar = solve_kstar(r_eff)
    K_int = np.full((B_sz, k), kstar, dtype=np.float64)
    K_log = np.full(B_sz, kstar, dtype=np.float64)
    Gc = Gc_exact

    def stage(n_steps: int, s_hi: float, s_lo: float, iw: float):
        nonlocal dz, K_int, K_log
        for s in range(n_steps):
            frac = s / max(n_steps - 1, 1)
            sigma = s_hi * ((s_lo / s_hi) ** frac)
            delta = delta_anc + dz @ eff_log
            s_eff = np.maximum(sigma, 0.5 * np.abs(delta)) if s < n_steps // 3 else sigma
            s2 = s_eff * s_eff
            denom = s2 + delta * delta
            c_log = (s2 - delta * delta) / denom
            dclog_dd = -4.0 * s2 * delta / (denom * denom)

            tp = (2.0 * np.pi) * dz
            c_int = np.cos(tp)
            grad_int = -iw * (2.0 * np.pi) * K_int * np.sin(tp)
            grad_log = (log_weight * K_log * dclog_dd)[:, None] * eff_log[None, :]
            grad_norm = -mu_norm * (dz @ G_w + Gc[None, :])

            grad_z = grad_int + grad_log + grad_norm
            gnorms = np.linalg.norm(grad_z, axis=1, keepdims=True)
            dz = dz + (dt * eta_x) * (grad_z * np.minimum(1.0, GRAD_CLIP_NORM / np.maximum(gnorms, 1e-12)))

            if living:
                K_int = np.maximum(K_FLOOR, K_int + dt * eta_K * (c_int * r0_bessel_vec(K_int) - 2.0 * K_int / r_eff))
                K_log = np.maximum(K_FLOOR, K_log + dt * eta_K * (c_log * r0_bessel_vec(K_log) - 2.0 * K_log / r_eff))

    stage(n_stage1, sig_start, sig_mid, int_w1)
    k_pre_min = float(np.min(K_int))
    k_pre_p05 = float(np.percentile(K_int, 5))
    frac_soft = float(np.mean(K_int < 0.5 * kstar))

    if reset_pulse and living:
        K_int[:, :] = kstar
        K_log[:] = kstar

    stage(n_stage2, sig_mid, sig_end, int_w2)
    dist_to_Z = float(np.mean(np.abs(dz - np.rint(dz))))
    z_int = c_anchor[None, :] + np.rint(dz).astype(np.int64)
    return z_int, {
        "k_pre_min": k_pre_min,
        "k_pre_p05": k_pre_p05,
        "frac_soft": frac_soft,
        "dist_to_Z": dist_to_Z,
    }


def run_raw_zero_lll_control(
    log_p: np.ndarray,
    log_M: float,
    B_total: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Zero-LLL negative control: identical living CLR + R-J23 reset directly in unreduced R^k."""
    k = len(log_p)
    # Initialize directly on raw hyperplane sum(x * log_p) = log_M with small norm
    x0 = rng.normal(0.0, 0.5, size=(B_total, k))
    d0 = x0 @ log_p - log_M
    lp_n2 = float(np.dot(log_p, log_p)) + 1e-30
    x0 = x0 - (d0 / lp_n2)[:, None] * log_p[None, :]
    c_zero = np.zeros(k, dtype=np.int64)
    G_raw = np.diag(log_p / float(np.mean(log_p)))
    Gc_zero = np.zeros(k, dtype=np.float64)
    return integrate_living_lattice(
        log_p,
        G_raw,
        Gc_zero,
        x0,
        c_zero,
        -log_M,
        living=True,
        reset_pulse=True,
    )

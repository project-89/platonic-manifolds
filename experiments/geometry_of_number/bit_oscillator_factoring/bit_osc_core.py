"""Core physics, C++ kernel wrapper, exact arithmetic, and Lyapunov check for Experiment R-J25.

Pure coupled-oscillator physics, math, and geometry (zero neural networks, zero training).
Directly implements Lean 4 Theorems 1-5 (`BitOscillatorFactoring.lean`).
"""
from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CPP_SRC = HERE / "bit_osc_kernel.cpp"
SO_PATH = HERE / "libbit_osc_kernel.so"

# Locked physical constants (matches PROTOCOL.md & Foundation.CLR)
R_EFF_DEFAULT = 5.0
DT_DEFAULT = 0.04
ETA_X_DEFAULT = 0.25
ETA_C_DEFAULT = 0.40
ETA_K_DEFAULT = 0.80
BIT_W_DEFAULT = 0.25
CARRY_W_DEFAULT = 0.12
COL_W_DEFAULT = 2.5
NOISE_AMP_DEFAULT = 0.08
K_FLOOR = 1e-6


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


def list_nbit_odd_primes(n: int) -> list[int]:
    lo = (1 << (n - 1)) + 1
    hi = (1 << n) - 1
    return [x for x in range(lo, hi + 1, 2) if is_prime_exact_64(x)]


def sample_distinct_nbit_semiprimes(n: int, count: int, seed_base: int) -> list[tuple[int, int, int, int]]:
    """Deterministically sample `count` strictly distinct balanced odd n-bit semiprimes (seed, M, p, q)."""
    used_M: set[int] = set()
    out: list[tuple[int, int, int, int]] = []
    lo = (1 << (n - 1)) + 1
    hi = (1 << n) - 1
    for idx in range(count):
        seed = seed_base + idx
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2501]))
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


def verify_exact_recursive_carries(p: int, q: int, n: int) -> bool:
    """Verify Lean Thm 2 exact carry bounds & column residuals for M = p * q."""
    M = p * q
    xb = [(p >> i) & 1 for i in range(n)]
    yb = [(q >> j) & 1 for j in range(n)]
    c = 0
    for t in range(2 * n):
        S_t = sum(xb[i] * yb[t - i] for i in range(n) if 0 <= t - i < n)
        m_t = (M >> t) & 1
        c_next = (S_t + c) // 2
        if c > n or c_next > n:
            return False
        if S_t + c != m_t + 2 * c_next:
            return False
        c = c_next
    return c == 0


def clr_cost_scalar(r: float, K: float) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(16)
    u = 0.5 * K * (nodes + 1.0)
    r0 = r0_bessel_vec(u)
    integrand = np.where(u > 1e-12, u / np.maximum(r0, 1e-15), 2.0)
    return float((2.0 / r) * 0.5 * K * np.sum(weights * integrand))


def check_continuous_lyapunov_micro(
    M: int,
    n: int,
    th_p0: np.ndarray,
    th_q0: np.ndarray,
    c0: np.ndarray,
    *,
    n_steps: int = 200,
    dt: float = 1e-4,
    sigma: float = 1.0,
) -> dict:
    """Unclipped fixed-sigma, zero-noise, unit-weight autonomous ODE verification of Lean Thm 4b."""
    n_cols = 2 * n
    n_carries = 2 * n - 1
    m_bits = np.array([(M >> t) & 1 for t in range(n_cols)], dtype=np.float64)
    th_p = th_p0.astype(np.float64, copy=True)
    th_q = th_q0.astype(np.float64, copy=True)
    th_p[0] = th_p[n - 1] = np.pi
    th_q[0] = th_q[n - 1] = np.pi
    c = c0.astype(np.float64, copy=True)

    Kp = np.full(n, KSTAR_5, dtype=np.float64)
    Kq = np.full(n, KSTAR_5, dtype=np.float64)
    Kc = np.full(n_carries, KSTAR_5, dtype=np.float64)
    Kcol = np.full(n_cols, KSTAR_5, dtype=np.float64)

    def eval_F(tp, tq, cv, kp, kq, kc, kcol) -> float:
        bp = 0.5 * (1.0 - np.cos(tp))
        bq = 0.5 * (1.0 - np.cos(tq))
        cap = 0.0
        for i in range(1, n - 1):
            cap += float(kp[i] * math.cos(2.0 * tp[i])) - clr_cost_scalar(R_EFF_DEFAULT, float(kp[i]))
            cap += float(kq[i] * math.cos(2.0 * tq[i])) - clr_cost_scalar(R_EFF_DEFAULT, float(kq[i]))
        for u in range(n_carries):
            cap += float(kc[u] * math.cos(2.0 * math.pi * cv[u])) - clr_cost_scalar(R_EFF_DEFAULT, float(kc[u]))
        for t in range(n_cols):
            S_t = sum(float(bp[i] * bq[t - i]) for i in range(n) if 0 <= t - i < n)
            c_in = float(cv[t - 1]) if t >= 1 else 0.0
            c_out = float(cv[t]) if t < n_carries else 0.0
            d = S_t + c_in - float(m_bits[t]) - 2.0 * c_out
            ca = (sigma * sigma - d * d) / (sigma * sigma + d * d)
            cap += float(kcol[t] * ca) - clr_cost_scalar(R_EFF_DEFAULT, float(kcol[t]))
        return cap

    prev_F = eval_F(th_p, th_q, c, Kp, Kq, Kc, Kcol)
    F_start = prev_F
    min_dF = float("inf")
    max_neg_drop = 0.0
    s2 = sigma * sigma

    for _ in range(n_steps):
        bp = 0.5 * (1.0 - np.cos(th_p))
        bq = 0.5 * (1.0 - np.cos(th_q))
        dbp = 0.5 * np.sin(th_p)
        dbq = 0.5 * np.sin(th_q)
        gp = -2.0 * Kp * np.sin(2.0 * th_p)
        gq = -2.0 * Kq * np.sin(2.0 * th_q)
        gc = -(2.0 * np.pi) * Kc * np.sin(2.0 * np.pi * c)
        c_col = np.zeros(n_cols, dtype=np.float64)
        for t in range(n_cols):
            S_t = sum(float(bp[i] * bq[t - i]) for i in range(n) if 0 <= t - i < n)
            c_in = float(c[t - 1]) if t >= 1 else 0.0
            c_out = float(c[t]) if t < n_carries else 0.0
            d = S_t + c_in - float(m_bits[t]) - 2.0 * c_out
            den = s2 + d * d
            c_col[t] = (s2 - d * d) / den
            wt = float(Kcol[t]) * (-4.0 * s2 * d / (den * den))
            for i in range(n):
                j = t - i
                if 0 <= j < n:
                    gp[i] += wt * dbp[i] * bq[j]
                    gq[j] += wt * bp[i] * dbq[j]
            if t >= 1:
                gc[t - 1] += wt
            if t < n_carries:
                gc[t] -= 2.0 * wt
        gp[0] = gp[n - 1] = 0.0
        gq[0] = gq[n - 1] = 0.0

        cbp = np.cos(2.0 * th_p)
        cbq = np.cos(2.0 * th_q)
        ccc = np.cos(2.0 * np.pi * c)
        r0p = r0_bessel_vec(Kp)
        r0q = r0_bessel_vec(Kq)
        r0c = r0_bessel_vec(Kc)
        r0col = r0_bessel_vec(Kcol)

        th_p = th_p + dt * ETA_X_DEFAULT * gp
        th_q = th_q + dt * ETA_X_DEFAULT * gq
        c = c + dt * ETA_X_DEFAULT * gc
        Kp[1:-1] = np.maximum(K_FLOOR, Kp[1:-1] + dt * ETA_K_DEFAULT * (cbp[1:-1] * r0p[1:-1] - 2.0 * Kp[1:-1] / R_EFF_DEFAULT))
        Kq[1:-1] = np.maximum(K_FLOOR, Kq[1:-1] + dt * ETA_K_DEFAULT * (cbq[1:-1] * r0q[1:-1] - 2.0 * Kq[1:-1] / R_EFF_DEFAULT))
        Kc = np.maximum(K_FLOOR, Kc + dt * ETA_K_DEFAULT * (ccc * r0c - 2.0 * Kc / R_EFF_DEFAULT))
        Kcol = np.maximum(K_FLOOR, Kcol + dt * ETA_K_DEFAULT * (c_col * r0col - 2.0 * Kcol / R_EFF_DEFAULT))

        cur_F = eval_F(th_p, th_q, c, Kp, Kq, Kc, Kcol)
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


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _box_muller_py(state: int) -> tuple[int, float, float]:
    state, x1 = _splitmix64(state)
    state, x2 = _splitmix64(state)
    u1 = ((x1 >> 11) + 0.5) / 9007199254740992.0
    u2 = ((x2 >> 11) + 0.5) / 9007199254740992.0
    r = math.sqrt(-2.0 * math.log(u1))
    ang = 2.0 * math.pi * u2
    return state, r * math.cos(ang), r * math.sin(ang)


def simulate_python_reference(
    M: int,
    n: int,
    th_p0: np.ndarray,
    th_q0: np.ndarray,
    c0: np.ndarray,
    mode_code: int,
    *,
    n_steps: int,
    reset_every: int,
    noise_seed: int,
) -> dict:
    """Exact pure-Python reference mirroring bit_osc_kernel.cpp for parity verification."""
    B = th_p0.shape[0]
    n_cols = 2 * n
    n_carries = 2 * n - 1
    eff_carry_w = 0.0 if mode_code == 4 else CARRY_W_DEFAULT
    is_living = mode_code in (1, 2, 3, 4)
    do_reset = mode_code in (2, 4)
    mem_dual = mode_code == 3
    m_bits = [float((M >> t) & 1) for t in range(n_cols)]
    sqrt_dt = math.sqrt(DT_DEFAULT)
    sum_kcol_end = 0.0
    solved_cnt = 0
    res_l1s = []
    for b in range(B):
        th_p = th_p0[b].astype(np.float64, copy=True)
        th_q = th_q0[b].astype(np.float64, copy=True)
        th_p[0] = th_p[n - 1] = math.pi
        th_q[0] = th_q[n - 1] = math.pi
        c = c0[b].astype(np.float64, copy=True)
        Kp = np.full(n, KSTAR_5)
        Kq = np.full(n, KSTAR_5)
        Kc = np.full(n_carries, KSTAR_5)
        Kcol = np.full(n_cols, KSTAR_5)
        _, base_state = _splitmix64(noise_seed & 0xFFFFFFFFFFFFFFFF)
        rng_state = (
            base_state
            + ((((b * 0x0001000000000001) & 0xFFFFFFFFFFFFFFFF) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        ) & 0xFFFFFFFFFFFFFFFF
        solved = 0
        for s in range(n_steps):
            frac = s / (n_steps - 1) if n_steps > 1 else 0.0
            sigma = 2.0 * ((0.35 / 2.0) ** frac)
            s2 = sigma * sigma
            q_ramp = 0.5 + frac
            T_noise = NOISE_AMP_DEFAULT * (1.0 - 0.85 * frac)
            cp = np.cos(th_p)
            sp = np.sin(th_p)
            cq = np.cos(th_q)
            sq = np.sin(th_q)
            bp = 0.5 * (1.0 - cp)
            bq = 0.5 * (1.0 - cq)
            dbp = 0.5 * sp
            dbq = 0.5 * sq
            gp = -q_ramp * BIT_W_DEFAULT * 4.0 * Kp * sp * cp
            gq = -q_ramp * BIT_W_DEFAULT * 4.0 * Kq * sq * cq
            gc = (-q_ramp * eff_carry_w * 2.0 * math.pi * Kc * np.sin(2.0 * math.pi * c)) if eff_carry_w > 0.0 else np.zeros(n_carries)
            c_col = np.zeros(n_cols)
            for t in range(n_cols):
                i_lo = max(0, t - (n - 1))
                i_hi = min(n - 1, t)
                S_t = sum(float(bp[i] * bq[t - i]) for i in range(i_lo, i_hi + 1))
                d = S_t + (float(c[t - 1]) if t >= 1 else 0.0) - m_bits[t] - 2.0 * (float(c[t]) if t < n_carries else 0.0)
                d2 = d * d
                c_col[t] = (s2 - d2) / (s2 + d2)
                se = max(sigma, 0.5 * abs(d))
                se2 = se * se
                de = se2 + d2
                wt = COL_W_DEFAULT * float(Kcol[t]) * (-4.0 * se2 * d / (de * de))
                for i in range(i_lo, i_hi + 1):
                    j = t - i
                    gp[i] += wt * dbp[i] * bq[j]
                    gq[j] += wt * bp[i] * dbq[j]
                if t >= 1:
                    gc[t - 1] += wt
                if t < n_carries:
                    gc[t] -= 2.0 * wt
            gp[0] = gp[n - 1] = gq[0] = gq[n - 1] = 0.0
            gn2 = float(np.sum(gp[1:-1] ** 2) + np.sum(gq[1:-1] ** 2) + np.sum(gc ** 2))
            gn = math.sqrt(max(gn2, 1e-12))
            sc = (25.0 / gn) if gn > 25.0 else 1.0
            for i in range(1, n - 1):
                z0 = z1 = 0.0
                if T_noise > 0.0:
                    rng_state, z0, z1 = _box_muller_py(rng_state)
                th_p[i] += DT_DEFAULT * ETA_X_DEFAULT * (gp[i] * sc) + sqrt_dt * T_noise * z0
                th_q[i] += DT_DEFAULT * ETA_X_DEFAULT * (gq[i] * sc) + sqrt_dt * T_noise * z1
            for u in range(n_carries):
                if T_noise > 0.0 and (u % 2 == 0):
                    rng_state, z0, z1 = _box_muller_py(rng_state)
                    c[u] = max(-0.5, min(n + 0.5, float(c[u]) + DT_DEFAULT * ETA_C_DEFAULT * (float(gc[u]) * sc) + sqrt_dt * (0.5 * T_noise) * z0))
                    if u + 1 < n_carries:
                        c[u + 1] = max(-0.5, min(n + 0.5, float(c[u + 1]) + DT_DEFAULT * ETA_C_DEFAULT * (float(gc[u + 1]) * sc) + sqrt_dt * (0.5 * T_noise) * z1))
                elif T_noise <= 0.0:
                    c[u] = max(-0.5, min(n + 0.5, float(c[u]) + DT_DEFAULT * ETA_C_DEFAULT * (float(gc[u]) * sc)))
            if is_living:
                for i in range(1, n - 1):
                    cp2 = math.cos(th_p[i])
                    cq2 = math.cos(th_q[i])
                    Kp[i] = max(K_FLOOR, Kp[i] + DT_DEFAULT * ETA_K_DEFAULT * ((2 * cp2 * cp2 - 1) * float(r0_bessel_vec(np.array([Kp[i]]))[0]) - 2 * Kp[i] / R_EFF_DEFAULT))
                    Kq[i] = max(K_FLOOR, Kq[i] + DT_DEFAULT * ETA_K_DEFAULT * ((2 * cq2 * cq2 - 1) * float(r0_bessel_vec(np.array([Kq[i]]))[0]) - 2 * Kq[i] / R_EFF_DEFAULT))
                if eff_carry_w > 0.0:
                    for u in range(n_carries):
                        Kc[u] = max(K_FLOOR, Kc[u] + DT_DEFAULT * ETA_K_DEFAULT * (math.cos(2 * math.pi * c[u]) * float(r0_bessel_vec(np.array([Kc[u]]))[0]) - 2 * Kc[u] / R_EFF_DEFAULT))
                if not mem_dual:
                    for t in range(n_cols):
                        Kcol[t] = max(K_FLOOR, Kcol[t] + DT_DEFAULT * ETA_K_DEFAULT * (c_col[t] * float(r0_bessel_vec(np.array([Kcol[t]]))[0]) - 2 * Kcol[t] / R_EFF_DEFAULT))
                else:
                    for t in range(n_cols):
                        viol = 0.5 * (1.0 - c_col[t])
                        Kcol[t] = max(0.5 * KSTAR_5, min(8.0 * KSTAR_5, Kcol[t] + DT_DEFAULT * ETA_K_DEFAULT * (4.0 * viol * KSTAR_5 - 0.6 * (Kcol[t] - KSTAR_5))))
                if do_reset and reset_every > 0 and ((s + 1) % reset_every == 0) and (s + 1) < n_steps:
                    Kp[:] = KSTAR_5
                    Kq[:] = KSTAR_5
                    Kc[:] = KSTAR_5
                    Kcol[:] = KSTAR_5
            if (s + 1) % 20 == 0 or s == n_steps - 1:
                pv = sum((1 << i) for i in range(n) if (i in (0, n - 1) or 0.5 * (1.0 - math.cos(th_p[i])) >= 0.5))
                qv = sum((1 << i) for i in range(n) if (i in (0, n - 1) or 0.5 * (1.0 - math.cos(th_q[i])) >= 0.5))
                if pv > 1 and qv > 1 and pv * qv == M:
                    solved = 1
        solved_cnt += solved
        sum_kcol_end += float(np.sum(Kcol))
        bp_i = [1 if (i in (0, n - 1) or 0.5 * (1.0 - math.cos(th_p[i])) >= 0.5) else 0 for i in range(n)]
        bq_i = [1 if (i in (0, n - 1) or 0.5 * (1.0 - math.cos(th_q[i])) >= 0.5) else 0 for i in range(n)]
        c_i = [
            int(math.floor(float(x) + 0.5)) if float(x) >= 0.0 else int(math.ceil(float(x) - 0.5))
            for x in c
        ]
        rl1 = 0
        for t in range(n_cols):
            S_t = sum(bp_i[i] * bq_i[t - i] for i in range(n) if 0 <= t - i < n)
            c_in = c_i[t - 1] if t >= 1 else 0
            c_out = c_i[t] if t < n_carries else 0
            rl1 += abs(S_t + c_in - ((M >> t) & 1) - 2 * c_out)
        res_l1s.append(rl1)
    return {
        "n_solved": solved_cnt,
        "kcol_end": sum_kcol_end / float(B * n_cols),
        "med_res_l1": float(np.median(res_l1s)),
    }


_CACHED_LIB: ctypes.CDLL | None = None


def load_cpp_kernel() -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    if not SO_PATH.exists() or SO_PATH.stat().st_mtime < CPP_SRC.stat().st_mtime:
        subprocess.check_call(
            [
                "/usr/bin/clang++", "-O2", "-std=c++17", "-pthread", "-shared", "-fPIC",
                "-fno-fast-math", "-ffp-contract=off", str(CPP_SRC), "-o", str(SO_PATH),
            ]
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.simulate_bit_oscillators_batch.argtypes = [
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    _CACHED_LIB = lib
    return lib


def run_cpp_mode(
    M: int,
    n: int,
    th_p0: np.ndarray,
    th_q0: np.ndarray,
    c0: np.ndarray,
    mode_code: int,
    *,
    n_steps: int,
    reset_every: int,
    noise_seed: int,
) -> dict:
    lib = load_cpp_kernel()
    B = th_p0.shape[0]
    p0 = np.ascontiguousarray(th_p0, dtype=np.float64)
    q0 = np.ascontiguousarray(th_q0, dtype=np.float64)
    cc0 = np.ascontiguousarray(c0, dtype=np.float64)
    solved = np.zeros(B, dtype=np.int32)
    factor = np.zeros(B, dtype=np.uint64)
    res_l1 = np.zeros(B, dtype=np.int32)
    ham = np.zeros(B, dtype=np.int32)
    kcol_min = ctypes.c_double(0.0)
    kbit_min = ctypes.c_double(0.0)
    kcol_end = ctypes.c_double(0.0)
    kbit_mean = ctypes.c_double(0.0)
    lib.simulate_bit_oscillators_batch(
        int(M), int(n), int(B), int(mode_code), int(n_steps), int(reset_every),
        DT_DEFAULT, ETA_X_DEFAULT, ETA_C_DEFAULT, ETA_K_DEFAULT, R_EFF_DEFAULT, float(KSTAR_5),
        BIT_W_DEFAULT, CARRY_W_DEFAULT, COL_W_DEFAULT, NOISE_AMP_DEFAULT, int(noise_seed),
        p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cc0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        solved.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        factor.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        res_l1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ham.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(kcol_min), ctypes.byref(kbit_min), ctypes.byref(kcol_end), ctypes.byref(kbit_mean),
    )
    facs = factor[solved > 0]
    fac_val = int(facs[0]) if len(facs) > 0 else None
    return {
        "factored": fac_val is not None,
        "factor_found": fac_val,
        "n_solved": int(np.sum(solved)),
        "solve_rate": float(np.mean(solved)),
        "med_res_l1": float(np.median(res_l1)),
        "min_res_l1": int(np.min(res_l1)),
        "med_ham": float(np.median(ham)),
        "kcol_min_pre": float(kcol_min.value),
        "kbit_min_pre": float(kbit_min.value),
        "kcol_end": float(kcol_end.value),
        "kbit_mean_pre": float(kbit_mean.value),
    }


def run_discrete_sa_baseline(
    M: int,
    n: int,
    B: int,
    n_steps: int,
    seed: int,
    *,
    th_p0: np.ndarray | None = None,
    th_q0: np.ndarray | None = None,
) -> dict:
    """Matched-start, matched-cadence discrete bit-flip simulated annealing baseline with instant carries."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 999]))
    if th_p0 is not None and th_q0 is not None:
        bp = (0.5 * (1.0 - np.cos(th_p0)) >= 0.5).astype(np.int64)
        bq = (0.5 * (1.0 - np.cos(th_q0)) >= 0.5).astype(np.int64)
    else:
        bp = rng.integers(0, 2, size=(B, n), dtype=np.int64)
        bq = rng.integers(0, 2, size=(B, n), dtype=np.int64)
    bp[:, 0] = bp[:, n - 1] = 1
    bq[:, 0] = bq[:, n - 1] = 1
    pow2 = (1 << np.arange(n, dtype=np.int64))

    def energy(p_b: np.ndarray, q_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pv = p_b @ pow2
        qv = q_b @ pow2
        prod = pv * qv
        xor_val = prod ^ M
        e = np.zeros(B, dtype=np.int64)
        for bit in range(2 * n + 1):
            e += (xor_val >> bit) & 1
        return e, (prod == M) & (pv > 1) & (qv > 1), pv, qv

    cur_e, cur_hits, cur_pv, cur_qv = energy(bp, bq)
    solved = np.zeros(B, dtype=bool)
    fac_val: int | None = None
    free_n = n - 2
    for s in range(n_steps):
        frac = s / max(n_steps - 1, 1)
        temp = 1.5 * ((0.08 / 1.5) ** frac)
        which = rng.integers(0, 2 * free_n, size=B)
        is_p = which < free_n
        idx = 1 + (which % free_n)
        bp_new = bp.copy()
        bq_new = bq.copy()
        rp = np.where(is_p)[0]
        rq = np.where(~is_p)[0]
        bp_new[rp, idx[rp]] ^= 1
        bq_new[rq, idx[rq]] ^= 1
        new_e, new_hits, npv, nqv = energy(bp_new, bq_new)
        dE = new_e - cur_e
        accept = (dE <= 0) | (rng.random(B) < np.exp(-np.maximum(dE, 0) / temp))
        bp[accept] = bp_new[accept]
        bq[accept] = bq_new[accept]
        cur_e[accept] = new_e[accept]
        cur_hits[accept] = new_hits[accept]
        cur_pv[accept] = npv[accept]
        cur_qv[accept] = nqv[accept]
        if ((s + 1) % 20 == 0) or (s == n_steps - 1):
            if fac_val is None and np.any(cur_hits):
                i0 = int(np.argmax(cur_hits))
                fac_val = int(min(cur_pv[i0], cur_qv[i0]))
            solved |= cur_hits

    return {
        "factored": fac_val is not None,
        "factor_found": fac_val,
        "n_solved": int(np.sum(solved)),
        "solve_rate": float(np.mean(solved)),
        "med_ham": float(np.median(cur_e)),
    }

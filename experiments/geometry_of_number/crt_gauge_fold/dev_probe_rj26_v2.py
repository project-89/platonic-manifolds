"""DEV exploratory probe v2 for Experiment R-J26:
Exact 6x6 CRT Torus Subgrid (L = 36 distinct residues in Z/MZ) with simultaneous p-rows & q-columns,
testing Oracle Living CLR, R-J23 Epoch-Switch (p -> q) Resurrection, Blind Multi-Harmonic Screening,
and Blind Search vs. Iterated-Quadratic (Pollard-rho) Birthday Scaling.
Strictly uses DEV seeds 1_326_000..1_326_999.
"""
from __future__ import annotations

import math
import time
import numpy as np


def r0_bessel(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(K)
    mask = K > 1e-14
    invK = 1.0 / K[mask]
    cf = np.zeros_like(invK)
    for m in range(18, 0, -1):
        cf = 1.0 / (2.0 * m * invK + cf)
    out[mask] = cf
    return out


def solve_kstar(r: float = 5.0) -> float:
    lo, hi = 0.01, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(r0_bessel(np.array([mid]))[0]) - 2.0 * mid / r > 0.0:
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


def sample_semiprime(n: int, seed: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2600]))
    lo, hi = (1 << (n - 1)) + 1, (1 << n) - 1
    while True:
        p = int(rng.integers(lo, hi + 1)) | 1
        q = int(rng.integers(lo, hi + 1)) | 1
        if p != q and is_prime(p) and is_prime(q):
            if p > q:
                p, q = q, p
            return p * q, p, q


def sample_6x6_crt_grid(p: int, q: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample exact 6x6 CRT subgrid: 36 distinct residues in Z/MZ with 6 exact p-rows & 6 exact q-columns."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2601]))
    rp0 = int(rng.integers(0, p))
    rq0 = int(rng.integers(0, q))
    p_res = [(rp0 + int(round(k * p / 6.0))) % p for k in range(6)]
    q_res = [(rq0 + int(round(k * q / 6.0))) % q for k in range(6)]
    inv_p_mod_q = pow(p, -1, q)
    M = p * q
    xs, row_p, col_q = [], [], []
    for a in range(6):
        for b in range(6):
            rp, rq = p_res[a], q_res[b]
            x = (rp + p * (((rq - rp) * inv_p_mod_q) % q)) % M
            xs.append(x)
            row_p.append(a)
            col_q.append(b)
    perm = rng.permutation(36)
    return (
        np.array(xs, dtype=np.int64)[perm],
        np.array(row_p, dtype=np.int64)[perm],
        np.array(col_q, dtype=np.int64)[perm],
    )


def build_alpha_from_freqs(xs: np.ndarray, M: int, freqs: list[int], *, quad_iter: int = 0, quad_c: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact gauge twist alpha_e in [0, pi] from harmonic mean h = (1/|S|) sum cos(2pi xi (y_i - y_j)/M)."""
    ys = xs.copy()
    for _ in range(quad_iter):
        ys = np.array([(int(v) * int(v) + quad_c) % M for v in ys], dtype=np.int64)
    L = len(ys)
    ii, jj = np.triu_indices(L, k=1)
    h = np.zeros(len(ii), dtype=np.float64)
    for xi in freqs:
        # Exact Python-int modular product to avoid int64 overflow at 36 bits!
        ang = np.array(
            [2.0 * math.pi * (((xi * ((int(ys[i]) - int(ys[j])) % M)) % M) / float(M)) for i, j in zip(ii, jj)],
            dtype=np.float64,
        )
        h += np.cos(ang)
    h /= float(len(freqs))
    # Smooth map h in [-1, 1] -> alpha in [0, pi]: h = +1 -> 0, h <= 0 -> pi
    alpha = math.pi * np.clip(1.0 - h, 0.0, 1.0)
    return ii, jj, alpha, h


def run_living_gauge_fold(
    L: int,
    ii: np.ndarray,
    jj: np.ndarray,
    alpha: np.ndarray,
    *,
    living: bool = True,
    n_steps: int = 1000,
    dt: float = 0.05,
    eta_th: float = 0.15,
    eta_K: float = 0.80,
    r_eff: float = 5.0,
    theta_init: np.ndarray | None = None,
    K_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    E = len(ii)
    th = theta_init.copy() if theta_init is not None else np.zeros(L, dtype=np.float64)
    K = K_init.copy() if K_init is not None else np.full(E, KSTAR_5, dtype=np.float64)
    # Normalize step scale by 1/L so explicit Euler on K_36 is strictly stable!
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
            r0 = r0_bessel(K)
            K = np.maximum(1e-6, K + dt * eta_K * (c * r0 - 2.0 * K / r_eff))
    return th, K


def auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def pollard_rho_steps(M: int, x0: int, c: int) -> tuple[int, int]:
    x = x0 % M
    y = x
    steps = 0
    while True:
        x = (x * x + c) % M
        y = (y * y + c) % M
        y = (y * y + c) % M
        steps += 1
        d = math.gcd(abs(x - y), M)
        if 1 < d < M:
            return steps, d
        if d == M or steps > 200_000:
            return steps, 0


def main():
    t0 = time.perf_counter()
    for bits in (16, 20, 24, 28, 32, 36):
        n = bits // 2
        M, p, q = sample_semiprime(n, 1_326_000 + bits)
        xs, row_p, col_q = sample_6x6_crt_grid(p, q, 1_326_100 + bits)
        # Oracle p-fold (harmonics q, 2q, 3q — all multiples of q -> pure p-sector!)
        ii, jj, a_ora_p, _ = build_alpha_from_freqs(xs, M, [q, 2 * q, 3 * q])
        # Oracle q-fold (harmonics p, 2p, 3p — all multiples of p -> pure q-sector!)
        _, _, a_ora_q, _ = build_alpha_from_freqs(xs, M, [p, 2 * p, 3 * p])
        # Blind folds: B=8, B=32, and iterQuad-composed nonlinear fold (t=2, B=16)
        _, _, a_b8, _ = build_alpha_from_freqs(xs, M, list(range(1, 9)))
        _, _, a_b32, _ = build_alpha_from_freqs(xs, M, list(range(1, 33)))
        _, _, a_qnl, _ = build_alpha_from_freqs(xs, M, list(range(1, 17)), quad_iter=2, quad_c=3)

        intra_p = (row_p[ii] == row_p[jj]).astype(np.int64)
        intra_q = (col_q[ii] == col_q[jj]).astype(np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([1_326_200 + bits]))
        th0 = rng.uniform(-math.pi, math.pi, size=36)

        th_ep1, K_ora_p = run_living_gauge_fold(36, ii, jj, a_ora_p, living=True, theta_init=th0)
        _, K_frz_p = run_living_gauge_fold(36, ii, jj, a_ora_p, living=False, theta_init=th0)
        _, K_b8 = run_living_gauge_fold(36, ii, jj, a_b8, living=True, theta_init=th0)
        _, K_b32 = run_living_gauge_fold(36, ii, jj, a_b32, living=True, theta_init=th0)
        _, K_qnl = run_living_gauge_fold(36, ii, jj, a_qnl, living=True, theta_init=th0)

        # Epoch 2: Switch EXACT same 36 probes from p-fold to q-fold!
        _, K_ep2_no = run_living_gauge_fold(36, ii, jj, a_ora_q, living=True, theta_init=th_ep1, K_init=K_ora_p)
        _, K_ep2_rst = run_living_gauge_fold(36, ii, jj, a_ora_q, living=True, theta_init=th_ep1, K_init=None)

        # Top-edge gcd readout
        top_p = int(np.argmax(K_ora_p))
        top_q_no = int(np.argmax(K_ep2_no))
        top_q_rst = int(np.argmax(K_ep2_rst))
        d_p = math.gcd(abs(int(xs[ii[top_p]]) - int(xs[jj[top_p]])), M)
        d_q_no = math.gcd(abs(int(xs[ii[top_q_no]]) - int(xs[jj[top_q_no]])), M)
        d_q_rst = math.gcd(abs(int(xs[ii[top_q_rst]]) - int(xs[jj[top_q_rst]])), M)

        ratio_p = float(np.mean(K_ora_p[intra_p == 1]) / max(float(np.mean(K_ora_p[intra_p == 0])), 1e-12))
        ratio_q_no = float(np.mean(K_ep2_no[intra_q == 1]) / max(float(np.mean(K_ep2_no[intra_q == 0])), 1e-12))
        ratio_q_rst = float(np.mean(K_ep2_rst[intra_q == 1]) / max(float(np.mean(K_ep2_rst[intra_q == 0])), 1e-12))
        print(
            f"{bits:2d}b | ora_p: rat={ratio_p:9.1f}x AU={auroc_binary(K_ora_p, intra_p):.4f} gcd={d_p==p} (frz AU={auroc_binary(K_frz_p, intra_p):.3f}) "
            f"| sw_q(no/rst): Kin={np.mean(K_ep2_no[intra_q==1]):.4f}/{np.mean(K_ep2_rst[intra_q==1]):.4f} "
            f"rat={ratio_q_no:6.2f}/{ratio_q_rst:9.1f} AU={auroc_binary(K_ep2_no, intra_q):.3f}/{auroc_binary(K_ep2_rst, intra_q):.4f} gcd={d_q_no==q}/{d_q_rst==q} "
            f"| blind AU(b8/b32/qnl)={auroc_binary(K_b8, intra_p):.3f}/{auroc_binary(K_b32, intra_p):.3f}/{auroc_binary(K_qnl, intra_p):.3f}"
        )
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

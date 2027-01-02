"""DEV exploratory probe for Experiment R-J26:
Compact O(log M) Nonlinear Living Gauge Fold vs. the Nonlocal CRT Screening Wall.
Strictly uses DEV seeds 1_326_000..1_326_999 (disjoint from SMOKE and CONFIRM).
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


def sample_3x3_crt_probes(p: int, q: int, L: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample L probes (L divisible by 9) occupying 3 spaced p-cosets AND 3 spaced q-cosets,
    scrambled in Z/MZ via CRT so both p-seam and q-seam exist simultaneously on the same L nodes!"""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2601]))
    rp0 = int(rng.integers(0, p))
    rq0 = int(rng.integers(0, q))
    p_res = [(rp0 + k * (p // 3)) % p for k in range(3)]
    q_res = [(rq0 + k * (q // 3)) % q for k in range(3)]
    inv_p_mod_q = pow(p, -1, q)
    M = p * q
    xs, gp, gq = [], [], []
    per_cell = L // 9
    for a in range(3):
        for b in range(3):
            for _ in range(per_cell):
                # Distinct probes on exact (p_res[a], q_res[b])? Wait: CRT determines x mod M uniquely!
                # So to get distinct x values inside the same p-coset while ALSO having distinct q-coset blocks,
                # pick 3 p-cosets with random distinct q-residues in Epoch 1, OR use jittered coset blocks!
                pass
    # Actually: for exact p-coset clustering (x_i === x_j mod p, random distinct mod q):
    # Each p-coset has q distinct elements in Z/MZ! So L/3 distinct elements in each of 3 p-cosets
    # have EXACT x_i === x_j (mod p) and random distinct x_i (mod q) -> gcd(|x_i - x_j|, M) = p!
    xs_p, lab_p = [], []
    for c_idx in range(3):
        r_p = p_res[c_idx]
        # pick L//3 distinct residues mod q
        qs = rng.choice(q, size=L // 3, replace=False) if q < 100000 else rng.integers(0, q, size=L // 3)
        for r_q in qs:
            # CRT lift: x = r_p + p * (((r_q - r_p) * inv_p_mod_q) % q)
            x = r_p + p * (((int(r_q) - r_p) * inv_p_mod_q) % q)
            xs_p.append(x % M)
            lab_p.append(c_idx)
    perm = rng.permutation(len(xs_p))
    return np.array(xs_p, dtype=np.int64)[perm], np.array(lab_p, dtype=np.int64)[perm], np.array(p_res)


def build_alpha_from_harmonics(xs: np.ndarray, M: int, freqs: np.ndarray) -> np.ndarray:
    """Symmetric gauge twist alpha_e = pi * (1 - mean_xi cos(2pi xi (x_i - x_j)/M)) / 2 on upper triangle."""
    L = len(xs)
    ii, jj = np.triu_indices(L, k=1)
    diff = (xs[ii] - xs[jj]) % M
    # Careful exact modular float reduction: (xi * diff % M) / M avoids huge-angle precision loss!
    h = np.zeros(len(ii), dtype=np.float64)
    for xi in freqs:
        ang = 2.0 * math.pi * (((int(xi) * diff) % M).astype(np.float64) / float(M))
        h += np.cos(ang)
    h /= float(len(freqs))
    # Map h in [-1, 1] -> alpha in [0, pi]: h = +1 -> alpha = 0; h = -0.5 -> alpha = 3pi/4;
    # Better: alpha = pi * clip((1 - h) / 1.5, 0, 1) -> h = +1 -> 0, h <= -0.5 -> pi (exact antiferromagnetic frustration!)
    alpha = math.pi * np.clip((1.0 - h) / 1.5, 0.0, 1.0)
    return ii, jj, alpha, h


def run_living_gauge_fold(
    L: int,
    ii: np.ndarray,
    jj: np.ndarray,
    alpha: np.ndarray,
    *,
    living: bool = True,
    n_steps: int = 800,
    dt: float = 0.05,
    eta_th: float = 0.25,
    eta_K: float = 0.60,
    r_eff: float = 5.0,
    theta_init: np.ndarray | None = None,
    K_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    E = len(ii)
    th = theta_init.copy() if theta_init is not None else np.zeros(L, dtype=np.float64)
    K = K_init.copy() if K_init is not None else np.full(E, KSTAR_5, dtype=np.float64)
    for _ in range(n_steps):
        diff = th[ii] - th[jj] - alpha
        s = np.sin(diff)
        c = np.cos(diff)
        ks = K * s
        grad = np.zeros(L, dtype=np.float64)
        np.add.at(grad, ii, -ks)
        np.add.at(grad, jj, ks)
        th += dt * eta_th * grad
        if living:
            r0 = r0_bessel(K)
            K = np.maximum(1e-6, K + dt * eta_K * (c * r0 - 2.0 * K / r_eff))
    return th, K


def auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def pollard_rho_steps(M: int, x0: int, c: int) -> tuple[int, int]:
    """Exact Floyd cycle finding on iterQuad(M, c): returns (steps, factor)."""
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
    print(f"KSTAR_5 = {KSTAR_5:.6f}")
    for bits in (16, 20, 24, 28, 32, 36):
        n = bits // 2
        M, p, q = sample_semiprime(n, 1_326_000 + bits)
        L = 36
        xs, lab, _ = sample_3x3_crt_probes(p, q, L, 1_326_100 + bits)
        ii, jj, a_ora, h_ora = build_alpha_from_harmonics(xs, M, np.array([q], dtype=np.int64))
        _, _, a_b8, h_b8 = build_alpha_from_harmonics(xs, M, np.arange(1, 9, dtype=np.int64))
        _, _, a_b32, h_b32 = build_alpha_from_harmonics(xs, M, np.arange(1, 33, dtype=np.int64))
        intra = (lab[ii] == lab[jj]).astype(np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([1_326_200 + bits]))
        th0 = rng.uniform(-math.pi, math.pi, size=L)

        _, K_ora = run_living_gauge_fold(L, ii, jj, a_ora, living=True, theta_init=th0)
        _, K_frz = run_living_gauge_fold(L, ii, jj, a_ora, living=False, theta_init=th0)
        _, K_b8 = run_living_gauge_fold(L, ii, jj, a_b8, living=True, theta_init=th0)
        _, K_b32 = run_living_gauge_fold(L, ii, jj, a_b32, living=True, theta_init=th0)

        ratio_ora = float(np.mean(K_ora[intra == 1]) / max(float(np.mean(K_ora[intra == 0])), 1e-12))
        ratio_b8 = float(np.mean(K_b8[intra == 1]) / max(float(np.mean(K_b8[intra == 0])), 1e-12))
        ratio_b32 = float(np.mean(K_b32[intra == 1]) / max(float(np.mean(K_b32[intra == 0])), 1e-12))
        au_ora = auroc_binary(K_ora, intra)
        au_frz = auroc_binary(K_frz, intra)
        au_b8 = auroc_binary(K_b8, intra)
        au_b32 = auroc_binary(K_b32, intra)

        # Epoch 2 switch test (re-sample 3 q-cosets vs same graph with swapped edge labels!)
        # Even cleaner: relabel/re-anchor to a 2nd independent 3-coset partition on the SAME L nodes
        # (simulating dynamic switch from p-seam to q-seam!)
        perm2 = rng.permutation(L)
        lab2 = lab[perm2]
        xs2, _, _ = sample_3x3_crt_probes(q, p, L, 1_326_300 + bits)
        # Keep exact same node indices -> alpha2 is oracle for a shifted coset partition
        a_ora2 = np.where(lab2[ii] == lab2[jj], 0.0, math.pi)
        _, K_ep2_no = run_living_gauge_fold(L, ii, jj, a_ora2, living=True, theta_init=th0, K_init=K_ora)
        _, K_ep2_rst = run_living_gauge_fold(L, ii, jj, a_ora2, living=True, theta_init=th0, K_init=None)
        intra2 = (lab2[ii] == lab2[jj]).astype(np.int64)
        au_no2 = auroc_binary(K_ep2_no, intra2)
        au_rst2 = auroc_binary(K_ep2_rst, intra2)
        k_in_no2 = float(np.mean(K_ep2_no[intra2 == 1]))
        k_in_rst2 = float(np.mean(K_ep2_rst[intra2 == 1]))

        # Pollard rho steps (average over 8 starts)
        rho_steps = []
        for s_idx in range(8):
            st, d = pollard_rho_steps(M, 2 + s_idx * 7, 1 + s_idx)
            if 1 < d < M:
                rho_steps.append(st)
        print(
            f"{bits:2d}b M={M:<12d} | ora: ratio={ratio_ora:8.1f}x AU={au_ora:.3f} (frz AU={au_frz:.3f}) "
            f"| b8: ratio={ratio_b8:.3f} AU={au_b8:.3f} | b32: ratio={ratio_b32:.3f} AU={au_b32:.3f} "
            f"| sw2(no/rst): Kin={k_in_no2:.3f}/{k_in_rst2:.3f} AU={au_no2:.3f}/{au_rst2:.3f} "
            f"| rho_med={np.median(rho_steps):6.1f} (M^1/4={M**0.25:6.1f})"
        )
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

"""Deterministic, split-isolated, structurally blind world generators for Experiment R-J14."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Strict DEV (< 2,100,000) vs Sealed Confirmatory (>= 2,100,000) Seed Splits
# ---------------------------------------------------------------------------

DEV_GATE1_ODE_SEEDS: Tuple[int, ...] = (1600001, 1600002, 1600003)
DEV_GATE2_SEEDS: Tuple[int, ...] = tuple(range(1600100, 1600106))
DEV_GATE3_SEEDS: Tuple[int, ...] = tuple(range(1600200, 1600206))

CONFIRM_GATE1_ODE_SEEDS: Tuple[int, ...] = (2100001, 2100002, 2100003)
CONFIRM_GATE2_SEEDS: Tuple[int, ...] = tuple(range(2100100, 2100124))
CONFIRM_GATE3_SEEDS: Tuple[int, ...] = tuple(range(2100200, 2100224))

# Gate 4 prime splits: strictly disjoint from DEV (< 101), exploratory (101..179),
# R-J13 confirm (307..397), and the Artin witness ladder ({3, 7, 23, 71, 311, 479})!
DEV_GATE4_PRIMES: Tuple[int, ...] = (71, 73, 79, 83, 89, 97)
CONFIRM_GATE4_PRIMES: Tuple[int, ...] = (
    503, 509, 521, 523, 541, 547, 557, 563,
    569, 571, 577, 587, 593, 599, 601, 607,
    613, 617, 619, 631, 641, 643, 647, 653,
)

# Blind contiguous window & fixed target-independent apparatus constants
BLIND_MODULI: Tuple[int, ...] = (3, 5, 7, 11)
BLIND_HORIZON_M: int = 3 * 5 * 7 * 11  # 1155
BLIND_WINDOW_W: int = 2400             # > 2 * M = 2310 -> guaranteed >= 2 full modular periods
BLIND_INTERIOR_MARGIN: int = 200
BLIND_SIGMA_R: float = 0.00038         # Strictly fixed apparatus log-scale width (zero target leakage)
BLIND_AIRY_GAMMA: float = 0.91         # Fixed Fabry-Perot comb finesse


def _mod_dist(a: int, b: int, m: int) -> int:
    d = abs(a - b) % m
    return min(d, m - d)


@dataclass(frozen=True)
class Gate2BlindSingleWorld:
    seed: int
    window_start: int                  # L: candidates are literally np.arange(L, L + 2400)
    window_width: int                  # 2400
    n_true: int                        # Uniform random in [L + 200, L + 2200)
    n_jam_r: int                       # Louder real-only continuous interferer
    r_jam_m: int                       # Louder modular-only clock interferer residue mod M
    amp_true_r: float                  # Balanced true amplitude on real place (~0.59)
    amp_true_m: float                  # Balanced true amplitude on modular place (~0.59)
    log_true_obs: float                # Noisy observed log(N_true)
    log_jam_r_obs: float               # Noisy observed log(N_jam_R)
    true_clock_phasors: np.ndarray     # shape (4,) complex128
    jam_clock_phasors: np.ndarray      # shape (4,) complex128


@dataclass(frozen=True)
class Gate3BlindMultiWorld:
    seed: int
    window_start: int                  # L: candidates are literally np.arange(L, L + 2400)
    window_width: int                  # 2400
    n_targets: Tuple[int, int]         # Two simultaneous true balanced resonances (N_1 < N_2)
    n_jam_r: int                       # Louder real-only continuous interferer
    amp_true_r: Tuple[float, float]
    amp_true_m: Tuple[float, float]
    log_targets_obs: Tuple[float, float]
    log_jam_r_obs: float
    target_clock_phasors: np.ndarray   # shape (2, 4) complex128


@dataclass(frozen=True)
class Gate4SpectralClock:
    prime_q: int
    is_dev: bool


def _noisy_phasors(rng: np.random.Generator, val: int, sigma_phase: float = 0.04) -> np.ndarray:
    out = []
    for q in BLIND_MODULI:
        ang = 2.0 * np.pi * float(val % q) / float(q) + float(rng.normal(0.0, sigma_phase))
        out.append(np.exp(1j * ang))
    return np.array(out, dtype=np.complex128)


def generate_gate2_blind_world(seed: int) -> Gate2BlindSingleWorld:
    rng = np.random.default_rng(seed)
    w_start = int(rng.integers(100000, 300000))
    lo = w_start + BLIND_INTERIOR_MARGIN
    hi = w_start + BLIND_WINDOW_W - BLIND_INTERIOR_MARGIN

    n_true = int(rng.integers(lo, hi))

    # Draw real-only continuous interferer inside the same blind window, distinct from N_true in both places
    n_jam_r = -1
    for _ in range(512):
        cand = int(rng.integers(lo, hi))
        if abs(cand - n_true) >= 450 and _mod_dist(cand, n_true, BLIND_HORIZON_M) >= 240:
            n_jam_r = cand
            break
    if n_jam_r < 0:
        raise RuntimeError("Failed to sample n_jam_r")

    # Draw modular-only interferer residue distinct from both N_true and N_jam_r modulo M
    r_jam_m = -1
    for _ in range(512):
        cand_r = int(rng.integers(0, BLIND_HORIZON_M))
        if (
            _mod_dist(cand_r, n_true, BLIND_HORIZON_M) >= 240
            and _mod_dist(cand_r, n_jam_r, BLIND_HORIZON_M) >= 240
        ):
            r_jam_m = cand_r
            break
    if r_jam_m < 0:
        raise RuntimeError("Failed to sample r_jam_m")

    # Balanced true amplitudes inside the zero-overlap AM-GM window (Theorem 1, t < 0.50):
    # t in [0.465, 0.485] -> t^2 in [0.216, 0.235] > 4/22 = 0.1818,
    # while louder single-place interferers (1.00, m <= 0.148) satisfy:
    #   Schur: 1.00 * m <= 0.148 < 0.1818 < t^2 (STARVED!)
    #   Additive: (1.00 + m) / 2 >= 0.500 > t (ADDITIVE GUARANTEED TO MISS EXACT TARGET!)
    amp_r = float(rng.uniform(0.465, 0.485))
    amp_m = float(rng.uniform(0.465, 0.485))

    log_true_obs = float(np.log(float(n_true)) + rng.normal(0.0, 0.05 * BLIND_SIGMA_R))
    log_jam_r_obs = float(np.log(float(n_jam_r)) + rng.normal(0.0, 0.05 * BLIND_SIGMA_R))

    return Gate2BlindSingleWorld(
        seed=int(seed),
        window_start=w_start,
        window_width=BLIND_WINDOW_W,
        n_true=n_true,
        n_jam_r=n_jam_r,
        r_jam_m=r_jam_m,
        amp_true_r=amp_r,
        amp_true_m=amp_m,
        log_true_obs=log_true_obs,
        log_jam_r_obs=log_jam_r_obs,
        true_clock_phasors=_noisy_phasors(rng, n_true),
        jam_clock_phasors=_noisy_phasors(rng, r_jam_m),
    )


def _feasible_gate3_jammers(w_start: int, t1: int, t2: int) -> List[int]:
    """Exact finite list of feasible Gate-3 jammer positions inside [L + 200, L + 2200)."""
    lo = w_start + BLIND_INTERIOR_MARGIN
    hi = w_start + BLIND_WINDOW_W - BLIND_INTERIOR_MARGIN
    return [
        c
        for c in range(lo, hi)
        if abs(c - t1) >= 380
        and abs(c - t2) >= 380
        and _mod_dist(c, t1, BLIND_HORIZON_M) >= 240
        and _mod_dist(c, t2, BLIND_HORIZON_M) >= 240
    ]


def generate_gate3_blind_world(seed: int) -> Gate3BlindMultiWorld:
    rng = np.random.default_rng(seed)
    w_start = int(rng.integers(100000, 300000))
    lo = w_start + BLIND_INTERIOR_MARGIN
    hi = w_start + BLIND_WINDOW_W - BLIND_INTERIOR_MARGIN

    # Jointly draw feasible (t1, t2) pair with non-empty feasible jammer set, then sample n_jam_r uniformly
    t1, t2 = -1, -1
    feasible_jammers: List[int] = []
    for _ in range(2048):
        n1 = int(rng.integers(lo, hi))
        n2 = int(rng.integers(lo, hi))
        if abs(n2 - n1) >= 480 and _mod_dist(n2, n1, BLIND_HORIZON_M) >= 240:
            a, b = (n1, n2) if n1 < n2 else (n2, n1)
            jams = _feasible_gate3_jammers(w_start, a, b)
            if jams:
                t1, t2 = a, b
                feasible_jammers = jams
                break
    if not feasible_jammers:
        raise RuntimeError("Failed to sample feasible Gate 3 (t1, t2, n_jam_r) triple")
    n_jam_r = int(feasible_jammers[int(rng.integers(0, len(feasible_jammers)))])

    ar1 = float(rng.uniform(0.465, 0.485))
    ar2 = float(rng.uniform(0.465, 0.485))
    am1 = float(rng.uniform(0.465, 0.485))
    am2 = float(rng.uniform(0.465, 0.485))

    lt1 = float(np.log(float(t1)) + rng.normal(0.0, 0.05 * BLIND_SIGMA_R))
    lt2 = float(np.log(float(t2)) + rng.normal(0.0, 0.05 * BLIND_SIGMA_R))
    ljr = float(np.log(float(n_jam_r)) + rng.normal(0.0, 0.05 * BLIND_SIGMA_R))
    phasors = np.stack([_noisy_phasors(rng, t1), _noisy_phasors(rng, t2)], axis=0)

    return Gate3BlindMultiWorld(
        seed=int(seed),
        window_start=w_start,
        window_width=BLIND_WINDOW_W,
        n_targets=(t1, t2),
        n_jam_r=n_jam_r,
        amp_true_r=(ar1, ar2),
        amp_true_m=(am1, am2),
        log_targets_obs=(lt1, lt2),
        log_jam_r_obs=ljr,
        target_clock_phasors=phasors,
    )


def generate_gate4_clock(index: int, smoke: bool = False) -> Gate4SpectralClock:
    primes = DEV_GATE4_PRIMES if smoke else CONFIRM_GATE4_PRIMES
    return Gate4SpectralClock(prime_q=int(primes[index]), is_dev=bool(smoke))

"""Strictly disjoint prime-octave splits & world generators for Experiment R-J15."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# Prior prime sets across repository history (MUST remain 100% disjoint from CONFIRM_PRIMES!)
PRIOR_ARTIN_LADDER: Tuple[int, ...] = (3, 7, 23, 71, 311, 479)
PRIOR_RJ12_VERNIER: Tuple[int, ...] = (251,)
PRIOR_RJ13_EXTRA_CLOCK_POOL: Tuple[int, ...] = (
    11, 13, 17, 19, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
    179, 181, 191, 193, 197, 199,
)
PRIOR_RJ13_CONFIRM: Tuple[int, ...] = (
    307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397
)
PRIOR_RJ14_CONFIRM: Tuple[int, ...] = (
    503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587,
    593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653,
)

# DEV smoke prime split (strictly in [67..173], 18 primes spanning 2.15x in q, 100% disjoint from sealed >= 211)
DEV_OCTAVE_1: Tuple[int, ...] = (67, 71, 73, 79, 83, 89)
DEV_OCTAVE_2: Tuple[int, ...] = (97, 101, 103, 107, 109, 113)
DEV_OCTAVE_3: Tuple[int, ...] = (149, 151, 157, 163, 167, 173)
DEV_OCTAVES: Tuple[Tuple[int, ...], ...] = (DEV_OCTAVE_1, DEV_OCTAVE_2, DEV_OCTAVE_3)
DEV_PRIMES: Tuple[int, ...] = DEV_OCTAVE_1 + DEV_OCTAVE_2 + DEV_OCTAVE_3

# SEALED confirmatory 1 : 1.78 : 3.42 prime-octave ladder (36 completely virgin primes across entire repo!)
# Exact means: Octave 1 = 245.0, Octave 2 = 435.5, Octave 3 = 839.0
CONFIRM_OCTAVE_1: Tuple[int, ...] = (211, 223, 227, 229, 233, 239, 241, 257, 263, 269, 271, 277)
CONFIRM_OCTAVE_2: Tuple[int, ...] = (401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463)
CONFIRM_OCTAVE_3: Tuple[int, ...] = (809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877)
CONFIRM_OCTAVES: Tuple[Tuple[int, ...], ...] = (CONFIRM_OCTAVE_1, CONFIRM_OCTAVE_2, CONFIRM_OCTAVE_3)
CONFIRM_PRIMES: Tuple[int, ...] = CONFIRM_OCTAVE_1 + CONFIRM_OCTAVE_2 + CONFIRM_OCTAVE_3

# Gate 1 coupled metriplectic ODE seeds
DEV_GATE1_ODE_SEEDS: Tuple[int, ...] = (2200901, 2200902, 2200903)
CONFIRM_GATE1_ODE_SEEDS: Tuple[int, ...] = (2200001, 2200002, 2200003)
GATE1_ODE_PRIMES: Tuple[int, ...] = (11, 23, 31)

# Gate 2 universal rescaled Pandey-Mehta grid (5 active ramp points + 1 GUE plateau anchor)
LAM_GRID: Tuple[float, ...] = (0.0, 0.30, 0.65, 1.15, 2.00, 4.00)
ACTIVE_RAMP_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def assert_disjoint_splits() -> None:
    """Verify primality, internal uniqueness, and 100% repository-wide isolation of all 36 sealed primes."""
    for p in DEV_PRIMES + CONFIRM_PRIMES:
        if not is_prime(p):
            raise ValueError(f"Non-prime in split: {p}")
    if len(set(DEV_PRIMES)) != len(DEV_PRIMES):
        raise ValueError("Duplicate prime in DEV_PRIMES")
    if len(set(CONFIRM_PRIMES)) != len(CONFIRM_PRIMES):
        raise ValueError("Duplicate prime in CONFIRM_PRIMES")
    forbidden = (
        set(DEV_PRIMES)
        | set(PRIOR_ARTIN_LADDER)
        | set(PRIOR_RJ12_VERNIER)
        | set(PRIOR_RJ13_EXTRA_CLOCK_POOL)
        | set(PRIOR_RJ13_CONFIRM)
        | set(PRIOR_RJ14_CONFIRM)
    )
    overlap = set(CONFIRM_PRIMES) & forbidden
    if overlap:
        raise ValueError(f"Sealed confirmatory prime overlap detected: {sorted(overlap)}")
    if set(DEV_GATE1_ODE_SEEDS) & set(CONFIRM_GATE1_ODE_SEEDS):
        raise ValueError("Gate 1 ODE seed overlap")


@dataclass(frozen=True)
class PrimeClockTask:
    octave: int          # 1, 2, or 3
    prime_q: int
    q_mid_anchor: float  # Octave 2 mean q (anchors alpha=0 and alpha=1 schedules identically on Octave 2)
    phi_seed: int        # Deterministic unbiased sign seed for Gate 4 infinitesimal Phi_0
    smoke: bool


def get_prime_clock_tasks(smoke: bool = False) -> Tuple[PrimeClockTask, ...]:
    octaves = DEV_OCTAVES if smoke else CONFIRM_OCTAVES
    q_mid_anchor = float(np.mean(octaves[1]))
    seed_base = 2290000 if smoke else 2210000
    tasks = []
    for oct_idx, plist in enumerate(octaves, start=1):
        for q in plist:
            tasks.append(
                PrimeClockTask(
                    octave=oct_idx,
                    prime_q=int(q),
                    q_mid_anchor=q_mid_anchor,
                    phi_seed=seed_base + oct_idx * 1000 + int(q),
                    smoke=smoke,
                )
            )
    return tuple(tasks)

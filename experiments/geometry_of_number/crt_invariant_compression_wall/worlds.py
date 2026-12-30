"""Strictly disjoint finite-ring splits for Experiment R-J16 (crt_invariant_compression_wall)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

WEYL_GENERATORS: Tuple[int, ...] = (2, 3, 5, 7)
HEALING_AMPS: Tuple[float, ...] = (0.00, 0.02, 0.08, 0.25, 1.05)
COMPRESSION_MODES: Tuple[str, ...] = ("fourier", "krylov_smooth", "block", "krylov_e1", "haar")

CONFIRM_COMP_M: int = 25
CONFIRM_COMP_B: int = 12
DEV_COMP_M: int = 15
DEV_COMP_B: int = 7

CONFIRM_SWEEP_MS: Tuple[int, ...] = (15, 25, 45, 95)
DEV_SWEEP_MS: Tuple[int, ...] = (11, 15, 25, 45)

# Prior repository spectral-clock banks (strictly excluded from all sealed R-J16 rings)
PRIOR_ARTIN_WITNESSES: Tuple[int, ...] = (3, 7, 23, 71, 311, 479)
PRIOR_RJ12_EXCLUDED: Tuple[int, ...] = (251,)
PRIOR_RJ13_EXTRA_CLOCK_POOL: Tuple[int, ...] = (
    11, 13, 17, 19, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167,
    173, 179, 181, 191, 193, 197, 199,
)
PRIOR_RJ13_CONFIRM: Tuple[int, ...] = (
    307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397,
)
PRIOR_RJ14_CONFIRM: Tuple[int, ...] = (
    503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587,
    593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653,
)
PRIOR_RJ15_CONFIRM: Tuple[int, ...] = (
    211, 223, 227, 229, 233, 239, 241, 257, 263, 269, 271, 277,
    401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463,
    809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877,
)
PRIOR_EXPLORATORY_PROBES: Tuple[int, ...] = (
    77, 91, 119, 133, 143, 161, 187, 209, 221, 247, 253, 299, 319, 323, 341, 377, 391,
    667, 673, 713, 719, 851, 899, 907, 1073, 1087, 1147, 1151,
    1189, 1247, 1271, 1333, 1363, 1457, 1517, 1537, 1591, 1643, 1763, 1829, 1961,
)

# Sealed Confirmatory Split (45 strictly unseen rings: 20 composites + 20 #orb=1 primes + 5 #orb=2 primes)
CONFIRM_BAND1_COMPOSITES: Tuple[Tuple[int, int], ...] = (
    (19, 23), (17, 29), (17, 31), (19, 29), (19, 31),
    (17, 37), (17, 41), (19, 37), (17, 43), (19, 41),
)
CONFIRM_BAND1_PRIMES: Tuple[int, ...] = (
    467, 487, 491, 499, 659, 661, 701, 709, 733, 773,
)
CONFIRM_BAND2_COMPOSITES: Tuple[Tuple[int, int], ...] = (
    (23, 41), (23, 43), (23, 47), (23, 53), (23, 59),
    (23, 61), (23, 67), (23, 71), (23, 73), (29, 59),
)
CONFIRM_BAND2_PRIMES: Tuple[int, ...] = (
    941, 991, 1091, 1217, 1367, 1399, 1543, 1627, 1669, 1709,
)
CONFIRM_REDUCIBLE_PRIMES: Tuple[int, ...] = (
    1009, 1129, 1201, 1319, 1559,
)

# DEV Smoke Split (26 rings, 100% disjoint from all 45 sealed confirmatory rings)
DEV_BAND1_COMPOSITES: Tuple[Tuple[int, int], ...] = (
    (11, 13), (11, 17), (11, 19), (13, 17), (13, 19), (11, 23),
)
DEV_BAND1_PRIMES: Tuple[int, ...] = (
    149, 191, 211, 223, 251, 257,
)
DEV_BAND2_COMPOSITES: Tuple[Tuple[int, int], ...] = (
    (13, 23), (11, 29), (17, 19), (11, 31), (13, 29), (17, 23),
)
DEV_BAND2_PRIMES: Tuple[int, ...] = (
    293, 313, 317, 331, 379, 389,
)
DEV_REDUCIBLE_PRIMES: Tuple[int, ...] = (
    311, 719,
)

ODE_CONFIRM_SEEDS: Tuple[Tuple[int, int], ...] = ((11, 2300001), (23, 2300002), (35, 2300003))
ODE_DEV_SEEDS: Tuple[Tuple[int, int], ...] = ((11, 2300901), (23, 2300902), (35, 2300903))


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def fourier_orbit_count(n: int, gens: Sequence[int] = WEYL_GENERATORS) -> int:
    """Count multiplicative orbits of <gens> acting on Z_n \\ {0}."""
    seen = set()
    count = 0
    for x in range(1, n):
        if x in seen:
            continue
        count += 1
        stack = [x]
        seen.add(x)
        while stack:
            u = stack.pop()
            for a in gens:
                v1 = (a * u) % n
                if v1 not in seen:
                    seen.add(v1)
                    stack.append(v1)
                v2 = (pow(a, -1, n) * u) % n
                if v2 not in seen:
                    seen.add(v2)
                    stack.append(v2)
    return count


@dataclass(frozen=True)
class RingClockTask:
    ring_n: int
    kind: str  # "composite" | "prime_irred" | "prime_reducible"
    band: int  # 1 | 2 | 0 (for reducible control)
    p1: Optional[int]
    p2: Optional[int]
    phi_seed: int
    haar_seed: int
    comp_m: int
    comp_b: int
    smoke: bool


def assert_disjoint_splits() -> None:
    """Verify primality, balance, orbit structure, compression premises, and complete split disjointness."""
    b1_c_ns = [a * b for a, b in CONFIRM_BAND1_COMPOSITES]
    b2_c_ns = [a * b for a, b in CONFIRM_BAND2_COMPOSITES]
    confirm_all = set(b1_c_ns) | set(CONFIRM_BAND1_PRIMES) | set(b2_c_ns) | set(CONFIRM_BAND2_PRIMES) | set(CONFIRM_REDUCIBLE_PRIMES)
    if len(confirm_all) != 45:
        raise ValueError(f"Expected 45 distinct sealed rings, got {len(confirm_all)}")

    prior_all = (
        set(PRIOR_ARTIN_WITNESSES)
        | set(PRIOR_RJ12_EXCLUDED)
        | set(PRIOR_RJ13_EXTRA_CLOCK_POOL)
        | set(PRIOR_RJ13_CONFIRM)
        | set(PRIOR_RJ14_CONFIRM)
        | set(PRIOR_RJ15_CONFIRM)
        | set(PRIOR_EXPLORATORY_PROBES)
    )
    overlap_prior = confirm_all & prior_all
    if overlap_prior:
        raise ValueError(f"Sealed rings overlap prior/exploratory banks: {sorted(overlap_prior)}")

    dev_b1_c = [a * b for a, b in DEV_BAND1_COMPOSITES]
    dev_b2_c = [a * b for a, b in DEV_BAND2_COMPOSITES]
    dev_all = set(dev_b1_c) | set(DEV_BAND1_PRIMES) | set(dev_b2_c) | set(DEV_BAND2_PRIMES) | set(DEV_REDUCIBLE_PRIMES)
    if len(dev_all) != 26:
        raise ValueError(f"Expected 26 distinct DEV rings, got {len(dev_all)}")
    overlap_dev = confirm_all & dev_all
    if overlap_dev:
        raise ValueError(f"Sealed rings overlap DEV split: {sorted(overlap_dev)}")

    # Verify algebraic premises for all composites & primes
    for label, comp_list, b_cut in (
        ("CONFIRM_B1", CONFIRM_BAND1_COMPOSITES, CONFIRM_COMP_B),
        ("CONFIRM_B2", CONFIRM_BAND2_COMPOSITES, CONFIRM_COMP_B),
        ("DEV_B1", DEV_BAND1_COMPOSITES, DEV_COMP_B),
        ("DEV_B2", DEV_BAND2_COMPOSITES, DEV_COMP_B),
    ):
        for p1, p2 in comp_list:
            if not (is_prime(p1) and is_prime(p2) and p1 < p2 and p1 >= 11):
                raise ValueError(f"Invalid composite pair ({p1}, {p2}) in {label}")
            n = p1 * p2
            if not ((max(WEYL_GENERATORS) + 1) * b_cut < n):
                raise ValueError(f"Theorem 4 premise violated on {n} with B={b_cut}")
            if not (b_cut < p1):
                raise ValueError(f"Theorem 6 Nyquist premise violated on ({p1},{p2}) with B={b_cut}")

    for label, prime_list, expected_orb, b_cut in (
        ("CONFIRM_B1_P", CONFIRM_BAND1_PRIMES, 1, CONFIRM_COMP_B),
        ("CONFIRM_B2_P", CONFIRM_BAND2_PRIMES, 1, CONFIRM_COMP_B),
        ("CONFIRM_RED_P", CONFIRM_REDUCIBLE_PRIMES, 2, CONFIRM_COMP_B),
        ("DEV_B1_P", DEV_BAND1_PRIMES, 1, DEV_COMP_B),
        ("DEV_B2_P", DEV_BAND2_PRIMES, 1, DEV_COMP_B),
        ("DEV_RED_P", DEV_REDUCIBLE_PRIMES, 2, DEV_COMP_B),
    ):
        for q in prime_list:
            if not is_prime(q):
                raise ValueError(f"{q} in {label} is not prime")
            orb = fourier_orbit_count(q)
            if expected_orb == 1 and orb != 1:
                raise ValueError(f"{q} in {label} has {orb} orbits, expected 1")
            if expected_orb >= 2 and orb < 2:
                raise ValueError(f"{q} in {label} has {orb} orbits, expected >= 2")
            if not ((max(WEYL_GENERATORS) + 1) * b_cut < q):
                raise ValueError(f"Theorem 4 premise violated on prime {q} with B={b_cut}")


def get_ring_tasks(smoke: bool) -> List[RingClockTask]:
    assert_disjoint_splits()
    comp_m = DEV_COMP_M if smoke else CONFIRM_COMP_M
    comp_b = DEV_COMP_B if smoke else CONFIRM_COMP_B
    seed_base = 2390000 if smoke else 2300000
    tasks: List[RingClockTask] = []
    if smoke:
        b1_c, b1_p = DEV_BAND1_COMPOSITES, DEV_BAND1_PRIMES
        b2_c, b2_p = DEV_BAND2_COMPOSITES, DEV_BAND2_PRIMES
        reds = DEV_REDUCIBLE_PRIMES
    else:
        b1_c, b1_p = CONFIRM_BAND1_COMPOSITES, CONFIRM_BAND1_PRIMES
        b2_c, b2_p = CONFIRM_BAND2_COMPOSITES, CONFIRM_BAND2_PRIMES
        reds = CONFIRM_REDUCIBLE_PRIMES

    for idx, (p1, p2) in enumerate(b1_c):
        n = p1 * p2
        tasks.append(RingClockTask(n, "composite", 1, p1, p2, seed_base + 100 + idx, seed_base + 5100 + idx, comp_m, comp_b, smoke))
    for idx, q in enumerate(b1_p):
        tasks.append(RingClockTask(q, "prime_irred", 1, None, None, seed_base + 200 + idx, seed_base + 5200 + idx, comp_m, comp_b, smoke))
    for idx, (p1, p2) in enumerate(b2_c):
        n = p1 * p2
        tasks.append(RingClockTask(n, "composite", 2, p1, p2, seed_base + 300 + idx, seed_base + 5300 + idx, comp_m, comp_b, smoke))
    for idx, q in enumerate(b2_p):
        tasks.append(RingClockTask(q, "prime_irred", 2, None, None, seed_base + 400 + idx, seed_base + 5400 + idx, comp_m, comp_b, smoke))
    for idx, q in enumerate(reds):
        tasks.append(RingClockTask(q, "prime_reducible", 0, None, None, seed_base + 500 + idx, seed_base + 5500 + idx, comp_m, comp_b, smoke))
    return tasks

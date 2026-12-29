"""Deterministic world generators and disjoint split seals for Experiment R-J11 (convex_capture_wave_sieve).

Strictly separates development seeds (DEV_SEEDS = 1200001..1200024, plus W=68 offset +10000 and W=84 offset +20000
and DEV scout pool < 1250000) and all prior R-J6..R-J10 confirmatory seeds (1300xxx..1720xxx) from R-J11 sealed
confirmatory seeds (>= 1800000).

Key Structural Anti-Leakage Seal (Zero-Oracle End-to-End Two-Organ Architecture):
Neither E2EUnorderedCloudWorld (Gate 3 / Gate 4A) nor E2EMediumShiftWorld (Gate 4B) contains any
oracle integer training pulse array. Organ 2's unordered physical resonator cloud must lock and
Airy-polish its fundamental carrier scale and evolve its multi-bounce logarithmic Dirichlet cavity
bonds solely from physical resonator lengths and Organ 1's settled anonymous crystal wave-train
(+ 40% irrational rival-comb noise).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Set, Tuple
import numpy as np

DEV_SEEDS: Tuple[int, ...] = tuple(range(1200001, 1200025))
W68_SEED_OFFSET: int = 10000
W84_SEED_OFFSET: int = 20000

GATE1_ANALYTIC_SEED: int = 1800000
GATE1_WARP_CRYSTAL_SEEDS: Tuple[int, ...] = (1800051, 1800052, 1800053)
GATE1_LOG_CAVITY_SEEDS: Tuple[int, ...] = (1800061, 1800062, 1800063)
GATE2_REANNEAL_SEEDS: Tuple[int, ...] = tuple(range(1800101, 1800125))
GATE3_E2E_BRIDGE_SEEDS: Tuple[int, ...] = tuple(range(1800201, 1800225))
GATE4_THIRD_RUNG_SEEDS: Tuple[int, ...] = tuple(range(1800301, 1800317))

GATE2_W68_SEEDS: Tuple[int, ...] = tuple(s + W68_SEED_OFFSET for s in GATE2_REANNEAL_SEEDS)
GATE4_W68_SEEDS: Tuple[int, ...] = tuple(s + W68_SEED_OFFSET for s in GATE4_THIRD_RUNG_SEEDS)
GATE4_W84_SEEDS: Tuple[int, ...] = tuple(s + W84_SEED_OFFSET for s in GATE4_THIRD_RUNG_SEEDS)

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    (GATE1_ANALYTIC_SEED,)
    + GATE1_WARP_CRYSTAL_SEEDS
    + GATE1_LOG_CAVITY_SEEDS
    + GATE2_REANNEAL_SEEDS
    + GATE2_W68_SEEDS
    + GATE3_E2E_BRIDGE_SEEDS
    + GATE4_THIRD_RUNG_SEEDS
    + GATE4_W68_SEEDS
    + GATE4_W84_SEEDS
)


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


def smallest_prime_factor(n: int) -> int:
    if n < 2:
        raise ValueError(f"smallest_prime_factor requires n >= 2, got {n}")
    if n % 2 == 0:
        return 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return d
        d += 2
    return n


def largest_prime_factor(n: int) -> int:
    if n < 2:
        raise ValueError(f"largest_prime_factor requires n >= 2, got {n}")
    x = int(n)
    best = 1
    while x % 2 == 0:
        best = 2
        x //= 2
    d = 3
    while d * d <= x:
        if x % d == 0:
            best = d
            while x % d == 0:
                x //= d
        d += 2
    if x > 1:
        best = x
    return best


def prime_factors_le(n: int, d_max: int) -> Set[int]:
    out: Set[int] = set()
    x = int(n)
    d = 2
    while d * d <= x:
        if x % d == 0:
            if d <= d_max:
                out.add(d)
            while x % d == 0:
                x //= d
        d += 1 if d == 2 else 2
    if 1 < x <= d_max:
        out.add(x)
    return out


def assert_disjoint_splits() -> None:
    """Enforce disjointness across all production seed groups (including W=68 and W=84 derived seeds) and >= 1800000."""
    dev_all = (
        set(DEV_SEEDS)
        | {s + W68_SEED_OFFSET for s in DEV_SEEDS}
        | {s + W84_SEED_OFFSET for s in DEV_SEEDS}
    )
    groups = (
        (GATE1_ANALYTIC_SEED,),
        GATE1_WARP_CRYSTAL_SEEDS,
        GATE1_LOG_CAVITY_SEEDS,
        GATE2_REANNEAL_SEEDS,
        GATE2_W68_SEEDS,
        GATE3_E2E_BRIDGE_SEEDS,
        GATE4_THIRD_RUNG_SEEDS,
        GATE4_W68_SEEDS,
        GATE4_W84_SEEDS,
    )
    seen: Set[int] = set()
    for g in groups:
        for s in g:
            if s < 1800000:
                raise RuntimeError(f"Production seed {s} violates confirmatory namespace >= 1800000")
            if s in dev_all:
                raise RuntimeError(f"Production seed {s} collides with DEV_SEEDS")
            if s in seen:
                raise RuntimeError(f"Duplicate production seed across gates: {s}")
            seen.add(s)


@dataclass(frozen=True)
class ManyBodySieveWorld:
    seed: int
    W: int
    M_op: int
    perm: np.ndarray        # perm[n - 1] = anonymous vertex id of integer n in 1..W
    true_int: np.ndarray    # true_int[vid] = hidden integer n in 1..W (evaluation only!)
    obs_edges: np.ndarray   # (E_obs, 3) = [src, dst, op_channel]
    is_lie: np.ndarray      # (E_obs,) bool (evaluation only!)
    held_edges: np.ndarray  # (E_held, 3) strictly disjoint true edges (evaluation only!)


def make_manybody_anonymous_world(
    seed: int,
    W: int = 56,
    frac_lie: float = 0.25,
    holdout_frac: float = 0.06,
) -> ManyBodySieveWorld:
    """Generate an anonymous W-vertex graph with ONLY (+1, +2, +3, +5, x2, x3) channels + 25% lies."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W).astype(np.int64)
    true_int = np.empty(W, dtype=np.int64)
    for idx, vid in enumerate(perm):
        true_int[int(vid)] = idx + 1

    op_perm = rng.permutation(6).astype(np.int64)
    M_op = 6

    raw_by_op: list[list[tuple[int, int, int]]] = [[] for _ in range(M_op)]
    for raw_idx, step in enumerate((1, 2, 3, 5)):
        ch = int(op_perm[raw_idx])
        for n in range(1, W - step + 1):
            raw_by_op[ch].append((int(perm[n - 1]), int(perm[n + step - 1]), ch))
    for raw_idx, mult in ((4, 2), (5, 3)):
        ch = int(op_perm[raw_idx])
        for n in range(1, W // mult + 1):
            raw_by_op[ch].append((int(perm[n - 1]), int(perm[mult * n - 1]), ch))

    obs_true: list[tuple[int, int, int]] = []
    held_true: list[tuple[int, int, int]] = []
    for ch in range(M_op):
        elist = raw_by_op[ch]
        order = rng.permutation(len(elist))
        n_hold = max(1, int(round(len(elist) * holdout_frac)))
        for rank, idx in enumerate(order):
            if rank < n_hold:
                held_true.append(elist[int(idx)])
            else:
                obs_true.append(elist[int(idx)])

    all_true_set = set(obs_true) | set(held_true)
    if set(obs_true) & set(held_true):
        raise RuntimeError("Observed and held-out true edges overlap")

    n_true = len(obs_true)
    n_lie = int(round(n_true * frac_lie / (1.0 - frac_lie)))
    used = set(all_true_set)
    lies: list[tuple[int, int, int]] = []
    while len(lies) < n_lie:
        ch = int(rng.integers(0, M_op))
        u = int(rng.integers(0, W))
        v = int(rng.integers(0, W))
        if u != v and (u, v, ch) not in used:
            used.add((u, v, ch))
            lies.append((u, v, ch))

    comb = obs_true + lies
    flags = [False] * len(obs_true) + [True] * len(lies)
    shuf = rng.permutation(len(comb))
    obs_arr = np.array([comb[int(i)] for i in shuf], dtype=np.int64)
    lie_arr = np.array([flags[int(i)] for i in shuf], dtype=bool)
    held_arr = np.array(held_true, dtype=np.int64)

    return ManyBodySieveWorld(
        seed=seed,
        W=W,
        M_op=M_op,
        perm=perm,
        true_int=true_int,
        obs_edges=obs_arr,
        is_lie=lie_arr,
        held_edges=held_arr,
    )


@dataclass(frozen=True)
class E2EUnorderedCloudWorld:
    seed: int
    d_max: int
    lam0: float
    omega_true: float
    lam_rival: float
    tubes: np.ndarray                 # UNORDERED unlabeled physical resonator lengths (zero oracle pulses!)
    is_prime_tube: np.ndarray         # bool (evaluation only!)
    tube_int_label: np.ndarray        # int: integer d in 2..d_max or -1 for defect (evaluation only!)
    prime_4d_ints: np.ndarray         # unseen 4-digit primes in [1001..2808]
    prime_4d_pulses: np.ndarray
    smooth53_4d_ints: np.ndarray      # unseen 4-digit 53-smooth composites in [1001..2808]
    smooth53_4d_pulses: np.ndarray
    hard53_4d_ints: np.ndarray        # unseen 4-digit 53-smooth hard composites (spf >= 17, P^+ <= 53)
    hard53_4d_pulses: np.ndarray
    band_71_83_comp_ints: np.ndarray  # third-rung band rescued at D_max=83: [5041..6889] (71 <= spf, P^+ <= 83)
    band_71_83_comp_pulses: np.ndarray
    band_71_83_prime_ints: np.ndarray # matched primes in [5041..6889]
    band_71_83_prime_pulses: np.ndarray
    band_89_rough_ints: np.ndarray    # shifted blind horizon beyond D_max=83: [7921..11999] (spf >= 89)
    band_89_rough_pulses: np.ndarray
    band_89_prime_ints: np.ndarray    # matched primes in [7921..11999]
    band_89_prime_pulses: np.ndarray


def make_e2e_unordered_cloud_world(
    seed: int,
    d_max: int = 53,
    n_defects: int = 248,
    jitter_rel: float = 0.015,
) -> E2EUnorderedCloudWorld:
    """Generate an UNORDERED physical resonator cloud (~80.5-82.7% non-integer defects) with ZERO oracle pulses."""
    rng = np.random.default_rng(seed + 50000 + 131 * d_max)
    lam0 = float(rng.uniform(1.35, 2.45))
    omega_true = (2.0 * math.pi) / lam0
    irr = float(rng.choice([math.sqrt(2.0) * 0.83, (math.sqrt(5.0) - 1.0) * 1.17, math.pi / 2.37]))
    lam_rival = lam0 * irr

    int_ratios = np.arange(2, d_max + 1, dtype=np.float64)
    defect_ratios: list[float] = []
    while len(defect_ratios) < n_defects:
        cand = float(rng.uniform(2.08, float(d_max) - 0.08))
        if abs(cand - round(cand)) >= 0.08:
            defect_ratios.append(cand)

    all_ratios = np.concatenate([int_ratios, np.array(defect_ratios, dtype=np.float64)])
    raw_tubes = all_ratios * lam0
    raw_labels = np.concatenate([
        np.arange(2, d_max + 1, dtype=np.int64),
        np.full(n_defects, -1, dtype=np.int64),
    ])
    raw_isp = np.array([bool(d > 0 and is_prime(int(d))) for d in raw_labels], dtype=bool)

    perm_t = rng.permutation(len(raw_tubes))
    tubes = raw_tubes[perm_t]
    tlab = raw_labels[perm_t]
    isp = raw_isp[perm_t]

    primes_4d = [n for n in range(1001, 2809) if is_prime(n)]
    smooth_4d = [n for n in range(1001, 2809) if (not is_prime(n)) and largest_prime_factor(n) <= 53]
    hard_4d = [
        n for n in range(1001, 2809)
        if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= 53
    ]
    tp4 = rng.choice(primes_4d, size=min(100, len(primes_4d)), replace=False).astype(np.int64)
    tsm4 = rng.choice(smooth_4d, size=min(140, len(smooth_4d)), replace=False).astype(np.int64)
    ths4 = np.array(hard_4d, dtype=np.int64)

    b71_comp = np.array([
        n for n in range(5041, 6890)
        if (not is_prime(n)) and smallest_prime_factor(n) >= 71 and largest_prime_factor(n) <= 83
    ], dtype=np.int64)
    b71_p_pool = [n for n in range(5041, 6890) if is_prime(n)]
    b71_p = rng.choice(b71_p_pool, size=min(80, len(b71_p_pool)), replace=False).astype(np.int64)

    b89_comp = np.array([
        n for n in range(7921, 12000)
        if (not is_prime(n)) and smallest_prime_factor(n) >= 89
    ], dtype=np.int64)
    b89_p_pool = [n for n in range(7921, 12000) if is_prime(n)]
    b89_p = rng.choice(b89_p_pool, size=min(100, len(b89_p_pool)), replace=False).astype(np.int64)

    jitter_sd = jitter_rel * lam0
    return E2EUnorderedCloudWorld(
        seed=seed,
        d_max=d_max,
        lam0=lam0,
        omega_true=omega_true,
        lam_rival=lam_rival,
        tubes=tubes,
        is_prime_tube=isp,
        tube_int_label=tlab,
        prime_4d_ints=tp4,
        prime_4d_pulses=tp4.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tp4)),
        smooth53_4d_ints=tsm4,
        smooth53_4d_pulses=tsm4.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tsm4)),
        hard53_4d_ints=ths4,
        hard53_4d_pulses=ths4.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(ths4)),
        band_71_83_comp_ints=b71_comp,
        band_71_83_comp_pulses=b71_comp.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(b71_comp)),
        band_71_83_prime_ints=b71_p,
        band_71_83_prime_pulses=b71_p.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(b71_p)),
        band_89_rough_ints=b89_comp,
        band_89_rough_pulses=b89_comp.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(b89_comp)),
        band_89_prime_ints=b89_p,
        band_89_prime_pulses=b89_p.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(b89_p)),
    )


@dataclass(frozen=True)
class E2EMediumShiftWorld:
    seed: int
    d_max: int
    lam1: float
    lam2: float
    lam_rival1: float
    lam_rival2: float
    omega1_true: float
    omega2_true: float
    tubes: np.ndarray               # (364,) UNORDERED unlabeled physical cavity bank (zero oracle pulses!)
    is_ep2_prime: np.ndarray        # (364,) bool (evaluation only!)
    ep2_int_label: np.ndarray       # (364,) int: integer d in 2..d_max at lam2 or -1 (evaluation only!)
    prime_ints: np.ndarray          # unseen Epoch-2 primes in [500, d_max^2)
    prime_pulses: np.ndarray
    smooth_comp_ints: np.ndarray    # unseen Epoch-2 d_max-smooth composites in [500, d_max^2)
    smooth_comp_pulses: np.ndarray
    hard_smooth_ints: np.ndarray    # unseen Epoch-2 d_max-smooth hard composites (spf >= 17, P^+ <= d_max)
    hard_smooth_pulses: np.ndarray


def make_e2e_medium_shift_world(seed: int, d_max: int = 53) -> E2EMediumShiftWorld:
    """Generate an unordered 364-resonator high-span medium-shift cloud (lam1 -> 1.37 * lam1, D_max = 53)."""
    rng = np.random.default_rng(seed + 80000)
    lam1 = float(rng.uniform(1.50, 2.05))
    lam2 = 1.37 * lam1
    rival_ratio = float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

    int_r = np.arange(2, d_max + 1, dtype=np.float64)
    tubes_m1 = int_r * lam1
    tubes_m2 = int_r * lam2
    n_def = 260
    defects: list[float] = []
    while len(defects) < n_def:
        cand = float(rng.uniform(2.08 * lam1, float(d_max - 0.08) * lam2))
        r2 = cand / lam2
        if r2 < 1.92 or r2 > d_max + 0.08 or abs(r2 - round(r2)) >= 0.08:
            defects.append(cand)
    raw_tubes = np.concatenate([tubes_m1, tubes_m2, np.array(defects, dtype=np.float64)])
    lab_m1 = np.array(
        [
            int(round(L / lam2))
            if (1.95 <= L / lam2 <= d_max + 0.05 and abs(L / lam2 - round(L / lam2)) < 0.005)
            else -1
            for L in tubes_m1
        ],
        dtype=np.int64,
    )
    raw_lab2 = np.concatenate([lab_m1, int_r.astype(np.int64), np.full(n_def, -1, dtype=np.int64)])
    raw_isp2 = np.array([bool(l > 0 and is_prime(int(l))) for l in raw_lab2], dtype=bool)

    perm_t = rng.permutation(len(raw_tubes))
    tubes, lab2, isp2 = raw_tubes[perm_t], raw_lab2[perm_t], raw_isp2[perm_t]

    upper = d_max * d_max  # 2809 for d_max = 53
    p_pool = [n for n in range(500, upper) if is_prime(n)]
    sm_pool = [n for n in range(500, upper) if (not is_prime(n)) and largest_prime_factor(n) <= d_max]
    hs_pool = [
        n for n in range(500, upper)
        if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= d_max
    ]

    tp = rng.choice(p_pool, size=min(100, len(p_pool)), replace=False).astype(np.int64)
    tsm = rng.choice(sm_pool, size=min(140, len(sm_pool)), replace=False).astype(np.int64)
    ths = np.array(hs_pool, dtype=np.int64)
    jsd2 = 0.015 * lam2

    return E2EMediumShiftWorld(
        seed=seed,
        d_max=d_max,
        lam1=lam1,
        lam2=lam2,
        lam_rival1=lam1 * rival_ratio,
        lam_rival2=lam2 * rival_ratio,
        omega1_true=(2.0 * math.pi) / lam1,
        omega2_true=(2.0 * math.pi) / lam2,
        tubes=tubes,
        is_ep2_prime=isp2,
        ep2_int_label=lab2,
        prime_ints=tp,
        prime_pulses=tp.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(tp)),
        smooth_comp_ints=tsm,
        smooth_comp_pulses=tsm.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(tsm)),
        hard_smooth_ints=ths,
        hard_smooth_pulses=ths.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(ths)),
    )

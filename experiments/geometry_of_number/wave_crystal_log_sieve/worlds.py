"""Deterministic world generators and disjoint split seals for Experiment R-J7 (wave_crystal_log_sieve).

Strictly separates development seeds (DEV_SEEDS = 1200001..1200024) and prior R-J6 seeds (1300xxx)
from R-J7 sealed confirmatory seeds (>= 1400000). Unordered physical resonator clouds are randomly
permuted at world construction so no solver can rely on spatial length ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Set, Tuple
import numpy as np

DEV_SEEDS: Tuple[int, ...] = tuple(range(1200001, 1200025))

GATE1_ANALYTIC_SEED: int = 1400000
GATE1_WAVE_CRYSTAL_SEEDS: Tuple[int, ...] = (1400051, 1400052, 1400053)
GATE1_LOG_CAVITY_SEEDS: Tuple[int, ...] = (1400061, 1400062, 1400063)
GATE2_MANYBODY_SEEDS: Tuple[int, ...] = tuple(range(1400101, 1400125))
GATE3_UNORDERED_CAVITY_SEEDS: Tuple[int, ...] = tuple(range(1400201, 1400225))
GATE4_EULER_SHIFT_SEEDS: Tuple[int, ...] = tuple(range(1400301, 1400325))

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    (GATE1_ANALYTIC_SEED,)
    + GATE1_WAVE_CRYSTAL_SEEDS
    + GATE1_LOG_CAVITY_SEEDS
    + GATE2_MANYBODY_SEEDS
    + GATE3_UNORDERED_CAVITY_SEEDS
    + GATE4_EULER_SHIFT_SEEDS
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
    """Enforce disjointness across all production seed groups and strictly >= 1400000 separation from DEV/R-J6."""
    groups = (
        (GATE1_ANALYTIC_SEED,),
        GATE1_WAVE_CRYSTAL_SEEDS,
        GATE1_LOG_CAVITY_SEEDS,
        GATE2_MANYBODY_SEEDS,
        GATE3_UNORDERED_CAVITY_SEEDS,
        GATE4_EULER_SHIFT_SEEDS,
    )
    seen: Set[int] = set()
    for g in groups:
        for s in g:
            if s < 1400000:
                raise RuntimeError(f"Production seed {s} violates confirmatory namespace >= 1400000")
            if s in DEV_SEEDS:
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
    """Generate an anonymous W-vertex graph with ONLY (+1, +2, +3, +5, x2, x3) channels + 25% lies.

    Zero x5, x7, x11, x13 channels exist anywhere in the graph; operator channel indices 0..5 are
    randomly permuted per world so physics.py cannot hardcode which channel is +1 or x2/x3.
    """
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
class UnorderedLogCavityWorld:
    seed: int
    d_max: int
    lam0: float
    omega_true: float
    lam_rival: float
    tubes: np.ndarray                 # (300,) UNORDERED unlabeled physical resonator lengths
    is_prime_tube: np.ndarray         # (300,) bool (evaluation only!)
    tube_int_label: np.ndarray        # (300,) int: integer d in 2..d_max or -1 for defect (evaluation only!)
    train_pulses: np.ndarray          # (4200,) noisy physical pulses (60% lam0 + 40% rival comb)
    prime_ints: np.ndarray            # unseen 4-digit primes in [1001..2808]
    prime_pulses: np.ndarray
    smooth_comp_ints: np.ndarray      # unseen 4-digit d_max-smooth composites in [1001..2808]
    smooth_comp_pulses: np.ndarray
    hard_smooth_ints: np.ndarray      # unseen 4-digit d_max-smooth hard composites (spf >= 17, P^+ <= d_max)
    hard_smooth_pulses: np.ndarray
    rough_horizon_ints: np.ndarray    # diagnostic: >d_max-rough composites in [3481..4999] (spf >= 59 > 53)
    rough_horizon_pulses: np.ndarray
    high_prime_ints: np.ndarray       # diagnostic: matched primes in [3481..4999] for horizon AUROC check
    high_prime_pulses: np.ndarray


def make_unordered_log_cavity_world(
    seed: int,
    d_max: int = 53,
    n_defects: int = 248,
    n_train: int = 4200,
    corrupt_frac: float = 0.40,
    jitter_rel: float = 0.015,
) -> UnorderedLogCavityWorld:
    """Generate an UNORDERED 300-resonator physical cloud + 40%-corrupted wave pulses + unseen 4-digit tests."""
    rng = np.random.default_rng(seed)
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

    # RANDOMLY SHUFFLE all 300 physical resonators so spatial ordering is completely destroyed!
    perm_t = rng.permutation(len(raw_tubes))
    tubes = raw_tubes[perm_t]
    tlab = raw_labels[perm_t]
    isp = raw_isp[perm_t]

    upper = d_max * d_max  # 2809
    primes_4d = [n for n in range(1001, upper) if is_prime(n)]
    smooth_4d = [n for n in range(1001, upper) if (not is_prime(n)) and largest_prime_factor(n) <= d_max]
    hard_smooth_4d = [
        n for n in range(1001, upper)
        if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= d_max
    ]

    tp = rng.choice(primes_4d, size=min(100, len(primes_4d)), replace=False).astype(np.int64)
    tsm = rng.choice(smooth_4d, size=min(140, len(smooth_4d)), replace=False).astype(np.int64)
    ths = np.array(hard_smooth_4d, dtype=np.int64)

    # Diagnostic horizon check: integers in [3481..4999] whose EVERY prime factor exceeds d_max = 53!
    rough_pool = [n for n in range(3481, 5000) if (not is_prime(n)) and smallest_prime_factor(n) > d_max]
    high_p_pool = [n for n in range(3481, 5000) if is_prime(n)]
    trh = np.array(rough_pool, dtype=np.int64)
    thp = rng.choice(high_p_pool, size=min(80, len(high_p_pool)), replace=False).astype(np.int64)

    held_ints = set(int(x) for x in np.concatenate([tp, tsm, ths, trh, thp]))
    train_pool = np.array([n for n in range(2, 9000) if n not in held_ints], dtype=np.int64)
    if set(int(x) for x in train_pool) & held_ints:
        raise RuntimeError("Train/test integer leakage detected in UnorderedLogCavityWorld")

    n_lie = int(round(n_train * corrupt_frac))
    n_true = n_train - n_lie
    jitter_sd = jitter_rel * lam0

    tr_true = rng.choice(train_pool, size=n_true, replace=True).astype(np.float64) * lam0
    tr_lie = rng.integers(2, 9000, size=n_lie).astype(np.float64) * lam_rival
    tr_pulses = np.concatenate([tr_true, tr_lie]) + rng.normal(0.0, jitter_sd, size=n_train)
    rng.shuffle(tr_pulses)

    p_pulses = tp.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tp))
    sm_pulses = tsm.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tsm))
    hs_pulses = ths.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(ths))
    rh_pulses = trh.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(trh))
    hp_pulses = thp.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(thp))

    return UnorderedLogCavityWorld(
        seed=seed,
        d_max=d_max,
        lam0=lam0,
        omega_true=omega_true,
        lam_rival=lam_rival,
        tubes=tubes,
        is_prime_tube=isp,
        tube_int_label=tlab,
        train_pulses=tr_pulses,
        prime_ints=tp,
        prime_pulses=p_pulses,
        smooth_comp_ints=tsm,
        smooth_comp_pulses=sm_pulses,
        hard_smooth_ints=ths,
        hard_smooth_pulses=hs_pulses,
        rough_horizon_ints=trh,
        rough_horizon_pulses=rh_pulses,
        high_prime_ints=thp,
        high_prime_pulses=hp_pulses,
    )


@dataclass(frozen=True)
class UnorderedMediumShiftWorld:
    seed: int
    d_max: int
    lam1: float
    lam2: float
    omega1_true: float
    omega2_true: float
    tubes: np.ndarray               # (308,) UNORDERED unlabeled physical cavity bank
    is_ep2_prime: np.ndarray        # (308,) bool (evaluation only!)
    ep2_int_label: np.ndarray       # (308,) int: integer d in 2..d_max at lam2 or -1 (evaluation only!)
    ep1_pulses: np.ndarray          # (4000,) Epoch-1 noisy pulses (60% lam1 + 40% rival comb)
    ep2_pulses: np.ndarray          # (4000,) Epoch-2 noisy pulses (60% lam2 + 40% rival comb)
    prime_ints: np.ndarray          # unseen Epoch-2 primes in [400, d_max^2)
    prime_pulses: np.ndarray
    smooth_comp_ints: np.ndarray    # unseen Epoch-2 d_max-smooth composites in [400, d_max^2)
    smooth_comp_pulses: np.ndarray
    hard_smooth_ints: np.ndarray    # unseen Epoch-2 d_max-smooth hard composites (spf >= 13, P^+ <= d_max)
    hard_smooth_pulses: np.ndarray


def make_unordered_medium_shift_world(seed: int, d_max: int = 45) -> UnorderedMediumShiftWorld:
    """Generate a non-stationary medium-shift device (lam1 -> lam2 = 1.37 * lam1) on an UNORDERED cavity bank."""
    rng = np.random.default_rng(seed)
    lam1 = float(rng.uniform(1.50, 2.05))
    lam2 = 1.37 * lam1
    rival_ratio = float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

    int_r = np.arange(2, d_max + 1, dtype=np.float64)
    tubes_m1 = int_r * lam1
    tubes_m2 = int_r * lam2
    defects: list[float] = []
    while len(defects) < 220:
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
    raw_lab2 = np.concatenate([lab_m1, int_r.astype(np.int64), np.full(220, -1, dtype=np.int64)])
    raw_isp2 = np.array([bool(l > 0 and is_prime(int(l))) for l in raw_lab2], dtype=bool)

    # RANDOMLY SHUFFLE all 308 physical resonators so spatial ordering is completely destroyed!
    perm_t = rng.permutation(len(raw_tubes))
    tubes, lab2, isp2 = raw_tubes[perm_t], raw_lab2[perm_t], raw_isp2[perm_t]

    upper = d_max * d_max  # 2025
    p_pool = [n for n in range(400, upper) if is_prime(n)]
    sm_pool = [n for n in range(400, upper) if (not is_prime(n)) and largest_prime_factor(n) <= d_max]
    hs_pool = [
        n for n in range(400, upper)
        if (not is_prime(n)) and smallest_prime_factor(n) >= 13 and largest_prime_factor(n) <= d_max
    ]

    tp = rng.choice(p_pool, size=min(80, len(p_pool)), replace=False).astype(np.int64)
    tsm = rng.choice(sm_pool, size=min(120, len(sm_pool)), replace=False).astype(np.int64)
    ths = np.array(hs_pool, dtype=np.int64)
    held_set = set(int(x) for x in np.concatenate([tp, tsm, ths]))

    tr_pool = np.array([n for n in range(2, 6000) if n not in held_set], dtype=np.int64)
    if set(int(x) for x in tr_pool) & held_set:
        raise RuntimeError("Train/test integer leakage in UnorderedMediumShiftWorld")

    n_true, n_lie = 2400, 1600
    jsd1, jsd2 = 0.015 * lam1, 0.015 * lam2
    p1 = np.concatenate([
        rng.choice(tr_pool, size=n_true, replace=True).astype(np.float64) * lam1,
        rng.integers(2, 6000, size=n_lie).astype(np.float64) * (lam1 * rival_ratio),
    ]) + rng.normal(0.0, jsd1, size=n_true + n_lie)
    rng.shuffle(p1)

    p2 = np.concatenate([
        rng.choice(tr_pool, size=n_true, replace=True).astype(np.float64) * lam2,
        rng.integers(2, 6000, size=n_lie).astype(np.float64) * (lam2 * rival_ratio),
    ]) + rng.normal(0.0, jsd2, size=n_true + n_lie)
    rng.shuffle(p2)

    p_pulses = tp.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(tp))
    sm_pulses = tsm.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(tsm))
    hs_pulses = ths.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(ths))

    return UnorderedMediumShiftWorld(
        seed=seed,
        d_max=d_max,
        lam1=lam1,
        lam2=lam2,
        omega1_true=(2.0 * math.pi) / lam1,
        omega2_true=(2.0 * math.pi) / lam2,
        tubes=tubes,
        is_ep2_prime=isp2,
        ep2_int_label=lab2,
        ep1_pulses=p1,
        ep2_pulses=p2,
        prime_ints=tp,
        prime_pulses=p_pulses,
        smooth_comp_ints=tsm,
        smooth_comp_pulses=sm_pulses,
        hard_smooth_ints=ths,
        hard_smooth_pulses=hs_pulses,
    )

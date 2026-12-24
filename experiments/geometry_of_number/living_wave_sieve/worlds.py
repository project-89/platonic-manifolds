"""Deterministic world generators and disjoint split seals for Experiment R-J6 (Living Harmonic Wave Sieve)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Set, Tuple
import numpy as np

# Strictly separated DEV vs SEALED CONFIRMATORY seed namespaces
DEV_SEEDS: Tuple[int, ...] = tuple(range(1200001, 1200025))

GATE1_ANALYTIC_SEED: int = 1300000
GATE1_CONFORMAL_SEEDS: Tuple[int, ...] = (1300051, 1300052, 1300053)
GATE1_WAVEGUIDE_SEEDS: Tuple[int, ...] = (1300061, 1300062, 1300063)
GATE2_MANYBODY_SEEDS: Tuple[int, ...] = tuple(range(1300101, 1300125))
GATE3_WAVEGUIDE_SEEDS: Tuple[int, ...] = tuple(range(1300201, 1300225))
GATE4_SHIFT_SEEDS: Tuple[int, ...] = tuple(range(1300301, 1300325))

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    (GATE1_ANALYTIC_SEED,)
    + GATE1_CONFORMAL_SEEDS
    + GATE1_WAVEGUIDE_SEEDS
    + GATE2_MANYBODY_SEEDS
    + GATE3_WAVEGUIDE_SEEDS
    + GATE4_SHIFT_SEEDS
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
    """Enforce disjointness across all production seed groups and strictly >= 1300000 separation from DEV."""
    groups = (
        (GATE1_ANALYTIC_SEED,),
        GATE1_CONFORMAL_SEEDS,
        GATE1_WAVEGUIDE_SEEDS,
        GATE2_MANYBODY_SEEDS,
        GATE3_WAVEGUIDE_SEEDS,
        GATE4_SHIFT_SEEDS,
    )
    seen: Set[int] = set()
    for g in groups:
        for s in g:
            if s < 1300000:
                raise RuntimeError(f"Production seed {s} violates confirmatory namespace >= 1300000")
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

    Zero x5, x7, x11, ... channels exist anywhere in the graph; operator channel indices 0..5 are
    also randomly permuted per world so physics.py cannot hardcode which channel is +1 or x2/x3!
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W).astype(np.int64)
    true_int = np.empty(W, dtype=np.int64)
    for idx, vid in enumerate(perm):
        true_int[int(vid)] = idx + 1

    # Randomly permute the 6 operator channel IDs so even channel indices carry zero prior semantics!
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
    lie_flags = np.array([False] * n_true + [True] * n_lie, dtype=bool)
    shuf = rng.permutation(len(comb))
    obs_arr = np.array([comb[int(i)] for i in shuf], dtype=np.int64)
    lie_arr = lie_flags[shuf]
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


def _make_separated_defects(
    rng: np.random.Generator,
    d_max: int,
    n_rand: int,
    min_sep: float = 0.08,
) -> np.ndarray:
    fixed = np.concatenate([
        np.arange(2, d_max, dtype=np.float64) + 0.50,
        np.arange(2, d_max, dtype=np.float64) + 0.25,
        np.arange(2, d_max, dtype=np.float64) + 0.75,
    ])
    extras: list[float] = []
    while len(extras) < n_rand:
        cand = float(rng.uniform(2.0 + min_sep, float(d_max) - min_sep))
        if abs(cand - round(cand)) >= min_sep:
            extras.append(cand)
    return np.concatenate([fixed, np.array(extras, dtype=np.float64)])


@dataclass(frozen=True)
class WaveguideDeviceWorld:
    seed: int
    d_max: int
    lam0: float
    omega_true: float
    lam_rival: float
    tubes: np.ndarray        # (300,) physical cavity lengths L_a sorted ascending (unlabeled!)
    is_prime_tube: np.ndarray  # (300,) bool (evaluation only!)
    tube_int_label: np.ndarray  # (300,) int: integer d in 2..d_max or -1 for defect (evaluation only!)
    train_pulses: np.ndarray   # (7000,) unlabeled noisy training pulses (60% true, 40% rival comb)
    prime_ints: np.ndarray     # (100,) unseen 4-digit primes in [1001, d_max^2)
    prime_pulses: np.ndarray   # (100,) physical pulse lengths
    chard_ints: np.ndarray     # unseen 4-digit hard composites (spf >= 17) in [1001, d_max^2)
    chard_pulses: np.ndarray
    cgen_ints: np.ndarray      # (150,) unseen 4-digit general composites in [1001, d_max^2)
    cgen_pulses: np.ndarray


def make_waveguide_device_world(seed: int, d_max: int = 53) -> WaveguideDeviceWorld:
    """Generate a 300-cavity physical Fabry-Perot waveguide bank at unknown wavelength lam0
    with 40% structured rival-comb corruption and strictly disjoint 4-digit test pulses."""
    rng = np.random.default_rng(seed)
    lam0 = float(rng.uniform(1.45, 2.55))
    omega_true = (2.0 * math.pi) / lam0
    rival_ratio = float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))
    lam_rival = lam0 * rival_ratio

    int_r = np.arange(2, d_max + 1, dtype=np.float64)
    def_r = _make_separated_defects(rng, d_max, n_rand=95, min_sep=0.08)
    all_r = np.concatenate([int_r, def_r])  # 52 + 153 + 95 = 300 cavities
    isp = np.array([bool(r == int(r) and is_prime(int(r))) for r in all_r], dtype=bool)
    tlab = np.array([int(r) if r == int(r) else -1 for r in all_r], dtype=np.int64)
    order = np.argsort(all_r, kind="mergesort")
    all_r, isp, tlab = all_r[order], isp[order], tlab[order]
    tubes = all_r * lam0

    upper = d_max * d_max  # 2809
    p_pool = [n for n in range(1001, upper) if is_prime(n)]
    ch_pool = [n for n in range(1001, upper) if (not is_prime(n)) and smallest_prime_factor(n) >= 17]
    cg_pool = [n for n in range(1001, upper) if (not is_prime(n)) and max(prime_factors_le(n, n)) <= d_max]

    tp = rng.choice(p_pool, size=100, replace=False).astype(np.int64)
    tch = rng.choice(ch_pool, size=min(100, len(ch_pool)), replace=False).astype(np.int64)
    tcg = rng.choice(cg_pool, size=150, replace=False).astype(np.int64)
    held_set = set(int(x) for x in np.concatenate([tp, tch, tcg]))

    tr_pool = np.array([n for n in range(2, 7500) if n not in held_set], dtype=np.int64)
    if set(int(x) for x in tr_pool) & held_set:
        raise RuntimeError("Train/test integer leakage in WaveguideDeviceWorld")

    jitter_sd = 0.015 * lam0
    n_true, n_lie = 4200, 2800
    tr_pulses = np.concatenate([
        rng.choice(tr_pool, size=n_true, replace=True).astype(np.float64) * lam0,
        rng.integers(2, 7500, size=n_lie).astype(np.float64) * lam_rival,
    ]) + rng.normal(0.0, jitter_sd, size=n_true + n_lie)
    rng.shuffle(tr_pulses)

    p_pulses = tp.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tp))
    ch_pulses = tch.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tch))
    cg_pulses = tcg.astype(np.float64) * lam0 + rng.normal(0.0, jitter_sd, size=len(tcg))

    return WaveguideDeviceWorld(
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
        chard_ints=tch,
        chard_pulses=ch_pulses,
        cgen_ints=tcg,
        cgen_pulses=cg_pulses,
    )


@dataclass(frozen=True)
class MediumShiftWorld:
    seed: int
    d_max: int
    lam1: float
    lam2: float
    omega1_true: float
    omega2_true: float
    tubes: np.ndarray          # (308,) unlabeled physical cavity bank sorted ascending
    is_ep2_prime: np.ndarray   # (308,) bool (evaluation only!)
    ep2_int_label: np.ndarray  # (308,) int: integer d in 2..d_max at lam2 or -1 (evaluation only!)
    ep1_pulses: np.ndarray     # (4000,) Epoch-1 noisy pulses (60% lam1 + 40% rival comb)
    ep2_pulses: np.ndarray     # (4000,) Epoch-2 noisy pulses (60% lam2 + 40% rival comb)
    prime_ints: np.ndarray     # unseen Epoch-2 primes in [400, d_max^2)
    prime_pulses: np.ndarray
    chard_ints: np.ndarray     # unseen Epoch-2 hard composites (spf >= 13) in [400, d_max^2)
    chard_pulses: np.ndarray
    cgen_ints: np.ndarray      # unseen Epoch-2 general composites in [400, d_max^2)
    cgen_pulses: np.ndarray


def make_medium_shift_world(seed: int, d_max: int = 45) -> MediumShiftWorld:
    """Generate a non-stationary medium-shift device (lam1 -> lam2 = 1.37 * lam1) on a fixed cavity bank."""
    rng = np.random.default_rng(seed)
    lam1 = float(rng.uniform(1.50, 2.05))
    lam2 = 1.37 * lam1
    rival_ratio = float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

    int_r = np.arange(2, d_max + 1, dtype=np.float64)
    tubes_m1 = int_r * lam1
    tubes_m2 = int_r * lam2
    # Ensure Epoch-1 tubes and continuum defects do not accidentally land within 0.08 * lam2 of an Epoch-2 integer
    defects: list[float] = []
    while len(defects) < 220:
        cand = float(rng.uniform(2.08 * lam1, float(d_max - 0.08) * lam2))
        r2 = cand / lam2
        if r2 < 1.92 or r2 > d_max + 0.08 or abs(r2 - round(r2)) >= 0.08:
            defects.append(cand)
    tubes = np.concatenate([tubes_m1, tubes_m2, np.array(defects, dtype=np.float64)])
    # Only label an Epoch-1 cavity as an Epoch-2 integer if it falls inside the physical carrier Airy HWHM (~0.0056 cycles)
    lab_m1 = np.array(
        [int(round(L / lam2)) if (1.95 <= L / lam2 <= d_max + 0.05 and abs(L / lam2 - round(L / lam2)) < 0.005) else -1 for L in tubes_m1],
        dtype=np.int64,
    )
    lab2 = np.concatenate([lab_m1, int_r.astype(np.int64), np.full(220, -1, dtype=np.int64)])
    isp2 = np.array([bool(l > 0 and is_prime(int(l))) for l in lab2], dtype=bool)
    order = np.argsort(tubes, kind="mergesort")
    tubes, lab2, isp2 = tubes[order], lab2[order], isp2[order]

    upper = d_max * d_max  # 2025
    p_pool = [n for n in range(400, upper) if is_prime(n)]
    ch_pool = [n for n in range(400, upper) if (not is_prime(n)) and smallest_prime_factor(n) >= 13]
    cg_pool = [n for n in range(400, upper) if (not is_prime(n)) and max(prime_factors_le(n, n)) <= d_max]

    tp = rng.choice(p_pool, size=min(80, len(p_pool)), replace=False).astype(np.int64)
    tch = rng.choice(ch_pool, size=min(80, len(ch_pool)), replace=False).astype(np.int64)
    tcg = rng.choice(cg_pool, size=120, replace=False).astype(np.int64)
    held_set = set(int(x) for x in np.concatenate([tp, tch, tcg]))

    tr_pool = np.array([n for n in range(2, 6000) if n not in held_set], dtype=np.int64)
    if set(int(x) for x in tr_pool) & held_set:
        raise RuntimeError("Train/test integer leakage in MediumShiftWorld")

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
    ch_pulses = tch.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(tch))
    cg_pulses = tcg.astype(np.float64) * lam2 + rng.normal(0.0, jsd2, size=len(tcg))

    return MediumShiftWorld(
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
        chard_ints=tch,
        chard_pulses=ch_pulses,
        cgen_ints=tcg,
        cgen_pulses=cg_pulses,
    )

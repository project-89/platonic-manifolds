"""Deterministic pure-geometry world generators and strict disjoint seed custody for R-X16."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple
import numpy as np

from experiments.geometry_of_number.prime_ladder_phase.worlds import (
    AdelicWorld,
    _plant_lies,
    make_adelic_world,
)

# Strictly disjoint from:
#   R-X11 (400001..400106, 490001..490010),
#   R-X12 (500001..500111, 590001..590010),
#   R-X13 (600001..600137, 690001..690010),
#   R-X14 (700001..700193, 790001..790010),
#   R-X15 (800001..800085, 890001..890010),
#   One-Wave Exploratory Pilot (890001..890016, 890101..890116),
# and strictly disjoint between R-X16 DEV and R-X16 PRODUCTION.
DEV_SEEDS: Tuple[int, ...] = tuple(range(990001, 990011))                     # 10

GATE1_Z30_SEEDS: Tuple[int, ...] = tuple(range(900001, 900004))               # 3
GATE1_Z42_SEEDS: Tuple[int, ...] = tuple(range(900004, 900007))               # 3
GATE2_Z30_DISJOINT_25_SEEDS: Tuple[int, ...] = tuple(range(900007, 900023))   # 16
GATE3_Z30_DISJOINT_35_SEEDS: Tuple[int, ...] = tuple(range(900023, 900035))   # 12
GATE4_Z42_DISJOINT_25_SEEDS: Tuple[int, ...] = tuple(range(900035, 900047))   # 12
GATE5_RX14_H2H_SEEDS: Tuple[int, ...] = tuple(range(900047, 900059))          # 12

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    GATE1_Z30_SEEDS
    + GATE1_Z42_SEEDS
    + GATE2_Z30_DISJOINT_25_SEEDS
    + GATE3_Z30_DISJOINT_35_SEEDS
    + GATE4_Z42_DISJOINT_25_SEEDS
    + GATE5_RX14_H2H_SEEDS
)

PRIOR_EXPERIMENT_SEEDS: Tuple[int, ...] = (
    tuple(range(400001, 400107))
    + tuple(range(490001, 490011))
    + tuple(range(500001, 500112))
    + tuple(range(590001, 590011))
    + tuple(range(600001, 600138))
    + tuple(range(690001, 690011))
    + tuple(range(700001, 700194))
    + tuple(range(790001, 790011))
    + tuple(range(800001, 800086))
    + tuple(range(890001, 890017))
    + tuple(range(890101, 890117))
)


def assert_disjoint_splits() -> None:
    if len(ALL_PRODUCTION_SEEDS) != 58:
        raise ValueError(f"Expected 58 production seeds, got {len(ALL_PRODUCTION_SEEDS)}")
    if len(set(ALL_PRODUCTION_SEEDS)) != len(ALL_PRODUCTION_SEEDS):
        raise ValueError("Duplicate seed inside ALL_PRODUCTION_SEEDS")
    overlap_dev = set(DEV_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_dev:
        raise ValueError(f"DEV/PRODUCTION seed overlap: {sorted(overlap_dev)}")
    overlap_prior = set(PRIOR_EXPERIMENT_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_prior:
        raise ValueError(f"Prior R-X11..R-X15/pilot vs R-X16 production overlap: {sorted(overlap_prior)}")
    overlap_prior_dev = set(PRIOR_EXPERIMENT_SEEDS).intersection(DEV_SEEDS)
    if overlap_prior_dev:
        raise ValueError(f"Prior R-X11..R-X15/pilot vs R-X16 DEV overlap: {sorted(overlap_prior_dev)}")


@dataclass(frozen=True)
class DisjointAdelicWorld:
    """Two-place world with STRICTLY DISJOINT clue sets and undirected vertex pairs.

    Guarantees verified on every generated world:
    1. Zero shared operators (open line uses local shifts (+1,+2,+3) + non-wrapping primes;
       compact clock uses non-inverse coprime modular leaps + modular primes).
    2. Zero shared undirected vertex pairs {src, dst} between ALL true open-line edges
       (observed + held) and ALL true compact-clock edges (observed + held).
    3. Zero cross-place held-answer exposure (0 held open answers appear on clock;
       0 held clock answers appear on open line).
    4. Dedicated held-out correspondence sites `wave_held_sites` (excluded from `wave_train_mask`)
       so the One-Wave Bridge NEVER observes those pairings during evolution or replicate selection.
    """
    seed: int
    W: int
    D_compact: int
    M_ar: int
    M_fi: int
    ar_mult_primes: Tuple[int, ...]
    fi_add_shifts: Tuple[int, ...]
    fi_mult_primes: Tuple[int, ...]
    perm: np.ndarray            # perm[n - 1] = anonymous site ID for canonical integer n in {1..W}
    ar_edges: np.ndarray        # (E_ar, 3) int64: [src, dst, op]
    ar_is_lie: np.ndarray       # (E_ar,) bool
    ar_held: np.ndarray         # (H_ar, 3) int64
    fi_edges: np.ndarray        # (E_fi, 3) int64: [src, dst, op]
    fi_is_lie: np.ndarray       # (E_fi,) bool
    fi_held: np.ndarray         # (H_fi, 3) int64
    wave_held_sites: np.ndarray # (H_wave,) int64 site IDs excluded from F_wave during evolution
    wave_train_mask: np.ndarray # (W,) bool: True for wave-coupled sites, False for wave_held_sites
    lam_targets: np.ndarray     # (M_ar,) float64
    frac_lie_ar: float
    frac_lie_fi: float


def assert_strictly_disjoint_clues(w: DisjointAdelicWorld) -> None:
    """Assert zero undirected vertex-pair overlap across ALL edges (truthful AND planted lies,
    observed AND held) and zero cross-place held-answer exposure."""
    ar_all = np.concatenate([w.ar_edges, w.ar_held], axis=0)
    fi_all = np.concatenate([w.fi_edges, w.fi_held], axis=0)

    ar_undir_all = {frozenset((int(s), int(d))) for s, d, _ in ar_all}
    fi_undir_all = {frozenset((int(s), int(d))) for s, d, _ in fi_all}
    overlap_all = ar_undir_all.intersection(fi_undir_all)
    if overlap_all:
        raise ValueError(
            f"Non-empty undirected pair overlap ({len(overlap_all)}, including lies) on seed {w.seed}"
        )

    fi_obs_pairs = {frozenset((int(s), int(d))) for s, d, _ in w.fi_edges}
    ar_obs_pairs = {frozenset((int(s), int(d))) for s, d, _ in w.ar_edges}
    ar_held_leak = sum(1 for s, d, _ in w.ar_held if frozenset((int(s), int(d))) in fi_obs_pairs)
    fi_held_leak = sum(1 for s, d, _ in w.fi_held if frozenset((int(s), int(d))) in ar_obs_pairs)
    if ar_held_leak != 0 or fi_held_leak != 0:
        raise ValueError(f"Cross-place held-answer exposure on seed {w.seed}: ar={ar_held_leak}, fi={fi_held_leak}")

    if int(np.sum(~w.wave_train_mask)) != len(w.wave_held_sites):
        raise ValueError("wave_train_mask inconsistent with wave_held_sites")
    if not np.all(~w.wave_train_mask[w.wave_held_sites]):
        raise ValueError("wave_held_sites not masked False in wave_train_mask")


def _plant_lies_disjoint(
    rng: np.random.Generator,
    obs_true: List[Tuple[int, int, int]],
    W: int,
    frac_lie: float,
    forbidden_undir: set,
) -> List[Tuple[int, int, int]]:
    """Plant exact round(len(obs_true) * frac_lie) false edges avoiding both true edges
    and all forbidden undirected vertex pairs from the opposite graph."""
    n_lie = int(round(len(obs_true) * frac_lie))
    if n_lie <= 0 or not obs_true:
        return []
    true_set = set(obs_true)
    lies: List[Tuple[int, int, int]] = []
    for _ in range(n_lie):
        # Sample a source/operator template and pick a destination forbidden from neither true_set nor opposite graph
        for _attempt in range(256):
            s, d_true, o = obs_true[int(rng.integers(0, len(obs_true)))]
            candidates = [
                d for d in range(W)
                if d != s and d != d_true and (s, d, o) not in true_set and frozenset((s, d)) not in forbidden_undir
            ]
            if candidates:
                d_lie = int(candidates[int(rng.integers(0, len(candidates)))])
                lies.append((int(s), d_lie, int(o)))
                break
        else:
            raise RuntimeError("Unable to sample disjoint lie destination")
    return lies


def _split_and_corrupt(
    rng: np.random.Generator,
    edges_true: List[Tuple[int, int, int]],
    ops: Tuple[int, ...],
    W: int,
    frac_lie: float,
    holdout_frac: float,
    forbidden_undir: set,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_t: List[Tuple[int, int, int]] = []
    held_t: List[Tuple[int, int, int]] = []
    for o in ops:
        oe = [e for e in edges_true if e[2] == o]
        idx = rng.permutation(len(oe))
        nh = max(1, int(round(len(oe) * holdout_frac))) if len(oe) >= 4 else 0
        for j, pos in enumerate(idx):
            if j < nh:
                held_t.append(oe[int(pos)])
            else:
                obs_t.append(oe[int(pos)])
    lies = _plant_lies_disjoint(rng, obs_t, W, frac_lie, forbidden_undir)
    all_o = np.array(obs_t + lies, dtype=np.int64)
    mask = np.array([False] * len(obs_t) + [True] * len(lies), dtype=bool)
    order = rng.permutation(len(all_o))
    return all_o[order], mask[order], np.array(held_t, dtype=np.int64)


def _build_strictly_disjoint_world(
    seed: int,
    W: int,
    D: int,
    ar_mult_primes: Tuple[int, ...],
    fi_add_shifts: Tuple[int, ...],
    fi_mult_primes: Tuple[int, ...],
    n_wave_held: int,
    frac_lie_ar: float,
    frac_lie_fi: float,
    holdout_frac: float,
) -> DisjointAdelicWorld:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W).astype(np.int64)

    ar_true: List[Tuple[int, int, int]] = []
    for o, a in enumerate((1, 2, 3)):
        for n in range(1, W - a + 1):
            ar_true.append((int(perm[n - 1]), int(perm[n + a - 1]), o))
    for k, p in enumerate(ar_mult_primes):
        for n in range(1, W // p + 1):
            ar_true.append((int(perm[n - 1]), int(perm[p * n - 1]), 3 + k))

    # Exclude ALL undirected vertex pairs {s, d} that occur anywhere in open-line true edges
    ar_undir = {frozenset((s, d)) for s, d, _ in ar_true}

    fi_true: List[Tuple[int, int, int]] = []
    for o, a in enumerate(fi_add_shifts):
        for n in range(1, W + 1):
            m = ((n - 1 + a) % W) + 1
            s, d = int(perm[n - 1]), int(perm[m - 1])
            if frozenset((s, d)) not in ar_undir:
                fi_true.append((s, d, o))
    for k, p in enumerate(fi_mult_primes):
        for n in range(1, W + 1):
            m = ((p * n - 1) % W) + 1
            s, d = int(perm[n - 1]), int(perm[m - 1])
            if frozenset((s, d)) not in ar_undir:
                fi_true.append((s, d, 3 + k))

    M_ar = 3 + len(ar_mult_primes)
    M_fi = 3 + len(fi_mult_primes)
    fi_true_undir = {frozenset((s, d)) for s, d, _ in fi_true}
    ar_e, ar_l, ar_h = _split_and_corrupt(
        rng, ar_true, tuple(range(M_ar)), W, frac_lie_ar, holdout_frac, forbidden_undir=fi_true_undir
    )
    ar_all_undir = {frozenset((int(s), int(d))) for s, d, _ in np.concatenate([ar_e, ar_h], axis=0)}
    fi_e, fi_l, fi_h = _split_and_corrupt(
        rng, fi_true, tuple(range(M_fi)), W, frac_lie_fi, holdout_frac, forbidden_undir=ar_all_undir
    )

    # Strictly held-out cross-place correspondence sites for genuine zero-shot translation
    wave_held_sites = np.sort(rng.choice(W, size=n_wave_held, replace=False)).astype(np.int64)
    wave_train_mask = np.ones(W, dtype=bool)
    wave_train_mask[wave_held_sites] = False

    lam_targets = np.array([0.0, 0.0, 0.0] + [math.log(float(p)) for p in ar_mult_primes], dtype=np.float64)
    world = DisjointAdelicWorld(
        seed=seed,
        W=W,
        D_compact=D,
        M_ar=M_ar,
        M_fi=M_fi,
        ar_mult_primes=ar_mult_primes,
        fi_add_shifts=fi_add_shifts,
        fi_mult_primes=fi_mult_primes,
        perm=perm,
        ar_edges=ar_e,
        ar_is_lie=ar_l,
        ar_held=ar_h,
        fi_edges=fi_e,
        fi_is_lie=fi_l,
        fi_held=fi_h,
        wave_held_sites=wave_held_sites,
        wave_train_mask=wave_train_mask,
        lam_targets=lam_targets,
        frac_lie_ar=float(frac_lie_ar),
        frac_lie_fi=float(frac_lie_fi),
    )
    assert_strictly_disjoint_clues(world)
    return world


def make_disjoint_z30_world(
    seed: int,
    frac_lie_ar: float = 0.25,
    frac_lie_fi: float = 0.25,
    holdout_frac: float = 0.15,
) -> DisjointAdelicWorld:
    """Strictly disjoint Z_30 world (zero shared operators, zero shared undirected pairs):
    - Open Aff+(R) on {1..30}: (+1, +2, +3, *2, *3, *5), M_ar = 6
    - Compact SO(phi(30)) = SO(8) on Z_30: (+7, +11, +13, *7, *11) mod 30 (non-inverse coprime leaps,
      all undirected pairs colliding with open-line true edges removed), M_fi = 5
    - 4 strictly held-out correspondence sites (excluded from F_wave during evolution & selection).
    """
    return _build_strictly_disjoint_world(
        seed=seed, W=30, D=8,
        ar_mult_primes=(2, 3, 5),
        fi_add_shifts=(7, 11, 13),
        fi_mult_primes=(7, 11),
        n_wave_held=4,
        frac_lie_ar=frac_lie_ar,
        frac_lie_fi=frac_lie_fi,
        holdout_frac=holdout_frac,
    )


def make_disjoint_z42_world(
    seed: int,
    frac_lie_ar: float = 0.25,
    frac_lie_fi: float = 0.25,
    holdout_frac: float = 0.15,
) -> DisjointAdelicWorld:
    """Strictly disjoint higher-modulus Z_42 = Z_2 x Z_3 x Z_7 world:
    - Open Aff+(R) on {1..42}: (+1, +2, +3, *2, *3, *5, *7), M_ar = 7 (4 prime logs!)
    - Compact SO(phi(42)) = SO(12) on Z_42: (+11, +13, +17, *5, *11) mod 42 (non-inverse coprime leaps,
      all undirected pairs colliding with open-line true edges removed), M_fi = 5
    - 4 strictly held-out correspondence sites (excluded from F_wave during evolution & selection).
    """
    return _build_strictly_disjoint_world(
        seed=seed, W=42, D=12,
        ar_mult_primes=(2, 3, 5, 7),
        fi_add_shifts=(11, 13, 17),
        fi_mult_primes=(5, 11),
        n_wave_held=4,
        frac_lie_ar=frac_lie_ar,
        frac_lie_fi=frac_lie_fi,
        holdout_frac=holdout_frac,
    )


def make_rx14_h2h_world(seed: int) -> AdelicWorld:
    """Exact R-X14 AdelicWorld generator for Gate 5 whole-system & matched-schedule head-to-head."""
    return make_adelic_world(seed=seed, W=30, frac_lie=0.25, holdout_frac=0.15)

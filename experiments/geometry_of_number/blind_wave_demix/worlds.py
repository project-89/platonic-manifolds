"""Deterministic strictly disjoint pure-geometry world generators, rival wave maps, and seed custody for R-J1 Panel 1."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple
import numpy as np

# Strictly disjoint from ALL prior experiments and exploratory pilots:
#   R-X11 (400001..400106, 490001..490010)
#   R-X12 (500001..500111, 590001..590010)
#   R-X13 (600001..600137, 690001..690010)
#   R-X14 (700001..700193, 790001..790010)
#   R-X15 (800001..800085, 890001..890010)
#   One-Wave Pilots (890001..890016, 890101..890116)
#   R-X16 (900001..900058, 990001..990010)
#   R-X16/17 Exploratory Diagnostics (991001..991600)
#   R-X17 (1000001..1000078, 1090001..1090010 — R-J1 calibration used 1090001..1090010 only!)
# and strictly disjoint between R-J1 DEV and R-J1 PRODUCTION.
DEV_SEEDS: Tuple[int, ...] = tuple(range(1190001, 1190011))                     # 10

GATE1_Z30_SEEDS: Tuple[int, ...] = tuple(range(1100001, 1100004))               # 3
GATE1_Z42_SEEDS: Tuple[int, ...] = tuple(range(1100004, 1100007))               # 3
GATE2_Z30_NOCLAMP_35_SEEDS: Tuple[int, ...] = tuple(range(1100007, 1100031))    # 24
GATE3_Z30_GALOIS11_DEMIX_SEEDS: Tuple[int, ...] = tuple(range(1100031, 1100055)) # 24
GATE4_Z30_MIRROR_DEMIX_SEEDS: Tuple[int, ...] = tuple(range(1100055, 1100079))  # 24

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    GATE1_Z30_SEEDS
    + GATE1_Z42_SEEDS
    + GATE2_Z30_NOCLAMP_35_SEEDS
    + GATE3_Z30_GALOIS11_DEMIX_SEEDS
    + GATE4_Z30_MIRROR_DEMIX_SEEDS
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
    + tuple(range(900001, 900059))
    + tuple(range(990001, 990011))
    + tuple(range(991001, 991601))
    + tuple(range(1000001, 1000079))
    + tuple(range(1090001, 1090011))
)


def assert_disjoint_splits() -> None:
    if len(ALL_PRODUCTION_SEEDS) != 78:
        raise ValueError(f"Expected 78 production seeds, got {len(ALL_PRODUCTION_SEEDS)}")
    if len(set(ALL_PRODUCTION_SEEDS)) != len(ALL_PRODUCTION_SEEDS):
        raise ValueError("Duplicate seed inside ALL_PRODUCTION_SEEDS")
    overlap_dev = set(DEV_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_dev:
        raise ValueError(f"DEV/PRODUCTION seed overlap: {sorted(overlap_dev)}")
    overlap_prior = set(PRIOR_EXPERIMENT_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_prior:
        raise ValueError(f"Prior R-X11..R-X17/pilot vs R-J1 production overlap: {sorted(overlap_prior)}")
    overlap_prior_dev = set(PRIOR_EXPERIMENT_SEEDS).intersection(DEV_SEEDS)
    if overlap_prior_dev:
        raise ValueError(f"Prior R-X11..R-X17/pilot vs R-J1 DEV overlap: {sorted(overlap_prior_dev)}")


@dataclass(frozen=True)
class DisjointAdelicWorld:
    """Two-place arithmetic world with STRICTLY DISJOINT clue sets and undirected vertex pairs.

    Verified invariants on every generated world:
    1. Zero shared operators (open line uses local shifts (+1,+2,+3) + non-wrapping primes;
       compact clock uses non-inverse coprime modular leaps + modular primes).
    2. Zero shared undirected vertex pairs {src, dst} between ALL open-line edges (observed + held,
       truthful + planted lies) and ALL compact-clock edges (observed + held, truthful + planted lies).
    3. Zero cross-place held-answer exposure.
    4. Dedicated held-out cross-place correspondence sites `wave_held_sites` (6 on Z_30, 8 on Z_42),
       masked out of `wave_train_mask` during evolution, CLR spring updates, and replicate selection.
    """
    seed: int
    W: int
    D_compact: int
    M_ar: int
    M_fi: int
    ar_mult_primes: Tuple[int, ...]
    fi_add_shifts: Tuple[int, ...]
    fi_mult_primes: Tuple[int, ...]
    perm: np.ndarray
    ar_edges: np.ndarray
    ar_is_lie: np.ndarray
    ar_held: np.ndarray
    fi_edges: np.ndarray
    fi_is_lie: np.ndarray
    fi_held: np.ndarray
    wave_held_sites: np.ndarray
    wave_train_mask: np.ndarray
    lam_targets: np.ndarray
    frac_lie_ar: float
    frac_lie_fi: float


def assert_strictly_disjoint_clues(w: DisjointAdelicWorld) -> None:
    """Assert zero undirected vertex-pair overlap across ALL edges (truthful AND planted lies,
    observed AND held), exact lie-count consistency, and valid held-site mask."""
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

    n_true_ar = int(np.sum(~w.ar_is_lie))
    n_true_fi = int(np.sum(~w.fi_is_lie))
    if int(np.sum(w.ar_is_lie)) != int(round(n_true_ar * w.frac_lie_ar)):
        raise ValueError(f"Open-line lie count mismatch on seed {w.seed}")
    if int(np.sum(w.fi_is_lie)) != int(round(n_true_fi * w.frac_lie_fi)):
        raise ValueError(f"Compact-clock lie count mismatch on seed {w.seed}")

    if int(np.sum(~w.wave_train_mask)) != len(w.wave_held_sites):
        raise ValueError("wave_train_mask inconsistent with wave_held_sites")
    if not np.all(~w.wave_train_mask[w.wave_held_sites]):
        raise ValueError("wave_held_sites not masked False in wave_train_mask")


def make_rival_map(w: DisjointAdelicWorld, clash: str) -> np.ndarray:
    """Build exact bijective fixed-point-free coherent rival-wave permutation over site IDs.

    - 'galois11' (on Z_30): canonical integer n -> (11*n + 5) mod 30 (exact fixed-point-free involution, 15 2-cycles)
    - 'galois7'  (on Z_30): canonical integer n -> (7*n + 1) mod 30 (with 0 mapped to 30)
    - 'galois5'  (on Z_42): canonical integer n -> (5*n + 1) mod 42 (with 0 mapped to 42)
    - 'mirror'   (any even W): canonical integer n -> (W + 1 - n) (exact fixed-point-free involution, W/2 2-cycles)
    """
    inv_perm = np.argsort(w.perm)
    rmap = np.zeros(w.W, dtype=np.int64)
    for site in range(w.W):
        n = int(inv_perm[site]) + 1
        if clash == "galois11":
            if w.W != 30:
                raise ValueError(f"galois11 requires W=30, got {w.W}")
            nr = (11 * n + 5) % w.W
            if nr == 0:
                nr = w.W
        elif clash == "galois7":
            if w.W != 30:
                raise ValueError(f"galois7 requires W=30, got {w.W}")
            nr = (7 * n + 1) % w.W
            if nr == 0:
                nr = w.W
        elif clash == "galois5":
            if w.W != 42:
                raise ValueError(f"galois5 requires W=42, got {w.W}")
            nr = (5 * n + 1) % w.W
            if nr == 0:
                nr = w.W
        elif clash == "mirror":
            if w.W % 2 != 0:
                raise ValueError(f"fixed-point-free mirror requires even W, got {w.W}")
            nr = w.W + 1 - n
        else:
            raise ValueError(f"Unsupported clash type: {clash}")
        rmap[site] = int(w.perm[nr - 1])

    if len(set(int(v) for v in rmap)) != w.W:
        raise ValueError(f"Rival map {clash} is not bijective on W={w.W}")
    if np.any(rmap == np.arange(w.W, dtype=np.int64)):
        raise ValueError(f"Rival map {clash} has a fixed point on W={w.W}")
    if clash in ("galois11", "mirror") and not np.array_equal(rmap[rmap], np.arange(w.W, dtype=np.int64)):
        raise ValueError(f"Rival map {clash} failed involution check")
    return rmap


def _plant_lies_disjoint(
    rng: np.random.Generator,
    obs_true: List[Tuple[int, int, int]],
    W: int,
    frac_lie: float,
    forbidden_undir: set,
) -> List[Tuple[int, int, int]]:
    n_lie = int(round(len(obs_true) * frac_lie))
    if n_lie <= 0 or not obs_true:
        return []
    true_set = set(obs_true)
    lies: List[Tuple[int, int, int]] = []
    for _ in range(n_lie):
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
    """Strictly disjoint Z_30 world with 6 held-out cross-place correspondence sites (20.0% of W=30)."""
    return _build_strictly_disjoint_world(
        seed=seed, W=30, D=8,
        ar_mult_primes=(2, 3, 5),
        fi_add_shifts=(7, 11, 13),
        fi_mult_primes=(7, 11),
        n_wave_held=6,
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
    """Strictly disjoint higher-modulus Z_42 world with 8 held-out cross-place correspondence sites (19.0% of W=42)."""
    return _build_strictly_disjoint_world(
        seed=seed, W=42, D=12,
        ar_mult_primes=(2, 3, 5, 7),
        fi_add_shifts=(11, 13, 17),
        fi_mult_primes=(5, 11),
        n_wave_held=8,
        frac_lie_ar=frac_lie_ar,
        frac_lie_fi=frac_lie_fi,
        holdout_frac=holdout_frac,
    )

"""Deterministic pure-geometry world generators and strict disjoint seed custody for R-X14."""
from dataclasses import dataclass
import math
from typing import Callable, List, Sequence, Tuple
import numpy as np

# Strictly disjoint from R-X11 (400001..400106, 490001..490010),
# R-X12 (500001..500111, 590001..590010),
# R-X13 (600001..600137, 690001..690010), and between DEV / PRODUCTION.
DEV_SEEDS: Tuple[int, ...] = tuple(range(790001, 790011))

GATE1_Z70_SEEDS: Tuple[int, ...] = tuple(range(700001, 700004))           # 3
GATE1_Z66_SEEDS: Tuple[int, ...] = tuple(range(700004, 700007))           # 3
GATE1_ADELIC_SEEDS: Tuple[int, ...] = tuple(range(700007, 700010))        # 3
GATE2_Z30_TAIL_SEEDS: Tuple[int, ...] = tuple(range(700010, 700058))      # 48
GATE3_LADDER_Z30_SEEDS: Tuple[int, ...] = tuple(range(700058, 700074))    # 16
GATE3_LADDER_Z42_SEEDS: Tuple[int, ...] = tuple(range(700074, 700090))    # 16
GATE3_LADDER_Z66_SEEDS: Tuple[int, ...] = tuple(range(700090, 700106))    # 16
GATE3_LADDER_Z70_SEEDS: Tuple[int, ...] = tuple(range(700106, 700122))    # 16
GATE4_PHASE_Z42_SEEDS: Tuple[int, ...] = tuple(range(700122, 700134))     # 12
GATE4_PHASE_Z70_SEEDS: Tuple[int, ...] = tuple(range(700134, 700146))     # 12
GATE5_ADELIC_TAIL_SEEDS: Tuple[int, ...] = tuple(range(700146, 700194))   # 48

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    GATE1_Z70_SEEDS
    + GATE1_Z66_SEEDS
    + GATE1_ADELIC_SEEDS
    + GATE2_Z30_TAIL_SEEDS
    + GATE3_LADDER_Z30_SEEDS
    + GATE3_LADDER_Z42_SEEDS
    + GATE3_LADDER_Z66_SEEDS
    + GATE3_LADDER_Z70_SEEDS
    + GATE4_PHASE_Z42_SEEDS
    + GATE4_PHASE_Z70_SEEDS
    + GATE5_ADELIC_TAIL_SEEDS
)

PRIOR_EXPERIMENT_SEEDS: Tuple[int, ...] = (
    tuple(range(400001, 400107))
    + tuple(range(490001, 490011))
    + tuple(range(500001, 500112))
    + tuple(range(590001, 590011))
    + tuple(range(600001, 600138))
    + tuple(range(690001, 690011))
)


def assert_disjoint_splits() -> None:
    if len(ALL_PRODUCTION_SEEDS) != 193:
        raise ValueError(f"Expected 193 production seeds, got {len(ALL_PRODUCTION_SEEDS)}")
    if len(set(ALL_PRODUCTION_SEEDS)) != len(ALL_PRODUCTION_SEEDS):
        raise ValueError("Duplicate seed inside ALL_PRODUCTION_SEEDS")
    overlap_dev = set(DEV_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_dev:
        raise ValueError(f"DEV/PRODUCTION seed overlap: {sorted(overlap_dev)}")
    overlap_prior = set(PRIOR_EXPERIMENT_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_prior:
        raise ValueError(f"Prior R-X11..R-X13 vs R-X14 seed overlap: {sorted(overlap_prior)}")
    overlap_prior_dev = set(PRIOR_EXPERIMENT_SEEDS).intersection(DEV_SEEDS)
    if overlap_prior_dev:
        raise ValueError(f"Prior R-X11..R-X13 vs R-X14 DEV overlap: {sorted(overlap_prior_dev)}")


@dataclass(frozen=True)
class CompactWorld:
    seed: int
    N: int
    M_op: int
    D_ambient: int
    perm: np.ndarray            # perm[canonical_x] = vertex_id
    obs_edges: np.ndarray       # (E, 3) int64: [src, dst, op]
    is_lie: np.ndarray          # (E,) bool
    held_edges: np.ndarray      # (H, 3) int64
    comp_edges: np.ndarray      # (C, 2) int64: unseen multiplier composition M_a(M_b(x))
    comp_ops: Tuple[int, int]   # (op_a, op_b) for R[op_a] @ R[op_b]
    frac_lie: float


@dataclass(frozen=True)
class AdelicWorld:
    seed: int
    W: int
    perm: np.ndarray
    sh_edges: np.ndarray        # shared open (+1, +2, +3), op in {0, 1, 2}
    sh_is_lie: np.ndarray
    sh_held: np.ndarray
    ar_edges: np.ndarray        # Archimedean open (*2, *3, *5), op in {3, 4, 5}
    ar_is_lie: np.ndarray
    ar_held: np.ndarray
    fi_edges: np.ndarray        # Finite-place (*7, *11 mod 30), fin_op in {3, 4}
    fi_is_lie: np.ndarray
    fi_held: np.ndarray
    lam_targets: np.ndarray
    frac_lie: float


def _plant_lies(
    rng: np.random.Generator,
    obs_true: List[Tuple[int, int, int]],
    N: int,
    frac_lie: float,
) -> List[Tuple[int, int, int]]:
    n_lies = int(round(len(obs_true) * frac_lie))
    lies: List[Tuple[int, int, int]] = []
    if n_lies <= 0:
        return lies
    for _ in range(n_lies):
        s, d_true, o = obs_true[int(rng.integers(len(obs_true)))]
        w = int(rng.integers(N - 1))
        if w >= d_true:
            w += 1
        lies.append((s, w, o))
    return lies


def _make_compact_ring_world(
    seed: int,
    N: int,
    D_ambient: int,
    ops: Sequence[Callable[[int], int]],
    comp_fn: Callable[[int], int],
    comp_ops: Tuple[int, int],
    frac_lie: float,
    hold_per_op: int,
) -> CompactWorld:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N).astype(np.int64)
    obs_true: List[Tuple[int, int, int]] = []
    held_true: List[Tuple[int, int, int]] = []
    for o, fn in enumerate(ops):
        idx = rng.permutation(N)
        for j, x in enumerate(idx):
            edge = (int(perm[x]), int(perm[fn(int(x))]), o)
            if j < hold_per_op:
                held_true.append(edge)
            else:
                obs_true.append(edge)
    lies = _plant_lies(rng, obs_true, N, frac_lie)
    all_obs = np.array(obs_true + lies, dtype=np.int64)
    is_lie = np.array([False] * len(obs_true) + [True] * len(lies), dtype=bool)
    order = rng.permutation(len(all_obs))
    all_obs = all_obs[order]
    is_lie = is_lie[order]
    comp = np.array([[int(perm[x]), int(perm[comp_fn(x)])] for x in range(N)], dtype=np.int64)
    return CompactWorld(
        seed=seed,
        N=N,
        M_op=len(ops),
        D_ambient=D_ambient,
        perm=perm,
        obs_edges=all_obs,
        is_lie=is_lie,
        held_edges=np.array(held_true, dtype=np.int64),
        comp_edges=comp,
        comp_ops=comp_ops,
        frac_lie=float(frac_lie),
    )


def make_highdeg_z30_world(seed: int, frac_lie: float = 0.25, hold_per_op: int = 5) -> CompactWorld:
    """Rung 1: Z_30 = Z_2 x Z_3 x Z_5 (+1,+2,+3,*7,*11, unseen *17) in SO(8); E=156 (31 lies), d_bar=10.40."""
    return _make_compact_ring_world(
        seed=seed,
        N=30,
        D_ambient=8,
        ops=(
            lambda x: (x + 1) % 30,
            lambda x: (x + 2) % 30,
            lambda x: (x + 3) % 30,
            lambda x: (7 * x) % 30,
            lambda x: (11 * x) % 30,
        ),
        comp_fn=lambda x: (17 * x) % 30,  # 7 * 11 = 77 = 17 (mod 30)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_highdeg_z42_world(seed: int, frac_lie: float = 0.25, hold_per_op: int = 6) -> CompactWorld:
    """Rung 2: Z_42 = Z_2 x Z_3 x Z_7 (+1,+2,+3,*5,*11, unseen *13) in SO(10); E=225 (45 lies), d_bar=10.71."""
    return _make_compact_ring_world(
        seed=seed,
        N=42,
        D_ambient=10,
        ops=(
            lambda x: (x + 1) % 42,
            lambda x: (x + 2) % 42,
            lambda x: (x + 3) % 42,
            lambda x: (5 * x) % 42,
            lambda x: (11 * x) % 42,
        ),
        comp_fn=lambda x: (13 * x) % 42,  # 5 * 11 = 55 = 13 (mod 42)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_highdeg_z66_world(seed: int, frac_lie: float = 0.25, hold_per_op: int = 7) -> CompactWorld:
    """Rung 3: Brand-new Z_66 = Z_2 x Z_3 x Z_11 (+1,+2,+3,*5,*7, unseen *35) in SO(14); E=369 (74 lies), d_bar=11.18."""
    return _make_compact_ring_world(
        seed=seed,
        N=66,
        D_ambient=14,
        ops=(
            lambda x: (x + 1) % 66,
            lambda x: (x + 2) % 66,
            lambda x: (x + 3) % 66,
            lambda x: (5 * x) % 66,
            lambda x: (7 * x) % 66,
        ),
        comp_fn=lambda x: (35 * x) % 66,  # 5 * 7 = 35 (mod 66)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_highdeg_z70_world(seed: int, frac_lie: float = 0.25, hold_per_op: int = 7) -> CompactWorld:
    """Rung 4: Brand-new Z_70 = Z_2 x Z_5 x Z_7 (+1,+2,+3,*3,*11, unseen *33) in SO(12); E=394 (79 lies), d_bar=11.26."""
    return _make_compact_ring_world(
        seed=seed,
        N=70,
        D_ambient=12,
        ops=(
            lambda x: (x + 1) % 70,
            lambda x: (x + 2) % 70,
            lambda x: (x + 3) % 70,
            lambda x: (3 * x) % 70,
            lambda x: (11 * x) % 70,
        ),
        comp_fn=lambda x: (33 * x) % 70,  # 3 * 11 = 33 (mod 70)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_adelic_world(seed: int, W: int = 30, frac_lie: float = 0.25, holdout_frac: float = 0.15) -> AdelicWorld:
    """Coupled Adelic Aff+(R) x SO(8) world on {1..30}: E_sh=90 (18 lies), E_ar=32 (6 lies), E_fi=65 (13 lies)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W).astype(np.int64)

    shared_true: List[Tuple[int, int, int]] = []
    for o, a in enumerate((1, 2, 3)):
        for n in range(1, W - a + 1):
            shared_true.append((int(perm[n - 1]), int(perm[n + a - 1]), o))

    arch_true: List[Tuple[int, int, int]] = []
    for k, p in enumerate((2, 3, 5)):
        for n in range(1, W // p + 1):
            arch_true.append((int(perm[n - 1]), int(perm[p * n - 1]), 3 + k))

    fin_true: List[Tuple[int, int, int]] = []
    for k, p in enumerate((7, 11)):
        for n in range(1, W + 1):
            m = ((p * n - 1) % W) + 1
            fin_true.append((int(perm[n - 1]), int(perm[m - 1]), 3 + k))

    def split_corrupt(el: List[Tuple[int, int, int]], ops: Tuple[int, ...]):
        obs_t: List[Tuple[int, int, int]] = []
        held_t: List[Tuple[int, int, int]] = []
        for o in ops:
            oe = [e for e in el if e[2] == o]
            idx = rng.permutation(len(oe))
            nh = max(1, int(round(len(oe) * holdout_frac))) if len(oe) >= 4 else 0
            for j, pos in enumerate(idx):
                if j < nh:
                    held_t.append(oe[int(pos)])
                else:
                    obs_t.append(oe[int(pos)])
        lies = _plant_lies(rng, obs_t, W, frac_lie)
        all_o = np.array(obs_t + lies, dtype=np.int64)
        mask = np.array([False] * len(obs_t) + [True] * len(lies), dtype=bool)
        order = rng.permutation(len(all_o))
        return all_o[order], mask[order], np.array(held_t, dtype=np.int64)

    sh_e, sh_lie, sh_held = split_corrupt(shared_true, (0, 1, 2))
    ar_e, ar_lie, ar_held = split_corrupt(arch_true, (3, 4, 5))
    fi_e, fi_lie, fi_held = split_corrupt(fin_true, (3, 4))

    return AdelicWorld(
        seed=seed,
        W=W,
        perm=perm,
        sh_edges=sh_e,
        sh_is_lie=sh_lie,
        sh_held=sh_held,
        ar_edges=ar_e,
        ar_is_lie=ar_lie,
        ar_held=ar_held,
        fi_edges=fi_e,
        fi_is_lie=fi_lie,
        fi_held=fi_held,
        lam_targets=np.array([0.0, 0.0, 0.0, math.log(2.0), math.log(3.0), math.log(5.0)], dtype=np.float64),
        frac_lie=float(frac_lie),
    )

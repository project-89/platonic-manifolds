"""Deterministic pure-geometry world generators and strict disjoint seed custody for R-X15."""
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple
import numpy as np

# Strictly disjoint from:
#   R-X11 (400001..400106, 490001..490010),
#   R-X12 (500001..500111, 590001..590010),
#   R-X13 (600001..600137, 690001..690010),
#   R-X14 (700001..700193, 790001..790010),
# and strictly disjoint between DEV and PRODUCTION (682 total distinct seed IDs).
DEV_SEEDS: Tuple[int, ...] = tuple(range(890001, 890011))

GATE1_Z70_SO32_SEEDS: Tuple[int, ...] = tuple(range(800001, 800004))     # 3
GATE1_Z105_SO48_SEEDS: Tuple[int, ...] = tuple(range(800004, 800007))    # 3
GATE1_Z210_SO48_SEEDS: Tuple[int, ...] = tuple(range(800007, 800010))    # 3
GATE2_Z70_GALOIS_SEEDS: Tuple[int, ...] = tuple(range(800010, 800034))   # 24
GATE3_Z70_SPAWN_SEEDS: Tuple[int, ...] = tuple(range(800034, 800054))    # 20
GATE4_Z105_ODD3P_SEEDS: Tuple[int, ...] = tuple(range(800054, 800070))   # 16
GATE5_Z210_4PRIME_SEEDS: Tuple[int, ...] = tuple(range(800070, 800086))  # 16

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    GATE1_Z70_SO32_SEEDS
    + GATE1_Z105_SO48_SEEDS
    + GATE1_Z210_SO48_SEEDS
    + GATE2_Z70_GALOIS_SEEDS
    + GATE3_Z70_SPAWN_SEEDS
    + GATE4_Z105_ODD3P_SEEDS
    + GATE5_Z210_4PRIME_SEEDS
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
)


def assert_disjoint_splits() -> None:
    if len(ALL_PRODUCTION_SEEDS) != 85:
        raise ValueError(f"Expected 85 production seeds, got {len(ALL_PRODUCTION_SEEDS)}")
    if len(set(ALL_PRODUCTION_SEEDS)) != len(ALL_PRODUCTION_SEEDS):
        raise ValueError("Duplicate seed inside ALL_PRODUCTION_SEEDS")
    overlap_dev = set(DEV_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_dev:
        raise ValueError(f"DEV/PRODUCTION seed overlap: {sorted(overlap_dev)}")
    overlap_prior = set(PRIOR_EXPERIMENT_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_prior:
        raise ValueError(f"Prior R-X11..R-X14 vs R-X15 seed overlap: {sorted(overlap_prior)}")
    overlap_prior_dev = set(PRIOR_EXPERIMENT_SEEDS).intersection(DEV_SEEDS)
    if overlap_prior_dev:
        raise ValueError(f"Prior R-X11..R-X14 vs R-X15 DEV overlap: {sorted(overlap_prior_dev)}")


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


def make_z70_full_orbit_world(seed: int, D_ambient: int = 32, frac_lie: float = 0.25, hold_per_op: int = 7) -> CompactWorld:
    """Z_70 = 2*5*7 with full-orbit multipliers (*3, *11, unseen *33): max +-orbit dim = 24."""
    return _make_compact_ring_world(
        seed=seed,
        N=70,
        D_ambient=D_ambient,
        ops=(
            lambda x: (x + 1) % 70,
            lambda x: (x + 2) % 70,
            lambda x: (x + 3) % 70,
            lambda x: (3 * x) % 70,
            lambda x: (11 * x) % 70,
        ),
        comp_fn=lambda x: (33 * x) % 70,
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_z70_small_orbit_world(seed: int, D_ambient: int = 12, frac_lie: float = 0.25, hold_per_op: int = 7) -> CompactWorld:
    """Z_70 = 2*5*7 with small-orbit multipliers (*29, *11, unseen *39): max +-orbit dim = 12 <= 12."""
    return _make_compact_ring_world(
        seed=seed,
        N=70,
        D_ambient=D_ambient,
        ops=(
            lambda x: (x + 1) % 70,
            lambda x: (x + 2) % 70,
            lambda x: (x + 3) % 70,
            lambda x: (29 * x) % 70,
            lambda x: (11 * x) % 70,
        ),
        comp_fn=lambda x: (39 * x) % 70,  # 29 * 11 = 319 = 39 (mod 70)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_z105_world(seed: int, D_ambient: int = 48, frac_lie: float = 0.25, hold_per_op: int = 8) -> CompactWorld:
    """Odd 3-prime Z_105 = 3*5*7 (+1,+2,+3,*2,*11, unseen *22); E=606 (121 lies), phi(105)=48."""
    return _make_compact_ring_world(
        seed=seed,
        N=105,
        D_ambient=D_ambient,
        ops=(
            lambda x: (x + 1) % 105,
            lambda x: (x + 2) % 105,
            lambda x: (x + 3) % 105,
            lambda x: (2 * x) % 105,
            lambda x: (11 * x) % 105,
        ),
        comp_fn=lambda x: (22 * x) % 105,  # 2 * 11 = 22 (mod 105)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_z210_world(seed: int, D_ambient: int = 48, frac_lie: float = 0.25, hold_per_op: int = 10) -> CompactWorld:
    """4-prime primorial Z_210 = 2*3*5*7 (+1,+2,+3,*11,*13, unseen *143); E=1250 (250 lies), phi(210)=48."""
    return _make_compact_ring_world(
        seed=seed,
        N=210,
        D_ambient=D_ambient,
        ops=(
            lambda x: (x + 1) % 210,
            lambda x: (x + 2) % 210,
            lambda x: (x + 3) % 210,
            lambda x: (11 * x) % 210,
            lambda x: (13 * x) % 210,
        ),
        comp_fn=lambda x: (143 * x) % 210,  # 11 * 13 = 143 (mod 210)
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )

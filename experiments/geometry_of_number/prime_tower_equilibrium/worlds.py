"""Deterministic pure-geometry world generators and strict disjoint seed custody for R-X13."""
from dataclasses import dataclass
import math
from typing import Callable, List, Sequence, Tuple
import numpy as np

# Strictly disjoint from R-X11 (400001..400106, 490001..490010),
# R-X12 (500001..500111, 590001..590010), and between DEV / PRODUCTION.
DEV_SEEDS: Tuple[int, ...] = tuple(range(690001, 690011))

GATE1_COMPACT_SEEDS: Tuple[int, ...] = tuple(range(600001, 600004))       # 3
GATE1_SPAWN_SEEDS: Tuple[int, ...] = tuple(range(600004, 600007))         # 3
GATE1_ADELIC_SEEDS: Tuple[int, ...] = tuple(range(600007, 600010))        # 3
GATE2_CLEAN_SEEDS: Tuple[int, ...] = tuple(range(600010, 600026))         # 16
GATE2_CORRUPT_SEEDS: Tuple[int, ...] = tuple(range(600026, 600046))       # 20
GATE3_HIGHDEG_Z30_SEEDS: Tuple[int, ...] = tuple(range(600046, 600062))   # 16
GATE3_HIGHDEG_Z42_SEEDS: Tuple[int, ...] = tuple(range(600062, 600078))   # 16
GATE4_SPAWN_SEEDS: Tuple[int, ...] = tuple(range(600078, 600098))         # 20
GATE5_OPEN_FORK_SEEDS: Tuple[int, ...] = tuple(range(600098, 600118))     # 20
GATE6_ADELIC_SEEDS: Tuple[int, ...] = tuple(range(600118, 600138))        # 20

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    GATE1_COMPACT_SEEDS
    + GATE1_SPAWN_SEEDS
    + GATE1_ADELIC_SEEDS
    + GATE2_CLEAN_SEEDS
    + GATE2_CORRUPT_SEEDS
    + GATE3_HIGHDEG_Z30_SEEDS
    + GATE3_HIGHDEG_Z42_SEEDS
    + GATE4_SPAWN_SEEDS
    + GATE5_OPEN_FORK_SEEDS
    + GATE6_ADELIC_SEEDS
)

PRIOR_EXPERIMENT_SEEDS: Tuple[int, ...] = (
    tuple(range(400001, 400107))
    + tuple(range(490001, 490011))
    + tuple(range(500001, 500112))
    + tuple(range(590001, 590011))
)


def assert_disjoint_splits() -> None:
    if len(set(ALL_PRODUCTION_SEEDS)) != len(ALL_PRODUCTION_SEEDS):
        raise ValueError("Duplicate seed inside ALL_PRODUCTION_SEEDS")
    overlap_dev = set(DEV_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_dev:
        raise ValueError(f"DEV/PRODUCTION seed overlap: {sorted(overlap_dev)}")
    overlap_prior = set(PRIOR_EXPERIMENT_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap_prior:
        raise ValueError(f"R-X11/R-X12 vs R-X13 seed overlap: {sorted(overlap_prior)}")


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
class SpawnWorld:
    seed: int
    perm6: np.ndarray
    edges6: np.ndarray          # (12, 3) int64 on Z_6: (+1, *5)
    perm30: np.ndarray
    q_map: np.ndarray           # q_map[v30_id] = v6_id (exact 5-to-1 lineage projection)
    obs30: np.ndarray           # (72, 3) int64 on Z_30: (+1, *7, *11)
    held30: np.ndarray          # (18, 3) int64


@dataclass(frozen=True)
class OpenWindowWorld:
    seed: int
    W: int
    M_op: int
    perm: np.ndarray            # perm[n - 1] = vertex_id for n in 1..W
    obs_edges: np.ndarray
    is_lie: np.ndarray
    held_edges: np.ndarray
    comp_edges: np.ndarray      # [src, dst, op_a, op_b] for unseen op_a(op_b(n))
    lam_targets: np.ndarray     # [0, 0, 0, log2, log3, log5]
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


def make_primorial30_world(seed: int, frac_lie: float = 0.0, hold_per_op: int = 6) -> CompactWorld:
    """Standard 3-op Z_30 = Z_2 x Z_3 x Z_5 world (+1, *7, *11) in SO(8), d_bar ~ 4.8 (clean) / 5.7 (corrupt)."""
    return _make_compact_ring_world(
        seed=seed,
        N=30,
        D_ambient=8,
        ops=(
            lambda x: (x + 1) % 30,
            lambda x: (7 * x) % 30,
            lambda x: (11 * x) % 30,
        ),
        comp_fn=lambda x: (17 * x) % 30,
        comp_ops=(1, 2),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_highdeg_z30_world(seed: int, frac_lie: float = 0.25, hold_per_op: int = 5) -> CompactWorld:
    """High-degree 5-op Z_30 world (+1, +2, +3, *7, *11) in SO(8), d_bar ~ 10.4."""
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
        comp_fn=lambda x: (17 * x) % 30,
        comp_ops=(3, 4),
        frac_lie=frac_lie,
        hold_per_op=hold_per_op,
    )


def make_highdeg_z42_world(seed: int, frac_lie: float = 0.25, hold_per_op: int = 6) -> CompactWorld:
    """OOD prime modulus Z_42 = Z_2 x Z_3 x Z_7 (+1, +2, +3, *5, *11) in SO(10), d_bar ~ 10.7."""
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


def make_spawn_z6_to_z30_world(seed: int, hold_per_op: int = 6) -> SpawnWorld:
    rng = np.random.default_rng(seed)
    perm6 = rng.permutation(6).astype(np.int64)
    edges6: List[Tuple[int, int, int]] = []
    for x in range(6):
        edges6.append((int(perm6[x]), int(perm6[(x + 1) % 6]), 0))
    for x in range(6):
        edges6.append((int(perm6[x]), int(perm6[(5 * x) % 6]), 1))

    perm30 = rng.permutation(30).astype(np.int64)
    q_map = np.empty(30, dtype=np.int64)
    for x in range(30):
        q_map[int(perm30[x])] = int(perm6[x % 6])

    ops30 = (
        lambda x: (x + 1) % 30,
        lambda x: (7 * x) % 30,
        lambda x: (11 * x) % 30,
    )
    obs30: List[Tuple[int, int, int]] = []
    held30: List[Tuple[int, int, int]] = []
    for o, fn in enumerate(ops30):
        idx = rng.permutation(30)
        for j, x in enumerate(idx):
            edge = (int(perm30[x]), int(perm30[fn(int(x))]), o)
            if j < hold_per_op:
                held30.append(edge)
            else:
                obs30.append(edge)

    return SpawnWorld(
        seed=seed,
        perm6=perm6,
        edges6=np.array(edges6, dtype=np.int64),
        perm30=perm30,
        q_map=q_map,
        obs30=np.array(obs30, dtype=np.int64),
        held30=np.array(held30, dtype=np.int64),
    )


def make_open_window_world(
    seed: int,
    W: int = 30,
    primes: Tuple[int, ...] = (2, 3, 5),
    extra_adds: Tuple[int, ...] = (2, 3),
    frac_lie: float = 0.25,
    holdout_frac: float = 0.15,
) -> OpenWindowWorld:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W).astype(np.int64)
    adds = (1,) + extra_adds
    true_by_op: List[List[Tuple[int, int, int]]] = []
    lam_targets: List[float] = []
    op_idx = 0
    for a in adds:
        el = [(int(perm[n - 1]), int(perm[n + a - 1]), op_idx) for n in range(1, W - a + 1)]
        true_by_op.append(el)
        lam_targets.append(0.0)
        op_idx += 1
    prime_op_start = op_idx
    for p in primes:
        el = [(int(perm[n - 1]), int(perm[p * n - 1]), op_idx) for n in range(1, W // p + 1)]
        true_by_op.append(el)
        lam_targets.append(math.log(float(p)))
        op_idx += 1

    obs_true: List[Tuple[int, int, int]] = []
    held_true: List[Tuple[int, int, int]] = []
    for el in true_by_op:
        idx = rng.permutation(len(el))
        n_hold = max(1, int(round(len(el) * holdout_frac))) if len(el) >= 4 else 0
        for j, pos in enumerate(idx):
            if j < n_hold:
                held_true.append(el[int(pos)])
            else:
                obs_true.append(el[int(pos)])

    lies = _plant_lies(rng, obs_true, W, frac_lie)
    all_obs = np.array(obs_true + lies, dtype=np.int64)
    is_lie = np.array([False] * len(obs_true) + [True] * len(lies), dtype=bool)
    order = rng.permutation(len(all_obs))
    all_obs = all_obs[order]
    is_lie = is_lie[order]

    comp_list: List[Tuple[int, int, int, int]] = []
    for i, pi in enumerate(primes):
        for j in range(i, len(primes)):
            pj = primes[j]
            prod = pi * pj
            for n in range(1, W // prod + 1):
                comp_list.append(
                    (int(perm[n - 1]), int(perm[prod * n - 1]), prime_op_start + i, prime_op_start + j)
                )

    return OpenWindowWorld(
        seed=seed,
        W=W,
        M_op=op_idx,
        perm=perm,
        obs_edges=all_obs,
        is_lie=is_lie,
        held_edges=np.array(held_true, dtype=np.int64),
        comp_edges=np.array(comp_list, dtype=np.int64),
        lam_targets=np.array(lam_targets, dtype=np.float64),
        frac_lie=float(frac_lie),
    )


def make_adelic_world(seed: int, W: int = 30, frac_lie: float = 0.25, holdout_frac: float = 0.15) -> AdelicWorld:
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

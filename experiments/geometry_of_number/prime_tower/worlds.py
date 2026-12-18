"""Deterministic pure-geometry world generators and strict seed split custody for R-X11."""
from dataclasses import dataclass
import math
from typing import Dict, List, Tuple
import numpy as np

# Strictly disjoint seed splits (verified by test_prime_tower.py and score.py)
DEV_SEEDS: Tuple[int, ...] = tuple(range(490001, 490011))

GATE1_COMPACT_SEEDS: Tuple[int, ...] = tuple(range(400001, 400004))   # 3
GATE1_CONFORMAL_SEEDS: Tuple[int, ...] = tuple(range(400004, 400007)) # 3
GATE2_CLEAN_SEEDS: Tuple[int, ...] = tuple(range(400007, 400023))     # 16
GATE2_CORRUPT_SEEDS: Tuple[int, ...] = tuple(range(400023, 400043))   # 20
GATE3_SPAWN_SEEDS: Tuple[int, ...] = tuple(range(400043, 400063))     # 20
GATE4_CLEAN_SEEDS: Tuple[int, ...] = tuple(range(400063, 400071))     # 8
GATE45_CORRUPT_SEEDS: Tuple[int, ...] = tuple(range(400071, 400091))  # 20
GATE6_ADELIC_SEEDS: Tuple[int, ...] = tuple(range(400091, 400107))    # 16

ALL_PRODUCTION_SEEDS: Tuple[int, ...] = (
    GATE1_COMPACT_SEEDS
    + GATE1_CONFORMAL_SEEDS
    + GATE2_CLEAN_SEEDS
    + GATE2_CORRUPT_SEEDS
    + GATE3_SPAWN_SEEDS
    + GATE4_CLEAN_SEEDS
    + GATE45_CORRUPT_SEEDS
    + GATE6_ADELIC_SEEDS
)


def assert_disjoint_splits() -> None:
    if len(set(ALL_PRODUCTION_SEEDS)) != len(ALL_PRODUCTION_SEEDS):
        raise ValueError("Duplicate seed inside ALL_PRODUCTION_SEEDS")
    overlap = set(DEV_SEEDS).intersection(ALL_PRODUCTION_SEEDS)
    if overlap:
        raise ValueError(f"DEV/PRODUCTION seed overlap: {sorted(overlap)}")


@dataclass(frozen=True)
class CompactWorld:
    seed: int
    N: int
    M_op: int
    perm: np.ndarray            # perm[canonical_x] = vertex_id
    obs_edges: np.ndarray       # shape (E, 3) int64: [src, dst, op]
    is_lie: np.ndarray          # shape (E,) bool
    held_edges: np.ndarray      # shape (H, 3) int64
    comp_edges: np.ndarray      # shape (C, 2) int64: [src_v, dst_v] for unseen M_7(M_11(x)) = 17x
    frac_lie: float


@dataclass(frozen=True)
class SpawnWorld:
    seed: int
    perm6: np.ndarray           # perm6[x mod 6] = v6_id in 0..5
    edges6: np.ndarray          # shape (12, 3) int64 on Z_6: (+1, *5)
    perm30: np.ndarray          # perm30[x mod 30] = v30_id in 0..29
    q_map: np.ndarray           # q_map[v30_id] = v6_id (exact 5-to-1 projection Z_30 -> Z_6)
    obs30: np.ndarray           # shape (72, 3) int64 on Z_30: (+1, *7, *11)
    held30: np.ndarray          # shape (18, 3) int64


@dataclass(frozen=True)
class OpenWindowWorld:
    seed: int
    W: int
    M_op: int
    perm: np.ndarray            # perm[n - 1] = vertex_id for n in 1..W
    obs_edges: np.ndarray       # shape (E, 3) int64
    is_lie: np.ndarray          # shape (E,) bool
    held_edges: np.ndarray      # shape (H, 3) int64
    comp_edges: np.ndarray      # shape (C, 4) int64: [src, dst, op_a, op_b] for unseen op_a(op_b(n))
    lam_targets: np.ndarray     # shape (M_op,) float64: [0, 0, 0, log2, log3, log5]
    frac_lie: float


@dataclass(frozen=True)
class AdelicWorld:
    seed: int
    W: int
    perm: np.ndarray            # perm[n - 1] = vertex_id for n in 1..W
    sh_edges: np.ndarray        # shared open (+1, +2, +3), op in {0, 1, 2}
    sh_is_lie: np.ndarray
    sh_held: np.ndarray
    ar_edges: np.ndarray        # Archimedean open (*2, *3, *5), op in {3, 4, 5}
    ar_is_lie: np.ndarray
    ar_held: np.ndarray
    fi_edges: np.ndarray        # Finite-place (*7, *11 mod 30), fin_op in {3, 4}
    fi_is_lie: np.ndarray
    fi_held: np.ndarray
    lam_targets: np.ndarray     # [0, 0, 0, log2, log3, log5]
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


def make_primorial30_world(seed: int, frac_lie: float = 0.0, hold_per_op: int = 6) -> CompactWorld:
    rng = np.random.default_rng(seed)
    N = 30
    perm = rng.permutation(N).astype(np.int64)
    ops = (
        lambda x: (x + 1) % N,
        lambda x: (7 * x) % N,
        lambda x: (11 * x) % N,
    )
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
    # Unseen cross-prime composition: M_7(M_11(x)) = 77x = 17x (mod 30)
    comp = np.array([[int(perm[x]), int(perm[(17 * x) % N])] for x in range(N)], dtype=np.int64)
    return CompactWorld(
        seed=seed,
        N=N,
        M_op=3,
        perm=perm,
        obs_edges=all_obs,
        is_lie=is_lie,
        held_edges=np.array(held_true, dtype=np.int64),
        comp_edges=comp,
        frac_lie=float(frac_lie),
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

    # Unseen composite multiplications: p_i * p_j (for i <= j) with p_i * p_j * n <= W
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


def make_adelic_world(seed: int, W: int = 30, frac_lie: float = 0.20, holdout_frac: float = 0.15) -> AdelicWorld:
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

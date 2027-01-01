"""Finite Non-Abelian Group, Hard Composite Product, & Online Streaming World Generator (NA-2).

Enforces strictly disjoint seed splits with ZERO overlap with Experiment NA-1 (`[7,100,000, 7,300,000)`):
- NA-2 DEV seeds:    [8,100,000, 8,200,000)
- NA-2 SEALED seeds: [8,200,000, 8,300,000)

Suite structure (32 unique evaluation worlds per split):
- Gate 1 (4 trajectory worlds): `S_3 x D_5 (r=5)` x2, `S_3 x D_6 (r=5)` x2 — full 24-replica
  trajectory & gauge/permutation equivariance verification of chiral locking & Kaluza-Klein escape.
- Gate 2 (12 hard composite G2 worlds): `S_3 x D_5 (r=5)` x3, `D_4 x D_5 (r=6)` x3,
  `S_3 x D_6 (r=5)` x3, `D_4 x D_6 (r=6)` x3 — disjoint quadrant holdouts + strict
  double-order-unseen cross-factor queries (`Direct-Lookup = Commuting-Lookup = 0.0%`).
- Gate 3 (8 online streaming growth + poisoning worlds): `A_4 (r=3)` x2, `S_4 (r=3)` x2,
  `S_3 x S_3 (r=6)` x2, `S_3 x D_4 (r=6)` x2 — 4 sequential ticks (`50% -> 75% -> 100%` clean
  growth, then unannounced `~26%` observed-key poisoning burst; `0` held-out keys touched).
- Gate 4 (8 autonomous stability-plasticity worlds): `A_4 (r=3)` x2, `S_4 (r=3)` x2,
  `S_3 x S_3 (r=6)` x2, `S_3 x D_4 (r=6)` x2 — 4 continuous phases (`A_clean -> B_25%poison ->
  C1_75%new+25%old -> C2_100%new`) across two independently blinded non-Abelian laws `G_old`, `G_new`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import permutations
import json
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


DEV_SEED_LO = 8_100_000
DEV_SEED_HI = 8_200_000
SEALED_SEED_LO = 8_200_000
SEALED_SEED_HI = 8_300_000


@dataclass(frozen=True)
class FiniteGroupSpec:
    name: str
    N: int
    M: int
    mul_table: np.ndarray
    gen_indices: Tuple[int, ...]
    action_table: np.ndarray
    factor_dims: Optional[Tuple[int, int]] = None
    factor_gen_split: Optional[Tuple[int, int]] = None


@dataclass
class CompositeWorld:
    """One anonymous, blinded G2 disjoint-quadrant composite world (Gates 1 & 2)."""

    world_id: str
    gate: str
    split: str
    seed: int
    group_name: str
    N: int
    M: int
    r_embed: int
    src: np.ndarray
    gen: np.ndarray
    dst: np.ndarray
    true_action: np.ndarray
    noncomm_gen_pairs: List[Tuple[int, int]]
    cross_gen_pairs: List[Tuple[int, int]]
    held_atomic_queries: List[Tuple[int, Tuple[int, ...], int]]
    g2_cross_factor_queries: List[Tuple[int, Tuple[int, ...], int]]
    metadata: Dict[str, object]


@dataclass
class LawSnapshot:
    """One blinded non-Abelian law with observed clean edges, observed-key outliers, and strict queries."""

    true_action: np.ndarray
    obs_clean: List[Tuple[int, int, int]]
    obs_corrupt: List[Tuple[int, int, int]]
    held_atomic_queries: List[Tuple[int, Tuple[int, ...], int]]
    noncomm_2hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    unseen_4hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    metadata: Dict[str, object]


@dataclass
class StreamingWorld:
    """One online streaming world for Gate 3 (growth + poisoning) or Gate 4 (stability-plasticity)."""

    world_id: str
    gate: str
    split: str
    seed: int
    group_name: str
    N: int
    M: int
    r_embed: int
    ticks: List[Tuple[str, List[Tuple[int, int, int]], np.ndarray]]  # (name, edges, is_bad_or_old)
    law_old: LawSnapshot
    law_new: Optional[LawSnapshot]
    metadata: Dict[str, object]
    incoherent_ctrl_tick: Optional[Tuple[str, List[Tuple[int, int, int]], np.ndarray]] = None


# ---------------------------------------------------------------------------
# Exact Finite Non-Abelian Group Builders
# ---------------------------------------------------------------------------

def _build_from_elements(
    name: str,
    elements: List[object],
    mul_fn: Callable[[object, object], object],
    generators: List[object],
    factor_dims: Optional[Tuple[int, int]] = None,
    factor_gen_split: Optional[Tuple[int, int]] = None,
) -> FiniteGroupSpec:
    idx_map = {el: i for i, el in enumerate(elements)}
    N = len(elements)
    mul_table = np.empty((N, N), dtype=np.int64)
    for i, a in enumerate(elements):
        for j, b in enumerate(elements):
            mul_table[i, j] = idx_map[mul_fn(a, b)]
    gen_indices = tuple(idx_map[g] for g in generators)
    M = len(gen_indices)
    action_table = np.empty((N, M), dtype=np.int64)
    for x in range(N):
        for g_idx, g_el in enumerate(gen_indices):
            action_table[x, g_idx] = mul_table[g_el, x]
    return FiniteGroupSpec(
        name=name,
        N=N,
        M=M,
        mul_table=mul_table,
        gen_indices=gen_indices,
        action_table=action_table,
        factor_dims=factor_dims,
        factor_gen_split=factor_gen_split,
    )


def _perm_mul(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(p)))


def _perm_parity(p: Tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv % 2


def make_Sn(n: int, gens: List[Tuple[int, ...]], name: Optional[str] = None) -> FiniteGroupSpec:
    els = sorted(permutations(range(n)))
    return _build_from_elements(name or f"S_{n}", els, _perm_mul, gens)


def make_An(n: int, gens: List[Tuple[int, ...]], name: Optional[str] = None) -> FiniteGroupSpec:
    els = sorted(p for p in permutations(range(n)) if _perm_parity(p) == 0)
    return _build_from_elements(name or f"A_{n}", els, _perm_mul, gens)


def make_Dn(n: int) -> FiniteGroupSpec:
    els = [(k, f) for f in (0, 1) for k in range(n)]

    def mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        k1, f1 = a
        k2, f2 = b
        if f1 == 0:
            return ((k1 + k2) % n, f2)
        return ((k1 - k2) % n, 1 - f2)

    return _build_from_elements(f"D_{n}", els, mul, [(1, 0), (0, 1)])


def make_direct_product(G1: FiniteGroupSpec, G2: FiniteGroupSpec) -> FiniteGroupSpec:
    e1 = next(i for i in range(G1.N) if np.all(G1.mul_table[i] == np.arange(G1.N)))
    e2 = next(i for i in range(G2.N) if np.all(G2.mul_table[i] == np.arange(G2.N)))
    els = [(a, b) for a in range(G1.N) for b in range(G2.N)]

    def mul(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
        return (int(G1.mul_table[x[0], y[0]]), int(G2.mul_table[x[1], y[1]]))

    gens = [(g1, e2) for g1 in G1.gen_indices] + [(e1, g2) for g2 in G2.gen_indices]
    return _build_from_elements(
        f"{G1.name}x{G2.name}",
        els,
        mul,
        gens,
        factor_dims=(G1.N, G2.N),
        factor_gen_split=(G1.M, G2.M),
    )


def get_group_catalog() -> Dict[str, FiniteGroupSpec]:
    s3 = make_Sn(3, [(1, 0, 2), (1, 2, 0)], name="S_3")
    d4 = make_Dn(4)
    d5 = make_Dn(5)
    d6 = make_Dn(6)
    a4 = make_An(4, [(1, 2, 0, 3), (1, 0, 3, 2), (2, 3, 0, 1)], name="A_4")
    s4 = make_Sn(4, [(2, 3, 1, 0), (3, 0, 1, 2), (1, 3, 0, 2)], name="S_4")
    return {
        "A_4": a4,
        "S_4": s4,
        "S_3xS_3": make_direct_product(s3, s3),
        "S_3xD_4": make_direct_product(s3, d4),
        "S_3xD_5": make_direct_product(s3, d5),
        "D_4xD_5": make_direct_product(d4, d5),
        "S_3xD_6": make_direct_product(s3, d6),
        "D_4xD_6": make_direct_product(d4, d6),
    }


# ---------------------------------------------------------------------------
# Connectivity, Strict Unseen Queries & Blinded Builders
# ---------------------------------------------------------------------------

def _is_weakly_connected(N: int, edges: Sequence[Tuple[int, int, int]]) -> bool:
    adj: List[List[int]] = [[] for _ in range(N)]
    for x, _g, y in edges:
        adj[x].append(y)
        adj[y].append(x)
    seen = [False] * N
    stack = [0]
    seen[0] = True
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                stack.append(v)
    return all(seen)


def _apply_word(action_table: np.ndarray, x: int, word: Tuple[int, ...]) -> int:
    cur = int(x)
    for g in reversed(word):
        cur = int(action_table[cur, g])
    return cur


def _path_has_missing_hop(
    obs_keys: Set[Tuple[int, int]],
    action_table: np.ndarray,
    x: int,
    word: Tuple[int, ...],
) -> bool:
    cur = int(x)
    for g in reversed(word):
        if (cur, int(g)) not in obs_keys:
            return True
        cur = int(action_table[cur, g])
    return False


def _noncommuting_generator_pairs(action_table: np.ndarray) -> List[Tuple[int, int]]:
    N, M = action_table.shape
    pairs: List[Tuple[int, int]] = []
    for g1 in range(M):
        for g2 in range(g1 + 1, M):
            if any(
                action_table[action_table[x, g2], g1] != action_table[action_table[x, g1], g2]
                for x in range(N)
            ):
                pairs.append((g1, g2))
    return pairs


def _sha256_json(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _sample_connected_sparse_split(
    group: FiniteGroupSpec,
    seed: int,
    holdout_frac: float = 0.30,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    rng = np.random.default_rng(seed * 997 + 13)
    n_hold_per_gen = max(1, int(round(holdout_frac * group.N)))
    noncomm_pairs = _noncommuting_generator_pairs(group.action_table)

    for _ in range(400):
        cand_obs: List[Tuple[int, int, int]] = []
        cand_held: List[Tuple[int, int, int]] = []
        for g in range(group.M):
            perm_x = rng.permutation(group.N)
            held_x = set(int(v) for v in perm_x[:n_hold_per_gen])
            for x in range(group.N):
                edge = (x, g, int(group.action_table[x, g]))
                if x in held_x:
                    cand_held.append(edge)
                else:
                    cand_obs.append(edge)
        if not _is_weakly_connected(group.N, cand_obs):
            continue
        obs_keys = {(x, g) for x, g, _y in cand_obs}
        n_strict = 0
        for x in range(group.N):
            for g1, g2 in noncomm_pairs:
                y12 = _apply_word(group.action_table, x, (g1, g2))
                y21 = _apply_word(group.action_table, x, (g2, g1))
                if y12 != y21 and (
                    _path_has_missing_hop(obs_keys, group.action_table, x, (g1, g2))
                    and _path_has_missing_hop(obs_keys, group.action_table, x, (g2, g1))
                ):
                    n_strict += 2
        if n_strict >= 16:
            return cand_obs, cand_held
    raise RuntimeError(f"Failed to sample connected sparse split for {group.name} seed={seed}")


def _sample_corrupt_edges_on_observed_keys(
    group: FiniteGroupSpec,
    obs_canon: List[Tuple[int, int, int]],
    n_corrupt: int,
    seed: int,
) -> List[Tuple[int, int, int]]:
    """Sample distinct contradictory edges STRICTLY on observed clean keys `(x, g)`.

    Zero held-out atomic keys ever receive a corrupted observation.
    """
    if n_corrupt <= 0:
        return []
    rng = np.random.default_rng(seed * 1237 + 59)
    obs_keys = [(x, g) for (x, g, _y) in obs_canon]
    pool: List[Tuple[int, int, int]] = []
    for x, g in obs_keys:
        y_true = int(group.action_table[x, g])
        for y_bad in range(group.N):
            if y_bad != y_true:
                pool.append((x, g, y_bad))
    if n_corrupt > len(pool):
        raise ValueError(f"Requested {n_corrupt} corrupt edges > pool {len(pool)}")
    idx = rng.choice(len(pool), size=n_corrupt, replace=False)
    return [pool[int(i)] for i in idx]


def _build_blinded_law_snapshot(
    group: FiniteGroupSpec,
    seed: int,
    *,
    holdout_frac: float = 0.30,
    corrupt_frac: float = 0.25,
) -> LawSnapshot:
    obs_canon, held_canon = _sample_connected_sparse_split(group, seed, holdout_frac)
    n_corrupt = max(1, int(round(len(obs_canon) * corrupt_frac / (1.0 - corrupt_frac))))
    corrupt_canon = _sample_corrupt_edges_on_observed_keys(group, obs_canon, n_corrupt, seed)

    rng_b = np.random.default_rng(seed * 313 + 42)
    N, M = group.N, group.M
    state_perm = rng_b.permutation(N)
    gen_perm = rng_b.permutation(M)

    true_action = np.empty((N, M), dtype=np.int64)
    for x in range(N):
        bx = int(state_perm[x])
        for g in range(M):
            true_action[bx, int(gen_perm[g])] = int(state_perm[int(group.action_table[x, g])])

    rng_ord = np.random.default_rng(seed * 617 + 91)
    obs_blinded = [(int(state_perm[x]), int(gen_perm[g]), int(state_perm[y])) for x, g, y in obs_canon]
    obs_order = rng_ord.permutation(len(obs_blinded))
    obs_clean = [obs_blinded[int(i)] for i in obs_order]

    cor_blinded = [(int(state_perm[x]), int(gen_perm[g]), int(state_perm[y])) for x, g, y in corrupt_canon]
    cor_order = rng_ord.permutation(len(cor_blinded))
    obs_corrupt = [cor_blinded[int(i)] for i in cor_order]

    obs_keys = {(x, g) for x, g, _y in obs_clean}
    held_atomic = [
        (int(state_perm[x]), (int(gen_perm[g]),), int(state_perm[y]))
        for x, g, y in held_canon
    ]

    noncomm_pairs = _noncommuting_generator_pairs(true_action)
    noncomm_2hop_strict: List[Tuple[int, Tuple[int, ...], int]] = []
    for x in range(N):
        for g1, g2 in noncomm_pairs:
            y12 = _apply_word(true_action, x, (g1, g2))
            y21 = _apply_word(true_action, x, (g2, g1))
            if y12 != y21 and (
                _path_has_missing_hop(obs_keys, true_action, x, (g1, g2))
                and _path_has_missing_hop(obs_keys, true_action, x, (g2, g1))
            ):
                noncomm_2hop_strict.append((x, (g1, g2), y12))
                noncomm_2hop_strict.append((x, (g2, g1), y21))

    rng_q = np.random.default_rng(seed * 829 + 73)
    unseen_4hop_strict: List[Tuple[int, Tuple[int, ...], int]] = []
    for _ in range(25_000):
        if len(unseen_4hop_strict) >= 100:
            break
        x = int(rng_q.integers(0, N))
        word = tuple(int(v) for v in rng_q.integers(0, M, size=4))
        if _path_has_missing_hop(obs_keys, true_action, x, word):
            unseen_4hop_strict.append((x, word, _apply_word(true_action, x, word)))
    if len(unseen_4hop_strict) < 100:
        raise RuntimeError(f"Failed to sample 100 strict 4-hop queries for {group.name} seed={seed}")

    return LawSnapshot(
        true_action=true_action,
        obs_clean=obs_clean,
        obs_corrupt=obs_corrupt,
        held_atomic_queries=held_atomic,
        noncomm_2hop_queries=noncomm_2hop_strict,
        unseen_4hop_queries=unseen_4hop_strict,
        metadata={
            "n_obs_clean": len(obs_clean),
            "n_obs_corrupt": len(obs_corrupt),
            "n_held_atomic": len(held_atomic),
            "n_noncomm_2hop": len(noncomm_2hop_strict),
            "n_unseen_4hop": len(unseen_4hop_strict),
            "held_atomic_sha256": _sha256_json(held_atomic),
            "true_action_sha256": _sha256_json(true_action.tolist()),
        },
    )


def make_g2_composite_world(
    *,
    world_id: str,
    gate: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
) -> CompositeWorld:
    """Create a true G2 disjoint structured quadrant holdout world on G1 x G2."""
    if group.factor_dims is None or group.factor_gen_split is None:
        raise ValueError(f"Group {group.name} is not a direct product")
    N1, N2 = group.factor_dims
    M1, M2 = group.factor_gen_split
    rng = np.random.default_rng(seed * 1013 + 29)
    n_a_hold = max(2, N1 // 3)
    n_b_hold = max(2, N2 // 4)

    chosen_obs: List[Tuple[int, int, int]] = []
    chosen_held: List[Tuple[int, int, int]] = []
    strict_cross: List[Tuple[int, Tuple[int, ...], int]] = []

    for _ in range(400):
        A_hold = set(int(v) for v in rng.choice(N1, size=n_a_hold, replace=False))
        B_hold = set(int(v) for v in rng.choice(N2, size=n_b_hold, replace=False))
        obs_canon: List[Tuple[int, int, int]] = []
        held_canon: List[Tuple[int, int, int]] = []
        for a in range(N1):
            for b in range(N2):
                x = a * N2 + b
                for g in range(group.M):
                    y = int(group.action_table[x, g])
                    is_g1 = g < M1
                    hold = (is_g1 and (b in B_hold)) or (
                        (not is_g1) and (a in A_hold) and (b not in B_hold)
                    )
                    if hold:
                        held_canon.append((x, g, y))
                    else:
                        obs_canon.append((x, g, y))
        if not _is_weakly_connected(group.N, obs_canon):
            continue
        obs_keys = {(x, g) for x, g, _y in obs_canon}
        cand_strict: List[Tuple[int, Tuple[int, ...], int]] = []
        for a in range(N1):
            for b in range(N2):
                x = a * N2 + b
                for g1 in range(M1):
                    for g2 in range(M1, M1 + M2):
                        y12 = _apply_word(group.action_table, x, (g1, g2))
                        y21 = _apply_word(group.action_table, x, (g2, g1))
                        if (
                            _path_has_missing_hop(obs_keys, group.action_table, x, (g1, g2))
                            and _path_has_missing_hop(obs_keys, group.action_table, x, (g2, g1))
                        ):
                            cand_strict.append((x, (g1, g2), y12))
                            cand_strict.append((x, (g2, g1), y21))
        if len(cand_strict) >= 24:
            chosen_obs = obs_canon
            chosen_held = held_canon
            strict_cross = cand_strict
            break

    if not chosen_obs:
        raise RuntimeError(f"Failed to sample G2 composite world for {group.name} seed={seed}")

    rng_b = np.random.default_rng(seed * 313 + 42)
    N, M = group.N, group.M
    state_perm = rng_b.permutation(N)
    gen_perm = rng_b.permutation(M)

    true_action = np.empty((N, M), dtype=np.int64)
    for x in range(N):
        bx = int(state_perm[x])
        for g in range(M):
            true_action[bx, int(gen_perm[g])] = int(state_perm[int(group.action_table[x, g])])

    rng_shuf = np.random.default_rng(seed * 617 + 91)
    blinded_edges = [(int(state_perm[x]), int(gen_perm[g]), int(state_perm[y])) for x, g, y in chosen_obs]
    order = rng_shuf.permutation(len(blinded_edges))
    src = np.array([blinded_edges[int(i)][0] for i in order], dtype=np.int64)
    gen = np.array([blinded_edges[int(i)][1] for i in order], dtype=np.int64)
    dst = np.array([blinded_edges[int(i)][2] for i in order], dtype=np.int64)

    held_q = [(int(state_perm[x]), (int(gen_perm[g]),), int(state_perm[y])) for x, g, y in chosen_held]
    cross_q = [
        (int(state_perm[x]), tuple(int(gen_perm[g]) for g in w), int(state_perm[y]))
        for x, w, y in strict_cross
    ]
    cross_pairs = [
        (min(int(gen_perm[g1]), int(gen_perm[g2])), max(int(gen_perm[g1]), int(gen_perm[g2])))
        for g1 in range(M1) for g2 in range(M1, M1 + M2)
    ]

    return CompositeWorld(
        world_id=world_id,
        gate=gate,
        split=split,
        seed=seed,
        group_name=group.name,
        N=N,
        M=M,
        r_embed=r_embed,
        src=src,
        gen=gen,
        dst=dst,
        true_action=true_action,
        noncomm_gen_pairs=_noncommuting_generator_pairs(true_action),
        cross_gen_pairs=cross_pairs,
        held_atomic_queries=held_q,
        g2_cross_factor_queries=cross_q,
        metadata={
            "N1": N1, "N2": N2, "M1": M1, "M2": M2,
            "n_obs_clean": len(src),
            "n_held_atomic": len(held_q),
            "n_g2_cross_factor": len(cross_q),
            "held_atomic_sha256": _sha256_json(held_q),
            "true_action_sha256": _sha256_json(true_action.tolist()),
        },
    )


def _shuffle_labeled_edges(
    clean_edges: List[Tuple[int, int, int]],
    bad_edges: List[Tuple[int, int, int]],
    seed: int,
) -> Tuple[List[Tuple[int, int, int]], np.ndarray]:
    """Randomly interleave clean and contradictory/lingering edges so edge order leaks ZERO signal."""
    tagged = [(e, False) for e in clean_edges] + [(e, True) for e in bad_edges]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tagged))
    edges = [tagged[int(i)][0] for i in order]
    flags = np.array([tagged[int(i)][1] for i in order], dtype=bool)
    return edges, flags


def make_streaming_growth_poison_world(
    *,
    world_id: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
) -> StreamingWorld:
    """Gate 3 world: 3 clean growth ticks (50% -> 75% -> 100%) + unannounced ~26% poisoning tick."""
    law = _build_blinded_law_snapshot(group, seed, holdout_frac=0.30, corrupt_frac=0.26)
    n_obs = len(law.obs_clean)
    n1 = max(group.N, int(round(0.50 * n_obs)))
    n2 = max(n1 + 1, int(round(0.75 * n_obs)))
    t1_edges, t1_f = _shuffle_labeled_edges(law.obs_clean[:n1], [], seed * 17 + 1)
    t2_edges, t2_f = _shuffle_labeled_edges(law.obs_clean[:n2], [], seed * 17 + 2)
    t3_edges, t3_f = _shuffle_labeled_edges(law.obs_clean, [], seed * 17 + 3)
    t4_edges, t4_f = _shuffle_labeled_edges(law.obs_clean, law.obs_corrupt, seed * 17 + 4)
    return StreamingWorld(
        world_id=world_id,
        gate="gate3_streaming_poison",
        split=split,
        seed=seed,
        group_name=group.name,
        N=group.N,
        M=group.M,
        r_embed=r_embed,
        ticks=[
            ("T1_clean50", t1_edges, t1_f),
            ("T2_clean75", t2_edges, t2_f),
            ("T3_clean100", t3_edges, t3_f),
            ("T4_poison26", t4_edges, t4_f),
        ],
        law_old=law,
        law_new=None,
        metadata={
            "n_t1": len(t1_edges),
            "n_t2": len(t2_edges),
            "n_t3": len(t3_edges),
            "n_t4": len(t4_edges),
            "n_corrupt_t4": len(law.obs_corrupt),
            "corrupt_frac_t4": float(len(law.obs_corrupt)) / float(len(t4_edges)),
            **law.metadata,
        },
    )


def make_stability_plasticity_world(
    *,
    world_id: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
) -> StreamingWorld:
    """Gate 4 world: A_clean -> B_25%poison -> C1_75%new+25%old -> C2_100%new.

    `law_new` uses an independent deterministic seed (`seed + 50_000`, strictly inside the same
    DEV or SEALED 100k seed band!) producing an independent non-Abelian group action on the same
    N states and M generators. In Phase C1, the 25% lingering `law_old` edges are chosen strictly
    from `law_old.obs_clean` (hence carrying strong pre-existing living couplings from Phase B),
    while 100% of `law_new.obs_clean` constitutes the coherent 75% majority.
    """
    law_old = _build_blinded_law_snapshot(group, seed, holdout_frac=0.30, corrupt_frac=0.25)
    law_new = _build_blinded_law_snapshot(group, seed + 50_000, holdout_frac=0.30, corrupt_frac=0.25)

    # Ensure lingering old edges do NOT overlap any held-out atomic key of law_new
    held_new_keys = {(x, word[0]) for (x, word, _y) in law_new.held_atomic_queries}
    new_clean_set = set(law_new.obs_clean)
    old_candidates = [
        e for e in law_old.obs_clean
        if (e[0], e[1]) not in held_new_keys and e not in new_clean_set
    ]
    n_linger_target = max(1, int(round(len(law_new.obs_clean) * 0.25 / 0.75)))
    n_linger = min(n_linger_target, len(old_candidates))
    old_linger = old_candidates[:n_linger]

    ta_e, ta_f = _shuffle_labeled_edges(law_old.obs_clean, [], seed * 23 + 1)
    tb_e, tb_f = _shuffle_labeled_edges(law_old.obs_clean, law_old.obs_corrupt, seed * 23 + 2)
    tc1_e, tc1_f = _shuffle_labeled_edges(law_new.obs_clean, old_linger, seed * 23 + 3)
    tc2_e, tc2_f = _shuffle_labeled_edges(law_new.obs_clean, [], seed * 23 + 4)

    # Equal-turnover 75% incoherent corruption control forked from Phase B:
    # Constructed directly from `law_new.obs_clean`'s EXACT (x, g) key roster, preserving exact
    # key multiplicities (zero conflicting majority destinations), exact `old_linger` set, and
    # exact Phase B recurring-triple retention (identical `K_mem` inheritance). Only fresh
    # non-retained destinations are randomized to non-old-law, non-new-law, non-Phase-B targets.
    rng_inc = np.random.default_rng(seed * 1597 + 103)
    b_edge_set = set(tb_e)
    old_linger_set = set(old_linger)
    b_targets_by_key: Dict[Tuple[int, int], set] = {}
    for ex, eg, ey in b_edge_set:
        b_targets_by_key.setdefault((ex, eg), set()).add(ey)
    linger_targets_by_key: Dict[Tuple[int, int], set] = {}
    for ex, eg, ey in old_linger_set:
        linger_targets_by_key.setdefault((ex, eg), set()).add(ey)

    incoh_edges: List[Tuple[int, int, int]] = []
    for x, g, y_new in law_new.obs_clean:
        if (x, g, y_new) in b_edge_set:
            incoh_edges.append((x, g, y_new))
        else:
            forbidden = (
                {int(y_new), int(law_old.true_action[x, g])}
                | b_targets_by_key.get((x, g), set())
                | linger_targets_by_key.get((x, g), set())
            )
            cands = [y for y in range(group.N) if y not in forbidden]
            if not cands:
                strict_forb = b_targets_by_key.get((x, g), set()) | linger_targets_by_key.get((x, g), set())
                cands = [y for y in range(group.N) if y not in strict_forb]
            if not cands:
                raise ValueError(f"No valid fresh incoherent destination for {world_id} key=({x},{g})")
            y_rand = int(cands[int(rng_inc.integers(0, len(cands)))])
            incoh_edges.append((x, g, y_rand))
    tinc_e, tinc_f = _shuffle_labeled_edges(old_linger, incoh_edges, seed * 23 + 5)

    # Cumulative exact-triple history across ALL ticks A, B, C1, C2
    hist_old_keys = {(x, g) for (x, g, _y) in law_old.obs_clean} | {
        (x, g) for (x, g, _y) in law_old.obs_corrupt
    }
    hist_old_triples = set(law_old.obs_clean) | set(law_old.obs_corrupt)
    cum_triples = hist_old_triples | set(law_new.obs_clean) | set(old_linger)

    new_held_keys_in_old = sum(
        1 for (x, w, _y) in law_new.held_atomic_queries if (x, w[0]) in hist_old_keys
    )
    new_held_triples_in_old = sum(
        1 for (x, w, y) in law_new.held_atomic_queries if (x, w[0], y) in hist_old_triples
    )

    # Enforce strict cumulative-history disjointness on all 100 Gate 4 new-law 4-hop queries
    def _has_unseen_triple(x0: int, word: Tuple[int, ...]) -> bool:
        cur = int(x0)
        for g in reversed(word):
            nxt = int(law_new.true_action[cur, g])
            if (cur, g, nxt) not in cum_triples:
                return True
            cur = nxt
        return False

    new_obs_keys = {(x, g) for (x, g, _y) in law_new.obs_clean}
    rng_q = np.random.default_rng((seed + 50_000) * 829 + 73)
    strict_cum_4hop: List[Tuple[int, Tuple[int, ...], int]] = []
    for _ in range(40_000):
        if len(strict_cum_4hop) >= 100:
            break
        x = int(rng_q.integers(0, group.N))
        word = tuple(int(v) for v in rng_q.integers(0, group.M, size=4))
        if _path_has_missing_hop(new_obs_keys, law_new.true_action, x, word) and _has_unseen_triple(x, word):
            strict_cum_4hop.append((x, word, _apply_word(law_new.true_action, x, word)))
    if len(strict_cum_4hop) < 100:
        raise RuntimeError(f"Failed to sample 100 cumulative-disjoint 4-hop queries for {world_id}")
    law_new.unseen_4hop_queries = strict_cum_4hop
    cum_covered_4hop = sum(1 for (x, w, _y) in law_new.unseen_4hop_queries if not _has_unseen_triple(x, w))

    return StreamingWorld(
        world_id=world_id,
        gate="gate4_stability_plasticity",
        split=split,
        seed=seed,
        group_name=group.name,
        N=group.N,
        M=group.M,
        r_embed=r_embed,
        ticks=[
            ("A_clean_old", ta_e, ta_f),
            ("B_poison25_old", tb_e, tb_f),
            ("C1_75new_25old", tc1_e, tc1_f),
            ("C2_clean_new", tc2_e, tc2_f),
        ],
        law_old=law_old,
        law_new=law_new,
        incoherent_ctrl_tick=("C1_incoherent75", tinc_e, tinc_f),
        metadata={
            "law_new_seed": seed + 50_000,
            "n_old_clean": len(law_old.obs_clean),
            "n_old_corrupt": len(law_old.obs_corrupt),
            "n_new_clean": len(law_new.obs_clean),
            "n_old_linger_c1": len(old_linger),
            "old_linger_frac_c1": float(len(old_linger)) / float(len(tc1_e)),
            "n_incoherent_ctrl_c1": len(incoh_edges),
            "new_held_keys_in_old_history": int(new_held_keys_in_old),
            "new_held_exact_triples_in_old_history": int(new_held_triples_in_old),
            "new_4hop_cumulative_exact_covered": int(cum_covered_4hop),
            "old_true_action_sha256": law_old.metadata["true_action_sha256"],
            "new_true_action_sha256": law_new.metadata["true_action_sha256"],
        },
    )


# ---------------------------------------------------------------------------
# Pure Metadata Seed Schedule & Full Suite Constructors (Disjoint DEV vs SEALED)
# ---------------------------------------------------------------------------

def _seed_base(split: str) -> int:
    if split == "dev":
        return DEV_SEED_LO
    if split == "sealed":
        return SEALED_SEED_LO
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed'")


def get_suite_seed_schedule(split: str) -> List[Dict[str, object]]:
    """Pure metadata seed schedule (ZERO graphs/permutations/queries materialized)."""
    base = _seed_base(split)
    schedule: List[Dict[str, object]] = []

    # Gate 1: 4 chiral-locking trajectory worlds
    g1_specs = [("S_3xD_5", 5), ("S_3xD_5", 5), ("S_3xD_6", 5), ("S_3xD_6", 5)]
    for idx, (gname, r_dim) in enumerate(g1_specs):
        schedule.append({
            "world_id": f"G1_{gname}_{idx}",
            "gate": "gate1_formal_and_chiral_traj",
            "split": split,
            "seed": base + 100 + idx,
            "group_name": gname,
            "r_embed": r_dim,
        })

    # Gate 2: 12 hard composite G2 worlds (3 replicates x 4 product families)
    g2_specs = [
        ("S_3xD_5", 5), ("S_3xD_5", 5), ("S_3xD_5", 5),
        ("D_4xD_5", 6), ("D_4xD_5", 6), ("D_4xD_5", 6),
        ("S_3xD_6", 5), ("S_3xD_6", 5), ("S_3xD_6", 5),
        ("D_4xD_6", 6), ("D_4xD_6", 6), ("D_4xD_6", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g2_specs):
        schedule.append({
            "world_id": f"G2_{gname}_{idx}",
            "gate": "gate2_chiral_unknotting",
            "split": split,
            "seed": base + 200 + idx,
            "group_name": gname,
            "r_embed": r_dim,
        })

    # Gate 3: 8 online streaming growth + mid-stream poisoning worlds
    g3_specs = [
        ("A_4", 3), ("A_4", 3),
        ("S_4", 3), ("S_4", 3),
        ("S_3xS_3", 6), ("S_3xS_3", 6),
        ("S_3xD_4", 6), ("S_3xD_4", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g3_specs):
        schedule.append({
            "world_id": f"G3_{gname}_{idx}",
            "gate": "gate3_streaming_poison",
            "split": split,
            "seed": base + 300 + idx,
            "group_name": gname,
            "r_embed": r_dim,
        })

    # Gate 4: 8 autonomous stability-plasticity worlds (secondary law uses seed + 50_000 in same split band!)
    g4_specs = [
        ("A_4", 3), ("A_4", 3),
        ("S_4", 3), ("S_4", 3),
        ("S_3xS_3", 6), ("S_3xS_3", 6),
        ("S_3xD_4", 6), ("S_3xD_4", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g4_specs):
        schedule.append({
            "world_id": f"G4_{gname}_{idx}",
            "gate": "gate4_stability_plasticity",
            "split": split,
            "seed": base + 400 + idx,
            "secondary_seed": base + 50_400 + idx,
            "group_name": gname,
            "r_embed": r_dim,
        })

    return schedule


def build_suite_worlds(split: str) -> Tuple[List[CompositeWorld], List[StreamingWorld]]:
    """Materialize all 32 evaluation worlds for `split` ('dev' or 'sealed')."""
    cat = get_group_catalog()
    schedule = get_suite_seed_schedule(split)
    comp_worlds: List[CompositeWorld] = []
    stream_worlds: List[StreamingWorld] = []

    for item in schedule:
        gate = str(item["gate"])
        wid = str(item["world_id"])
        seed = int(item["seed"])
        grp = cat[str(item["group_name"])]
        r_dim = int(item["r_embed"])
        if gate in {"gate1_formal_and_chiral_traj", "gate2_chiral_unknotting"}:
            comp_worlds.append(
                make_g2_composite_world(
                    world_id=wid, gate=gate, split=split, seed=seed, group=grp, r_embed=r_dim
                )
            )
        elif gate == "gate3_streaming_poison":
            stream_worlds.append(
                make_streaming_growth_poison_world(
                    world_id=wid, split=split, seed=seed, group=grp, r_embed=r_dim
                )
            )
        elif gate == "gate4_stability_plasticity":
            stream_worlds.append(
                make_stability_plasticity_world(
                    world_id=wid, split=split, seed=seed, group=grp, r_embed=r_dim
                )
            )
        else:
            raise ValueError(f"Unknown gate {gate!r}")

    return comp_worlds, stream_worlds

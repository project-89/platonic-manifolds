"""Finite Non-Abelian Group, Over-Expanded Replacement, Partial Factor, & Non-Isomorphic
Cross-Group Streaming World Generator for Experiment NA-3.

Enforces strictly disjoint seed splits with ZERO overlap with NA-1 (`[7.1M, 7.3M)`) and
NA-2 (`[8.1M, 8.3M)`):
- NA-3 DEV seeds:    [9,100,000, 9,200,000)
- NA-3 SEALED seeds: [9,200,000, 9,300,000)

Suite structure (36 unique evaluation worlds per split across 5 pre-registered gates):
- Gate 1 (`gate1_formal_and_dim_sweep`, 4 worlds): `S_3 x S_3 (r=6)` x2, `S_3 x D_4 (r=6)` x2
  under 18% non-duplicate replacement corruption across dimensional sweep `k = 0, 4, N//2 - r`.
- Gate 2 (`gate2_expansion_isolator`, 8 worlds): `S_3 x D_5 (r=5)` x2, `D_4 x D_5 (r=6)` x2,
  `S_3 x D_6 (r=5)` x2, `D_4 x D_6 (r=6)` x2 clean hard G2 disjoint-quadrant composites (`k = 4`).
- Gate 3 (`gate3_compactification_isolator`, 8 worlds): `S_3 x S_3 (6 -> 18/36)` x4,
  `S_3 x D_4 (6 -> 24/48)` x4 under 18% non-duplicate replacement corruption (`r_lift = N // 2`).
- Gate 4 (`gate4_partial_factor_quarantine`, 8 worlds): `S_3 x S_3`, `S_3 x D_4`, `S_3 x D_5`,
  `D_4 x D_4` (x2 each, `r = 6`) — Phase A clean -> forked matched `B1_targeted_poison` (50%
  structure-preserving Factor-2 poisoning, Factor 1 100% intact) vs `B2_partial_shift` (coherent
  partial Factor-2 shift + lingering old Factor-2).
- Gate 5 (`gate5_crossgroup_streaming`, 8 worlds): All 6 ordered strictly non-isomorphic pairs of
  `{S_4, A_4 x Z_2, D_12}` (order 24, `M = 3`, `r = 5`) + 2 extra replicate pairs — continuous
  `A_clean_old -> B_poison25_old -> C1_75new_25old -> C2_clean_new` + matched `C1_incoherent75`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import permutations
import json
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


DEV_SEED_LO = 9_100_000
DEV_SEED_HI = 9_200_000
SEALED_SEED_LO = 9_200_000
SEALED_SEED_HI = 9_300_000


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
    """One blinded G2 disjoint-quadrant composite world (Gate 2 Expansion Isolator)."""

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
class ReplacementWorld:
    """One blinded non-duplicate replacement-corrupted composite world (Gates 1 & 3)."""

    world_id: str
    gate: str
    split: str
    seed: int
    group_name: str
    N: int
    M: int
    r_embed: int
    r_lift_target: int
    src: np.ndarray
    gen: np.ndarray
    dst: np.ndarray
    is_corrupt: np.ndarray
    true_action: np.ndarray
    held_atomic_queries: List[Tuple[int, Tuple[int, ...], int]]
    unseen_4hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    metadata: Dict[str, object]


@dataclass
class PartialFactorWorld:
    """One blinded partial-factor quarantine & shift world (Gate 4)."""

    world_id: str
    gate: str
    split: str
    seed: int
    group_name: str
    N: int
    M: int
    r_embed: int
    f1_gens: Tuple[int, ...]
    f2_gens: Tuple[int, ...]
    tick_A: Tuple[str, List[Tuple[int, int, int]], np.ndarray]
    tick_B1_poison: Tuple[str, List[Tuple[int, int, int]], np.ndarray]
    tick_B2_shift: Tuple[str, List[Tuple[int, int, int]], np.ndarray]
    q_f1_atomic: List[Tuple[int, Tuple[int, ...], int]]
    q_f2_new_atomic: List[Tuple[int, Tuple[int, ...], int]]
    true_action_old: np.ndarray
    true_action_new: np.ndarray
    metadata: Dict[str, object]


@dataclass
class LawSnapshot:
    """One blinded finite-group law snapshot with observed edges, outliers, and strict queries."""

    true_action: np.ndarray
    obs_clean: List[Tuple[int, int, int]]
    obs_corrupt: List[Tuple[int, int, int]]
    held_atomic_queries: List[Tuple[int, Tuple[int, ...], int]]
    noncomm_2hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    unseen_4hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    metadata: Dict[str, object]


@dataclass
class CrossGroupStreamingWorld:
    """One strictly non-isomorphic cross-group streaming world (Gate 5)."""

    world_id: str
    gate: str
    split: str
    seed: int
    group_old_name: str
    group_new_name: str
    N: int
    M: int
    r_embed: int
    ticks: List[Tuple[str, List[Tuple[int, int, int]], np.ndarray]]
    incoherent_ctrl_tick: Tuple[str, List[Tuple[int, int, int]], np.ndarray]
    law_old: LawSnapshot
    law_new: LawSnapshot
    metadata: Dict[str, object]


# ---------------------------------------------------------------------------
# Exact Finite Non-Abelian Group Builders & Structural Invariants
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


def make_Z2() -> FiniteGroupSpec:
    return _build_from_elements("Z_2", [0, 1], lambda a, b: (a + b) % 2, [1])


def make_Dn(n: int, *, three_gen: bool = False) -> FiniteGroupSpec:
    els = [(k, f) for f in (0, 1) for k in range(n)]

    def mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        k1, f1 = a
        k2, f2 = b
        if f1 == 0:
            return ((k1 + k2) % n, f2)
        return ((k1 - k2) % n, 1 - f2)

    gens = [(1, 0), (0, 1), (1, 1)] if three_gen else [(1, 0), (0, 1)]
    return _build_from_elements(f"D_{n}", els, mul, gens)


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


def compute_group_invariants(group: FiniteGroupSpec) -> Dict[str, int]:
    """Compute exact finite-group invariants matching Lean Theorem 3."""
    mt = group.mul_table
    N = group.N
    ident = next(i for i in range(N) if np.all(mt[i] == np.arange(N)))
    center = sum(1 for a in range(N) if all(mt[a, b] == mt[b, a] for b in range(N)))

    def elem_order(a: int) -> int:
        cur = a
        k = 1
        while cur != ident:
            cur = int(mt[cur, a])
            k += 1
        return k

    orders = [elem_order(a) for a in range(N)]
    # Verify exact closure under generators
    reached = {ident}
    frontier = [ident]
    while frontier:
        u = frontier.pop()
        for g in group.gen_indices:
            v = int(mt[g, u])
            if v not in reached:
                reached.add(v)
                frontier.append(v)
    return {
        "order": int(N),
        "M": int(group.M),
        "closure_card": int(len(reached)),
        "center_card": int(center),
        "involution_count": int(sum(1 for o in orders if o == 2)),
        "order4_count": int(sum(1 for o in orders if o == 4)),
        "order12_count": int(sum(1 for o in orders if o == 12)),
    }


def get_group_catalog() -> Dict[str, FiniteGroupSpec]:
    s3 = make_Sn(3, [(1, 0, 2), (1, 2, 0)], name="S_3")
    d4 = make_Dn(4)
    d5 = make_Dn(5)
    d6 = make_Dn(6)
    z2 = make_Z2()
    # Exact order-24 triple matching Lean Theorem 3 (`s4Gen0..2`, `a4z2Gen0..2`, `d12Gen0..2`)
    s4_3g = make_Sn(4, [(1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)], name="S_4")
    a4_2g = make_An(4, [(1, 2, 0, 3), (1, 0, 3, 2)], name="A_4")
    a4z2 = make_direct_product(a4_2g, z2)
    d12_3g = make_Dn(12, three_gen=True)
    return {
        "S_3": s3,
        "D_4": d4,
        "D_5": d5,
        "D_6": d6,
        "S_4": s4_3g,
        "A_4xZ_2": a4z2,
        "D_12": d12_3g,
        "S_3xS_3": make_direct_product(s3, s3),
        "S_3xD_4": make_direct_product(s3, d4),
        "S_3xD_5": make_direct_product(s3, d5),
        "D_4xD_4": make_direct_product(d4, d4),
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


def _sample_connected_sparse_split(
    group: FiniteGroupSpec,
    seed: int,
    holdout_frac: float = 0.28,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    rng = np.random.default_rng(seed * 997 + 13)
    n_hold_per_gen = max(1, int(round(holdout_frac * group.N)))
    noncomm_pairs = _noncommuting_generator_pairs(group.action_table)

    for _ in range(500):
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
    idx = rng.choice(len(pool), size=n_corrupt, replace=False)
    return [pool[int(i)] for i in idx]


def _build_blinded_law_snapshot(
    group: FiniteGroupSpec,
    seed: int,
    *,
    holdout_frac: float = 0.28,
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
    for _ in range(30_000):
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


# ---------------------------------------------------------------------------
# Gate 2: Clean Hard G2 Disjoint-Quadrant Composite Builder (Expansion Isolator)
# ---------------------------------------------------------------------------

def make_g2_composite_world(
    *,
    world_id: str,
    gate: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
) -> CompositeWorld:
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


# ---------------------------------------------------------------------------
# Gates 1 & 3: Non-Duplicate 18% Replacement-Corruption World (Compactification Isolator)
# ---------------------------------------------------------------------------

def make_replacement_corruption_world(
    *,
    world_id: str,
    gate: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
    r_lift_target: int,
    holdout_frac: float = 0.25,
    replace_frac: float = 0.18,
) -> ReplacementWorld:
    """Build a blinded sparse world with 18% in-place non-duplicate replacement corruption.

    ZERO duplicate keys `(x, g)`: every observed key appears AT MOST ONCE, so an over-expanded
    `Stay-Lifted` lattice (`r_lift = N // 2`) can absorb replacement outliers into its extra
    dimensions (Lean Theorem 1) instead of hitting a same-key Cauchy-Schwarz conflict.
    Zero held-out atomic keys are ever observed or corrupted.
    """
    law = _build_blinded_law_snapshot(group, seed, holdout_frac=holdout_frac, corrupt_frac=0.05)
    rng = np.random.default_rng(seed * 331 + 9)
    obs = list(law.obs_clean)
    n_rep = max(1, int(round(replace_frac * len(obs))))
    rep_idx = set(rng.choice(len(obs), size=n_rep, replace=False).tolist())

    edges: List[Tuple[int, int, int]] = []
    flags: List[bool] = []
    for i, (x, g, y_true) in enumerate(obs):
        if i in rep_idx:
            cands = [yb for yb in range(group.N) if yb != y_true]
            y_bad = int(cands[int(rng.integers(0, len(cands)))])
            edges.append((x, g, y_bad))
            flags.append(True)
        else:
            edges.append((x, g, y_true))
            flags.append(False)

    # Verify strictly zero duplicate keys (x, g)
    seen_keys = [(x, g) for x, g, _y in edges]
    if len(set(seen_keys)) != len(seen_keys):
        raise RuntimeError(f"Duplicate (x, g) keys detected in {world_id}")

    src = np.array([e[0] for e in edges], dtype=np.int64)
    gen = np.array([e[1] for e in edges], dtype=np.int64)
    dst = np.array([e[2] for e in edges], dtype=np.int64)
    is_corrupt = np.array(flags, dtype=bool)

    # Sample 100 strict 4-hop queries that fail path-chaining on BOTH the true clean graph AND the
    # actual observed (corrupted) transition table, guaranteeing direct_lookup == 0.0% identically.
    obs_table = np.full((group.N, group.M), -1, dtype=np.int64)
    for x, g, y in edges:
        obs_table[x, g] = y
    obs_keys = set(seen_keys)

    def _obs_chain_hits_missing(x0: int, word: Tuple[int, ...]) -> bool:
        cur = int(x0)
        for g in reversed(word):
            cur = int(obs_table[cur, g])
            if cur < 0:
                return True
        return False

    rng_q4 = np.random.default_rng(seed * 829 + 193)
    strict_4hop: List[Tuple[int, Tuple[int, ...], int]] = []
    for _ in range(40_000):
        if len(strict_4hop) >= 100:
            break
        x = int(rng_q4.integers(0, group.N))
        word = tuple(int(v) for v in rng_q4.integers(0, group.M, size=4))
        if _path_has_missing_hop(obs_keys, law.true_action, x, word) and _obs_chain_hits_missing(x, word):
            strict_4hop.append((x, word, _apply_word(law.true_action, x, word)))
    if len(strict_4hop) < 100:
        raise RuntimeError(f"Failed to sample 100 strict lookup-unanswerable 4-hop queries for {world_id}")

    return ReplacementWorld(
        world_id=world_id,
        gate=gate,
        split=split,
        seed=seed,
        group_name=group.name,
        N=group.N,
        M=group.M,
        r_embed=r_embed,
        r_lift_target=r_lift_target,
        src=src,
        gen=gen,
        dst=dst,
        is_corrupt=is_corrupt,
        true_action=law.true_action,
        held_atomic_queries=law.held_atomic_queries,
        unseen_4hop_queries=strict_4hop,
        metadata={
            "n_obs_total": len(edges),
            "n_clean": int(np.sum(~is_corrupt)),
            "n_replaced": int(np.sum(is_corrupt)),
            "replace_frac_actual": float(np.mean(is_corrupt)),
            "r_lift_target": int(r_lift_target),
            "r_lift_over_N": float(r_lift_target) / float(group.N),
            "n_duplicate_keys": 0,
            "n_held_atomic": len(law.held_atomic_queries),
            "n_unseen_4hop": len(strict_4hop),
            "true_action_sha256": law.metadata["true_action_sha256"],
        },
    )


# ---------------------------------------------------------------------------
# Gate 4: Structure-Preserving Targeted Factor Poisoning & Partial Factor Shift
# ---------------------------------------------------------------------------

def make_partial_factor_world(
    *,
    world_id: str,
    split: str,
    seed: int,
    f1: FiniteGroupSpec,
    f2: FiniteGroupSpec,
    r_embed: int,
) -> PartialFactorWorld:
    """Build a direct-product G_1 x G_2 world where Phase A -> forked B1_targeted_poison vs B2_partial_shift.

    - Factor 1 (`f1`, generators `f1_gens`) is 100% IDENTICAL across Phase A, B1, and B2.
    - In `B2_partial_shift`, Factor 2 (`f2`, generators `f2_gens`) undergoes a coherent derangement
      relabeling `G_2 -> G_2'` (~75% coherent new Factor-2 edges + ~25% lingering old Factor-2 edges).
    - In `B1_targeted_poison`, the exact Factor-2 key roster of `obs_f2_new` is replaced by random
      incoherent targets (50% structure-preserving targeted Factor-2 poisoning!), matching `B2` on:
      (1) exact total edge count, (2) exact `obs_f1` + `ling_f2` edges, (3) exact `(x, g)` key
      roster and multiplicities, and (4) exact Phase-A recurring-triple retention (`K_mem` match!).
    - Strict cumulative-history disjointness: 0/len(q_f1) and 0/len(q_f2_new) exact triples appear
      in Phase A, B1, or B2.
    """
    n1, n2 = f1.N, f2.N
    N = n1 * n2
    M = f1.M + f2.M
    rng = np.random.default_rng(seed * 733 + 19)
    perm_all = rng.permutation(N)
    gen_perm = rng.permutation(M)

    def build_act(
        remap_f2: bool,
        p2: Optional[np.ndarray] = None,
        inv_p: Optional[np.ndarray] = None,
        g2_sw: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        act = np.empty((N, M), dtype=np.int64)
        for i1 in range(n1):
            for i2 in range(n2):
                bx = int(perm_all[i1 * n2 + i2])
                for k in range(f1.M):
                    ni1 = int(f1.action_table[i1, k])
                    act[bx, int(gen_perm[k])] = int(perm_all[ni1 * n2 + i2])
                for k in range(f2.M):
                    if remap_f2:
                        assert p2 is not None and inv_p is not None and g2_sw is not None
                        ni2 = int(inv_p[int(f2.action_table[int(p2[i2]), int(g2_sw[k])])])
                    else:
                        ni2 = int(f2.action_table[i2, k])
                    act[bx, int(gen_perm[f1.M + k])] = int(perm_all[i1 * n2 + ni2])
        return act

    act_old = build_act(False)
    f1_gens = tuple(sorted(int(gen_perm[k]) for k in range(f1.M)))
    f2_gens = tuple(sorted(int(gen_perm[f1.M + k]) for k in range(f2.M)))
    f1_set = set(f1_gens)

    # Sample a derangement on Factor 2 that GENUINELY changes the Factor-2 action table
    # (rejecting right-multiplication automorphisms that commute with left Cayley multiplication!).
    min_f2_changes = max(1, (N * f2.M) // 4)
    act_new = act_old
    for _relabel_try in range(200):
        while True:
            p2_new = rng.permutation(n2)
            if np.all(p2_new != np.arange(n2)):
                break
        inv_p2 = np.argsort(p2_new)
        g2_swap = rng.permutation(f2.M)
        cand_act = build_act(True, p2_new, inv_p2, g2_swap)
        n_changed_f2 = int(np.sum(cand_act[:, list(f2_gens)] != act_old[:, list(f2_gens)]))
        if n_changed_f2 >= min_f2_changes:
            act_new = cand_act
            break
    else:
        raise RuntimeError(f"Failed to sample non-null Factor-2 relabeling for {world_id} seed={seed}")

    rng_s = np.random.default_rng(seed * 911 + 7)
    obs_f1: List[Tuple[int, int, int]] = []
    obs_f2_old: List[Tuple[int, int, int]] = []
    obs_f2_new: List[Tuple[int, int, int]] = []
    held_f1: List[Tuple[int, int, int]] = []
    held_f2_new: List[Tuple[int, int, int]] = []

    for _attempt in range(200):
        obs_f1, obs_f2_old, obs_f2_new, held_f1, held_f2_new = [], [], [], [], []
        for x in range(N):
            for g in range(M):
                keep = bool(rng_s.random() < 0.72)
                if g in f1_set:
                    e = (x, g, int(act_old[x, g]))
                    (obs_f1 if keep else held_f1).append(e)
                else:
                    if keep:
                        obs_f2_old.append((x, g, int(act_old[x, g])))
                        obs_f2_new.append((x, g, int(act_new[x, g])))
                    else:
                        held_f2_new.append((x, g, int(act_new[x, g])))
        if (
            _is_weakly_connected(N, obs_f1 + obs_f2_old)
            and _is_weakly_connected(N, obs_f1 + obs_f2_new)
            and len(held_f1) >= 12
            and len(held_f2_new) >= 12
            and any(e_new != e_old for e_new, e_old in zip(obs_f2_new, obs_f2_old))
        ):
            break
    else:
        raise RuntimeError(f"Failed to sample connected partial-factor split for {world_id}")

    held_f2_keys = {(x, g) for x, g, _y in held_f2_new}
    f2_new_set = set(obs_f2_new)
    n_ling = max(1, len(obs_f2_new) // 3)
    ling_cands = [e for e in obs_f2_old if (e[0], e[1]) not in held_f2_keys and e not in f2_new_set]
    ling_f2 = ling_cands[:n_ling]

    ta_e, ta_f = _shuffle_labeled_edges(obs_f1 + obs_f2_old, [], seed * 31 + 1)
    tb2_e, tb2_f = _shuffle_labeled_edges(obs_f1 + obs_f2_new, ling_f2, seed * 31 + 2)

    # Exact key-roster, zero-duplicate-majority, Phase-A-retention-matched targeted Factor-2 poisoning
    a_edge_set = set(ta_e)
    ling_set = set(ling_f2)
    a_targets_by_key: Dict[Tuple[int, int], set] = {}
    for ex, eg, ey in a_edge_set:
        a_targets_by_key.setdefault((ex, eg), set()).add(ey)
    ling_targets_by_key: Dict[Tuple[int, int], set] = {}
    for ex, eg, ey in ling_set:
        ling_targets_by_key.setdefault((ex, eg), set()).add(ey)

    rng_p = np.random.default_rng(seed * 1597 + 103)
    f2_incoh_retained: List[Tuple[int, int, int]] = []
    f2_incoh_corrupt: List[Tuple[int, int, int]] = []
    for x, g, y_new in obs_f2_new:
        if (x, g, y_new) in a_edge_set:
            # Recurring Phase-A triple is genuinely valid under `act_old`; keep in clean set!
            f2_incoh_retained.append((x, g, y_new))
        else:
            forb = (
                {int(y_new), int(act_old[x, g])}
                | a_targets_by_key.get((x, g), set())
                | ling_targets_by_key.get((x, g), set())
            )
            cands = [y for y in range(N) if y not in forb]
            if not cands:
                strict_forb = (
                    {int(act_old[x, g])}
                    | a_targets_by_key.get((x, g), set())
                    | ling_targets_by_key.get((x, g), set())
                )
                cands = [y for y in range(N) if y not in strict_forb]
            y_bad = int(cands[int(rng_p.integers(0, len(cands)))])
            f2_incoh_corrupt.append((x, g, y_bad))

    if not f2_incoh_corrupt:
        raise RuntimeError(f"Empty Factor-2 corruption mask for {world_id} seed={seed}")

    # Flag True STRICTLY on actually incorrect targets (y != act_old[x, g]); retained Phase-A triples are clean!
    tb1_e, tb1_f = _shuffle_labeled_edges(
        obs_f1 + ling_f2 + f2_incoh_retained, f2_incoh_corrupt, seed * 31 + 3
    )

    # Strict cumulative-history disjoint queries across ALL ticks A, B1, B2
    cum_triples = set(ta_e) | set(tb1_e) | set(tb2_e)
    q_f1_atomic = [(x, (g,), y) for (x, g, y) in held_f1 if (x, g, y) not in cum_triples]
    q_f2_new_atomic = [(x, (g,), y) for (x, g, y) in held_f2_new if (x, g, y) not in cum_triples]
    if len(q_f1_atomic) < 10 or len(q_f2_new_atomic) < 10:
        raise RuntimeError(f"Insufficient cumulative-disjoint queries for {world_id}")

    n_b1_f2_total = len(ling_f2) + len(f2_incoh_retained) + len(f2_incoh_corrupt)
    return PartialFactorWorld(
        world_id=world_id,
        gate="gate4_partial_factor_quarantine",
        split=split,
        seed=seed,
        group_name=f"{f1.name}x{f2.name}",
        N=N,
        M=M,
        r_embed=r_embed,
        f1_gens=f1_gens,
        f2_gens=f2_gens,
        tick_A=("A_clean_old", ta_e, ta_f),
        tick_B1_poison=("B1_targeted_poison", tb1_e, tb1_f),
        tick_B2_shift=("B2_partial_shift", tb2_e, tb2_f),
        q_f1_atomic=q_f1_atomic,
        q_f2_new_atomic=q_f2_new_atomic,
        true_action_old=act_old,
        true_action_new=act_new,
        metadata={
            "n_obs_f1": len(obs_f1),
            "n_obs_f2_old": len(obs_f2_old),
            "n_obs_f2_new": len(obs_f2_new),
            "n_ling_f2": len(ling_f2),
            "n_b1_total": len(tb1_e),
            "n_b2_total": len(tb2_e),
            "n_b1_f2_roster": len(f2_incoh_retained) + len(f2_incoh_corrupt),
            "n_b1_actual_corrupt": len(f2_incoh_corrupt),
            "b1_actual_corrupt_frac_total": float(len(f2_incoh_corrupt)) / float(len(tb1_e)),
            "b1_actual_corrupt_frac_f2": float(len(f2_incoh_corrupt)) / float(n_b1_f2_total),
            "n_f2_retained_in_A_b1": len(f2_incoh_retained),
            "n_f2_retained_in_A_b2": len(f2_incoh_retained),
            "n_q_f1_atomic": len(q_f1_atomic),
            "n_q_f2_new_atomic": len(q_f2_new_atomic),
            "f1_gens": list(f1_gens),
            "f2_gens": list(f2_gens),
            "old_true_action_sha256": _sha256_json(act_old.tolist()),
            "new_true_action_sha256": _sha256_json(act_new.tolist()),
        },
    )


# ---------------------------------------------------------------------------
# Gate 5: Strictly Non-Isomorphic Cross-Group Streaming Crucible
# ---------------------------------------------------------------------------

def make_crossgroup_streaming_world(
    *,
    world_id: str,
    split: str,
    seed: int,
    group_old: FiniteGroupSpec,
    group_new: FiniteGroupSpec,
    r_embed: int,
) -> CrossGroupStreamingWorld:
    """Gate 5 world: A_clean_old -> B_poison25_old -> C1_75new_25old -> C2_clean_new
    between two strictly non-isomorphic order-24, M=3 groups (`S_4`, `A_4 x Z_2`, `D_12`).
    """
    if group_old.N != group_new.N or group_old.M != group_new.M:
        raise ValueError(f"Mismatched order/generators: {group_old.name} vs {group_new.name}")
    if group_old.name == group_new.name:
        raise ValueError(f"Gate 5 requires strictly non-isomorphic distinct groups: {group_old.name}")

    law_old = _build_blinded_law_snapshot(group_old, seed, holdout_frac=0.28, corrupt_frac=0.25)
    law_new = _build_blinded_law_snapshot(group_new, seed + 50_000, holdout_frac=0.28, corrupt_frac=0.25)

    held_new_keys = {(x, word[0]) for (x, word, _y) in law_new.held_atomic_queries}
    new_clean_set = set(law_new.obs_clean)
    old_candidates = [
        e for e in law_old.obs_clean
        if (e[0], e[1]) not in held_new_keys and e not in new_clean_set
    ]
    n_linger_target = max(1, int(round(len(law_new.obs_clean) * 0.25 / 0.75)))
    old_linger = old_candidates[: min(n_linger_target, len(old_candidates))]

    ta_e, ta_f = _shuffle_labeled_edges(law_old.obs_clean, [], seed * 23 + 1)
    tb_e, tb_f = _shuffle_labeled_edges(law_old.obs_clean, law_old.obs_corrupt, seed * 23 + 2)
    tc1_e, tc1_f = _shuffle_labeled_edges(law_new.obs_clean, old_linger, seed * 23 + 3)
    tc2_e, tc2_f = _shuffle_labeled_edges(law_new.obs_clean, [], seed * 23 + 4)

    # Exact key-roster, zero-duplicate-majority, Phase-B-retention-matched 75% incoherent control
    rng_inc = np.random.default_rng(seed * 1597 + 103)
    b_edge_set = set(tb_e)
    old_linger_set = set(old_linger)
    b_targets_by_key: Dict[Tuple[int, int], set] = {}
    for ex, eg, ey in b_edge_set:
        b_targets_by_key.setdefault((ex, eg), set()).add(ey)
    linger_targets_by_key: Dict[Tuple[int, int], set] = {}
    for ex, eg, ey in old_linger_set:
        linger_targets_by_key.setdefault((ex, eg), set()).add(ey)

    incoh_retained: List[Tuple[int, int, int]] = []
    incoh_fresh_corrupt: List[Tuple[int, int, int]] = []
    for x, g, y_new in law_new.obs_clean:
        if (x, g, y_new) in b_edge_set:
            incoh_retained.append((x, g, y_new))
        else:
            forbidden = (
                {int(y_new), int(law_old.true_action[x, g])}
                | b_targets_by_key.get((x, g), set())
                | linger_targets_by_key.get((x, g), set())
            )
            cands = [y for y in range(group_old.N) if y not in forbidden]
            if not cands:
                strict_forb = (
                    {int(law_old.true_action[x, g])}
                    | b_targets_by_key.get((x, g), set())
                    | linger_targets_by_key.get((x, g), set())
                )
                cands = [y for y in range(group_old.N) if y not in strict_forb]
            incoh_fresh_corrupt.append((x, g, int(cands[int(rng_inc.integers(0, len(cands)))])))
    # Flag True strictly on freshly randomized incoherent targets (retained Phase-B triples are kept in False)
    tinc_e, tinc_f = _shuffle_labeled_edges(old_linger + incoh_retained, incoh_fresh_corrupt, seed * 23 + 5)

    # Enforce strict 0/100 cumulative-history exact-triple disjointness on new-group 4-hop queries
    cum_triples = set(ta_e) | set(tb_e) | set(tc1_e) | set(tc2_e)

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
        x = int(rng_q.integers(0, group_new.N))
        word = tuple(int(v) for v in rng_q.integers(0, group_new.M, size=4))
        if _path_has_missing_hop(new_obs_keys, law_new.true_action, x, word) and _has_unseen_triple(x, word):
            strict_cum_4hop.append((x, word, _apply_word(law_new.true_action, x, word)))
    if len(strict_cum_4hop) < 100:
        raise RuntimeError(f"Failed to sample 100 cumulative-disjoint 4-hop queries for {world_id}")
    law_new.unseen_4hop_queries = strict_cum_4hop

    inv_old = compute_group_invariants(group_old)
    inv_new = compute_group_invariants(group_new)
    return CrossGroupStreamingWorld(
        world_id=world_id,
        gate="gate5_crossgroup_streaming",
        split=split,
        seed=seed,
        group_old_name=group_old.name,
        group_new_name=group_new.name,
        N=group_old.N,
        M=group_old.M,
        r_embed=r_embed,
        ticks=[
            ("A_clean_old", ta_e, ta_f),
            ("B_poison25_old", tb_e, tb_f),
            ("C1_75new_25old", tc1_e, tc1_f),
            ("C2_clean_new", tc2_e, tc2_f),
        ],
        incoherent_ctrl_tick=("C1_incoherent75", tinc_e, tinc_f),
        law_old=law_old,
        law_new=law_new,
        metadata={
            "law_new_seed": seed + 50_000,
            "group_old_invariants": inv_old,
            "group_new_invariants": inv_new,
            "n_old_clean": len(law_old.obs_clean),
            "n_old_corrupt": len(law_old.obs_corrupt),
            "n_new_clean": len(law_new.obs_clean),
            "n_old_linger_c1": len(old_linger),
            "old_linger_frac_c1": float(len(old_linger)) / float(len(tc1_e)),
            "n_incoherent_ctrl_c1": len(incoh_retained) + len(incoh_fresh_corrupt),
            "n_incoherent_retained_from_B": len(incoh_retained),
            "n_incoherent_fresh_corrupt": len(incoh_fresh_corrupt),
            "c1_incoh_fresh_corrupt_frac": float(len(incoh_fresh_corrupt)) / float(len(tinc_e)),
            "new_4hop_cumulative_exact_covered": 0,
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

    # Gate 1: 4 dimensional-sweep replacement worlds (k = 0, 4, N//2 - r)
    g1_specs = [("S_3xS_3", 6, 18), ("S_3xS_3", 6, 18), ("S_3xD_4", 6, 24), ("S_3xD_4", 6, 24)]
    for idx, (gname, r_dim, r_lift) in enumerate(g1_specs):
        schedule.append({
            "world_id": f"G1_{gname}_{idx}",
            "gate": "gate1_formal_and_dim_sweep",
            "split": split,
            "seed": base + 100 + idx,
            "group_name": gname,
            "r_embed": r_dim,
            "r_lift_target": r_lift,
        })

    # Gate 2: 8 clean hard G2 composite worlds (Expansion Isolator, k = 4)
    g2_specs = [
        ("S_3xD_5", 5), ("S_3xD_5", 5),
        ("D_4xD_5", 6), ("D_4xD_5", 6),
        ("S_3xD_6", 5), ("S_3xD_6", 5),
        ("D_4xD_6", 6), ("D_4xD_6", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g2_specs):
        schedule.append({
            "world_id": f"G2_{gname}_{idx}",
            "gate": "gate2_expansion_isolator",
            "split": split,
            "seed": base + 200 + idx,
            "group_name": gname,
            "r_embed": r_dim,
        })

    # Gate 3: 8 over-expanded 18% replacement-corrupted worlds (Compactification Isolator, r_lift = N//2)
    g3_specs = [
        ("S_3xS_3", 6, 18), ("S_3xS_3", 6, 18), ("S_3xS_3", 6, 18), ("S_3xS_3", 6, 18),
        ("S_3xD_4", 6, 24), ("S_3xD_4", 6, 24), ("S_3xD_4", 6, 24), ("S_3xD_4", 6, 24),
    ]
    for idx, (gname, r_dim, r_lift) in enumerate(g3_specs):
        schedule.append({
            "world_id": f"G3_{gname}_{idx}",
            "gate": "gate3_compactification_isolator",
            "split": split,
            "seed": base + 300 + idx,
            "group_name": gname,
            "r_embed": r_dim,
            "r_lift_target": r_lift,
        })

    # Gate 4: 8 structure-preserving targeted Factor-2 poisoning & partial factor shift worlds
    g4_specs = [
        ("S_3", "S_3", 6), ("S_3", "S_3", 6),
        ("S_3", "D_4", 6), ("S_3", "D_4", 6),
        ("S_3", "D_5", 6), ("S_3", "D_5", 6),
        ("D_4", "D_4", 6), ("D_4", "D_4", 6),
    ]
    for idx, (f1_name, f2_name, r_dim) in enumerate(g4_specs):
        schedule.append({
            "world_id": f"G4_{f1_name}x{f2_name}_{idx}",
            "gate": "gate4_partial_factor_quarantine",
            "split": split,
            "seed": base + 400 + idx,
            "f1_name": f1_name,
            "f2_name": f2_name,
            "group_name": f"{f1_name}x{f2_name}",
            "r_embed": r_dim,
        })

    # Gate 5: 8 strictly non-isomorphic order-24 cross-group streaming worlds (all 6 ordered pairs + 2)
    g5_specs = [
        ("S_4", "A_4xZ_2", 5),
        ("A_4xZ_2", "S_4", 5),
        ("S_4", "D_12", 5),
        ("D_12", "S_4", 5),
        ("A_4xZ_2", "D_12", 5),
        ("D_12", "A_4xZ_2", 5),
        ("S_4", "A_4xZ_2", 5),
        ("D_12", "S_4", 5),
    ]
    for idx, (g_old, g_new, r_dim) in enumerate(g5_specs):
        schedule.append({
            "world_id": f"G5_{g_old}_to_{g_new}_{idx}",
            "gate": "gate5_crossgroup_streaming",
            "split": split,
            "seed": base + 500 + idx,
            "secondary_seed": base + 50_500 + idx,
            "group_old_name": g_old,
            "group_new_name": g_new,
            "group_name": f"{g_old}->{g_new}",
            "r_embed": r_dim,
        })

    return schedule


def build_suite_worlds(
    split: str,
) -> Tuple[
    List[ReplacementWorld],
    List[CompositeWorld],
    List[ReplacementWorld],
    List[PartialFactorWorld],
    List[CrossGroupStreamingWorld],
]:
    """Materialize all 36 evaluation worlds for `split` ('dev' or 'sealed')."""
    cat = get_group_catalog()
    schedule = get_suite_seed_schedule(split)
    g1_worlds: List[ReplacementWorld] = []
    g2_worlds: List[CompositeWorld] = []
    g3_worlds: List[ReplacementWorld] = []
    g4_worlds: List[PartialFactorWorld] = []
    g5_worlds: List[CrossGroupStreamingWorld] = []

    for item in schedule:
        gate = str(item["gate"])
        wid = str(item["world_id"])
        seed = int(item["seed"])
        r_dim = int(item["r_embed"])
        if gate == "gate1_formal_and_dim_sweep":
            g1_worlds.append(
                make_replacement_corruption_world(
                    world_id=wid, gate=gate, split=split, seed=seed,
                    group=cat[str(item["group_name"])], r_embed=r_dim,
                    r_lift_target=int(item["r_lift_target"]),
                )
            )
        elif gate == "gate2_expansion_isolator":
            g2_worlds.append(
                make_g2_composite_world(
                    world_id=wid, gate=gate, split=split, seed=seed,
                    group=cat[str(item["group_name"])], r_embed=r_dim,
                )
            )
        elif gate == "gate3_compactification_isolator":
            g3_worlds.append(
                make_replacement_corruption_world(
                    world_id=wid, gate=gate, split=split, seed=seed,
                    group=cat[str(item["group_name"])], r_embed=r_dim,
                    r_lift_target=int(item["r_lift_target"]),
                )
            )
        elif gate == "gate4_partial_factor_quarantine":
            g4_worlds.append(
                make_partial_factor_world(
                    world_id=wid, split=split, seed=seed,
                    f1=cat[str(item["f1_name"])], f2=cat[str(item["f2_name"])],
                    r_embed=r_dim,
                )
            )
        elif gate == "gate5_crossgroup_streaming":
            g5_worlds.append(
                make_crossgroup_streaming_world(
                    world_id=wid, split=split, seed=seed,
                    group_old=cat[str(item["group_old_name"])],
                    group_new=cat[str(item["group_new_name"])],
                    r_embed=r_dim,
                )
            )
        else:
            raise ValueError(f"Unknown gate {gate!r}")

    return g1_worlds, g2_worlds, g3_worlds, g4_worlds, g5_worlds

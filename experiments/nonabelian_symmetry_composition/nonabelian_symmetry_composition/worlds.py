"""Finite Non-Abelian Group & Factored Direct-Product World Generator for Experiment NA-1.

Constructs exact finite non-Abelian Cayley actions (`Q_8`, `A_4`, `S_4`, `S_3 x S_3`,
`S_3 x D_4`, `D_4 x D_4`, `S_3 x D_5`, `D_4 x D_5`), applies independent seeded
permutations to BOTH state IDs (0..N-1) AND generator IDs (0..M-1) so solvers are
completely blind, and enforces strictly disjoint `DEV` vs `SEALED` seed splits:

- DEV seeds:    [7,100,000, 7,200,000)
- SEALED seeds: [7,200,000, 7,300,000)

Key integrity guarantees:
- `get_suite_seed_schedule(split)` inspects split disjointness without materializing
  any sealed world instances prior to PIN.
- Corrupted outlier edges in Gate 3 and Gate 4B are sampled STRICTLY on observed clean
  input keys `(x, g)`, leaving all held-out atomic keys 100% unobserved (zero clean or
  corrupted observations on held-out atomic keys).
- Strict composition queries (`unseen_4hop`, Gate 2/3 `noncomm_2hop`, Gate 4A
  `g2_cross_factor`) require missing constituent hops (and for commuting Gate 4A
  cross-factor pairs, BOTH orders `(g1, g2)` and `(g2, g1)` must contain a missing hop)
  so direct and order-swapping lookup tables score 0.0%.
- Gate 4B constructs a true within-world paired intervention: each replicate shares a
  single holdout mask, blinding permutation, solver initialization, and nested prefix
  sequence of contradictory outliers across p in {0.00, 0.25, 0.50, 0.75}.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import permutations
import json
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


DEV_SEED_LO = 7_100_000
DEV_SEED_HI = 7_200_000
SEALED_SEED_LO = 7_200_000
SEALED_SEED_HI = 7_300_000


@dataclass(frozen=True)
class FiniteGroupSpec:
    """Exact finite group with fixed generating set and canonical Cayley multiplication."""

    name: str
    N: int
    M: int
    mul_table: np.ndarray           # shape (N, N): mul_table[a, b] = a * b
    gen_indices: Tuple[int, ...]    # indices of generators in 0..N-1
    action_table: np.ndarray        # shape (N, M): action_table[x, g] = gen_g * x
    factor_dims: Optional[Tuple[int, int]] = None  # (N1, N2) for direct products G1 x G2
    factor_gen_split: Optional[Tuple[int, int]] = None  # (M1, M2)


@dataclass
class WorldInstance:
    """One anonymous, randomly state- and generator-permuted experimental world."""

    world_id: str
    gate: str
    split: str
    seed: int                       # Unique evaluation schedule ID in split interval
    base_world_seed: int            # Shared replicate world & solver seed (matches across Gate 4B levels)
    group_name: str
    N: int
    M: int
    r_embed: int
    # Observed (blinded) transitions passed to solvers
    src: np.ndarray
    gen: np.ndarray
    dst: np.ndarray
    # Hidden ground-truth audit fields (NEVER passed to any solver!)
    is_corrupt: np.ndarray                  # bool array of shape (E,)
    true_action: np.ndarray                 # blinded true action_table[x, g] = g * x
    noncomm_gen_pairs: List[Tuple[int, int]]
    cross_gen_pairs: List[Tuple[int, int]]
    held_atomic_queries: List[Tuple[int, Tuple[int, ...], int]]
    noncomm_2hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    unseen_4hop_queries: List[Tuple[int, Tuple[int, ...], int]]
    extra_queries: Dict[str, List[Tuple[int, Tuple[int, ...], int]]]
    metadata: Dict[str, object]


# ---------------------------------------------------------------------------
# Exact Finite Non-Abelian Group Builders (Pure Group Theory)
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
    """Composition (p o q)(i) = p[q[i]]."""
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
    """Dihedral group D_n of order 2n: elements (rot k in Z_n, flip s in {0, 1}),
    representing r^k s^f with s r = r^{-1} s.
    """
    els = [(k, f) for f in (0, 1) for k in range(n)]

    def mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        k1, f1 = a
        k2, f2 = b
        if f1 == 0:
            return ((k1 + k2) % n, f2)
        return ((k1 - k2) % n, 1 - f2)

    return _build_from_elements(f"D_{n}", els, mul, [(1, 0), (0, 1)])


def make_Q8() -> FiniteGroupSpec:
    """Quaternion group Q_8 = {+1, -1, +i, -i, +j, -j, +k, -k} generated by {i, j, k}."""
    els = [(s, b) for b in range(4) for s in (1, -1)]
    b_mul = {
        (0, 0): (1, 0), (0, 1): (1, 1), (0, 2): (1, 2), (0, 3): (1, 3),
        (1, 0): (1, 1), (1, 1): (-1, 0), (1, 2): (1, 3), (1, 3): (-1, 2),
        (2, 0): (1, 2), (2, 1): (-1, 3), (2, 2): (-1, 0), (2, 3): (1, 1),
        (3, 0): (1, 3), (3, 1): (1, 2), (3, 2): (-1, 1), (3, 3): (-1, 0),
    }

    def mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        s1, b1 = a
        s2, b2 = b
        sb, bo = b_mul[(b1, b2)]
        return (s1 * s2 * sb, bo)

    return _build_from_elements("Q_8", els, mul, [(1, 1), (1, 2), (1, 3)])


def make_direct_product(G1: FiniteGroupSpec, G2: FiniteGroupSpec) -> FiniteGroupSpec:
    """Exact direct product G1 x G2 with factor-separated generators (g1, e2) and (e1, g2)."""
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
    """Canonical catalog of exact finite non-Abelian groups used in Experiment NA-1."""
    s3 = make_Sn(3, [(1, 0, 2), (1, 2, 0)], name="S_3")
    d4 = make_Dn(4)
    d5 = make_Dn(5)
    q8 = make_Q8()
    # A_4 generated by tetrahedral 3-cycle + two Klein-4 180-deg rotations (M=3)
    a4 = make_An(4, [(1, 2, 0, 3), (1, 0, 3, 2), (2, 3, 0, 1)], name="A_4")
    # S_4 generated by the three 90-deg cube rotations Rx, Ry, Rz acting on the 4 body diagonals (M=3)
    s4 = make_Sn(4, [(2, 3, 1, 0), (3, 0, 1, 2), (1, 3, 0, 2)], name="S_4")
    return {
        "Q_8": q8,
        "A_4": a4,
        "S_4": s4,
        "S_3xS_3": make_direct_product(s3, s3),
        "S_3xD_4": make_direct_product(s3, d4),
        "D_4xD_4": make_direct_product(d4, d4),
        "S_3xD_5": make_direct_product(s3, d5),
        "D_4xD_5": make_direct_product(d4, d5),
    }


# ---------------------------------------------------------------------------
# Graph Connectivity, Permuted Blinding & Strict Unseen Query Helpers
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
    """Return True iff applying `word` from `x` traverses at least one unobserved `(state, gen)` key."""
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
            diff = any(
                action_table[action_table[x, g2], g1] != action_table[action_table[x, g1], g2]
                for x in range(N)
            )
            if diff:
                pairs.append((g1, g2))
    return pairs


def _sha256_json(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _build_blinded_world(
    *,
    world_id: str,
    gate: str,
    split: str,
    seed: int,
    base_world_seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
    obs_canon: List[Tuple[int, int, int]],
    corrupt_canon: List[Tuple[int, int, int]],
    held_atomic_canon: List[Tuple[int, int, int]],
    require_strict_noncomm: bool = True,
    extra_canon_queries: Optional[Dict[str, List[Tuple[int, Tuple[int, ...], int]]]] = None,
    cross_gen_pairs_canon: Optional[List[Tuple[int, int]]] = None,
    metadata: Optional[Dict[str, object]] = None,
) -> WorldInstance:
    """Apply seeded random bijections to state IDs AND generator IDs and build strict unseen queries."""
    # Derive state & generator blinding from `base_world_seed` so Gate 4B nested levels share the exact world!
    rng_blind = np.random.default_rng(base_world_seed * 313 + 42)
    N, M = group.N, group.M
    state_perm = rng_blind.permutation(N)      # canonical -> blinded
    gen_perm = rng_blind.permutation(M)        # canonical -> blinded

    # Build blinded true action table
    true_action = np.empty((N, M), dtype=np.int64)
    for x in range(N):
        bx = int(state_perm[x])
        for g in range(M):
            bg = int(gen_perm[g])
            true_action[bx, bg] = int(state_perm[int(group.action_table[x, g])])

    # Blind and randomly shuffle observed + corrupted edges so edge order carries ZERO corruption signal
    raw_edges: List[Tuple[int, int, int, bool]] = []
    for x, g, y in obs_canon:
        raw_edges.append((int(state_perm[x]), int(gen_perm[g]), int(state_perm[y]), False))
    for x, g, y in corrupt_canon:
        raw_edges.append((int(state_perm[x]), int(gen_perm[g]), int(state_perm[y]), True))

    rng_shuf = np.random.default_rng(seed * 617 + 91)
    order = rng_shuf.permutation(len(raw_edges))
    src = np.array([raw_edges[i][0] for i in order], dtype=np.int64)
    gen = np.array([raw_edges[i][1] for i in order], dtype=np.int64)
    dst = np.array([raw_edges[i][2] for i in order], dtype=np.int64)
    is_corrupt = np.array([raw_edges[i][3] for i in order], dtype=bool)

    obs_keys_blinded: Set[Tuple[int, int]] = {(int(x), int(g)) for x, g in zip(src.tolist(), gen.tolist())}

    held_atomic_queries = [
        (int(state_perm[x]), (int(gen_perm[g]),), int(state_perm[y]))
        for (x, g, y) in held_atomic_canon
    ]

    # Balanced non-commuting 2-hop pairs:
    # - `noncomm_2hop_all`: all (x, (g1, g2)) & (x, (g2, g1)) with g1 g2 x != g2 g1 x
    # - `noncomm_2hop_strict`: balanced subset where BOTH orders traverse at least one unobserved hop
    noncomm_pairs = _noncommuting_generator_pairs(true_action)
    noncomm_2hop_all: List[Tuple[int, Tuple[int, ...], int]] = []
    noncomm_2hop_strict: List[Tuple[int, Tuple[int, ...], int]] = []
    for x in range(N):
        for g1, g2 in noncomm_pairs:
            y12 = _apply_word(true_action, x, (g1, g2))
            y21 = _apply_word(true_action, x, (g2, g1))
            if y12 != y21:
                q12 = (x, (g1, g2), y12)
                q21 = (x, (g2, g1), y21)
                noncomm_2hop_all.append(q12)
                noncomm_2hop_all.append(q21)
                m12 = _path_has_missing_hop(obs_keys_blinded, true_action, x, (g1, g2))
                m21 = _path_has_missing_hop(obs_keys_blinded, true_action, x, (g2, g1))
                if m12 and m21:
                    noncomm_2hop_strict.append(q12)
                    noncomm_2hop_strict.append(q21)

    if require_strict_noncomm:
        if len(noncomm_2hop_strict) < 8:
            raise RuntimeError(
                f"Too few strict unseen balanced noncomm_2hop pairs ({len(noncomm_2hop_strict)}) "
                f"for {world_id} seed={seed}"
            )
        noncomm_2hop_queries = noncomm_2hop_strict
    else:
        noncomm_2hop_queries = noncomm_2hop_all

    # Deterministic 4-hop queries (derived from `base_world_seed` so Gate 4B shares exact queries across levels):
    # - `unseen_4hop_queries`: strictly 100 queries where EVERY query traverses >= 1 missing atomic hop
    # - `unseen_4hop_mixed`: 100 unconstrained queries kept as secondary diagnostic
    rng_q = np.random.default_rng(base_world_seed * 829 + 73)
    unseen_4hop_mixed: List[Tuple[int, Tuple[int, ...], int]] = []
    for _ in range(100):
        x = int(rng_q.integers(0, N))
        word = tuple(int(v) for v in rng_q.integers(0, M, size=4))
        y = _apply_word(true_action, x, word)
        unseen_4hop_mixed.append((x, word, y))

    unseen_4hop_strict: List[Tuple[int, Tuple[int, ...], int]] = []
    for _ in range(20_000):
        if len(unseen_4hop_strict) >= 100:
            break
        x = int(rng_q.integers(0, N))
        word = tuple(int(v) for v in rng_q.integers(0, M, size=4))
        if _path_has_missing_hop(obs_keys_blinded, true_action, x, word):
            y = _apply_word(true_action, x, word)
            unseen_4hop_strict.append((x, word, y))
    if len(unseen_4hop_strict) < 100:
        raise RuntimeError(f"Failed to sample 100 strict unseen 4-hop queries for {world_id}")

    blinded_extra: Dict[str, List[Tuple[int, Tuple[int, ...], int]]] = {
        "noncomm_2hop_all": noncomm_2hop_all,
        "unseen_4hop_mixed": unseen_4hop_mixed,
    }
    if extra_canon_queries:
        for qname, qlist in extra_canon_queries.items():
            blinded_extra[qname] = [
                (
                    int(state_perm[x]),
                    tuple(int(gen_perm[g]) for g in word),
                    int(state_perm[y]),
                )
                for (x, word, y) in qlist
            ]

    cross_pairs_blinded: List[Tuple[int, int]] = []
    if cross_gen_pairs_canon:
        for g1, g2 in cross_gen_pairs_canon:
            bg1, bg2 = int(gen_perm[g1]), int(gen_perm[g2])
            cross_pairs_blinded.append((min(bg1, bg2), max(bg1, bg2)))

    meta = dict(metadata or {})
    meta.update({
        "n_obs_clean": len(obs_canon),
        "n_obs_corrupt": len(corrupt_canon),
        "n_held_atomic": len(held_atomic_queries),
        "n_noncomm_2hop": len(noncomm_2hop_queries),
        "n_noncomm_2hop_all": len(noncomm_2hop_all),
        "n_unseen_4hop": len(unseen_4hop_strict),
        "held_atomic_sha256": _sha256_json(held_atomic_queries),
        "true_action_sha256": _sha256_json(true_action.tolist()),
    })

    return WorldInstance(
        world_id=world_id,
        gate=gate,
        split=split,
        seed=seed,
        base_world_seed=base_world_seed,
        group_name=group.name,
        N=N,
        M=M,
        r_embed=r_embed,
        src=src,
        gen=gen,
        dst=dst,
        is_corrupt=is_corrupt,
        true_action=true_action,
        noncomm_gen_pairs=noncomm_pairs,
        cross_gen_pairs=cross_pairs_blinded,
        held_atomic_queries=held_atomic_queries,
        noncomm_2hop_queries=noncomm_2hop_queries,
        unseen_4hop_queries=unseen_4hop_strict,
        extra_queries=blinded_extra,
        metadata=meta,
    )


def _sample_connected_sparse_split(
    group: FiniteGroupSpec,
    seed: int,
    holdout_frac: float,
    require_strict_noncomm: bool,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """Sample a generator-stratified weakly-connected sparse holdout split."""
    rng = np.random.default_rng(seed * 997 + 13)
    n_hold_per_gen = max(1, int(round(holdout_frac * group.N)))
    noncomm_pairs = _noncommuting_generator_pairs(group.action_table)

    for _attempt in range(400):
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
        if require_strict_noncomm:
            obs_keys = {(x, g) for x, g, _y in cand_obs}
            n_strict = 0
            for x in range(group.N):
                for g1, g2 in noncomm_pairs:
                    y12 = _apply_word(group.action_table, x, (g1, g2))
                    y21 = _apply_word(group.action_table, x, (g2, g1))
                    if y12 != y21:
                        if (
                            _path_has_missing_hop(obs_keys, group.action_table, x, (g1, g2))
                            and _path_has_missing_hop(obs_keys, group.action_table, x, (g2, g1))
                        ):
                            n_strict += 2
            if n_strict < 16:
                continue
        return cand_obs, cand_held
    raise RuntimeError(f"Failed to sample connected sparse split for {group.name} seed={seed}")


def _sample_corrupt_edges_on_observed_keys(
    group: FiniteGroupSpec,
    obs_canon: List[Tuple[int, int, int]],
    n_corrupt: int,
    seed: int,
) -> List[Tuple[int, int, int]]:
    """Sample `n_corrupt` distinct contradictory edges STRICTLY on observed clean keys `(x, g)`.

    Zero held-out atomic keys `(x, g)` ever receive a corrupted observation.
    """
    if n_corrupt <= 0:
        return []
    rng = np.random.default_rng(seed * 1237 + 59)
    obs_keys = [(x, g) for (x, g, _y) in obs_canon]
    # All valid wrong triples on observed keys: (x, g, y_bad) with y_bad != true_action[x, g]
    pool: List[Tuple[int, int, int]] = []
    for x, g in obs_keys:
        y_true = int(group.action_table[x, g])
        for y_bad in range(group.N):
            if y_bad != y_true:
                pool.append((x, g, y_bad))
    if n_corrupt > len(pool):
        raise ValueError(f"Requested {n_corrupt} corrupt edges > available observed-key pool {len(pool)}")
    idx = rng.choice(len(pool), size=n_corrupt, replace=False)
    return [pool[int(i)] for i in idx]


def make_sparse_world(
    *,
    world_id: str,
    gate: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
    holdout_frac: float = 0.30,
    corrupt_edge_frac: float = 0.0,
    require_strict_noncomm: bool = True,
) -> WorldInstance:
    """Create a sparse non-Abelian Cayley world with optional observed-key contradictory outliers."""
    obs_canon, held_canon = _sample_connected_sparse_split(
        group, seed, holdout_frac, require_strict_noncomm
    )

    corrupt_canon: List[Tuple[int, int, int]] = []
    if corrupt_edge_frac > 0.0:
        if not (0.0 < corrupt_edge_frac < 0.95):
            raise ValueError(f"corrupt_edge_frac out of range: {corrupt_edge_frac}")
        n_corrupt = max(1, int(round(len(obs_canon) * corrupt_edge_frac / (1.0 - corrupt_edge_frac))))
        corrupt_canon = _sample_corrupt_edges_on_observed_keys(group, obs_canon, n_corrupt, seed)

    return _build_blinded_world(
        world_id=world_id,
        gate=gate,
        split=split,
        seed=seed,
        base_world_seed=seed,
        group=group,
        r_embed=r_embed,
        obs_canon=obs_canon,
        corrupt_canon=corrupt_canon,
        held_atomic_canon=held_canon,
        require_strict_noncomm=require_strict_noncomm,
        metadata={
            "holdout_frac": holdout_frac,
            "corrupt_edge_frac_target": corrupt_edge_frac,
            "corrupt_edge_frac_actual": (
                float(len(corrupt_canon)) / float(len(obs_canon) + len(corrupt_canon))
                if (len(obs_canon) + len(corrupt_canon)) > 0 else 0.0
            ),
        },
    )


def make_nested_phase_boundary_worlds(
    *,
    replicate_idx: int,
    split: str,
    base_world_seed: int,
    level_seeds: Sequence[int],
    levels: Sequence[float],
    group: FiniteGroupSpec,
    r_embed: int,
    holdout_frac: float = 0.30,
) -> List[WorldInstance]:
    """Create a true within-world nested corruption-sweep replicate across `levels`.

    All levels in a replicate share:
    - the exact same clean observed edges and held-out atomic mask,
    - the exact same state & generator blinding permutations,
    - the exact same `base_world_seed` (hence identical solver random initialization),
    - nested prefixes `corrupt_master[:n(p)]` of observed-key contradictory outliers!
    """
    obs_canon, held_canon = _sample_connected_sparse_split(
        group, base_world_seed, holdout_frac, require_strict_noncomm=True
    )
    max_p = max(levels)
    n_max = max(1, int(round(len(obs_canon) * max_p / (1.0 - max_p))))
    corrupt_master = _sample_corrupt_edges_on_observed_keys(group, obs_canon, n_max, base_world_seed)

    out: List[WorldInstance] = []
    for p_corrupt, lv_seed in zip(levels, level_seeds):
        if p_corrupt == 0.0:
            n_c = 0
        else:
            n_c = max(1, int(round(len(obs_canon) * p_corrupt / (1.0 - p_corrupt))))
        corrupt_prefix = corrupt_master[:n_c]
        wid = f"G4B_S4_s{replicate_idx}_p{int(round(p_corrupt * 100)):02d}"
        out.append(
            _build_blinded_world(
                world_id=wid,
                gate="gate4b_phase_boundary",
                split=split,
                seed=int(lv_seed),
                base_world_seed=base_world_seed,
                group=group,
                r_embed=r_embed,
                obs_canon=obs_canon,
                corrupt_canon=corrupt_prefix,
                held_atomic_canon=held_canon,
                require_strict_noncomm=True,
                metadata={
                    "replicate_idx": replicate_idx,
                    "holdout_frac": holdout_frac,
                    "corrupt_edge_frac_target": p_corrupt,
                    "corrupt_edge_frac_actual": (
                        float(n_c) / float(len(obs_canon) + n_c)
                        if (len(obs_canon) + n_c) > 0 else 0.0
                    ),
                },
            )
        )
    return out


def make_g2_disjoint_quadrant_world(
    *,
    world_id: str,
    gate: str,
    split: str,
    seed: int,
    group: FiniteGroupSpec,
    r_embed: int,
) -> WorldInstance:
    """Create a true G2 disjoint structured quadrant holdout world on G1 x G2.

    - Selects held-out factor slices A_hold subset G1 (~1/3 of G1) and B_hold subset G2 (~1/4 of G2).
    - Holds out ALL G1-generator transitions on {(a, b) : b in B_hold}.
    - Holds out ALL G2-generator transitions on {(a, b) : a in A_hold, b not in B_hold}.
    - Requires BOTH weak graph connectivity AND >= 24 strict double-order-unseen cross-factor
      2-hop queries where NEITHER (g1, g2) NOR the commuting order (g2, g1) is fully observed,
      so even an order-swapping commuting lookup table achieves 0.0% on `g2_cross_factor`.
    """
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
    mixed_cross: List[Tuple[int, Tuple[int, ...], int]] = []

    for _attempt in range(400):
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
        cand_mixed: List[Tuple[int, Tuple[int, ...], int]] = []
        for a in range(N1):
            for b in range(N2):
                x = a * N2 + b
                for g1 in range(M1):
                    for g2 in range(M1, M1 + M2):
                        y12 = _apply_word(group.action_table, x, (g1, g2))
                        y21 = _apply_word(group.action_table, x, (g2, g1))
                        if (b in B_hold) or (a in A_hold):
                            cand_mixed.append((x, (g1, g2), y12))
                            cand_mixed.append((x, (g2, g1), y21))
                        m12 = _path_has_missing_hop(obs_keys, group.action_table, x, (g1, g2))
                        m21 = _path_has_missing_hop(obs_keys, group.action_table, x, (g2, g1))
                        if m12 and m21:
                            cand_strict.append((x, (g1, g2), y12))
                            cand_strict.append((x, (g2, g1), y21))

        if len(cand_strict) >= 24:
            chosen_obs = obs_canon
            chosen_held = held_canon
            strict_cross = cand_strict
            mixed_cross = cand_mixed
            break

    if not chosen_obs:
        raise RuntimeError(
            f"Failed to sample connected G2 holdout with >= 24 double-order-unseen cross queries "
            f"for {group.name} seed={seed}"
        )

    cross_gen_pairs_canon = [(g1, g2) for g1 in range(M1) for g2 in range(M1, M1 + M2)]

    return _build_blinded_world(
        world_id=world_id,
        gate=gate,
        split=split,
        seed=seed,
        base_world_seed=seed,
        group=group,
        r_embed=r_embed,
        obs_canon=chosen_obs,
        corrupt_canon=[],
        held_atomic_canon=chosen_held,
        require_strict_noncomm=False,
        extra_canon_queries={
            "g2_cross_factor": strict_cross,
            "g2_cross_factor_mixed": mixed_cross,
        },
        cross_gen_pairs_canon=cross_gen_pairs_canon,
        metadata={
            "N1": N1,
            "N2": N2,
            "M1": M1,
            "M2": M2,
            "n_a_hold": n_a_hold,
            "n_b_hold": n_b_hold,
            "n_g2_cross_factor": len(strict_cross),
            "n_g2_cross_factor_mixed": len(mixed_cross),
        },
    )


# ---------------------------------------------------------------------------
# Pure Metadata Seed Schedule & Full Suite Constructor (Disjoint DEV vs SEALED)
# ---------------------------------------------------------------------------

def _seed_base(split: str) -> int:
    if split == "dev":
        return DEV_SEED_LO
    if split == "sealed":
        return SEALED_SEED_LO
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed'")


def get_suite_seed_schedule(split: str) -> List[Dict[str, object]]:
    """Pure metadata seed schedule (zero permutations, zero graphs, zero queries materialized).

    Used by pre-PIN unit tests to verify strict DEV vs SEALED disjointness without
    constructing any sealed world instances prior to PIN.
    """
    base = _seed_base(split)
    schedule: List[Dict[str, object]] = []

    for k in range(4):
        s = base + 100 + k
        schedule.append({
            "world_id": f"G1_Q8_{k}",
            "gate": "gate1_q8_obstruction",
            "split": split,
            "seed": s,
            "base_world_seed": s,
            "group_name": "Q_8",
            "r_embed": 4,
        })

    g2_specs = [
        ("A_4", 3), ("A_4", 3),
        ("S_4", 3), ("S_4", 3),
        ("S_3xS_3", 6), ("S_3xS_3", 6),
        ("S_3xD_4", 6), ("S_3xD_4", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g2_specs):
        s = base + 200 + idx
        schedule.append({
            "world_id": f"G2_{gname}_{idx}",
            "gate": "gate2_clean_composition",
            "split": split,
            "seed": s,
            "base_world_seed": s,
            "group_name": gname,
            "r_embed": r_dim,
        })

    g3_specs = [
        ("A_4", 3), ("A_4", 3),
        ("S_4", 3), ("S_4", 3),
        ("S_3xS_3", 6), ("S_3xS_3", 6),
        ("S_3xD_4", 6), ("S_3xD_4", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g3_specs):
        s = base + 300 + idx
        schedule.append({
            "world_id": f"G3_{gname}_{idx}",
            "gate": "gate3_corrupted_living",
            "split": split,
            "seed": s,
            "base_world_seed": s,
            "group_name": gname,
            "r_embed": r_dim,
        })

    g4a_specs = [
        ("S_3xD_4", 5), ("S_3xD_4", 5),
        ("S_3xD_5", 5), ("S_3xD_5", 5),
        ("D_4xD_4", 6), ("D_4xD_4", 6),
        ("D_4xD_5", 6), ("D_4xD_5", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g4a_specs):
        s = base + 400 + idx
        schedule.append({
            "world_id": f"G4A_{gname}_{idx}",
            "gate": "gate4a_g2_quadrant",
            "split": split,
            "seed": s,
            "base_world_seed": s,
            "group_name": gname,
            "r_embed": r_dim,
        })

    levels = [0.00, 0.25, 0.50, 0.75]
    for idx in range(8):
        base_rep = base + 500 + idx * 10
        for lv_i, p_corrupt in enumerate(levels):
            schedule.append({
                "world_id": f"G4B_S4_s{idx}_p{int(round(p_corrupt * 100)):02d}",
                "gate": "gate4b_phase_boundary",
                "split": split,
                "seed": base_rep + lv_i,
                "base_world_seed": base_rep,
                "group_name": "S_4",
                "r_embed": 3,
                "replicate_idx": idx,
                "corrupt_level": p_corrupt,
            })

    return schedule


def build_suite_worlds(split: str) -> List[WorldInstance]:
    """Construct the complete deterministic panel of 60 evaluation instances for `dev` or `sealed`."""
    base = _seed_base(split)
    cat = get_group_catalog()
    worlds: List[WorldInstance] = []

    # Gate 1: 4 Q_8 worlds (1 edge held out per generator -> algebraically unique in O(4), obstructed in O(3))
    for k in range(4):
        seed = base + 100 + k
        worlds.append(
            make_sparse_world(
                world_id=f"G1_Q8_{k}",
                gate="gate1_q8_obstruction",
                split=split,
                seed=seed,
                group=cat["Q_8"],
                r_embed=4,
                holdout_frac=0.125,
                corrupt_edge_frac=0.0,
                require_strict_noncomm=False,
            )
        )

    # Gate 2: 8 clean sparse non-Abelian worlds (30% atomic holdout)
    g2_specs = [
        ("A_4", 3), ("A_4", 3),
        ("S_4", 3), ("S_4", 3),
        ("S_3xS_3", 6), ("S_3xS_3", 6),
        ("S_3xD_4", 6), ("S_3xD_4", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g2_specs):
        seed = base + 200 + idx
        worlds.append(
            make_sparse_world(
                world_id=f"G2_{gname}_{idx}",
                gate="gate2_clean_composition",
                split=split,
                seed=seed,
                group=cat[gname],
                r_embed=r_dim,
                holdout_frac=0.30,
                corrupt_edge_frac=0.0,
                require_strict_noncomm=True,
            )
        )

    # Gate 3: 8 corrupted non-Abelian worlds (30% held out + 26% observed-key contradictory outliers)
    g3_specs = [
        ("A_4", 3), ("A_4", 3),
        ("S_4", 3), ("S_4", 3),
        ("S_3xS_3", 6), ("S_3xS_3", 6),
        ("S_3xD_4", 6), ("S_3xD_4", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g3_specs):
        seed = base + 300 + idx
        worlds.append(
            make_sparse_world(
                world_id=f"G3_{gname}_{idx}",
                gate="gate3_corrupted_living",
                split=split,
                seed=seed,
                group=cat[gname],
                r_embed=r_dim,
                holdout_frac=0.30,
                corrupt_edge_frac=0.26,
                require_strict_noncomm=True,
            )
        )

    # Gate 4A: 8 True G2 disjoint structured quadrant worlds (strict double-order-unseen cross queries)
    g4a_specs = [
        ("S_3xD_4", 5), ("S_3xD_4", 5),
        ("S_3xD_5", 5), ("S_3xD_5", 5),
        ("D_4xD_4", 6), ("D_4xD_4", 6),
        ("D_4xD_5", 6), ("D_4xD_5", 6),
    ]
    for idx, (gname, r_dim) in enumerate(g4a_specs):
        seed = base + 400 + idx
        worlds.append(
            make_g2_disjoint_quadrant_world(
                world_id=f"G4A_{gname}_{idx}",
                gate="gate4a_g2_quadrant",
                split=split,
                seed=seed,
                group=cat[gname],
                r_embed=r_dim,
            )
        )

    # Gate 4B: 8 true within-world paired replicates x 4 nested corruption levels on S_4 (r=3)
    levels = [0.00, 0.25, 0.50, 0.75]
    for idx in range(8):
        base_rep = base + 500 + idx * 10
        lv_seeds = [base_rep + lv_i for lv_i in range(len(levels))]
        worlds.extend(
            make_nested_phase_boundary_worlds(
                replicate_idx=idx,
                split=split,
                base_world_seed=base_rep,
                level_seeds=lv_seeds,
                levels=levels,
                group=cat["S_4"],
                r_embed=3,
                holdout_frac=0.30,
            )
        )

    # Verify strict seed range confinement and uniqueness
    lo, hi = (DEV_SEED_LO, DEV_SEED_HI) if split == "dev" else (SEALED_SEED_LO, SEALED_SEED_HI)
    seen_seeds = set()
    for w in worlds:
        if not (lo <= w.seed < hi):
            raise ValueError(f"Seed {w.seed} outside {split} range [{lo}, {hi})")
        if not (lo <= w.base_world_seed < hi):
            raise ValueError(f"base_world_seed {w.base_world_seed} outside {split} range [{lo}, {hi})")
        if w.seed in seen_seeds:
            raise ValueError(f"Duplicate seed {w.seed}")
        seen_seeds.add(w.seed)

    return worlds

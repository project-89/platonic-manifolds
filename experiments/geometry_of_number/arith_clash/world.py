"""Deterministic scrambled modular-arithmetic world generator and strict split seals for R-X9.

Every world presents ONLY anonymous integer site IDs {0, ..., N-1} and anonymous directed
edges for unlabeled operator channels (op 0 = successor +1, ops 1..m = anonymous multipliers x g_k).
No solver ever receives ground-truth coordinates, permutations `perm`, `is_true` lie masks,
held-out edges, or multiplier values `gs`.
"""
import numpy as np

# Disjoint production seed configuration (never overlap across dev, Split A, Split B, Split C, or unit tests)
PRODUCTION_SEEDS = dict(
    dev_f13_start=910000,
    dev_f19_start=910100,
    eval_a_f13_start=920000,
    eval_a_f19_start=921000,
    eval_b_z15_start=930000,
    eval_b_f17_start=931000,
    eval_c_f7_start=940000,
    eval_c_perm_seed=940999,
)

DEV_F13_SEED_START = PRODUCTION_SEEDS["dev_f13_start"]
DEV_F19_SEED_START = PRODUCTION_SEEDS["dev_f19_start"]
DEV_PER_FIELD = 10

EVAL_A_F13_SEED_START = PRODUCTION_SEEDS["eval_a_f13_start"]
EVAL_A_F19_SEED_START = PRODUCTION_SEEDS["eval_a_f19_start"]
EVAL_A_PER_FIELD = 30

EVAL_B_Z15_SEED_START = PRODUCTION_SEEDS["eval_b_z15_start"]
EVAL_B_F17_SEED_START = PRODUCTION_SEEDS["eval_b_f17_start"]
EVAL_B_PER_RING = 16

EVAL_C_F7_SEED_START = PRODUCTION_SEEDS["eval_c_f7_start"]
EVAL_C_N_WORLDS = 32

SPLIT_A_FRAC_OBS = 0.85
SPLIT_A_FRAC_LIE = 0.25
SPLIT_B_FRAC_OBS = 0.87
SPLIT_C_FRAC_OBS = 0.86


def require(cond, msg="Invariant violated"):
    """Runtime-enforced check that remains active under `python -O`."""
    if not cond:
        raise AssertionError(msg)


def _generate_one_world(N, gs, frac_obs, frac_lie, seed):
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(N).astype(np.int64)
    ops_all = [[(int(perm[x]), int(perm[(x + 1) % N])) for x in range(N)]]
    for g in gs:
        ops_all.append([(int(perm[x]), int(perm[(g * x) % N])) for x in range(N)])

    n_obs_true = int(round(frac_obs * N))
    n_lies = int(round(frac_lie * n_obs_true))
    require(1 <= n_obs_true < N, f"Invalid frac_obs={frac_obs} for N={N}")

    obs_ops = []
    is_true_ops = []
    held_ops = []
    for all_e in ops_all:
        idx = rng.permutation(N)
        true_obs = [all_e[int(i)] for i in idx[:n_obs_true]]
        held = [all_e[int(i)] for i in idx[n_obs_true:]]
        true_set = set(all_e)
        lies = []
        lie_set = set()
        while len(lies) < n_lies:
            u = int(rng.integers(0, N))
            v = int(rng.integers(0, N))
            if (u, v) not in true_set and (u, v) not in lie_set:
                lies.append((u, v))
                lie_set.add((u, v))
        edges = true_obs + lies
        y = np.array([1] * len(true_obs) + [0] * len(lies), dtype=np.int8)
        order = rng.permutation(len(edges))
        obs_ops.append(np.array([edges[int(i)] for i in order], dtype=np.int64))
        is_true_ops.append(y[order])
        held_ops.append(np.array(held, dtype=np.int64))

    # Zero-shot non-commuting compositions for EVERY multiplier g_m:
    # comp_mr[m]: x -> g_m * (x + 1) mod N  (tested via R_m @ R_+)
    # comp_rm[m]: x -> (g_m * x + 1) mod N  (tested via R_+ @ R_m)
    zshot_mr = np.array(
        [[(int(perm[x]), int(perm[(g * (x + 1)) % N])) for x in range(N)] for g in gs],
        dtype=np.int64,
    )
    zshot_rm = np.array(
        [[(int(perm[x]), int(perm[(g * x + 1) % N])) for x in range(N)] for g in gs],
        dtype=np.int64,
    )
    return dict(
        seed=int(seed),
        N=int(N),
        gs=np.array(gs, dtype=np.int64),
        perm=perm,
        obs_edges=np.stack(obs_ops, axis=0),        # (n_ops, M_obs, 2)
        is_true=np.stack(is_true_ops, axis=0),      # (n_ops, M_obs)
        held_edges=np.stack(held_ops, axis=0),      # (n_ops, M_held, 2)
        zshot_mr=zshot_mr,                          # (n_mul, N, 2)
        zshot_rm=zshot_rm,                          # (n_mul, N, 2)
    )


def generate_ring_batch(N, gs_list, frac_obs, frac_lie, seeds):
    """Generate a dense batched split for W worlds sharing the same N and number of operators.

    gs_list: either a fixed list of multipliers (e.g. [3]) or a sequence of length W
             giving per-world (possibly scrambled) multiplier tuples.
    Returns (public_obs, answers) so solvers NEVER touch `answers`!
    """
    seeds = [int(s) for s in seeds]
    W = len(seeds)
    require(W >= 1, "Empty batch")
    if isinstance(gs_list[0], (int, np.integer)):
        per_world_gs = [list(gs_list) for _ in range(W)]
    else:
        require(len(gs_list) == W, "gs_list length mismatch")
        per_world_gs = [list(g) for g in gs_list]

    worlds = [
        _generate_one_world(N, per_world_gs[w], frac_obs, frac_lie, seeds[w])
        for w in range(W)
    ]
    public_obs = dict(
        N=np.int64(N),
        n_ops=np.int64(worlds[0]["obs_edges"].shape[0]),
        world_ids=np.arange(W, dtype=np.int64),
        obs_edges=np.stack([w["obs_edges"] for w in worlds], axis=0),  # (W, n_ops, M_obs, 2)
    )
    answers = dict(
        N=np.int64(N),
        seeds=np.array([w["seed"] for w in worlds], dtype=np.int64),
        gs=np.stack([w["gs"] for w in worlds], axis=0),                # (W, n_mul)
        perms=np.stack([w["perm"] for w in worlds], axis=0),           # (W, N)
        is_true=np.stack([w["is_true"] for w in worlds], axis=0),      # (W, n_ops, M_obs)
        held_edges=np.stack([w["held_edges"] for w in worlds], axis=0),# (W, n_ops, M_held, 2)
        zshot_mr=np.stack([w["zshot_mr"] for w in worlds], axis=0),    # (W, n_mul, N, 2)
        zshot_rm=np.stack([w["zshot_rm"] for w in worlds], axis=0),    # (W, n_mul, N, 2)
    )
    return public_obs, answers


def assert_seed_ranges_disjoint(seed_cfg=None):
    """Verify via metadata arithmetic (without instantiating any sealed worlds) that
    all split seed intervals and the Split C permutation seed are strictly pairwise disjoint.
    """
    cfg = PRODUCTION_SEEDS if seed_cfg is None else seed_cfg
    intervals = [
        ("dev_f13", cfg["dev_f13_start"], DEV_PER_FIELD),
        ("dev_f19", cfg["dev_f19_start"], DEV_PER_FIELD),
        ("eval_a_f13", cfg["eval_a_f13_start"], EVAL_A_PER_FIELD),
        ("eval_a_f19", cfg["eval_a_f19_start"], EVAL_A_PER_FIELD),
        ("eval_b_z15", cfg["eval_b_z15_start"], EVAL_B_PER_RING),
        ("eval_b_f17", cfg["eval_b_f17_start"], EVAL_B_PER_RING),
        ("eval_c_f7", cfg["eval_c_f7_start"], EVAL_C_N_WORLDS),
        ("eval_c_perm", cfg["eval_c_perm_seed"], 1),
    ]
    seen = set()
    for name, start, count in intervals:
        require(count >= 1, f"Non-positive count in {name}")
        for s in range(int(start), int(start) + int(count)):
            require(s not in seen, f"Seed range collision at {s} in {name}")
            seen.add(s)


def generate_all_splits(seed_cfg=None):
    """Generate all strictly disjoint splits for R-X9.

    Uses `PRODUCTION_SEEDS` when `seed_cfg is None`; unit tests must pass a test-only
    seed configuration so sealed confirmatory worlds are never instantiated pre-lock.
    """
    cfg = PRODUCTION_SEEDS if seed_cfg is None else seed_cfg
    assert_seed_ranges_disjoint(cfg)

    dev_f13 = generate_ring_batch(
        13, [3], SPLIT_A_FRAC_OBS, SPLIT_A_FRAC_LIE,
        range(cfg["dev_f13_start"], cfg["dev_f13_start"] + DEV_PER_FIELD),
    )
    dev_f19 = generate_ring_batch(
        19, [7], SPLIT_A_FRAC_OBS, SPLIT_A_FRAC_LIE,
        range(cfg["dev_f19_start"], cfg["dev_f19_start"] + DEV_PER_FIELD),
    )

    eval_a_f13 = generate_ring_batch(
        13, [3], SPLIT_A_FRAC_OBS, SPLIT_A_FRAC_LIE,
        range(cfg["eval_a_f13_start"], cfg["eval_a_f13_start"] + EVAL_A_PER_FIELD),
    )
    eval_a_f19 = generate_ring_batch(
        19, [7], SPLIT_A_FRAC_OBS, SPLIT_A_FRAC_LIE,
        range(cfg["eval_a_f19_start"], cfg["eval_a_f19_start"] + EVAL_A_PER_FIELD),
    )

    eval_b_z15 = generate_ring_batch(
        15, [2], SPLIT_B_FRAC_OBS, 0.0,
        range(cfg["eval_b_z15_start"], cfg["eval_b_z15_start"] + EVAL_B_PER_RING),
    )
    eval_b_f17 = generate_ring_batch(
        17, [2], SPLIT_B_FRAC_OBS, 0.0,
        range(cfg["eval_b_f17_start"], cfg["eval_b_f17_start"] + EVAL_B_PER_RING),
    )

    # Split C: F_7 with +1 and 3 anonymously scrambled prime multipliers {2, 3, 5}
    base_primes = np.array([2, 3, 5], dtype=np.int64)
    gs_c = []
    for i in range(EVAL_C_N_WORLDS):
        prng = np.random.default_rng([int(cfg["eval_c_perm_seed"]), int(cfg["eval_c_f7_start"]) + i])
        gs_c.append([int(x) for x in prng.permutation(base_primes)])
    eval_c_f7 = generate_ring_batch(
        7, gs_c, SPLIT_C_FRAC_OBS, 0.0,
        range(cfg["eval_c_f7_start"], cfg["eval_c_f7_start"] + EVAL_C_N_WORLDS),
    )

    splits = dict(
        dev_f13=dev_f13,
        dev_f19=dev_f19,
        eval_a_f13=eval_a_f13,
        eval_a_f19=eval_a_f19,
        eval_b_z15=eval_b_z15,
        eval_b_f17=eval_b_f17,
        eval_c_f7=eval_c_f7,
    )
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits):
    """Enforce zero seed overlap across all splits, zero dev/eval permutation overlap,
    and exact separation of observed true edges, planted lies, and held-out true edges.
    """
    seen_seeds = set()
    for name, (pub, ans) in splits.items():
        seeds = ans["seeds"].tolist()
        for s in seeds:
            require(s not in seen_seeds, f"Duplicate seed {s} in split {name}")
            seen_seeds.add(s)

        W, n_ops, M_obs, _ = pub["obs_edges"].shape
        N = int(pub["N"])
        for w in range(W):
            for op in range(n_ops):
                obs = [tuple(x) for x in pub["obs_edges"][w, op].tolist()]
                is_t = ans["is_true"][w, op].tolist()
                held = [tuple(x) for x in ans["held_edges"][w, op].tolist()]
                true_obs = {e for e, y in zip(obs, is_t) if y == 1}
                lies = {e for e, y in zip(obs, is_t) if y == 0}
                held_set = set(held)
                require(len(obs) == len(set(obs)), f"Duplicate obs edge in {name}[{w},{op}]")
                require(len(true_obs) + len(held_set) == N, f"True edge count mismatch in {name}[{w},{op}]")
                require(true_obs.isdisjoint(held_set), f"Obs/held overlap in {name}[{w},{op}]")
                require(lies.isdisjoint(true_obs | held_set), f"Lie collides with true edge in {name}[{w},{op}]")

    # Verify zero secret-permutation overlap between dev and eval_a for both F_13 and F_19
    for field in ("f13", "f19"):
        dev_perms = {tuple(p.tolist()) for p in splits[f"dev_{field}"][1]["perms"]}
        eval_perms = {tuple(p.tolist()) for p in splits[f"eval_a_{field}"][1]["perms"]}
        require(dev_perms.isdisjoint(eval_perms), f"Permutation collision between dev_{field} and eval_a_{field}")

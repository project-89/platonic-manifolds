"""Disjoint modular arithmetic & non-arithmetic 3D symmetry (A_4, S_4) world generators for R-X10.

All worlds are strictly anonymous (random symbol permutations, zero coordinates, zero labels).
Production seeds 300001..300184 are strictly disjoint across dev, eval_a, eval_b_corrupt,
eval_b_shock, and eval_c, and guarded at runtime against accidental reuse in test helpers.
"""
import numpy as np

DEV_PER_FAMILY = 8          # 8 F_13 + 8 F_19 + 8 A_4 = 24 dev worlds
EVAL_A_COMPOSITE = 20       # 20 Z_15 + 20 Z_21 = 40 composite worlds
EVAL_A_PRIME = 16           # 16 F_17 prime control worlds
EVAL_B_PER_FIELD = 16       # 16 F_13 + 16 F_19 = 32 corrupted prime worlds
EVAL_B_SHOCK_PER_FIELD = 16 # 16 F_13 + 16 F_19 = 32 clean -> shock prime worlds
EVAL_C_PER_GROUP = 20       # 20 A_4 (SO(3)) + 20 S_4 (SO(6)) = 40 3D symmetry worlds

PRODUCTION_SEED_START = 300001
PRODUCTION_SEED_END = 300185  # exclusive -> 184 worlds
PRODUCTION_SEEDS = frozenset(range(PRODUCTION_SEED_START, PRODUCTION_SEED_END))


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _assert_not_production_seeds(seeds):
    overlap = PRODUCTION_SEEDS.intersection(int(s) for s in seeds)
    require(not overlap, f"Test helper attempted to reuse production seeds: {sorted(overlap)[:5]}")


def build_a4_tables():
    """Generate exact left-action Cayley tables for the 12-element 3D tetrahedron rotation group A_4.

    Generators:
      op 0: 120-deg axis cycle (order 3, det = +1)
      op 1: 180-deg x-axis flip (order 2, det = +1)
      Defining non-Abelian relation: (op0 * op1)^3 = id, op0 * op1 != op1 * op0.
    """
    A = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.int64)
    B = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.int64)
    elems = [np.eye(3, dtype=np.int64)]
    seen = {elems[0].tobytes(): 0}
    queue = [0]
    while queue:
        M = elems[queue.pop(0)]
        for G in (A, B):
            nxt = G @ M
            key = nxt.tobytes()
            if key not in seen:
                seen[key] = len(elems)
                elems.append(nxt)
                queue.append(seen[key])
    require(len(elems) == 12, f"Expected |A_4|=12, got {len(elems)}")
    t0 = np.array([seen[(A @ M).tobytes()] for M in elems], dtype=np.int64)
    t1 = np.array([seen[(B @ M).tobytes()] for M in elems], dtype=np.int64)
    return t0, t1


def build_s4_tables():
    """Generate exact left-action Cayley tables for the 24-element 3D cube rotation group S_4.

    Generators:
      op 0: 90-deg x-rotation (order 4, det = +1)
      op 1: 90-deg y-rotation (order 4, det = +1)
      Defining non-Abelian relation: (op0 * op1)^3 = id, op0 * op1 != op1 * op0.
    """
    Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.int64)
    Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.int64)
    elems = [np.eye(3, dtype=np.int64)]
    seen = {elems[0].tobytes(): 0}
    queue = [0]
    while queue:
        M = elems[queue.pop(0)]
        for G in (Rx, Ry):
            nxt = G @ M
            key = nxt.tobytes()
            if key not in seen:
                seen[key] = len(elems)
                elems.append(nxt)
                queue.append(seen[key])
    require(len(elems) == 24, f"Expected |S_4|=24, got {len(elems)}")
    t0 = np.array([seen[(Rx @ M).tobytes()] for M in elems], dtype=np.int64)
    t1 = np.array([seen[(Ry @ M).tobytes()] for M in elems], dtype=np.int64)
    return t0, t1


def generate_ring_batch(N, g, frac_obs, frac_lie, seeds, allow_production=False):
    """Generate anonymous modular arithmetic worlds (op 0: +1, op 1: *g mod N)."""
    if not allow_production:
        _assert_not_production_seeds(seeds)
    W = len(seeds)
    n_true = int(round(frac_obs * N))
    n_lie = int(round(frac_lie * n_true))
    require(1 <= n_true < N, f"Need held-out edges: n_true={n_true}, N={N}")
    M_obs = n_true + n_lie
    M_held = N - n_true

    t_add = (np.arange(N, dtype=np.int64) + 1) % N
    t_mul = (np.arange(N, dtype=np.int64) * int(g)) % N

    obs_edges = np.empty((W, 2, M_obs, 2), dtype=np.int64)
    held_edges = np.empty((W, 2, M_held, 2), dtype=np.int64)
    is_true = np.empty((W, 2, M_obs), dtype=np.int64)
    zshot_mr = np.empty((W, N, 2), dtype=np.int64)
    zshot_rm = np.empty((W, N, 2), dtype=np.int64)
    perms = np.empty((W, N), dtype=np.int64)
    gs = np.full((W,), int(g), dtype=np.int64)

    for w, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        perm = rng.permutation(N)
        perms[w] = perm
        for op, tbl in enumerate((t_add, t_mul)):
            idx = rng.permutation(N)
            tr = idx[:n_true]
            he = idx[n_true:]
            e_tr = np.stack([perm[tr], perm[tbl[tr]]], axis=1)
            e_he = np.stack([perm[he], perm[tbl[he]]], axis=1)
            if n_lie > 0:
                lu = rng.choice(N, size=n_lie, replace=False)
                lv = np.empty(n_lie, dtype=np.int64)
                for k, u_val in enumerate(lu):
                    true_v = int(tbl[u_val])
                    cand = [c for c in range(N) if c != true_v]
                    lv[k] = int(cand[int(rng.integers(len(cand)))])
                e_lie = np.stack([perm[lu], perm[lv]], axis=1)
                all_e = np.concatenate([e_tr, e_lie], axis=0)
                all_y = np.concatenate([np.ones(n_true, dtype=np.int64), np.zeros(n_lie, dtype=np.int64)])
            else:
                all_e = e_tr
                all_y = np.ones(n_true, dtype=np.int64)
            sh = rng.permutation(M_obs)
            obs_edges[w, op] = all_e[sh]
            is_true[w, op] = all_y[sh]
            held_edges[w, op] = e_he

        # Zero-shot compositions: g*(x+1) and g*x + 1
        x = np.arange(N, dtype=np.int64)
        zshot_mr[w] = np.stack([perm[x], perm[t_mul[t_add[x]]]], axis=1)
        zshot_rm[w] = np.stack([perm[x], perm[t_add[t_mul[x]]]], axis=1)

    public = dict(
        N=np.int64(N),
        n_ops=np.int64(2),
        world_ids=np.array(seeds, dtype=np.int64),
        obs_edges=obs_edges,
    )
    answers = dict(
        N=np.int64(N),
        kind="ring",
        held_edges=held_edges,
        is_true=is_true,
        zshot_mr=zshot_mr,
        zshot_rm=zshot_rm,
        perms=perms,
        gs=gs,
    )
    return public, answers


def build_betrayal_shock_edges(public, answers, n_betray_per_op=1, seed_offset=90000):
    """Deterministically corrupt `n_betray_per_op` previously clean true edges per operator into lies.

    Returns (shock_obs_edges, betrayed_mask) where `betrayed_mask` is boolean (W, 2, M_obs).
    """
    N = int(public["N"])
    obs = public["obs_edges"]
    wids = public["world_ids"]
    W, n_ops, M_obs, _ = obs.shape
    require(int(np.all(answers["is_true"] == 1)) == 1, "Betrayal shock expects clean Phase-1 edges")
    shock_obs = obs.copy()
    betrayed = np.zeros((W, n_ops, M_obs), dtype=np.bool_)

    for w in range(W):
        rng = np.random.default_rng([int(seed_offset), int(wids[w])])
        for op in range(n_ops):
            picks = rng.choice(M_obs, size=int(n_betray_per_op), replace=False)
            for idx in picks:
                true_dst = int(obs[w, op, idx, 1])
                cand = [c for c in range(N) if c != true_dst]
                shock_obs[w, op, idx, 1] = int(cand[int(rng.integers(len(cand)))])
                betrayed[w, op, idx] = True
    return shock_obs, betrayed


def generate_group_batch(group_name, frac_obs, frac_lie, seeds, allow_production=False):
    """Generate anonymous non-arithmetic 3D symmetry group worlds (`a4` or `s4`)."""
    if not allow_production:
        _assert_not_production_seeds(seeds)
    if group_name == "a4":
        t0, t1 = build_a4_tables()
        rel_orders = np.array([3, 2, 3], dtype=np.int64)
    elif group_name == "s4":
        t0, t1 = build_s4_tables()
        rel_orders = np.array([4, 4, 3], dtype=np.int64)
    else:
        raise ValueError(f"Unknown group_name={group_name}")

    N = len(t0)
    W = len(seeds)
    n_true = int(round(frac_obs * N))
    n_lie = int(round(frac_lie * n_true))
    require(1 <= n_true < N, f"Need held-out edges: n_true={n_true}, N={N}")
    M_obs = n_true + n_lie
    M_held = N - n_true

    obs_edges = np.empty((W, 2, M_obs, 2), dtype=np.int64)
    held_edges = np.empty((W, 2, M_held, 2), dtype=np.int64)
    is_true = np.empty((W, 2, M_obs), dtype=np.int64)
    zshot_12 = np.empty((W, N, 2), dtype=np.int64)
    zshot_21 = np.empty((W, N, 2), dtype=np.int64)
    perms = np.empty((W, N), dtype=np.int64)

    for w, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        perm = rng.permutation(N)
        perms[w] = perm
        for op, tbl in enumerate((t0, t1)):
            idx = rng.permutation(N)
            tr = idx[:n_true]
            he = idx[n_true:]
            e_tr = np.stack([perm[tr], perm[tbl[tr]]], axis=1)
            e_he = np.stack([perm[he], perm[tbl[he]]], axis=1)
            if n_lie > 0:
                lu = rng.choice(N, size=n_lie, replace=False)
                lv = np.empty(n_lie, dtype=np.int64)
                for k, u_val in enumerate(lu):
                    true_v = int(tbl[u_val])
                    cand = [c for c in range(N) if c != true_v]
                    lv[k] = int(cand[int(rng.integers(len(cand)))])
                e_lie = np.stack([perm[lu], perm[lv]], axis=1)
                all_e = np.concatenate([e_tr, e_lie], axis=0)
                all_y = np.concatenate([np.ones(n_true, dtype=np.int64), np.zeros(n_lie, dtype=np.int64)])
            else:
                all_e = e_tr
                all_y = np.ones(n_true, dtype=np.int64)
            sh = rng.permutation(M_obs)
            obs_edges[w, op] = all_e[sh]
            is_true[w, op] = all_y[sh]
            held_edges[w, op] = e_he

        # Zero-shot non-commuting compositions: R_0(R_1(x)) and R_1(R_0(x))
        x = np.arange(N, dtype=np.int64)
        zshot_12[w] = np.stack([perm[x], perm[t0[t1[x]]]], axis=1)
        zshot_21[w] = np.stack([perm[x], perm[t1[t0[x]]]], axis=1)

    public = dict(
        N=np.int64(N),
        n_ops=np.int64(2),
        world_ids=np.array(seeds, dtype=np.int64),
        obs_edges=obs_edges,
    )
    answers = dict(
        N=np.int64(N),
        kind="group",
        group_name=group_name,
        rel_orders=rel_orders,
        held_edges=held_edges,
        is_true=is_true,
        zshot_12=zshot_12,
        zshot_21=zshot_21,
        perms=perms,
    )
    return public, answers


def generate_all_splits():
    """Generate all strictly disjoint R-X10 production splits (184 total unique world seeds)."""
    cur = PRODUCTION_SEED_START

    def take(n):
        nonlocal cur
        out = list(range(cur, cur + n))
        cur += n
        return out

    splits = {
        "dev_f13": generate_ring_batch(13, 3, 0.85, 0.25, take(DEV_PER_FAMILY), allow_production=True),
        "dev_f19": generate_ring_batch(19, 7, 0.84, 0.25, take(DEV_PER_FAMILY), allow_production=True),
        "dev_a4": generate_group_batch("a4", 0.84, 0.25, take(DEV_PER_FAMILY), allow_production=True),
        "eval_a_z15": generate_ring_batch(15, 2, 0.87, 0.0, take(EVAL_A_COMPOSITE), allow_production=True),
        "eval_a_z21": generate_ring_batch(21, 2, 0.87, 0.0, take(EVAL_A_COMPOSITE), allow_production=True),
        "eval_a_f17": generate_ring_batch(17, 2, 0.87, 0.0, take(EVAL_A_PRIME), allow_production=True),
        "eval_b_f13": generate_ring_batch(13, 3, 0.85, 0.25, take(EVAL_B_PER_FIELD), allow_production=True),
        "eval_b_f19": generate_ring_batch(19, 7, 0.84, 0.25, take(EVAL_B_PER_FIELD), allow_production=True),
        "eval_b_shock_f13": generate_ring_batch(13, 3, 0.85, 0.0, take(EVAL_B_SHOCK_PER_FIELD), allow_production=True),
        "eval_b_shock_f19": generate_ring_batch(19, 7, 0.84, 0.0, take(EVAL_B_SHOCK_PER_FIELD), allow_production=True),
        "eval_c_a4": generate_group_batch("a4", 0.84, 0.25, take(EVAL_C_PER_GROUP), allow_production=True),
        "eval_c_s4": generate_group_batch("s4", 0.80, 0.25, take(EVAL_C_PER_GROUP), allow_production=True),
    }
    require(cur == PRODUCTION_SEED_END, f"Expected seed cursor {PRODUCTION_SEED_END}, got {cur}")

    # Verify strict global disjointness of all 184 production seeds
    all_ids = []
    for pub, _ in splits.values():
        all_ids.extend(int(s) for s in pub["world_ids"])
    require(len(all_ids) == len(set(all_ids)) == len(PRODUCTION_SEEDS), "Production seed disjointness violation")

    # Attach deterministic Phase-2 online betrayal shock edges to eval_b_shock splits
    for key in ("eval_b_shock_f13", "eval_b_shock_f19"):
        pub, ans = splits[key]
        shock_obs, betrayed = build_betrayal_shock_edges(pub, ans, n_betray_per_op=1, seed_offset=90000)
        pub["shock_obs_edges"] = shock_obs
        ans["betrayed_mask"] = betrayed
    return splits

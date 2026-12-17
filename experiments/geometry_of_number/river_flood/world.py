"""Anonymous Z_16 relational walk generator with strict split separation.

Readers receive ONLY `walks` (integer anonymous room IDs in 0..15).
Private geometry (`perms`, `modes`, `sw_times`, `true_P`) stays exclusively in
the answer bundle consumed by `score.py`.
"""
import hashlib
import numpy as np

N = 16
T = 120
BETA = 2.5
WARMUP = 20
PRE_FLOOD_T = 44
POST_FLOOD_T = 84

MODES = ("steady_near", "switch_near_far", "river_flood_return", "steady_uniform")
REVERSE_MODES = ("steady_far", "far_near_far")

DEV_SEED_START = 120001
DEV_PER_MODE = 16       # 64 total
EVAL_SEED_START = 121001
EVAL_PER_MODE = 40      # 160 total
REVERSE_SEED_START = 122001
REVERSE_PER_MODE = 20   # 40 total

IDX = np.arange(N)
RING_D = np.minimum(np.abs(IDX[:, None] - IDX[None, :]),
                    N - np.abs(IDX[:, None] - IDX[None, :]))
RING_COS = np.cos(2.0 * np.pi * RING_D / N)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def transition_matrix(beta, regime):
    """Exact Markov transition matrix on Z_16 without self-loops."""
    if regime == "near":
        logits = beta * RING_COS
    elif regime == "far":
        logits = -beta * RING_COS
    elif regime == "uniform":
        logits = np.zeros((N, N), dtype=float)
    else:
        raise ValueError(f"Unknown regime {regime}")
    logits = logits.copy()
    np.fill_diagonal(logits, -1e9)
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    np.fill_diagonal(P, 0.0)
    P /= P.sum(axis=1, keepdims=True)
    return P


def generate_split(seed_start, per_mode, beta=BETA, horizon=T, reverse=False):
    """Generate a split returning `(public_walks, private_answers)`."""
    P_near = transition_matrix(beta, "near")
    P_far = transition_matrix(beta, "far")
    P_unif = transition_matrix(0.0, "uniform")
    n_modes = 2 if reverse else 4
    n = n_modes * per_mode
    seeds = np.arange(seed_start, seed_start + n, dtype=np.int64)
    modes = np.repeat(np.arange(n_modes, dtype=np.int64), per_mode)
    walks = np.zeros((n, horizon + 1), dtype=np.int64)
    true_P = np.zeros((n, horizon, N), dtype=np.float64)
    perms = np.zeros((n, N), dtype=np.int64)
    sw_times = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        rng = np.random.default_rng([int(seeds[i]), 8801])
        perm = rng.permutation(N)
        perms[i] = perm
        m = int(modes[i])
        if not reverse:
            if m == 0:
                regs = np.zeros(horizon, dtype=np.int64)
            elif m == 1:
                sw = int(rng.integers(45, 65))
                sw_times[i] = sw
                regs = np.zeros(horizon, dtype=np.int64)
                regs[sw:] = 1
            elif m == 2:
                sw_times[i] = 45
                regs = np.zeros(horizon, dtype=np.int64)
                regs[45:85] = 1
            else:
                regs = np.full(horizon, 2, dtype=np.int64)
        else:
            if m == 0:
                regs = np.ones(horizon, dtype=np.int64)
            else:
                sw_times[i] = 45
                regs = np.ones(horizon, dtype=np.int64)
                regs[45:85] = 0

        pos = int(rng.integers(0, N))
        walks[i, 0] = perm[pos]
        for t in range(horizon):
            P_ring = P_near if regs[t] == 0 else (P_far if regs[t] == 1 else P_unif)
            p_ring = P_ring[pos]
            p_anon = np.zeros(N, dtype=np.float64)
            p_anon[perm] = p_ring
            true_P[i, t] = p_anon
            pos = int(rng.choice(N, p=p_ring))
            walks[i, t + 1] = perm[pos]

    require(np.all(walks[:, :-1] != walks[:, 1:]), "Self-loop generated")
    require(np.all((walks >= 0) & (walks < N)), "Walk out of range")
    answers = dict(
        seeds=seeds,
        modes=modes,
        perms=perms,
        sw_times=sw_times,
        true_P=true_P,
        walks=walks,
        reverse=np.array(reverse, dtype=bool),
    )
    return walks.copy(), answers


def walk_digests(walks):
    return {hashlib.sha256(row.tobytes()).hexdigest() for row in walks}


def assert_disjoint(*splits):
    """Fail-closed check: zero seed overlap and zero walk-sequence overlap across splits."""
    seen_seeds = set()
    seen_walks = set()
    for name, walks, answers in splits:
        s = set(int(x) for x in answers["seeds"])
        w = walk_digests(walks)
        require(len(s) == len(answers["seeds"]), f"Duplicate seeds inside {name}")
        require(seen_seeds.isdisjoint(s), f"Seed overlap involving {name}")
        require(seen_walks.isdisjoint(w), f"Walk overlap involving {name}")
        seen_seeds |= s
        seen_walks |= w

"""M3D-11. Fit neighborhoods from measured inputs before revealing any bends."""

import numpy as np

from . import native_atlas as native
from .adapter import require
from .dimension_atlas import BUDGET, insert_queries, start
from .readout import continuous_weights

GROUPS = ("CO2", "N2O", "HCN", "FHF")
ARMS = ("base", "static", "response")
METHODS = ("live", "direct", "fixed", "shuffled")
WIDTH, P, Q = 16, 1., .5
SEED, SHUFFLE_SEED = 20261219, 20261229


def inputs(rows):
    require(len(rows) == 25 and all(set(r) == {"id", "group", "base", "static", "stretch"}
                                   for r in rows), "Unexpected atlas fields or count")
    require(len({r["id"] for r in rows}) == len(rows), "Duplicate frame")
    groups = [r["group"] for r in rows]
    require([groups.count(g) for g in GROUPS] == [5, 5, 10, 5], "Group coverage drift")

    def column(key, size):
        x = np.asarray([r[key] for r in rows], dtype=float)
        require(x.shape == (25, size) and np.isfinite(x).all(), f"Invalid {key}")
        return x

    base, static, stretch = column("base", 15), column("static", 3), column("stretch", 3)
    # Two identical channels reduce native.affinity to a single standardized vector.
    return {arm: np.repeat(np.column_stack((base, extra))[:, None, :], 2, axis=1)
            for arm, extra in zip(ARMS, (np.zeros_like(static), static, stretch), strict=True)}


def derangement(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p


def solve(ref, query, seed, permutation, *, budget=BUDGET):
    kernel, edges, direct, scale = native.affinity(ref, query)
    _, bath = native.settle(kernel, dim=WIDTH, p=P, steps=budget, seed=seed, tol=1e-6,
                            Z_init=start(len(ref), WIDTH, seed))
    require(bath.monotone_legal and bath.n_accepted_steps <= budget, "Invalid reference solve")
    anchors = bath.Z_anchors.copy()
    # Shuffle only the incoming edges. Anchor identities and labels stay in place.
    shuffled = np.ascontiguousarray(edges[:, permutation])
    require(np.array_equal(shuffled[:, np.argsort(permutation)], edges), "Shuffle recovery failed")
    fixed, live, motion = insert_queries(edges, bath, Q)
    _, control, shuffled_motion = insert_queries(shuffled, bath, Q)
    require(np.array_equal(bath.Z_anchors, anchors), "Query moved anchors")

    similarity = dict(live=live @ anchors.T, direct=direct, fixed=fixed @ anchors.T,
                      shuffled=control @ anchors.T)
    weights, beta, caps = {}, {}, {}
    for method, sim in similarity.items():
        w, b, cap = continuous_weights(sim)
        weights[method], beta[method], caps[method] = w.tolist(), b.tolist(), int(cap.sum())
    return dict(scale=scale.tolist(), anchors=anchors.tolist(), edges=edges.tolist(),
                pr=float(bath.pr), steps=int(bath.n_accepted_steps), stop=bath.stop_reason,
                converged=bool(bath.converged), gradient=float(bath.final_rel_grad),
                monotone=bool(bath.monotone_legal), capital=list(bath.capital_history),
                motion=dict(live=motion, shuffled=shuffled_motion), weights=weights,
                similarity={k: v.tolist() for k, v in similarity.items()}, beta=beta, caps=caps)


def measure(rows, reverse=False):
    features = inputs(rows)
    folds, jobs = {}, []
    for i, group in enumerate(GROUPS):
        train = [j for j, r in enumerate(rows) if r["group"] != group]
        test = [j for j, r in enumerate(rows) if r["group"] == group]
        perm = derangement(len(train), SHUFFLE_SEED + i)
        folds[group] = dict(train=[rows[j]["id"] for j in train], test=[rows[j]["id"] for j in test],
                            seed=SEED+i, shuffle_seed=SHUFFLE_SEED+i, permutation=perm.tolist(),
                            arms=dict.fromkeys(ARMS))
        jobs.extend((group, arm, train, test, perm) for arm in ARMS)
    for group, arm, train, test, perm in (reversed(jobs) if reverse else jobs):
        x = features[arm]
        fold = folds[group]
        fold["arms"][arm] = solve(x[train], x[test], fold["seed"], perm)
    return folds

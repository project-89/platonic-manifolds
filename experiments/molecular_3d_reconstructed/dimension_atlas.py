"""M3D-07. Nested width starts and paired reference/insertion exponents."""

from dataclasses import replace

import numpy as np
from scipy.special import i0e, i1e

from . import native_atlas as native
from .adapter import require
from .native_run import encode
from .native_summary import FAMILIES
from .readout import continuous_weights
from .transition_atlas import train_targets
from .transition_summary import ARMS, LIVE, TARGETS

BUDGET = 6400


def start(n, dim, seed):
    """Draw whole blocks. A wider single draw would scramble the shared rows."""
    require(dim in (16, 32), "Width outside plan")
    rng = np.random.default_rng(seed)
    first = rng.standard_normal((n, 16))
    if dim == 16:
        return first
    return np.column_stack((first, rng.standard_normal((n, 16))))


def insert_queries(cross, bath, q):
    """Recompute query motion from the initial affinity, with fixed anchors."""
    field = bath if q == bath.p else replace(bath, gamma_self=bath.gamma_self * (q / bath.p))
    fixed = native.insert(cross, field)
    edges = cross.copy()
    z = field.Z_anchors
    for i in range(8):
        state = fixed if i == 0 else native.insert(edges, field)
        edges += ((state @ z.T) * i1e(edges) / i0e(edges) - 2 * edges / 25) / 8
    query = native.insert(edges, field)
    motion = np.linalg.norm(edges - cross, axis=1) / np.linalg.norm(cross, axis=1)
    require(np.isfinite(motion).all() and motion.min() > 0 and edges.min() > 0,
            "Invalid or stationary insertion")
    return fixed, query, motion.tolist()


def vote(similarity, labels, test_ids, states):
    weights, beta, capped = continuous_weights(similarity)
    pred = weights @ labels
    require(np.isfinite(pred).all(), "Invalid prediction")
    rows, offset = {}, 0
    for rid in test_ids:
        stop = offset + 2 * len(states[rid]["live"])
        rows[rid] = pred[offset:stop].reshape(-1, 2, len(TARGETS)).tolist()
        offset = stop
    require(len(pred) == offset, "Incomplete fold")
    return rows, dict(beta=beta.tolist(), capped=capped.tolist()), weights


def holdout(paths, states, family, dim, p, reverse=False, *, budget=BUDGET):
    train = [row for row in paths if row["family"] != family]
    train_ids = [row["id"] for row in train]
    test_ids = [row["id"] for row in paths if row["family"] == family]
    require(test_ids == FAMILIES[family] and set(train_ids).isdisjoint(test_ids),
            "Family overlap or missing test path")
    seed = native.SEED + native.FAMILIES.index(family)
    labels = np.concatenate([train_targets(row) for row in train])

    def stack(ids, arm):
        x = np.concatenate([states[rid][arm] for rid in ids])
        return x.reshape(-1, 2, x.shape[-1])

    fits, predictions, diagnostics, votes = {}, {}, {}, {}
    for arm in (reversed(ARMS) if reverse else ARMS):
        ref_arm = "live" if arm in ("clamp", "swap") else arm
        kernel, cross, direct, scale = native.affinity(stack(train_ids, ref_arm), stack(test_ids, arm))
        # Only exact reference duplicates share a solution. Query rows are always separate.
        key = "last" if arm == "uniform" else ref_arm
        if key not in fits:
            _, bath = native.settle(kernel, dim=dim, p=p, steps=budget, seed=seed, tol=1e-6,
                                    Z_init=start(len(kernel), dim, seed))
            require(bath.monotone_legal and bath.n_accepted_steps <= budget, "Bad capital trajectory")
            fits[key] = kernel, bath
        original, bath = fits[key]
        require(np.array_equal(kernel, original), "Shared reference affinity changed")
        z = bath.Z_anchors
        fixed, query, motion = insert_queries(cross, bath, p)
        diag = dict(scale=scale.tolist(), motion=motion, pr=float(bath.pr),
                    steps=int(bath.n_accepted_steps), converged=bool(bath.converged),
                    stop=bath.stop_reason, gradient=float(bath.final_rel_grad),
                    monotone=bool(bath.monotone_legal), capital=list(bath.capital_history))
        if ref_arm == "live":
            diag.update(anchors=z.tolist(), queries=query.tolist())
        diagnostics[arm] = diag
        for name, sim in (("atlas", query @ z.T), ("fixed", fixed @ z.T), ("direct", direct)):
            method = f"{arm}/{name}"
            predictions[method], votes[method], w = vote(sim, labels, test_ids, states)
            if method == LIVE:
                weights = w.tolist()
        if arm == "live":
            q = 1. if p == .5 else .5
            _, alt, motion = insert_queries(cross, bath, q)
            rows, flags, w = vote(alt @ z.T, labels, test_ids, states)
            crossed = dict(family=family, q=q, predictions=rows, weights=w.tolist(),
                           queries=alt.tolist(), motion=motion, **flags)

    for arm in ("clamp", "swap"):
        require(all(diagnostics[arm][k] == diagnostics["live"][k] for k in ("scale", "anchors")),
                "Query-only intervention moved anchors")
    for name in ("atlas", "fixed", "direct"):
        require(predictions["last/" + name] == predictions["uniform/" + name],
                "Uniform control changed prediction")
    fold = dict(family=family, seed=seed, train=train_ids, test=test_ids, predictions=predictions,
                diagnostics=diagnostics, weights=weights, votes=votes)
    return fold, crossed, len(fits)


def measure(parent, baseline, cell, bundle, reverse=False):
    name, dim, p = cell
    folds, crossed, solves = [], [], 0
    for family, old in zip(native.FAMILIES, baseline["folds"], strict=True):
        fold, extra, n = holdout(parent["paths"], parent["states"], family, dim, p, reverse)
        require(all(fold[k] == old[k] for k in ("family", "seed", "train", "test")),
                "Baseline split drift")
        require(all(fold["predictions"][a + "/direct"] == old["predictions"][a + "/direct"]
                    for a in ARMS), "Direct baseline changed")
        folds.append(fold)
        crossed.append(extra)
        solves += n
    if dim == 16 and p == .5:
        require(encode(folds) == encode(baseline["folds"]), "6400-step parity failed")
    return dict(name=name, dim=dim, p=p, pre_run_bundle_sha256=bundle,
                folds=folds, crossed=crossed, solves=solves)

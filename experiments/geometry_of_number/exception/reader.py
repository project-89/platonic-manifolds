"""Only the ordered positives go in. No access to generator, arm, seed or answers."""
import numpy as np

from ..living.study import require
from ..unknown_rules import chain


def infer(examples, readings):
    rows = chain.inputs(6)
    subsets = rows[1:]
    codes = chain.address(examples[:, :, None, :] * subsets[None, None])
    means = {m: signal[codes].mean(axis=1) for m, signal in readings.items()}
    fits = {m: np.where(np.abs(y) >= 1-chain.TOL, (y < 0).astype(int), -1)
            for m, y in means.items()}
    fit = fits["live"]
    parity = examples @ subsets.T % 2
    fits["direct"] = np.where((parity == parity[:, :1]).all(1), parity[:, 0], -1)
    require(all(np.array_equal(fit, v) for v in fits.values()), "rule controls")
    require(((fit >= 0).sum(axis=1) == 1).all(), "unique affine rule")
    support = subsets[fit.argmax(axis=1)]
    valid = (support @ rows.T) % 2 == fit.max(axis=1, keepdims=True)
    addresses = chain.address(examples)
    observed = np.eye(64, dtype=bool)[addresses]
    complete = observed.any(axis=1)
    require((complete.sum(axis=1) == 17).all() and (~complete | valid).all(), "inliers")
    unseen = np.nonzero(valid & ~complete)[1].reshape(len(valid), 15)
    # Prefix excludes the target of the next observed transition.
    pool = valid[:, None] & ~np.logical_or.accumulate(observed[:, :-1], axis=1)
    distance = np.abs(examples[:, :-1, None, :]-rows).sum(axis=-1)
    weights = 4.**(1-distance)
    total = (pool*weights).sum(axis=2)
    w = np.take_along_axis(weights, unseen[:, None, :], axis=2)
    q = w/total[:, :, None]
    require(((0 < q) & (q < 1)).all(), "opportunity probability")
    return dict(valid=valid, unseen=unseen, support=support, addresses=addresses,
                total=total, w=w, q=q, **means)


def tie_keys(n):
    def permutations(tag):
        return np.stack([np.random.default_rng([tag, i]).permutation(15) for i in range(n)])
    return dict(tie=permutations(909), perm=permutations(910))


def likelihood(q):
    return -np.log1p(-q).sum(axis=1)


def plan(view, runs):
    q = view["q"]
    keys = tie_keys(len(q))
    live = runs["live"]["probe"]
    mixed = np.take_along_axis(live, keys["perm"], axis=1)
    restored = np.take_along_axis(mixed, keys["perm"].argsort(axis=1), axis=1)
    physical = {k: v["probe"] for k, v in runs.items()}
    physical.update(scrambled=mixed, restored=restored,
                    common=np.broadcast_to(runs["live"]["common"], live.shape))
    scores = {k: np.round(x, 9) for k, x in physical.items()}
    scores.update(mass=-q.sum(axis=1), proximity=-view["w"].sum(axis=1),
                  local=-likelihood(q), random=np.zeros_like(live))
    return {k: np.lexsort((keys["tie"], v), axis=1) for k, v in scores.items()}

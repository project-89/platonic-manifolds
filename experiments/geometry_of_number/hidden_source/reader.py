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
    steps = np.abs(examples[:, :-1, None, :]-rows).sum(axis=-1)
    counts = np.stack([(pool & (steps == j)).sum(axis=2) for j in range(1, 7)], axis=2)
    dist = np.take_along_axis(steps, unseen[:, None], axis=2)-1
    moves = np.count_nonzero(np.diff(examples, axis=1), axis=2)
    arrival = np.eye(6)[moves-1]
    require((counts.sum(axis=2) == np.arange(31, 15, -1)).all() and
            ((counts*arrival).sum(axis=2) > 0).all(), "prefix")
    avail = counts/counts.sum(axis=2, keepdims=True)
    unit = np.ones_like(avail[:, :, :1])
    signals = np.concatenate((arrival, avail, unit/16, unit*0), axis=2)
    return dict(valid=valid, addresses=addresses, unseen=unseen, counts=counts, dist=dist,
                arrival=arrival, avail=avail, signals=signals, **means)


def keys(n):
    def permutations(tag, size):
        return np.stack([np.random.default_rng([tag, i]).permutation(size) for i in range(n)])
    return dict(tie=permutations(1091, 15), shuffle=permutations(1092, 17),
                owner=permutations(1093, 15))


def profiles(view, sensors):
    out = {}
    for mode, state in sensors.items():
        pulse = state["probe"]
        difference = pulse[:, -1:]-pulse[:, :-1]
        observed, base, unit = difference[:, :6], difference[:, 6:12], difference[:, 12:]
        if mode == "frozen":
            require((difference == 0).all(), "unequal frozen probes")
            out[mode] = np.ones_like(base)
        else:
            require((unit > 0).all(), "no calibration response")
            out[mode] = (observed+unit)/(base+unit)
    out["frequency"] = 1+view["arrival"].sum(axis=1)
    out["count"] = out["frequency"]/(1+view["avail"].sum(axis=1))
    return out


def classify(view, profile):
    # Initial distance frequencies are independent of the starting row in a coset.
    bins = view["counts"][:, 0]
    distances = np.arange(1, 7)
    avg = bins @ distances/bins.sum(axis=1)
    labels = {}
    for mode, weights in profile.items():
        pref = bins*weights
        shift = (pref @ distances)/pref.sum(axis=1)-avg
        labels[mode] = np.where(shift < -.5, 0, np.where(shift > .5, 1, 2))
    return labels


def opportunity(view, weights):
    require((weights > 0).all(), "positive preference")
    w = np.take_along_axis(weights[:, None], view["dist"], axis=2)
    total = (view["counts"]*weights[:, None]).sum(axis=2)
    q = w/total[:, :, None]
    require(((q > 0) & (q < 1)).all(), "shares")
    return q


def drives(view, shuffled, profile):
    inputs = {m: opportunity(shuffled if m == "shuffled" else view, w)
              for m, w in profile.items()}
    inputs["transfer"] = opportunity(view, profile["shuffled"])
    return inputs


def plan(banks, drive, keys):
    pulses = {m: s["probe"] for m, s in banks.items()}
    pulses["scrambled"] = np.take_along_axis(pulses["live"], keys["owner"], axis=1)
    pulses["restored"] = np.take_along_axis(pulses["scrambled"], keys["owner"].argsort(axis=1), axis=1)
    scores = {m: np.round(y, 9) for m, y in pulses.items()}
    scores.update(count=-drive["count"].sum(axis=1), frequency=-drive["frequency"].sum(axis=1),
                  count_log=np.log1p(-drive["count"]).sum(axis=1),
                  live_sum=-drive["live"].sum(axis=1))
    return {m: np.lexsort((keys["tie"], y), axis=1) for m, y in scores.items()}

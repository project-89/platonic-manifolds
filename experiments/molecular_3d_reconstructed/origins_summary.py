"""M3D-09. Score the two directions jointly and compare forecasts at equal size."""

from math import comb

import numpy as np

from .adapter import require
from .insertion_summary import floors, loss
from .insertion_trace import RULES, SEED, TEST, indices
from .origins_probe import BLOCKS, FULL, SEEDS, SLOTS
from .readout import continuous_weights
from .transition_summary import MARGIN, TARGETS


def attribution(values):
    """Exact discrete Shapley contributions with subset in axis 0."""
    n = len(BLOCKS)
    require(len(values) == 2**n, "Missing subset")
    result = {}
    for i, key in enumerate(BLOCKS):
        bit = 1 << i
        result[key] = sum((values[m | bit]-values[m]) / (n * comb(n-1, m.bit_count()))
                          for m in range(2**n) if not m & bit)
    require(np.max(abs(sum(result.values()) - (values[-1]-values[0]))) < 1e-10,
            "Feature accounting drift")
    return result


def paths(a):
    return dict(R3=float(a[0]), R6=float(a[1]), family=float(a.mean()))


def describe(a):
    return {key: paths(a[:, j]) for j, key in enumerate(TARGETS)}


def by_query(v):
    return paths(np.asarray(v).reshape(2, -1).mean(1))


def equal_size(pred, reference):
    """Descriptive rescaling only. No target information is available."""
    def rms(v):
        return np.sqrt(np.mean(v.reshape(2, -1, 2)**2, axis=1, keepdims=True))

    base, other = rms(reference), rms(pred)
    require(min(base.min(), other.min()) > 0, "Zero forecast RMS")
    out = (pred.reshape(2, -1, 2) * (base / other)).reshape(pred.shape)
    require(np.max(abs(rms(out)-base)) < 1e-12, "Size mismatch")
    return out


def panel(native, fixed, alternatives):
    """One observation per seed. Calculate family averages before the median."""
    wins = (alternatives - native > MARGIN)
    return dict(fixed=describe(fixed), median={
        key: {**dict(zip(TEST, np.median(alternatives[:, :, j], axis=0).tolist())),
              "family": float(np.median(alternatives[:, :, j].mean(1)))}
        for j, key in enumerate(TARGETS)},
        wins={key: {**dict(zip(TEST, wins[:, :, j].sum(0).tolist())),
                    "family": int(((alternatives-native)[:, :, j].mean(1) > MARGIN).sum())}
              for j, key in enumerate(TARGETS)})


def decide(native, fixed, alternatives, caps):
    passed = np.all(fixed[:, 0]-native[:, 0] > MARGIN)
    wins = np.sum(alternatives[:, :, 0]-native[:, 0] > MARGIN, axis=0)
    return "PASS" if passed and wins.min() >= 24 and caps == 0 else "HONEST NULL"


def score_arm(arm, score, primary):
    before, after = arm["before"], arm["after"]
    start = np.stack([score(s) for s in before])
    end = np.stack([score(s) for s in after])
    inner = (end - start).sum(0)
    jumps = (start[1:] - end[:-1]).sum(0)
    require(np.max(abs(end[-1] - start[0] - inner - jumps)) < 1e-10, "Reset loss drift")
    work = {}
    for key, series in arm["work"].items():
        v = np.asarray(series)
        require(v.shape == (9, 76) and np.isfinite(v).all(), "Bad work series")
        work[key] = dict(first=by_query(v[0]), last=by_query(v[-1]), mean=by_query(v.mean(0)))

    final, fixed = end[-1], end[0]
    yhat = np.asarray(after[-1]["pred"])
    alternatives = [arm["shuffles"][str(s)] for s in SEEDS]
    caps = sum(c["caps"] for c in (after[0], after[-1], *alternatives))
    raw = np.stack([score(row) for row in alternatives])
    matched = np.stack([score(row, yhat) for row in alternatives])
    fixed_matched = score(after[0], yhat)
    return dict(work=work, start=describe(start[0]), final=describe(final),
                inner_change=describe(inner), reset_change=describe(jumps),
                terminal_turn=describe(end[-1]-start[-1]),
                by_stage=[dict(start=describe(a), end=describe(b)) for a, b in zip(start, end)],
                raw=panel(final, fixed, raw), matched=panel(final, fixed_matched, matched),
                prior_shuffle=describe(score(arm["shuffles"][str(SEED)])),
                scaled=describe(score(arm["scaled"])), comparison_caps=caps,
                primary=decide(final, fixed_matched, matched, caps) if primary else None)


def features(row, score):
    masks = [row["masks"][str(m)] for m in range(FULL+1)]
    pulls = np.array([m["pull"] for m in masks])
    split = attribution(pulls)
    blocks = {k: dict(pull_norm=by_query(np.linalg.norm(v, axis=1))) for k, v in split.items()}
    methods = {"direct": [m["direct"] for m in masks]}
    for q in RULES:
        for key in ("fixed", "live"):
            methods[q + "/" + key] = [m[q][key] for m in masks]
    endpoints = {}
    for name, cells in methods.items():
        scores = np.stack([score(cell) for cell in cells])
        endpoints[name] = dict(empty=describe(scores[0]), full=describe(scores[-1]))
        for k, benefit in attribution(-scores).items():
            blocks[k][name] = describe(benefit)

    def weights(cell):
        w, _, _ = continuous_weights(np.asarray(cell["state"]) @ z.T)
        require(np.array_equal(w @ ref, cell["pred"]), "Intervention vote drift")
        return w

    require(set(row["omissions"]) == set(BLOCKS) | set(SLOTS), "Missing omission")
    z, ref = np.asarray(row["anchors"]), np.asarray(row["labels"])
    w0 = {q: weights(masks[-1][q]["live"]) for q in RULES}
    omissions = {}
    for key, omission in row["omissions"].items():
        change = np.asarray(omission["pull"]) - pulls[-1]
        info = dict(pull_shift=by_query(np.linalg.norm(change, axis=1)))
        for q in RULES:
            live = omission[q]["live"]
            info[q] = dict(tv=by_query(abs(weights(live)-w0[q]).sum(1)/2),
                           benefit=describe(score(live)-score(masks[-1][q]["live"])))
        omissions[key] = info
    return dict(blocks=blocks, endpoints=endpoints, omissions=omissions)


def summarize(row):
    require(row["queries"] == indices(TEST), "Approach order drift")
    target = np.asarray(row["targets"])
    require(target.shape == (76, 2) and np.isfinite(target).all(), "Incorrect target")
    floor = floors(target)

    def score(cell, reference=None):
        pred = np.asarray(cell["pred"])
        require(pred.shape == target.shape and np.isfinite(pred).all(), "Bad forecast")
        if reference is not None:
            pred = equal_size(pred, reference)
        return loss(pred, target, floor)[0]

    def count_caps(node):
        if isinstance(node, list):
            return sum(count_caps(a) for a in node if isinstance(a, dict))
        if not isinstance(node, dict):
            return 0
        return node.get("caps", 0) + sum(count_caps(v) for v in node.values())

    main = row["name"] == "d16_one"
    arms = {k: score_arm(row["arms"][k], score, main and k == "half") for k in RULES}
    out = dict(arms=arms, name=row["name"], total_caps=count_caps(row),
               direct=describe(score(row["direct"])), zero=describe(loss(0., target, floor)[0]),
               pure=describe(score(row["pure"]["live"])), primary=arms["half"]["primary"])
    if main:
        out["features"] = features(row, score)
    return out

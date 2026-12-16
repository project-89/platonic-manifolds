"""M3D-12. Transfer bend resistance with each test structure's own tension."""

import numpy as np

from .adapter import require

GROUPS = ("N3", "OCN", "NO2", "HCO")
PRIMARY, RAW = "response/live/split", "response/live/raw"
CONTROLS = ("base/live/split", "static/live/split", "response/fixed/split",
            "response/direct/split", "response/shuffled/split", "mean/split", "zero", "tension")
DEADBAND, MARGIN = 1e-4, 2e-4


def vector(values, n=16):
    x = np.asarray(values, dtype=float)
    require(x.shape == (n,) and np.isfinite(x).all(), "Invalid response vector")
    return x


def forecast(weights, y, t, tq):
    """Only the 25 reference labels and the visible query tension enter here."""
    y, t, tq = vector(y, 25), vector(t, 25), vector(tq)
    pred = {"mean/raw": [float(y.mean())]*16, "mean/split": (tq+(y-t).mean()).tolist(),
            "zero": [0.]*16, "tension": tq.tolist()}
    for key, values in weights.items():
        w = np.asarray(values, dtype=float)
        require(w.shape == (16, 25) and w.min() >= 0 and np.max(abs(w.sum(1)-1)) < 1e-12,
                "Invalid vote")
        raw, split = w @ y, tq + w @ (y-t)
        require(np.max(abs((split-raw) - (tq-w @ t))) <= 1e-10, "Tension identity failed")
        pred[key+"/raw"], pred[key+"/split"] = raw.tolist(), split.tolist()
    return pred


def metrics(p, y):
    """A deadband prediction misses either resolved sign. Ignore unresolved truths for signs only."""
    neg, pos = y < -DEADBAND, y > DEADBAND
    pn, pp = p < -DEADBAND, p > DEADBAND
    mse = float(np.mean((p-y)**2))
    return dict(rmse=mse**.5, mse=mse, size=float(np.mean(p*p)), agreement=float(2*np.mean(p*y)),
                negative=int(neg.sum()), positive=int(pos.sum()), unresolved=int((~(neg | pos)).sum()),
                predicted_unresolved=int((~(pn | pp)).sum()), correct=int(((neg & pn) | (pos & pp)).sum()),
                detected=int((neg & pn).sum()), correct_positive=int((pos & pp).sum()),
                false_alarms=int((pos & pn).sum()), missed_negative=int((neg & ~pn).sum()),
                missed_positive=int((pos & ~pp).sum()))


def score(pred, truth, groups, caps):
    y, g = vector(truth), np.asarray(groups)
    require(g.shape == (16,) and all((g == group).sum() == 4 for group in GROUPS),
            "Group coverage drift")
    require({PRIMARY, RAW, *CONTROLS} <= pred.keys(), "Missing controls")
    forecasts = {k: vector(v) for k, v in pred.items()}
    overall = {k: metrics(p, y) for k, p in forecasts.items()}
    by_group = {group: {k: metrics(p[g == group], y[g == group]) for k, p in forecasts.items()}
                for group in GROUPS}

    def beats(other):
        return all(row[other]["rmse"]-row[PRIMARY]["rmse"] > MARGIN for row in by_group.values())

    a, b = overall[PRIMARY], overall[RAW]
    split = (caps == 0 and beats(RAW) and a["correct"] > b["correct"]
             and all(row[PRIMARY]["correct"] >= row[RAW]["correct"] for row in by_group.values())
             and a["detected"] > b["detected"] and a["false_alarms"] <= b["false_alarms"])
    settling = (caps == 0 and min(a["negative"], a["positive"]) > 0
                and all(beats(k) and a["correct"] >= overall[k]["correct"] for k in CONTROLS))
    return dict(split="PASS" if split else "HONEST NULL", settling="PASS" if settling else "HONEST NULL",
                caps=int(caps), overall=overall, groups=by_group)


def bounds(y, t, tq, truth, effective):
    """Outer intervals only. A point inside need not be attainable by any actual reader."""
    y, t, tq, truth = vector(y, 25), vector(t, 25), vector(tq), vector(truth)
    require(1 <= effective <= len(y), "Invalid effective vote count")
    # Cauchy on the centered weights and labels. Allow the solver's concentration tolerance.
    radius = np.sqrt(len(y)/(effective-1e-8)-1)
    result = {}
    for key, ref, offset in (("raw", y, np.zeros_like(tq)), ("split", y-t, tq)):
        mu, gap = ref.mean(), ref.std()*radius
        lo = offset + max(ref.min(), mu-gap) - 1e-12
        hi = offset + min(ref.max(), mu+gap) + 1e-12
        neg = (truth < -DEADBAND) & (lo >= -DEADBAND)
        pos = (truth > DEADBAND) & (hi <= DEADBAND)
        result[key] = dict(lower=lo.tolist(), upper=hi.tolist(),
                           impossible=np.flatnonzero(neg | pos).tolist(),
                           impossible_negative=int(neg.sum()), impossible_positive=int(pos.sum()),
                           outside=np.flatnonzero((truth < lo) | (truth > hi)).tolist())
    return result

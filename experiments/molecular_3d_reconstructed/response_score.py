"""M3D-11. Score frozen votes on signed, previously unseen transverse responses."""

import numpy as np

from .adapter import require
from .response_atlas import ARMS, GROUPS, METHODS

PRIMARY = "response/live"
CONTROLS = ("base/live", "static/live", "response/shuffled", "response/direct",
            "response/fixed", "zero", "mean", "stress")
MARGIN = 2e-4


def metrics(p, y):
    size, agreement = float(np.mean(p*p)), float(2*np.mean(p*y))
    mse = float(np.mean((p-y)**2))
    require(abs(mse - (size - agreement + np.mean(y*y))) <= 1e-10, "Loss decomposition drift")
    return dict(size=size, agreement=agreement, mse=mse, rmse=mse**.5)


def fold_score(fold, labels, group):
    train, test = fold["train"], fold["test"]
    expected = {i for i, row in labels.items() if row["group"] == group}
    require(set(test) == expected and set(train) == labels.keys() - expected
            and len(train) + len(test) == len(labels), "Whole-group split drift")
    ref = np.array([labels[i]["k"] for i in train], dtype=float)
    lo, hi = float(ref.min()), float(ref.max())
    votes, fits = {}, {}
    for arm in ARMS:
        a = fold["arms"][arm]
        fits[arm] = {k: a[k] for k in ("steps", "stop", "converged", "gradient", "pr", "caps")}
        for method in METHODS:
            w = np.array(a["weights"][method], dtype=float)
            require(w.shape == (len(test), len(train)) and w.min() >= 0
                    and np.max(abs(w.sum(1)-1)) < 1e-12, "Invalid neighborhood votes")
            votes[arm + "/" + method] = w

    pred = {name: w @ ref for name, w in votes.items()}
    pred.update(zero=np.zeros(len(test)), mean=np.full(len(test), ref.mean()),
                stress=np.array([labels[i]["stress"] for i in test], dtype=float))
    y = np.array([labels[i]["k"] for i in test], dtype=float)
    p, tv = pred[PRIMARY], {}
    for name, w in votes.items():
        v = abs(w-votes[PRIMARY]).sum(1)/2
        q, bound = pred[name], (hi-lo)*v
        require(q.min() >= lo-1e-10 and q.max() <= hi+1e-10 and np.all(abs(p-q) <= bound+1e-10)
                and np.all(abs((p-y)**2-(q-y)**2) <= bound*abs(p+q-2*y)+1e-10),
                "Prediction or loss bound failed")
        tv[name] = float(v.mean())
    scores = {name: metrics(row, y) for name, row in pred.items()}
    gain = {k: scores[k]["rmse"] - scores[PRIMARY]["rmse"] for k in CONTROLS}
    incremental = {m: scores["static/"+m]["rmse"] - scores["response/"+m]["rmse"]
                   for m in ("live", "direct")}
    return dict(ids=test, target=y.tolist(), predictions={k: v.tolist() for k, v in pred.items()},
                scores=scores, tv=tv, reference_range=[lo, hi], outside=int(((y < lo) | (y > hi)).sum()),
                convex_floor_rmse=metrics(y.clip(lo, hi), y)["rmse"], fits=fits,
                caps=sum(sum(f["caps"].values()) for f in fits.values()),
                gain=gain, incremental=incremental)


def score(folds, labels):
    counts = [sum(row["group"] == g for row in labels.values()) for g in GROUPS]
    require(set(folds) == set(GROUPS) and len(labels) == 25 and counts == [5, 5, 10, 5],
            "Incomplete group coverage")
    groups = {g: fold_score(folds[g], labels, g) for g in GROUPS}
    rows = list(groups.values())
    overall = {}
    for method in rows[0]["scores"]:
        summary = {k: sum(r["scores"][method][k] for r in rows)/len(rows)
                   for k in ("size", "agreement", "mse")}
        overall[method] = dict(summary, rmse=summary["mse"]**.5)
    tv = {k: sum(r["tv"][k] for r in rows)/len(rows) for k in rows[0]["tv"]}
    caps = sum(r["caps"] for r in rows)
    passed = caps == 0 and all(min(r["gain"].values()) > MARGIN for r in rows)
    return dict(verdict="PASS" if passed else "HONEST NULL", caps=caps, groups=groups,
                converged=sum(f["converged"] for r in rows for f in r["fits"].values()),
                overall=overall, tv=tv, outside=sum(r["outside"] for r in rows))

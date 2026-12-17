"""Join hidden keys only after observing. Every failure stays in the denominator."""
from collections import Counter

import numpy as np

from ...living.study import require
from ..boxes import MASKS, FAMILIES
from .measure import ARMS, PATHS, LEVELS, errors


def grade(prediction, key):
    n, d = key.shape
    axes = prediction["axes"]
    primitive = axes == np.flatnonzero(key.sum(axis=1) == 1).tolist()
    rank = prediction["rank"] == d
    row = dict(rank=rank, primitive=primitive, table=False, rounded=False, hits=0,
               eligible=0, refused=0, wrong=0, rejected_correct=0)
    if not rank or not primitive or prediction["counts"] is None:
        return dict(**row, stage="rank" if not rank else "axes" if not primitive else "solve")
    truth = key[:, key[axes].argmax(axis=1)]
    counts = np.array(prediction["counts"])
    coef = np.array(prediction["coef"])
    correct = np.all(counts == truth, axis=1)
    refused = np.all(counts == -1, axis=1)
    nearest = np.rint(coef)
    rounded = np.all(nearest == truth, axis=1)
    max_error = float(np.max(np.abs(coef - truth)))
    row.update(eligible=n, hits=int(correct.sum()), table=bool(correct.all()),
               refused=int(refused.sum()), wrong=int((~refused & ~correct).sum()),
               rejected_correct=int((rounded & refused).sum()), rounded=bool(rounded.all()),
               half_margin=.5 - max_error)
    if row["table"]:
        stage = "exact"
    elif max_error >= .5:
        stage = "half_boundary"
    else:
        coefficient = max_error > .2
        fit = max(prediction["relative"]) > .05
        require(coefficient or fit, "unexplained rejection inside rounding cell")
        stage = "both" if coefficient and fit else "coefficient" if coefficient else "fit"
    return dict(**row, stage=stage)


def assess(case, data, raw):
    d, cap, mask, seed = case
    key = data["key"]
    n = len(key)
    require(raw["seed"] == seed and len(raw["paths"]) == PATHS, "case")
    require(raw["nullity"] == int(data["direct_rank"]), "source nullity")
    require((raw["nullity"] == d) == (mask != "sparse"), "source strata")
    require(raw["clean"]["level"] == 0, "clean")
    rows = []

    def add(point, path):
        predictions = point["predictions"]
        require(set(predictions) == set(ARMS), "arms")
        scores = {a: grade(predictions[a], key) for a in ARMS}
        rows.append(dict(seed=seed, path=path, n=n, d=d, mask=mask, level=point["level"],
                         perturbation=point["perturbation"], scores=scores))

    add(raw["clean"], -1)
    for j, path in enumerate(raw["paths"]):
        require(path["path"] == j and np.array_equal(path["normal"], errors(seed, j, n)), "draw")
        require(tuple(r["level"] for r in path["samples"]) == LEVELS[1:], "grid")
        for point in path["samples"]:
            add(point, j)
    return rows


def totals(rows):
    scores = {}
    for arm in ARMS:
        cells = [r["scores"][arm] for r in rows]
        score = {k: sum(c[k] for c in cells) for k in
                 ("rank", "primitive", "table", "rounded", "hits", "eligible",
                  "refused", "wrong", "rejected_correct")}
        if arm == "live":
            score["stages"] = dict(Counter(c["stage"] for c in cells))
        else:
            score["live_wins"] = sum(r["scores"]["live"]["table"] and not c["table"]
                                     for r, c in zip(rows, cells))
            score["live_losses"] = sum(c["table"] and not r["scores"]["live"]["table"]
                                       for r, c in zip(rows, cells))
        scores[arm] = score
    return dict(level=rows[0]["level"], n=len(rows), sites=sum(r["n"] for r in rows),
                norm_max=max(r["perturbation"] for r in rows), scores=scores)


def crossing(curve, arm, endpoint):
    """Last grid point on the uninterrupted >=90% prefix and first miss."""
    last = None
    for point in curve:
        if 10*point["scores"][arm][endpoint] < 9*point["n"]:
            return [last, point["level"]]
        last = point["level"]
    return [last, None]


def describe(rows):
    curve = [totals([r for r in rows if r["level"] == level]) for level in LEVELS]
    require(all(p["n"] == curve[0]["n"]*PATHS for p in curve[1:]), "unbalanced")
    bounds = {a: {k: crossing(curve, a, k) for k in ("rank", "primitive", "table", "rounded")}
              for a in ARMS}
    return dict(curve=curve, bounds=bounds)


def summary(rows):
    groups = {m: describe([r for r in rows if r["mask"] == m]) for m in MASKS}
    shapes = {str(d): describe([r for r in rows if r["d"] == d and r["mask"] == "masked"])
              for d, _ in FAMILIES}
    masked = groups["masked"]
    valid = all(g["curve"][0]["scores"][arm]["table"] == (0 if m == "sparse" else 24)
                for m, g in groups.items() for arm in ARMS)
    limits = masked["bounds"]["live"]
    t, a, d = [limits[k][1] for k in ("table", "primitive", "rank")]
    ordered = t is not None and a is not None and t < a and (d is None or a < d)
    first = next((p for p in masked["curve"] if p["level"] == t), None)
    rejection = False
    if first:
        s = first["scores"]["live"]
        rejection = 2*sum(s["stages"].get(k, 0) for k in ("fit", "coefficient", "both")) > first["n"]-s["table"]
    grid = masked["curve"][1:]
    advantage = all(20*sum(p["scores"]["live"]["table"]-p["scores"][arm]["table"] for p in grid)
                    >= sum(p["n"] for p in grid) for arm in ARMS[1:])

    def verdict(ok):
        return ("PASS" if ok else "HONEST NULL") if valid else "INVALID"

    return dict(tier="PRELIMINARY / EXPLORATORY", groups=groups, masked_by_dimension=shapes,
                decisions=dict(clean=valid, ordered=verdict(ordered),
                               rejection_first=verdict(rejection), advantage=verdict(advantage)))

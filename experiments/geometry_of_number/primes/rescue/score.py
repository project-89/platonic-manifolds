"""Recompute coverage, errors and incremental rescues from raw proposals."""
from collections import Counter

import numpy as np

from ...living.study import require
from ...living.worlds import incidence, projector
from ..measure import instrument
from ..robustness.measure import ARMS
from .policy import POLICIES, score
from .worlds import LEVELS, PATHS, noise


def rescore(case, data, raw, answers):
    d, cap, kind, seed = case
    n, visible = len(data["key"]), data["visible"]
    for k, v in data.items():
        require(np.array_equal(raw[k], v), "split "+k)
    require(np.array_equal(raw["noise"], noise(seed, n)), "errors")
    B = incidence(n, visible)
    _, nullity, _ = projector(B)
    require(answers["nullity"] == nullity, "algebra")
    expected = [(-1, 0)] + [(j, level) for j in range(PATHS) for level in LEVELS[1:]]
    require([(r["path"], r["level"]) for r in answers["readings"]] == expected, "paths")
    keys = {"bits": data["key"], "packed": data["packed"]} if kind == "twins" else {kind: data["key"]}
    if kind == "twins":
        require(nullity == 4, "twin construction")
    if kind == "sparse":
        require(nullity > d, "sparse construction")
    rows = []
    for reading in answers["readings"]:
        require(set(reading["predictions"]) == set(ARMS), "arms")
        for name, key in keys.items():
            results = {a: score(p, visible, key) for a, p in reading["predictions"].items()}
            rows.append(dict(stratum=name, d=key.shape[1], n=n, seed=seed, nullity=nullity,
                             path=reading["path"], level=reading["level"], results=results))
    health = instrument(B, raw)
    return rows, dict(seed=seed, kind=kind, d=d, cap=cap, n=n, facts=len(B), nullity=nullity,
                      health=health)


def aggregate(rows):
    totals = {}
    for arm in ARMS:
        readings = [r["results"][arm] for r in rows]
        arms = dict(axes=sum(r["axes"] for r in readings), solved=sum(r["solved"] for r in readings))
        for policy in POLICIES:
            total = Counter()
            for r in readings:
                total.update(r["policies"][policy])
            arms[policy] = dict(total)
        for k in ("correct", "wrong", "row_hits", "row_wrong"):
            arms["new_"+k] = arms["rescue"][k] - arms["guard"][k]
        arms["round_wrong_blocked"] = arms["round"]["wrong"] - arms["check"]["wrong"]
        require(arms["round"]["correct"] == arms["check"]["correct"] == arms["rescue"]["correct"],
                "consistent truth lost")
        totals[arm] = arms
    return dict(readings=len(rows), sites=sum(r["n"] for r in rows),
                minimal=sum(r["nullity"] == r["d"] for r in rows), arms=totals)


def summary(rows, panels):
    groups = {}
    for kind in ("masked", "sparse", "bits", "packed"):
        block = [r for r in rows if r["stratum"] == kind]
        groups[kind] = {str(v): aggregate([r for r in block if r["level"] == v]) for v in LEVELS}
        groups[kind]["positive"] = aggregate([r for r in block if r["level"] > 0])
    masked = groups["masked"]
    by_shape = {str(d): aggregate([r for r in rows if r["stratum"] == "masked" and
                                    r["level"] == 90 and r["d"] == d]) for d in (2, 3, 4)}
    target = masked["90"]
    m, n = target["arms"]["live"], target["readings"]
    require(n == 48 and len(panels) == 56, "panel count")
    valid = all(p["health"]["valid"] for p in panels)

    def safe(x):
        return x["new_wrong"] == 0 and x["new_row_wrong"] == 0

    useful = (5*m["new_correct"] >= n and 4*m["rescue"]["correct"] >= 3*n and safe(m))
    broad = useful and all(safe(g[str(level)]["arms"]["live"])
                           for g in groups.values() for level in LEVELS)
    positive = masked["positive"]["arms"]["live"]
    selective = positive["round_wrong_blocked"] > 0
    benefit = all(20*(m["rescue"]["correct"] - target["arms"][a]["rescue"]["correct"]) >= n
                  for a in ARMS[1:]) and useful

    def verdict(ok):
        return ("PASS" if ok else "HONEST NULL") if valid else "INVALID"

    return dict(tier="PRELIMINARY / EXPLORATORY", groups=groups, masked_90_by_dimension=by_shape,
                panels=panels, decisions=dict(instrument=valid, masked_90=verdict(useful),
                all_strata=verdict(broad), visible_veto=verdict(selective), advantage=verdict(benefit)))

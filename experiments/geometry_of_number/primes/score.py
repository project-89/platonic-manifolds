"""Scoring only. Join the audit key after the blind predictions are complete."""
from collections import Counter

import numpy as np

from ..living.study import require
from ..living.worlds import incidence
from .boxes import FAMILIES, MASKS, partition
from .measure import ARMS, instrument, predict, simulate


def predictions(B, raw):
    phases = {a+"_x": raw[a+"_x"] for a in ARMS}
    readers, absent, diagnostic = predict(B, phases, raw["noise"])
    answers = dict(absent=np.array(absent, dtype=int))
    for arm, prediction in readers.items():
        for k, value in prediction.items():
            if k != "reason":
                answers[arm+"_"+k] = np.asarray(value)
    return answers, readers, diagnostic


def trial(case):
    world = partition(*case)
    B = incidence(len(world["key"]), world["visible"])
    traces = simulate(B)
    answers, _, _ = predictions(B, dict(noise=world["noise"], **traces))
    return dict(**world, **traces, **answers)


def grade(key, prediction, disguised):
    axes, counts = prediction["axes"], prediction["counts"]
    target = np.flatnonzero(key.sum(axis=1) == 1).tolist()
    hit = axes == target
    # The unit row at a predicted axis fixes the only possible global permutation.
    correct = 0
    if hit:
        perm = key[axes].argmax(axis=1)
        correct = int(np.all(counts == key[:, perm], axis=1).sum())
    return dict(primitive=hit, table=correct == len(key), rows=correct,
                axis_total=len(axes), extra=len(set(axes)-set(target)),
                missing=len(set(target)-set(axes)), decoys=len(disguised.intersection(axes)),
                all_rays=prediction["rays"] == target,
                abstained=int((counts < 0).any(axis=1).sum()) if axes else len(key),
                reason=prediction["reason"], rank=prediction.get("rank"))


def rescore(case, raw):
    d, cap, mask, seed = case
    for name, expected in partition(*case).items():
        require(np.array_equal(raw[name], expected), "split or noise "+name)
    key = raw["key"]
    B = incidence(len(key), raw["visible"])
    answers, readers, diagnostic = predictions(B, raw)
    for name, answer in answers.items():
        require(np.array_equal(raw[name], answer), "blind prediction "+name)
    target = set(np.flatnonzero(key.sum(axis=1) == 1))
    absent = set(raw["absent"])
    disguised = absent - target
    require(target <= absent and (mask != "masked" or disguised), "role baseline")
    return dict(d=d, cap=cap, seed=seed, mask=mask, n=len(key), visible=len(B),
                hidden=len(raw["hidden"]), no_output_exact=absent == target,
                disguised=len(disguised), diagnostics=diagnostic, health=instrument(B, raw),
                scores={arm: grade(key, p, disguised) for arm, p in readers.items()})


def aggregate(panels):
    out = dict(panels=len(panels), sites=sum(p["n"] for p in panels),
               no_output_exact=sum(p["no_output_exact"] for p in panels),
               disguised=sum(p["disguised"] for p in panels),
               minimal_nullity=sum(p["diagnostics"]["nullity"] == p["d"] for p in panels))
    out["scores"] = {}
    for arm in panels[0]["scores"]:
        scores = [p["scores"][arm] for p in panels]
        totals = {k: sum(s[k] for s in scores) for k in
                  ("primitive", "table", "rows", "extra", "missing", "decoys", "all_rays", "abstained")}
        totals["reasons"] = dict(Counter(s["reason"] for s in scores))
        totals["rank_exact"] = (None if arm == "unfiltered" else
                                sum(s["rank"] == p["d"] for p, s in zip(panels, scores)))
        out["scores"][arm] = totals
    return out


def summary(fixture, panels):
    groups = {f"{d}_{mask}": aggregate([p for p in panels if p["d"] == d and p["mask"] == mask])
              for d, _ in FAMILIES for mask in MASKS}
    masked = [groups[f"{d}_masked"] for d, _ in FAMILIES]
    complete = [groups[f"{d}_complete"] for d, _ in FAMILIES]
    require(all(g["panels"] == 8 for g in groups.values()), "missing panel")
    valid = all(p["health"]["valid"] for p in [fixture, *panels])
    ready = all(g["scores"]["live"]["table"] == g["scores"]["direct"]["table"] ==
                g["no_output_exact"] == 8 for g in complete)

    def clears(g):
        live = g["scores"]["live"]
        return (live["primitive"] >= 6 and live["table"] >= 6 and
                live["primitive"] - g["no_output_exact"] >= 4)
    recovery = ready and all(clears(g) for g in masked)
    advantage = recovery and all(g["scores"]["live"]["table"] >= g["scores"][a]["table"] + 2
                                 for g in masked for a in ("fixed", "strong", "matched", "direct"))
    def verdict(ok):
        return ("PASS" if ok else "HONEST NULL") if valid else "INVALID"
    decisions = dict(instrument=valid, complete=verdict(ready), recovery=verdict(recovery),
                     advantage=verdict(advantage))
    return dict(tier="PRELIMINARY / EXPLORATORY", decisions=decisions, groups=groups,
                pooled={m: aggregate([p for p in panels if p["mask"] == m]) for m in MASKS},
                fixture=fixture, panels=panels)

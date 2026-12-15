"""I2 precommitted selection rule, validation gate and paired comparisons."""
import json
import numpy as np

from experiments.molecular_2d_intervention.measure import read, interval
from experiments.molecular_2d_intervention.report import table
from .panel import SITES, DEPTHS, SEED, ORDER, TIER, RESULTS, digest


def panel():
    src = RESULTS / "panel/panel.json"
    if digest(src) != json.loads((src.parent/"lock.json").read_text())["panel"]:
        raise ValueError("Panel changed")
    return json.loads(src.read_text())


def stages():
    return ("calibration", "validation", "transfer")


def tasks(stage):
    return ("mechanism",) if stage == "calibration" else ("mechanism", "name")


def choices(stage, cal):
    if stage == "calibration":
        return [f"{site}_{depth}" for site in SITES for depth in DEPTHS]
    if stage == "validation":
        # Place the winner first so the pair-mean null uses that location.
        return [cal["winner"]] + [cal["sites"][site] for site in SITES
                                  if cal["sites"][site] != cal["winner"]]
    return [cal["winner"]]


def combined(data, labels, stage, cal):
    arms = list(map(str, data[0]["arms"]))
    n = len(labels)
    if any(list(d["arms"]) != arms or len(d["lengths"]) != n for d in data):
        raise ValueError("Arm or row mismatch")
    metrics = [read(d)[1] for d in data]
    boot = np.random.default_rng(SEED+2).integers(n, size=(10000, n))
    scores = {}
    credit = {}
    for a, arm in enumerate(arms):
        individual = [{k: v[a] for k, v in m.items()} for m in metrics]
        arrays = {k: np.stack([one[k] for one in individual]) for k in individual[0]}
        x = arrays["credit"].mean(0)
        credit[arm] = x
        row = table(arrays)
        row.update(interval(x, boot), models={tag: table(one) for tag, one in zip(ORDER, individual)},
                   class_mean=float(np.mean([x[np.array(labels)==k].mean() for k in sorted(set(labels))])))
        scores[arm] = row
    if any(scores[k]["ties"] != n*len(ORDER) for k in ("shared", "unpatched")):
        raise ValueError("Shared donor control")
    result = dict(tier=TIER, pairs=n, classes=len(set(labels)), arms=scores)
    def adequate(arm):
        r = scores[arm]
        return r["low"] > .5 and sum(m["mean"] > .5 for m in r["models"].values()) >= 2

    if stage == "calibration":
        def rank(key):
            r = scores[key]
            site, depth = key.split("_")
            return (int(round(r["mean"]*n*len(ORDER)*2)), r["correct"]-r["reverse"],
                    -SITES.index(site), -DEPTHS.index(depth))
        best = {s: max([s+"_"+d for d in DEPTHS], key=rank) for s in SITES}
        result.update(sites=best, winner=max(best.values(), key=rank))
    else:
        pick = cal["winner"] if stage == "validation" else "native"
        margin = interval((credit[pick]-.5)-.5*(credit["named"]-.5), boot)
        result.update(pick=pick, half_lift_margin=margin,
                      site_pass=adequate("named") and adequate(pick) and margin["mean"] >= -1e-12
                      and scores[pick]["correct"] > scores[pick]["reverse"])
        if stage == "validation":
            result["differences"] = {k: interval(credit[pick]-credit[k], boot)
                                     for k in cal["sites"].values() if k != pick}
        else:
            diffs = {k: interval(credit["live"]-credit[k], boot)
                     for k in ("fixed", "fp", "shuffle", "random_donor")}
            direct = result["site_pass"] and adequate("live") and all(
                diffs[k]["low"] > 0 for k in ("shuffle", "random_donor"))
            result.update(live_minus=diffs, direct_pass=direct,
                          incremental=direct and all(diffs[k]["low"] > 0 for k in ("fixed", "fp")),
                          bridge_gap=interval(credit["zeronn"]-credit["random"], boot))
    return result


def summarize(folder, stage, cal):
    cohort = panel()
    pairs = np.array(cohort["stages"][stage])
    summary = {}
    for task in tasks(stage):
        data = [np.load(folder/(tag+"_"+task+".npz")) for tag in ORDER]
        if any(not np.array_equal(d["pairs"], pairs) for d in data):
            raise ValueError("Pair order")
        summary[task] = combined(data, cohort["classes"][stage], stage, cal)
    return summary

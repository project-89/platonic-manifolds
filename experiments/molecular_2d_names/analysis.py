"""Evaluate the three I3 endpoints on the locked, nested pair sets."""
from collections import Counter
import json
import numpy as np

from experiments.molecular_2d_intervention.measure import read, interval
from experiments.molecular_2d_sites.directions import differences
from .panel import RESULTS, TIER, ORDER, digest
from .maps import SOURCES

SEED = 891484
ENDPOINTS = ("state", "name", "mechanism")


def load_panel():
    folder = RESULTS/"panel"
    if digest(folder/"panel.json") != json.loads((folder/"lock.json").read_text())["panel"]:
        raise ValueError("Panel mismatch")
    return json.loads((folder/"panel.json").read_text())


def subset(panel, endpoint):
    return np.array([i for i,e in enumerate(panel["pairs"])
                     if endpoint != "mechanism" or e["mechanisms"]])


def directions(patches):
    target = differences(patches["native"])
    return np.stack([np.sum(differences(v)*target, axis=-1) for v in patches.values()])


def exact_tail(credits):
    """Swap each pair's two assignments jointly in all recipients."""
    signed = np.rint((2*credits-1).sum(axis=0)).astype(int)
    dist = {0: 1}
    for value in signed.tolist():
        new = Counter()
        for score, count in dist.items():
            new[score+value] += count
            new[score-value] += count
        dist = new
    return sum(count for score,count in dist.items() if score >= signed.sum()) / 2**len(signed)


def holm(values):
    ordered = sorted(values, key=values.get)
    out = {}
    high = 0.
    for i,key in enumerate(ordered):
        high = max(high, (len(values)-i)*values[key])
        out[key] = min(1.,high)
    return out


def extract(raw, endpoint, indices):
    blocks = []
    arms = None
    for tag in ORDER:
        with np.load(raw/(tag+"_"+endpoint+".npz")) as data:
            if arms is None:
                arms = list(map(str,data["arms"]))
            if (arms != list(data["arms"]) or
                not np.array_equal(data["pairs"],indices[:,None]*2+[0,1])):
                raise ValueError("Pair or arm order")
            if endpoint == "state":
                delta = data["cosines"]
                if not np.isfinite(delta).all():
                    raise ValueError("Nonfinite cosines")
                credit = .5+.5*np.sign(np.where(abs(delta)<1e-10,0.,delta))
                blocks.append(dict(credit=credit, contrast=delta))
            else:
                blocks.append(read(data)[1])
    return {k:{field:np.stack([b[field][j] for b in blocks])
               for field in blocks[0]} for j,k in enumerate(arms)}


def evaluate(blocks, labels, use, endpoint):
    n = int(use.sum())
    boot = np.random.default_rng(SEED).integers(n, size=(10000,n))
    scores, credits, rows = {}, {}, {}
    for k, arrays in blocks.items():
        v = {field:x[:,use] for field,x in arrays.items()}
        c = v["credit"]
        x = c.mean(0)
        credits[k] = c
        scores[k] = x
        row = dict(**interval(x,boot), ties=int((c==.5).sum()),
                   mean_contrast=float(v["contrast"].mean()),
                   models={tag:float(q.mean()) for tag,q in zip(ORDER,c)},
                   class_mean=float(np.mean([x[labels[use]==key].mean()
                                             for key in sorted(set(labels[use]))])))
        if endpoint != "state":
            row.update(correct=int(v["correct"].sum()),reverse=int(v["reverse"].sum()))
        rows[k] = row
    for arm in ("shared","unpatched"):
        if arm in rows and rows[arm]["ties"] != len(ORDER)*n:
            raise ValueError("Shared input must tie")
    for k in SOURCES:
        rows[k]["vs_control"] = {kind:interval(scores[k]-scores[k+"_"+kind],boot)
                                 for kind in ("shuffle","donor")}
        rows[k]["p_swap"] = exact_tail(credits[k])
    return dict(tier=TIER, pairs=n, classes=len(set(labels[use])), arms=rows,
                live_fixed=interval(scores["live"]-scores["fixed"],boot),
                live_fp=interval(scores["live"]-scores["fp"],boot),
                bridge=interval(scores["zeronn"]-scores["random"],boot))


def summarize(raw):
    panel = load_panel()
    results = {}
    for endpoint in ENDPOINTS:
        ix = subset(panel,endpoint)
        blocks = extract(raw,endpoint,ix)
        labels = np.array([panel["pairs"][i]["label"] for i in ix])
        strict = np.array([panel["pairs"][i]["strict"] for i in ix])
        results[endpoint] = {key:evaluate(blocks,labels,use,endpoint) for key,use in
                             (("strict",strict),("all",np.ones(len(ix),bool)))}
    family = {(end,k):results[end]["strict"]["arms"][k]["p_swap"]
              for end in ("state","name") for k in SOURCES}
    for (end,k),p in holm(family).items():
        arm = results[end]["strict"]["arms"][k]
        arm.update(p_holm=p,screen=bool(p <= .05 and arm["mean"] > .5
                   and sum(v>.5 for v in arm["models"].values())>=2
                   and all(item["low"]>1e-12 for item in arm["vs_control"].values())))
    return dict(tier=TIER, endpoints=results, mechanism="descriptive only",
                family_size=len(family), pre_run_bundle_sha256=digest(raw/"lock.json"))

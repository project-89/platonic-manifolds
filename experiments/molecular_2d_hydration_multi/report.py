"""Recompute all I5L decisions directly from stored pair margins and similarity draws."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration.report import credit
from .measure import HERE, SOURCES, ARMS, RANDOM, TASKS, TIER, digest, save, panel, reversals

CONTROLS = ("ordinal","scalar","factor","joint","counts","gaussian","permute")


def describe(v):
    real,base = float(v[0]),float(v[1:].mean())
    tail = (1+int(np.sum(v[1:]>=real-1e-12)))/len(v)
    return dict(actual=real,swapped=base,gain=real-base,tail=tail,
                passed=bool(real>1e-12 and real>base and tail<=.05))


def collect(arrays):
    reduced = {k:v for k,v in arrays.items() if not k[-1].isdigit()}
    for kind,names in RANDOM.items():
        reduced[kind] = np.mean([arrays[k] for k in names],axis=0)
    return reduced


def assignment(raw,routes,ix,source):
    sub = {k:v[source][:,ix] for k,v in raw.items()}
    acc = collect({k:credit(v).mean(1) for k,v in sub.items()})
    margin = collect({k:v.mean(1) for k,v in sub.items()})
    results = {}
    for k,a in acc.items():
        test = describe(margin[k])
        row = dict(accuracy=float(a[0]),credit=float(a[0]*len(ix)),
                   swapped_accuracy=float(a[1:].mean()),margin=test,
                   passed=bool(a[0]>.5+1e-10 and test["passed"]))
        if k in ("atlas","qwen"):
            row["by_wording"] = credit(routes[k][source].mean(0)[:,ix]).mean(1).tolist()
            row["controls"] = {c:describe(a-acc[c]) for c in CONTROLS}
            row["added"] = row["passed"] and all(r["passed"] for r in row["controls"].values())
        results[k] = row
    return results


def population(rows,pairs,d,variable):
    ix = np.asarray(pairs)
    a,b = ix.T
    target = np.sign(np.array([r[variable] for r in rows])[a]-np.array([r[variable] for r in rows])[b])
    orders = {}
    for name,x in (("mass",d["descriptors"][:,0]),("heavy",d["descriptors"][:,9]),
                   ("logp",d["descriptors"][:,1])):
        order = target*np.sign(x[a]-x[b])
        orders[name] = dict(ascending_credit=float(credit(order).sum()),descending_credit=float(credit(-order).sum()),
                            ties=int((order==0).sum()))
    gaps = {}
    for key in ("dg","mp"):
        x = np.asarray([r[key] for r in rows])
        gap = abs(x[a]-x[b])
        gaps[key] = [float(v) for v in (gap.min(),np.median(gap),gap.max())]
    return dict(n=len(ix),distinct=len(set(ix.ravel())),gaps=gaps,orders=orders,
                ref_peak_50=sum(rows[i]["ref_peak"]>=.50 for i in set(ix.ravel())),
                bath_peak_40=int((d["peak"][np.unique(ix)]>=.4).sum()))


def summarize(folder):
    lock = json.loads((folder/"lock.json").read_bytes())
    if lock["pre_run_bundle_sha256"]!=digest(folder/"pre.json") or any(
            digest(folder/f)!=v for f,v in lock["files"].items()):
        raise ValueError("Score seal")
    body = panel()
    groups = body["pairs"]
    raw,routes = {},{}
    for k in ARMS:
        with np.load(folder/(k+".npz")) as z:
            raw[k] = z["margins"]
            np.testing.assert_allclose(raw[k][:,0],z["routes"].mean((1,2)),atol=1e-12,rtol=0)
            if k in ("atlas","qwen"):
                routes[k] = z["routes"]
    report = dict(tier=TIER,seal=digest(folder/"lock.json"),tasks={},reversals={},equal_task={})
    start = 0
    for task,variable in zip(TASKS,("mp","dg")):
        pairs = groups[task]
        ix = np.arange(start,start+len(pairs))
        start += len(pairs)
        with np.load(HERE/"features.npz") as d:
            pop = population(body["rows"],pairs,d,variable)
        entry = dict(population=pop,geometry={},assignment={})
        with np.load(folder/(task+"_geometry.npz")) as z:
            cka = z["cka"].mean(-1)
        for j,source in enumerate(SOURCES):
            entry["assignment"][source] = assignment(raw,routes,ix,j)
            geo = {}
            for idx,kind in enumerate(("raw","adjusted")):
                draws = collect({k:cka[j,idx,:,a] for a,k in enumerate(ARMS)})
                geo[kind] = {k:describe(v) for k,v in draws.items()}
            entry["geometry"][source] = geo
        report["tasks"][task] = entry
    rev = reversals(body)
    with np.load(folder/"setup.npz") as z:
        np.testing.assert_array_equal(z["pairs"],groups["fit"]+groups["melting"]+groups["hydration"]+rev)
    for j,source in enumerate(SOURCES):
        parts = [report["tasks"][t]["assignment"][source] for t in TASKS]
        report["equal_task"][source] = {k:sum(p[k]["accuracy"] for p in parts)/2 for k in parts[0]}
        report["reversals"][source] = {k:credit(raw[k][j,0,start:]).tolist() for k in
                                        ("atlas","qwen","ordinal","scalar","factor","joint","counts")}
        if parts[0]["hyd_only"]["accuracy"]!=.5 or parts[1]["mp_only"]["accuracy"]!=.5:
            raise ValueError("Single-axis control")
    report["reversal_pairs"] = rev
    return report


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"scores"
    result = summarize(folder)
    path = folder/"report.json"
    if "--write" in sys.argv:
        save(path,result)
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("Summary changed")
    print(digest(path))

"""Rebuild I5M tables and paired comparisons from every raw draw."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_multi.report import describe, collect, credit
from .measure import (HERE, TIER, ARMS, EXTRA, TASKS, panel, digest, save, panel_indices,
                      direction)

CONTROLS = ("ordinal","scalar","joint","factor","counts","gaussian","permute","mass_ordinal")


def assignment(raw,routes,ix,sign):
    margins = {k:v[:,ix] for k,v in raw.items()}
    average = collect({k:v.mean(1) for k,v in margins.items()})
    credits = collect({k:credit(v) for k,v in margins.items()})
    acc = {k:v.mean(1) for k,v in credits.items()}
    result = {}
    for k,c in credits.items():
        score = describe(average[k])
        row = dict(accuracy=float(acc[k][0]),credit=float(c[0].sum()),swapped=float(acc[k][1:].mean()),
                   margin=score,passes=bool(acc[k][0]>.5+1e-10 and score["passed"]))
        for key,d in (("agree",1),("reverse",-1)):
            row[key] = float(c[0,sign==d].sum())
        row["both_directions"] = min(row["agree"],row["reverse"])>len(sign)/4+1e-10
        if k in routes:
            row["wordings"] = credit(routes[k].mean(0)[:,ix]).sum(1).tolist()
        result[k] = row
    main = result["atlas"]
    main["comparisons"] = {}
    for k in ("legacy","other",*CONTROLS):
        diff = credits["atlas"]-credits[k]
        row = describe(acc["atlas"]-acc[k])
        row.update(wins=int((diff[0]>0).sum()),losses=int((diff[0]<0).sum()))
        main["comparisons"][k] = row
    main["transfer"] = main["passes"] and main["both_directions"]
    main["improved"] = main["transfer"] and all(main["comparisons"][k]["passed"] for k in ("legacy","other"))
    main["beyond"] = main["improved"] and all(main["comparisons"][k]["passed"] for k in CONTROLS)
    return result


def geometry(path,sign):
    with np.load(path) as z:
        cka = z["cka"].mean(-1)
        hold = z["held"][::2]
        for k in np.unique(hold):
            ix = hold==k
            if np.any(((1-2*z["flips"][:,ix])*sign[ix]).sum(1)):
                raise ValueError("Geometry permutation broke balance")
    out = {}
    for i,stage in enumerate(("raw","adjusted")):
        draws = collect({k:cka[i,:,j] for j,k in enumerate(ARMS)})
        out[stage] = {k:describe(values) for k,values in draws.items()}
    out["beyond_order"] = all(out[k]["atlas"]["passed"] for k in ("raw","adjusted"))
    return out


def summarize(folder):
    lock = json.loads((folder/"lock.json").read_bytes())
    if lock["pre_run_bundle_sha256"]!=digest(folder/"pre.json") or any(
            digest(folder/f)!=v for f,v in lock["files"].items()):
        raise ValueError("Archive seal")
    body = panel()
    rows = body["rows"]
    raw,routes = {},{}
    for name in [*ARMS,*EXTRA]:
        with np.load(folder/(name+".npz")) as z:
            raw[name] = z["margins"]
            np.testing.assert_allclose(raw[name][0],z["routes"].mean((0,1)),atol=1e-12,rtol=0)
            if name in ("atlas","other","legacy","qwen"):
                routes[name] = z["routes"]
    with np.load(folder/"setup.npz") as z:
        n = z["swaps"].shape[1]
        pairs = z["pairs"][n:]-2*n
        signs,orders = z["signs"],z["size_orders"]
    with np.load(HERE/"features.npz") as z:
        peak = z["peak"]
    result = dict(tier=TIER,seal=digest(folder/"lock.json"),panels={})
    start = 0
    for group,task,local in panel_indices(body):
        ix = np.arange(start,start+len(local))
        start += len(local)
        np.testing.assert_array_equal(local,pairs[ix])
        sign = signs[ix]
        np.testing.assert_array_equal(sign,[direction(rows[i],rows[j],task) for i,j in local])
        np.testing.assert_array_equal(sign,orders[0,ix])
        if sign.sum()!=0:
            raise ValueError("Mass imbalance")
        gap = np.array([abs(rows[i]["mass"]-rows[j]["mass"]) for i,j in local])
        entry = dict(n=len(ix),orders=dict(zip(("mass","heavy","logp"),credit(orders[:,ix]).sum(1).tolist())),
                     median_mass_gap=[float(np.median(gap[sign==v])) for v in (1,-1)],
                     bath_peak_40=int((peak[local.ravel()]>=.4).sum()),
                     assignment=assignment(raw,routes,ix,sign))
        if group in ("direct","indirect"):
            entry["geometry"] = geometry(folder/(group+"_"+task+".npz"),sign)
        result["panels"].setdefault(group,{})[task] = entry
    if start!=len(signs):
        raise ValueError("Unused pairs")
    primary = result["panels"]["direct"]
    result["primary"] = {k:all(primary[t]["assignment"]["atlas"][k] for t in TASKS)
                         for k in ("transfer","improved","beyond")}
    return result


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"scores"
    result = summarize(folder)
    path = folder/"report.json"
    if "--write" in sys.argv:
        save(path,result)
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("Summary changed")
    print(digest(path))

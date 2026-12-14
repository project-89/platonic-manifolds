"""Recompute the main and sensitivity surfaces from per-query ranks."""
import argparse
import json
from pathlib import Path

import numpy as np

from .prepare import digest, save, SEED, cohort
from .graph import verify, SIZES, WIDTHS, TASKS
from .study import LONG, budgets

TIER = "PRELIMINARY / EXPLORATORY"
COUNT = dict(iupac=512, prose=256, drug=203)
CONTROL = ("shuffle","noise","tokens","via_tokens")


def credit(ahead, tied, k=10):
    return np.clip((k-ahead)/tied,0,1)


def summarize(path, extended=False):
    verify(path)
    source = json.loads((path/"lock.json").read_bytes())
    lock = digest(path/"lock.json")
    grid = LONG if extended else [(n,d) for n in SIZES for d in WIDTHS]
    if source["tasks"] != [list(pair) for pair in grid]:
        raise ValueError("Matrix mismatch")
    cells, hits = {}, {}
    total = decisions = 0
    for n,d in grid:
        tag = f"n{n}d{d}"
        meta = json.loads((path/(tag+".json")).read_bytes())
        if (meta["pre_run_bundle_sha256"] != lock or
                meta["raw_sha256"] != digest(path/(tag+".npz"))):
            raise ValueError("Receipt mismatch")
        sol = meta["solver"]
        final = sol["trace"][-1]
        cell = dict(n=n,d=d,span=meta["span"],steps=final["step"],stop=sol["stop"],
                    pr=final["pr"],gradient=final["relative_gradient"],tasks={})
        cells[tag] = cell
        with np.load(path/(tag+".npz")) as raw:
            expected = set()
            for task in TASKS:
                details = meta["tasks"][task]
                tab = dict(geometry=details["geometry"],motion=details["motion"],scores={})
                cell["tasks"][task] = tab
                mmax = dict(drug=768,prose=4096,iupac=n)[task]
                for m in budgets(mmax):
                    rotations = details["grids"][str(m)]["rotations"]
                    for r in map(int,rotations):
                        arms = ["live","fixed"]
                        if r in (128,max(map(int,rotations))):
                            arms.extend(CONTROL)
                        for arm in arms:
                            key = f"{m}/{r}/{arm}"
                            field = task+"/"+key
                            expected.add(field)
                            a = raw[field]
                            if a.shape != (3,COUNT[task]) or not np.isfinite(a).all():
                                raise ValueError("Missing or nonfinite scores")
                            ahead,tied,cos = a
                            if np.any(ahead<0) or np.any(tied<1) or np.any(ahead+tied>len(cos)):
                                raise ValueError("Invalid ranks")
                            h = credit(ahead,tied)
                            hits[task,n,d,m,r,arm] = h
                            tab["scores"][key] = dict(top1=float(credit(ahead,tied,1).mean()),
                                top10=float(h.mean()),cosine=float(cos.mean()))
                            total += 1
                            decisions += len(h)
            if set(raw.files)!=expected:
                raise ValueError("Unexpected arms")
    return dict(tier=TIER,lock=lock,rows=COUNT,measurements=total,
                decisions=decisions,cells=cells),hits


def contrasts(hits, sensitivity):
    """Post hoc paired resampling of query groups conditional on fit and target set."""
    archive = json.loads(cohort.sources()[0].read_bytes())["items"]
    groups = np.array([x["cluster_id"] for x in archive])
    drugs = groups[cohort.grouped_folds(groups)==0]
    result = {}
    for t in TASKS:
        m = dict(iupac=100000,prose=4096,drug=768)[t]
        def h(n=100000,d=256,p=768,r=128,arm="live"):
            return hits[t,n,d,p,r,arm]
        terms = {"size":h()-h(n=1280), "width":h(d=2048)-h(d=128),
                 "paired":h(p=m)-h(p=768), "live_fixed":h()-h(arm="fixed"),
                 "live_shuffle":h()-h(arm="shuffle"), "live_noise":h()-h(arm="noise"),
                 "live_tokens":h()-h(arm="tokens"), "live_via":h()-h(arm="via_tokens")}
        r = max(key[4] for key in hits
                if key[:4] == (t,100000,2048,m) and key[5] == "live")
        terms["wide_map"] = h(d=2048,p=m,r=r)-h(d=2048,p=m,r=128)
        for arm in ("fixed",*CONTROL):
            terms["corner_minus_"+arm] = h(d=2048,p=m,r=r)-h(d=2048,p=m,r=r,arm=arm)
        for n,d in LONG:
            terms[f"long_minus_short_{n}_{d}"] = sensitivity[t,n,d,768,128,"live"]-h(n,d)
        rows = drugs if t=="drug" else np.arange(COUNT[t])
        _,ix = np.unique(rows,return_inverse=True)
        v = np.stack(list(terms.values()),axis=1)
        g = np.bincount(ix)
        total = np.zeros((len(g),v.shape[1]))
        np.add.at(total,ix,v)
        rep = np.random.default_rng(SEED+7).multinomial(len(g),np.full(len(g),1/len(g)),4000)
        bands = np.percentile((rep@total)/(rep@g)[:,None],[2.5,97.5],axis=0)
        result[t] = {k:dict(diff=float(v[:,i].mean()),band=bands[:,i].tolist())
                     for i,k in enumerate(terms)}
    return dict(tier=TIER,post_hoc=True,conditional_on_fits_and_candidate_set=True,
                contrasts=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    main, hits = summarize(a.source/"main")
    longer, more = summarize(a.source/"long",True)
    delta = contrasts(hits,more)
    a.output.mkdir(exist_ok=False)
    save(a.output/"summary.json",main)
    save(a.output/"long_summary.json",longer)
    save(a.output/"contrasts.json",delta)

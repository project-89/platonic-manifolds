"""Recompute all gates and paired intervals directly from per-query rows."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from experiments.molecular_2d_domain.analyze import hit,metrics
from experiments.molecular_2d_matrix.prepare import digest,save
from experiments.molecular_2d_matrix.graph import verify
from .score import DIMS,EDITORIAL,ENGLISH,TIER,VIEWS,tag

FAMILIES = ("english",*EDITORIAL)
DOMAINS = ("chemistry","general","scrambled","counts")


def labels(panel,same=False):
    if panel=="english":
        return ENGLISH
    return tuple(panel+("_same_" if same else "_from_")+s for s in ("chebi",panel))


def extract(src,selected):
    verify(src)
    verify(selected)
    lock = json.loads((src/"lock.json").read_text())
    if digest(selected/"manifest.json")!=lock["selection"]:
        raise ValueError("Selection mismatch")
    info = json.loads((selected/"selection.json").read_text())
    grid,raw = [],{}
    for r,d in [("","counts")]+lock["grid"]:
        name = tag(r,d)
        diag = json.loads((src/(name+".json")).read_text())
        with np.load(src/(name+".npz")) as z:
            for k in ([0] if d=="counts" else lock["dims"]):
                for group in FAMILIES:
                    n = 256 if group=="english" else len(info[group]["query"])
                    for same in ([False] if group=="english" else [False,True]):
                        for panel in labels(group,same):
                            a = z[f"{k}/{panel}"]
                            if a.shape!=(3,n,3):
                                raise ValueError("Shape")
                            for arm,x in zip(VIEWS,a,strict=True):
                                raw[r,d,k,panel,arm] = x
                                row = dict(draw=r,domain=d,dim=k,family=group,panel=panel,same=same,
                                    arm=arm,n=n,**metrics(x,False))
                                if arm=="live":
                                    row.update(diag[str(k)][panel])
                                grid.append(row)
    return grid,raw,info


def credits(raw,panel,d="chemistry",width=4096,arm="live",same=False,k=10):
    reps = ("",) if d=="counts" else ("a","b")
    dim = 0 if d=="counts" else width
    return np.array([[hit(raw[r,d,dim,name,arm],k) for name in labels(panel,same)] for r in reps])


def unit_of_analysis(delta,english):
    # English sets are disjoint strata. Editorial directions share the same rows.
    return delta.mean(axis=0) if english else delta.mean(axis=(0,1))[None]


def compare(a,b,english):
    delta = a-b
    q = unit_of_analysis(delta,english)
    rng = np.random.default_rng(891636)
    means = []
    for i in range(0,9999,500):
        idx = rng.integers(q.shape[1],size=(min(500,9999-i),*q.shape))
        means.extend(np.take_along_axis(q[None],idx,axis=2).mean(axis=(1,2)))
    ci = np.quantile(means,[.025,.975]).tolist()
    cells = delta.mean(2)
    return dict(a=float(a.mean()),b=float(b.mean()),gain=float(q.mean()),interval=ci,
        draw_by_direction=cells.tolist(),n=int(q.size),passes=bool((cells>0).all() and ci[0]>0),
        better=int((q>0).sum()),worse=int((q<0).sum()),tied=int((q==0).sum()))


def decision(raw,info):
    tests,summary,subsets = {},{},{}
    for p in FAMILIES:
        english = p=="english"
        a = credits(raw,p)
        controls = {d:credits(raw,p,d) for d in DOMAINS[1:]}
        controls.update(narrow=credits(raw,p,width=2048),shuffled_fit=credits(raw,p,arm="shuffle"),
                        fixed=credits(raw,p,arm="fixed"))
        tests[p] = {name:compare(a,v,english) for name,v in controls.items()}
        summary[p] = {}
        for d in DOMAINS:
            for k in ([0] if d=="counts" else DIMS):
                x = credits(raw,p,d,k)
                summary[p][f"{d}_{k}"] = dict(top10=float(x.mean()),by_direction=x.mean((0,2)).tolist(),
                    top1=float(credits(raw,p,d,k,k=1).mean()),draw_panel=x.mean(2).tolist())
        if not english:
            rows = info[p]["audit"]
            masks = dict(low_overlap=np.argsort([r["jaccard"] for r in rows],kind="stable")[:len(rows)//2],
                         distant_ref=np.flatnonzero([r["reference_peak"]<.4 for r in rows]))
            subsets[p] = {}
            for s,ix in masks.items():
                subsets[p][s] = dict(n=len(ix),top10={d:float(x[:,:,ix].mean()) for d,x in
                                         dict(chemistry=a,**controls).items()})
            subsets[p]["same_source"] = {d:credits(raw,p,d,same=True).mean((0,2)).tolist() for d in DOMAINS}
    widened = all(tests[p]["narrow"]["passes"] for p in FAMILIES)
    transfer = all(tests[p]["shuffled_fit"]["passes"] for p in EDITORIAL)
    specificity = transfer and all(tests[p][d]["passes"] for p in EDITORIAL for d in DOMAINS[1:])
    return dict(tier=TIER,width_pass=widened,transfer_pass=transfer,specificity_pass=specificity,
        contrasts=tests,accuracy=summary,secondary=subsets)


def main(src,selection,out):
    rows,raw,info = extract(src,selection)
    out.mkdir()
    save(out/"decision.json",dict(decision(raw,info),raw=digest(src/"manifest.json"),rows=len(rows)))
    with (out/"grid.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

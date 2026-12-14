"""Recompute geometry and permutation results from held-out directions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import clean, digest, save
from .geometry import PRIMARY, RANKS, draws, holm, isometry_gate, paired, residual, span
from .study import FAMILIES, COPIES, write
from .prepare import SEED, SIZE, TASKS, TIER


def native(z,i):
    x,static = z["x"],z["static"]
    short,full = (span(z["nuisance"][:,:k]) for k in (2,6))
    arm = {}
    for name in ["atlas","counts"]+[f+str(j) for f in FAMILIES for j in range(COPIES)]:
        v = z[name]
        arm[name] = dict(cka=float(x@v), original=float(x@residual(v,short)),
                         extended=float(x@residual(v,full)), static=float(static@residual(v,full)))
    means = {f:np.mean([z[f+str(j)] for j in range(COPIES)],axis=0) for f in FAMILIES}
    differences = np.column_stack([z["atlas"]]+[z["atlas"]-means[f] for f in FAMILIES])
    contrasts = residual(differences,full)
    observed = x@contrasts
    null = draws(x,contrasts,z["strata"],SEED+1000+i)
    p = (1+np.sum(null>=observed-1e-12,axis=0))/(1+len(null))
    test = dict(delta=observed.tolist(),p=p.tolist(),
                strata=np.bincount(z["strata"],minlength=8).tolist(),
                nuisance_rank=full.shape[1],arms=arm)
    return test,dict(x=x,contrasts=contrasts,strata=z["strata"],null=null)


def subspaces(root,i):
    task = "iupac" if i>=4 else "prose"
    offset = (i%4)*SIZE
    ids = slice(offset,offset+SIZE)
    results,raw = {},{}
    for path in sorted(root.glob(task+"_*.npz")):
        name = path.stem.split("_",1)[1]
        with np.load(path) as archive:
            arr = {k:archive[k][ids] for k in ("x","static","y","ex","ef","ey")}
        for control in ([False,True] if name=="atlas" else [False]):
            label = "fixed" if control else name
            x,ex = (arr["static"],arr["ef"]) if control else (arr["x"],arr["ex"])
            y,ey = arr["y"],arr["ey"]
            results[label] = {str(k):paired(x[:,:k],y[:,:k],ex,ey) for k in RANKS}
            if name in ("atlas","counts","shuffled"):
                for key,v in (("x",x[:,:PRIMARY]),("y",y[:,:PRIMARY]),("ex",ex),("ey",ey)):
                    raw[label+"_"+key] = v
    r = str(PRIMARY)
    focus = results["atlas"][r]
    means = {f:float(np.mean([results[f+str(j)][r]["cka"] for j in range(COPIES)]))
             for f in FAMILIES}
    means["counts"] = results["counts"][r]["cka"]
    return dict(arms=results,isometry=isometry_gate(focus),comparators=means,
                atlas_lead=bool(focus["cka"]>max(means.values()))),raw


def main(root,out):
    stamp = clean()
    verify(root)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,input_manifest=digest(root/"manifest.json")))
    panels = {}
    for i in range(6):
        name = TASKS[i//2]+"_"+"AB"[i%2]
        with np.load(root/f"native{i}.npz") as z:
            raw,record = native(z,i)
        proj,selected = subspaces(root,i)
        write(out/(name+".npz"),dict(**record,**selected))
        panels[name] = dict(native=raw,projection=proj)
        print("Scored",name,flush=True)
    primary = list(panels.values())[:2]
    q = holm([p for panel in primary for p in panel["native"]["p"]]).reshape(2,3)
    for panel,adj in zip(primary,q):
        panel["native"]["holm"] = adj.tolist()
    gates = dict(native=bool(q.max()<=.05 and all(min(v["native"]["delta"])>0 for v in primary)),
                 isometry=all(v["projection"]["isometry"] for v in primary),
                 atlas_lead=all(v["projection"]["atlas_lead"] for v in primary))
    save(out/"summary.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         gates=gates,panels=panels,tests=["against_zero",*FAMILIES]))
    with (out/"subspaces.csv").open("x",newline="") as file:
        columns = ["panel","arm","width","tier"]+sorted(primary[0]["projection"]["arms"]["atlas"]["32"])
        writer = csv.DictWriter(file,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        for name,panel in panels.items():
            for arm,values in panel["projection"]["arms"].items():
                for k,v in values.items():
                    writer.writerow(dict(panel=name,arm=arm,width=k,tier=TIER,**v))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    main(a.root,a.out)

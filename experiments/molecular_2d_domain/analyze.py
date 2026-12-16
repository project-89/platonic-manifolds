"""Recompute the locked paired decision and all descriptive metrics from saved query rows."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest,save
from .corpus import SEED,TIER
from .score import PANELS,CROSS,VIEWS


def hit(a,k):
    return np.clip((k-a[...,0])/a[...,1],0,1)


def metrics(a,local):
    n = len(a)
    if a.shape[1] not in (3,5) or not np.isfinite(a).all() or (
            np.any(a[:,1]<1) or np.any(a[:,0]+a[:,1]>n)):
        raise ValueError("Invalid ranks")
    win = 1-(a[:,0]+.5*(a[:,1]-1))/(n-1)
    out = dict(top1=float(hit(a,1).mean()),top10=float(hit(a,10).mean()),
               cosine=float(a[:,2].mean()),win=float(win.mean()))
    if local:
        out["local1"] = float(hit(a[:,3:],1).mean())
    return out


def extract(src):
    lock = json.loads((src/"lock.json").read_text())
    hits,adj,matched,rows = {},{},{},[]
    for size,d in lock["grid"]:
        tag = size+"_"+d
        meta = json.loads((src/(tag+".json")).read_text())
        with np.load(src/(tag+".npz")) as z:
            for run,details in meta.items():
                mode,k = run.split("_")
                header = dict(scale=size,domain=d,mask=mode,dim=int(k) if mode!="permuted" else 1024,
                              seed_index=k if mode=="permuted" else "",empty=details["empty"])
                keys = []
                for panel in PANELS+CROSS:
                    a = z[run+"/"+panel]
                    if a.shape!=(3,256 if panel in PANELS else 45,5):
                        raise ValueError("Panel mismatch")
                    data = details[panel]
                    keys.append(data)
                    for method,v in zip(VIEWS,a):
                        row = dict(header,panel=panel,method=method,**metrics(v,panel in PANELS))
                        if method=="live":
                            row.update(data)
                        rows.append(row)
                for panel in CROSS:
                    key = "text_"+panel
                    rows.append(dict(header,panel=key,method="text",**metrics(z[run+"/"+key],False)))
                if run=="common_1024" or mode=="permuted":
                    index = (size,d,run)
                    hits[index] = np.stack([hit(z[run+"/"+panel][0],10) for panel in PANELS[:2]])
                    adj[index] = np.array([v["adjusted"] for v in keys[:2]])
                    matched[index] = np.array([v["masked_residual"] for v in keys[:2]])
    return rows,hits,adj,matched


def interval(delta):
    # One draw-averaged difference per molecule, stratified by candidate panel.
    rng = np.random.default_rng(SEED+9)
    samples = []
    for i in range(0,9999,250):
        indices = rng.integers(256,size=(min(9999-i,250),2,256))
        samples.extend(np.take_along_axis(delta[None],indices,axis=2).mean(axis=(1,2)))
    return np.quantile(samples,[.025,.975]).tolist()


def decision(hits,adj,matched):
    def stack(d,values=hits,run="common_1024"):
        return np.stack([values[s,d,run] for s in ("10a","10b")])
    raw = {d:stack(d) for d in ("chemistry","general","physics","combined")}
    for ctl in ("counts","gaussian"):
        raw[ctl] = np.broadcast_to(hits["control",ctl,"common_1024"],(2,2,256))
    raw["permuted"] = np.mean([stack("chemistry",hits,f"permuted_{i}") for i in range(8)],axis=0)
    diff = raw["chemistry"]-raw["general"]
    ci = interval(diff.mean(0))
    pos = (diff.mean(2)>0).all() and ci[0]>0
    cka = stack("chemistry",adj)
    masked = stack("chemistry",matched)
    beats = all(raw["chemistry"].mean()>raw[d].mean() for d in ("physics","counts","permuted"))
    return dict(tier=TIER,primary_pass=bool(pos),specificity_pass=bool(
                pos and beats and (cka>0).all() and (masked>0).all()),
                top10={d:float(x.mean()) for d,x in raw.items()},
                by_draw_panel={d:x.mean(2).tolist() for d,x in raw.items()},
                chemistry_minus_general=float(diff.mean()),query_interval=ci,
                differences=diff.mean(2).tolist(),chemistry_adjusted=cka.tolist(),
                chemistry_masked_residual=masked.tolist())


def main(src,out):
    verify(src)
    rows,hits,adj,matched = extract(src)
    out.mkdir()
    report = decision(hits,adj,matched)
    report["source_manifest_sha256"] = digest(src/"manifest.json")
    report["maximum_empty_strings"] = max(row["empty"] for row in rows)
    report["rows"] = len(rows)
    save(out/"decision.json",report)
    with (out/"grid.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

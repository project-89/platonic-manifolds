"""Rebuild the prespecified contrasts, cutoff curves and summary grid from query ranks."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_domain.analyze import hit, interval, metrics
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest, save
from .score import CROSS, FRESH, OLD_EN, VIEWS, TIER, tag


def extract(src):
    lock = json.loads((src/"lock.json").read_text())
    rows,raw = [],{}
    for category,n,r,d in lock["grid"]:
        key = category+"_"+tag(n,r,d)
        meta = json.loads((src/(key+".json")).read_text())
        with np.load(src/(key+".npz")) as z:
            for run,info in meta.items():
                mask,k = run.split("_")
                for panel in OLD_EN+FRESH+CROSS:
                    a = z[run+"/"+panel]
                    if a.shape!=(3,45 if panel in CROSS else 256,5):
                        raise ValueError("Query array shape")
                    for arm,v in zip(VIEWS,a):
                        row = dict(category=category,millions=n,draw=r,domain=d,mask=mask,dim=int(k),
                                   panel=panel,arm=arm,**metrics(v,panel not in CROSS))
                        if arm=="live":
                            row.update(info[panel])
                        rows.append(row)
                        raw[category,n,r,d,mask,int(k),panel,arm] = v
    return rows,raw


def data(raw,d,n=100,mask="common",panels=FRESH,arm="live",category="literature",dim=1024):
    reps = [""] if d=="counts" else ["ab"] if n==200 else ["a","b"]
    return np.stack([np.stack([raw[category,n,r,d,mask,dim,p,arm] for p in panels]) for r in reps])


def compare(a,b,k=10):
    # Broadcast a single count control over article draws, then average within molecule.
    delta = hit(a,k)-hit(b,k)
    query = delta.mean(0)
    cells = delta.mean(2)
    ci = interval(query)
    return dict(gain=float(query.mean()),interval=ci,by_draw_panel=cells.tolist(),
                all_cells=bool((cells>0).all()),both_draws=bool((cells.mean(1)>0).all()),
                better=int((query>0).sum()),worse=int((query<0).sum()),same=int((query==0).sum()))


def summary(raw):
    domains = ["chemistry","general","scrambled","counts"]
    x = {d:data(raw,d) for d in domains}
    base = x["chemistry"]
    comps = {d:compare(base,x[d]) for d in domains[1:]}
    main = comps["general"]
    passed = main["all_cells"] and main["interval"][0]>0
    context = passed and all(comps[d]["both_draws"] and comps[d]["interval"][0]>0
                             for d in ("counts","scrambled"))
    cross = {d:hit(data(raw,d,panels=CROSS),10).mean((0,2)).tolist() for d in domains}
    transfer = context and all(np.all(np.array(cross["chemistry"])>cross[d]) for d in ("counts","general"))
    scale = {d:compare(data(raw,d,100,"ladder"),data(raw,d,10,"ladder"))
             for d in ("chemistry","general")}
    for v in scale.values():
        v["direction_pass"] = v["both_draws"] and v["interval"][0]>0
    ranges = dict(fresh=x,prior={d:data(raw,d,panels=OLD_EN) for d in domains},
                  discussion_fresh={d:data(raw,d,n=10,category="discussion") for d in domains[:2]},
                  discussion_prior={d:data(raw,d,n=10,category="discussion",panels=OLD_EN)
                                    for d in domains[:2]})
    values = {p:{d:float(hit(y,10).mean()) for d,y in group.items()} for p,group in ranges.items()}
    secondary = dict(first=compare(base,x["general"],1),
                  fixed=compare(base,data(raw,"chemistry",arm="fixed")),
                  wrong=compare(base,data(raw,"chemistry",arm="shuffle")),
                  prior=compare(ranges["prior"]["chemistry"],ranges["prior"]["general"]),
                  discussion_fresh=compare(ranges["discussion_fresh"]["chemistry"],
                                           ranges["discussion_fresh"]["general"]))
    return dict(tier=TIER,primary_pass=passed,context_pass=context,source_transfer_pass=transfer,
        fresh_contrasts=comps,top10=values,source_change=cross,scale=scale,secondary=secondary)


def main(src,out):
    verify(src)
    rows,raw = extract(src)
    out.mkdir()
    decision = summary(raw)
    save(out/"decision.json",dict(decision,raw_manifest=digest(src/"manifest.json"),rows=len(rows)))
    with (out/"grid.csv").open("x",newline="") as fp:
        fields = list(rows[0])
        table = csv.DictWriter(fp,fields,lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    curves = {}
    for name in ("chemistry","general","counts","scrambled"):
        y = data(raw,name)
        curves[name] = [float(hit(y,k).mean()) for k in range(1,257)]
    save(out/"cutoffs.json",dict(tier=TIER,exploratory=True,topk=curves))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

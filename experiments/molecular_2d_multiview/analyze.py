"""Deterministic, offline summary of the tracked per-view similarity records."""
import argparse
import csv
from pathlib import Path
import numpy as np
from experiments.molecular_2d_matrix.prepare import digest,save
from experiments.molecular_2d_matrix.graph import verify
from .prepare import TIER
from .geometry import summarize


def analyze(src,out):
    verify(src)
    out.mkdir()
    panels={}
    seen=set()
    for label in ("primary","simple","coverage"):
        with np.load(src/(label+".npz")) as z:
            records=dict(z)
        ids,pairs=records["cid"],records["pairs"]
        if len(set(ids))!=len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate molecule")
        if len(np.unique(pairs))!=pairs.size or pairs.min()<0 or pairs.max()>=len(ids):
            raise ValueError("Matched pairs are not disjoint")
        seen.update(ids)
        panels[label],null=summarize(records,label=="primary")
        with (out/(label+"_swaps.npy")).open("xb") as f:
            np.save(f,null)
    save(out/"summary.json",dict(tier=TIER,source=digest(src/"manifest.json"),panels=panels,
        null_columns=list(panels["primary"]["tests"])))
    with (out/"all_pairs.csv").open("x",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["panel","molecules","matched_pairs","arm","link","cka","matched","tier"])
        for k,panel in panels.items():
            for method,values in panel["views"].items():
                for link,v in values.items():
                    writer.writerow([k,panel["size"],panel["pairs"],method,link,v["cka"],v["matched"],TIER])
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    analyze(a.src,a.out)

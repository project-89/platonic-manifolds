"""Post hoc paired descriptions of the locked query rows, with no new fits."""
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest,save
from .corpus import TIER
from .score import PANELS
from .analyze import hit, interval


def ranks(root,domain,mode="common_1024",arm=0):
    reps = ("control",) if domain in ("gaussian","counts") else ("10a","10b")
    records = []
    for rep in reps:
        with np.load(root/(rep+"_"+domain+".npz")) as f:
            records.append(np.stack([f[mode+"/"+key][arm] for key in PANELS[:2]]))
    return np.stack(records)


def query(root,domain,mode="common_1024",arm=0,k=10):
    return hit(ranks(root,domain,mode,arm),k)


def cutoffs(root):
    scores = {d:ranks(root,d) for d in ("chemistry","general","physics","combined","counts","gaussian")}
    scores["reassigned"] = np.concatenate([ranks(root,"chemistry",f"permuted_{i}") for i in range(8)])
    def switches(x,y):
        wins = (x[...,0]+x[...,1]<=10)&(y[...,0]>=10)
        return np.flatnonzero(wins.all(0)).tolist()
    a,b = scores["chemistry"],scores["general"]
    curves = {d:[float(hit(x,k).mean()) for k in range(1,257)] for d,x in scores.items()}
    return dict(english_curves=curves,stable_only_chemistry=switches(a,b),stable_only_general=switches(b,a))


def compare(x,y):
    delta = (x-y).mean(0)
    return dict(estimate=float(delta.mean()),interval=interval(delta),
                improved=int((delta>0).sum()),worse=int((delta<0).sum()),same=int((delta==0).sum()))


def main(root,dst):
    verify(root)
    base = query(root,"chemistry")
    checks = {d:compare(base,query(root,d)) for d in ("general","physics","combined","counts","gaussian")}
    checks["fixed_chemistry"] = compare(base,query(root,"chemistry",arm=1))
    checks["shuffle_chemistry"] = compare(base,query(root,"chemistry",arm=2))
    checks["reassigned"] = compare(base,np.mean(
        [query(root,"chemistry",f"permuted_{i}") for i in range(8)],axis=0))
    checks["first_general"] = compare(query(root,"chemistry",k=1),query(root,"general",k=1))
    checks["native_general"] = compare(query(root,"chemistry","native_1024"),query(root,"general","native_1024"))
    save(dst,dict(tier=TIER,source=digest(root/"manifest.json"),post_hoc=True,
                  chemistry_minus_comparator=checks,**cutoffs(root)))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

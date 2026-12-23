"""Explain large practice errors using the same input arrays at finer predictor steps."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import practice_crossover as pc
from practice_crossover import d, p, run, s, OUT


def check(evidence,truth,stored,law,i,j,k):
    name = f"{i}{j}{k}"
    scale = pc.SCALES[i]
    c = p.C(law,pc.STRENGTHS[k],.12,pc.TIMES[j])
    e = replace(evidence,torque=scale*evidence.torque,observed=scale*evidence.observed)
    steps = 2*p.STEPS
    release,_ = p.assimilate(e,c,steps)
    snap,_ = p.gaps(release,c,steps)
    values,_ = p.predict_probe(snap,c,d.PRACTICE_SITE,steps,scale=scale)
    fine = d.layout(values/scale)
    coarse = stored[name]
    n = len(truth)
    bonds = release[2].reshape(n,3,2,8)[:,0]
    gaps = snap[2].reshape(n,3,2,3,8)[:,0]
    baseline = s.local_loss(coarse[:,0],truth[:,0])
    refined = s.local_loss(fine[:,0],truth[:,0])
    values = dict(min_release_fraction=np.min(bonds,axis=(1,2))/c.k0,
                  min_at_taps=np.min(gaps,axis=(1,2,3))/c.k0,
                  peak_shift=np.max(abs(fine-coarse).reshape(n,-1),axis=1),
                  base_loss=baseline, fine_loss=refined,
                  loss_shift=abs(baseline-refined),
                  relative_shift=abs(baseline-refined)/(1+baseline))
    return dict(rows={key:value.tolist() for key,value in values.items()},
                medians={key:float(np.median(value)) for key,value in values.items()},
                maxima={key:float(value.max()) for key,value in values.items()})


def main():
    inputs = run.load_arrays("practice_crossover/input.npz")
    e = d.Evidence(**inputs)
    truth = run.load_arrays("practice_crossover/targets.npz")["free"]
    if len(truth)!=len(d.PRACTICE):
        raise ValueError("Wrong practice count")
    records = {}
    for law in pc.LAWS:
        with np.load(OUT/(law+".npz")) as stored:
            records[law] = {f"{i}{j}{k}":check(e,truth,stored,law,i,j,k) for i,j,k in pc.CELLS}
    json.dump(dict(tier="PRELIMINARY / EXPLORATORY",orders=records,
                   steps_per_tick=2*p.STEPS,seeds=d.PRACTICE),sys.stdout,
              allow_nan=False,sort_keys=True,indent=2)
    print()


if __name__=="__main__":
    main()

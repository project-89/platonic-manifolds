"""Descriptive re-pairing of archived sensor histories. No new prediction or fit."""
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/wave_locality"


def mean(x):
    return x.reshape(len(x),-1).mean(axis=1)


def spatial(y):
    x = (y[...,0,:]-y[...,1,:])/.16
    return x[:,:,0]-x[:,:,1]


def exchange(a,b,p,q):
    """All distances in a pair use the same two-material normalization."""
    den = mean((a-b)**2)+.001**2
    right = (mean((a-p)**2)+mean((b-q)**2))/(2*den)
    crossed = (mean((a-q)**2)+mean((b-p)**2))/(2*den)
    gain = mean((a-b)*(p-q))/den
    cost = mean((p-q)**2)/den
    same = mean((a-b)**2)/den
    difference = mean(((a-b)-(p-q))**2)/den
    np.testing.assert_allclose(crossed-right,gain,rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(same-difference,2*gain-cost,rtol=1e-11,atol=1e-12)
    return dict(right=right, crossed=crossed, gain=gain, cost=cost,
                no_change=same, difference=difference)


def one_resolution(tag,block):
    with np.load(OUT/f"{tag}_targets.npz") as f:
        targets = spatial(f["free"])
    with np.load(OUT/f"{tag}_input.npz") as f:
        force = f["torque"].reshape(120,len(targets),3,2,8)
        for j in (1,2):
            np.testing.assert_array_equal(force[:,:,0],force[:,:,j])
    rows = {}
    overview = {}
    for name in sorted(block["means"]):
        with np.load(OUT/f"{tag}_forecast_{name}.npz") as f:
            pred = spatial(f["y"])
        rows[name],overview[name] = {},{}
        for j,key in [(1,"shared"),(2,"instant")]:
            r = exchange(targets[:,0],targets[:,j],pred[:,0],pred[:,j])
            np.testing.assert_allclose(r["difference"].mean(),
                block["means"][name]["difference_"+key],rtol=2e-12)
            if name in ("open","open_match","zero"):
                np.testing.assert_array_equal(r["gain"], 0.)
                np.testing.assert_array_equal(r["cost"], 0.)
            rows[name][key] = {k:v.tolist() for k,v in r.items()}
            overview[name][key] = dict(
                means={k:float(v.mean()) for k,v in r.items()},
                right_lower=int(np.sum(r["right"]<r["crossed"])),
                right_lower_2pct=int(np.sum(r["right"]<.98*r["crossed"])),
                crossed_lower_2pct=int(np.sum(r["crossed"]<.98*r["right"])))
    return dict(overview=overview,rows=rows)


if __name__=="__main__":
    doc = json.loads((OUT/"summary.json").read_bytes())
    manifest = json.loads((OUT/"manifest.json").read_bytes())
    report = dict(tier="PRELIMINARY / EXPLORATORY",seeds=manifest["test"],
                  base=one_resolution("base",doc["final"]),
                  fine=one_resolution("fine",doc["fine"]))
    json.dump(report,sys.stdout,indent=2,sort_keys=True,allow_nan=False)
    print()

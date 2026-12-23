"""Descriptive decomposition, downstream of both sealed decisions. Stdout only."""
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/wave_innovation"
NAMES = ("guided","matched_strain","strain","gate_shared","gate_instant","scalar",
         "simple","bank","anchor_guided","anchor_strain","tangent","rational","blind")


def spatial(y):
    odd = (y[...,0,:]-y[...,1,:])/.16
    return odd[:,:,0]-odd[:,:,1]


def inner(a,b):
    return (a*b).reshape(len(a),-1).mean(1)


def split(t,p,u,v):
    """Order-independent attribution for the shift from P to P+U+V."""
    before = t-p
    after = before-u-v
    den = inner(t,t)+1e-6
    ul = inner(u,before+after)/den
    vr = inner(v,before+after)/den
    total = (inner(before,before)-inner(after,after))/den
    np.testing.assert_allclose(ul+vr,total,atol=1.e-12,rtol=1.e-12)
    return dict(local=ul,control=vr,total=total)


def projection(t,p):
    energy = inner(t,t)
    den = energy+1.e-6
    slope = np.divide(inner(t,p),energy,out=np.zeros_like(den),where=energy>0)
    residual = p-slope.reshape((-1,)+(1,)*(p.ndim-1))*t
    gain = (1.-slope)**2*energy/den
    shape = inner(residual,residual)/den
    loss = inner(t-p,t-p)/den
    np.testing.assert_allclose(gain+shape,loss,atol=1.e-12,rtol=1.e-12)
    return dict(slope=slope,size_error=gain,shape_error=shape,loss=loss)


def material(y,j):
    return y[:,0] if j==0 else y[:,0]-y[:,j]


def summarize(record):
    return {k:dict(mean=float(v.mean()),median=float(np.median(v)),
                   positive=int((v>0.).sum()),values=v.tolist()) for k,v in record.items()}


def inspect(t,y,summary):
    result = {}
    baseline = y["matched_strain"]
    guided = y["guided"]
    for j,key in enumerate(("side","difference_shared","difference_instant")):
        target = material(t,j)
        table = {name:summarize(projection(target,material(v,j))) for name,v in y.items()}
        for name,row in table.items():
            np.testing.assert_allclose(row["loss"]["mean"],summary["means"][name][key],
                                       atol=1.e-12,rtol=1.e-12)
        result[key] = dict(per_arm=table)
        if j:
            old = material(baseline,j)
            u = guided[:,0]-baseline[:,0]
            v = baseline[:,j]-guided[:,j]
            allocation = split(target,old,u,v)
            expected = (table["matched_strain"]["loss"]["mean"]-table["guided"]["loss"]["mean"])
            np.testing.assert_allclose(allocation["total"].mean(),expected,atol=1.e-12,rtol=1.e-12)
            result[key]["from_matched_strain"] = summarize(allocation)
    return result


def main():
    summary = json.loads((OUT/"summary.json").read_bytes())
    result = {"tier":"PRELIMINARY / EXPLORATORY"}
    for tag,key in (("base","final"),("fine","fine")):
        with np.load(OUT/(tag+"_targets.npz"),allow_pickle=False) as f:
            t = spatial(f["free"])
        y = {}
        for name in NAMES:
            with np.load(OUT/f"{tag}_forecast_{name}.npz",allow_pickle=False) as f:
                y[name] = spatial(f["y"])
        result[tag] = inspect(t,y,summary[key])
    return result


if __name__=="__main__":
    json.dump(main(),sys.stdout,indent=2,sort_keys=True,allow_nan=False)
    print()

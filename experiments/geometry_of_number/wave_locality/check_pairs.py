"""Cross-check the registered decision table from primary arrays without the runner."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

OUT = Path(__file__).resolve().parents[3] / "results/geometry_of_number/wave_locality"


def mean2(x):
    return np.mean(x*x, axis=tuple(range(1,x.ndim)))


def rms(x):
    return np.sqrt(mean2(x))


def odd(y):
    return (y[...,0,:]-y[...,1,:])/.16


def delta(y):
    h = odd(y)
    return h[:,0]-h[:,1]


def err(q, target, eps=.001):
    return mean2(q-target)/(eps**2+mean2(target))


def check(tag, block):
    with np.load(OUT/(tag+"_targets.npz")) as a:
        t = a["free"]
        reset = delta(a["rest"][:,0])
    values = {}
    def predict(key):
        if key not in values:
            with np.load(OUT/f"{tag}_forecast_{key}.npz") as a:
                values[key] = a["y"]
        return values[key]

    zero = np.zeros_like(t)
    live = predict("live")
    local, shared, instant = [delta(t[:,j]) for j in range(3)]
    prediction = delta(live[:,0])
    live_loss = err(prediction,local)
    reference = err(delta(predict("ekf")[:,0]),local)
    x = {"motion_below_reset":(rms(local-reset),rms(reset),.80)}
    for j,name,other in [(1,"shared",shared),(2,"instant",instant)]:
        x[name+"_below_local"] = (rms(other),rms(local),.80)
        twin = delta(live[:,j])
        x["separate_"+name] = (err(prediction-twin,local-other),err(0.,local-other),.98)
        x["limit_false_"+name] = (rms(twin-other),rms(local),.5)
    for key, signal, floor in (("wave", lambda y:y[:,0,:,:,:2],.015),
                               ("probe", lambda y:odd(y[:,0]),.001)):
        x[key+"_vs_silence"] = (err(signal(live),signal(t),floor),
                                err(signal(zero),signal(t),floor),.98)
    rivals = ("zero frozen frozen_match elastic shared uniform uniform_hold swapped "
              "swapped_early uniform_early erased stop_at_release stop_at_probe "
              "open open_match rational tangent relax ekf").split()
    for name in rivals:
        score = err(delta(predict(name)[:,0]),local)
        x["live_vs_"+name] = (live_loss,score,.98)
        if name in {"zero","shared"}:
            x["ekf_vs_"+name] = (reference,score,.98)

    tests = block["comparisons"]
    if len(x) != 30 or x.keys()!=tests.keys() or len(t)!=128:
        raise ValueError("Comparison list or number of independent histories")
    keys = list(x)
    w = [np.count_nonzero(a < f*b) for a,b,f in x.values()]
    tails = binom.sf(np.array(w)-1,len(t),.5)
    order = np.argsort(tails)
    holm = np.empty(len(tails))
    holm[order] = np.minimum(1., np.maximum.accumulate(tails[order]*np.arange(len(tails),0,-1)))
    for i,k in enumerate(keys):
        a,b,f = x[k]
        row = tests[k]
        win = holm[i]<=.05 and a.mean()<f*b.mean()
        reverse = np.count_nonzero(b < f*a)
        if (row["wins"]!=w[i] or row["reverse"]!=reverse or row["passed"]!=bool(win)
                or row["near_ties"]!=len(t)-w[i]-reverse):
            raise ValueError("Mismatch in "+k)
        np.testing.assert_allclose([row["mean_first"], row["mean_second"],
                                    row["p"],row["p_holm"]],
                                   [a.mean(),b.mean(),tails[i],holm[i]],atol=0.,rtol=2e-12)
    print(tag,len(t),"devices,",len(x),"directional pairs verified independently")


if __name__=="__main__":
    report = json.loads((OUT/"summary.json").read_bytes())
    check("base",report["final"])
    check("fine",report["fine"])

"""Recompute all descriptive screens from unaggregated edge and neighbor rows."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

from .measure import ARMS,OUT,VIEWS,TIER,require,sha,write

SLICES = dict(primary=slice(50),both=slice(26),plain=slice(26,50),rest=slice(50,None))
EPS = 1e-12


def describe(x):
    wins = int((x>EPS).sum())
    losses = int((x< -EPS).sum())
    tail = float(binomtest(wins,wins+losses,alternative="greater").pvalue) if wins+losses else 1.
    return dict(mean=float(x.mean()),wins=wins,ties=int(len(x)-wins-losses),
                total=len(x),tail=tail,passed=bool(x.mean()>EPS and tail<=.05))


def collapse(x):
    return np.concatenate([x[:5],x[5:].mean(0,keepdims=True)])


def factor_report(edges):
    delta = collapse((edges[:,:,::2]-edges[:,:,1::2]).mean(2))
    rows = dict(zip(ARMS,delta))
    for a,b in (("direct","permuted"),("live","frozen"),("live","reassigned"),("live","direct")):
        rows[a+"_over_"+b] = rows[a]-rows[b]
    return {k:{arm:describe(d[ix]) for arm,d in rows.items()} for k,ix in SLICES.items()}


def choice(margin):
    score = collapse(.5+.5*(margin>EPS)-.5*(margin< -EPS))
    out = {}
    for name,row in zip(ARMS,score):
        means = row.mean(0)
        out[name] = dict(cross=float(means[0]),inside=float(means[1]),
              penalty=float(means[1]-means[0]),by_boundary=row.reshape(8,20,2).mean(1).tolist())
    return out


def summarize(folder):
    seal = json.loads((folder/"lock.json").read_bytes())
    require(sha(folder/"pre.json")==seal["pre_run_bundle_sha256"],"Pre-run changed")
    result = dict(tier=TIER,seal=sha(folder/"lock.json"),views={})
    for name in VIEWS:
        file = name+".npz"
        require(sha(folder/file)==seal["files"][file],"Scores changed")
        with np.load(folder/file) as z:
            cap = z["capital"]
            result["views"][name] = dict(raw=factor_report(z["edges"]),
              adjusted=factor_report(z["edges"]-z["prediction"]),neighbor=choice(z["margins"]),
              capital=dict(initial=float(cap[0].mean()),final=float(cap[-1].mean()),
              minimum_increment=float(np.diff(cap,axis=0).min()),
              relative_change=float(np.sqrt(np.mean((z["weights"]-1)**2)))))
    p = result["views"]["plain"]
    def succeeds(kind,*targets):
        return all(p[kind]["primary"][arm]["passed"] for arm in targets)
    basic = all(succeeds(kind,"direct","direct_over_permuted") for kind in ("raw","adjusted"))
    plastic = all(succeeds(kind,"live","live_over_frozen","live_over_reassigned",
                          "live_over_direct") for kind in ("raw","adjusted"))
    result["screens"] = dict(shared_factor=basic,adaptive_gain=plastic)
    return result


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"language"
    result = summarize(folder)
    if "--write" in sys.argv:
        write(folder/"report.json",result)
    require(result==json.loads((folder/"report.json").read_bytes()),"Summary changed")
    print(sha(folder/"report.json"))

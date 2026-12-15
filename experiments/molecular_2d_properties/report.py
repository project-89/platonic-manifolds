"""Reconstruct the paired-block estimands from archived four-by-four scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from .measure import (HERE, MAIN, TIER, DRAWS, SECONDARY, BUDGET, arms, directed, labels,
                      draws, split, design, digest)


def credit(m):
    return (m>1e-10).astype(float) + .5*(np.abs(m)<=1e-10)


def metrics(s):
    m = directed(s)
    within, cross = split(m)
    hit, other = split(credit(m))
    return dict(within=within, cross=cross, group_term=2*cross-within,
                within_accuracy=hit, cross_accuracy=other)


def resampling(n):
    return np.random.default_rng(891734).multinomial(n,np.full(n,1/n),size=10000)/n


def delta(x, w):
    lo,hi = np.quantile(w@x,[.025,.975])
    return dict(mean=float(np.mean(x)),low=float(lo),high=float(hi))


def contrast(rows, w):
    n = (len(rows)-1)//2
    real = rows[0]
    output = dict(real=float(real.mean()),draws=n)
    for key, bank in (("uniform",rows[1:n+1]),("restricted",rows[n+1:])):
        avg = bank.mean(0)
        output[key] = dict(shuffled=float(avg.mean()),difference=delta(real-avg,w),
            upper_tail=float((1+(bank.mean(1)>=real.mean()).sum())/(len(bank)+1)))
    return output


def summarize(path):
    pre = json.loads((path/"pre.json").read_bytes())
    lock = json.loads((path/"lock.json").read_bytes())
    if digest(path/"pre.json")!=lock["pre_run_bundle_sha256"]:
        raise ValueError("Pre-run bundle changed")
    for base, pins in ((path,lock["files"]),(HERE,pre["files"])):
        for k,h in pins.items():
            if digest(base/k)!=h:
                raise ValueError(k)
    p = design()
    setup = dict(np.load(path/"setup.npz"))
    np.testing.assert_array_equal(setup["state"],labels(p))
    np.testing.assert_array_equal(setup["order"],draws(setup["state"][:BUDGET]))
    w = resampling(p["blocks"])
    summary = dict(commit=pre["commit"],tier=TIER,blocks=p["blocks"],fits={},classification={},
                   maps={},paired_live_minus_control={})
    for k in ("live","heavy",*MAIN):
        summary["classification"][k] = {m:float(a.mean()) for m,a in metrics(setup[k]).items()}
    actual = {}
    for name,_,_,_ in arms():
        raw = dict(np.load(path/(name+".npz")))
        count = 1+2*(DRAWS if name in MAIN else SECONDARY)
        if raw["scores"].shape!=(count,p["blocks"],4,4) or not all(np.isfinite(v).all() for v in raw.values()):
            raise ValueError(name)
        summary["fits"][name] = dict(fits=count,min_ratio=float(raw["ratios"].min()),
                                      max_error=float(raw["error"].max()))
        values = metrics(raw["scores"])
        actual[name] = {k:v[0] for k,v in values.items()}
        summary["maps"][name] = {k:contrast(v,w) for k,v in values.items()}
    for k in actual["atlas"]:
        actual.setdefault("gaussian_mean",{})[k] = np.mean([actual["gaussian"+str(i)][k] for i in range(8)],axis=0)
    summary["gaussian_mean"] = {k:float(v.mean()) for k,v in actual["gaussian_mean"].items()}
    for target in MAIN:
        comparisons = summary["paired_live_minus_control"][target] = {}
        for other in (["fixed_"+target,"fp_"+target] + (["counts","gaussian_mean"] if target=="atlas" else [])):
            comparisons[other] = {k:delta(actual[target][k]-actual[other][k],w)
                                  for k in ("within_accuracy","cross_accuracy")}
    test = summary["maps"]["qwen"]["within"]["restricted"]
    diff = test["difference"]
    summary["primary"] = ("miss" if diff["mean"]<=0 else "supported"
                          if diff["low"]>0 and test["upper_tail"]<=.05 else "inconclusive")
    return summary


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",type=Path,nargs="?",default=HERE/"scores")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    body = json.dumps(summarize(args.path),indent=1,allow_nan=False)+"\n"
    path = args.path/"report.json"
    if args.write:
        with path.open("x") as out:
            out.write(body)
    if path.read_text()!=body:
        raise ValueError("Summary mismatch")
    print("Reproduced",digest(path))

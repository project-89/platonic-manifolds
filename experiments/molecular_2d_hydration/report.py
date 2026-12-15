"""Recompute all I5G estimates and decisions directly from per-pair margins."""
import argparse
import json
from pathlib import Path

import numpy as np

from .measure import MAIN, N, PERMS, ROUTES, arms, signs
from .panel import HERE, TIER, digest, save
from .prepare import panel


def credit(x):
    return .5 + .5*((x>1e-10).astype(float)-(x< -1e-10).astype(float))


def estimate(x,index):
    d = x[0]-x[1:].mean(0)
    return dict(real=float(x[0].mean()),shuffled=float(x[1:].mean()),delta=float(d.mean()),
                interval=np.quantile(d[index].mean(1),[.025,.975]).tolist())


def summarize_fit(x,index):
    means = x.mean(1)
    tail = (1+int(np.sum(means[1:]>=means[0])))/len(means)
    return dict(margin=estimate(x,index),accuracy=estimate(credit(x),index),tail=tail,
                ties=int((np.abs(x[0])<=1e-10).sum()))


def verdict(summary,keys):
    z = [summary[k]["all"] for k in keys]
    if all(item["margin"]["interval"][0]>0 and item["tail"]<=.05 for item in z):
        return "supported"
    if any(item["margin"]["delta"]<=0 for item in z):
        return "missed"
    return "inconclusive"


def ranks(m):
    means = m.mean(1)
    return dict(assignments=len(m),at_least_as_good=int((means>=means[0]-1e-10).sum()),
                best=float(means.max()),intended=float(means[0]))


def summary(path):
    lock = json.loads((path/"lock.json").read_bytes())
    if lock["pre_run_bundle_sha256"]!=digest(path/"pre.json"):
        raise ValueError("Run seal")
    for k,h in lock["files"].items():
        if digest(path/k)!=h:
            raise ValueError(k)
    data = panel()
    n = data["test_pairs"]
    bands = np.array([r["band"] for r in data["rows"]]).reshape(-1,2)
    negative = (bands[N:]<4).all(axis=1)
    keep = PERMS[:,4]==4
    rng = np.random.default_rng(891743)
    boot = rng.integers(n,size=(10000,n))
    n_neg = int(negative.sum())
    other = rng.integers(n_neg,size=(10000,n_neg))

    def describe(score):
        if not np.isfinite(score).all() or score.shape[1]!=n:
            raise ValueError("Per-pair scores")
        return dict(all=summarize_fit(score,boot),negative=summarize_fit(score[:,negative],other))

    out = dict(tier=TIER,reference_pairs=N,test_pairs=n,two_negative=n_neg,seal=digest(path/"lock.json"),
               arms={},checks={},scalar={})
    with np.load(path/"setup.npz") as setup:
        for k,expected in (("bands",bands),("swaps",signs()),("permutations",PERMS)):
            np.testing.assert_array_equal(setup[k],expected)
        for k in ("mass","logp"):
            out["scalar"][k] = describe(setup[k])
    for key,*_ in arms():
        with np.load(path/(key+".npz")) as z:
            m = z["scores"]
            alt = z["assignments"]
            if m.shape!=(4,1000 if key in MAIN else 200,n) or alt.shape!=(2,120,n):
                raise ValueError("Score dimensions")
            np.testing.assert_allclose(m[[1,2],0],alt[:,0],atol=1e-11,rtol=0)
            out["checks"][key] = dict(max_span_residual=float(z["span_error"].max()),
                                       minimum_ratio=float(z["rank_ratio"].min()))
        stats = {route:describe(scores) for route,scores in zip(ROUTES,m)}
        for k,values in zip(("AB","BA"),alt):
            stats[k]["all"]["rank"] = ranks(values)
            stats[k]["negative"]["rank"] = ranks(values[keep][:,negative])
        out["arms"][key] = stats
    z = out["arms"]["qwen"]
    out["decision"] = dict(both_within=verdict(z,("AA","BB")),both_within_and_crossed=verdict(z,ROUTES))
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",type=Path,nargs="?",default=HERE/"scores")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    report = summary(args.path)
    dest = args.path/"report.json"
    if args.write:
        save(dest,report)
    if dest.read_text()!=json.dumps(report,sort_keys=True,allow_nan=False,indent=1)+"\n":
        raise ValueError("Summary mismatch")
    print("Reproduced",digest(dest),report["decision"])

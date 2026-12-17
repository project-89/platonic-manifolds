"""Check the structural prerequisite on sealed pairs before any language fit."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binom

from experiments.molecular_2d_minimal_pairs.analyze import samples,estimate
from experiments.molecular_2d_minimal_pairs.score import credit
from .panel import GROUPS,TIER,clean,digest,save,seal,verify

HERE = Path(__file__).parent


def layout(panel):
    verify(panel)
    refs = json.loads((panel/"references.json").read_bytes())
    pairs = json.loads((panel/"pairs.json").read_bytes())
    split = np.array([r["split"] for r in pairs])
    test,fit = np.flatnonzero(split=="test"),np.flatnonzero(split=="calibration")
    group = np.array([GROUPS.index(r["group"]) for r in pairs])
    assert not np.intersect1d(fit,test).size and len(fit)+len(test)==len(group)
    assert np.all(np.bincount(group[test])==len(test)//3)
    assert np.all(np.bincount(group[fit])==len(fit)//3)
    assert len({r["scaffold"] for r in refs+pairs})==len(refs)+len(pairs)
    return refs,pairs,group,test,fit


def planning(n):
    k = int(binom.ppf(.95,n,.5))+1
    return dict(n=n,critical=k,power55=float(binom.sf(k-1,n,.55)),power60=float(binom.sf(k-1,n,.6)))


def contrast(x,group,test,fit):
    dx = x[::2].astype(float)-x[1::2].astype(float)
    basis = np.array([dx[fit[group[fit]==g]].mean(0) for g in range(3)])
    return dx[test]@basis.T


def run(panel,out):
    stamp = clean()
    refs,pairs,group,test,fit = layout(panel)
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,protocol=digest(HERE/"PROTOCOL.md"),
         panel=digest(panel/"manifest.json"),power=planning(len(test)),per_group=planning(len(test)//3)))
    with np.load(panel/"physical.npz") as z:
        assert z["live"].shape==(len(refs)+2*len(pairs),512) and np.max(z["j"])<100000
        scores = np.stack([contrast(z[k][len(refs):],group,test,fit) for k in ("live","fixed")])
    np.savez_compressed(out/"raw.npz",test=test,fit=fit,group=group[test],scores=scores)
    save(out/"decision.json",dict(analyze(out/"raw.npz"),pre_run_bundle_sha256=digest(out/"lock.json")))
    seal(out)


def analyze(path):
    with np.load(path) as z:
        group,scores = z["group"],z["scores"]
    assert scores.shape==(2,len(group),3) and np.isfinite(scores).all()
    ix = samples(group)
    summary = {}
    for k,a in zip(("live","fixed"),scores,strict=True):
        y = credit(a[np.arange(len(group)),group])
        by = {name:float(y[group==j].mean()) for j,name in enumerate(GROUPS)}
        summary[k] = dict(estimate(y[None],ix),by_group=by,credit=float(y.sum()))
    live = summary["live"]
    proceed = live["interval"][0]>.5 and min(live["by_group"].values())>.5
    return dict(tier=TIER,eligible=proceed,n=len(group),raw=digest(path),**summary)


def replay(src):
    verify(src)
    result = analyze(src/"raw.npz")
    assert dict(result,pre_run_bundle_sha256=digest(src/"lock.json"))==json.loads((src/"decision.json").read_bytes())
    return result


if __name__=="__main__":
    if sys.argv[1]=="run":
        run(*map(Path,sys.argv[2:]))
    else:
        print(replay(Path(sys.argv[2])))

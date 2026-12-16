"""Blind stage. No probe pairs, target values, axes or solution files are used here."""
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy
from scipy.special import i0e,i1e

from ..anonymous.study import solve
from ..measure import K,STEPS,DT,unit,star
from .cone import polytope
from .panel import HERE,OUT,LEVELS,SEEDS,BOXES,TIER,clean,inputs,require,sha,write,schedule

ARMS = ("live","fixed","reassigned","direct","degree","control")
TRACKS = ("transfer","unrestricted")
WORLDS = ("ordinary","exchanged")


def incidence(n,facts):
    """Across all product roles, who appeared next to whom?"""
    partner = np.zeros((n,n))
    out = np.zeros_like(partner)
    i,j,k = facts.T
    np.add.at(partner,(i,j),1.)
    np.add.at(partner,(j,i),1.)
    np.add.at(out,(i,k),1.)
    np.add.at(out,(j,k),1.)
    # An ID-specific unit count keeps isolated symbols separate, with no order information.
    direct = unit(np.hstack([partner,out,out.T,np.eye(n)]))
    counts = np.column_stack([partner.sum(1),out.sum(0)/2])
    degree = unit(np.column_stack([np.ones(n),np.log1p(counts)]))
    return direct,degree,counts


def charts(n,facts,seed):
    """Product-driven adaptation, followed by an order reader on the resulting chart."""
    direct,degree,counts = incidence(n,facts)
    (live,fixed,reassigned),trace = star(direct,seed)
    # Evaluate the remaining bond gradient after the last best response.
    w = trace["weights"]
    near = trace["neighbors"]
    g = live@direct.T
    c = np.take_along_axis(g,near,axis=1)
    trace["residual"] = c*i1e(w)/i0e(w)-2*w/K
    trace["fixed_response"] = np.linalg.norm(live-fixed,axis=1)
    # Reassign the live directions to different IDs, without changing their distribution.
    trace["relabel"] = np.random.default_rng(seed+1).permutation(n)
    rows = (live,fixed,reassigned,direct,degree,live[trace["relabel"]])
    grams = np.stack([x@x.T for x in rows])
    return grams,counts,trace


def read(grams,pairs):
    """Contrast of average similarity to high versus low members of calibration pairs."""
    n = grams.shape[-1]
    lo,hi = pairs.T
    balance = np.bincount(hi,minlength=n)-np.bincount(lo,minlength=n)
    return grams@balance/max(1,len(pairs))


def cutoff(n,facts,idx):
    # More frequent use as an operand predicts smaller size under a magnitude cutoff.
    return -np.bincount(facts[idx,:2].ravel(),minlength=n)


def observe(x,y,seed):
    n,facts = int(x["n"]),x["facts"]
    grams,counts,trace = charts(n,facts,seed)
    z,s = solve(n,facts)  # analytic information control only
    arrays = dict(grams=grams,counts=counts,basis=z,singular=s,**trace)
    for world,idx in enumerate(y["keep"]):
        arrays[f"cut_{world}"] = cutoff(n,facts,idx)
    arrays["uniform"] = cutoff(n,facts,np.arange(y["keep"].shape[1]))
    for track,views in enumerate(y["order"]):
        for world,clues in enumerate(views):
            for budget in LEVELS:
                key = f"{track}_{world}_{budget}"
                pairs = clues[:budget]
                arrays["reader_"+key] = read(grams,pairs)
                arrays["vertices_"+key] = polytope(z,pairs)
    require(all(np.isfinite(a).all() for a in arrays.values()),"Nonfinite observation")
    return arrays


def run(dest):
    start = time.perf_counter()
    stamp = clean()
    dest.mkdir()
    write(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=sha(HERE/"PROTOCOL.md"),
        panels=sha(OUT/"panels/lock.json"),arms=ARMS,seeds=SEEDS,boxes=BOXES,levels=LEVELS,
        tracks=TRACKS,worlds=WORLDS,k=K,steps=STEPS,dt=DT,numpy=np.__version__,scipy=scipy.__version__))
    for tag,seed,axes,cap in schedule():
        raw = inputs(tag,("products","clues"))
        arrays = observe(raw["products"],raw["clues"],seed*1000+axes*100+cap*10)
        np.savez_compressed(dest/(tag+".npz"),**arrays)
    write(dest/"lock.json",dict(pre_run_bundle_sha256=sha(dest/"pre.json"),
         files={p.name:sha(p) for p in sorted(dest.glob("*.npz"))}))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(seconds=time.perf_counter()-start,
          peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,seal=sha(dest/"lock.json"))))


if __name__=="__main__":
    run(Path(sys.argv[1]))

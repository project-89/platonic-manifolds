"""Strict decisions, distance to a wrong label and finite-panel information ceilings."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from ..turn_code.study import EPS, PAIRS

GUARD = 1e-12


def decide(y,z,knots,f=EPS):
    """Return clean label and worst signed y slack throughout the error rectangle.

    For a known direction the upper and lower cutoffs suffice. Include any
    interior knots so this also works without an assumed slope sign.
    """
    x,t = knots.T
    cut = np.interp(z,x,t)
    a = abs(y)
    if a<=GUARD or abs(a-cut)<=GUARD:
        return dict(guess=-1,slack=0.,robust=False)
    first = 1 if y>0 else -1
    same = a>cut
    label = PAIRS.index((first,first if same else -first))
    ends = np.interp([z-f,z+f],x,t)
    values = np.r_[ends,t[(x>z-f)&(x<z+f)]]
    # Positive T. For same signs y never needs a separate zero crossing check.
    slack = float((a-values.max() if same else min(a,values.min()-a))-EPS)
    return dict(guess=label,slack=slack,robust=slack>GUARD)


def fixed(y,cut):
    return decide(y,0.,np.array([[0.,cut]]),0.)


def totals(rows,key):
    correct = [r for r in rows if r[key]["guess"]==r["truth"]]
    safe = [r for r in correct if r[key]["robust"]]
    failed = {r["wait"] for r in rows if r[key]["guess"]!=r["truth"] or not r[key]["robust"]}
    return dict(n=len(rows),clean=len(correct),robust=len(safe),
                ties=sum(r[key]["guess"]<0 for r in rows),
                complete=sorted({r["wait"] for r in rows}-failed))


def envelope(rows,second=True,f=EPS):
    """Best possible number of complete schedules, even with hindsight.

    An edge forbids accepting both waits in full. A self-loop rules out that
    wait alone. Retain actual witness readings. The cue address is public.
    """
    waits = tuple(sorted({r["wait"] for r in rows}))
    edges = {}
    closest = {}
    for a,b in combinations(rows,2):
        if a["truth"]==b["truth"] or a["cue"]!=b["cue"]:
            continue
        dy = abs(a["y"]-b["y"])
        dz = abs(a["z"]-b["z"]) if second else dy
        key = tuple(sorted((a["wait"],b["wait"])))
        gap = max(dy/(2*EPS),dz/(2*f))
        loc = "within" if key[0]==key[1] else "across"
        if gap < closest.get(loc,{}).get("distance",float("inf")):
            closest[loc] = dict(distance=gap,waits=list(key),left=a["id"],right=b["id"])
        if gap<=1 and (key not in edges or gap<edges[key]["distance"]):
            edges[key] = dict(waits=list(key),left=a["id"],right=b["id"],distance=gap,
                              midpoint=[(a["y"]+b["y"])/2,
                                        (a["z"]+b["z"])/2 if second else (a["y"]+b["y"])/2])

    @lru_cache(None)
    def best(options):
        if not options:
            return ()
        w,*rest = options
        take = (w,)+best(tuple(t for t in rest if (w,t) not in edges))
        return max(take,best(tuple(rest)),key=len)

    feasible = tuple(w for w in waits if (w,w) not in edges)
    selected = best(feasible)
    return dict(maximum=len(selected),example=list(selected),isolated=list(feasible),
                closest=closest,conflicts=list(edges.values()))

"""Construct label-matched contrasts without reading vector values."""
from math import gcd
import numpy as np

START, STOP = 100,1000
SEED = 891800


def candidates(limit=180):
    """v = (x,x+a,x+a+b,x+a+b+c,x+b+c,x+c). x is minimal."""
    # First and third forward steps are positive. b may be negative.
    choices = {n:[b for b in range(-limit,limit+1)
                  if abs(b)>=7 and gcd(n,b)>=7 and gcd(gcd(n,b),30)==1]
               for n in range(START,STOP)}
    for a in range(7,limit+1):
        for x in range(START,STOP-a):
            if gcd(x,a)<7 or gcd(gcd(x,a),30)!=1:
                continue
            for c in range(7,min(limit+1,STOP-x)):
                if a==c or gcd(x,c)!=1:
                    continue
                for b in choices[x+c]:
                    if b<=-min(a,c) or x+a+b+c>=STOP:
                        continue
                    if (abs(b)<7 or abs(b) in (a,c) or gcd(x+a,b)!=1
                            or gcd(x+b+c,a)!=1):
                        continue
                    g,h = gcd(x+c,b),gcd(x+a+b,c)
                    if min(g,h)<7 or gcd(g*h,30)!=1:
                        continue
                    yield (x,x+a,x+a+b,x+a+b+c,x+b+c,x+c)


def pack(cycles,allowed,rng,tries=64):
    """Disjoint across all six roles. Maximize coverage without inspecting atlas scores."""
    if not cycles:
        return []
    ids = np.flatnonzero(np.all(allowed[np.array(cycles)],axis=1))
    best = []
    for _ in range(tries):
        used = set()
        trial = []
        for k in rng.permutation(ids):
            ring = cycles[k]
            if used.isdisjoint(ring):
                used.update(ring)
                trial.append(ring)
        if len(trial)>len(best):
            best=trial
    return sorted(best)


def panels(span):
    cycles = list(candidates())
    rng = np.random.default_rng(SEED)
    used = np.zeros(STOP,bool)
    out = {}
    for name,mask in (("both",span.all(0)),("plain",span[0]),("rest",np.ones(STOP,bool))):
        panel = pack(cycles,mask&~used,rng)
        out[name] = panel
        used[np.array(panel,dtype=int).ravel()] = True
    return out

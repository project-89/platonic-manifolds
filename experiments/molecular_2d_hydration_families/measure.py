"""I5I. Four fixed scales, twelve off-diagonal transfers, one reference swap per pair."""
import json
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_hydration_matched import measure as prev
from .panel import HERE, TIER, clean, digest, save, panel, flatten, GROUPS

old, N = prev.old, prev.N
WORDS = "ABCD"
ROUTES = ["".join(p) for p in permutations(WORDS,2)]
PERMS = old.PERMS[old.PERMS[:,4]==4]


def wording(langs,key):
    tables = [langs[c] for c in prev.SCALES]
    if key=="distinct":
        return np.eye(20).reshape(4,5,20)
    if key=="counts":
        vocab = np.union1d(*[t["vocabulary"] for t in tables])
        out = np.zeros((2,10,len(vocab)))
        for block,t in zip(out,tables):
            block[:,np.searchsorted(vocab,t["vocabulary"])] = t[key]
        return out.reshape(4,5,-1)
    return np.concatenate([t[key] for t in tables]).reshape(4,5,-1)


def crossed(x,phrases,bands,swaps,rank=4):
    """Fit in the training contrast span, then evaluate three different verbal scales."""
    y = [old.contrast(v,bands) for v in phrases]
    draws,assignments = [],[]
    n = swaps.shape[1]
    for i,train in enumerate(y):
        _,s,vt = svd(train[:n],full_matrices=False,lapack_driver="gesvd")
        if (s>s[0]*1e-10).sum()!=rank:
            raise ValueError("Reference rank")
        basis = vt[:rank].T
        coords = train[:n]@basis
        np.testing.assert_allclose(coords@basis.T,train[:n],rtol=0,atol=1e-10)
        u,s,vh = np.linalg.svd(x[:n].T@(swaps[:,:,None]*coords),full_matrices=False)
        if np.any(s[:,-1]<=s[:,0]*1e-10):
            raise ValueError("Singular fit")
        pred = x[n:]@(u@vh)
        for j,test in enumerate(y):
            if i==j:
                continue
            draws.append(np.einsum("dpr,pr->dp",pred,test[n:]@basis))
            # Permute only the test phrases, using the same relabeling across every route.
            pairs = np.array([[a,b] for a in range(5) for b in range(5)])
            grid = (old.contrast(phrases[j],pairs)@basis).reshape(5,5,rank)
            a,b = PERMS[:,bands[n:,0]],PERMS[:,bands[n:,1]]
            assignments.append(np.einsum("pr,kpr->kp",pred[0],grid[a,b]))
    scores,alt = np.stack(draws),np.stack(assignments)
    np.testing.assert_allclose(alt[:,0],scores[:,0],rtol=0,atol=1e-11)
    if not np.isfinite(scores).all() or not np.isfinite(alt).all():
        raise ValueError("Nonfinite score")
    return dict(scores=scores,assignments=alt)


def inputs():
    groups = panel()
    rows = flatten(groups)
    _,x,langs,bands = prev.inputs()
    pre = json.loads((HERE/"pre.json").read_bytes())
    meta = json.loads((HERE/"features.json").read_bytes())
    if (digest(HERE/"panel/lock.json")!=pre["panel"] or
            digest(HERE/"pre.json")!=meta["pre_run_bundle_sha256"] or
            digest(HERE/"features.npz")!=meta["features"]):
        raise ValueError("Input seals")
    with np.load(HERE/"features.npz") as z:
        data = {k:np.vstack([v[:2*N],z[k]]) for k,v in x.items()}
    test = np.array([r["band"] for r in rows]).reshape(-1,2)
    return groups,data,langs,np.vstack([bands[:N],test])


def measure(dest):
    stamp = clean()
    groups,data,langs,bands = inputs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
        inputs={k:digest(HERE/k) for k in ("panel/lock.json","features.json")},
        reference={d.name:{k:digest(d/k) for k in ("panel/lock.json","features.json","qwen.json")}
                   for d in (old.HERE,prev.HERE)}))
    order = np.concatenate([prev.strata(groups[k]) for k in GROUPS])
    swaps = old.signs()
    mass = old.scalar(np.round(data["descriptors"][:,0],6),bands,swaps[:200])
    np.savez_compressed(dest/"setup.npz",bands=bands,swaps=swaps,order=order,routes=ROUTES,
                        permutations=PERMS,mass=mass)
    charts = {}
    for key,source,target,d in old.arms():
        if (source,d) not in charts:
            z = old.chart(data[source],d,source=="descriptors",n=2*N)
            charts[source,d] = old.normalized(z[::2]-z[1::2])
        results = crossed(charts[source,d],wording(langs,target),bands,
                          swaps if key in old.MAIN else swaps[:200],1 if target=="ordinal" else 4)
        np.savez_compressed(dest/(key+".npz"),**results)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

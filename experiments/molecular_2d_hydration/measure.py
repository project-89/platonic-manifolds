"""Fit partial isometries on pairs of references and change only the candidate wording."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_properties.measure import chart
from .panel import HERE, TIER, REFERENCES as N, clean, digest, save
from .prepare import panel

MAIN = ("qwen","atlas")
ROUTES = ("AA","AB","BA","BB")
PERMS = np.asarray(list(permutations(range(5))))


def arms():
    for key in MAIN:
        yield key, "live", key, 32
        for source in ("fp","fixed","descriptors","live"):
            width = 12 if source in ("descriptors","live") else 32
            yield ("live12" if source=="live" else source)+"_"+key, source, key, width
    for key in ("counts","distinct","ordinal",*(f"gaussian{i}" for i in range(8))):
        yield key, "live", key, 32


def signs():
    rng = np.random.default_rng(891742)
    return np.vstack([np.ones(N),rng.choice([-1.,1.],size=(999,N))])


def normalized(z):
    norms = np.linalg.norm(z,axis=-1,keepdims=True)
    return np.divide(z,norms,out=np.zeros_like(z),where=norms>1e-12)


def contrast(values,pairs):
    return normalized(values[pairs[...,0]]-values[pairs[...,1]])


def polar_scores(x, phrases, bands, swaps, rank=4):
    """x = unit pair directions. Text types per family have shape (5, ambient dimension)."""
    n = swaps.shape[1]
    y = [contrast(v,bands) for v in phrases]
    scores = []
    specificity = []
    residuals = []
    ratios = []
    for i,train in enumerate(y):
        # Express all predictions in the span of *training* contrasts of a single family.
        _,s,vt = svd(train[:n],full_matrices=False,lapack_driver="gesvd")
        if (s>s[0]*1e-10).sum()!=rank:
            raise ValueError("Reference contrast rank")
        basis = vt[:rank].T
        r = train[:n] @ basis
        residuals.append(np.max(np.abs(train[:n]-r@basis.T)))
        # One sign per whole pair. A minus sign swaps assignments within the pair.
        cross = x[:n].T @ (swaps[:,:,None]*r)
        u,s,vh = np.linalg.svd(cross,full_matrices=False)
        if np.any(s[:,-1]<=s[:,0]*1e-10):
            raise ValueError("Singular polar fit")
        ratios.append(s[:,-1]/s[:,0])
        pred = x[n:] @ (u @ vh)
        # Do not project B into A and then restore its length.
        for target in y:
            scores.append(np.einsum("dpr,pr->dp",pred,target[n:]@basis))
        table = np.array([[a,b] for a in range(5) for b in range(5)])
        directions = (contrast(phrases[1-i],table) @ basis).reshape(5,5,rank)
        assignments = PERMS[:,bands[n:]]
        candidates = directions[assignments[:,:,0],assignments[:,:,1]]
        specificity.append(np.einsum("pr,kpr->kp",pred[0],candidates))
    scores = np.stack(scores)
    specificity = np.stack(specificity)
    np.testing.assert_allclose(specificity[:,0],scores[[1,2],0],atol=1e-11,rtol=0)
    if max(residuals)>1e-10 or not np.isfinite(scores).all() or not np.isfinite(specificity).all():
        raise ValueError("Nonfinite score or incomplete contrast basis")
    return dict(scores=scores,assignments=specificity,rank_ratio=np.stack(ratios),
                span_error=np.asarray(residuals))


def scalar(values,bands,swaps):
    """Sign of the fitted 1D polar map. Exact ties stay at zero."""
    x = np.sign(values[::2]-values[1::2])
    y = np.sign(bands[:,0]-bands[:,1])
    xy = x*y
    return np.sign(swaps @ xy[:N])[:,None]*xy[None,N:]


def inputs():
    p = panel()
    out = {}
    for name,key in (("features","features"),("qwen","output_sha256")):
        record = json.loads((HERE/(name+".json")).read_bytes())
        path = HERE/(name+".npz")
        if digest(path)!=record[key]:
            raise ValueError("Input archive changed")
        if name=="qwen" and record["panel"]!=digest(HERE/"panel/texts.json"):
            raise ValueError("Unpinned wording")
        with np.load(path) as z:
            if name=="features":
                out.update(dict(z))
            else:
                out["qwen"] = z["states"].astype(float)
    pre = json.loads((HERE/"pre.json").read_bytes())
    meta = json.loads((HERE/"features.json").read_bytes())
    if (pre["panel"]!=digest(HERE/"panel/lock.json") or
            meta["pre_run_bundle_sha256"]!=digest(HERE/"pre.json")):
        raise ValueError("Unpinned molecular panel")
    out["distinct"] = np.eye(10)
    out["ordinal"] = np.tile(np.arange(5,dtype=float),2)[:,None]
    return out,np.array([r["band"] for r in p["rows"]]).reshape(-1,2)


def measure(dest):
    commit = clean()
    data,bands = inputs()
    swaps = signs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=commit,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
         inputs={k:digest(HERE/k) for k in ("panel/lock.json","features.json","qwen.json")}))
    np.savez_compressed(dest/"setup.npz",bands=bands,swaps=swaps,permutations=PERMS,
        mass=scalar(data["descriptors"][:,0],bands,swaps[:200]),
        logp=scalar(data["descriptors"][:,1],bands,swaps[:200]))
    charts = {}
    for name,source,target,d in arms():
        if (source,d) not in charts:
            z = chart(data[source],d,source=="descriptors",n=2*N)
            charts[source,d] = normalized(z[::2]-z[1::2])
        words = data[target].reshape(2,5,-1)
        result = polar_scores(charts[source,d],words,bands,swaps if name in MAIN else swaps[:200],
                              rank=1 if target=="ordinal" else 4)
        np.savez_compressed(dest/(name+".npz"),**result)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))
    print("Score seal",digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

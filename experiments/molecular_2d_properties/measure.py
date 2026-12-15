"""Frozen I5F mappings and complete four-query cosine matrices."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_matrix.views import unit
from .panel import BUDGET, HERE, TIER, clean, digest, save
from .prepare import design

MAIN = ("qwen","atlas")
DRAWS, SECONDARY = 999, 199
GROUP = np.array([1.,1.,-1.,-1.])/2
PEER = np.array([1,0,3,2])
OPPOSITE = np.arange(4)[:,None]//2 != np.arange(4)[None,:]//2


def arms():
    for target in MAIN:
        yield target, "live", target, 32
        for source in ("fp","fixed","descriptors","live"):
            width = 12 if source in ("descriptors","live") else 32
            name = ("live12" if source=="live" else source)+"_"+target
            yield name, source, target, width
    for target in ("counts",*[f"gaussian{i}" for i in range(8)]):
        yield target, "live", target, 32


def draws(state, n=DRAWS):
    free = np.random.default_rng(891732)
    restricted = np.random.default_rng(891733)
    original = np.arange(len(state))
    groups = [original[state==k] for k in (0,1)]
    order = [original]+[free.permutation(original) for _ in range(n)]
    for _ in range(n):
        pi = original.copy()
        for ids in groups:
            pi[ids] = restricted.permutation(ids)
        order.append(pi)
    return np.stack(order)


def chart(values, width, standardize=False, n=BUDGET):
    values = values.astype(float)
    centered = values - values[:n].mean(0)
    if standardize:
        centered /= np.maximum(centered[:n].std(0),1e-12)
    _,s,vt = svd(centered[:n],full_matrices=False,lapack_driver="gesvd")
    if s[width-1] <= s[0]*1e-10:
        raise ValueError("Insufficient PCA rank")
    z = centered @ vt[:width].T
    if np.min(np.linalg.norm(z,axis=1))<=1e-12:
        raise ValueError("Zero projected length")
    return unit(z)


def labels(p):
    state = np.array([int(r["state"]=="liquid") for r in p["rows"]])
    if state[:BUDGET].sum()!=BUDGET//2 or not np.all(state[BUDGET:].reshape(-1,4)==[1,1,0,0]):
        raise ValueError("Group roles changed")
    return state


def blocks(z):
    return z.reshape(-1,4,z.shape[-1])


def score(z,t):
    return blocks(z) @ blocks(t).transpose(0,2,1)


def directed(sim):
    return np.diagonal(sim,axis1=-2,axis2=-1)[...,None]-sim


def split(values):
    return (values[...,np.arange(4),PEER].mean(-1),values[...,OPPOSITE].mean(-1))


def mapped(x, y, order):
    n = order.shape[1]
    xtr,xq = x[:n],x[n:]
    ytr,yq = y[:n],y[n:]
    fits = np.empty((len(order),len(xq)//4,4,4))
    ratios = np.empty(len(order))
    err = np.empty(len(order))
    mean_target = GROUP @ blocks(yq)
    for i,pi in enumerate(order):
        u,s,vh = svd(xtr.T@ytr[pi],full_matrices=False,lapack_driver="gesvd")
        if s[-1]<=s[0]*1e-10:
            raise ValueError("Cross matrix rank loss")
        ratios[i] = s[-1]/s[0]
        z = xq @ (u @ vh)
        if i==0:
            prediction = z
        fits[i] = score(z,yq)
        within,cross = split(directed(fits[i]))
        term = np.einsum("ij,ij->i",GROUP @ blocks(z),mean_target)
        err[i] = np.max(abs(2*cross-within-term))
    if np.max(err)>1e-11:
        raise ValueError("Four-query margin identity failed")
    return dict(scores=fits,ratios=ratios,error=err,prediction=prediction)


def binary(x, state):
    tr = state[:BUDGET]
    centers = np.stack([x[:BUDGET][tr==k].mean(0) for k in (0,1)])
    distance = np.linalg.norm(x[BUDGET:,None]-centers,axis=2)
    pred = np.sign(distance[:,0]-distance[:,1])[:,None]
    return score(pred, (2*state[BUDGET:,None]-1).astype(float))


def inputs(p):
    pre = json.loads((HERE/"pre.json").read_bytes())
    m = json.loads((HERE/"features.json").read_bytes())
    q = json.loads((HERE/"qwen.json").read_bytes())
    if (digest(HERE/"panel/panel.json")!=pre["panel"] or pre["panel"]!=q["panel"] or
            digest(HERE/"pre.json")!=m["pre_run_bundle_sha256"] or
            digest(HERE/"features.npz")!=m["features"] or digest(HERE/"qwen.npz")!=q["output_sha256"]):
        raise ValueError("Feature pins")
    with np.load(HERE/"qwen.npz") as z:
        data = {"qwen":z["states"]}
        np.testing.assert_array_equal(z["lengths"],[r["qwen"] for r in p["rows"]])
    data.update(dict(np.load(HERE/"features.npz")))
    return data


def measure(dest):
    commit = clean()
    p = design()
    data = inputs(p)
    state = labels(p)
    order = draws(state[:BUDGET])
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=commit,uniform=DRAWS,within_state=DRAWS,
                   files={k:digest(HERE/k) for k in ("panel/panel.json","features.json","qwen.json")}))
    charts = {}
    def view(k,d):
        if (k,d) not in charts:
            charts[k,d] = chart(data[k],d,k=="descriptors")
        return charts[k,d]
    baseline = dict(state=state,order=order,live=binary(view("live",32),state),
                    heavy=binary(np.array([[r["heavy"]] for r in p["rows"]],float),state))
    for name,source,target,d in arms():
        pi = order if name in MAIN else np.vstack((order[:SECONDARY+1],order[DRAWS+1:DRAWS+1+SECONDARY]))
        x,y = view(source,d),view(target,d)
        fit = mapped(x,y,pi)
        if name in MAIN:
            centers = np.stack([y[:BUDGET][state[:BUDGET]==k].mean(0) for k in (0,1)])
            baseline[name] = score(fit["prediction"],centers[state[BUDGET:]])
        if not all(np.isfinite(a).all() for a in fit.values()):
            raise ValueError("Nonfinite scores")
        np.savez_compressed(dest/(name+".npz"),**fit)
    np.savez_compressed(dest/"setup.npz",**baseline)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
          files={k.name:digest(k) for k in sorted(dest.glob("*.npz"))}))
    print("Scored", digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

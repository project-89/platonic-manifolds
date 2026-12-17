"""Repeated pairing controls. Keep shared calibration permutations paired."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_domain.score import rank, rows, text_chart
from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_matrix.prepare import clean, digest, save
from experiments.molecular_2d_matrix.graph import verify
from .score import EDITORIAL, GRID, HERE, TIER, encode, load_inputs, table, tag
from .analyze import DOMAINS, hit


def orders(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([np.arange(n)] + [rng.permutation(n) for _ in range(999)])


def evaluate(task, y, order, ref_rank):
    (train, q, _), fit, test, k, names, _ = task
    n = len(test)//2
    t, b, norm, r = text_chart(y[fit], y[test], k)
    assert r>=k and len(train)==order.shape[1] and len(names)==2
    target = (b/norm)[:n]
    t = unit(t)
    near = np.arange(n)[:, None]
    out = np.empty((len(order), n))
    for i,ix in enumerate(order):
        rot,_ = rotate(train,t[ix])
        a = rank((q@rot)[:n],target,near)[:,:3]
        if i==0:
            np.testing.assert_array_equal(a[:,:2],ref_rank[:,:2])
            np.testing.assert_allclose(a[:,2],ref_rank[:,2],rtol=0,atol=1e-12)
        out[i] = hit(a,10)
    return out


def simulate(banks,old,lib,panel,screen,selection,l4,tok,raw,out):
    stamp = clean()
    for d in (banks,old,lib,panel,screen,selection,l4,raw):
        verify(d)
    meta = json.loads((raw/"lock.json").read_text())
    for key,d in (("banks",banks),("selection",selection),("weights",l4)):
        assert meta[key]==digest(d/"manifest.json")
    out.mkdir()
    seeds = dict(zip(EDITORIAL,[451901,451902],strict=True))
    save(out/"lock.json",dict(tier=TIER,commit=stamp,seeds=seeds,raw=digest(raw/"manifest.json"),
                              protocol=digest(HERE/"RECHECK.md")))
    strings,tasks = load_inputs(old,lib,panel,screen,selection)
    mat,ids,_ = encode(strings,tok,l4,banks)
    order = {p:orders(len(tasks[1+2*i][1]),seeds[p]) for i,p in enumerate(EDITORIAL)}
    np.savez_compressed(out/"orders.npz",**order)
    for rep,d in [("","counts")]+GRID:
        key = tag(rep,d)
        dim = 0 if d=="counts" else 4096
        if not dim:
            y = rows(mat.toarray())
        else:
            with np.load(banks/(key+".npz")) as bank:
                code = bank["code"][np.searchsorted(bank["ids"],ids)]
            y = rows(mat@table(code,dim))
        payload = {}
        with np.load(raw/(key+".npz")) as held:
            for t in tasks[1:]:
                name = t[4][0]
                family = name.split("_")[0]
                payload[name] = evaluate(t,y,order[family],held[f"{dim}/{name}"][0])
        np.savez_compressed(out/(key+".npz"),**payload)
        print(key,flush=True)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


def holm(ps):
    prev = 0.
    adj = {}
    for i,k in enumerate(sorted(ps,key=ps.get)):
        prev = min(1.,max(prev,(len(ps)-i)*ps[k]))
        adj[k] = prev
    return adj


def analyze(src,dest):
    verify(src)
    result,ps = {},{}
    for family in EDITORIAL:
        for d in DOMAINS:
            label = family+"_"+d
            trials = []
            for r in ([""] if d=="counts" else ["a","b"]):
                with np.load(src/(tag(r,d)+".npz")) as z:
                    for origin in ("chebi",family):
                        x = z[family+"_from_"+origin]
                        assert len(x)==1000 and np.isfinite(x).all()
                        trials.append(x)
            scores = np.stack(trials).mean(axis=(0,2))
            real,null = scores[0],scores[1:]
            ps[label] = (1+int((null>=real).sum()))/len(scores)
            result[label] = dict(actual=float(real),null_mean=float(null.mean()),
                                 null95=np.quantile(null,[.025,.975]).tolist(),p=ps[label])
    for label,p in holm(ps).items():
        result[label]["holm"] = p
    save(dest,dict(tier=TIER,raw=digest(src/"manifest.json"),results=result))


if __name__=="__main__":
    {"simulate":simulate,"analyze":analyze}[sys.argv[1]](*map(Path,sys.argv[2:]))

"""Post hoc order intervention on the frozen dictionary. English words only."""
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np

from .setup import TIER,VIEWS,HERE,OUT,START,STOP,inputs,clean,sha,require,write
from .measure import unit,codebooks
from .position import detail,equal_length,equivalence,grid

SEEDS = tuple(range(891901,891909))


def slots(data,v):
    book = next(codebooks(data))
    lens = data["lengths"][v]
    cuts = np.r_[0,data["lengths"].ravel().cumsum()]
    blocks = np.zeros((len(lens),4,book.shape[1]))
    for i,n in enumerate(lens):
        j = i+v*len(lens)
        idx = data["indices"][cuts[j]:cuts[j+1]]
        w = 1e-4/(1e-4+data["p"][idx])
        blocks[i,:n] = book[idx]*w[:,None]
    return blocks


def variants(blocks,lens):
    summed = np.zeros_like(blocks)
    summed[:,0] = blocks.sum(1)
    yield summed
    yield blocks
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x = blocks.copy()
        for row,k in zip(x,lens):
            row[:k] = rng.permutation(row[:k],axis=0)
        yield x


def gram(x):
    z = unit(x.reshape(len(x),-1))
    return z@z.T


def summarize(folder):
    seal = json.loads((folder/"lock.json").read_bytes())
    require(sha(folder/"pre.json")==seal["pre_run_bundle_sha256"]
            and sha(folder/"raw.npz")==seal["raw"],"Order digest")
    with np.load(folder/"raw.npz") as z:
        cases = z["cases"]
        rows = []
        for margin,d2,count in zip(z["margins"],z["distances"],z["distinct"]):
            d = detail(cases[:,0],cases[:,2],margin)
            matched = equal_length(cases,z["lengths"],margin)
            rows.append(dict(resolved=int((d2>1e-10).sum()),all_distinct=bool(count),
                 choices=[d[k]["macro"] for k in ("inside","near_crosses")]+matched["means"]))
        pairs = len(z["pairs"])
    pooled,ordered,*shuffles = rows
    control = np.mean([x["choices"] for x in shuffles],axis=0)
    trial = np.array(ordered["choices"])
    return dict(tier=TIER,post_hoc=True,seal=sha(folder/"lock.json"),pairs=pairs,
        distinction=ordered["all_distinct"] and ordered["resolved"]==pairs,
        magnitude=bool(np.all(trial>.5) and np.all(trial>control) and np.all(trial>pooled["choices"])),
        summed=pooled,ordered=ordered,shuffles=shuffles,scrambled=control.tolist())


def run(folder):
    start = time.perf_counter()
    stamp = clean()
    _,data = inputs(OUT/"inputs")
    v = VIEWS.index("words")
    folder.mkdir()
    write(folder/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,code=sha(Path(__file__)),
        design=sha(HERE/"ORDER.md"),source=sha(OUT/"inputs/lock.json"),seeds=SEEDS))
    ids = equivalence(data)[v]
    lens = data["lengths"][v]
    i,j = np.triu_indices(STOP-START,1)
    pairs = np.column_stack((i,j))[ids[i]==ids[j]]
    cases = grid()
    anchor,near,far = cases[:,3:].T-START
    margins,distances,distinct = [],[],[]
    for k,x in enumerate(variants(slots(data,v),lens)):
        g = gram(x)
        if k==1:
            np.testing.assert_allclose(gram(x[:,::-1]),g,atol=1e-12,rtol=0)
        margins.append(g[anchor,near]-g[anchor,far])
        distances.append(2-2*g[tuple(pairs.T)])
        distinct.append(bool((2-2*g[i,j]>1e-10).all()))
    with np.load(OUT/"position/raw.npz") as old:
        np.testing.assert_array_equal(cases,old["cases"])
        np.testing.assert_allclose(margins[0],old["margins"][v],atol=1e-12,rtol=0)
    require(np.isfinite(margins).all() and np.isfinite(distances).all(),"Nonfinite score")
    np.savez_compressed(folder/"raw.npz",cases=cases,lengths=lens,pairs=pairs+START,
           margins=margins,distances=distances,distinct=distinct)
    write(folder/"lock.json",dict(pre_run_bundle_sha256=sha(folder/"pre.json"),raw=sha(folder/"raw.npz")))
    write(folder/"report.json",summarize(folder))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
        seconds=time.perf_counter()-start,digest=sha(folder/"report.json"))))


if __name__=="__main__":
    if len(sys.argv)>1:
        run(Path(sys.argv[1]))
    else:
        path = OUT/"order/report.json"
        require(summarize(path.parent)==json.loads(path.read_bytes()),"Summary changed")
        print(sha(path))

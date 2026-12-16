"""Post hoc place-value audit of frozen R-B inputs. No new language data."""
from collections import defaultdict
from pathlib import Path
import json
import resource
import sys
import time
import numpy as np

from .measure import codebooks,count_matrices,unit
from .setup import START,STOP,OUT,HERE,TIER,VIEWS,clean,inputs,sha,write,require


def equivalence(data):
    ids = data["indices"]
    cuts = np.r_[0,data["lengths"].ravel().cumsum()]
    bags = [tuple(sorted(ids[a:b])) for a,b in zip(cuts,cuts[1:])]
    n = STOP-START
    all_labels = []
    for j in range(len(VIEWS)):
        row = {}
        all_labels.append([row.setdefault(bag,i) for i,bag in enumerate(bags[j*n:(j+1)*n])])
    return np.array(all_labels)


def limits(labels):
    groups = defaultdict(list)
    for index,symbol in enumerate(labels):
        groups[int(symbol)].append(START+index)
    collisions = [vs for vs in groups.values() if len(vs)>1]
    floor = sum(sum(abs(v-vs[len(vs)//2]) for v in vs) for vs in collisions)
    return dict(unique_bags=len(groups),ambiguous=sum(map(len,collisions)),
        identity_ceiling=len(groups)/len(labels),mae_floor=floor/len(labels),
        worst_floor=max((vs[-1]-vs[0] for vs in collisions),default=0)/2,collisions=collisions)


def grid():
    cases = []
    for gap in range(1,34):
        for sign in (-1,1):
            for anchor in range(START,STOP):
                near,far = anchor+sign*gap,anchor-2*sign*gap
                if START<=near<STOP and START<=far<STOP:
                    category = 1 if near//100!=anchor//100 else int(far//100!=anchor//100)*2
                    cases.append((gap,sign,category,anchor,near,far))
    return np.array(cases)


def detail(gaps,cat,margin):
    credit = .5+.5*(margin>1e-12)-.5*(margin< -1e-12)
    result = {}
    for k,name in enumerate(("inside","near_crosses","far_crosses")):
        mask = cat==k
        per_gap = [float(credit[mask&(gaps==g)].mean()) for g in range(1,34)]
        result[name] = dict(cases=int(mask.sum()),by_gap=per_gap,macro=float(np.mean(per_gap)),
                            micro=float(credit[mask].mean()))
    p,q = (np.array(result[k]["by_gap"]) for k in ("inside","near_crosses"))
    return dict(**result,penalty=float((p-q).mean()),worse=int((p>q).sum()))


def equal_length(cases,lengths,margin):
    """Common cells of gap, orientation, anchor hundred and all three token lengths."""
    cells = defaultdict(lambda: [[],[]])
    values = .5+.5*(margin>1e-12)-.5*(margin< -1e-12)
    for (gap,sign,cat,a,b,c),score in zip(cases,values):
        count = lengths[a-START]
        if cat<2 and count==lengths[b-START]==lengths[c-START]:
            cells[gap,sign,a//100,count][cat].append(score)
    common = [(a,b) for a,b in cells.values() if a and b]
    means = [[np.mean(a),np.mean(b)] for a,b in common]
    supported = sorted({int(k[0]) for k,(a,b) in cells.items() if a and b})
    return dict(strata=len(common),supported=supported,cases=[sum(len(c[i]) for c in common) for i in (0,1)],
                means=np.mean(means,axis=0).tolist() if means else None)


def summarize(folder):
    seal = json.loads((folder/"lock.json").read_bytes())
    require(sha(folder/"pre.json")==seal["pre_run_bundle_sha256"]
            and sha(folder/"raw.npz")==seal["raw"],"Changed inputs")
    rows = {}
    with np.load(folder/"raw.npz") as z:
        for name,ids,margin,lens in zip(VIEWS,z["bags"],z["margins"],z["lengths"]):
            rows[name] = dict(matched=equal_length(z["cases"],lens,margin),**limits(ids),**detail(z["cases"][:,0],z["cases"][:,2],margin))
    return dict(tier=TIER,post_hoc=True,seal=sha(folder/"lock.json"),views=rows)


def run(dest):
    start = time.perf_counter()
    stamp = clean()
    _,data = inputs(OUT/"inputs")
    dest.mkdir()
    write(dest/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,code=sha(Path(__file__)),
        source=sha(OUT/"inputs/lock.json"),design=sha(HERE/"POSITION.md")))
    labels = equivalence(data)
    cases = grid()
    anchor,near,far = cases[:,3:].T-START
    require(np.all((near//100==anchor//100)|(far//100==anchor//100)),"Overlapping boundaries")
    book = next(codebooks(data))
    margins = []
    for ids,x in zip(labels,count_matrices(data)):
        z = unit(x@book)
        np.testing.assert_allclose(z[ids],z,atol=1e-12,rtol=0)
        g = z@z.T
        margins.append(g[anchor,near]-g[anchor,far])
    require(np.isfinite(margins).all(),"Nonfinite score")
    np.savez_compressed(dest/"raw.npz",bags=labels,cases=cases,lengths=data["lengths"],margins=np.stack(margins))
    write(dest/"lock.json",dict(pre_run_bundle_sha256=sha(dest/"pre.json"),raw=sha(dest/"raw.npz")))
    write(dest/"report.json",summarize(dest))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
        seconds=time.perf_counter()-start,digest=sha(dest/"report.json"))))


if __name__=="__main__":
    if len(sys.argv)>1:
        run(Path(sys.argv[1]))
    else:
        path = OUT/"position/report.json"
        require(summarize(path.parent)==json.loads(path.read_bytes()),"Summary changed")
        print(sha(path))

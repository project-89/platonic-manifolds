"""I5P. Freeze a text contrast as a score direction before seeing the query labels."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_hydration import measure as fit
from experiments.molecular_2d_hydration_continuous import measure as distance
from .panel import HERE, NREF, TIER, clean, digest, f, panel, save

SEED = 891751
REF = "0065be22483ab5395dd255ebf22bbd10ee799adf057699716c076a71ab124b99"
LANG = "fd685284c747ba73b2b1eef2cb868e3fb8517332ee1a07545f65a5b461a467bc"
SAMPLES = ("strict","coarse","broad","source")
PHYSICAL = ("live","fixed","fp","descriptors")
GEOM = (*PHYSICAL,"mass","logp")
BOOKS = ("atlas","ordinal","counts",*(f"gaussian{i}" for i in range(8)),
         *(f"permute{i}" for i in range(8)))
ARMS = (*BOOKS,"fixed","fp","descriptors","mass","logp")


def inputs():
    root = HERE/"inputs"
    pre = json.loads((root/"pre.json").read_bytes())
    meta = json.loads((root/"features.json").read_bytes())
    ref = fit.HERE/"features.npz"
    lang = HERE.with_name("molecular_2d_hydration_language")/"language.npz"
    if (digest(root/"features.npz")!=meta["features"] or pre["panel"]!=digest(HERE/"panel/lock.json")
            or digest(root/"pre.json")!=meta["pre_run_bundle_sha256"] or digest(ref)!=REF
            or digest(lang)!=LANG):
        raise ValueError("Input pin")
    with np.load(root/"features.npz") as q, np.load(ref) as z:
        data = {k:np.vstack([z[k][:NREF],q[k]]).astype(float) for k in PHYSICAL}
    with np.load(lang) as z:
        words = {k:z[k].reshape(8,5,-1) for k in BOOKS if k!="ordinal"}
    words["ordinal"] = np.tile(np.arange(5,dtype=float),(8,1))[:,:,None]
    refs = f.i5g()["rows"][:NREF]
    bands = np.array([r["band"] for r in refs]).reshape(-1,2)
    return data,words,bands


def directions(chart,phrases,bands,swaps):
    """Read the 16 route scores via their pullbacks. No query enters the fits."""
    x = fit.normalized(chart[::2]-chart[1::2])
    targets = fit.normalized(phrases[4:,3]-phrases[4:,0])
    result = []
    for book in phrases[:4]:
        y = fit.contrast(book,bands)
        _,s,vt = svd(y,full_matrices=False,lapack_driver="gesvd")
        basis = vt[s>s[0]*1e-10].T
        if basis.shape[1]!=(1 if book.shape[1]==1 else 4):
            raise ValueError("Reference rank")
        cross = x.T@(swaps[:,:,None]*(y@basis))
        u,s,vh = np.linalg.svd(cross,full_matrices=False)
        if np.any(s[:,-1]<=s[:,0]*1e-10):
            raise ValueError("Ambiguous reference map")
        result.append((u@vh)@(basis.T@targets.T))
    routes = np.concatenate(result,axis=2)
    return routes.mean(2),routes[0]


def predict(data,words,bands):
    charts = {k:fit.chart(data[k],14 if k=="descriptors" else 32,
                          k=="descriptors",n=NREF) for k in PHYSICAL}
    swaps = fit.signs()
    out = dict(swaps=swaps,bands=bands)
    scores = []
    for arm in ARMS:
        if arm in ("mass","logp"):
            scores.append(data["descriptors"][NREF:,int(arm=="logp")])
            continue
        source = "live" if arm in BOOKS else arm
        chart = charts[source]
        text = words[arm] if arm in BOOKS else words["atlas"]
        d,route = directions(chart[:NREF],text,bands,swaps if arm=="atlas" else swaps[:1])
        if arm in ("atlas","ordinal"):
            out[arm+"_direction"] = d[0]
        if arm=="atlas":
            out["reference_scores"] = d@chart[NREF:].T
            out["routes"] = chart[NREF:]@route
        scores.append(chart[NREF:]@d[0])
    out["scores"] = np.stack(scores)
    np.testing.assert_allclose(out["routes"].mean(1),scores[0],atol=1e-12,rtol=0)
    np.testing.assert_allclose(out["reference_scores"][0],scores[0],atol=1e-12,rtol=0)
    return out


def sample(rows,name):
    ix = np.array([i for i,r in enumerate(rows) if r["strict"] or name=="broad"])
    labels = [rows[i]["source"]+"/"+str(0 if name=="source" else
              rows[i]["coarse" if name=="coarse" else "band"]) for i in ix]
    names,cells = np.unique(labels,return_inverse=True)
    return ix,names,cells


def kernels(data,ix):
    raw = {k:data[k][NREF:][ix] for k in PHYSICAL}
    ref = data["descriptors"][:NREF]
    desc = raw["descriptors"]
    raw["descriptors"] = (desc-ref.mean(0))/np.maximum(ref.std(0),1e-12)
    return [raw[k]@raw[k].T for k in PHYSICAL]+[distance.scalar(desc[:,j]) for j in (0,1)]


def sign(x):
    return np.where(x>1e-10,1,np.where(x< -1e-10,-1,0)).astype(np.int8)


def evaluate(groups,orders,grams,values,bounds,scores,refs):
    target = distance.center(distance.scalar(values),groups)
    edges = np.stack([distance.center(g,groups) for g in grams])
    cka = np.stack([distance.reordered(e,groups,orders)@target for e in edges])
    starts = np.cumsum([0]+[len(g)*(len(g)-1)//2 for g in groups][:-1])
    terms = np.add.reduceat(edges*target,starts,axis=1)
    credit,calibration,gap,agree,counts = [],[],[],[],[]
    for g in groups:
        a,b = g[np.array(np.triu_indices(len(g),1))]
        truth = sign(values[a]-values[b])
        use = truth!=0
        a,b,truth = a[use],b[use],truth[use]
        if not len(a):
            raise ValueError("Constant cell")
        strong = np.maximum(bounds[a,0]-bounds[b,1],bounds[b,0]-bounds[a,1])>=.5
        counts.append([len(a),strong.sum()])
        # Pair-level signs avoid assigning a separate shuffle to each dependent edge.
        local = np.searchsorted(g,orders[:,g])
        left,right = np.searchsorted(g,a),np.searchsorted(g,b)
        pair = sign(scores[:,g,None]-scores[:,None,g])
        observed = pair[:,left,right]
        agree.append(np.mean(observed[0]==observed[1]))
        credit.append(np.stack([(m[local[:,left],local[:,right]]*truth).mean(1) for m in pair]))
        gap.append((observed[:,strong]*truth[strong]).sum(1))
        calibration.append((sign(refs[:,a]-refs[:,b])*truth).mean(1))
    return dict(cka=cka,terms=terms,credit=.5+.5*np.stack(credit),
                ref_credit=.5+.5*np.stack(calibration),gap_net=np.stack(gap),
                agreement=np.array(agree),counts=np.array(counts))


def measure(dest):
    stamp = clean()
    data,words,bands = inputs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
        inputs=digest(HERE/"inputs/features.json"),panel=digest(HERE/"panel/lock.json"),
        reference=REF,language=LANG,seed=SEED,samples=SAMPLES,arms=ARMS,geometry=GEOM))
    out = predict(data,words,bands)
    np.savez_compressed(dest/"predictions.npz",**out)
    rows = panel()
    d = data["descriptors"][NREF:]
    np.testing.assert_allclose(d[:,:2],[[r["mass"],r["logp"]] for r in rows],rtol=1e-6,atol=1e-6)
    rng = np.random.default_rng(SEED)
    for name in SAMPLES:
        ix,names,cells = sample(rows,name)
        orders = distance.permute(cells,rng)
        values = np.array([rows[i]["dg"] for i in ix])
        bounds = np.array([[rows[i]["low"],rows[i]["high"]] for i in ix])
        result = evaluate(distance.blocks(cells),orders,kernels(data,ix),values,bounds,
                          out["scores"][:,ix],out["reference_scores"][:,ix])
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError("Nonfinite score")
        np.savez_compressed(dest/(name+".npz"),indices=ix,names=names,cells=cells,orders=orders,
                            values=values,bounds=bounds,**result)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
        files={p.name:digest(p) for p in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

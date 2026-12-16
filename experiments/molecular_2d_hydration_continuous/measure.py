"""I5O. Compare molecular, scalar and independently encoded text distances before alignment."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

from .prepare import (ARMS, AXES, FORMATS, HERE, PIN, TIER, check_prior, clean,
                      digest, pool, prior, save, texts)

SEED = 891750
N = 1000
GROUPS = ("direct","unused","indirect")
NUMERIC = ("live","fixed","descriptors","mass","mass_adjusted","spacing","both_adjusted")
LINKS = ("language_value","molecule_language")


def inputs():
    check_prior()
    path = HERE/"inputs"
    meta = json.loads((path/"pre.json").read_bytes())
    lock = json.loads((path/"lock.json").read_bytes())
    table = json.loads((path/"texts.json").read_bytes())
    if (meta["prior"]!=PIN or digest(path/"texts.json")!=meta["texts"] or table!=texts()
            or lock["inputs"]!=digest(path/"inputs.npz")
            or lock["pre_run_bundle_sha256"]!=digest(path/"pre.json")):
        raise ValueError("Input lock")
    rows = table["rows"]
    ix = [r["index"] for r in rows]
    with np.load(prior.HERE/"features.npz") as z:
        data = {k:z[k][ix].astype(float) for k in ("live","fixed","descriptors")}
    return rows,data


def permute(cells,rng):
    """Every nonidentity draw shuffles molecule indices only within the same joint cell."""
    orders = np.tile(np.arange(len(cells)),(N,1))
    for c in np.unique(cells):
        ix = np.flatnonzero(cells==c)
        orders[1:,ix] = rng.permuted(orders[1:,ix],axis=1)
    return orders


def blocks(cells):
    return [ix for k in np.unique(cells) if len(ix:=np.flatnonzero(cells==k))>=4]


def center(gram,groups):
    """Hollow U-centering within each group. Use one triangle of the symmetric result."""
    pieces = []
    for ix in groups:
        g = gram[np.ix_(ix,ix)].astype(float)
        np.fill_diagonal(g,0)
        v = g.sum(1)/(len(ix)-2)
        g -= v[:,None]+v[None,:]-v.sum()/(len(ix)-1)
        pieces.append(g[np.triu_indices(len(ix),1)])
    edges = np.concatenate(pieces)
    length = np.linalg.norm(edges)
    return edges/length if length>1e-10 else np.zeros_like(edges)


def remove(edges,groups,*basis):
    """Remove specified edge directions independently per cell. No rescaling afterward."""
    out = edges.copy()
    start = 0
    for ix in groups:
        stop = start+len(ix)*(len(ix)-1)//2
        _,s,vt = np.linalg.svd(np.stack([k[start:stop] for k in basis]),full_matrices=False)
        b = vt[s>1e-10]
        out[start:stop] -= (out[start:stop]@b.T)@b
        start = stop
    return out


def reordered(edges,groups,orders):
    a,b = np.hstack([ix[np.array(np.triu_indices(len(ix),1))] for ix in groups])
    gram = np.zeros((orders.shape[1],)*2)
    gram[a,b] = gram[b,a] = edges
    return gram[orders[:,a],orders[:,b]]


def scalar(values):
    # Centering before the outer product only improves conditioning. Never unitize each row.
    x = values-values.mean()
    return np.outer(x,x)


def triplets(values,gram,groups):
    """Which of two neighbors has the closer measured value? Average per anchor first."""
    scores = np.full(len(values),np.nan)
    for ix in groups:
        for i in ix:
            others = ix[ix!=i]
            a,b = others[np.array(np.triu_indices(len(others),1))]
            truth = abs(values[i]-values[b])-abs(values[i]-values[a])
            use = abs(truth)>1e-10
            # Compare squared distances even when input vectors have unequal norms.
            guess = gram[b,b]-gram[a,a]+2*(gram[i,a]-gram[i,b])
            if use.any():
                margin = np.sign(truth[use])*guess[use]
                scores[i] = np.mean(.5+.5*(margin>1e-10)-.5*(margin< -1e-10))
    return scores[np.isfinite(scores)]


def language(indices,axis,archive):
    take = ((2*indices+axis)*4)[:,None]+np.arange(4)
    counts = csr_matrix(archive["counts"][take.ravel()])
    for key in ARMS:
        vectors = counts.toarray() if key=="counts" else pool(counts,archive[key])
        v = vectors.reshape(len(indices),4,-1).transpose(1,0,2)
        yield v@v.transpose(0,2,1)


def evaluate(x,fixed,desc,values,cells,level,orders,grams):
    groups = blocks(cells)
    all_rows = [np.arange(len(values))]
    live = x@x.T
    mass = desc[:,0]
    ds = (desc-desc.mean(0))/np.maximum(desc.std(0),1e-12)
    gram = scalar(values)
    X,Y = center(live,groups),center(gram,groups)
    mass_kernel = center(scalar(mass),groups)
    Xr = remove(X,groups,mass_kernel,center(scalar(mass**2),groups),
                center(scalar(mass**3),groups),center(scalar(desc[:,9]),groups))
    ranks = np.zeros(len(values))
    for ix in groups:
        ranks[ix] = rankdata(values[ix])
    Yr = remove(Y,groups,center(scalar(ranks),groups))
    xdraw = reordered(X,groups,orders)
    xr = reordered(Xr,groups,orders)
    yd = reordered(Y,groups,orders)
    yr = reordered(Yr,groups,orders)
    controls = [center(fixed@fixed.T,groups),center(ds@ds.T,groups),mass_kernel]
    numeric = np.stack([xdraw@Y,*(reordered(v,groups,orders)@Y for v in controls),
                        xr@Y,xdraw@Yr,xr@Yr])
    # Hold the text fixed. Shuffle only the other endpoint of each link.
    target = np.stack([[center(g,groups) for g in family] for family in grams])
    raw = np.stack([target@draw.T for draw in (yd,xdraw)])
    unique = np.stack([remove(v,groups,c) for v,c in zip(target[0],target[1])])
    adjusted = np.stack([unique@yr.T,unique@xr.T])
    # Descriptive unrestricted scores and an exact same-band check.
    X0,Y0,B0 = [center(g,all_rows) for g in (live,gram,scalar(level))]
    full = np.stack([[center(g,all_rows) for g in family] for family in grams[:2]])
    if np.any(center(scalar(level),groups)):
        raise ValueError("Band variation within joint cell")
    unrestricted = np.r_[X0@Y0,X0@B0,full[0]@Y0,full[0]@X0,full[1]@Y0,full[1]@X0]
    # Preserve per-cell terms to disclose leverage of the larger strata.
    lengths = [len(ix)*(len(ix)-1)//2 for ix in groups]
    products = np.stack([X*Y,Y*target[0].mean(0),X*target[0].mean(0)])
    per_cell = np.add.reduceat(products,np.cumsum([0]+lengths[:-1]),axis=1)
    choice = np.stack([triplets(values,g,groups) for g in
        (live,scalar(level),scalar(mass),*grams[0],*grams[1])])
    return dict(numeric=numeric,raw=raw,adjusted=adjusted,unrestricted=unrestricted,
                per_cell=per_cell,choice=choice,scalar_edges=Y,molecule_edges=X,
                rank_residual=Yr,size_residual=Xr,phrase_edges=target,token_residual=unique)


def measure(dest):
    stamp = clean()
    rows,data = inputs()
    rng = np.random.default_rng(SEED)
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
         prior=PIN,language=digest(HERE/"inputs/lock.json"),seed=SEED,arms=ARMS,links=LINKS,
         formats=FORMATS,numeric=NUMERIC))
    with np.load(HERE/"inputs/inputs.npz") as archive:
        for group in GROUPS:
            ix = np.array([i for i,r in enumerate(rows) if r["group"]==group])
            bands = np.array([rows[i]["bands"] for i in ix])
            cells = bands@[3,1]
            orders = permute(cells,rng)
            np.savez_compressed(dest/(group+".npz"),indices=ix,cells=cells,orders=orders)
            for axis,key in enumerate(AXES):
                values = np.array([rows[i][key]["value"] for i in ix])
                grams = list(language(ix,axis,archive))
                result = evaluate(data["live"][ix],data["fixed"][ix],data["descriptors"][ix],
                                  values,cells,bands[:,1-axis],orders,grams)
                if not all(np.isfinite(a).all() for a in result.values()):
                    raise ValueError("Nonfinite result")
                np.savez_compressed(dest/(group+"_"+key+".npz"),values=values,**result)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={p.name:digest(p) for p in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

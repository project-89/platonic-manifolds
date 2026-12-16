"""I5L. Unfitted conditional kernels and one joint map per wording, across both tasks."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_hydration.measure import chart, normalized, contrast
from .panel import HERE, TASKS, TIER, clean, digest, save, panel, possible
from .language import texts

SOURCES = ("live","fixed","descriptors","fp")
RANDOM = {key:[key+str(i) for i in range(8)] for key in ("gaussian","permute")}
ARMS = ["atlas","qwen","ordinal","factor","joint","hyd_only","mp_only","scalar","counts",
        *RANDOM["gaussian"],*RANDOM["permute"]]
SEED = 891747


def inputs():
    body = panel()
    def meta(name):
        return json.loads((HERE/(name+".json")).read_bytes())
    def pin(name):
        return digest(HERE/name)
    if (meta("texts")!=texts() or meta("pre")["panel"]!=pin("panel/lock.json")
            or meta("language_pre")["panel"]!=pin("texts.json") or meta("qwen")["panel"]!=pin("texts.json")
            or meta("language")["pre_run_bundle_sha256"]!=pin("language_pre.json")
            or meta("features")["pre_run_bundle_sha256"]!=pin("pre.json")
            or meta("features")["features"]!=pin("features.npz")
            or meta("language")["output"]!=pin("language.npz") or meta("qwen")["output_sha256"]!=pin("qwen.npz")):
        raise ValueError("Input seal")
    with np.load(HERE/"features.npz") as z:
        data = {key:z[key].astype(float) for key in SOURCES}
    with np.load(HERE/"language.npz") as z, np.load(HERE/"qwen.npz") as v:
        words = {k:z[k].reshape(6,9,-1) for k in ARMS if k in z}
        words["qwen"] = v["states"].astype(float).reshape(6,9,-1)
        for lengths in (v["lengths"],z["lengths"]):
            if np.any(np.ptp(lengths.reshape(6,9),axis=1)):
                raise ValueError("Phrasing length")
    ids = np.arange(9)
    h,b = ids//3,ids%3
    codes = dict(ordinal=np.c_[h,b],factor=np.c_[np.eye(3)[h],np.eye(3)[b]],joint=np.eye(9),
                 hyd_only=h[:,None],mp_only=b[:,None],scalar=ids[:,None])
    for k,y in codes.items():
        words[k] = np.tile(y.astype(float),(6,1,1))
    if not all(np.isfinite(v).all() for v in [*data.values(),*words.values()]):
        raise ValueError("Inputs")
    return body,data,words


def molecular(data,pairs,n):
    x = {}
    indices = pairs.ravel()
    d = data["descriptors"]
    train = d[indices[:2*n]]
    sd = train.std(0)
    data["descriptors"] = np.divide(d-train.mean(0),sd,out=np.zeros_like(d),where=sd>1e-12)
    for key in SOURCES:
        a = data[key][indices]
        coords = normalized(a) if key=="descriptors" else chart(a,32,n=2*n)
        x[key] = normalized(coords[::2]-coords[1::2])
        if np.any(np.linalg.norm(x[key],axis=1)<.99):
            raise ValueError("Zero pair direction")
    return x


def transfer(charts,words,cells,swaps):
    """Each family has one training span for both tasks. Polar factor is zero off support."""
    n = swaps.shape[1]
    dirs = [contrast(y,cells) for y in words]
    margins,actual,ranks = [],[],[]
    for v in dirs[:3]:
        _,s,vt = svd(v[:n],full_matrices=False,lapack_driver="gesvd")
        basis = vt[s>s[0]*1e-10].T
        coords = v[:n]@basis
        np.testing.assert_allclose(coords@basis.T,v[:n],rtol=0,atol=1e-9)
        targets = np.stack([y[n:]@basis for y in dirs[3:]])
        cross = charts[:,:n].transpose(0,2,1)[:,None] @ (swaps[:,:,None]*coords)
        u,s,vh = np.linalg.svd(cross,full_matrices=False)
        use = s>np.maximum(s[...,:1]*1e-10,1e-12)
        ranks.append(use.sum(-1))
        pred = charts[:,None,n:] @ ((u*use[...,None,:])@vh)
        raw = np.einsum("sdpr,tpr->stdp",pred,targets)
        margins.append(raw.mean(1))
        actual.append(raw[:,:,0])
    return dict(margins=np.mean(margins,axis=0),routes=np.stack(actual,axis=1),ranks=np.stack(ranks))


def blocks(values,held):
    """Compare only molecules sharing the fixed band, U-centering inside each block."""
    out = np.zeros((len(held),len(held)))
    for k in np.unique(held):
        ix = np.flatnonzero(held==k)
        n = len(ix)
        if n<4:
            continue
        gram = values[ix]@values[ix].T
        np.fill_diagonal(gram,0)
        offset = gram.sum(1)/(n-2)
        gram -= offset[:,None]+offset[None,:]-offset.sum()/(n-1)
        np.fill_diagonal(gram,0)
        out[np.ix_(ix,ix)] = gram
    norm = np.linalg.norm(out)
    return out/norm if norm>1e-10 else np.zeros_like(out)


def geometry(data,words,bands,ix,held_axis,rng):
    rows = ix.ravel()
    held = bands[rows,held_axis]
    ids = bands[rows]@[3,1]
    if np.any(held[::2]!=held[1::2]):
        raise ValueError("Varying conditioning label")
    flips = np.vstack([np.zeros(len(ix),int),rng.integers(0,2,(999,len(ix)))])
    order = np.arange(len(rows))^np.repeat(flips,2,axis=1)
    target = np.stack([blocks(y[ids],held) for k in ARMS for y in words[k][3:]]).reshape(len(ARMS)*3,-1)
    # Remove equality and linear order independently in each held band.
    support = []
    for k in np.unique(held):
        mask = (held==k)[:,None] & (held==k)[None,:]
        for code in ("factor","ordinal"):
            support.append((mask*blocks(words[code][0,ids],held)).ravel())
    _,s,vt = np.linalg.svd(np.stack(support),full_matrices=False)
    q = vt[s>1e-10].T
    beyond = target-(target@q)@q.T
    values = []
    for key in SOURCES:
        x = blocks(data[key][rows],held)
        draw = x[order[:,:,None],order[:,None,:]].reshape(len(order),-1)
        values.append(np.stack([draw@t.T for t in (target,beyond)]).reshape(2,len(order),len(ARMS),3))
    return dict(cka=np.stack(values),flips=flips,ids=ids,held=held,
                residual_norm=np.linalg.norm(beyond,axis=1).reshape(len(ARMS),3))


def reversals(body):
    rows = body["rows"]
    return [[i,j] for i,j in combinations(range(body["nref"],len(rows)),2)
            if possible(rows[i],rows[j],"melting")
            and (rows[i]["mp"]-rows[j]["mp"])*(rows[i]["mass"]-rows[j]["mass"])<0]


def measure(dest):
    stamp = clean()
    body,data,words = inputs()
    groups = body["pairs"]
    n = len(groups["fit"])
    pairs = np.asarray(groups["fit"]+groups["melting"]+groups["hydration"]+reversals(body))
    bands = np.array([r["bands"] for r in body["rows"]])
    cells = bands[pairs]@[3,1]
    rng = np.random.default_rng(SEED)
    swaps = np.vstack([np.ones(n),rng.choice([-1.,1.],(999,n))])
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
        inputs={f:digest(HERE/f) for f in ("panel/lock.json","features.json","language.json","qwen.json")}))
    charts = molecular(data,pairs,n)
    # Pad the descriptor chart with zeros so all four views use identical batched algebra.
    x = np.stack([np.pad(v,((0,0),(0,32-v.shape[1]))) for v in charts.values()])
    np.savez_compressed(dest/"setup.npz",sources=SOURCES,arms=ARMS,charts=x,pairs=pairs,swaps=swaps,
                        cells=cells,bands=bands)
    for name in ARMS:
        result = transfer(x,words[name],cells,swaps)
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError(name)
        np.savez_compressed(dest/(name+".npz"),**result)
    for axis,k in enumerate(TASKS):
        result = geometry(data,words,bands,np.array(groups[k]),axis,rng)
        np.savez_compressed(dest/(k+"_geometry.npz"),**result)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
        files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

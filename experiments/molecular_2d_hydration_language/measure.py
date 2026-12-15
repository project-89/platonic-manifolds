"""I5K. Frozen descriptor predictions into new phrasings and unfitted neighborhood agreement."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_hydration_residual import measure as j, report as jr
from .prepare import HERE, TIER, digest, save, clean, texts

i, N = j.i, j.N
TRAIN, TEST = "ABCD","EFGH"
ROUTES = [a+b for a in TRAIN for b in TEST]
FAMILIES = {f:[f+str(n) for n in range(8)] for f in ("gaussian","permute")}
ARMS = ["qwen","atlas","ordinal","shared","distinct","counts",*FAMILIES["gaussian"],*FAMILIES["permute"]]
PANELS = ("fresh","previous")
SEED = 891746


def inputs():
    groups,previous,data,langs,bands = j.inputs()
    meta = json.loads((HERE/"language.json").read_bytes())
    pre = json.loads((HERE/"pre.json").read_bytes())
    q = json.loads((HERE/"qwen.json").read_bytes())
    pin = digest(HERE/"texts.json")
    if (meta["output"]!=digest(HERE/"language.npz") or pre["panel"]!=pin or
            meta["pre_run_bundle_sha256"]!=digest(HERE/"pre.json") or
            q["panel"]!=pin or q["output_sha256"]!=digest(HERE/"qwen.npz") or
            json.loads((HERE/"texts.json").read_bytes())!=texts()):
        raise ValueError("Phrase seals")
    with np.load(HERE/"language.npz") as z, np.load(HERE/"qwen.npz") as v:
        words = {k:z[k].reshape(8,5,-1) for k in ARMS if k in z}
        words["qwen"] = np.concatenate((i.wording(langs,"qwen"),v["states"].astype(float).reshape(4,5,-1)))
        for lens in (z["lengths"],v["lengths"]):
            if np.any(np.ptp(lens.reshape(-1,5)[:,:4],axis=1)):
                raise ValueError("Phrasing length")
    words["ordinal"] = np.tile(np.arange(5,dtype=float),(8,1))[:,:,None]
    words["shared"] = np.repeat(np.eye(5)[None],8,axis=0)
    words["distinct"] = np.eye(40).reshape(8,5,40)
    scores = j.HERE/"scores"
    if digest(scores/"charts.npz")!=json.loads((scores/"lock.json").read_bytes())["files"]["charts.npz"]:
        raise ValueError("Frozen chart")
    with np.load(scores/"charts.npz") as z:
        x = z["descriptor"]
    np.testing.assert_allclose(x,j.pairs(data["descriptors"],14,True),rtol=0,atol=1e-12)
    if bands[N:].max()>=4 or len(x)!=len(bands):
        raise ValueError("Test band or chart mismatch")
    return groups,previous,data,bands,x,words


def transfer(x,y,bands,swaps,rank):
    """Only A–D fit the map. No fitted projection between wording families."""
    n = swaps.shape[1]
    dirs = [i.old.contrast(phrases,bands) for phrases in y]
    new,permuted,old = [],[],[]
    grid = np.array([[a,b] for a in range(5) for b in range(5)])
    a,b = i.PERMS[:,bands[n:,0]],i.PERMS[:,bands[n:,1]]
    for code,v in enumerate(dirs[:4]):
        _,s,vt = svd(v[:n],full_matrices=False,lapack_driver="gesvd")
        if (s>s[0]*1e-10).sum()!=rank:
            raise ValueError("Training rank")
        basis = vt[:rank].T
        coords = v[:n]@basis
        np.testing.assert_allclose(coords@basis.T,v[:n],atol=1e-10,rtol=0)
        u,s,vh = np.linalg.svd(x[:n].T@(swaps[:,:,None]*coords),full_matrices=False)
        if np.any(s[:,-1]<=s[:,0]*1e-10):
            raise ValueError("Singular fit")
        pred = x[n:]@(u@vh)
        for t in range(4):
            if t!=code:
                old.append(np.einsum("pr,pr->p",pred[0],dirs[t][n:]@basis))
        for t in range(4,8):
            new.append(np.einsum("dpr,pr->dp",pred,dirs[t][n:]@basis))
            offsets = (i.old.contrast(y[t],grid)@basis).reshape(5,5,rank)
            permuted.append(np.einsum("pr,kpr->kp",pred[0],offsets[a,b]))
    raw = np.stack(new)
    margins = raw.mean(0)
    perm = np.mean(permuted,axis=0)
    np.testing.assert_allclose(perm[0],margins[0],atol=1e-11,rtol=0)
    np.testing.assert_allclose(perm.mean(0),0,atol=1e-11,rtol=0)
    np.testing.assert_allclose(jr.credit(perm).mean(0),.5,atol=1e-12,rtol=0)
    return dict(margins=margins,actual=raw[:,0],swapped=raw[:,1:].mean(1),
                permutations=perm,prior=np.stack(old))


def hollow(x):
    """Unit hollow U-centered linear kernel. No labels enter the molecular kernel."""
    g = x@x.T
    n = len(g)
    np.fill_diagonal(g,0)
    t = g.sum(1)/(n-2)
    g -= t[:,None]+t[None,:]-t.sum()/(n-1)
    np.fill_diagonal(g,0)
    return g/np.linalg.norm(g)


def neighborhoods(data,bands,words,ix):
    """Compare 2D and held-out wording geometry without fitting a cross-modal map."""
    rows = (j.M+2*ix[:,None]+np.arange(2)).ravel()
    labs = bands[N:][ix].ravel()
    d = data["descriptors"]
    standard = (d[rows]-d[:j.M].mean(0))/d[:j.M].std(0)
    sources = [data["live"][rows],data["fixed"][rows],standard]
    # Each permutation only swaps whole molecules within a matched pair.
    rng = np.random.default_rng(SEED)
    flips = np.vstack([np.zeros(len(ix),int),rng.integers(0,2,size=(999,len(ix)))])
    order = np.arange(len(rows))[None,:]^np.repeat(flips,2,axis=1)
    ids = np.eye(5)[labs]
    targets = np.stack([hollow(t[labs]) for name in ARMS for t in words[name][4:]])
    # Same-label kernel supplies a diagnostic of category equality alone.
    same = hollow(ids)
    values = []
    for src in sources:
        g = hollow(src)
        shuffled = g[order[:,:,None],order[:,None,:]]
        cka = shuffled.reshape(len(order),-1)@targets.reshape(len(targets),-1).T
        values.append(cka.reshape(len(order),len(ARMS),4))
    return dict(cka=np.stack(values),flips=flips,indices=ix,
                equality=np.einsum("aij,ij->a",targets,same).reshape(len(ARMS),4))


def measure(dest):
    stamp = clean()
    g,v,data,bands,x,words = inputs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
        inputs={f:digest(HERE/f) for f in ("language.json","qwen.json","texts.json")},
        history=digest(j.HERE/"scores/lock.json"),sources=["live","fixed","standardized_descriptors"]))
    swaps = i.old.signs()
    np.savez_compressed(dest/"setup.npz",bands=bands,swaps=swaps,arms=ARMS,routes=ROUTES,
                        permutations=i.PERMS,chart=x)
    for name in ARMS:
        result = transfer(x,words[name],bands,swaps,1 if name=="ordinal" else 4)
        if name in ("atlas","qwen"):
            with np.load(j.HERE/"scores"/(name+"_descriptor.npz")) as prior:
                np.testing.assert_allclose(result["prior"],prior["actual"],rtol=0,atol=1e-11)
        np.savez_compressed(dest/(name+".npz"),**result)
    for key,ix,_ in jr.samples(g,v):
        if key in PANELS:
            np.savez_compressed(dest/(key+"_geometry.npz"),**neighborhoods(data,bands,words,ix))
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

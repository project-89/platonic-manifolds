"""I5M. Locked I5L maps on fresh matched molecules, with balanced test permutations."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_multi import measure as old
from .language import sentences
from .panel import (GROUPS, TASKS, VARIABLE, HERE, TIER, clean, digest, save,
                    direction, panel, sensitivity)

SEED = 891748
RANDOM = old.RANDOM
ARMS = ["atlas","other","legacy","qwen","ordinal","scalar","factor","joint","counts",
        *RANDOM["gaussian"],*RANDOM["permute"]]
EXTRA = {f"{name}_{arm}":(name,arm) for name in ("fixed","descriptors","fp","mass")
         for arm in ("atlas","ordinal")}


def inputs():
    body = panel()
    prior,original,words = old.inputs()
    def meta(name):
        return json.loads((HERE/(name+".json")).read_bytes())
    if (body["previous"]!=digest(old.HERE/"panel/lock.json") or meta("texts")!=sentences()
            or meta("language_pre")["texts"]!=digest(HERE/"texts.json")
            or meta("language")["output"]!=digest(HERE/"language.npz")
            or meta("language")["pre_run_bundle_sha256"]!=digest(HERE/"language_pre.json")
            or meta("pre")["panel"]!=digest(HERE/"panel/lock.json")
            or meta("features")["features"]!=digest(HERE/"features.npz")
            or meta("features")["pre_run_bundle_sha256"]!=digest(HERE/"pre.json")):
        raise ValueError("Input pins")
    words["legacy"] = words["atlas"]
    with np.load(HERE/"language.npz") as z:
        for k in ("atlas","counts",*RANDOM["gaussian"],*RANDOM["permute"]):
            words[k] = z[k][:6]
        words["other"] = z["atlas"][[0,1,2,6,7,8]]
    references = np.array(prior["pairs"]["fit"]).ravel()
    with np.load(HERE/"features.npz") as z:
        data = {k:np.concatenate([original[k][references],z[k].astype(float)]) for k in old.SOURCES}
    if not all(np.isfinite(v).all() for v in [*data.values(),*words.values()]):
        raise ValueError("Nonfinite inputs")
    rows = [prior["rows"][i] for i in references]+body["rows"]
    if len({r["ik14"] for r in rows})!=len(rows):
        raise ValueError("Overlap")
    return body,rows,len(references),data,words


def panel_indices(body):
    extra = sensitivity(body)
    for group in (*GROUPS,*extra):
        for task in TASKS:
            ix = (extra if group in extra else body["pairs"])[group][task]
            if ix:
                yield group,task,np.array(ix,dtype=int)


def mass_chart(masses,pairs,n):
    """A nonlinear baseline. Center each power of standardized mass on references only."""
    m = masses[pairs[:n].ravel()]
    x = (masses-m.mean())/m.std()
    powers = np.column_stack([x,x**2,x**3])
    train = powers[pairs[:n].ravel()]
    z = (powers-train.mean(0))/train.std(0)
    return old.contrast(z,pairs)


def flips_for(held,order,rng):
    """Reallocate signs inside held bands, retaining exactly half of each mass order."""
    flips = np.zeros((1000,len(order)),dtype=np.int8)
    for k in np.unique(held):
        where = np.flatnonzero(held==k)
        old_sign = order[where]
        if old_sign.sum()!=0 or np.any(abs(old_sign)!=1):
            raise ValueError("Unbalanced signs")
        new = rng.permuted(np.tile(old_sign,(999,1)),axis=1)
        flips[1:,where] = new!=old_sign
    return flips


def geometry(x,words,bands,ix,axis,sign,rng):
    rows = ix.ravel()
    held = bands[rows,axis]
    ids = bands[rows]@[3,1]
    if np.any(held[::2]!=held[1::2]):
        raise ValueError("Held band")
    flips = flips_for(held[::2],sign,rng)
    order = np.arange(len(rows))^np.repeat(flips,2,axis=1)
    targets = np.stack([old.blocks(v[ids],held).ravel() for k in ARMS for v in words[k][3:]])
    basis = []
    for k in np.unique(held):
        mask = (held==k)[:,None] & (held==k)[None,:]
        for code in ("factor","ordinal"):
            basis.append((mask*old.blocks(words[code][0,ids],held)).ravel())
    _,s,vt = np.linalg.svd(np.stack(basis),full_matrices=False)
    q = vt[s>1e-10].T
    adjusted = targets-(targets@q)@q.T
    gram = old.blocks(x[rows],held)
    result = []
    for t in (targets,adjusted):
        chunks = []
        for indices in np.array_split(order,20):
            shuffled = gram[indices[:,:,None],indices[:,None,:]]
            chunks.append(shuffled.reshape(len(indices),-1)@t.T)
        result.append(np.concatenate(chunks).reshape(len(order),len(ARMS),3))
    return dict(cka=np.stack(result),flips=flips,held=held,ids=ids,
                residual_norm=np.linalg.norm(adjusted,axis=1).reshape(len(ARMS),3))


def measure(dest):
    stamp = clean()
    body,rows,count,data,words = inputs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
        inputs={p:digest(HERE/p) for p in ("panel/lock.json","language.json","features.json")},
        original=digest(old.HERE/"scores/lock.json")))
    panels = list(panel_indices(body))
    pairs = np.vstack([np.arange(count).reshape(-1,2),*(ix+count for _,_,ix in panels)])
    bands = np.array([r["bands"] for r in rows])
    cells = bands[pairs]@[3,1]
    rng = np.random.default_rng(SEED)
    with np.load(old.HERE/"scores/setup.npz") as z:
        swaps,prior = z["swaps"],z["charts"]
        np.testing.assert_array_equal(cells[:count//2],z["cells"][:count//2])
    mass = data["descriptors"][:,0].copy()
    heavy = data["descriptors"][:,9].copy()
    logp = data["descriptors"][:,1].copy()
    charts = old.molecular(data,pairs,count//2)
    for i,k in enumerate(old.SOURCES):
        width = charts[k].shape[1]
        np.testing.assert_allclose(charts[k][:count//2],prior[i,:count//2,:width],atol=1e-10,rtol=0)
    charts["mass"] = mass_chart(mass,pairs,count//2)
    signs,comparators = [],[]
    for group,task,local in panels:
        ix = local+count
        a,b = ix.T
        d = np.array([direction(rows[i],rows[j],task) for i,j in ix])
        y = np.sign([rows[i][VARIABLE[task]]-rows[j][VARIABLE[task]] for i,j in ix])
        signs.append(d)
        comparators.append(np.stack([y*np.sign(x[a]-x[b]) for x in (mass,heavy,logp)]))
        if group in ("direct","indirect"):
            result = geometry(data["live"],words,bands,ix,TASKS.index(task),d,rng)
            np.savez_compressed(dest/(group+"_"+task+".npz"),**result)
    np.savez_compressed(dest/"setup.npz",arms=ARMS,pairs=pairs,bands=bands,cells=cells,
        signs=np.concatenate(signs),size_orders=np.hstack(comparators),swaps=swaps,**charts)
    for name in [*ARMS,*EXTRA]:
        src,target = EXTRA.get(name,("live",name))
        result = old.transfer(charts[src][None],words[target],cells,swaps)
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError(name)
        np.savez_compressed(dest/(name+".npz"),margins=result["margins"][0],routes=result["routes"][0],
                            ranks=result["ranks"][:,0])
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
        files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))
    print(digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

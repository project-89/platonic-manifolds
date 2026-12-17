"""Paired L8 vocabulary control and L9 unseen wording. All queries scored separately."""
from pathlib import Path
from collections import Counter
import json
import platform
import sys

import numpy as np
import scipy

from experiments.molecular_2d_positions.score import (
    AXES, N_PERM, SEED, TOL, credit, physical_chart, rotate, rows, shuffled,
    table, text_chart, unit)
from .pack import GRID, NAMES, PRIMARY, tag
from .panel import CELLS, GROUPS, HERE, L8, TIER, clean, digest, save, seal, verify

RANDOM_SEEDS = tuple(range(891940,891948))
SITES = np.array([[0,1],[0,2],[1,2]])


def layout(panel):
    verify(panel)
    pairs = json.loads((panel/"pairs.json").read_bytes())
    refs = json.loads((L8/"panel/references.json").read_bytes())
    past = json.loads((L8/"panel/pairs.json").read_bytes())
    assert len(refs)==4095
    assert len({p["scaffold"] for p in pairs+refs+past})==len(pairs+refs+past)
    keys = [k for p in pairs+past for k in p["key"]]+[r["key"] for r in refs]
    assert len(set(keys))==len(keys)
    assert all(p["positions"]==list(map(int,p["group"].split("-"))) for p in pairs)
    cell = np.array([CELLS.index((p["group"],p["element"])) for p in pairs])
    assert len(pairs)%9==0 and np.all(np.bincount(cell,minlength=9)==len(pairs)//9)
    return refs, np.array([GROUPS.index(p["group"]) for p in pairs]), cell


def axes(y):
    # [wording, site, feature] -> [wording, possible site pair, feature].
    y = y.reshape(-1,3,y.shape[1])
    return y[:,SITES[:,0]]-y[:,SITES[:,1]]


def cosine(x):
    n = np.linalg.norm(x,axis=-1)
    valid = (n*n[-1]>0)&(n>1e-12)&(n[-1]>1e-12)
    return np.divide((x*x[-1]).sum(-1),n*n[-1],out=np.zeros_like(n),where=valid),valid


def margins(pred, projected, group):
    # Form all site differences for both molecules before selecting a contrast.
    scores = pred.astype(float)@projected.reshape(-1,projected.shape[-1]).T
    scores = scores.reshape(len(group),2,-1,3)
    picked = scores[np.arange(len(group)),:,:,group]
    return (2*picked*np.array([1,-1])[:,None]).transpose(2,0,1)


def permutation_trials(train, y, query, projected, group, element):
    rng = np.random.default_rng(SEED+1)
    result = np.empty((N_PERM,len(group)),np.uint8)
    for i in range(N_PERM):
        rot,_ = rotate(train,y[shuffled(rng,element)])
        v = margins(query@rot,projected[:len(PRIMARY)],group)
        result[i] = 2*credit(v).sum(axis=(0,2))
    return result


def run(y, physical, element, group, primary):
    train,query,fixed = physical
    ref,test = y[:len(train)],y[len(train):]
    a,b,n,r = text_chart(ref,test,AXES)
    assert r>=AXES and (n>1e-14).all()
    a = unit(a)
    projected = axes(b/n)
    real,_ = rotate(train,a)
    order = shuffled(np.random.default_rng(SEED),element)
    assert np.array_equal(element,element[order])
    sham,_ = rotate(train,a[order])
    raw = np.stack([margins(x,projected,group)
                   for x in (query@real,fixed@real,query@sham)])
    assert np.isfinite(raw).all()
    c1,v1 = cosine(axes(test))
    c2,v2 = cosine(projected)
    out = dict(margins=raw,cosine=np.stack([c1,c2]),valid=np.stack([v1,v2]))
    if primary:
        out["null_twice"] = permutation_trials(train,a,query,projected,group,element)
    return out


def main(panel,pack,out):
    stamp = clean()
    for src in (L8/"panel",pack):
        verify(src)
    protocol = digest(HERE/"PROTOCOL.md")
    assert all(json.loads((p/"lock.json").read_bytes())["protocol"]==protocol for p in (panel,pack))
    assert json.loads((pack/"lock.json").read_bytes())["prompts"]==digest(HERE/"prompts.json")
    assert json.loads((pack/"setup.json").read_bytes())["order"]==list(NAMES)
    refs,group,cell = layout(panel)
    element = np.array([r["element"] for r in refs])
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,panel=digest(panel/"manifest.json"),
          pack=digest(pack/"manifest.json"),l8=digest(L8/"panel/manifest.json"),protocol=protocol,
          grid=GRID,axes=AXES,seed=SEED,random=RANDOM_SEEDS,permutations=N_PERM,tolerance=TOL,
          views=["live","fixed","shuffle"],order=NAMES,primary=PRIMARY,
          python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    with np.load(panel/"physical.npz") as q, np.load(L8/"panel/physical.npz") as tr:
        assert q["live"].shape==(2*len(group),512) and q["j"].min()>=0 and q["j"].max()<100000
        physical = physical_chart(tr["live"][:len(refs)],q["live"],q["fixed"],AXES)
    with np.load(pack/"weights.npz") as data:
        x = data["x"]
    assert x.shape[0]==len(refs)+3*len(NAMES)
    np.savez_compressed(out/"layout.npz",group=group,cell=cell)

    def write(name,y,primary=False):
        data = run(rows(y),physical,element,group,primary)
        np.savez_compressed(out/(name+".npz"),**data)
        print(name,flush=True)

    write("counts",x)
    for cfg in GRID:
        key = tag(*cfg)
        with np.load(pack/(key+".npz")) as bank:
            write(key,x@table(bank["code"],4096),cfg[1]=="chemistry")
    for i,seed in enumerate(RANDOM_SEEDS):
        code = np.random.default_rng(seed).standard_normal((x.shape[1],4096))
        write("random_"+str(i),x@table(code,4096))
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
          n=len(group),references=len(refs),sites=GROUPS,cells=CELLS))
    seal(out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

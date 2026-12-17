"""One prespecified individual endpoint and descriptive paired diagnostics."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .score import (CELLS, GRID, GROUPS, NAMES, N_PERM, PRIMARY, RANDOM_SEEDS, TIER,
                    TOL, credit, digest, layout, save, seal, tag, verify)

SLICES = dict(unfamiliar=slice(0,8),a=slice(0,4),b=slice(4,8),
              example=slice(8,9),familiar=slice(9,10))


def bootstrap(cell):
    rng = np.random.default_rng(891901)
    return np.hstack([rng.choice(np.flatnonzero(cell==j).astype(np.int32),
            size=(9999,int((cell==j).sum())),replace=True) for j in range(len(CELLS))])


def estimate(x,ix):
    # x has one value per draw and scaffold pair. Never resample writers or draws.
    y = x.mean(0)
    return dict(mean=float(y.mean()),interval=np.quantile(y[ix].mean(1),[.025,.975]).tolist(),
                draws=x.mean(1).tolist())


def single(v):
    return credit(v).mean(axis=(1,3))


def assigned(v):
    return credit(v.sum(-1)).mean(1)


def summary(v):
    # v is draw × wording × pair × member, each margin oriented toward truth.
    a = credit(v)
    both = (v>TOL).all(-1)
    neither = (v< -TOL).all(-1)
    tie = (abs(v)<=TOL).any(-1)
    return dict(individual=float(a.mean()),lower=float(a[...,0].mean()),higher=float(a[...,1].mean()),
                assigned=float(assigned(v).mean()),both=float(both.mean()),neither=float(neither.mean()),
                same=float((~(tie|both|neither)).mean()),any_tie=float(tie.mean()))


def permutation_test(trials,v):
    # The stored integer is twice the sum over eight phrasings and both members.
    assert trials.shape==(v.shape[0],N_PERM,v.shape[2])
    assert (trials<=2*len(PRIMARY)*2).all()
    obs = int(2*credit(v).sum())
    totals = trials.sum(axis=(0,2))
    exceed = int((totals>=obs).sum())
    rates = totals/(2*v.size)
    return dict(exceed_or_tie=exceed,p=(1+exceed)/(1+N_PERM),mean=float(rates.mean()),
            interval=np.quantile(rates,[.025,.975]).tolist(),max=float(rates.max())),rates


def positive(stat,threshold=0.):
    return min(stat["draws"])>threshold and stat["interval"][0]>threshold


def verdict(results,gains,permutation):
    familiar = positive(results["familiar"]["single"],.5)
    v = results["unfamiliar"]
    writers = all(results[k]["individual"]>.5 for k in ("a","b"))
    groups = all(x["individual"]>.5 for x in v["by_group"].values())
    transfer = (familiar and positive(v["single"],.5) and writers and groups
                and positive(gains["shuffle"]) and permutation["p"]<=.05)
    specific = transfer and all(gains[k]["interval"][0]>0 for k in ("counts","general","scrambled","random"))
    return dict(familiar=familiar,writers=writers,groups=groups,transfer=transfer,specificity=specific)


def analyze(raw,panel,out):
    verify(raw)
    info = json.loads((raw/"lock.json").read_bytes())
    assert info["panel"]==digest(panel/"manifest.json") and info["order"]==list(NAMES)
    _,group,cell = layout(panel)
    with np.load(raw/"layout.npz") as f:
        np.testing.assert_array_equal(f["group"],group)
        np.testing.assert_array_equal(f["cell"],cell)
    ix = bootstrap(cell)
    trials,table,angles = [],[],[]
    def read(key):
        with np.load(raw/(key+".npz")) as z:
            v = z["margins"]
            assert v.shape==(3,len(NAMES),len(group),2) and np.isfinite(v).all()
            if key.endswith("_chemistry"):
                trials.append(z["null_twice"])
            for layer,cos,valid in zip(("full","chart"),z["cosine"],z["valid"],strict=True):
                for prompt,row,ok in zip(NAMES,cos,valid,strict=True):
                    for g,value,use in zip(GROUPS,row,ok,strict=True):
                        angles.append(dict(key=key,layer=layer,wording=prompt,sites=g,
                                           cosine=float(value) if use else None))
        for arm,scores in zip(info["views"],v,strict=True):
            for label,block in zip(NAMES,scores,strict=True):
                for j,g in enumerate((*GROUPS,"all")):
                    y = block if g=="all" else block[group==j]
                    table.append(dict(key=key,view=arm,wording=label,sites=g,n=len(y),
                                      **summary(y[None,None])))
        return v

    banks = {d:np.stack([read(tag(r,d)) for r in "ab"]) for d in ("chemistry","general","scrambled")}
    banks.update(counts=read("counts")[None],random=np.stack([read(f"random_{i}") for i in range(len(RANDOM_SEEDS))]))
    controls = {k:v[:,0] for k,v in banks.items()}
    controls.update(fixed=banks["chemistry"][:,1],shuffle=banks["chemistry"][:,2])
    score = controls["chemistry"]
    results = {}
    for key,sl in SLICES.items():
        v = score[:,sl]
        results[key] = dict(**summary(v),single=estimate(single(v),ix),assignment=estimate(assigned(v),ix),
            by_group={g:summary(v[:,:,group==j]) for j,g in enumerate(GROUPS)},
            controls={d:summary(x[:,sl]) for d,x in controls.items()})
    v = score[:,SLICES["unfamiliar"]]
    win = single(v)
    gains = {}
    for k,x in controls.items():
        if k=="chemistry":
            continue
        base = single(x[:,SLICES["unfamiliar"]])
        gains[k] = estimate(win-(base if len(base)==2 else base.mean(0)),ix)
    gains["familiar"] = estimate(win-single(score[:,SLICES["familiar"]]),ix)
    perm,rates = permutation_test(np.stack(trials),v)
    out.mkdir()
    save(out/"decision.json",dict(tier=TIER,n=len(cell),per_cell=len(cell)//9,
        raw=digest(raw/"manifest.json"),results=results,permutation=perm,gains=gains,
        verdict=verdict(results,gains,perm),per_wording={k:summary(score[:,j:j+1])
                                                         for j,k in enumerate(NAMES)}))
    np.savez_compressed(out/"null.npz",rates=rates)
    for name,data in (("grid",table),("cosines",angles)):
        with (out/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    seal(out)


if __name__=="__main__":
    analyze(*map(Path,sys.argv[1:]))

"""Reconstruct all rank-two results using the locked L3C fit rows and L3D raw tables."""
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_aspects.analyze import METHODS
from experiments.molecular_2d_aspects.geometry import ASPECTS, Basis
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_multiview.geometry import expand
from experiments.molecular_2d_subspace.study import write
from .geometry import (RANK, SEED, DRAWS, Target, MODES, center, profile_grams, gains)
from .inventory import TIER, OLD
from .prepare import SETS

ARMS=METHODS+("fp","fixed")
SETTINGS=("original","deflated")


def read(path):
    with np.load(path) as f:
        return dict(f)


def fit_grams(method,n):
    with np.load(OLD/"raw"/(method+".npz")) as t:
        return {a:expand(t["fit_"+a],n) for a in ASPECTS}


def score(frames,z,data,targets,full=False):
    xyz={a:z@frames[a] for a in ASPECTS}
    scores=[]
    omitted={}
    for name in SETS:
        src="c" if name[0]=="n" else "n"
        g=profile_grams([xyz[src+a][data[name]] for a in "sf"])
        scores.append([targets[name+a].score(g) for a in "sf"])
        if full:
            for i,a in enumerate("sf"):
                omitted[name+a]=targets[name+a].jackknife(g[i],g[1-i])
    return np.stack(scores),omitted


def summary(results,jack,null,counts):
    rows=[]
    for setting in SETTINGS:
        for i,name in enumerate(SETS):
            panel={arm:gains(results[setting+"_"+arm][i]) for arm in ARMS}
            for a,aspect in enumerate("sf"):
                for j,mode in enumerate(MODES):
                    series=jack[setting+"_"+name+aspect][:,j]
                    se=np.sqrt(len(series)-1)*np.std(series)
                    controls={arm:float(panel[arm][a,j]) for arm in ARMS}
                    gain=controls["atlas"]
                    quantiles=np.quantile(null[setting][:,i,a,j],[.05,.5,.95])
                    score=results[setting+"_atlas"][i,a,:,j]
                    rows.append(dict(setting=setting,group=name,target=aspect,metric=mode,
                        on=float(score[a]),off=float(score[1-a]),gain=gain,jackknife_se=float(se),
                        delete_one=[float(series.min()),float(series.max())],
                        shuffle=quantiles.tolist(),controls=controls,
                        above_controls=bool(gain>max(0.,controls["counts"],controls["fixed"],
                                                      controls["fp"],quantiles[-1]))))
    table={}
    for setting in SETTINGS:
        table[setting]={}
        for mode in MODES:
            group=[r for r in rows if r["setting"]==setting and r["metric"]==mode]
            survived=[t for t in ("ns","nf","cs","cf") if all(
                r["gain"]>0 for r in group if r["group"][0]+r["target"]==t)]
            table[setting][mode]=dict(positive=sum(r["gain"]>0 for r in group),
                positive_in_both=survived,above_controls=sum(r["above_controls"] for r in group))
    adequate=min(counts.values())>=16
    return dict(tier=TIER,exact_common="unavailable",panels=counts,rank=RANK,
                transfer_screen=adequate and all(r["gain"]>0 for r in rows),
                controls_screen=adequate and all(r["above_controls"] for r in rows),
                tally=table,rows=rows)


def main(raw,out):
    verify(OLD/"raw")
    verify(raw)
    out.mkdir()
    previous=read(OLD/"raw/molecules.npz")
    f=previous["fit"]
    data=read(raw/"molecules.npz")
    lang=read(raw/"language.npz")
    if not all(np.isfinite(a).all() for a in [*data.values(),*lang.values()]):
        raise ValueError("Nonfinite data")
    if not np.array_equal(np.concatenate([data[s] for s in SETS]),np.arange(len(data["live"]))):
        raise ValueError("Panel indexing")
    counts={s:len(data[s])//2 for s in SETS}
    targets={s+a:Target(expand(lang[s+a],len(data[s])),lang[s+a+"_lexical"])
             for s in SETS for a in "sf"}
    fit=np.arange(len(f))
    train={method:fit_grams(method,len(f)) for method in METHODS}
    results,jack,null,axes={},{},{},{}
    orders=np.stack([g for g in draws(len(f))])
    for setting in SETTINGS:
        for mol in ("live","fp","fixed"):
            x=np.vstack([previous[mol][f],data[mol]])
            if mol=="fp":
                x=unit(np.unpackbits(x,axis=1).astype(float))
            centered,pc=center(x,fit,setting=="deflated")
            basis=Basis(centered[fit])
            z=centered[len(f):]
            for arm in (METHODS if mol=="live" else (mol,)):
                text=train[arm] if mol=="live" else train["atlas"]
                frames=basis.frames(text,RANK)
                result,omitted=score(frames,z,data,targets,arm=="atlas")
                results[setting+"_"+arm]=result
                if arm=="atlas":
                    jack.update({setting+"_"+k:v for k,v in omitted.items()})
                    axes[setting+"_pc1"]=pc
                    axes.update({setting+"_"+k:v for k,v in frames.items()})
            if mol=="live":
                shuffled=[]
                for order in orders:
                    frames=basis.frames(train["atlas"],RANK,order)
                    values,_=score(frames,z,data,targets)
                    shuffled.append(np.stack([gains(panel) for panel in values]))
                null[setting]=np.stack(shuffled)
        print(setting,flush=True)
    write(out/"axes.npz",axes)
    write(out/"scores.npz",results)
    write(out/"jackknife.npz",jack)
    write(out/"shuffles.npz",dict(orders=orders,**null))
    save(out/"summary.json",dict(raw=digest(raw/"manifest.json"),
         fit=digest(OLD/"raw/manifest.json"),**summary(results,jack,null,counts)))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


def draws(n):
    rng=np.random.default_rng(SEED)
    for _ in range(DRAWS):
        yield rng.permutation(n)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

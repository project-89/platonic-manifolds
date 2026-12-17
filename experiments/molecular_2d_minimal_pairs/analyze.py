"""Pair-level locked analyses from raw individual true-minus-rival scores."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.prepare import digest,save
from experiments.molecular_2d_matrix.graph import verify
from .score import (ARMS,GROUPS,LABELS,N_PERM,PANEL,REFS,TIER,TOL,VIEWS,
                    credit,layout,tag)

DOMAINS = ("chemistry","general","scrambled","counts")


def samples(group):
    rng = np.random.default_rng(891702)
    return np.hstack([rng.choice(np.flatnonzero(group==g).astype(np.int32),
                   size=(9999,int((group==g).sum())),replace=True) for g in np.unique(group)])


def compare(draws,ix):
    # Draw and molecule are separate axes. Bootstrap whole pairs once.
    pooled = draws.mean(0)
    interval = np.quantile(pooled[ix].mean(1),[.025,.975]).tolist()
    points = draws.mean(1)
    return dict(mean=float(pooled.mean()),interval=interval,draws=points.tolist(),
                passes=bool(interval[0]>0 and (points>0).all()))


def estimate(draws,ix):
    result = compare(draws,ix)
    del result["passes"]
    return result


def summaries(scores):
    indiv = credit(scores)
    paired = credit(scores.sum(-1))
    return dict(assignment=float(paired.mean()),single=float(indiv.mean()),
        lower=float(indiv[...,0].mean()),higher=float(indiv[...,1].mean()),
        both=float((scores>TOL).all(-1).mean()),tie=float((paired==.5).mean()))


def main(src,panel,out):
    verify(src)
    verify(panel)
    lock = json.loads((src/"lock.json").read_text())
    assert digest(panel/"manifest.json")==lock["panel"]==PANEL
    pairs = json.loads((panel/"pairs.json").read_text())
    test,groups = layout(pairs)
    group = groups[test]
    ix = samples(group)
    with np.load(src/"direct.npz") as z:
        np.testing.assert_array_equal(z["test"],test)
        np.testing.assert_array_equal(z["group"],group)
        direct = z["scores"][:,np.arange(len(test)),group]
        assert np.isfinite(direct).all()
    diagnostic = {k:dict(estimate(credit(a)[None],ix),
                 by_group=[float(credit(a[group==g]).mean()) for g in range(3)])
                  for k,a in zip(VIEWS[:2],direct,strict=True)}
    rows,raw,perms = [],{},[]
    for origin in REFS:
        for rep,d in ARMS:
            with np.load(src/(origin+"_"+tag(rep,d)+".npz")) as f:
                for style in LABELS:
                    for reader in ("role","pooled","reverse_pool"):
                        array = f[style+"_"+reader]
                        assert array.shape==(3,len(test),2) and np.isfinite(array).all()
                        if reader!="role":
                            assert (abs(array)<=TOL).all() and (abs(array.sum(-1))<=TOL).all()
                        for arm,v in zip(VIEWS,array,strict=True):
                            raw[origin,style,d,rep,reader,arm] = v
                            for g,k in enumerate((*GROUPS,"all")):
                                a = v if k=="all" else v[group==g]
                                rows.append(dict(origin=origin,style=style,domain=d,draw=rep,reader=reader,
                                                 arm=arm,substitution=k,n=len(a),**summaries(a)))
                if origin=="prose" and d=="chemistry":
                    perm = f["permutation_twice_credit"]
                    assert perm.shape==(N_PERM,len(test)) and np.isin(perm,[0,1,2]).all()
                    perms.append(perm*.5)

    def get(origin="prose",style="names",domain="chemistry",reader="role",arm="live"):
        reps = [""] if domain=="counts" else ["a","b"]
        return np.stack([raw[origin,style,domain,r,reader,arm] for r in reps])

    v = get()
    win = credit(v.sum(-1))
    controls = {d:get(domain=d) for d in DOMAINS[1:]}
    controls.update(shuffled_fit=get(arm="shuffle"),fixed=get(arm="fixed"))
    contrasts = {d:compare(win-credit(a.sum(-1)),ix) for d,a in controls.items()}
    contrasts["chance"] = compare(win-.5,ix)
    directions = {key:estimate(credit(v[:,:,i])-.5,ix) for i,key in enumerate(("lower","higher"))}
    null = np.stack(perms).mean(axis=(0,2))
    p = float((1+np.sum(null>=win.mean()))/(len(null)+1))
    permutation = dict(p=p,mean=float(null.mean()),interval=np.quantile(null,[.025,.975]).tolist(),
                       exceed_or_tie=int((null>=win.mean()).sum()))
    transfer = contrasts["chance"]["passes"] and contrasts["shuffled_fit"]["passes"] and p<=.05
    groups_ok = all((win[:,group==g].mean(1)>.5).all() for g in range(3))
    summary = {}
    for origin in REFS:
        for style in LABELS:
            summary[origin+"_"+style] = {d:summaries(get(origin,style,d)) for d in DOMAINS}
    by_group = {}
    for g,key in enumerate(GROUPS):
        z = v[:,group==g]
        by_group[key] = dict(**summaries(z),draws=credit(z.sum(-1)).mean(1).tolist(),
                             interval=compare(credit(z.sum(-1)),samples(group[group==g]))["interval"])
    result = dict(tier=TIER,raw=digest(src/"manifest.json"),n=len(test),rows=len(rows),summary=summary,
        controls={k:summaries(a) for k,a in controls.items()},direct=diagnostic,by_group=by_group,
        pooled=summaries(get(reader="pooled")),assignment=estimate(win,ix),
        individual=estimate(credit(v).mean(2),ix),directions=directions,
        contrasts=contrasts,permutation=permutation,transfer=transfer,
        specificity=transfer and all(contrasts[k]["passes"] for k in DOMAINS[1:]),
        every_substitution=transfer and bool(groups_ok),
        both_directions=transfer and all(m["interval"][0]>0 for m in directions.values()))
    out.mkdir()
    save(out/"decision.json",result)
    with (out/"grid.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"null.npz",aggregate=null)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

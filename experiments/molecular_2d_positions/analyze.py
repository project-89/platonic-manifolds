"""Reconstruct pair assignment, independent decisions and controls from per-query margins."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_minimal_pairs.analyze import (DOMAINS,compare,estimate,samples,summaries)
from .panel import GROUPS,TIER,digest,save,seal,verify
from .score import ARMS,EDITS,N_PERM,OUTPUTS,SOURCES_TEXT,TOL,VIEWS,credit,tag
from .structure import layout,replay


def null_test(null,obs):
    count = int(np.sum(null>=obs))
    return dict(exceed_or_tie=count,p=(count+1)/(len(null)+1),mean=float(null.mean()),
                interval=np.quantile(null,[.025,.975]).tolist())


def breakdown(v,group):
    return {key:dict(**summaries(v[:,group==j]),draws=credit(v[:,group==j].sum(-1)).mean(1).tolist())
            for j,key in enumerate(GROUPS)}


def independent(v,ix,by):
    rate = credit(v)
    dirs = {k:estimate(rate[:,:,i],ix) for i,k in enumerate(("lower","higher"))}
    ok = all(a["interval"][0]>.5 for a in dirs.values()) and all(
            row[k]>.5 for row in by.values() for k in ("lower","higher"))
    return dict(overall=estimate(rate.mean(2),ix),directions=dirs,passes=ok)


def analyze(src,panel,direct,out):
    verify(src)
    gate = replay(direct)
    lock = json.loads((src/"lock.json").read_bytes())
    assert gate["eligible"] and digest(direct/"manifest.json")==lock["direct"]
    assert digest(panel/"manifest.json")==lock["panel"]
    refs,pairs,groups,test,_ = layout(panel)
    assert test.tolist()==json.loads((src/"setup.json").read_bytes())["test"]
    group = groups[test]
    halogen = np.array([pairs[i]["element"] for i in test])
    ix = samples(group)
    table,perms,raw = [],[],{}
    for source in SOURCES_TEXT:
        for edit in EDITS:
            with np.load(src/(source+"_"+edit+".npz")) as z:
                for rep,d in ARMS:
                    if edit!="original" and d not in ("chemistry","counts"):
                        continue
                    key = tag(rep,d)
                    if source=="prose" and edit=="original" and d=="chemistry":
                        a = z[key+"/null_twice_credit"]
                        assert a.shape==(N_PERM,len(test)) and np.isin(a,[0,1,2]).all()
                        perms.append(a*.5)
                    for style in OUTPUTS:
                        for reader in ("role","pooled","reversed_pool"):
                            v = z[key+"/"+style+"_"+reader]
                            assert v.shape==(3,len(test),2) and np.isfinite(v).all()
                            if reader!="role":
                                assert np.max(abs(v))<=TOL and np.max(abs(v.sum(-1)))<=TOL
                                continue
                            for arm,scores in zip(VIEWS,v,strict=True):
                                raw[source,edit,style,d,rep,arm] = scores
                                for j,g in enumerate((*GROUPS,"all")):
                                    y = scores if g=="all" else scores[group==j]
                                    table.append(dict(source=source,edit=edit,output=style,domain=d,
                                             draw=rep,arm=arm,group=g,n=len(y),**summaries(y)))

    def values(source="prose",style="words",domain="chemistry",arm="live",edit="original"):
        reps = [""] if domain=="counts" else ["a","b"]
        if edit=="targeted":
            # Each comparison gets the reference intervention swapping its own two sites.
            y = np.empty((len(reps),len(test),2))
            for j,g in enumerate(GROUPS):
                y[:,group==j] = values(source,style,domain,arm,g)[:,group==j]
            return y
        return np.stack([raw[source,edit,style,domain,r,arm] for r in reps])

    def hit(v):
        return credit(v.sum(-1))

    primary = values()
    win = hit(primary)
    null = np.stack(perms).mean(axis=(0,2))
    perm = null_test(null,win.mean())
    refscores,edits = {},{}
    for s in SOURCES_TEXT:
        for style in OUTPUTS:
            label = s+"_"+style
            controls = {d:values(s,style,d) for d in DOMAINS}
            controls.update(shuffle=values(s,style,arm="shuffle"),fixed=values(s,style,arm="fixed"))
            v = controls["chemistry"]
            by = breakdown(v,group)
            refscores[label] = dict(assignment=estimate(hit(v),ix),by_group=by,
                    individual=independent(v,ix,by),arms={k:summaries(a) for k,a in controls.items()},
                    by_element={str(h):summaries(v[:,halogen==h]) for h in np.unique(halogen)})
            edits[label] = {e:{d:dict(estimate(hit(values(s,style,d,edit=e)),ix),
                      change=estimate(hit(values(s,style,d,edit=e))-hit(controls[d]),ix))
                      for d in ("chemistry","counts")} for e in ("mask","targeted")}
    paired = {style:estimate(hit(values("prose",style))-hit(values("systematic",style)),ix)
              for style in OUTPUTS}
    comparisons = {k:compare(win-hit(values(domain=k)),ix) for k in DOMAINS[1:]}
    comparisons.update(chance=compare(win-.5,ix),shuffle=compare(win-hit(values(arm="shuffle")),ix),
                       fixed=compare(win-hit(values(arm="fixed")),ix))
    positive = all(min(a["draws"])>.5 for a in refscores["prose_words"]["by_group"].values())
    transfer = positive and comparisons["chance"]["passes"] and comparisons["shuffle"]["passes"] and perm["p"]<=.05
    specific = transfer and all(comparisons[k]["passes"] for k in DOMAINS[1:])
    cells = {key:dict(Counter(halogen[group==j].tolist())) for j,key in enumerate(GROUPS)}
    out.mkdir()
    save(out/"decision.json",dict(tier=TIER,n=len(test),rows=len(table),references=len(refs),composition=cells,
          raw=digest(src/"manifest.json"),structural_gate=gate,transfer=transfer,specificity=specific,
          individual=transfer and refscores["prose_words"]["individual"]["passes"],
          permutation=perm,contrasts=comparisons,calibrations=refscores,interventions=edits,
          prose_minus_systematic=paired,pooled_all_tied=True))
    np.savez_compressed(out/"null.npz",aggregate=null)
    with (out/"grid.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    seal(out)


if __name__=="__main__":
    analyze(*map(Path,sys.argv[1:]))

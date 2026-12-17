"""Post hoc diagnostic. Does a global match survive close structural alternatives?"""
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, DataStructs
from scipy.sparse.csgraph import connected_components

from experiments.molecular_2d_domain.score import project,rows,unit
from experiments.molecular_2d_matrix.prepare import clean,components,digest,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_subspace.geometry import normalized
from .score import EDITORIAL, GRID, TIER, encode,load_inputs,table,tag
from .screen import lines

METHODS = [("","counts")]+GRID


def matrices(banks,old,lib,panel,screen,selection,l4,tok,raw,out):
    commit = clean()
    for q in (banks,old,lib,panel,screen,selection,l4,raw):
        verify(q)
    out.mkdir()
    save(out/"lock.json",dict(commit=commit,tier=TIER,post_hoc=True,ranks=digest(raw/"manifest.json"),
          maps=METHODS,arms=["live","shuffle"],sources=["from_chebi","to_chebi"]))
    strings,tasks = load_inputs(old,lib,panel,screen,selection)
    mat,ids,_ = encode(strings,tok,l4,banks)
    info = json.loads((selection/"selection.json").read_text())
    tasks = tasks[1:]
    bundles = {}
    for i,p in enumerate(EDITORIAL):
        records = lines(panel/"pairs.jsonl" if p=="ncit" else screen/"wiki.jsonl")
        mol = [Chem.MolFromSmiles(records[j]["smiles"]) for j in info[p]["query"]]
        fp = [components(m)[2] for m in mol]
        similarity = np.array([DataStructs.BulkTanimotoSimilarity(f,fp) for f in fp])
        x = unit(tasks[2*i][-1][:len(mol)].astype(float))
        bundles[p] = dict(fp=similarity,molecule=x@x.T,text=[],scores=[])
    for r,d in METHODS:
        key = tag(r,d)
        dim = 0 if d=="counts" else 4096
        if not dim:
            y = rows(mat.toarray())
        else:
            with np.load(banks/(key+".npz")) as bank:
                y = rows(mat@table(bank["code"][np.searchsorted(bank["ids"],ids)],dim))
        with np.load(raw/(key+".npz")) as a:
            for i,p in enumerate(EDITORIAL):
                txt,scores = [],[]
                for chart,ref,test,k,names,_ in tasks[2*i:2*i+2]:
                    n = len(test)//2
                    v,t = project(chart,y[ref],y[test],k)
                    txt.append(y[test[:n]]@y[test[:n]].T)
                    s = np.stack([v[j][:n].astype(float)@t[:n].astype(float).T for j in (0,2)])
                    old_rank = a[f"{dim}/{names[0]}"][[0,2]]
                    delta = s-np.diagonal(s,axis1=1,axis2=2)[:,:,None]
                    np.testing.assert_array_equal((delta>1e-10).sum(2),old_rank[:,:,0])
                    np.testing.assert_array_equal((abs(delta)<=1e-10).sum(2),old_rank[:,:,1])
                    scores.append(s)
                bundles[p]["text"].append(txt)
                bundles[p]["scores"].append(scores)
    for p,bundle in bundles.items():
        np.savez_compressed(out/(p+".npz"),**bundle)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


def analyze(src,dest):
    verify(src)
    result = {}
    for p in EDITORIAL:
        with np.load(src/(p+".npz")) as z:
            fp,g,t,s = (z[k] for k in ("fp","molecule","text","scores"))
        assert all(np.isfinite(x).all() for x in (fp,g,t,s))
        np.fill_diagonal(fp,-1)
        peak = fp.max(1)
        closest = fp==peak[:,None]
        weights = closest/closest.sum(1,keepdims=True)
        # Equal weight per query. Split exact nearest-rival ties evenly.
        margin = np.diagonal(s,axis1=-2,axis2=-1)[...,None]-s
        win = (margin>1e-10)+.5*(abs(margin)<=1e-10)
        nearest = (win*weights).sum(-1)
        all_rivals = (win.sum(-1)-.5)/(len(g)-1)
        hits = np.clip((10-(margin < -1e-10).sum(-1))/(abs(margin)<=1e-10).sum(-1),0,1)
        _,labels = connected_components(fp>=.4,directed=False)
        largest = np.bincount(labels).argmax()
        result[p] = dict(group_sizes=sorted(np.bincount(labels).tolist(),reverse=True),
                         median_nearest=float(np.median(peak)),subsets={})
        for name,q in (("all",np.ones(len(g),bool)),("outside_largest",labels!=largest),
                       ("isolated",peak<.4),("close",peak>=.4)):
            part = {"n":int(q.sum())}
            if q.sum()>=5:
                u = normalized(g[q][:,q])
                for d in ("chemistry","general","scrambled","counts"):
                    ids = [i for i,(_,arm) in enumerate(METHODS) if arm==d]
                    item = {}
                    for k,a in (("nearest",nearest),("win",all_rivals),("top10",hits)):
                        item[k] = a[ids][...,q].mean(axis=(0,1,3)).tolist()
                    item["cka"] = float(np.mean([u@normalized(v[q][:,q]) for v in t[ids].reshape(-1,len(g),len(g))]))
                    part[d] = item
            result[p]["subsets"][name] = part
    save(dest,dict(tier=TIER,post_hoc=True,raw=digest(src/"manifest.json"),results=result))


if __name__=="__main__":
    {"matrices":matrices,"analyze":analyze}[sys.argv[1]](*map(Path,sys.argv[2:]))

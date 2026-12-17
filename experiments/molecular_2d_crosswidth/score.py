"""Locked retrieval. Only reference rows determine PCA, means and the orthogonal map."""
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from experiments.molecular_2d_domain.score import (VIEWS,coverage,physical_chart,project,rank,rows,table,unit)
from experiments.molecular_2d_domain.corpus import VOCAB
from experiments.molecular_2d_subspace.geometry import normalized
from experiments.molecular_2d_subspace.oracle import best_possible
from experiments.molecular_2d_matrix.prepare import SOURCES,clean,digest,save
from experiments.molecular_2d_matrix.graph import verify
from .build import GRID,DIMS,tag
from .panel import OLD,L5,TIER
from .screen import lines

HERE = Path(__file__).parent
EDITORIAL = ("ncit","wiki")
ENGLISH = ("english_a","english_b")


def load_inputs(old,lib,panel,screen,selection):
    hist = json.loads((old/"texts.json").read_text())
    meta = json.loads((selection/"selection.json").read_text())
    strings = []
    def add(text):
        start = len(strings)
        strings.extend(text)
        return np.arange(start,len(strings))

    refs = dict(prose=add(hist["prose"]))
    tests = dict(prose=add([r[2] for r in lines(lib/"queries.jsonl")]))
    assert len(refs["prose"])==4096 and len(tests["prose"])==512
    tasks = []
    with np.load(old/"physical.npz") as source,np.load(lib/"physical.npz") as a:
        x = physical_chart(source["prose"],a["live"],a["fixed"],128)
        tasks.append((x,refs["prose"],tests["prose"],128,ENGLISH,a["live"]))
        for name in EDITORIAL:
            spec = meta[name]
            fit,q = spec["fit"],spec["query"]
            if name=="ncit":
                data = lines(panel/"pairs.jsonl")
                ref = [add(hist[key][:138]) for key in ("chebi",name)]
                train = source["paired"][fit]
                with np.load(panel/"physical.npz") as z:
                    # NCIt retains coordinates for the complete masked pool.
                    live,fixed = z["live"][q],z["fixed"][q]
            else:
                data = lines(screen/"wiki.jsonl")
                ref = [add([data[j][key] for j in fit]) for key in ("chebi",name)]
                train = source["paired"][spec["fit_physical"]]
                with np.load(selection/"physical.npz") as z:
                    # The Wikipedia query arrays were built in final selected order.
                    live,fixed = z["live"],z["fixed"]
            assert [r["key"] for r in spec["audit"]]==[data[j]["key"] for j in q]
            assert len(live)==len(q) and len(train)==len(fit)
            test = [add([data[j][key] for j in q]) for key in ("chebi",name)]
            chart = physical_chart(train,live,fixed,32)
            x = (chart[0],np.tile(chart[1],(2,1)),np.tile(chart[2],(2,1)))
            for i,label in enumerate(("chebi",name)):
                # Opposite-source candidate set first. Same-source set is diagnostic.
                names = (name+"_from_"+label,name+"_same_"+label)
                tasks.append((x,ref[i],np.r_[test[1-i],test[i]],32,names,np.tile(live,(2,1))))
    return strings,tasks


def encode(strings,tok,l4,banks):
    support = np.logical_and.reduce([coverage(banks/(tag(*cfg)+".npz"))[0] for cfg in GRID])
    freq = np.zeros(VOCAB)
    for d in ("chemistry","general","physics"):
        with np.load(l4/f"20ab_{d}.npz") as z:
            freq += z["freq"]
    p = (freq+.5)/(freq.sum()+.5*VOCAB)
    enc = Tokenizer.from_file(str(tok)).encode_batch([" "+s for s in strings],add_special_tokens=False)
    lengths = np.array([len(t.ids) for t in enc])
    ids,ix = np.unique(np.concatenate([t.ids for t in enc]),return_inverse=True)
    x = csr_matrix((np.ones(len(ix)),ix,np.r_[0,lengths.cumsum()]),shape=(len(enc),len(ids)))
    x.sum_duplicates()
    keep = support[ids]
    mat = x[:,keep]
    used = mat.sum(1).A1
    if np.any(used==0):
        raise ValueError("No shared support for a description")
    mat = mat.multiply(1e-4/(1e-4+p[ids[keep]])).tocsr()
    mat = mat.multiply(1/np.sqrt(mat.multiply(mat).sum(1).A)).tocsr()
    return mat,ids[keep],dict(distinct=len(ids),shared=int(keep.sum()),coverage=float(used.sum()/lengths.sum()))


def geometry(x,y,weights):
    u = unit(x.astype(float))
    a,b = normalized(u@u.T),normalized(y@y.T)
    c = normalized((weights@weights.T).toarray())
    return dict(cka=float(a@b),count_alignment=float(b@c),residual=float(a@b-(a@c)*(b@c)))


def readout(tasks,mat,dictionary):
    y = rows(mat.toarray() if dictionary is None else mat@dictionary)
    if not np.isfinite(y).all() or np.any(~y.any(axis=1)):
        raise ValueError("Bad pooled text")
    info,raw = {},{}
    for x,ref,test,k,names,live in tasks:
        assert not np.intersect1d(ref,test).size
        preds,target = project(x,y[ref],y[test],k)
        size = len(test)//len(names)
        for i,key in enumerate(names):
            sl = slice(i*size,(i+1)*size)
            ix = test[sl]
            # Store rank, tie size and true cosine. No local restriction.
            near = np.arange(size)[:,None]
            raw[key] = np.stack([rank(v[sl],target[sl],near)[:,:3] for v in preds])
            if not np.isfinite(raw[key]).all():
                raise ValueError("Nonfinite scores")
            meta = geometry(live[sl],y[ix],mat[ix])
            pred = unit(preds[0][sl].astype(float))
            correct = unit(target[sl].astype(float))
            meta["directional_fit"] = float((pred*correct).sum(1).mean())
            if i==0 or names!=ENGLISH:
                # For English use a single test-fitted rotation on all 512 rows.
                ss = slice(None) if names==ENGLISH else sl
                bound = best_possible(x[1][ss].astype(float),target[ss].astype(float))
                ceiling = bound["best_cosine"]
            meta["directional_ceiling"] = ceiling
            info[key] = meta
    return raw,info


def main(banks,old,lib,panel,screen,selection,l4,tok,out):
    stamp = clean()
    for root in (banks,old,lib,panel,screen,selection,l4):
        verify(root)
    lock = json.loads((selection/"lock.json").read_text())
    if (digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json") or
        digest(l4/"manifest.json")!=digest(OLD/"banks/manifest.json") or
        digest(lib/"manifest.json")!=digest(L5/"panel/manifest.json") or
        digest(tok)!=SOURCES["gpt2_tokenizer.json"] or
        digest(panel/"manifest.json")!=lock["panel"] or
        digest(screen/"manifest.json")!=lock["screen"] or
        lock["screen"]!=json.loads((banks/"lock.json").read_text())["panel"]):
        raise ValueError("Study input mismatch")
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,protocol=digest(HERE/"PROTOCOL.md"),
        banks=digest(banks/"manifest.json"),selection=digest(selection/"manifest.json"),
        weights=digest(l4/"manifest.json"),views=VIEWS,grid=GRID,dims=DIMS,fields=["ahead","tied","cosine"],
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    strings,tasks = load_inputs(old,lib,panel,screen,selection)
    mat,ids,stats = encode(strings,tok,l4,banks)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),**stats))
    for r,d in [("","counts")]+GRID:
        start = time.monotonic()
        key = tag(r,d)
        if d!="counts":
            with np.load(banks/(key+".npz")) as z:
                pos = np.searchsorted(z["ids"],ids)
                np.testing.assert_array_equal(z["ids"][pos],ids)
                code = z["code"][pos]
        payload,summary = {},{}
        for dim in ([0] if d=="counts" else DIMS):
            a,b = readout(tasks,mat,None if d=="counts" else table(code,dim))
            payload.update({f"{dim}/{k}":v for k,v in a.items()})
            summary[dim] = b
        np.savez_compressed(out/(key+".npz"),**payload)
        save(out/(key+".json"),summary)
        print(key,"seconds",round(time.monotonic()-start,1),flush=True)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

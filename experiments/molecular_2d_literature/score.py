"""Score all locked language geometries on identical held-out candidates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.sparse import csr_matrix
import tokenizers
from tokenizers import Tokenizer

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_subspace.geometry import normalized, nuisances, residual, span
from experiments.molecular_2d_domain.score import (
    DIMS, FIELDS, VIEWS, adjacency, coverage, physical_chart, project, rank, rows, table)
from experiments.molecular_2d_domain.build import MIX
from experiments.molecular_2d_domain.corpus import VOCAB,TIER
from .build import GRID,HERE
from .panel import OLD

FRESH = ("fresh_a","fresh_b")
OLD_EN = ("english_a","english_b")
CROSS = ("to_ncit","to_chebi")
L4 = [(10,r,d) for r in "ab" for d in ("chemistry","general")]
CACHE = None


def tag(n,r,d):
    return f"{n}{r}_{d}"


def masks(banks,l4):
    # Only mask rows used by these panels. Every other row was already in the spectral fit.
    supports = {tag(n,r,d):coverage(banks/(tag(n,r,d)+".npz"))[0] for n,r,d in GRID}
    shared = {n:np.logical_and.reduce([supports[tag(k,r,d)] for k,r,d in GRID if n==k])
              for n in (10,100,200)}
    shared["ladder"] = np.logical_and.reduce(list(shared.values()))
    shared["discussion"] = np.logical_and.reduce([
        coverage(l4/(tag(10,r,d)+".npz"))[0] for r in "ab" for d in MIX if d!="organic"])
    if shared["discussion"].sum()!=25216:
        raise ValueError("Discussion mask changed")
    freq = np.zeros(VOCAB)
    for name in ("general","chemistry","physics"):
        with np.load(l4/f"20ab_{name}.npz") as z:
            freq += z["freq"]
    return shared,(freq+.5)/(freq.sum()+.5*VOCAB)


def prepare(old,panel,tok,p):
    data = json.loads((old/"texts.json").read_bytes())
    fresh = [json.loads(r)[2] for r in (panel/"queries.jsonl").read_text().splitlines()]
    if len(fresh)!=512:
        raise ValueError("Expected two sealed new panels")
    strings = data["prose"]+data["query"][:512]+fresh+data["chebi"]+data["ncit"]
    enc = Tokenizer.from_file(str(tok)).encode_batch([" "+s for s in strings],add_special_tokens=False)
    length = np.array([len(r.ids) for r in enc])
    vocab,ix = np.unique(np.concatenate([r.ids for r in enc]),return_inverse=True)
    counts = csr_matrix((np.ones(len(ix)),ix,np.r_[0,length.cumsum()]),shape=(len(strings),len(vocab)))
    counts.sum_duplicates()
    mat = counts.multiply(1e-4/(1e-4+p[vocab])).tocsr()
    mat = mat.multiply(1/np.sqrt(mat.multiply(mat).sum(1).A)).tocsr()
    with np.load(old/"physical.npz") as a,np.load(panel/"physical.npz") as b:
        live,fixed,desc = (np.vstack((a[k][:512],b[k])) for k in ("live","fixed","desc"))
        x = physical_chart(a["prose"],live,fixed,128)
        u = unit(live.astype(float))
        xp = physical_chart(a["paired"][:138],a["paired"][138:],a["paired_fixed"][138:],32)
        paired = a["paired"][138:]
    refs = np.arange(4096)
    ch,na = np.split(np.arange(5120,len(strings)),2)
    assignments = [(x,refs,OLD_EN+FRESH,128),(xp,ch[:138],CROSS[:1],32),(xp,na[:138],CROSS[1:],32)]
    metrics = {}
    for i,name in enumerate(OLD_EN+FRESH+CROSS):
        if i<4:
            ix = np.arange(i*256,(i+1)*256)
            test,g,near = 4096+ix,normalized(u[ix]@u[ix].T),adjacency(desc[ix])
        else:
            test = na[138:] if name=="to_ncit" else ch[138:]
            g = normalized(paired@paired.T)
            near = np.tile(np.arange(45),(45,1))
        basis = span(nuisances(mat[test],[strings[j] for j in test],length[test]))
        metrics[name] = test,g,near,basis,residual(g,basis)
    return vocab,counts,mat,length,assignments,metrics


def init(old,panel,tok,settings):
    global CACHE
    shared,p = settings
    CACHE = shared,prepare(old,panel,tok,p)


def evaluate(cache,mask,dictionary):
    vocab,counts,mat,length,assignments,metrics = cache
    support = mask[vocab]
    mass = counts@support.astype(float)
    weighted = mat[:,support]
    y = rows(weighted.toarray() if dictionary is None else weighted@dictionary)
    if not np.isfinite(y).all() or np.any(~y.any(axis=1)):
        raise ValueError("Nonfinite or empty text")
    report,payload = {},{}
    for x,ref,names,k in assignments:
        test = np.concatenate([metrics[name][0] for name in names])
        preds,targets = project(x,y[ref],y[test],k)
        start = 0
        for name in names:
            ids,g,near,basis,adj = metrics[name]
            sl = slice(start,start+len(ids))
            start = sl.stop
            raw = normalized(y[ids]@y[ids].T)
            lexical = weighted[ids]
            norms = np.sqrt(lexical.multiply(lexical).sum(1).A1)
            lex = normalized((lexical@lexical.T).toarray()/norms[:,None]/norms[None,:])
            extra = residual(lex,basis)
            joint = adj.copy()
            if np.linalg.norm(extra)>1e-10:
                joint -= extra*((extra@adj)/(extra@extra))
            report[name] = dict(cka=float(g@raw),adjusted=float(adj@raw),matched=float(joint@raw),
                    count_cka=float(g@lex),coverage=float(mass[ids].sum()/length[ids].sum()))
            payload[name] = np.stack([rank(v[sl],targets[sl],near) for v in preds])
    return report,payload


def one(banks,l4,out,category,n,r,d):
    start = time.monotonic()
    shared,cache = CACHE
    vocab = cache[0]
    key = tag(n,r,d)
    name = category+"_"+key
    data,raw = {},{}
    settings = [(n,"common",k) for k in DIMS]+[("ladder","ladder",1024)]
    if category=="discussion":
        settings = [("discussion","common",1024)]
    if d=="counts":
        settings = [(100,"common",1024)]
    else:
        with np.load((l4 if category=="discussion" else banks)/(key+".npz")) as z:
            pos = np.full(VOCAB,-1)
            pos[z["ids"]] = np.arange(len(z["ids"]))
            code = z["code"]
    for which,label,dim in settings:
        mask = shared[which]
        dictionary = None
        if d!="counts":
            ix = pos[vocab[mask[vocab]]]
            if (ix<0).any():
                raise ValueError("Missing token")
            dictionary = table(code[ix],dim)
        info,stats = evaluate(cache,mask,dictionary)
        run = f"{label}_{dim}"
        data[run] = info
        raw.update({run+"/"+panel:v for panel,v in stats.items()})
        if category=="discussion":
            with np.load(OLD/"raw"/(key+".npz")) as ref:
                for panel in OLD_EN:
                    actual = ref[run+"/"+panel]
                    np.testing.assert_array_equal(stats[panel][:,:,:2],actual[:,:,:2])
                    np.testing.assert_allclose(stats[panel][:,:,2],actual[:,:,2],atol=1e-6,rtol=0)
    np.savez_compressed(out/(name+".npz"),**raw)
    save(out/(name+".json"),data)
    print(name,round(time.monotonic()-start,1),flush=True)


def main(banks,old,panel,l4,tok,out):
    stamp = clean()
    for root in (banks,old,panel,l4):
        verify(root)
    if (digest(tok)!=SOURCES["gpt2_tokenizer.json"] or
        digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json") or
        digest(l4/"manifest.json")!=digest(OLD/"banks/manifest.json") or
        digest(panel/"manifest.json")!=json.loads((banks/"lock.json").read_text())["panel"]):
        raise ValueError("Input mismatch")
    grid = [("discussion",*k) for k in L4]+[("literature",100,"","counts")]+[
        ("literature",*k) for k in GRID]
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,banks=digest(banks/"manifest.json"),
         grid=grid,protocol=digest(HERE/"PROTOCOL.md"),views=VIEWS,fields=FIELDS,
         python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,tokenizers=tokenizers.__version__))
    settings = masks(banks,l4)
    vocab = prepare(old,panel,tok,settings[1])[0]
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
        vocab=len(vocab),shared_used={str(k):int(v[vocab].sum()) for k,v in settings[0].items()}))
    with ProcessPoolExecutor(2,initializer=init,initargs=(old,panel,tok,settings)) as pool:
        jobs = [pool.submit(one,banks,l4,out,*cell) for cell in grid]
        for j in jobs:
            j.result()
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

"""Emit frozen per-panel Gram records. No fitting between modalities."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.sparse import issparse

from experiments.molecular_2d_matrix.prepare import SOURCES,clean,digest,save
from experiments.molecular_2d_matrix.graph import verify,operators
from experiments.molecular_2d_matrix.insertion import diagonalize,settle
from experiments.molecular_2d_matrix.solver import compile_ops,Ops
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_subspace.study import count_table,dictionaries,pool,write
from .geometry import match,TEXT,half
from .prepare import N,OLD,HERE,TIER,norm


def load_panels(src):
    allrows,panels,j,w={}, {}, [], []
    start=0
    for folder in ("panel","coverage"):
        path=src/folder
        verify(path)
        if digest(path/"manifest.json")!=digest(HERE/folder/"manifest.json"):
            raise ValueError("Unpinned panel")
        rows=[json.loads(s) for s in (path/"panel.jsonl").read_text().splitlines()]
        with np.load(path/"queries.npz") as q:
            if q["other"].max()>=.40 or (folder=="panel" and q["peak"].max()>=.4):
                raise ValueError("Split overlap")
            if len(rows)!=len(q["j"]):
                raise ValueError("Misaligned rows")
            j.append(q["j"])
            w.append(q["w"])
            for name in (("primary","simple") if folder=="panel" else ("coverage",)):
                ids=np.array([i for i,r in enumerate(rows)
                              if name=="coverage" or bool(r["scaffold"])==(name=="primary")])
                records=[rows[i] for i in ids]
                allrows[name]=records
                panels[name]=dict(idx=ids+start,desc=q["desc"][ids],bits=q["bits"][ids,:256])
        start+=len(rows)
    ordered=[None]*start
    for k,rows in allrows.items():
        for i,r in zip(panels[k]["idx"],rows):
            ordered[i]=r
    if any(r is None for r in ordered) or len({r["key"] for r in ordered})!=start:
        raise ValueError("Repeated or missing molecule")
    scaf=[r["scaffold"] for r in ordered if r["scaffold"]]
    if len(set(scaf))!=len(scaf) or len({norm(r[t]) for r in ordered for t in TEXT})!=3*start:
        raise ValueError("Scaffold or text overlap")
    return ordered,panels,np.vstack(j),np.vstack(w)


def graph_queries(base,out,j,w):
    for path in ("gpt2_tokenizer.json","spectral_prefix.npz"):
        if digest(base/path)!=SOURCES[path]:
            raise ValueError(path)
    if digest(base/"input/tokens.npz")!=json.loads((OLD/"input/manifest.json").read_bytes())["tokens.npz"]:
        raise ValueError("Token table")
    tag="n100000d512"
    path=base/"baths"/(tag+".json")
    if digest(path)!=json.loads((OLD/"baths/manifest.json").read_bytes())[path.name]:
        raise ValueError("Bath diagnostics")
    state=json.loads(path.read_bytes())
    if digest(path.with_suffix(".npy"))!=state["sha256"]:
        raise ValueError("Anchor state")
    gpath=base/"graphs/g100000.npz"
    if digest(gpath)!=json.loads((OLD/"graphs/manifest.json").read_bytes())[gpath.name]:
        raise ValueError("Graph")
    z,e=diagonalize(np.load(path.with_suffix(".npy")),state["trace"][-1]["gamma"])
    with np.load(gpath) as g:
        _,cross=operators(np.vstack((g["j"][:N],j)),np.vstack((g["w"][:N],w)),N)
    compile_ops(out/"ops.so")
    return settle(z,j,cross[N:],e,Ops(out/"ops.so"))


def physical(rows,panel,live,fixed):
    ids=panel["idx"]
    data=[rows[i] for i in ids]
    p=np.array([r["properties"] for r in data],float)
    prop=unit((p-p.mean(0))/np.maximum(p.std(0),1e-12))
    x,y=unit(live[ids].astype(float)),unit(fixed[ids].astype(float))
    fp=np.unpackbits(panel["bits"],axis=1).astype(float)
    size=fp.sum(1)
    inter=fp@fp.T
    tanimoto=inter/(size[:,None]+size[None,:]-inter)
    if np.max(half(tanimoto))>=.4:
        raise ValueError("Pairwise ECFP4 mismatch")
    return dict(cid=np.array([r["cid"] for r in data]),pairs=match(data,panel["desc"]),
                properties=half(prop@prop.T),physical_values=p,
                structure=half(x@x.T),fixed=half(y@y.T),fingerprint=half(tanimoto))


def text_scores(out,method,text):
    pairs=out["pairs"]
    ids=pairs.ravel()
    for key,x in text.items():
        g=x@x.T
        out[method+"_"+key]=half(g.toarray() if issparse(g) else g)
    if method in ("atlas","counts"):
        for u,v in combinations(TEXT,2):
            g=text[u]@text[v].T
            if issparse(g):
                g=g.toarray()
            out[method+"_"+u+"_"+v]=np.column_stack((g[ids,ids],g[ids,pairs[:,::-1].ravel()]))


def main(base,src,out):
    stamp=clean()
    rows,panels,j,w=load_panels(src)
    out.mkdir()
    meta=dict(commit=stamp,tier=TIER,
              inputs={k:digest(src/k/"manifest.json") for k in ("panel","coverage")},
              graph=digest(OLD/"graphs/manifest.json"),atlas=SOURCES["spectral_prefix.npz"],
              bath=digest(OLD/"baths/manifest.json"),
              design=[digest(Path(__file__).with_name(k)) for k in ("PROTOCOL.md","COVERAGE.md")])
    save(out/"lock.json",meta)
    live,fixed,motion=graph_queries(base,out,j,w)
    arrays={k:physical(rows,panel,live,fixed) for k,panel in panels.items()}
    texts=[r[t] for t in TEXT for r in rows]
    counts,_,vocab,p,vectors=count_table(base,texts)
    for method,code in dictionaries(vocab,p,vectors):
        pooled=pool(counts[-len(texts):],code)
        for k,panel in panels.items():
            text={t:pooled[panel["idx"]+i*len(rows)] for i,t in enumerate(TEXT)}
            text_scores(arrays[k],method,text)
    for k,data in arrays.items():
        write(out/(k+".npz"),data)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         relative_edge_motion=motion,matched={k:len(v["pairs"]) for k,v in arrays.items()}))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("base","src","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    main(a.base,a.src,a.out)

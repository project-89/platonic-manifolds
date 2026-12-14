"""Extract one locked graph query per molecule and normalized text Grams per panel."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import issparse

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import ROOT, SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_multiview.geometry import half, match
from experiments.molecular_2d_multiview.study import graph_queries
from experiments.molecular_2d_subspace.prepare import OLD, norm, TIER
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool, write
from .prepare import ASPECTS, TEXT

HERE = ROOT/"results/molecular_2d_aspects"
FIELDS = dict(fit=ASPECTS,test=TEXT,structure=("cs","ns","chebi","ncit"),
              function=("cf","nf","chebi","ncit"))


def validate(rows):
    keys=[r["key"] for r in rows]
    groups=[r["scaffold"] for r in rows if r["scaffold"]]
    full=[norm(r[k]) for r in rows for k in ("chebi","ncit")]
    if any(len(set(v))!=len(v) for v in (keys,groups,full)):
        raise ValueError("Connectivity, multi-ring scaffold or full text overlap")
    parts={s:{norm(r[k]) for r in rows if r["split"]==s for k in ASPECTS if k in r} for s in FIELDS}
    if parts["fit"]&set.union(*(parts[s] for s in FIELDS if s!="fit")):
        raise ValueError("Passage reuse across fit and evaluation")
    if any(r["l3b"] and r["split"]!="fit" for r in rows):
        raise ValueError("L3B in test")


def main(base,src,out):
    stamp=clean()
    verify(src)
    if digest(src/"manifest.json")!=digest(HERE/"panel/manifest.json"):
        raise ValueError("Panel changed")
    rows=[json.loads(s) for s in (src/"panel.jsonl").read_text().splitlines()]
    validate(rows)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,panel=digest(src/"manifest.json"),
         bath=digest(OLD/"baths/manifest.json"),graph=digest(OLD/"graphs/manifest.json"),
         atlas=SOURCES["spectral_prefix.npz"],design=digest(Path(__file__).with_name("PROTOCOL.md"))))
    idx={s:np.array([i for i,r in enumerate(rows) if r["split"]==s]) for s in FIELDS}
    with np.load(src/"queries.npz") as q:
        live,fixed,motion=graph_queries(base,out,q["j"],q["w"])
        data=dict(live=unit(live.astype(float)),fixed=unit(fixed.astype(float)),
                  fp=q["bits"][:,:256],desc=q["desc"],peak=q["peak"],
                  chembl_peak=np.array([r["chembl_peak"] for r in rows]),
                  cid=np.array([r["cid"] for r in rows]),**idx)
        for name,ids in idx.items():
            if name!="fit":
                pairs=match([rows[i] for i in ids],q["desc"][ids])
                if not np.array_equal(q[name],pairs):
                    raise ValueError("Match drift")
                data["pairs_"+name]=pairs
    texts,spans=[],{}
    for s,fields in FIELDS.items():
        for t in fields:
            spans[s+"_"+t]=slice(len(texts),len(texts)+len(idx[s]))
            texts.extend(rows[i][t] for i in idx[s])
    counts,lens,vocab,p,vectors=count_table(base,texts)
    for k,sl in spans.items():
        data["length_"+k]=lens[sl]
    write(out/"molecules.npz",data)
    for method,code in dictionaries(vocab,p,vectors):
        pooled=pool(counts[-len(texts):],code)
        payload={}
        for k,sl in spans.items():
            v=pooled[sl]
            g=v@v.T
            payload[k]=half(g.toarray() if issparse(g) else g)
        write(out/(method+".npz"),payload)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         relative_edge_motion=motion,counts={k:len(v) for k,v in idx.items()}))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

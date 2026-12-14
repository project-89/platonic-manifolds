"""Evaluate fresh 2D queries with no text access, then construct the fixed target profiles."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.prepare import SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_multiview.study import graph_queries
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool, write
from experiments.molecular_2d_subspace.geometry import half, nuisances
from .inventory import HERE, OLD, TIER
from .prepare import SETS, validate


def main(base,prior,panel,out):
    stamp=clean()
    for folder,pin in ((panel,HERE/"panel"),(prior,OLD/"panel"),(OLD/"raw",OLD/"raw")):
        verify(folder)
        if digest(folder/"manifest.json")!=digest(pin/"manifest.json"):
            raise ValueError("Panel changed")
    rows=[json.loads(t) for t in (panel/"panel.jsonl").read_text().splitlines()]
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,source=digest(panel/"manifest.json"),
         fit=digest(OLD/"raw/manifest.json"),atlas=SOURCES["spectral_prefix.npz"],
         design=digest(Path(__file__).with_name("PROTOCOL.md"))))
    with (np.load(panel/"queries.npz") as q, np.load(prior/"queries.npz") as q0,
          np.load(OLD/"raw/molecules.npz") as previous):
        validate(rows,q["desc"])
        fit=previous["fit"]
        j=np.vstack((q0["j"][fit],q["j"]))
        w=np.vstack((q0["w"][fit],q["w"]))
        live,fixed,motion=graph_queries(base,out,j,w)
        data=dict(fp=q["bits"][:,:256],desc=q["desc"],peak=q["peak"])
        for name,x in (("live",live),("fixed",fixed)):
            coords=unit(x.astype(float))
            if not np.array_equal(coords[:len(fit)],previous[name][fit]):
                raise ValueError("Different gauge or replay drift")
            data[name]=coords[len(fit):]
    texts=[]
    for group in SETS:
        ids=np.array([i for i,r in enumerate(rows) if r["panel"]==group])
        data[group]=ids
        for a in "sf":
            texts.extend(rows[i][a] for i in ids)
    counts,lengths,vocab,p,vectors=count_table(base,texts)
    counts=counts[-len(texts):]
    _,code=next(dictionaries(vocab,p,vectors))
    y=pool(counts,code)
    text={}
    start=0
    for group in SETS:
        for a in "sf":
            sl=slice(start,start+len(data[group]))
            text[group+a]=half(y[sl]@y[sl].T)
            text[group+a+"_lexical"]=nuisances(counts[sl],texts[sl],lengths[sl])
            text[group+a+"_lengths"]=lengths[sl]
            start=sl.stop
    write(out/"molecules.npz",data)
    write(out/"language.npz",text)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         relative_edge_motion_including_fit=motion,fit_replayed=len(fit),test=len(rows)))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

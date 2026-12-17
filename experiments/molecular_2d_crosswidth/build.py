"""Fit wider spectral maps on matched journal samples before fitting any transfer map."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from experiments.molecular_2d_literature import build as l5
from experiments.molecular_2d_matrix.prepare import SOURCES,clean,digest,save
from experiments.molecular_2d_matrix.graph import verify
from .panel import OLD,TIER

GRID = [(r,d) for r in "ab" for d in ("chemistry","general","scrambled")]
WIDTH = 4096
DIMS = (512,1024,2048,3072,4096)


def tag(r,d):
    return f"100{r}_{d}"


def train(src,vocab,out,boundary,r,d):
    start = time.monotonic()
    key = tag(r,d)
    ids,end,freq = l5.articles(src,100,r,d,boundary)
    c = l5.counts(out/"window.so",ids,end)
    del ids
    m = l5.build_shifted_ppmi_win5(c,shift_k=5.)
    del c
    active = np.flatnonzero((m.getnnz(axis=0)>0)|(m.getnnz(axis=1)>0))
    m = m[active][:,active]
    ok = (m.getnnz(axis=0)>0)&(m.getnnz(axis=1)>0)
    print(key,"matrix",m.shape,m.nnz,round(time.monotonic()-start,2),flush=True)
    mt = m.T.tocsr()
    u,s,vt = l5._rand_svd_linop(lambda x:m@x,lambda x:mt@x,*m.shape,rank=WIDTH//2,n_iter=4,seed=42)
    del mt
    if s[-1]<=0 or not np.isfinite(s).all():
        raise ValueError("Singular values")
    # Packing normalizes each row separately. Preserve all evaluation rows,
    # the spectrum and a digest over the full dictionary in active ID order.
    h = sha256()
    take = np.isin(active,vocab)
    keep = []
    for i in range(0,len(active),2048):
        sl = slice(i,i+2048)
        code = l5.pack(u[sl],s,vt[:,sl],WIDTH)
        if not np.isfinite(code).all():
            raise ValueError("Nonfinite token vector")
        h.update(code.tobytes())
        keep.append(code[take[sl]])
    np.savez(out/(key+".npz"),ids=active[take],code=np.vstack(keep),positive=ok[take],freq=freq,singular=s)
    result = dict(tokens=int(freq.sum()),articles=len(end),active=len(active),positive=int(ok.sum()),
                  selected=int(take.sum()),nnz=m.nnz,full_code=h.hexdigest(),ids=sha256(active.tobytes()).hexdigest(),
                  sha256=digest(out/(key+".npz")))
    save(out/(key+".json"),result)
    print(key,"done",round(time.monotonic()-start,1),flush=True)
    return result


def main(src,old,panel,tok,out,workers="2"):
    stamp = clean()
    for root in (src,old,panel):
        verify(root)
    if (digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json") or
        digest(tok)!=SOURCES["gpt2_tokenizer.json"] or
        digest(panel/"manifest.json")!=json.loads((src/"lock.json").read_text())["panel"]):
        raise ValueError("Input changed")
    pmcs,keys = set(),set()
    for arm in l5.KEYS:
        for pmc,h,_ in json.loads((src/(arm+".json")).read_text()):
            if pmc in pmcs or h in keys:
                raise ValueError("Duplicate document")
            pmcs.add(pmc)
            keys.add(h)
    vocab = l5.vocabulary(old,panel,tok)
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,corpus=digest(src/"manifest.json"),grid=GRID,
            width=WIDTH,readouts=DIMS,panel=digest(panel/"manifest.json"),vocabulary=len(vocab)))
    l5.compile_window(out/"window.so")
    boundary = l5.word_starts(tok)
    with ProcessPoolExecutor(int(workers)) as pool:
        jobs = {tag(r,d):pool.submit(train,src,vocab,out,boundary,r,d) for r,d in GRID}
        report = {k:v.result() for k,v in jobs.items()}
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),banks=report))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:6]),*sys.argv[6:])

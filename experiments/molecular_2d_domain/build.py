"""Train spectral ZeroNN dictionaries only. No outcome unblinding."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix

from experiments.build_platonic_atlas_v2 import _rand_svd_linop, build_shifted_ppmi_win5
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import clean, digest, save
from experiments.molecular_2d_zeronn.atlas import pack
from .corpus import GENERAL, TIER, VOCAB

MIX = dict(general=GENERAL, physics=("physics",), chemistry=("chemistry",),
           combined=("chemistry","physics"), organic=("organic",))
SCALES = {"10a":10,"10b":10,"1a":1,"1b":1,"20ab":20}
GRID = [(s,d) for s in SCALES for d in MIX if d!="organic" or SCALES[s]==1]


def segments(src,scale,domain):
    reps = [r for r in scale if r.isalpha()]
    size = SCALES[scale]*10**6//len(reps)//len(MIX[domain])
    for r in reps:
        for site in MIX[domain]:
            with np.load(src/f"{site}_{r}.npz") as z:
                ids = z["token"][:size].astype(np.int32)
                end = z["end"]
                if len(ids)!=size or max(ids)>=VOCAB:
                    raise ValueError("Mismatched token budget")
                yield ids, np.r_[end[end<size],size]


def counts(parts,v=VOCAB):
    total = csr_matrix((v,v),dtype=np.float32)
    freq = np.zeros(v,np.int64)
    for ids,end in parts:
        freq += np.bincount(ids,minlength=v)
        # Mark document ends. Never form a pair across a thread or component boundary.
        doc = np.zeros(len(ids),np.int32)
        doc[end[:-1]]=1
        np.cumsum(doc,out=doc)
        for lag in range(1,6):
            ok = doc[lag:]==doc[:-lag]
            co = csr_matrix((np.ones(ok.sum(),"f"),(ids[:-lag][ok],ids[lag:][ok])),shape=(v,v))
            total += co*np.float32(1/lag)
    return total,freq


def train(src,out,scale,domain):
    start = time.monotonic()
    key = scale+"_"+domain
    c,f = counts(segments(src,scale,domain))
    m = build_shifted_ppmi_win5(c,shift_k=5.)
    del c
    active = np.flatnonzero((m.getnnz(axis=0)>0)|(m.getnnz(axis=1)>0))
    m = m[active][:,active]
    ok = (m.getnnz(axis=0)>0)&(m.getnnz(axis=1)>0)
    print(key,"tokens",f.sum(),"active",len(active),"nnz",m.nnz,flush=True)
    u,s,vt = _rand_svd_linop(lambda x:m@x,lambda x:m.T@x,*m.shape,rank=1024,n_iter=4,seed=42)
    # Store both directional halves. Shorter prefixes are re-normalized at use.
    code = pack(u,s,vt,2048)
    if not np.isfinite(code).all() or s[-1]<=0:
        raise ValueError("Invalid dictionary")
    target = out/(key+".npz")
    np.savez(target,ids=active,code=code,positive=ok,singular=s,freq=f)
    stats = dict(tokens=int(f.sum()),active=len(active),both=int(ok.sum()),
                 nnz=int(m.nnz),sha256=digest(target))
    save(out/(key+".json"),stats)
    print(key,"done",round(time.monotonic()-start,1),flush=True)
    return stats


def main(src,out):
    stamp = clean()
    verify(src)
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,inputs=digest(src/"manifest.json"),grid=GRID))
    with ProcessPoolExecutor(3) as pool:
        jobs = {s+"_"+d:pool.submit(train,src,out,s,d) for s,d in GRID}
        report = {k:v.result() for k,v in jobs.items()}
    save(out/"setup.json",dict(pre_run_bundle_sha256=digest(out/"lock.json"),atlases=report,tier=TIER))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

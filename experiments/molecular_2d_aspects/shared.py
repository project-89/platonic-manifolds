"""Post hoc localization of the strongest direction across four fitted subspaces."""
from pathlib import Path
import sys
import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_subspace.study import write
from .analyze import load_text, TESTS, kernels
from .geometry import (ASPECTS, Basis, corr, profiles, PRIMARY, DESCRIPTORS,
                       SEED, DRAWS, normalized)
from .study import TIER


def common(frames):
    # Maximize mean squared retained projection over unit directions.
    u,d,_=np.linalg.svd(np.column_stack([frames[k] for k in ASPECTS]),full_matrices=False)
    return u[:,0],d[:2]**2/len(ASPECTS)


def localize(x,d,basis,frames,t):
    fi,te=d["fit"],d["test"]
    u,scores=common(frames)
    z=x-basis.mean
    q=z@u
    train=corr(q[fi,None],d["desc"][fi])[0]
    j=int(np.argmax(abs(train)))
    sign=1. if train[j]>=0 else -1.
    pc=basis.right[:,0]
    held=corr(q[te,None],d["desc"][te])[0]
    associations={k:dict(fit=float(sign*a),test=float(sign*b))
                  for k,a,b in zip(DESCRIPTORS,train,held)}
    alignment={k:float(np.linalg.norm(v.T@u)**2) for k,v in frames.items()}
    tests={}
    for name in TESTS:
        ids=d[name]
        g=z[ids]@z[ids].T
        shared=np.outer(q[ids],q[ids])
        views=dict(full=g,single=shared,residual=g-shared)
        tests[name]={k:{a:float(normalized(v)@p) for a,p in profiles(t[name]).items()}
                     for k,v in views.items()}
    return sign*u,dict(projection=alignment,leading=float(scores[0]),second=float(scores[1]),
                       pc1_cosine=float(abs(u@pc)),descriptor=DESCRIPTORS[j],
                       associations=associations,views=tests)


def main(raw,out):
    verify(raw)
    out.mkdir()
    with np.load(raw/"molecules.npz") as f:
        d=dict(f)
    atlas=load_text(raw,"atlas",d)
    results={}
    arrays={}
    for method in ("atlas","counts","fixed","fp"):
        x=kernels(d["fp"])[0] if method=="fp" else d["fixed" if method=="fixed" else "live"]
        basis=Basis(x[d["fit"]])
        fit=load_text(raw,"counts",d)["fit"] if method=="counts" else atlas["fit"]
        frames=basis.frames(fit,PRIMARY)
        arrays[method],results[method]=localize(x,d,basis,frames,atlas)
        if method=="atlas":
            rng=np.random.default_rng(SEED)
            scores=[]
            for _ in range(DRAWS):
                order=rng.permutation(len(d["fit"]))
                scores.append(common(basis.frames(fit,PRIMARY,order))[1][0])
            arrays["reference"]=np.array(scores)
    write(out/"common.npz",arrays)
    save(out/"common.json",dict(tier=TIER,scope="Post hoc, descriptive only",
         inputs=digest(raw/"manifest.json"),routes=results,
         shuffled=np.quantile(arrays["reference"],[.05,.5,.95]).tolist()))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

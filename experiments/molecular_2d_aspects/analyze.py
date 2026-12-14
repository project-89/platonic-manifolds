"""Recompute the entire comparison from the archived per-molecule tables."""
from pathlib import Path
import sys
import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_multiview.geometry import expand
from experiments.molecular_2d_subspace.study import write
from .study import FIELDS,TIER
from .geometry import (ASPECTS, PRIMARY, RANKS, SEED, DRAWS, Basis, agreement, profiles,
                       compare, project, transfer, associations)

TESTS=tuple(s for s in FIELDS if s!="fit")
METHODS=("atlas","counts")+tuple(f+str(i) for f in ("gaussian","permute") for i in range(8))


def load_text(raw,method,data):
    with np.load(raw/(method+".npz")) as f:
        return {s:{t:expand(f[s+"_"+t],len(data[s])) for t in fields} for s,fields in FIELDS.items()}


def describe(text,physical,pairs):
    result={}
    for key,ids in (("cka",None),("matched",pairs)):
        t=profiles(text,ids)
        x=profiles(physical,ids)
        same=agreement(t)
        result[key]=dict(text=same,
            links={m:{a:float(p@v) for a,v in t.items()} for m,p in x.items()})
    result["bound"]={k:float(np.sqrt((1+v)/2)) for k,v in result["cka"]["text"].items()
                     if k in ("cs_ns","cf_nf","chebi_ncit")}
    return result


def drop_one(text):
    n=len(text["cs"])
    vals=[]
    for i in range(n):
        keep=np.arange(n)!=i
        vals.append(agreement(profiles({k:g[keep][:,keep] for k,g in text.items()})))
    return {k:np.array([r[k] for r in vals]) for k in vals[0]}


def kernels(fp):
    x=np.unpackbits(fp,axis=1).astype(float)
    a=x@x.T
    c=np.diag(a)
    return unit(x),a/(c[:,None]+c[None,:]-a)


def assess(x,basis,frames,targets,data,ranks):
    z=project(x-basis.mean,frames)
    scores={}
    for k in ranks:
        row=dict(overlap=compare(frames,k))
        for s in TESTS:
            p={a:v[data[s]] for a,v in z.items()}
            row[s]=transfer(p,targets[s],k)
            if k==PRIMARY:
                row[s+"_matched"]=transfer(p,targets[s+"_matched"],k,data["pairs_"+s])
        scores[str(k)]=row
    return scores,z


def shuffled(basis,fit,x,targets,data):
    rng=np.random.default_rng(SEED)
    out={}
    for _ in range(DRAWS):
        order=rng.permutation(len(data["fit"]))
        frames=basis.frames(fit,PRIMARY,order)
        z=project(x-basis.mean,frames)
        for a,v in compare(frames,PRIMARY).items():
            out.setdefault("overlap_"+a,[]).append(v)
        for s in TESTS:
            t=transfer({a:v[data[s]] for a,v in z.items()},targets[s],PRIMARY)
            for a,v in t.items():
                out.setdefault(s+"_"+a,[]).append(v if a.startswith("gain") else v["mean"])
    return {a:np.array(v) for a,v in out.items()}


def support(d,tan,s):
    idx=d[s]
    past=np.maximum(d["peak"][idx],d["chembl_peak"][idx])
    cross=tan[np.ix_(idx,d["fit"])].max(1)
    return dict(size=len(idx),pairs=len(d["pairs_"+s]),
                past_matrix_l3a_or_chembl_ge_40=int((past>=.4).sum()),
                closest_fit=float(cross.max()),fit_ge_40=int((cross>=.4).sum()),
                median_tokens={a:float(np.median(d["length_"+s+"_"+a])) for a in FIELDS[s]})


def main(raw,out):
    verify(raw)
    out.mkdir()
    with np.load(raw/"molecules.npz") as f:
        d=dict(f)
    if not all(np.isfinite(x).all() for x in d.values()):
        raise ValueError("Nonfinite input")
    if len(np.unique(d["cid"]))!=len(d["cid"]) or not np.array_equal(
            np.sort(np.concatenate([d[s] for s in FIELDS])),np.arange(len(d["cid"]))):
        raise ValueError("Partition")
    fi,te=d["fit"],d["test"]
    x=d["live"]
    fp,tan=kernels(d["fp"])
    molecules=dict(live=x,fixed=d["fixed"],fp=fp)
    kernels_all={a:v@v.T for a,v in molecules.items()}
    kernels_all["tanimoto"]=tan
    physical={s:{k:g[np.ix_(d[s],d[s])] for k,g in kernels_all.items()} for s in TESTS}
    support_stats={s:support(d,tan,s) for s in TESTS}
    texts={m:load_text(raw,m,d) for m in METHODS}
    direct={m:{s:describe(t[s],physical[s],d["pairs_"+s]) for s in TESTS} for m,t in texts.items()}
    atlas=texts["atlas"]
    influence=drop_one(atlas["test"])
    write(out/"influence.npz",influence)
    ranges={a:[float(v.min()),float(v.max())] for a,v in influence.items()}
    targets={s:profiles(atlas[s]) for s in TESTS}
    targets.update({s+"_matched":profiles(atlas[s],d["pairs_"+s]) for s in TESTS})
    bases={a:Basis(v[fi]) for a,v in molecules.items()}
    fits={}
    directions={"mean":bases["live"].mean}
    for route in METHODS+("fixed","fp"):
        key=route if route in ("fixed","fp") else "live"
        basis=bases[key]
        text=texts["atlas" if key!="live" else route]["fit"]
        ranks=RANKS if route in ("atlas","counts","fixed","fp") else (PRIMARY,)
        frames={}
        for a in ASPECTS:
            frames[a],values=basis.directions(text[a],max(ranks))
            if route=="atlas":
                directions[a]=frames[a]
                directions[a+"_singular"]=values
        fits[route],z=assess(molecules[key],basis,frames,targets,d,ranks)
        if route=="atlas":
            axes=associations({k:v[fi] for k,v in z.items()},{k:v[te] for k,v in z.items()},
                              d["desc"][fi],d["desc"][te],targets["test"])
    write(out/"directions.npz",directions)
    null=shuffled(bases["live"],atlas["fit"],x,targets,d)
    write(out/"shuffles.npz",null)
    spans={a:np.quantile(v,[.05,.5,.95]).tolist() for a,v in null.items()}
    save(out/"summary.json",dict(tier=TIER,decision="HOLD",primary=PRIMARY,
         inputs=digest(raw/"manifest.json"),cohorts=support_stats,
         direct=direct,influence=ranges,transfer=fits,axes=axes,shuffled=spans))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

"""Extract held-out coordinates from locked inputs. No scores used to choose axes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from experiments.molecular_2d_matrix.graph import verify, operators
from experiments.molecular_2d_matrix.insertion import diagonalize, embed, settle
from experiments.molecular_2d_matrix.prepare import ROOT, SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.solver import compile_ops, Ops
from experiments.molecular_2d_matrix.views import unit
from .geometry import fit, normalized, nuisances, RANKS
from .prepare import N, OLD, SEED, SIZE, TASKS, TIER, norm

HERE = ROOT/"results/molecular_2d_subspace"
FAMILIES = ("gaussian","permute")
COPIES = 8


def molecular(base, queries, out):
    tag = "n100000d512"
    path = base/"baths"/(tag+".json")
    if digest(path)!=json.loads((OLD/"baths/manifest.json").read_bytes())[path.name]:
        raise ValueError("Bath diagnostics")
    state = json.loads(path.read_bytes())
    if digest(path.with_suffix(".npy"))!=state["sha256"]:
        raise ValueError("Anchor state")
    z,e = diagonalize(np.load(path.with_suffix(".npy")),state["trace"][-1]["gamma"])
    with np.load(base/"graphs/g100000.npz") as g:
        j = np.vstack((g["j"],queries["j"]))
        w = np.vstack((g["w"],queries["w"]))
    _,cross = operators(j,w,N)
    compile_ops(out/"ops.so")
    ops = Ops(out/"ops.so")
    q = slice(-len(queries["j"]),None)
    live, fixed, motion = settle(z,j[q],cross[q],e,ops)
    bounds = json.loads((base/"input/bounds.json").read_bytes())
    refs = {}
    for t in ("iupac","prose"):
        tr = slice(*bounds[t+"_train"])
        refs[t] = embed(z,j[tr],cross[tr],e,ops)
    return refs,live,fixed,motion


def count_table(base, texts):
    tok = Tokenizer.from_file(str(base/"gpt2_tokenizer.json"))
    new = [r.ids for r in tok.encode_batch([" "+t for t in texts],add_special_tokens=False)]
    lens = np.array(list(map(len,new)))
    with np.load(base/"input/tokens.npz") as old:
        ids = np.concatenate([old["keys"], *new])
        offsets = np.r_[old["offsets"],len(old["keys"])+np.cumsum(lens)]
    with np.load(base/"spectral_prefix.npz") as arch:
        p, vectors = arch["p1"], arch["z_spec_d1024"].astype(float)
    vocab, ix = np.unique(ids,return_inverse=True)
    weights = 1e-4/(1e-4+p[ids])
    counts = csr_matrix((weights.astype(float),ix,offsets),shape=(len(offsets)-1,len(vocab)))
    counts.sum_duplicates()
    lengths = np.sqrt(np.asarray(counts.multiply(counts).sum(1)).ravel())
    if np.min(lengths)<=0:
        raise ValueError("Empty word count")
    counts = counts.multiply(1/lengths[:,None]).tocsr()
    return counts,lens,vocab,p,vectors


def dictionaries(vocab,p,vectors):
    halves = np.hsplit(vectors,2)
    good = np.where(np.logical_and.reduce([np.linalg.norm(u,axis=1)>1e-15 for u in halves]))[0]
    if not np.isin(vocab,good).all():
        raise ValueError("Unusable atlas token")
    atlas = np.zeros_like(vectors)
    atlas[good] = np.hstack([unit(h[good]) for h in halves])/np.sqrt(2)
    yield "atlas",atlas[vocab]
    yield "counts",None
    ordered = good[np.argsort(p[good],kind="stable")]
    for i in range(COPIES):
        rng = np.random.default_rng(SEED+i)
        # Index a fixed full-vocabulary codebook, even when a token only occurs at test.
        yield f"gaussian{i}",unit(rng.standard_normal(atlas.shape)[vocab])
        rng = np.random.default_rng(SEED+100+i)
        mapping = np.arange(len(p))
        for k in range(0,len(ordered),256):
            ids = ordered[k:k+256]
            mapping[ids] = rng.permutation(ids)
        yield f"permute{i}",atlas[mapping[vocab]]


def pool(counts,dictionary):
    if dictionary is None:
        return counts
    out = np.empty((counts.shape[0],dictionary.shape[1]),float)
    for j in range(0,len(out),4096):
        sl = slice(j,j+4096)
        out[sl] = unit(counts[sl]@dictionary)
    return out


def write(dest, payload):
    with dest.open("xb") as stream:
        np.savez(stream,**payload)


def validate(base,panels):
    for name,pin in SOURCES.items():
        if digest(base/name)!=pin:
            raise ValueError(name)
    verify(base/"input")
    verify(panels)
    if digest(base/"input/manifest.json")!=digest(OLD/"input/manifest.json"):
        raise ValueError("Old split")
    if digest(panels/"manifest.json")!=digest(HERE/"panels/manifest.json"):
        raise ValueError("Fresh split")
    if digest(base/"graphs/g100000.npz")!=json.loads((OLD/"graphs/manifest.json").read_bytes())["g100000.npz"]:
        raise ValueError("Graph")
    rows = [json.loads(r) for r in (panels/"queries.jsonl").read_text().splitlines()]
    old = [json.loads(r) for r in (base/"input/cohort.jsonl").read_text().splitlines()]
    if len(rows)!=2*SIZE*len(TASKS):
        raise ValueError("Panel size")
    for key in (lambda r:r[3],lambda r:r[4],lambda r:norm(r[2])):
        vals = set(map(key,rows))
        if len(vals)!=len(rows) or "" in vals or vals.intersection(map(key,old)):
            raise ValueError("Overlap")
    with np.load(panels/"queries.npz") as z:
        if max(z["peak"].max(),z["secondary"].max())>=.4:
            raise ValueError("ECFP4 overlap")
    return [r[2] for r in rows]


def main(base,panels,out):
    stamp = clean()
    texts = validate(base,panels)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,
         panels=digest(panels/"manifest.json"),sources=SOURCES,
         protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
         history={k:digest(OLD/k/"manifest.json") for k in ("input","graphs","baths")}))
    with np.load(panels/"queries.npz") as q:
        refs,live,fixed,motion = molecular(base,q,out)
        desc = q["descriptors"]
    bounds = json.loads((base/"input/bounds.json").read_bytes())
    counts,lengths,vocab,p,vectors = count_table(base,texts)
    query = counts[-len(texts):]
    split = {}
    for i in range(2*len(TASKS)):
        sl = slice(i*SIZE,(i+1)*SIZE)
        strata = ((desc[sl,9]>20)*4+(desc[sl,6]>0)*2+(lengths[sl]>np.median(lengths[sl])))
        split[str(i)] = dict(x=normalized(live[sl].astype(float)@live[sl].astype(float).T),
                             static=normalized(fixed[sl].astype(float)@fixed[sl].astype(float).T),
                             nuisance=nuisances(query[sl],texts[sl],lengths[sl]),strata=strata)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         edge_motion=motion,paired={k:len(v) for k,v in refs.items()},active_tokens=len(vocab)))
    for name,dictionary in dictionaries(vocab,p,vectors):
        start = time.monotonic()
        for task,sl in [("prose",slice(0,4*SIZE)),("iupac",slice(4*SIZE,6*SIZE))]:
            y = pool(counts[slice(*bounds[task+"_train"])],dictionary)
            test = pool(query[sl],dictionary)
            for i in range(sl.start//SIZE,sl.stop//SIZE):
                offset = i*SIZE-sl.start
                v = test[offset:offset+SIZE]
                g = v@v.T
                split[str(i)][name] = normalized(g.toarray() if dictionary is None else g)
            args = (refs[task],y,live[sl],fixed[sl],test,max(RANKS))
            arrays = fit(*args)
            write(out/(task+"_"+name+".npz"),arrays)
            if name=="atlas":
                order = np.random.default_rng(SEED+200).permutation(len(y))
                write(out/(task+"_shuffled.npz"),fit(*args,shuffle=order))
        print(name,round(time.monotonic()-start,2),flush=True)
    for i,arrays in split.items():
        write(out/("native"+i+".npz"),arrays)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())
                              if p.suffix in (".npz",".json")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for label in ("base","panels","out"):
        parser.add_argument(label,type=Path)
    a=parser.parse_args()
    main(a.base,a.panels,a.out)

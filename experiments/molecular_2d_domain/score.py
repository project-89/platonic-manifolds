"""Out-of-sample geometry, structure-to-text retrieval and change of source."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
import tokenizers
from tokenizers import Tokenizer

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.views import chart, rotate, unit
from experiments.molecular_2d_subspace.geometry import normalized, nuisances, span, residual
from .corpus import HERE, SEED, TIER, VOCAB
from .build import GRID, SCALES

DIMS = (256,512,1024,2048)
PANELS = ("english_a","english_b","origin_a","origin_b","name_a","name_b")
CROSS = ("to_ncit","to_chebi")
FIELDS = ("ahead","tied","cosine","local_ahead","local_tied")
VIEWS = ("live","fixed","shuffle")
CACHE = {}


def rows(x):
    n = np.linalg.norm(x,axis=1,keepdims=True)
    return x/np.where(n>0,n,1)


def rank(pred,target,near):
    sim = pred.astype(float)@target.astype(float).T
    true = np.diag(sim)
    delta = sim-true[:,None]
    local = np.take_along_axis(delta,near,axis=1)
    return np.column_stack(((delta>1e-10).sum(1),(abs(delta)<=1e-10).sum(1),true,
                            (local>1e-10).sum(1),(abs(local)<=1e-10).sum(1)))


def physical_chart(x,live,fixed,k):
    a,b,_,r = chart(x,np.vstack([live,fixed]),k)
    if r<k:
        raise ValueError("Molecular rank below target")
    q,f = np.vsplit(unit(b),2)
    return unit(a),q,f


def text_chart(t,y,k):
    if min(t.shape)<=1024:
        return chart(t,y,k)
    # The same training PCA as 06A. Compute only the required leading eigenpairs.
    mean = t.mean(0,dtype=float)
    a = t-mean
    q = y-mean
    dual = a.shape[0]<a.shape[1]
    g = a@a.T if dual else a.T@a
    vals,basis = eigsh(g,k=k,which="LA",v0=np.random.default_rng(SEED).standard_normal(len(g)),tol=1e-12)
    if vals[0]<=vals[-1]*1e-12:
        raise ValueError("Insufficient text rank")
    if dual:
        basis = a.T@(basis/np.sqrt(vals))
    basis = basis[:,::-1]
    return (a@basis).astype("f"),(q@basis).astype("f"),np.linalg.norm(q,axis=1,keepdims=True),k


def project(x,t,y,k):
    train,q,fixed = x
    a,b,n,r = text_chart(t,y,k)
    if r<k or np.any(n<=1e-14):
        raise ValueError(("Text rank or centering",r,k))
    a = unit(a)
    order = np.random.default_rng(SEED+len(a)).permutation(len(a))
    rot,_ = rotate(train,a)
    wrong,_ = rotate(train,a[order])
    return (q@rot,fixed@rot,q@wrong),b/n


def coverage(f):
    with np.load(f) as z:
        valid = z["positive"].copy()
        for h in np.hsplit(z["code"],2):
            valid &= np.any(h[:,:128]!=0,axis=1)
        ok = np.zeros(VOCAB,bool)
        ok[z["ids"][valid]] = True
        return ok,z["freq"]


def masks(banks):
    allowed = {}
    freq = np.zeros(VOCAB)
    for size,d in GRID:
        tag = size+"_"+d
        allowed[tag],f = coverage(banks/(tag+".npz"))
        if size=="20ab" and d!="combined":
            freq += f
    shared = {n:np.logical_and.reduce([allowed[s+"_"+d] for s,d in GRID if SCALES[s]==n])
              for n in set(SCALES.values())}
    return allowed,shared,np.logical_and.reduce(list(shared.values())),(freq+.5)/(freq.sum()+.5*VOCAB)


def adjacency(d):
    z = (d-d.mean(0))/np.maximum(d.std(0),1e-10)
    dist = cdist(z,z)
    np.fill_diagonal(dist,np.inf)
    return np.column_stack([np.arange(len(z)),np.argsort(dist,kind="stable")[:,:5]])


def prepare(src,tok,p):
    text = json.loads((src/"texts.json").read_bytes())
    parts,strings = {},[]
    for key,lines in text.items():
        parts[key] = np.arange(len(strings),len(strings)+len(lines))
        strings.extend(lines)
    enc = Tokenizer.from_file(str(tok)).encode_batch([" "+s for s in strings],add_special_tokens=False)
    lens = np.array([len(r.ids) for r in enc])
    ids = np.concatenate([r.ids for r in enc])
    vocab,ix = np.unique(ids,return_inverse=True)
    cnt = csr_matrix((np.ones(len(ids)),ix,np.r_[0,lens.cumsum()]),shape=(len(lens),len(vocab)))
    cnt.sum_duplicates()
    mat = cnt.multiply(1e-4/(1e-4+p[vocab])).tocsr()
    mat = mat.multiply(1/np.sqrt(mat.multiply(mat).sum(1).A)).tocsr()
    with np.load(src/"physical.npz") as a:
        x = {k:physical_chart(a[k],a["live"][sl],a["fixed"][sl],128)
             for k,sl in [("prose",slice(1024)),("iupac",slice(1024,None))]}
        x["change"] = physical_chart(a["paired"][:138],a["paired"][138:],a["paired_fixed"][138:],32)
        live = unit(a["live"].astype(float))
        desc = a["desc"]
        aux = a["paired"][138:]
    metrics = {}
    for i,name in enumerate(PANELS+CROSS):
        if i<6:
            sl = slice(256*i,256*(i+1))
            test = parts["query"][sl]
            u,near = live[sl],adjacency(desc[sl])
        else:
            test = parts[name[3:]][138:]
            u = aux
            # Cross-source readout has no local restriction.
            near = np.tile(np.arange(len(u)),(len(u),1))
        basis = span(nuisances(mat[test],[strings[t] for t in test],lens[test]))
        g = normalized(u@u.T)
        metrics[name] = test,near,g,basis,residual(g,basis)
    return vocab,cnt,mat,parts,x,metrics


def evaluate(cache,mask,dictionary):
    vocab,cnt,mat,parts,x,metrics = cache
    support = mask[vocab]
    mass = np.asarray(cnt@support.astype(float))
    length = cnt.sum(1).A1
    weighted = mat[:,support]
    if dictionary is None:
        y = rows(weighted.toarray())
    else:
        y = rows(weighted@dictionary)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite pooled vector")
    result = {"empty":int(np.sum(~np.any(y,axis=1))),"support":int(support.sum())}
    payload = {}
    for field,ref,panels,k in (("prose","prose",PANELS[:4],128),
                               ("iupac","iupac",PANELS[4:],128),
                               ("change","chebi",CROSS[:1],32),
                               ("change","ncit",CROSS[1:],32)):
        train = parts[ref][:138] if field=="change" else parts[ref]
        queries = np.concatenate([metrics[key][0] for key in panels])
        predictions,targets = project(x[field],y[train],y[queries],k)
        off = 0
        for key in panels:
            test,near,physical,basis,adj = metrics[key]
            sl = slice(off,off+len(test))
            off = sl.stop
            raw = normalized(y[test]@y[test].T)
            # Add the exact masked weighted-count direction to the full L3A span.
            lexical = weighted[test]
            norm = np.sqrt(lexical.multiply(lexical).sum(1).A1)
            norm[norm==0] = 1
            lex = normalized((lexical@lexical.T).toarray()/norm[:,None]/norm[None,:])
            extra = residual(lex,basis)
            joint = adj.copy()
            if np.linalg.norm(extra)>1e-10:
                joint -= extra*((adj@extra)/(extra@extra))
            result[key] = dict(cka=float(physical@raw),adjusted=float(adj@raw),
                               masked_residual=float(joint@raw),count_cka=float(physical@lex),
                               coverage=float(mass[test].sum()/length[test].sum()))
            payload[key] = np.stack([rank(v[sl],targets[sl],near) for v in predictions])
            if not np.isfinite(payload[key]).all():
                raise ValueError("Nonfinite rank")
    for source,target in (("chebi","ncit"),("ncit","chebi")):
        src = y[parts[source][138:]]
        dst = y[parts[target][138:]]
        payload["text_to_"+target] = rank(src,dst,metrics["to_"+target][1])[:,:3]
    return result,payload


def table(code,dim):
    return np.hstack([unit(h[:,:dim//2].astype(float)) for h in np.hsplit(code,2)])/np.sqrt(2)


def init(src,tok,v):
    global CACHE
    allowed,shared,ladder,p = v
    CACHE = allowed,shared,ladder,prepare(src,tok,p)


def score_group(banks,out,size,domain):
    start = time.monotonic()
    allowed,shared,ladder,cache = CACHE
    vocab = cache[0]
    tag = size+"_"+domain
    report,payload = {},{}

    def add(label,mask,code):
        result,data = evaluate(cache,mask,code)
        report[label] = result
        payload.update({label+"/"+k:a for k,a in data.items()})

    if size=="control":
        mask = shared[10]
        if domain=="counts":
            add("common_1024",mask,None)
        else:
            rng = np.random.default_rng(SEED)
            add("common_1024",mask,unit(rng.standard_normal((mask[vocab].sum(),1024))))
    else:
        with np.load(banks/(tag+".npz")) as z:
            pos = np.full(VOCAB,-1)
            pos[z["ids"]] = np.arange(len(z["ids"]))
            code = z["code"]
            freq = z["freq"]
        for label,mask in (("native",allowed[tag]),("common",shared[SCALES[size]]),("ladder",ladder)):
            if (mask & ~allowed[tag]).any():
                raise ValueError("Unsupported token")
            sub = code[pos[vocab[mask[vocab]]]]
            for dim in DIMS if label!="ladder" else (1024,):
                add(f"{label}_{dim}",mask,table(sub,dim))
        if domain=="chemistry" and SCALES[size]==10:
            mask = shared[10]
            ordered = np.flatnonzero(mask)
            ordered = ordered[np.argsort(freq[ordered],kind="stable")]
            for i in range(8):
                rng = np.random.default_rng(SEED+100+i)
                swap = np.arange(VOCAB)
                for j in range(0,len(ordered),256):
                    block = ordered[j:j+256]
                    swap[block] = rng.permutation(block)
                add(f"permuted_{i}",mask,table(code[pos[swap[vocab[mask[vocab]]]]],1024))
    np.savez_compressed(out/(tag+".npz"),**payload)
    save(out/(tag+".json"),report)
    print(tag,"done",round(time.monotonic()-start,1),flush=True)


def main(src,banks,tok,out):
    stamp = clean()
    verify(src)
    verify(banks)
    if digest(tok)!=SOURCES["gpt2_tokenizer.json"] or digest(src/"manifest.json")!=json.loads(
            (banks/"lock.json").read_text())["inputs"]:
        raise ValueError("Inputs changed")
    out.mkdir()
    grid = GRID+[("control","gaussian"),("control","counts")]
    lock = dict(commit=stamp,tier=TIER,protocol=digest(HERE/"PROTOCOL.md"),
                inputs=digest(src/"manifest.json"),banks=digest(banks/"manifest.json"),
                views=VIEWS,fields=FIELDS,grid=grid,python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,tokenizers=tokenizers.__version__)
    save(out/"lock.json",lock)
    v = masks(banks)
    save(out/"setup.json",dict(pre_run_bundle_sha256=digest(out/"lock.json"),tier=TIER,
         shared={str(n):int(mask.sum()) for n,mask in v[1].items()},ladder=int(v[2].sum())))
    with ProcessPoolExecutor(2,initializer=init,initargs=(src,tok,v)) as pool:
        jobs = [pool.submit(score_group,banks,out,s,d) for s,d in grid]
        for job in jobs:
            job.result()
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

"""Same-cohort profile comparisons and within-pair swap statistics."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from experiments.molecular_2d_subspace.geometry import half, normalized, holm
from .prepare import SEED

VIEWS = ("structure","name","chebi","ncit","properties")
PAIRS = tuple(combinations(VIEWS,2))
LINKS = (("structure","chebi"),("structure","ncit"),("chebi","ncit"))
TEXT = VIEWS[1:4]
DRAWS = 4095


def match(rows,desc):
    bins=defaultdict(list)
    for i,r in enumerate(rows):
        bins[min(3,r["rings"]),int(desc[i,6]>0),r["nitrogen"]].append(i)
    pairs=[]
    for group in sorted(bins):
        ids=sorted(bins[group],key=lambda i:(desc[i,9],rows[i]["cid"]))
        k=0
        while k+1<len(ids):
            a,b=ids[k:k+2]
            if desc[b,9]-desc[a,9]<=4:
                pairs.append((a,b))
                k+=2
            else:
                k+=1
    return np.asarray(pairs,dtype=int).reshape(-1,2)


def expand(v,n):
    out=np.eye(n)
    i,j=np.triu_indices(n,1)
    if len(v)!=len(i) or not np.isfinite(v).all():
        raise ValueError("Malformed Gram")
    out[i,j]=out[j,i]=v
    return out


def matched(g,pairs):
    a,b=pairs.T
    diff=g[np.ix_(a,a)]+g[np.ix_(b,b)]-g[np.ix_(a,b)]-g[np.ix_(b,a)]
    v=half(diff)
    if np.linalg.norm(v)<=1e-12:
        raise ValueError("Degenerate matched geometry")
    return v/np.linalg.norm(v)


def profiles(arrays,method):
    n=len(arrays["cid"])
    pairs=arrays["pairs"]
    raw,contrast={},{}
    for k in VIEWS:
        if k in TEXT:
            tag=method if method not in ("fixed","fingerprint") else "atlas"
            key=tag+"_"+k
        else:
            key=method if k=="structure" and method in ("fixed","fingerprint") else k
        gram=expand(arrays[key],n)
        raw[k]=normalized(gram)
        contrast[k]=matched(gram,pairs)
    return raw,contrast


def swap_null(edges,signs):
    # Every endpoint shared by several off-diagonal terms must receive the same sign.
    n=signs.shape[1]
    i,j=np.triu_indices(n,1)
    a=np.zeros((n,n))
    a[i,j]=edges
    return ((signs@a)*signs).sum(1)


def contrasts(proj):
    molecules,counts=proj["atlas"],proj["counts"]
    keys,edges=[],[]
    for a,b in PAIRS:
        keys.append(a+"-"+b)
        edges.append(molecules[a]*molecules[b])
    for a,b in LINKS:
        keys.append(a+"-"+b+"-over-counts")
        edges.append(molecules[a]*molecules[b]-counts[a]*counts[b])
    return keys,edges


def test(proj,n,primary):
    keys,edges=contrasts(proj)
    signs=np.random.default_rng(SEED+(1 if primary else 2)).choice([-1.,1.],(DRAWS,n))
    null=np.column_stack([swap_null(e,signs) for e in edges])
    observed=np.array([np.sum(e) for e in edges])
    p=(1+(null>=observed-1e-12).sum(0))/(DRAWS+1)
    results={k:dict(value=float(v),p=float(raw),adjusted=float(adj))
             for k,v,raw,adj in zip(keys,observed,p,holm(p))}
    return results,null


def agreement(raw):
    a,b,c=(float(raw[u]@raw[v]) for u,v in LINKS)
    ceiling=float(np.sqrt((1+c)/2))
    if abs(a+b)>2*ceiling+1e-10 or (c-a*b)**2>(1-a*a)*(1-b*b)+1e-10:
        raise ArithmeticError("Inconsistent common-profile agreement")
    return dict(mean_structure=(a+b)/2,mean_ceiling=ceiling,
                text_agreement=c,necessary_90=bool(c>=.62),actual_90=bool(min(a,b)>=.90))


def summarize(arrays,primary):
    methods=["atlas","fixed","fingerprint","counts"]+[
        family+str(i) for family in ("gaussian","permute") for i in range(8)]
    methods=[m for m in methods if m in ("fixed","fingerprint") or m+"_name" in arrays]
    n=len(arrays["pairs"])
    stats,proj={},{}
    for method in methods:
        raw,shift=profiles(arrays,method)
        stats[method]={u+"-"+v:dict(cka=float(raw[u]@raw[v]),matched=float(shift[u]@shift[v]))
                       for u,v in PAIRS}
        if method in ("atlas","counts"):
            proj[method]=shift
        if method=="atlas":
            bound=agreement(raw)
    results,null=test(proj,n,primary)
    required=[a+"-"+b+suffix for a,b in LINKS for suffix in ("","-over-counts")]
    screen=primary and n>=16 and all(results[k]["value"]>0 and results[k]["adjusted"]<=.05
                                     for k in required)
    direct={}
    for method in ("atlas","counts"):
        for u,v in combinations(TEXT,2):
            name=method+"_"+u+"_"+v
            scores=arrays[name]
            if scores.shape!=(2*n,2) or not np.isfinite(scores).all():
                raise ValueError("Cross-text score shape")
            same,wrong=scores.mean(0)
            direct[name]=dict(same=float(same),wrong=float(wrong),gap=float(same-wrong))
    return dict(size=len(arrays["cid"]),pairs=n,bound=bound,
                screen=screen if primary else None,
                joint=screen and bound["actual_90"] if primary else None,
                direct=direct,views=stats,tests=results),null

"""Build two scaffold-disjoint replications per destination source before fitting."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from experiments.molecular_2d_aspects.prepare import curate
from experiments.molecular_2d_matrix.prepare import ROOT, clean, features, digest, save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_multiview.prepare import words
from experiments.molecular_2d_subspace.prepare import N, external
from .inventory import HERE, TIER, exclusions

CUTS=Path(__file__).with_name("curation.json")
SEED=891272
SETS=("nA","nB","cA","cB")
LIMITS=np.array([2,5,1,25,np.log(2.5),np.log(2.5)])


def differences(desc,lengths):
    if np.min(lengths)<=0:
        raise ValueError("Empty passage")
    return np.column_stack([desc[:,[14,9,6,2]],np.log(lengths)])


def matching(x):
    # Solve for maximum cardinality, then minimum sum of scaled squared gaps.
    n=len(x)
    i,j=np.triu_indices(n,1)
    diff=np.abs(x[i]-x[j])/LIMITS
    ok=np.all(diff<=1+1e-12,axis=1)&((x[i,2]>0)==(x[j,2]>0))
    i,j=i[ok],j[ok]
    edges=np.arange(len(i))
    incidence=csc_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[edges,edges])),shape=(n,len(i)))
    loss=(diff[ok]**2).sum(1)
    objective=loss-(6*n+1)
    sol=milp(objective,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(incidence,0,1),
             options=dict(mip_rel_gap=0.0))
    if not sol.success:
        raise RuntimeError(sol.message)
    chosen=sol.x>.5
    pairs=np.column_stack([i[chosen],j[chosen]])
    if len(np.unique(pairs))!=pairs.size:
        raise ValueError("Repeated molecule")
    return pairs


def lexical(text):
    return " ".join(words(text))


def select(src,frozen):
    keys,scaffolds,old=frozen
    seen={lexical(t) for t in old}
    rules=json.loads(CUTS.read_bytes())
    counts=Counter()
    selected=[]
    # Reserve the scarcer NCIt targets first, then exclude them from ChEBI.
    for k in ("n","c"):
        inventory=json.loads((src/(k+".json")).read_bytes())
        rows=[]
        for rid,key,scaf,s,f,body,sm in inventory:
            fields=curate([s,f],rules[k][str(rid)],("s","f"))
            if not fields:
                counts[k+"_rejected"]+=1
                continue
            new={lexical(t) for t in (fields["s"],fields["f"],body)}
            if (not scaf or scaf in scaffolds or key in keys or "" in new or len(new)<3 or seen&new):
                counts[k+"_duplicate"]+=1
                continue
            keys.add(key)
            scaffolds.add(scaf)
            seen.update(new)
            rows.append(dict(source=k,id=rid,key=key,scaffold=scaf,smiles=sm,**fields))
        counts[k+"_eligible"]=len(rows)
        d=np.stack([features((str(r["id"]),r["smiles"],"",r["key"]))[1] for r in rows])
        length=np.array([[len(r[a]) for a in ("s","f")] for r in rows])
        pairs=matching(differences(d,length))
        rng=np.random.default_rng(SEED+int(k=="c"))
        for j,indices in enumerate(rng.permutation(pairs)):
            panel=k+"AB"[j%2]
            counts[panel]+=1
            for idx in indices:
                selected.append(dict(panel=panel,**rows[idx]))
        counts[k+"_unmatched"]=len(rows)-2*len(pairs)
    return sorted(selected,key=lambda r:SETS.index(r["panel"])),counts


def validate(rows,desc):
    for field in ("key","scaffold"):
        if len({r[field] for r in rows if r[field]})!=len(rows):
            raise ValueError("Duplicate or empty "+field)
    if len({lexical(r[k]) for r in rows for k in ("s","f")})!=2*len(rows):
        raise ValueError("Passage reuse")
    result={}
    for name in SETS:
        ids=np.array([i for i,r in enumerate(rows) if r["panel"]==name])
        if len(ids)%2 or len(ids)<8:
            raise ValueError("Insufficient pairs")
        x=differences(desc[ids],np.array([[len(rows[i][a]) for a in ("s","f")] for i in ids]))
        gap=abs(x[::2]-x[1::2])
        if np.any(gap>LIMITS+1e-10) or np.any((x[::2,2]>0)!=(x[1::2,2]>0)):
            raise ValueError("Pair mismatch")
        result[name]=dict(pairs=len(ids)//2,mean_abs_gap=gap.mean(0).tolist(),max_abs_gap=gap.max(0).tolist())
    return result


def main(base,recent,dual,aspects,src,out):
    stamp=clean()
    verify(src)
    if digest(src/"manifest.json")!=digest(HERE/"inventory/manifest.json"):
        raise ValueError("Inventory changed")
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,curation=digest(CUTS),seed=SEED,
         inventory=digest(src/"manifest.json"),precision=digest(HERE/"precision.json")))
    rows,counts=select(src,exclusions(base,recent,dual,aspects))
    print(counts,flush=True)
    bits=np.zeros((len(rows),536),np.uint8)
    desc=[]
    for i,r in enumerate(rows):
        packed,d=features((str(r["id"]),r["smiles"],"",r["key"]))
        bits[i,:len(packed)]=np.frombuffer(packed,np.uint8)
        desc.append(d)
    desc=np.stack(desc)
    balance=validate(rows,desc)
    lib=out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC",
                    "-pthread",str(ROOT/"experiments/molecular_2d_subspace/query.cpp"),"-o",str(lib)],check=True)
    with np.load(recent/"queries.npz") as prev:
        hb=np.vstack((np.load(base/"input/bits.npy"),prev["bits"]))
        hd=np.vstack((np.load(base/"input/descriptors.npy"),prev["descriptors"]))
    j,w,peak=external(lib,np.vstack((hb,bits)),np.vstack((hd,desc)),len(hb),N)
    with (out/"panel.jsonl").open("x") as stream:
        for r in rows:
            print(json.dumps(r,sort_keys=True),file=stream)
    with (out/"queries.npz").open("xb") as stream:
        np.savez(stream,j=j,w=w,peak=peak,bits=bits,desc=desc)
    save(out/"selection.json",dict(tier=TIER,counts=counts,balance=balance,
         balance_columns=["heteroatoms","heavy_atoms","aromatic_rings","TPSA","log_s_chars","log_f_chars"],
         rows=[{k:r[k] for k in ("source","id","key","panel")} for r in rows]))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

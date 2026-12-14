"""Freeze a common four-passage panel, excluding past identities from evaluation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from rdkit import Chem, DataStructs as DS

from experiments.molecular_2d_matrix.prepare import ROOT, clean, components, digest, features, save
from experiments.molecular_2d_multiview.prepare import (
    HERE as PREV, PROPERTIES, TIER, history, mask, records, split_subject)
from experiments.molecular_2d_multiview.geometry import match
from experiments.molecular_2d_subspace.prepare import N, external, norm
from .passages import split

CUTS = Path(__file__).with_name("curation.json")
ASPECTS = ("cs","ns","cf","nf")
TEXT = ASPECTS + ("chebi","ncit")


def fingerprint(spans):
    return sha256(json.dumps(spans).encode()).hexdigest()


def curate(spans,rule):
    if fingerprint(spans)!=rule["sha256"]:
        raise ValueError("Passage offsets changed")
    if "reject" in rule:
        return
    for i,(a,b) in rule.get("trim",{}).items():
        spans[int(i)]=spans[int(i)][a:b]
    if not all(x.strip() for x in spans):
        raise ValueError("Empty passage")
    return dict(zip(ASPECTS,spans))


def select(src,base,recent):
    past,scaffolds,prior,fps=history(base,recent)
    anchors={json.loads(x)[3] for x in (base/"input/cohort.jsonl").read_text().splitlines()[:N]}
    previous={r["key"] for panel in ("panel","coverage")
              for r in json.loads((PREV/panel/"selection.json").read_bytes())["rows"]}
    rules=json.loads(CUTS.read_bytes())
    props,chebi,nci=records(src)
    counts=Counter(intersection=len(props),reviewed=len(rules))
    rows=[]
    for cid,p in sorted(props.items()):
        ik=p.get("InChIKey","")
        if len(nci[cid])!=1 or len(chebi[ik])!=1:
            continue
        aid,label,a=chebi[ik][0]
        bid,b=nci[cid][0]
        name,sm=p.get("IUPACName",""),p.get("SMILES","")
        if not (name and sm and "." not in sm and 6<=p.get("HeavyAtomCount",0)<=50
                and all(p.get(k) is not None for k in PROPERTIES)):
            continue
        full=mask(a,b,p.get("Title",""),name,label)
        if not full:
            continue
        mol=Chem.MolFromSmiles(sm)
        if mol is None or Chem.MolToInchiKey(mol)!=ik:
            continue
        counts["verified"]+=1
        cs,cf=split(full[0])
        ns,nf=split(full[1])
        if not (cs and cf and ns and nf):
            continue
        counts["four"]+=1
        passages=curate([cs,ns,cf,nf],rules[str(cid)])
        if passages is None:
            counts["rejected"]+=1
            continue
        key,scaf,fp=components(mol)
        if key in anchors:
            counts["anchor"]+=1
            continue
        texts={norm(name),norm(a),norm(b),norm("The molecule is "+a),
               norm("The molecule is "+split_subject(b)[1])}
        old=key in past or key in previous or bool(texts&prior)
        row=dict(cid=cid,key=key,scaffold=scaf,smiles=sm,chebi=full[0],ncit=full[1],**passages,
                 a_source=aid,b_source=bid,split="fit" if old else "test",
                 l3b=key in previous,prior_scaffold=bool(scaf and scaf in scaffolds),
                 chembl_peak=max(DS.BulkTanimotoSimilarity(fp,fps)),
                 rings=mol.GetRingInfo().NumRings(),nitrogen=int(any(z.GetAtomicNum()==7 for z in mol.GetAtoms())))
        rows.append(row)
    # Give test molecules priority. One row per connectivity and multi-ring scaffold.
    # Keep repeated class phrases within a set. Purge them across the boundary.
    keys,scafs,full,held=set(),set(),set(),set()
    retained=[]
    for r in sorted(rows,key=lambda r:r["split"]!="test"):
        key,s=r["key"],r["scaffold"]
        prose={norm(r[k]) for k in TEXT[-2:]}
        parts={norm(r[k]) for k in ASPECTS}
        if key in keys or (s and s in scafs) or prose&full:
            counts[r["split"]+"_duplicate"]+=1
            continue
        if r["split"]=="fit" and parts&held:
            counts["reused_span"]+=1
            continue
        if r["split"]=="test":
            held.update(parts)
        keys.add(key)
        scafs.add(s)
        full.update(prose)
        retained.append(r)
        counts[r["split"]]+=1
    return sorted(retained,key=lambda r:r["split"]),counts


def main(src,base,recent,out):
    stamp=clean()
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,curation=digest(CUTS),
         export=digest(src/"sources.json"),chebi=digest(src/"chebi_3_stars.sdf.gz"),
         matrix=digest(base/"input/manifest.json"),recent=digest(recent/"manifest.json"),
         previous=[digest(PREV/t/"selection.json") for t in ("panel","coverage")]))
    rows,counts=select(src,base,recent)
    print(counts,flush=True)
    with np.load(recent/"queries.npz") as prev:
        bits=np.vstack((np.load(base/"input/bits.npy"),prev["bits"]))
        desc=np.vstack((np.load(base/"input/descriptors.npy"),prev["descriptors"]))
    qbits=np.zeros((len(rows),536),np.uint8)
    qdesc=[]
    for i,r in enumerate(rows):
        packed,d=features((str(r["cid"]),r["smiles"],"",r["key"]))
        qbits[i,:len(packed)]=np.frombuffer(packed,np.uint8)
        qdesc.append(d)
    qdesc=np.stack(qdesc)
    lib=out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC",
                    "-pthread",str(ROOT/"experiments/molecular_2d_subspace/query.cpp"),"-o",str(lib)],check=True)
    j,w,peak=external(lib,np.vstack((bits,qbits)),np.vstack((desc,qdesc)),len(bits),N)
    n=counts["fit"]
    pairs=match(rows[n:],qdesc[n:])
    with (out/"panel.jsonl").open("x") as stream:
        for r in rows:
            print(json.dumps(r,sort_keys=True),file=stream)
    with (out/"queries.npz").open("xb") as stream:
        np.savez(stream,j=j,w=w,peak=peak,bits=qbits,desc=qdesc,pairs=pairs)
    save(out/"selection.json",dict(tier=TIER,counts=counts,pairs=len(pairs),
         unique_test_passages={k:len({norm(r[k]) for r in rows[n:]}) for k in ASPECTS},
         rows=[{k:r[k] for k in ("cid","key","a_source","b_source","split","l3b","prior_scaffold")}
               for r in rows]))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})
    print(len(pairs),"disjoint test pairs",flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

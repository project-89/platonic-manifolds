"""Find unused, independently sourced description pairs. No language scores."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from rdkit import Chem, DataStructs as DS

from experiments.molecular_2d_literature.panel import past,l3,study,OLD
from experiments.molecular_2d_matrix.prepare import ROOT,clean,components,digest,features,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_multiview.prepare import records,mask,words,TIER
from experiments.molecular_2d_replication.inventory import more_properties

L5 = ROOT/"results/molecular_2d_literature"
SOURCES = ("chebi","ncit")


def gather(mx,sub,mv,asp,rep,lib):
    study.validate(mx,sub)
    verify(lib/"panel")
    if digest(lib/"panel/manifest.json")!=digest(L5/"panel/manifest.json"):
        raise ValueError("L5 split")
    keys,scafs,texts,fps,bits,desc = past(mx,sub,mv,asp,rep/"paired")
    for line in (lib/"panel/queries.jsonl").read_text().splitlines():
        r = json.loads(line)
        keys.add(r[3])
        scafs.add(r[4])
        texts.add(l3.norm(r[2]))
        fps.append(components(Chem.MolFromSmiles(r[1]))[2])
    refs = [json.loads(s) for s in (asp/"panel.jsonl").read_text().splitlines()]
    fit = [r for r in refs if r["split"]=="fit"]
    assert len(fit)==138
    fit_scafs = {r["scaffold"] for r in fit if r["scaffold"]}
    fit_fps = [components(Chem.MolFromSmiles(r["smiles"]))[2] for r in fit]
    props,chebi,nci = records(mv/"pinned")
    props.update(more_properties(mv/"pinned",rep/"pubchem"))
    counts = Counter(past=len(keys))
    chosen = []
    for cid,p in sorted(props.items()):
        ik,sm = p.get("InChIKey",""),p.get("SMILES","")
        if len(nci[cid])!=1 or len(chebi[ik])!=1 or not sm or "." in sm:
            continue
        if ik[:14] in keys or not 6<=p.get("HeavyAtomCount",0)<=50:
            continue
        mol = Chem.MolFromSmiles(sm)
        if not mol or Chem.MolToInchiKey(mol)!=ik:
            continue
        key,scaf,fp = components(mol)
        counts["identity"]+=1
        aid,label,a = chebi[ik][0]
        bid,b = nci[cid][0]
        prose = mask(a,b,p.get("Title",""),p.get("IUPACName",""),label)
        if not prose:
            continue
        counts["masked"]+=1
        if scaf in fit_scafs:
            continue
        counts["fit_scaffold_clear"]+=1
        norm = {l3.norm(t) for t in prose}
        if norm & texts:
            continue
        x,y = map(lambda t:set(words(t)),prose)
        row = dict(cid=cid,key=key,ik=ik,smiles=sm,scaffold=scaf,historical_scaffold=bool(scaf and scaf in scafs),
             a=aid,b=bid,chebi=prose[0],ncit=prose[1],jaccard=len(x&y)/len(x|y),
             reference_peak=max(DS.BulkTanimotoSimilarity(fp,fit_fps)),
             older_peak=max(DS.BulkTanimotoSimilarity(fp,fps)))
        chosen.append(row)
        keys.add(key)
        texts.update(norm)
    return chosen,counts,bits,desc,fit


def main(mx,sub,mv,asp,rep,lib,old,out):
    stamp = clean()
    if digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json"):
        raise ValueError("Calibration panel")
    verify(old)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,previous=digest(lib/"panel/manifest.json"),
        shared=digest(old/"manifest.json"),credit=digest(mv/"pinned/sources.json"),
        chebi=digest(mv/"pinned/chebi_3_stars.sdf.gz"),extra=digest(rep/"pubchem/extra.json"),
        replication=digest(rep/"paired/manifest.json"),historical=digest(asp/"manifest.json")))
    rows,counts,bits,desc,fit = gather(mx,sub,mv,asp,rep,lib)
    refs = json.loads((old/"texts.json").read_bytes())
    for s in SOURCES:
        assert [r[s] for r in fit]==refs[s][:138]
    print(len(rows),counts,flush=True)
    if len(rows)<32:
        raise ValueError("Insufficient candidates")
    with (out/"pairs.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r,sort_keys=True),file=f)
    n = len(rows)
    qb = np.zeros((n,536),np.uint8)
    qd = []
    for i,r in enumerate(rows):
        packed,d = features((str(r["cid"]),r["smiles"],"",r["key"]))
        qb[i,:len(packed)] = np.frombuffer(packed,np.uint8)
        qd.append(d)
    libfile = out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-pthread",
        str(Path(l3.__file__).with_name("query.cpp")),"-o",str(libfile)],check=True)
    j,w,peak = l3.external(libfile,np.vstack((bits,qb)),np.vstack((desc,np.stack(qd))),len(bits),l3.N)
    ref,x,f,motion = study.molecular(mx,{"j":j,"w":w},out)
    with np.load(old/"physical.npz") as a:
        np.testing.assert_array_equal(a["prose"],ref["prose"])
    np.savez(out/"physical.npz",live=x,fixed=f,desc=np.stack(qd),j=j,w=w,peak=peak)
    meta = [{k:v for k,v in r.items() if k not in ("smiles","scaffold",*SOURCES)}|
            {"multiring":bool(r["scaffold"]),"matrix_peak":float(pk)} for r,pk in zip(rows,peak)]
    save(out/"selection.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
        counts=counts,n=n,motion=motion,rows=meta))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

"""Select concordant pairs and compute Wikipedia-panel structural coordinates before scoring."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from rdkit import Chem, DataStructs as DS

from experiments.molecular_2d_matrix.prepare import clean,components,digest,features,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_multiview.prepare import words,TIER
from .panel import past,l3,study,OLD,L5
from .screen import lines

HERE = Path(__file__).parent


def passed(row):
    return row not in ("-","LEAK")


def choose(rows,other,id_key,previous,fit_scafs,fit_keys):
    fn = "wiki" if other=="wiki" else "editor"
    reviews = [json.loads((HERE/f"{fn}_{key}.json").read_text()) for key in ("a","b")]
    ids = {str(r[id_key]) for r in rows}
    if any(set(d)!=ids for d in reviews) or len(ids)!=len(rows):
        raise ValueError("Editorial review coverage")
    chosen = []
    # Every nonempty multiring scaffold contributes at most one compound.
    keys,scafs,seen = set(fit_keys),set(fit_scafs),set(previous)
    counts = Counter(available=len(rows))
    for i,r in sorted(enumerate(rows),key=lambda v:sha256(
                  ("M2D-L6/"+v[1]["ik"]).encode()).digest()):
        labels = [d[str(r[id_key])] for d in reviews]
        if not all(passed(v) for v in labels):
            counts["name_or_garbled" if "LEAK" in labels else "no_consensus"]+=1
            continue
        counts["both_positive"]+=1
        key,sc = r["key"],r["scaffold"]
        text = {l3.norm(r[field]) for field in ("chebi",other)}
        if key in keys or (sc and sc in scafs) or len(text)<2 or text&seen:
            counts["duplicate"]+=1
            continue
        keys.add(key)
        if sc:
            scafs.add(sc)
        seen.update(text)
        chosen.append(i)
    counts["selected"] = len(chosen)
    return chosen,counts


def new_coordinates(mx,rows,bits,desc,out):
    qb = np.zeros((len(rows),536),np.uint8)
    qd = []
    for i,r in enumerate(rows):
        packed,d = features((str(r["pageid"]),r["smiles"],"",r["key"]))
        qb[i,:len(packed)] = np.frombuffer(packed,np.uint8)
        qd.append(d)
    lib = out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-pthread",
        str(Path(l3.__file__).with_name("query.cpp")),"-o",str(lib)],check=True)
    j,w,peak = l3.external(lib,np.vstack((bits,qb)),np.vstack((desc,np.stack(qd))),len(bits),l3.N)
    _,x,f,motion = study.molecular(mx,{"j":j,"w":w},out)
    np.savez(out/"physical.npz",live=x,fixed=f,desc=np.stack(qd),j=j,w=w,peak=peak)
    return peak,motion


def main(mx,sub,mv,asp,rep,lib,old,panel,screen,out):
    stamp = clean()
    for root in (old,panel,screen,lib):
        verify(root)
    lock = json.loads((screen/"lock.json").read_text())
    if (digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json") or
        digest(lib/"manifest.json")!=digest(L5/"panel/manifest.json") or
        digest(panel/"manifest.json")!=lock["ncit"]):
        raise ValueError("Historical records changed")
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,screen=digest(screen/"manifest.json"),
         panel=digest(panel/"manifest.json"),old=digest(old/"manifest.json"),
         annotations={p.name:digest(p) for p in sorted(HERE.glob("*_?.json"))}))
    history,scaffolds,prev,fps,bits,desc = past(mx,sub,mv,asp,rep/"paired")
    for q in lines(lib/"queries.jsonl"):
        history.add(q[3])
        scaffolds.add(q[4])
        prev.add(l3.norm(q[2]))
        fps.append(components(Chem.MolFromSmiles(q[1]))[2])
    ref = [r for r in lines(asp/"panel.jsonl") if r["split"]=="fit"]
    fit = {r["key"]:i for i,r in enumerate(ref)}
    assert len(fit)==138
    prior_sc = {r["scaffold"] for r in ref if r["scaffold"]}
    ncit = lines(panel/"pairs.jsonl")
    wiki = lines(screen/"wiki.jsonl")
    for r in ncit+wiki:
        if r.get("role")=="fit":
            assert ref[fit[r["key"]]]["a_source"]==r["chebi_id"]
        elif r["key"] in history or r["scaffold"] in prior_sc:
            raise ValueError("Historical identity or calibration scaffold")
    ni,stats_n = choose(ncit,"ncit","cid",prev,prior_sc,fit)
    for r in ncit:
        history.add(r["key"])
        scaffolds.add(r["scaffold"])
        fps.append(components(Chem.MolFromSmiles(r["smiles"]))[2])
    # Fit descriptions were used before, so only the fresh side faces prior text exclusion.
    wi,stats_w = choose(wiki,"wiki","pageid",set(),set(),set())
    fit_ids = [i for i in wi if wiki[i]["role"]=="fit"]
    wi = [i for i in wi if wiki[i]["role"]=="fresh_multi"]
    wi = [i for i in wi if not {l3.norm(wiki[i][f]) for f in ("wiki","chebi")}&prev]
    for i in wi:
        r=wiki[i]
        assert r["key"] not in history and r["scaffold"] and r["scaffold"] not in scaffolds
    if min(len(ni),len(wi),len(fit_ids))<34:
        raise ValueError(("Inadequate panel or fit",len(ni),len(wi),len(fit_ids)))
    print(stats_n,stats_w,"wiki fit/test",len(fit_ids),len(wi),flush=True)
    wrows = [wiki[i] for i in wi]
    peak,motion = new_coordinates(mx,wrows,bits,desc,out)
    fids = [fit[wiki[i]["key"]] for i in fit_ids]
    fprints = [components(Chem.MolFromSmiles(ref[t]["smiles"]))[2] for t in fids]
    audit = []
    for i,r in enumerate(wrows):
        mol = Chem.MolFromSmiles(r["smiles"])
        k,sc,fp = components(mol)
        assert Chem.MolToInchiKey(mol)==r["ik"] and k==r["key"] and sc==r["scaffold"]
        a,b = (set(words(r[f])) for f in ("chebi","wiki"))
        audit.append(dict(key=k,chebi_id=r["chebi_id"],pageid=r["pageid"],url=r["url"],
            reference_peak=max(DS.BulkTanimotoSimilarity(fp,fprints)),matrix_peak=float(peak[i]),
            older_peak=max(DS.BulkTanimotoSimilarity(fp,fps)),jaccard=len(a&b)/len(a|b)))
    meta = json.loads((panel/"selection.json").read_text())
    save(out/"selection.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         ncit=dict(counts=stats_n,query=ni,fit=list(range(138)),audit=[meta["rows"][i] for i in ni]),
         wiki=dict(counts=stats_w,query=wi,fit=fit_ids,fit_physical=fids,audit=audit,motion=motion)))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

"""Assemble same-CID independent-source rows. No language vectors or outcomes."""
import argparse
import gzip
from html import unescape
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np
from rdkit import Chem, DataStructs as DS
from experiments.molecular_2d_matrix.prepare import (
    clean, ROOT, cohort, digest, features, components, save)
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_subspace.prepare import N, OLD, external, norm

HERE = ROOT/"results/molecular_2d_multiview"
RECENT = ROOT/"results/molecular_2d_subspace/panels"
SEED = 891250
PROPERTIES = ("MolecularWeight","XLogP","TPSA","HBondDonorCount","HBondAcceptorCount",
              "RotatableBondCount","HeavyAtomCount")
NCI = "NCI Thesaurus (NCIt)"
TIER = "PRELIMINARY / EXPLORATORY"


def tidy(text):
    return " ".join(unicodedata.normalize("NFKC",text).split())


def split_subject(text):
    fields=re.split(r"\s+is\s+",tidy(text),maxsplit=1)
    if len(fields)!=2 or ". " in fields[0] or len(fields[0])>180:
        return None
    return fields


def words(text):
    return re.findall("[a-z0-9]+",text.lower())


def mask(a,b,title,name,chebi_name):
    parts=[(chebi_name,a),split_subject(b)]
    if not all(parts):
        return
    aliases={t.strip() for t in [title,name,parts[0][0],parts[1][0]] if len(t.strip())>1}
    out=[]
    for _,body in parts:
        for alias in sorted(aliases,key=lambda x:(-len(x),x)):
            body=re.sub(r"(?<!\w)"+re.escape(alias)+r"(?!\w)"," ",body,flags=re.I)
        body=tidy(body)
        if len(words(body))<6 or len(body)>3000:
            return
        out.append(body)
    # Shared six-word passages and high vocabulary reuse are copy risks.
    x,y=map(words,out)
    grams=lambda z: {tuple(z[i:i+6]) for i in range(len(z)-5)}
    if grams(x)&grams(y) or len(set(x)&set(y))/len(set(x)|set(y))>=.50:
        return
    return out


def chebi_definitions(path):
    # Read tagged fields, never the molfile coordinates. Match the entire InChIKey.
    definitions=defaultdict(list)
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        fields={}
        for line in stream:
            if line.startswith("> <"):
                fields[line[3:].split(">")[0]]=next(stream).strip()
            if line.startswith("$$$$"):
                if fields.get("STAR")=="3" and fields.get("INCHIKEY") and fields.get("DEFINITION"):
                    clean_tag=lambda v: tidy(unescape(re.sub(r"<[^>]*>","",v)))
                    definitions[fields["INCHIKEY"]].append((fields["ChEBI ID"],
                        clean_tag(fields["ChEBI NAME"]),clean_tag(fields["DEFINITION"])))
                fields={}
    return definitions


def records(src):
    manifest=json.loads((src/"sources.json").read_bytes())
    if digest(src/"sources.json")!=digest(HERE/"sources.json"):
        raise ValueError("Unpinned source inventory")
    nci=defaultdict(list)
    if digest(src/"chebi_3_stars.sdf.gz")!=json.loads((HERE/"chebi.json").read_bytes())["sha256"]:
        raise ValueError("ChEBI version mismatch")
    chebi=chebi_definitions(src/"chebi_3_stars.sdf.gz")
    props={}
    for path,spec in manifest.items():
        item=src/path
        if digest(item)!=spec["sha256"]:
            raise ValueError(path)
        data=json.loads(item.read_bytes())
        if path.startswith("nci-"):
            for row in data["Annotations"]["Annotation"]:
                ids=row.get("LinkedRecords",{}).get("CID",[])
                if len(ids)!=1 or row["SourceName"]!=NCI:
                    continue
                entries=[s["String"] for t in row["Data"]
                         if t["TOCHeading"]["#TOCHeading"]=="Record Description"
                         for s in t.get("Value",{}).get("StringWithMarkup",[])]
                if len(entries)==1:
                    nci[ids[0]].append((row["SourceID"],entries[0]))
        elif path.startswith("property-"):
            for row in data["PropertyTable"]["Properties"]:
                if row["CID"] in props:
                    raise ValueError("Duplicate CID")
                props[row["CID"]]=row
    return props,chebi,nci


def history(base,recent):
    for folder,prior in [(base/"input",OLD/"input"),(recent,RECENT)]:
        if digest(folder/"manifest.json")!=digest(prior/"manifest.json"):
            raise ValueError("Historical input changed")
        verify(folder)
    old=[json.loads(line) for path in (base/"input/cohort.jsonl",recent/"queries.jsonl")
         for line in path.read_text().splitlines()]
    keys,scafs,texts={r[3] for r in old},{r[4] for r in old},{norm(r[2]) for r in old}
    dataset,_,_,*pages=cohort.sources()
    items=json.loads(dataset.read_bytes())["items"]
    main=[components(Chem.MolFromSmiles(r["smiles"])) for r in items]
    extras=cohort.supplementary(pages,items,[x[2] for x in main])
    expected=json.loads((ROOT/"results/molecular_2d_scaling/raw/cohort.json").read_bytes())["extra_ids"]
    if [x["chembl_id"] for x in extras]!=expected:
        raise ValueError("ChEMBL pool")
    fps=[]
    for key,scaf,fp in main+[components(Chem.MolFromSmiles(r["smiles"])) for r in extras]:
        keys.add(key)
        scafs.add(scaf)
        fps.append(fp)
    return keys,scafs,texts,fps


def candidates(src,base,recent,coverage=False):
    props,chebi,nci=records(src)
    keys,scaffolds,prior,fps=history(base,recent)
    seen=Counter()
    rows=[]
    for cid in np.random.default_rng(SEED).permutation(sorted(props)).tolist():
        seen["intersection"]+=1
        identity=props[cid].get("InChIKey","")
        if len(nci[cid])!=1 or len(chebi[identity])!=1:
            continue
        seen["both_unique"]+=1
        p=props[cid]
        name=p.get("IUPACName","")
        sm=p.get("SMILES","")
        if not (name and sm and "." not in sm and 6<=p.get("HeavyAtomCount",0)<=50
                and all(p.get(k) is not None for k in PROPERTIES)):
            continue
        seen["complete"]+=1
        aid,chebi_name,a=chebi[identity][0]
        bid,b=nci[cid][0]
        prose=mask(a,b,p.get("Title",""),name,chebi_name)
        if not prose:
            continue
        seen["masked"]+=1
        mol=Chem.MolFromSmiles(sm)
        if mol is None or Chem.MolToInchiKey(mol)!=p["InChIKey"]:
            continue
        seen["verified"]+=1
        key,scaffold,fp=components(mol)
        history_texts={norm(name),norm(a),norm(b),norm("The molecule is "+a),
                       norm("The molecule is "+split_subject(b)[1])}
        if key in keys or history_texts&prior or (scaffold and scaffold in scaffolds):
            continue
        seen["fresh"]+=1
        if not coverage and max(DS.BulkTanimotoSimilarity(fp,fps))>=.40:
            continue
        seen["coverage_pool" if coverage else "past_chembl"]+=1
        row=dict(cid=cid,key=key,scaffold=scaffold,smiles=sm,name=name,
                 chebi=prose[0],ncit=prose[1],a_source=aid,b_source=bid,
                 properties=[float(p[k]) for k in PROPERTIES],
                 rings=mol.GetRingInfo().NumRings(),nitrogen=int(any(z.GetAtomicNum()==7 for z in mol.GetAtoms())))
        rows.append((row,fp))
    return rows,seen


def main(src,base,recent,out,exclude=None):
    stamp=clean()
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,seed=SEED,
         export=digest(src/"sources.json"),chebi=digest(src/"chebi_3_stars.sdf.gz"),
         matrix=digest(base/"input/manifest.json"),
         previous=digest(recent/"manifest.json")))
    candidates_all,seen=candidates(src,base,recent,exclude is not None)
    print("Screen",seen,flush=True)
    with np.load(recent/"queries.npz") as prev:
        bits=np.vstack((np.load(base/"input/bits.npy"),prev["bits"]))
        desc=np.vstack((np.load(base/"input/descriptors.npy"),prev["descriptors"]))
    raw=[features((r["cid"],r["smiles"],r["name"],r["key"])) for r,_ in candidates_all]
    count=len(raw)
    qbits=np.zeros((count,536),np.uint8)
    for i,(packed,_) in enumerate(raw):
        qbits[i,:len(packed)]=np.frombuffer(packed,np.uint8)
    qdesc=np.stack([x for _,x in raw])
    lib=out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC",
                    "-pthread",str(ROOT/"experiments/molecular_2d_subspace/query.cpp"),"-o",str(lib)],check=True)
    j,w,peak=external(lib,np.vstack((bits,qbits)),np.vstack((desc,qdesc)),len(bits),N)
    keys,scaffolds,texts,fps=set(),set(),set(),[]
    if exclude is not None:
        verify(exclude)
        if digest(exclude/"manifest.json")!=digest(HERE/"panel/manifest.json"):
            raise ValueError("Lost original panel")
        for line in (exclude/"panel.jsonl").read_text().splitlines():
            r=json.loads(line)
            keys.add(r["key"])
            scaffolds.add(r["scaffold"])
            texts.update(norm(r[k]) for k in ("name","chebi","ncit"))
            fps.append(components(Chem.MolFromSmiles(r["smiles"]))[2])
        save(out/"exclusions.json",dict(panel=digest(exclude/"manifest.json"),coverage_only=True))
    chosen,rows,other=[],[],[]
    # Give strict multi-ring scaffolds priority over exploratory simple molecules.
    for i in sorted(range(count),key=lambda idx:not candidates_all[idx][0]["scaffold"]):
        r,fp=candidates_all[i]
        if exclude is None and peak[i]>=.40:
            continue
        seen["before_new_exclusions" if exclude is not None else "past_all"]+=1
        canon={norm(r[k]) for k in ("name","chebi","ncit")}
        if len(canon)!=3 or canon&texts or r["key"] in keys or (r["scaffold"] and r["scaffold"] in scaffolds):
            continue
        closest=max(DS.BulkTanimotoSimilarity(fp,fps),default=0.)
        if closest>=.40:
            continue
        keys.add(r["key"])
        scaffolds.add(r["scaffold"])
        texts.update(canon)
        fps.append(fp)
        rows.append(r)
        chosen.append(i)
        other.append(closest)
        seen["multi" if r["scaffold"] else "simple"]+=1
    chosen=np.array(chosen)
    if not len(rows):
        raise ValueError("No matches")
    with (out/"panel.jsonl").open("x") as stream:
        for r in rows:
            print(json.dumps(r),file=stream)
    with (out/"queries.npz").open("xb") as stream:
        np.savez(stream,j=j[chosen],w=w[chosen],peak=peak[chosen],other=other,
                 bits=qbits[chosen],desc=qdesc[chosen])
    save(out/"selection.json",dict(tier=TIER,counts=seen,properties=PROPERTIES,
         max_past_matrix=float(peak[chosen].max()),max_among_new=max(other),
         rows=[{k:r[k] for k in ("cid","key","a_source","b_source")} for r in rows]))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})
    print("Final",seen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("src","base","recent","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("--exclude",type=Path)
    a=p.parse_args()
    main(a.src,a.base,a.recent,a.out,a.exclude)

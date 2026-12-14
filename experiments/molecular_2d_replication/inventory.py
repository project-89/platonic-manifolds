"""Separate the exact common-molecule question from the disjoint-target fallback."""
from collections import Counter
import gzip
from html import unescape
import json
from pathlib import Path
import re
import sys

from rdkit import Chem

from experiments.molecular_2d_aspects.passages import ACTION, split
from experiments.molecular_2d_aspects.study import HERE as OLD
from experiments.molecular_2d_matrix.prepare import ROOT, clean, components, digest, save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_multiview.prepare import (
    HERE as PRIOR, TIER, PROPERTIES, history, mask, norm, records, split_subject, tidy)
from .acquire import missing

HERE=ROOT/"results/molecular_2d_replication"


def exclusions(base,recent,dual,aspects):
    keys,scaffolds,texts,_=history(base,recent)
    for folder,pin in ((dual/"panel",PRIOR/"panel"),(dual/"coverage",PRIOR/"coverage"),
                       (aspects,OLD/"panel")):
        if digest(folder/"manifest.json")!=digest(pin/"manifest.json"):
            raise ValueError("Historical panel changed")
        verify(folder)
        for data in (folder/"panel.jsonl").read_text().splitlines():
            r=json.loads(data)
            keys.add(r["key"])
            scaffolds.add(r["scaffold"])
            texts.update(norm(r[t]) for t in ("cs","ns","cf","nf","name","chebi","ncit") if t in r)
    scaffolds.discard("")
    return keys,scaffolds,texts


def more_properties(src,extra):
    if digest(extra/"extra.json")!=digest(HERE/"extra.json"):
        raise ValueError("Property manifest")
    results={}
    for f,spec in json.loads((extra/"extra.json").read_bytes()).items():
        if digest(extra/f)!=spec["sha256"]:
            raise ValueError(f)
        for p in json.loads((extra/f).read_bytes())["PropertyTable"]["Properties"]:
            results[p["CID"]]=p
    if sorted(results)!=missing(src):
        raise ValueError("Incomplete NCIt inventory")
    return results


def chebi_rows(src):
    # Tabular tags only. No coordinates.
    with gzip.open(src/"chebi_3_stars.sdf.gz","rt") as stream:
        fields={}
        for line in stream:
            if line.startswith("> <"):
                fields[line[3:].split(">")[0]]=next(stream).strip()
            if line.startswith("$$$$"):
                if (fields.get("STAR")=="3" and fields.get("INCHIKEY") and fields.get("SMILES")
                        and fields.get("DEFINITION") and ACTION.search(fields["DEFINITION"])):
                    plain=lambda s:tidy(unescape(re.sub(r"<[^>]*>","",s)))
                    yield (fields["ChEBI ID"],fields["INCHIKEY"],fields["SMILES"],
                           plain(fields["DEFINITION"]),[plain(fields["ChEBI NAME"]),
                           fields.get("IUPAC_NAME","").split(";")[0]])
                fields={}


def ncit_rows(props,nci):
    for cid,p in sorted(props.items()):
        if len(nci[cid])!=1:
            continue
        subject=split_subject(nci[cid][0][1])
        if subject:
            yield (cid,p.get("InChIKey",""),p.get("SMILES",""),subject[1],
                   [p.get("Title",""),p.get("IUPACName",""),subject[0]])


def exact(props,chebi,nci,frozen):
    keys,scaffolds,texts=frozen
    counts=Counter(masked=0,structure=0,function=0,four=0)
    groups=set()
    for cid,p in sorted(props.items()):
        ik=p.get("InChIKey","")
        sm=p.get("SMILES","")
        if (len(nci[cid])!=1 or len(chebi[ik])!=1 or not sm or "." in sm or ik[:14] in keys
                or not p.get("IUPACName") or not 6<=p.get("HeavyAtomCount",0)<=50
                or any(p.get(k) is None for k in PROPERTIES)):
            continue
        mol=Chem.MolFromSmiles(sm)
        if mol is None or Chem.MolToInchiKey(mol)!=ik:
            continue
        _,scaf,_=components(mol)
        if not scaf or scaf in scaffolds:
            continue
        groups.add(scaf)
        _,label,a=chebi[ik][0]
        _,b=nci[cid][0]
        prose=mask(a,b,p.get("Title",""),p["IUPACName"],label)
        if not prose or {norm(p["IUPACName"]),norm(a),norm(b),norm("The molecule is "+a),
                         norm("The molecule is "+split_subject(b)[1])}&texts:
            continue
        counts["masked"]+=1
        cs,cf=split(prose[0])
        ns,nf=split(prose[1])
        counts["structure"]+=int(bool(cs and ns))
        counts["function"]+=int(bool(cf and nf))
        counts["four"]+=int(bool(cs and ns and cf and nf))
    counts["scaffolds_before_text"]=len(groups)
    return counts


def candidates(records,frozen):
    keys,scaffolds,texts=frozen
    rows=[]
    for rid,ik,sm,body,aliases in records:
        if not sm or "." in sm or ik[:14] in keys:
            continue
        for name in sorted({t for t in aliases if len(t)>1},key=lambda t:(-len(t),t)):
            body=re.sub(r"(?<!\w)"+re.escape(name)+r"(?!\w)"," ",body,flags=re.I)
        body=tidy(body)
        if norm(body) in texts:
            continue
        s,f=split(body)
        if not s or not f or {norm(s),norm(f)}&texts:
            continue
        mol=Chem.MolFromSmiles(sm)
        if mol is None or not 6<=mol.GetNumHeavyAtoms()<=50 or Chem.MolToInchiKey(mol)!=ik:
            continue
        key,scaf,_=components(mol)
        if scaf and scaf not in scaffolds:
            rows.append((rid,key,scaf,s,f,body,sm))
    return rows


def main(base,recent,dual,aspects,extra,out):
    stamp=clean()
    out.mkdir()
    src=dual/"pinned"
    frozen=exclusions(base,recent,dual,aspects)
    props,chebi,nci=records(src)
    original=exact(props,chebi,nci,frozen)
    props.update(more_properties(src,extra))
    updated=exact(props,chebi,nci,frozen)
    sizes={}
    for k,iterator in (("n",ncit_rows(props,nci)),("c",chebi_rows(src))):
        rows=candidates(iterator,frozen)
        sizes[k]=len(rows)
        (out/(k+".json")).write_text(json.dumps(rows))
    save(out/"screen.json",dict(commit=stamp,tier=TIER,prior_keys=len(frozen[0]),
         prior_scaffolds=len(frozen[1]),prior_texts=len(frozen[2]),original=original,expanded=updated,
         candidates=sizes,source=digest(src/"sources.json"),chebi=digest(src/"chebi_3_stars.sdf.gz"),
         additional=digest(extra/"extra.json"),previous=digest(aspects/"manifest.json")))
    save(out/"manifest.json",{f.name:digest(f) for f in sorted(out.iterdir())})
    print(sizes,original,updated)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

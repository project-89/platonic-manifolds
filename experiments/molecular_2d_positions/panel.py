"""Select positional isomers and reference molecules. No atlas or outcome scores."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
import json
import re
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem,DataStructs
from rdkit.Chem import rdMolDescriptors as rd

from experiments.molecular_2d_matrix.prepare import ROOT,clean,components,digest,save
from experiments.molecular_2d_minimal_pairs.panel import blocked,TIER,PINS
from experiments.molecular_2d_crosswidth.selection import new_coordinates
from experiments.molecular_2d_matrix.graph import verify
from .verify_pairs import verify_site,verify_pairs

SOURCES = {**PINS,
    "shard_005.parquet":"b6f3dc854488ad865a95a6e297cde7dba4de15202efbef3f598cddfb23355687",
    "shard_006.parquet":"6ef0b6e5ad73fbbfdd3af11c0bc4c8466d2dc30797ed932fab80e71d7a580942",
    "shard_010.parquet":"283881db36083884698a66f4412265eac577b9fdded106a9d5e46002e6ac1208",
    "shard_012.parquet":"6e4e42c276ec744ebe071c44dd94bb3314a50b3cff543d8d68acdd006bd65fbd"}
L7 = ROOT/"results/molecular_2d_minimal_pairs/panel"
POSITIONS = (2,3,4)
GROUPS = ("2-3","2-4","3-4")
SITE = re.compile(r"(?<!\d)([234])-(fluoro|chloro|bromo)phenyl")
ATOM = {"fluoro":"F","chloro":"Cl","bromo":"Br"}
CELLS = tuple(product(POSITIONS,ATOM.values()))
WORDS = {2:"ortho",3:"meta",4:"para"}
SEED = "M2D-L8/position/"


def priority(label):
    return sha256((SEED+label).encode()).digest()


def scan(f,out):
    """Retain the published SMILES, name and CID. Never use prose to pick a winner."""
    stamp = clean()
    if digest(f)!=SOURCES[f.name]:
        raise ValueError("Source changed")
    file = pq.ParquetFile(f)
    assert file.metadata.num_rows==1000000
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,source=f.name,sha256=SOURCES[f.name]))
    count = 0
    with (out/"records.jsonl").open("x") as stream:
        for batch in file.iter_batches(batch_size=65536,columns=["CID","SMILES","iupac"]):
            for cid,s,name in zip(*(a.to_pylist() for a in batch.columns),strict=True):
                if (not s or not name or "phenyl" not in name or "." in s or not SITE.search(name)
                        or len(re.findall("F|Cl|Br|I",s))!=1 or re.search(r"\[\d",s)):
                    continue
                print(json.dumps([int(cid),s,name]),file=stream)
                count += 1
    print(f.name,count,flush=True)
    seal(out)


def seal(out):
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


def populate(folder):
    candidates = defaultdict(dict)
    for name,pin in SOURCES.items():
        root = folder/name.split(".")[0]
        verify(root)
        lock = json.loads((root/"lock.json").read_bytes())
        assert (lock["source"],lock["sha256"])==(name,pin)
        for line in (root/"records.jsonl").read_text().splitlines():
            cid,s,text = json.loads(line)
            m = SITE.search(text)
            position,element = int(m[1]),ATOM[m[2]]
            group = text[:m.start()]+"@"+text[m.end(1):]
            candidates[group].setdefault(position,(cid,s,text,element))
    return candidates


def single(record,position,keys,scaffolds):
    cid,s,text,element = record
    mol = Chem.MolFromSmiles(s)
    if not mol or not 10<=mol.GetNumHeavyAtoms()<=50 or Chem.GetFormalCharge(mol)!=0:
        return
    k,sc,fp = components(mol)
    if (not sc or len(k)!=14 or k in keys or sc in scaffolds
            or not verify_site(s,element,position)):
        return
    return dict(cid=cid,key=k,smiles=s,scaffold=sc,position=position,element=element,name=text),fp


def match(first,second):
    a,u = first
    b,v = second
    if a["scaffold"]!=b["scaffold"] or a["key"]==b["key"] or a["element"]!=b["element"]:
        return
    score = DataStructs.TanimotoSimilarity(u,v)
    if score<.5:
        return
    # Strip the halogen and compare the complete parent, independently
    # of the forward bond-edit verification in verify_pairs.
    parents = []
    for r in (a,b):
        m = Chem.RWMol(Chem.MolFromSmiles(r["smiles"]))
        m.RemoveAtom(next(x.GetIdx() for x in m.GetAtoms() if x.GetSymbol()==r["element"]))
        Chem.SanitizeMol(m)
        parents.append(Chem.MolToSmiles(m,isomericSmiles=True))
    if parents[0]!=parents[1]:
        return
    return dict(group=f'{a["position"]}-{b["position"]}',positions=[a["position"],b["position"]],
                similarity=score,element=a["element"],scaffold=a["scaffold"],
                **{k:[a[k],b[k]] for k in ("key","smiles","cid")})


def select(candidates,keys,scaffolds):
    matches = [(priority(g+str(i)+str(j)),g,i,j) for g,rows in candidates.items()
               for i,j in combinations(sorted(rows),2)]
    pools = {g:[] for g in GROUPS}
    for _,g,i,j in sorted(matches):
        a = single(candidates[g][i],i,keys,scaffolds)
        if not a:
            continue
        b = single(candidates[g][j],j,keys,scaffolds)
        pair = match(a,b) if b else None
        if pair:
            pools[pair["group"]].append(pair)
            keys.update(pair["key"])
            scaffolds.add(pair["scaffold"])
    limit = min(320,min(map(len,pools.values())))
    assert limit>=60, "Too few distinct pairs"
    pairs = [dict(r,split="calibration" if j<limit//5 else "test")
             for rows in pools.values() for j,r in enumerate(rows[:limit])]
    bins = {key:[] for key in CELLS}
    for g in sorted(candidates,key=priority):
        record = candidates[g]
        if len(record)!=1:
            continue
        pos = next(iter(record))
        slot = bins[pos,record[pos][3]]
        if len(slot)>=455:
            continue
        item = single(record[pos],pos,keys,scaffolds)
        if item:
            r,_ = item
            slot.append(r)
            keys.add(r["key"])
            scaffolds.add(r["scaffold"])
            if all(len(v)==455 for v in bins.values()):
                break
    n = min(map(len,bins.values()))
    assert n>=100
    refs = sorted([r for slot in bins.values() for r in slot[:n]],key=lambda r:priority(r["key"]))
    return pairs,refs,dict(candidates=len(matches),pool={k:len(v) for k,v in pools.items()},
                           pairs_per_change=limit,references_per_cell=n)


def prose(r,site):
    # All reference information is computed on the graph. Nuisance facts
    # keep a high-rank text chart with no unique molecule names or IDs.
    mol = Chem.MolFromSmiles(r["smiles"])
    comp = Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms())
    element = {"F":"fluorine","Cl":"chlorine","Br":"bromine"}[r["element"]]
    return (f'The {element} atom is {site} to the other substituent on a benzene ring. '
            f'This compound has {comp["C"]} carbon atoms, {comp["H"]} hydrogen atoms, '
            f'{comp["N"]} nitrogen atoms and {comp["O"]} oxygen atoms. '
            f'It has {rd.CalcNumRings(mol)} rings and {rd.CalcNumRotatableBonds(mol)} rotatable bonds.')


def main(mx,sub,mv,asp,rep,lib,xw,folder,out):
    stamp = clean()
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,l7=digest(L7/"manifest.json"),
            sources={f:digest(folder/f.split(".")[0]/"manifest.json") for f in SOURCES}))
    keys,scaffolds,bits,desc = blocked(mx,sub,mv,asp,rep,lib,xw)
    verify(L7)
    for pair in json.loads((L7/"pairs.json").read_bytes()):
        keys.update(pair["key"])
        scaffolds.add(pair["scaffold"])
    n0 = len(keys)
    print("excluded",n0,flush=True)
    pairs,refs,stats = select(populate(folder),keys,scaffolds)
    print("selected",stats,flush=True)
    check = verify_pairs(pairs)
    assert not set(r["scaffold"] for r in refs)&set(q["scaffold"] for q in pairs)
    assert len(set(r["scaffold"] for r in refs))==len(refs)
    save(out/"pairs.json",pairs)
    save(out/"references.json",[dict(r,prose=prose(r,WORDS[r["position"]])) for r in refs])
    rows = [dict(pageid=r["cid"],smiles=r["smiles"],key=r["key"]) for r in refs]
    rows += [dict(pageid=c,smiles=s,key=k) for q in pairs
             for c,s,k in zip(q["cid"],q["smiles"],q["key"],strict=True)]
    print("independent check",check,flush=True)
    peak,motion = new_coordinates(mx,rows,bits,desc,out)
    fps = [components(Chem.MolFromSmiles(r["smiles"]))[2] for r in rows]
    near = [max(DataStructs.BulkTanimotoSimilarity(fp,fps[:len(refs)])) for fp in fps[len(refs):]]
    np.savez_compressed(out/"distance.npz",ref=np.array(near).reshape(-1,2))
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
          excluded=n0,selection=stats,check=check,split=Counter(r["split"] for r in pairs),
          references=len(refs),motion=motion,peak_median=float(np.median(peak))))
    seal(out)


if __name__=="__main__":
    {"scan":scan,"build":main}[sys.argv[1]](*map(Path,sys.argv[2:]))

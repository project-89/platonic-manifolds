"""Select unscored one-atom changes using structures only. No language coordinates."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem,DataStructs

from experiments.molecular_2d_matrix.prepare import ROOT,SOURCES,clean,components,digest,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_literature.panel import past,study,TIER
from experiments.molecular_2d_crosswidth.selection import new_coordinates
from experiments.molecular_2d_crosswidth.screen import lines
from .verify_pairs import verify_pairs

PINS = {"shard_001.parquet":SOURCES["shard_001.parquet"],
        "shard_002.parquet":"0b3909635d158fc984cf513a7df2a4e4dccfd20882a844066bf172d37a91b8e1",
        "shard_003.parquet":"2b3509f967439589f4c1264b343aa01a553f611918e27e1655bb273742a7f68c",
        "shard_004.parquet":"8c58ea49c84be3fd205c1a6c806ba2dee1e145a44bf5bc7d10bb7cbd397894f1"}
L6 = ROOT/"results/molecular_2d_crosswidth"
L5 = ROOT/"results/molecular_2d_literature"
OLD = ROOT/"results/molecular_2d_domain"
ELEMENTS = {"F":9,"Cl":17,"Br":35}
CHANGE = re.compile("Cl|Br|F")
GROUPS = ("9-17","9-35","17-35")


def blocked(mx,sub,mv,asp,rep,lib,xw):
    study.validate(mx,sub)
    keys,scafs,_,_,bits,desc = past(mx,sub,mv,asp,rep)
    for src,archive in ((lib/"panel",L5/"panel"),(xw/"panel",L6/"panel"),(xw/"wiki",L6/"wiki")):
        verify(src)
        assert digest(src/"manifest.json")==digest(archive/"manifest.json")
    for row in lines(lib/"panel/queries.jsonl"):
        keys.add(row[3])
        scafs.add(row[4])
    for root in ("panel","wiki"):
        for row in lines(xw/root/"pairs.jsonl"):
            keys.add(row["key"])
            scafs.add(row["scaffold"])
    return keys,scafs,bits,desc


def search(mx,source):
    groups = defaultdict(dict)
    for name,pin in PINS.items():
        f = (mx if name=="shard_001.parquet" else source)/name
        assert digest(f)==pin
        file = pq.ParquetFile(f)
        assert file.metadata.num_rows==1000000
        for block in file.iter_batches(batch_size=65536,columns=["CID","SMILES"]):
            for cid,s in zip(*(a.to_pylist() for a in block.columns)):
                if not s or "." in s or "I" in s or "[" in s and re.search(r"\[\d",s):
                    continue
                hits = CHANGE.findall(s)
                if len(hits)==1:
                    symbol = hits[0]
                    groups[s.replace(symbol,"*")].setdefault(ELEMENTS[symbol],(int(cid),s))
        print(name,"scanned",flush=True)
    # A literal SMILES edit is the candidate generator. This misses pairs with
    # different atom traversals. The independent checker confirms graph identity.
    for family,g in groups.items():
        if len(g)>1:
            for a,b in combinations(sorted(g),2):
                tag = sha256(f"L7/{family}/{a}/{b}".encode()).hexdigest()
                yield tag,(a,b),(g[a],g[b])


def candidate(ids,items,keys,scafs):
    cids,smiles = map(list,zip(*items))
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if not all(mols):
        return
    for z,mol in zip(ids,mols):
        if not 6<=mol.GetNumHeavyAtoms()<=50 or Chem.GetFormalCharge(mol)!=0:
            return
        atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() in (9,17,35,53,85,117)]
        if len(atoms)!=1 or atoms[0].GetAtomicNum()!=z or atoms[0].GetDegree()!=1:
            return
        carbon = atoms[0].GetNeighbors()[0]
        if not (carbon.GetAtomicNum()==6 and carbon.GetIsAromatic() and
                atoms[0].GetBonds()[0].GetBondType()==Chem.BondType.SINGLE):
            return
    k,sc,fp = map(list,zip(*(components(mol) for mol in mols)))
    if not sc[0] or sc[0]!=sc[1] or sc[0] in scafs or set(k)&keys or len(set(k))!=2:
        return
    sim = DataStructs.TanimotoSimilarity(*fp)
    if sim>=.60:
        return dict(cid=cids,smiles=smiles,key=k,elements=list(ids),group=f"{ids[0]}-{ids[1]}",
                    similarity=sim,scaffold=sc[0])


def select(mx,source,keys,scafs):
    stats = Counter()
    pools = {g:[] for g in GROUPS}
    for _,ids,items in sorted(search(mx,source)):
        stats["literal"]+=1
        r = candidate(ids,items,keys,scafs)
        if r is not None:
            pools[r["group"]].append(r)
            scafs.add(r["scaffold"])
            keys.update(r["key"])
    # Equal numbers per substitution. Reserve disjoint pairs for a separate
    # calibration of the structure-only positive control.
    cap = min(320,min(map(len,pools.values())))
    if cap<10:
        raise ValueError("Insufficient families")
    pairs = []
    for g,records in pools.items():
        stats[g]=len(records)
        for i,r in enumerate(records[:cap]):
            pairs.append(dict(r,split="calibration" if i<cap//5 else "test"))
    return pairs,dict(stats)


def main(mx,sub,mv,asp,rep,lib,xw,source,out):
    stamp = clean()
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,shards=PINS,
         old=digest(mx/"input/manifest.json"),l5=digest(lib/"panel/manifest.json"),
         ncit=digest(xw/"panel/manifest.json"),wiki=digest(xw/"wiki/manifest.json")))
    keys,scafs,bits,desc = blocked(mx,sub,mv,asp,rep,lib,xw)
    n = len(keys)
    print("exclusions",n,flush=True)
    pairs,stats = select(mx,source,keys,scafs)
    check = verify_pairs(pairs)
    print(stats,check,flush=True)
    save(out/"pairs.json",pairs)
    rows = [dict(pageid=cid,smiles=sm,key=k) for pair in pairs
            for cid,sm,k in zip(pair["cid"],pair["smiles"],pair["key"],strict=True)]
    peak,motion = new_coordinates(mx,rows,bits,desc,out)
    old_rows = lines(mx/"input/cohort.jsonl")
    bounds = json.loads((mx/"input/bounds.json").read_bytes())
    refs = old_rows[slice(*bounds["prose_train"])]+old_rows[:4096]
    ref_fp = [components(Chem.MolFromSmiles(r[1]))[2] for r in refs]
    close = [DataStructs.BulkTanimotoSimilarity(components(Chem.MolFromSmiles(r["smiles"]))[2],
                                              ref_fp) for r in rows]
    np.savez(out/"distance.npz",prose=np.max(np.array(close)[:,:4096],axis=1),
             iupac=np.max(np.array(close)[:,4096:],axis=1))
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),excluded=n,
         pool=stats,check=check,split=Counter(r["split"] for r in pairs),
         motion=motion,matrix_peak_median=float(np.median(peak))))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

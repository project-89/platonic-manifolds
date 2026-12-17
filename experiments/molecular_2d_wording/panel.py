"""Assemble a new scaffolding-disjoint test panel without consulting any scores."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
import re
import sys

import pyarrow.parquet as pq

from experiments.molecular_2d_positions.panel import (
    GROUPS, L7, ROOT, SITE, ATOM, SOURCES, TIER, blocked, clean, digest, match,
    new_coordinates, populate, save, seal, single, verify, verify_pairs)

HERE = Path(__file__).parent
L8 = ROOT/"results/molecular_2d_positions"
EXTRA = json.loads((HERE/"sources.json").read_bytes())
CELLS = tuple(product(GROUPS, ("Br","Cl","F")))


def scan(src, out):
    """Use the L8 candidate filter on the next six large files of the same export."""
    stamp = clean()
    assert digest(src)==EXTRA[src.name]
    data = pq.ParquetFile(src)
    assert data.metadata.num_rows==1000000
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,source=src.name,sha256=EXTRA[src.name]))
    with (out/"records.jsonl").open("x") as f:
        for batch in data.iter_batches(batch_size=65536,columns=["CID","SMILES","iupac"]):
            for cid,s,text in zip(*(a.to_pylist() for a in batch.columns),strict=True):
                if (s and text and "phenyl" in text and "." not in s and SITE.search(text)
                    and len(re.findall("F|Cl|Br|I",s))==1 and not re.search(r"\[\d",s)):
                    print(json.dumps([int(cid),s,text]),file=f)
    seal(out)
    print("scanned",src.name,flush=True)


def records(old, extra):
    for f in SOURCES:
        sub = Path(f).stem
        assert digest(old/sub/"manifest.json")==digest(L8/"inputs"/sub/"manifest.json")
    candidates = populate(old)
    for f, pin in EXTRA.items():
        src = extra/Path(f).stem
        verify(src)
        lock = json.loads((src/"lock.json").read_bytes())
        assert (lock["source"],lock["sha256"])==(f,pin)
        with (src/"records.jsonl").open() as stream:
            for line in stream:
                cid,s,text = json.loads(line)
                m = SITE.search(text)
                key = text[:m.start()]+"@"+text[m.end(1):]
                candidates[key].setdefault(int(m[1]),(cid,s,text,ATOM[m[2]]))
    return candidates


def priority(text):
    return sha256(("M2D-L9/"+text).encode()).digest()


def select(candidates, keys, scaffolds):
    # One candidate per scaffold and cell in hash order. Cycle through the
    # nine cells, giving rarer cells first choice of shared scaffolds.
    pools = {c:{} for c in CELLS}
    for k in sorted((k for k,v in candidates.items() if len(v)>1),key=priority):
        by = {j:single(item,j,keys,scaffolds) for j,item in candidates[k].items()}
        for i,j in combinations(sorted(v for v,r in by.items() if r),2):
            pair = match(by[i],by[j])
            if pair:
                pools[pair["group"],pair["element"]].setdefault(pair["scaffold"],pair)
    order = sorted(CELLS,key=lambda c:len(pools[c]))
    streams = {c:iter(pools[c].values()) for c in order}
    selected = []
    for _ in range(100):
        row = {}
        for c in order:
            item = next((p for p in streams[c] if p["scaffold"] not in scaffolds
                         and not set(p["key"]) & keys),None)
            if not item:
                break
            row[c] = item
            scaffolds.add(item["scaffold"])
            keys.update(item["key"])
        if len(row)!=len(CELLS):
            break
        selected.extend(row[c] for c in CELLS)
    if len(selected)<9*20:
        raise ValueError("Too few fresh scaffolds for the balanced test")
    return selected,{"_".join(c):len(pools[c]) for c in CELLS}


def main(mx,sub,mv,asp,rep,lib,xw,old,extra,out):
    stamp = clean()
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,l8=digest(L8/"panel/manifest.json"),
          protocol=digest(HERE/"PROTOCOL.md"),extra={k:digest(extra/Path(k).stem/"manifest.json") for k in EXTRA}))
    keys,scaffolds,bits,desc = blocked(mx,sub,mv,asp,rep,lib,xw)
    for src in (L7,L8/"panel"):
        verify(src)
        for row in json.loads((src/"pairs.json").read_bytes()):
            keys.update(row["key"])
            scaffolds.add(row["scaffold"])
    for row in json.loads((L8/"panel/references.json").read_bytes()):
        keys.add(row["key"])
        scaffolds.add(row["scaffold"])
    before = len(keys)
    print("excluded",before,flush=True)
    pairs,stats = select(records(old,extra),keys,scaffolds)
    check = verify_pairs(pairs)
    print("selected",stats,check,flush=True)
    save(out/"pairs.json",pairs)
    rows = [dict(pageid=c,smiles=s,key=k) for q in pairs
            for c,s,k in zip(q["cid"],q["smiles"],q["key"],strict=True)]
    peak,motion = new_coordinates(mx,rows,bits,desc,out)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         excluded_keys=before,available=stats,check=check,per_cell=len(pairs)//9,
         motion=motion,groups=Counter(r["group"] for r in pairs)))
    seal(out)


if __name__=="__main__":
    {"scan":scan,"build":main}[sys.argv[1]](*map(Path,sys.argv[2:]))

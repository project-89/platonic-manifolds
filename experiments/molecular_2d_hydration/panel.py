"""I5G. Pair new FreeSolv structures before extracting any representations."""
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors

from experiments.molecular_2d_properties.panel import (
    ROOT, TIER, clean, digest, save, history, components, i5_panel, load_panel, i5d, i5e)
from experiments.molecular_2d_properties.prepare import design as i5f

HERE = ROOT/"results/molecular_2d_hydration"
REV = "6c7d19b4b565537365ffd22006aa2cd4643200c6"
SHA = "2d13f095713bc39b85f85dd7b4e5483fbb12fc694bf253bb1d92a4c4d484f260"
URL = f"https://raw.githubusercontent.com/MobleyLab/FreeSolv/{REV}/database.txt"
SEED = 891741
REFERENCES = 48  # pairs
CUTS = (-6., -4., -2., 0.)
A = ["Hydration is "+x+" favorable." for x in ("extremely","strongly","moderately","slightly","not")]
B = ["Moving from gas into water causes "+x+" in free energy." for x in
     ("a very large drop","a fairly large drop","a fairly small drop","a very small drop","no change or a rise")]


def previous(*paths):
    _, past, *_ = history(*paths)
    for prior in (i5_panel(),load_panel(),i5d()[0],i5e()[0],i5f()):
        past.update(r["ik14"] for r in prior["rows"])
    if len(past)!=113074:
        raise ValueError("Unexpected history")
    return past


def inventory(source, past):
    if digest(source)!=SHA:
        raise ValueError("FreeSolv input")
    pool, counts = [], Counter()
    for line in source.read_text().splitlines():
        if line.startswith("#"):
            continue
        # Ignore the compound name and both columns of computed values.
        idx,sm,_,dg,u,_,_,cite,_,note = (a.strip() for a in line.split(";",9))
        m = Chem.MolFromSmiles(sm)
        if m is None or "." in sm or Chem.GetFormalCharge(m)!=0:
            counts["structure"] += 1
            continue
        key,scaf,fp = components(m)
        if key in past:
            counts["prior"] += 1
            continue
        if len(key)!=14 or not 4<=m.GetNumHeavyAtoms()<=50:
            counts["size"] += 1
            continue
        value = float(dg)
        row = dict(id=idx,smiles=sm,ik14=key,scaffold=scaf,heavy=m.GetNumHeavyAtoms(),
                   mass=Descriptors.MolWt(m),dg=value,uncertainty=float(u),citation=cite,
                   default="default" in note.lower(),band=int(np.searchsorted(CUTS,value,side="right")))
        pool.append((row,fp))
    return pool,counts


def possible(a,b):
    return (a["heavy"]==b["heavy"] and a["band"]!=b["band"] and
            max(a["mass"],b["mass"])<=1.10*min(a["mass"],b["mass"]) and
            abs(a["dg"]-b["dg"])>=max(2.,2*math.hypot(a["uncertainty"],b["uncertainty"])))


def allocate(source, *paths):
    past = previous(*paths)
    pool, counts = inventory(source,past)
    rng = np.random.default_rng(SEED)
    rows,fps,keys,rings = [],[],set(),set()
    for i in rng.permutation(len(pool)):
        r,fp = pool[i]
        if (r["ik14"] in keys or r["scaffold"] in rings or
                (fps and max(DataStructs.BulkTanimotoSimilarity(fp,fps))>=.70)):
            counts["similar"] += 1
            continue
        keys.add(r["ik14"])
        if r["scaffold"]:
            rings.add(r["scaffold"])
        rows.append(r)
        fps.append(fp)
    graph = nx.Graph()
    for i,j in combinations(range(len(rows)),2):
        a,b = rows[i],rows[j]
        if possible(a,b):
            gap = abs(a["mass"]-b["mass"])/min(a["mass"],b["mass"])
            graph.add_edge(i,j,weight=-round(gap*1e6))
    pairs = sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph,maxcardinality=True))
    order = rng.permutation(len(pairs))
    chosen = [rows[i] for k in order for i in pairs[k]]
    counts["unmatched"] = len(rows)-len(chosen)
    if len(pairs)<=REFERENCES or len({r["band"] for r in chosen[:2*REFERENCES]})!=len(CUTS)+1:
        raise ValueError("Insufficient band coverage")
    return dict(tier=TIER,seed=SEED,source=URL,sha256=SHA,history=len(past),rejected=dict(counts),
                reference_pairs=REFERENCES,test_pairs=len(pairs)-REFERENCES,cuts=CUTS,rows=chosen)


def texts():
    return dict(tier=TIER,rows=[dict(family=label,band=i,text=text)
        for label,phrases in (("A",A),("B",B)) for i,text in enumerate(phrases)])


if __name__=="__main__":
    commit = clean()
    dest = Path(sys.argv[1])
    p = allocate(*map(Path,sys.argv[2:]))
    dest.mkdir()
    save(dest/"panel.json",p)
    save(dest/"texts.json",texts())
    save(dest/"lock.json",dict(tier=TIER,commit=commit,panel=digest(dest/"panel.json"),
                               texts=digest(dest/"texts.json")))
    print({k:v for k,v in p.items() if k!="rows"})
    for group in (p["rows"][:2*REFERENCES],p["rows"][2*REFERENCES:]):
        print(len(group),Counter(r["band"] for r in group),
              "negative pairs",sum(max(a["dg"],b["dg"])<0 for a,b in zip(group[::2],group[1::2])))

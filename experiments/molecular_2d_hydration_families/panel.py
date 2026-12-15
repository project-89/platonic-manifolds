"""Allocate pairs jointly, before extracting their representations."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, DataStructs
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

from .sources import HERE, inventory, history, old, henry, PDF, CHEM, PUBCHEM
from experiments.molecular_2d_hydration_matched.measure import strata

GROUPS = ("ufz_1","sander_V","ufz_2")
TIER, clean, digest, save = old.TIER, old.clean, old.digest, old.save


def possible(a,b):
    lo,hi = sorted((a,b),key=lambda r:r["dg"])
    return (a["source"]==b["source"] and a["ref"]==b["ref"] and
            a["ik14"]!=b["ik14"] and a["heavy"]==b["heavy"] and
            max(a["mass"],b["mass"])<=1.1*min(a["mass"],b["mass"]) and
            abs(a["logp"]-b["logp"])<=.25 and a["band"]!=b["band"] and
            hi["high"]<0 and hi["low"]-lo["high"]>=2.)


def proposals(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["source"],r["ref"],r["heavy"]].append(r)
    edges = {}
    for bucket in sorted(buckets):
        for a,b in combinations(sorted(buckets[bucket],key=lambda r:r["full"]),2):
            if possible(a,b):
                edges.setdefault((a["source"],a["ik14"],b["ik14"]),(a,b))
    return [edges[k] for k in sorted(edges)]


def conflicts(edges):
    used,fp = defaultdict(set),{}
    for i,pair in enumerate(edges):
        for r in pair:
            key = r["ik14"]
            used[key].add(i)
            if r["scaffold"]:
                used["ring",r["scaffold"]].add(i)
            fp[key] = old.components(Chem.MolFromSmiles(r["smiles"]))[-1]
    for a,b in combinations(fp,2):
        if DataStructs.TanimotoSimilarity(fp[a],fp[b])>=.50:
            used["similar",a,b] = used[a] | used[b]
    return [sorted(v) for v in used.values() if len(v)>1]


def choose(edges):
    # Count direct pairs first, then same-citation V, then category-matched type 2.
    # With radix n+1, no combination of lower priorities can buy a higher one.
    n = len(edges)
    rows = conflicts(edges)
    ij = [(i,j) for i,row in enumerate(rows) for j in row]
    mat = coo_matrix((np.ones(len(ij)),([i for i,j in ij],[j for i,j in ij])),
                     shape=(len(rows),n)).tocsc()
    objective = [-(n+1)**(2-GROUPS.index(a["source"]))+
                 (abs(a["logp"]-b["logp"])+1e-6*i/n)/n for i,(a,b) in enumerate(edges)]
    result = milp(objective,integrality=1,bounds=Bounds(0,1),
                  constraints=LinearConstraint(mat,0,1),options={"mip_rel_gap":0})
    if not result.success:
        raise ValueError(result.message)
    selected = [e for e,x in zip(edges,result.x) if x>.5]
    return {key:[r for a,b in selected if a["source"]==key for r in (a,b)] for key in GROUPS}


def flatten(groups):
    return [r for key in GROUPS for r in groups[key]]


def check(groups):
    pairs = []
    for k in GROUPS:
        rows = groups[k]
        if not rows or len(rows)%2 or any(r["source"]!=k or r["ref_peak"]>=.70 for r in rows):
            raise ValueError("Panel membership")
        pairs.extend(zip(rows[::2],rows[1::2]))
    if not all(possible(a,b) for a,b in pairs) or conflicts(pairs):
        raise ValueError("Pair overlap or mismatch")
    fps = [[old.components(Chem.MolFromSmiles(r["smiles"]))[-1] for r in pair] for pair in pairs]
    return max(DataStructs.TanimotoSimilarity(a,b) for x,y in combinations(fps,2) for a in x for b in y)


def panel():
    path = HERE/"panel"
    if digest(path/"panel.json")!=json.loads((path/"lock.json").read_bytes())["panel"]:
        raise ValueError("Panel seal")
    body = json.loads((path/"panel.json").read_bytes())
    check(body["groups"])
    return body["groups"]


def build(dest,archive,pdf,wheel,*args):
    stamp = clean()
    past = history(*args)
    rows = inventory(archive,pdf,wheel,past)
    edges = proposals(rows)
    groups = choose(edges)
    peak = check(groups)
    if past.intersection(r["ik14"] for r in flatten(groups)):
        raise ValueError("Prior structure")
    counts = {k:dict(Counter(map(str,strata(groups[k])))) for k in GROUPS}
    dest.mkdir()
    save(dest/"panel.json",dict(tier=TIER,history=len(past),groups=groups,logp_order=counts,
         inventory=Counter(r["source"] for r in rows),edges=Counter(a["source"] for a,b in edges),
         max_cross_pair_similarity=peak,structures=PUBCHEM,sql=henry.SHA,pdf=PDF,wheel=CHEM,
         original=digest(old.HERE/"panel/lock.json"),matched=digest(henry.HERE/"panel/lock.json")))
    save(dest/"lock.json",dict(tier=TIER,commit=stamp,panel=digest(dest/"panel.json")))
    print(counts,peak)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

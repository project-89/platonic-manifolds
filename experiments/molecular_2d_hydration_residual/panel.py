"""I5J. New matched pairs after the I5I exclusion, allowing one heavy atom of slack."""
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

from rdkit import Chem, DataStructs

from experiments.molecular_2d_hydration_families import panel as prior
from experiments.molecular_2d_hydration_families.panel import (
    TIER, GROUPS, clean, digest, flatten, save, strata)
from experiments.molecular_2d_hydration_families.sources import (
    old, inventory, history, PDF, CHEM, PUBCHEM, henry)

HERE = old.ROOT/"results/molecular_2d_hydration_residual"


def possible(a,b):
    lo,hi = sorted((a,b),key=lambda r:r["dg"])
    return (a["source"]==b["source"] and a["ref"]==b["ref"] and
            a["ik14"]!=b["ik14"] and abs(a["heavy"]-b["heavy"])<=1 and
            max(a["mass"],b["mass"])<=1.1*min(a["mass"],b["mass"]) and
            abs(a["logp"]-b["logp"])<=.25 and a["band"]!=b["band"] and
            hi["high"]<0 and hi["low"]-lo["high"]>=2.)


def proposals(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["source"],r["ref"]].append(r)
    edges = {}
    for bucket in sorted(buckets):
        for a,b in combinations(sorted(buckets[bucket],key=lambda r:r["full"]),2):
            if possible(a,b):
                edges.setdefault((a["source"],a["ik14"],b["ik14"]),(a,b))
    return [edges[k] for k in sorted(edges)]


def check(groups):
    earlier = {r["ik14"] for r in prior.flatten(prior.panel())}
    pairs = []
    for k in GROUPS:
        rows = groups[k]
        if not rows or len(rows)%2 or any(r["source"]!=k or r["ref_peak"]>=.70 or
                                            r["ik14"] in earlier for r in rows):
            raise ValueError("Membership or prior overlap")
        pairs.extend(zip(rows[::2],rows[1::2]))
    if not all(possible(a,b) for a,b in pairs) or prior.conflicts(pairs):
        raise ValueError("Matching or pair overlap")
    fps = [[old.components(Chem.MolFromSmiles(r["smiles"]))[-1] for r in pair] for pair in pairs]
    return max(DataStructs.TanimotoSimilarity(a,b) for x,y in combinations(fps,2) for a in x for b in y)


def panel():
    path = HERE/"panel"
    if digest(path/"panel.json")!=json.loads((path/"lock.json").read_bytes())["panel"]:
        raise ValueError("Panel seal")
    body = json.loads((path/"panel.json").read_bytes())
    if body["previous"]!=digest(prior.HERE/"panel/lock.json"):
        raise ValueError("I5I pin")
    check(body["groups"])
    return body["groups"]


def build(dest,archive,pdf,wheel,*args):
    stamp = clean()
    past = history(*args)
    past.update(r["ik14"] for r in flatten(prior.panel()))
    rows = inventory(archive,pdf,wheel,past)
    same = prior.choose(prior.proposals(rows))
    edges = proposals(rows)
    groups = prior.choose(edges)
    peak = check(groups)
    if past.intersection(r["ik14"] for r in flatten(groups)):
        raise ValueError("Prior structure")
    def counts(g):
        return {k:dict(Counter(map(str,strata(g[k])))) for k in GROUPS}
    dest.mkdir()
    save(dest/"panel.json",dict(tier=TIER,history=len(past),groups=groups,logp_order=counts(groups),
         exact_size_feasibility=counts(same),previous=digest(prior.HERE/"panel/lock.json"),
         inventory=Counter(r["source"] for r in rows),edges=Counter(a["source"] for a,b in edges),
         max_cross_pair_similarity=peak,structures=PUBCHEM,sql=henry.SHA,pdf=PDF,wheel=CHEM))
    save(dest/"lock.json",dict(tier=TIER,commit=stamp,panel=digest(dest/"panel.json")))
    print(counts(groups),peak)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

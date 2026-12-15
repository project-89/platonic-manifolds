"""I5H. Fix size, logP and favorable-transfer conditions before scoring."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors

from experiments.molecular_2d_hydration import panel as prior
from experiments.molecular_2d_hydration.prepare import panel as original
from experiments.molecular_2d_hydration.panel import TIER, clean, components, digest, save
from .sources import HERE, SHA, MANIFEST, henry

LIMIT = .25
C = ["The thermodynamic preference for water over the gas phase is "+word+"."
     for word in ("extreme","strong","modest","weak","absent")]
D = ["Upon entering water, free energy decreases "+word+"."
     for word in ("dramatically","substantially","somewhat","slightly")]
D.append("Upon entering water, free energy does not decrease.")


def texts():
    return dict(tier=TIER,rows=[dict(family=k,band=i,text=t)
                for k,lst in (("C",C),("D",D)) for i,t in enumerate(lst)])


def free(rows):
    return [dict(r,logp=Descriptors.MolLogP(Chem.MolFromSmiles(r["smiles"]))) for r in rows]


def possible(a,b):
    if max(a["dg"],b["dg"])>=0 or abs(a["logp"]-b["logp"])>LIMIT:
        return False
    if a["ik14"]==b["ik14"] or a["heavy"]!=b["heavy"] or a["band"]==b["band"]:
        return False
    if max(a["mass"],b["mass"])>1.10*min(a["mass"],b["mass"]):
        return False
    if "observations" in a:
        low,high = sorted((a,b),key=lambda r:r["dg"])
        return high["minimum"]-low["maximum"]>=2.
    return prior.possible(a,b)


def match(pool,refs):
    # Exclude close references. No reference updates or optimization against a model.
    fps = [components(Chem.MolFromSmiles(r["smiles"]))[-1] for r in refs]
    by_key = {}
    for row in pool:
        fp = components(Chem.MolFromSmiles(row["smiles"]))[-1]
        peak = max(DataStructs.BulkTanimotoSimilarity(fp,fps))
        if peak<.70 and row["dg"]<0:
            by_key.setdefault(row["ik14"],dict(row,ref_peak=peak))
    rows = list(by_key.values())
    graph = nx.Graph()
    for i,j in combinations(range(len(rows)),2):
        a,b = rows[i],rows[j]
        if possible(a,b):
            graph.add_edge(i,j,weight=-round(1e6*abs(a["logp"]-b["logp"])))
    pairs = sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph,maxcardinality=True))
    return [rows[i] for pair in pairs for i in pair]


def consistency(fs,obs):
    known = {Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"])):r["dg"] for r in fs}
    return [dict(key=r["full"],fs=known[r["full"]],henry=r["dg"]) for r in obs if r["full"] in known]


def select(archive,database,past):
    old = original()["rows"]
    refs = old[:96]
    fs = [r for r,_ in prior.inventory(database,set())[0]]
    all_fs = {r["ik14"] for r in fs}
    obs = henry(archive)
    eligible = [r for r in obs if r["ik14"] not in past|all_fs and r["maximum"]<0
                and r["maximum"]-r["minimum"]<=1.
                and np.searchsorted(prior.CUTS,r["minimum"],side="right")==r["band"]
                and np.searchsorted(prior.CUTS,r["maximum"],side="right")==r["band"]]
    panels = dict(henry=match(eligible,refs),
                  fresh=match(free([r for r in fs if r["ik14"] not in past]),refs),
                  reused=match(free(old[96:]),refs))
    rows = [r for v in panels.values() for r in v]
    if len({r["ik14"] for r in refs+rows})!=len(refs+rows):
        raise ValueError("Connectivity overlap")
    return dict(tier=TIER,history=len(past),sander=SHA,pubchem=MANIFEST,free=prior.SHA,
                refs=digest(prior.HERE/"panel/panel.json"),limit=LIMIT,eligible=len(eligible),
                overlap_check=consistency(fs,obs),panels=panels)


if __name__=="__main__":
    stamp = clean()
    dest,archive,database,*paths = map(Path,sys.argv[1:])
    past = prior.previous(*paths)
    past.update(r["ik14"] for r in original()["rows"])
    p = select(archive,database,past)
    dest.mkdir()
    save(dest/"panel.json",p)
    save(dest/"texts.json",texts())
    save(dest/"lock.json",dict(tier=TIER,commit=stamp,panel=digest(dest/"panel.json"),
                               texts=digest(dest/"texts.json")))
    for key,rows in p["panels"].items():
        print(key,len(rows)//2,Counter(np.sign((np.round(a["logp"],6)-np.round(b["logp"],6))*(a["dg"]-b["dg"]))
                                    for a,b in zip(rows[::2],rows[1::2])))

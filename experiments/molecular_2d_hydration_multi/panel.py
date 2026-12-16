"""Build reciprocal matched pairs without looking at molecular or language outcomes."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys
import xml.etree.ElementTree as ET
import zipfile

import networkx as nx
from rdkit import Chem, DataStructs

from experiments.molecular_2d_hydration_families import sources as f
from experiments.molecular_2d_hydration_residual import panel as prior
from .language import HERE, TIER, clean, digest, save

BRADLEY = "23f3487c21b227065d514a04b34d733808bd9d6b105cd621aadc18f134fe4b7a"
TASKS = ("melting","hydration")


def melting(path):
    """Use the published mpC entry from Bradley Double Plus Good v1, in Celsius."""
    if digest(path)!=BRADLEY:
        raise ValueError("Melting data pin")
    records = defaultdict(list)
    with zipfile.ZipFile(path) as z:
        ss = ["".join(el.itertext()) for el in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
    if len(sheet)!=3042:
        raise ValueError("Unexpected worksheet")
    for row in sheet[1:]:
        r = {c.attrib["r"][0]:ss[int(c[0].text)] if c.get("t")=="s" else float(c[0].text)
             for c in row if len(c)}
        if "." in r["C"]:
            continue
        mol = Chem.MolFromSmiles(r["C"])
        if mol is None:
            continue
        key = Chem.MolToInchiKey(mol)
        records[key].append(dict(row=int(row.attrib["r"]),mp=r["D"],count=int(r["H"]),
                                 minimum=r["I"],maximum=r["J"]))
    valid = {}
    for k,group in records.items():
        r = group[0]
        if (len(group)==1 and r["count"]>=2 and .009999<=r["maximum"]-r["minimum"]<=5.000001
                and r["minimum"]-1e-6<=r["mp"]<=r["maximum"]+1e-6):
            valid[k] = r
    return valid


def band(dg,mp):
    return [int(dg>=-4)+int(dg>=-2),int(mp>=-60)+int(mp>=0)]


def join(rows,thermal):
    groups = defaultdict(list)
    for r in rows:
        groups[r["ik14"]].append(r)
    out = []
    for _,group in sorted(groups.items()):
        keys = {Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"])) for r in group}
        if len(keys)!=1:
            continue
        key = keys.pop()
        if key not in thermal:
            continue
        low = min(r.get("low",r["dg"]) for r in group)
        high = max(r.get("high",r["dg"]) for r in group)
        if high>=0 or high-low>1 or band(low,0)!=band(high,0):
            continue
        dg = median(r["dg"] for r in group)
        mp = thermal[key]
        r = group[0]
        out.append(dict(ik14=r["ik14"],full=key,smiles=r["smiles"],mass=r["mass"],heavy=r["heavy"],
            scaffold=r["scaffold"],dg=dg,low=low,high=high,mp=mp["mp"],bands=band(dg,mp["mp"]),
            bradley=mp,observations=group))
    return out


def fp(r):
    return f.old.components(Chem.MolFromSmiles(r["smiles"]))[-1]


def exclude(rows,refs):
    """No near duplicates, even across different pairs. Reference pool fixed first."""
    fps = [fp(r) for r in refs]
    rings = {r["scaffold"] for r in refs if r["scaffold"]}
    keep = []
    for r in rows:
        x = fp(r)
        peak = max(DataStructs.BulkTanimotoSimilarity(x,fps))
        if peak>=.70 or r["scaffold"] in rings:
            continue
        keep.append(dict(r,ref_peak=max(DataStructs.BulkTanimotoSimilarity(x,fps[:len(refs)]))))
        fps.append(x)
        if r["scaffold"]:
            rings.add(r["scaffold"])
    return keep


def possible(a,b,task):
    h,t = a["bands"]
    g,u = b["bands"]
    dh = max(a["high"],b["high"])-min(a["low"],b["low"])
    dm = abs(a["mp"]-b["mp"])
    if task=="melting":
        return h==g and t!=u and dh<=.5 and dm>=40
    if task=="hydration":
        return t==u and h!=g and dm<=7 and max(a["low"],b["low"])-min(a["high"],b["high"])>=2
    if task=="fit":
        return (h==g and t!=u and dm>=40) or (h!=g and t==u and dh>=2)
    raise KeyError(task)


def match(rows,task):
    """Maximize count, then prefer close mass and a small residual gap."""
    graph = nx.Graph()
    for i,j in combinations(range(len(rows)),2):
        a,b = rows[i],rows[j]
        if possible(a,b,task):
            size = abs(a["mass"]-b["mass"])/min(a["mass"],b["mass"])
            held = (abs(a["dg"]-b["dg"])/2 if a["bands"][0]==b["bands"][0]
                    else abs(a["mp"]-b["mp"])/40)
            graph.add_edge(i,j,weight=-round((size+held)*1e6))
    return sorted(sorted(pair) for pair in nx.max_weight_matching(graph,maxcardinality=True))


def check(body):
    rows = body["rows"]
    n = body["nref"]
    if len({r["ik14"] for r in rows})!=len(rows) or any(
            r["bands"]!=band(r["dg"],r["mp"]) or r["dg"]>=0 for r in rows):
        raise ValueError("Split or bands")
    for name,pairs in body["pairs"].items():
        ids = [i for pair in pairs for i in pair]
        if (not ids or len(ids)!=len(set(ids)) or any((i<n)!=(name=="fit") for i in ids)
                or any(not possible(rows[i],rows[j],name) for i,j in pairs)):
            raise ValueError(name)


def panel():
    path = HERE/"panel"
    if digest(path/"panel.json")!=json.loads((path/"lock.json").read_bytes())["panel"]:
        raise ValueError("Panel pin")
    body = json.loads((path/"panel.json").read_bytes())
    check(body)
    return body


def build(dest,bradley,archive,pdf,wheel,*args):
    stamp = clean()
    past = f.history(*args)
    for p in (prior,prior.prior):
        past.update(r["ik14"] for r in p.flatten(p.panel()))
    thermal = melting(bradley)
    refs = join(f.i5g()["rows"],thermal)
    candidates = [r for r in f.inventory(archive,pdf,wheel,past) if r["source"] in ("ufz_1","sander_M")]
    records = f.external(archive)
    registry = f.registry(records,f.pubchem(records),wheel)
    candidates = [r for r in candidates if r["source"]!="ufz_1"
                  or set(registry[r["cas"]])=={r["full"]}]
    eligible = join(candidates,thermal)
    tests = exclude(eligible,refs)
    if past.intersection(r["ik14"] for r in tests):
        raise ValueError("History overlap")
    n = len(refs)
    pairs = dict(fit=match(refs,"fit"))
    for k in TASKS:
        pairs[k] = [[n+i,n+j] for i,j in match(tests,k)]
    body = dict(tier=TIER,history=len(past),nref=n,rows=refs+tests,pairs=pairs,
        thermal=len(thermal),direct=Counter(r["source"] for r in candidates),joined=len(eligible),
        bradley=BRADLEY,structures=f.PUBCHEM,sql=f.henry.SHA,pdf=f.PDF,wheel=f.CHEM,free=f.old.SHA)
    check(body)
    dest.mkdir()
    save(dest/"panel.json",body)
    save(dest/"lock.json",dict(tier=TIER,commit=stamp,panel=digest(dest/"panel.json")))
    print(len(past),n,len(eligible),len(tests),{k:len(p) for k,p in pairs.items()})


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

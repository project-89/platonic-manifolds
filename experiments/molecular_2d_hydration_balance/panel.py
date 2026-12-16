"""I5M. Fresh structure inventory and exact balance within held bands."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from rdkit import Chem
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from experiments.molecular_2d_hydration_multi import panel as last
from experiments.molecular_2d_hydration_multi.panel import (
    TIER, TASKS, clean, digest, save, f, prior, possible)

HERE = f.old.ROOT/"results/molecular_2d_hydration_balance"
BRADLEY = "e8a66818609bbad6b9a67844cd98cf5d18098724b9f5fd8e0413aaf97775aa12"
GROUPS = ("direct","reserved","indirect")
VARIABLE = {"melting":"mp","hydration":"dg"}


def melting(path):
    """Bradley Open v2, published mpC observations, honoring exclusions before grouping."""
    if digest(path)!=BRADLEY:
        raise ValueError("Bradley v2 pin")
    records = defaultdict(list)
    with zipfile.ZipFile(path) as z:
        ss = ["".join(el.itertext()) for el in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
    if len(rows)!=28646:
        raise ValueError("Worksheet row count")
    for row in rows[1:]:
        cells = {c.attrib["r"][0]:ss[int(c[0].text)] if c.get("t")=="s" else c[0].text
                 for c in row if len(c) and c.attrib["r"][0] in "CDGHI"}
        sm = cells.get("C")
        if (cells.get("H") or cells.get("I") or not sm or "." in sm
                or not cells.get("D") or cells.get("G")=="EPISuite-ChemSpider"):
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            continue
        records[Chem.MolToInchiKey(mol)].append(dict(row=int(row.attrib["r"]),
            mp=float(cells["D"]),source=cells.get("G")))
    result = {}
    for k,group in records.items():
        values = [r["mp"] for r in group]
        if max(values)-min(values)<=5.000001:
            result[k] = dict(mp=median(values),observations=group)
    return result


def direction(a,b,task):
    """Positive means the larger *numerical* property belongs to the heavier molecule."""
    dm = a["mass"]-b["mass"]
    if abs(dm)<=1e-4:
        return 0
    key = VARIABLE[task]
    return 1 if dm*(a[key]-b[key])>0 else -1


def match(rows,task,gap_check=False):
    """Disjoint max cardinality with zero net mass sign in every held band."""
    axis = TASKS.index(task)
    edges = []
    for i,j in combinations(range(len(rows)),2):
        a,b = rows[i],rows[j]
        sign = direction(a,b,task)
        if not sign or not possible(a,b,task):
            continue
        size = abs(a["mass"]-b["mass"])/max(a["mass"],b["mass"])
        gap = abs(a["dg"]-b["dg"])/.5 if task=="melting" else abs(a["mp"]-b["mp"])/7
        block = (a["bands"][axis],int(abs(a["mass"]-b["mass"])//25) if gap_check else 0)
        edges.append((i,j,sign,block,round(10000*(size+gap))))
    if not edges:
        return []
    n = len(rows)
    blocks = sorted({e[3] for e in edges})
    a = np.zeros((n+len(blocks),len(edges)))
    for c,(i,j,d,held,_) in enumerate(edges):
        a[[i,j],c] = 1
        a[n+blocks.index(held),c] = d
    # The total tie-break penalty of any matching is less than one pair.
    cost = -1+np.array([e[-1] for e in edges])/(20001*n)
    fit = milp(cost,integrality=1,bounds=Bounds(0,1),
               constraints=LinearConstraint(csc_matrix(a),0,np.r_[np.ones(n),np.zeros(len(blocks))]),
               options={"mip_rel_gap":0.})
    if not fit.success:
        raise RuntimeError(fit.message)
    return [list(e[:2]) for e,x in zip(edges,fit.x) if x>.5]


def reserved(fs,seen):
    """Return previously unpaired FreeSolv entries separately from new sources."""
    out = []
    for r,_ in f.old.inventory(fs,seen)[0]:
        m = Chem.MolFromSmiles(r["smiles"])
        if (r["dg"]<0 and r["ik14"] not in f.BANNED_KEYS and
                not any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms())
                and not any(m.HasSubstructMatch(pat) for pat in f.henry.EXCLUDE)):
            out.append(dict(r,source="reserved_freesolv"))
    return out


def inventory(archive,pdf,wheel,fs,*paths):
    before = f.old.previous(*paths)
    before.update(r["ik14"] for r in f.i5g()["rows"])
    before.update(r["ik14"] for rows in f.i5h().values() for r in rows)
    for p in (prior,prior.prior):
        before.update(r["ik14"] for r in p.flatten(p.panel()))
    before.update(r["ik14"] for r in last.panel()["rows"])
    past = before | {r["ik14"] for r,_ in f.old.inventory(fs,set())[0]}
    items = f.inventory(archive,pdf,wheel,past)
    records = f.external(archive)
    registry = f.registry(records,f.pubchem(records),wheel)
    direct_keys = {r["ik14"] for r in items if r["source"] in ("ufz_1","sander_M")}
    valid = [r for r in items if not r["source"].startswith("ufz_")
             or set(registry[r["cas"]])=={r["full"]}]
    return before,past,dict(direct=[r for r in valid if r["source"] in ("ufz_1","sander_M")],
        reserved=reserved(fs,before),indirect=[r for r in valid if r["ik14"] not in direct_keys])


def check(body):
    rows = body["rows"]
    if len(set(r["ik14"] for r in rows))!=len(rows):
        raise ValueError("Overlapping structure keys")
    for group in GROUPS:
        for task in TASKS:
            ids,net = [],Counter()
            for i,j in body["pairs"][group][task]:
                a,b = rows[i],rows[j]
                sign = direction(a,b,task)
                if (not sign or a["group"]!=group or b["group"]!=group or not possible(a,b,task)):
                    raise ValueError("Eligibility")
                ids.extend((i,j))
                net[a["bands"][TASKS.index(task)]] += sign
            if len(ids)!=len(set(ids)) or any(net.values()):
                raise ValueError("Disjointness or balance")


def sensitivity(body):
    extra = {}
    for group in ("direct","indirect"):
        ids = [i for i,r in enumerate(body["rows"]) if r["group"]==group]
        rows = [body["rows"][i] for i in ids]
        extra[group+"_gap"] = {}
        for task in TASKS:
            picked = match(rows,task,gap_check=True)
            net = Counter()
            for i,j in picked:
                a,b = rows[i],rows[j]
                key = (a["bands"][TASKS.index(task)],int(abs(a["mass"]-b["mass"])//25))
                net[key] += direction(a,b,task)
            if (any(net.values()) or len({i for p in picked for i in p})!=2*len(picked)
                    or any(not possible(rows[i],rows[j],task) for i,j in picked)):
                raise ValueError("Gap match")
            extra[group+"_gap"][task] = [[ids[i],ids[j]] for i,j in picked]
    return extra


def panel():
    folder = HERE/"panel"
    if digest(folder/"panel.json")!=json.loads((folder/"lock.json").read_bytes())["panel"]:
        raise ValueError("Panel seal")
    body = json.loads((folder/"panel.json").read_bytes())
    check(body)
    return body


def build(dest,bradley,*paths):
    commit = clean()
    thermal = melting(bradley)
    before,past,sets = inventory(*paths)
    previous = last.panel()
    refs = previous["rows"][:previous["nref"]]
    rows,pairs,counts = [],{},{}
    for group in GROUPS:
        joined = last.join(sets[group],thermal)
        eligible = last.exclude(joined,refs)
        if (before if group=="reserved" else past).intersection(r["ik14"] for r in eligible):
            raise ValueError("Prior structures")
        start = len(rows)
        pairs[group] = {task:[[start+i,start+j] for i,j in match(eligible,task)] for task in TASKS}
        counts[group] = dict(inventory=len(set(r["ik14"] for r in sets[group])),
                             joined=len(joined),eligible=len(eligible))
        rows.extend(dict(r,group=group) for r in eligible)
    body = dict(tier=TIER,rows=rows,pairs=pairs,counts=counts,history=len(past),
        reserved_history=len(before),thermal=len(thermal),bradley=BRADLEY,structures=f.PUBCHEM,
        sql=f.henry.SHA,pdf=f.PDF,wheel=f.CHEM,free=f.old.SHA,previous=digest(last.HERE/"panel/lock.json"))
    check(body)
    dest.mkdir()
    save(dest/"panel.json",body)
    save(dest/"lock.json",dict(tier=TIER,commit=commit,panel=digest(dest/"panel.json")))
    print(counts,{g:[len(v[t]) for t in TASKS] for g,v in pairs.items()})


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

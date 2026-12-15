"""I5I source inventory. Direct measurements and indirect gas/water estimates remain distinct."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors

from experiments.molecular_2d_hydration import panel as old
from experiments.molecular_2d_hydration_matched import sources as henry
from experiments.molecular_2d_hydration_matched.prepare import panel as i5h
from experiments.molecular_2d_hydration.prepare import panel as i5g

HERE = old.ROOT/"results/molecular_2d_hydration_families"
PDF = "5f82079a723372648063c8cbb5e17ef19a3a32b79d9dddb527e70b98e69d4f68"
CHEM = "f85ef7f36e77fee634686c26562929ee61026cd548d89cebd57b2251ca843d6e"
PUBCHEM = "3bdf7f6a1135145d4edb72e39f2cdfd1265d98c78af4a89cb277a74442dea536"
BANNED = {"96-47-9","534-22-5"}
BANNED_KEYS = {"SMNOERSLNYGGOU","MLWGAEVSWJXOQJ"}


def history(fs,*paths):
    past = old.previous(*paths)
    past.update(r["ik14"] for r in i5g()["rows"])
    past.update(r["ik14"] for rows in i5h().values() for r in rows)
    past.update(r["ik14"] for r,_ in old.inventory(fs,set())[0])
    return past


def external(archive):
    """Read SQL as text only. Keep the same Hcp and bibliographic conventions as I5H."""
    if old.digest(archive)!=henry.SHA:
        raise ValueError("Sander archive")
    with zipfile.ZipFile(archive) as z:
        lines = z.read("henry-5.0.0.sql").decode().splitlines()
    rows = []
    for i,line in enumerate(lines):
        if line.startswith("INSERT INTO species"):
            name,_,_,cas,key = [s.strip()[1:-2] for s in lines[i+1:i+6]]
        elif line.startswith("INSERT INTO henry("):
            if f"iupac='{name}'" not in lines[i+4]:
                raise ValueError("Species association")
            h = henry.parse(lines[i+1].strip()[1:-2])
            rows.append(dict(key=key,cas=cas,kind=lines[i+3].strip()[1:-2],h=h,
                             ref=lines[i+5].split("'")[1],line=i+1,flag=False))
        elif line.startswith("INSERT INTO henry_notes"):
            rows[-1]["flag"] = True
    return [r for r in rows if not r["flag"] and r["h"] and r["kind"] in ("M","V","L","R")
            and len(r["key"])==27]


def pubchem(records):
    # L and R expand the structure index only. Their energies never enter a test.
    keys = sorted({r["key"] for r in records if henry.energy(r["h"])<0})
    folder = HERE/"structures"
    if old.digest(folder/"manifest.json")!=PUBCHEM:
        raise ValueError("Structure page pin")
    seals = json.loads((folder/"manifest.json").read_bytes())
    out = {}
    for offset in range(0,len(keys),48):
        file = folder/f"{offset}.json"
        if old.digest(file)!=seals[file.name]:
            raise ValueError("PubChem response")
        block = set(keys[offset:offset+48])
        table = json.loads(file.read_bytes())["PropertyTable"]["Properties"]
        for r in sorted(table,key=lambda v:v["CID"]):
            k = r["InChIKey"]
            if k in block and k not in out:
                mol = Chem.MolFromSmiles(r["SMILES"])
                if mol is not None and Chem.MolToInchiKey(mol)==k:
                    out[k] = (r["SMILES"],r["CID"])
    return out


def registry(records,pc,wheel):
    if old.digest(wheel)!=CHEM:
        raise ValueError("Identifier table")
    cas = defaultdict(dict)
    with zipfile.ZipFile(wheel) as z:
        for path in sorted(z.namelist()):
            if path.endswith(".tsv") and "chemical identifiers" in path:
                for line in z.read(path).decode().splitlines():
                    f = line.split("\t")
                    if len(f)>6:
                        cas[f[1]][f[6]] = f[4]
    for r in records:
        if r["key"] in pc:
            cas[r["cas"]][r["key"]] = pc[r["key"]][0]
    return cas


def table(pdf):
    """Table S4 uses log10(c_air / c_water), at 25 degrees Celsius."""
    if old.digest(pdf)!=PDF:
        raise ValueError("Table S4 pin")
    raw = subprocess.check_output(["pdftotext","-layout","-f","6","-l","54",str(pdf),"-"]).decode()
    pattern = re.compile(r"(\d+-\d\d-\d)\s+([-−]?\d+\.?\d*)\s+([1234])\s+[TP]\s+[12]\s+([DOM])\s*$")
    rows = []
    for line in raw.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        cas,value,kind,ref = match.groups()
        no = re.match(r"\s*(\d+)\s",line)
        # On S51 Poppler moves two index labels onto the preceding line.
        index = {"13674-87-8":2473,"62-73-7":2474}.get(cas)
        if index is None:
            index = int(no[1])
        dg = float(value.replace("−","-"))*math.log(10.)*henry.RT/4184.
        rows.append((index,cas,kind,ref,dg))
    if len(rows)!=2576 or len({x[0] for x in rows})!=len(rows):
        raise ValueError("Check Poppler version or table layout")
    return rows


def structure(key,sm,past,refs):
    if "." in sm or key[:14] in past or key[:14] in BANNED_KEYS:
        return None
    m = Chem.MolFromSmiles(sm)
    if (m is None or Chem.MolToInchiKey(m)!=key or Chem.GetFormalCharge(m)!=0 or
            not 4<=m.GetNumHeavyAtoms()<=50 or not any(a.GetAtomicNum()==6 for a in m.GetAtoms())
            or any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms())
            or any(m.HasSubstructMatch(pat) for pat in henry.EXCLUDE)):
        return None
    ik,ring,fp = old.components(m)
    peak = max(DataStructs.BulkTanimotoSimilarity(fp,refs))
    if peak>=.70:
        return None
    return dict(ik14=ik,smiles=sm,full=key,heavy=m.GetNumHeavyAtoms(),mass=Descriptors.MolWt(m),
                logp=Descriptors.MolLogP(m),scaffold=ring,ref_peak=peak)


def band(x):
    return int(np.searchsorted(old.CUTS,x,side="right"))


def inventory(archive,pdf,wheel,past):
    refs = [old.components(Chem.MolFromSmiles(r["smiles"]))[-1] for r in i5g()["rows"][:96]]
    records = external(archive)
    pc = pubchem(records)
    lookup = registry(records,pc,wheel)
    obs = defaultdict(lambda:defaultdict(list))
    out = []
    for r in records:
        if r["kind"] in ("M","V") and r["key"] in pc and r["cas"] not in BANNED:
            obs[r["kind"],r["key"]][r["ref"]].append(r)
    for (kind,key),by_ref in sorted(obs.items()):
        sm,cid = pc[key]
        row = structure(key,sm,past,refs)
        if row is None:
            continue
        values = [henry.energy(r["h"]) for ref in by_ref.values() for r in ref]
        if max(values)>=0 or max(values)-min(values)>1 or band(min(values))!=band(max(values)):
            continue
        for ref,subset in sorted(by_ref.items()):
            dg = float(np.median([henry.energy(r["h"]) for r in subset]))
            out.append(dict(row,source="sander_"+kind,ref=ref,cid=cid,dg=dg,band=band(dg),
                            lines=[r["line"] for r in subset],low=min(values),high=max(values)))
    for index,cas,kind,ref,dg in table(pdf):
        if kind not in ("1","2") or dg>=0 or cas in BANNED:
            continue
        options = lookup[cas]
        if len({k[:14] for k in options})!=1:
            continue
        for k,sm in sorted(options.items()):
            row = structure(k,sm,past,refs)
            if row is not None:
                out.append(dict(row,source="ufz_"+kind,ref=ref,cas=cas,index=index,
                                dg=dg,band=band(dg),low=dg,high=dg))
                break
    return out

"""Read Sander v5.0.0 as text. Use measured aqueous entries and exact PubChem identities."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from experiments.molecular_2d_hydration.panel import ROOT, CUTS, digest, components

HERE = ROOT/"results/molecular_2d_hydration_matched"
URL = "https://www.henrys-law.org/henry_data/henry_5.0.0_sql.zip"
SHA = "d90b7264a55ebb2c42fcca4b3483d0cc5361caa177224685cc66f3f7d7fb9d1b"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{}/property/SMILES,InChIKey/JSON"
MANIFEST = "2a7fd524d7549237e797ddc608ecb70e5e00e93957099dfc8d62d02a3bb4beaa"
RT = 8.31446261815324 * 298.15
EXCLUDE = tuple(Chem.MolFromSmarts(s) for s in (
    "[CX3H1](=O)", "[CX3](=O)[OX2H1]", "[N;X3;!$(N-C=O);!$(N-S=O);!$(N~O)]",
    "[nH0]", "[S,P](=O)[OH]", "[SX2H]", "[CX3](=O)[Cl,Br,F,I]"))


def energy(h):
    """Hcp in mol m^-3 Pa^-1, equal concentration standard states, result kcal/mol."""
    return -RT/4184 * math.log(h*RT)


def read(source):
    if digest(source)!=SHA:
        raise ValueError("Sander v5.0.0 archive")
    with zipfile.ZipFile(source) as z:
        lines = z.read("henry-5.0.0.sql").decode().splitlines()
    records = []
    for i,line in enumerate(lines):
        if line.startswith("INSERT INTO species"):
            name,_,_,cas,key = [v.strip()[1:-2] for v in lines[i+1:i+6]]
        elif line.startswith("INSERT INTO henry("):
            if f"iupac='{name}'" not in lines[i+4]:
                raise ValueError("Unexpected compound link")
            records.append(dict(key=key,cas=cas,name=name,raw=lines[i+1].strip()[1:-2],
                                kind=lines[i+3].strip()[1:-2],ref=lines[i+5].split("'")[1],
                                notes=[],line=i+1))
        elif line.startswith("INSERT INTO henry_notes"):
            records[-1]["notes"].append(lines[i+2].split("'")[1])
    return [r for r in records if r["kind"]=="M" and not r["notes"] and len(r["key"])==27]


def structures(records):
    # PubChem sometimes returns multiple CIDs. Accept only a matching full key, including stereo.
    folder = HERE/"structures"
    if digest(folder/"manifest.json")!=MANIFEST:
        raise ValueError("PubChem source manifest")
    hashes = json.loads((folder/"manifest.json").read_bytes())
    keys = sorted({r["key"] for r in records})
    result = {}
    for start in range(0,len(keys),48):
        file = folder/f"{start}.json"
        if digest(file)!=hashes[file.name]:
            raise ValueError("PubChem page")
        block = set(keys[start:start+48])
        table = json.loads(file.read_bytes())["PropertyTable"]["Properties"]
        for row in sorted(table,key=lambda r:r["CID"]):
            key,sm = row["InChIKey"],row["SMILES"]
            if key not in block or key in result or "." in sm:
                continue
            m = Chem.MolFromSmiles(sm)
            if (m is not None and Chem.MolToInchiKey(m)==key and Chem.GetFormalCharge(m)==0
                    and 4<=m.GetNumHeavyAtoms()<=50 and any(a.GetAtomicNum()==6 for a in m.GetAtoms())
                    and not any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms())):
                result[key] = (sm,row["CID"],m)
    return result


def parse(s):
    # Inequalities, missing values and ranges are not point measurements.
    if not re.fullmatch(r"\d+(?:\.\d+)?(?:&times;10<sup>(?:&#8722;)?\d+</sup>)?",s):
        return None
    return float(s.replace("&times;10<sup>","e").replace("&#8722;","-").replace("</sup>",""))


def henry(source):
    records = read(source)
    mols = structures(records)
    obs = defaultdict(list)
    for r in records:
        h = parse(r["raw"])
        if not h or h<=0 or r["key"] not in mols:
            continue
        # Entire species excluded for the v5 key and methyl-THF errata.
        if r["cas"] in {"96-47-9","534-22-5"} or r["key"][:14] in {"SMNOERSLNYGGOU","MLWGAEVSWJXOQJ"}:
            continue
        obs[r["key"]].append(dict(h=h,ref=r["ref"],line=r["line"]))
    rows = []
    for k,v in sorted(obs.items()):
        sm,cid,m = mols[k]
        if any(m.HasSubstructMatch(q) for q in EXCLUDE):
            continue
        byref = defaultdict(list)
        for item in v:
            byref[item["ref"]].append(energy(item["h"]))
        ev = [energy(a["h"]) for a in v]
        val = float(np.median([np.median(z) for z in byref.values()]))
        ik,ring,_ = components(m)
        rows.append(dict(ik14=ik,smiles=sm,full=k,cid=cid,heavy=m.GetNumHeavyAtoms(),
                         mass=Descriptors.MolWt(m),logp=Descriptors.MolLogP(m),scaffold=ring,
                         dg=val,band=int(np.searchsorted(CUTS,val,side="right")),
                         minimum=min(ev),maximum=max(ev),observations=v))
    return rows

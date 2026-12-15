"""I5D. Allocate unseen identities by metadata and structure, before reading states."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
from rdkit import Chem, DataStructs
from tokenizers import Tokenizer

from experiments.molecular_2d_anchors.bundle import TIER, clean
from experiments.molecular_2d_anchors.measure import panel
from experiments.molecular_2d_contrasts.measure import load_panel
from experiments.molecular_2d_matrix.prepare import SOURCES, digest, save
from experiments.molecular_2d_replication_gpu import panel as i5
from experiments.molecular_2d_sites.panel import completion, layout, prompt, tokenizer

SEED = 891719


def inventory(src,tok,base,*older):
    _, keys, names, ids, rings, fps = i5.history(base,*older)
    previous = panel()["rows"] + load_panel()["rows"]
    for r in previous:
        keys.add(r["ik14"])
        names.add(r["subject"].casefold())
        ids.add(r["chembl_id"])
        _, sc, fp = i5.components(Chem.MolFromSmiles(r["smiles"]))
        if sc:
            rings.add(sc)
        fps.append(fp)
    enc = tokenizer(tok,"qwen")
    if digest(base/"gpt2_tokenizer.json") != SOURCES["gpt2_tokenizer.json"]:
        raise ValueError("Tokenizer")
    gpt = Tokenizer.from_file(str(base/"gpt2_tokenizer.json"))
    rows, bits = [], []
    for x in i5.pages(src):
        cid = x["molecule_chembl_id"]
        name = (x["pref_name"] or "").strip().capitalize()
        sm = (x["molecule_structures"] or {}).get("canonical_smiles")
        if (x["molecule_type"] != "Small molecule" or not sm or "." in sm or
                not re.fullmatch("[a-zA-Z]{4,22}",name) or name.casefold() in names or cid in ids):
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None or not 4 <= mol.GetNumHeavyAtoms() <= 50:
            continue
        key, sc, fp = i5.components(mol)
        if len(key)!=14 or key in keys:
            continue
        length = int(layout(enc,[name],"name")[2][0])
        if length > 6 or length != len(completion(enc,prompt("unknown","name"),name)):
            continue
        keys.add(key)
        names.add(name.casefold())
        if not x["usan_stem"]:
            continue
        peak = max(DataStructs.BulkTanimotoSimilarity(fp,fps))
        if peak >= .70:
            continue
        rows.append(dict(subject=name,chembl_id=cid,ik14=key,smiles=sm,scaffold=sc,stem=x["usan_stem"],
                         prior_peak=peak,prior_scaffold=bool(sc and sc in rings),length=length,
                         atlas_length=len(gpt.encode(" "+name).ids)))
        bits.append(fp)
    for k in ("subject","chembl_id","ik14"):
        fields = {v[k] for v in rows}
        if len(fields)!=len(rows) or fields.intersection(v[k] for v in previous):
            raise ValueError("Repeated identity")
    return rows,bits


def allocate(rows,bits):
    bins = defaultdict(list)
    for i,r in enumerate(rows):
        bins[r["stem"],r["length"],r["atlas_length"]].append(i)

    def remote(i):
        return rows[i]["prior_peak"]<.4 and not rows[i]["prior_scaffold"]

    def tc(i,j):
        return DataStructs.TanimotoSimilarity(bits[i],bits[j])

    triples,strict,near = [],[],[]
    for _,group in sorted(bins.items()):
        compatible = set()
        for i,j in combinations(group,2):
            sc = rows[i]["scaffold"]
            sim = tc(i,j)
            if .40 <= sim < .85:
                near.append((i,j))
            if sim<.4 and not (sc and sc==rows[j]["scaffold"]):
                compatible.add((i,j))
        for t in combinations(group,3):
            if all(pair in compatible for pair in combinations(t,2)):
                (strict if all(map(remote,t)) else triples).append(t)
    rng = np.random.default_rng(SEED)
    used = set()
    def take(source):
        selected = []
        for idx in rng.permutation(len(source)):
            item = source[idx]
            if used.isdisjoint(item):
                selected.append(item)
                used.update(item)
        return selected
    first = take(strict)
    primary = first + take(triples)
    pairs = take(near)
    order = [i for group in primary+pairs for i in group]
    return dict(tier=TIER,source="ChEMBL Database release 37. CC BY-SA 3.0.",
                attribution="https://chembl.gitbook.io/chembl-interface-documentation/about",
                eligible=len(rows),strict=len(first),primary=len(primary),near=len(pairs),
                pair_similarity=[tc(i,j) for i,j in pairs],rows=[rows[i] for i in order])


if __name__=="__main__":
    commit = clean()
    dest = Path(sys.argv[1])
    p = allocate(*inventory(*map(Path,sys.argv[2:])))
    dest.mkdir()
    save(dest/"panel.json",p)
    save(dest/"lock.json",dict(commit=commit,tier=TIER,sha256=digest(dest/"panel.json")))
    print({k:p[k] for k in ("eligible","strict","primary","near")},digest(dest/"panel.json"))

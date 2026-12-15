"""Select fresh molecular identities and comparison sets without inspecting name vectors."""
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
from rdkit import Chem, DataStructs
from tokenizers import Tokenizer

from experiments.molecular_2d_anchors.bundle import TIER, clean
from experiments.molecular_2d_anchors.measure import PANEL, panel
from experiments.molecular_2d_matrix.prepare import digest, save, SOURCES
from experiments.molecular_2d_replication_gpu import panel as prior
from experiments.molecular_2d_sites.panel import completion, layout, prompt, tokenizer


def inventory(src, tok, base, *older):
    previous = panel()
    seen_groups = {row["group"] for row in previous["rows"]}
    pool, train, counts = prior.screen(src, tok, base, *older)
    if counts["eligible"] != 3503 or list(train) != previous["train"]:
        raise ValueError("I5 screen changed")
    strict = {v["chembl_id"]:v["group"] for v in pool if v["group"] not in seen_groups}
    _, keys, names, ids, rings, fps = prior.history(base, *older)
    for r in previous["rows"]:
        keys.add(r["ik14"])
        names.add(r["subject"].casefold())
        ids.add(r["chembl_id"])
        _, sc, fp = prior.components(Chem.MolFromSmiles(r["smiles"]))
        if sc:
            rings.add(sc)
        fps.append(fp)
    enc = tokenizer(tok, "qwen")
    if digest(base/"gpt2_tokenizer.json") != SOURCES["gpt2_tokenizer.json"]:
        raise ValueError("Atlas tokenizer")
    gpt = Tokenizer.from_file(str(base/"gpt2_tokenizer.json"))
    rows, fingerprints = [], []
    for x in prior.pages(src):
        cid = x["molecule_chembl_id"]
        name = (x["pref_name"] or "").strip().capitalize()
        sm = (x["molecule_structures"] or {}).get("canonical_smiles")
        if (x["molecule_type"] != "Small molecule" or not sm or "." in sm or
                not re.fullmatch("[a-zA-Z]{4,22}",name) or name.casefold() in names or cid in ids):
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None or not 4 <= mol.GetNumHeavyAtoms() <= 50:
            continue
        key, sc, fp = prior.components(mol)
        if len(key) != 14 or key in keys:
            continue
        length = int(layout(enc,[name],"name")[2][0])
        if length > 6 or length != len(completion(enc,prompt("unknown","name"),name)):
            continue
        keys.add(key)
        names.add(name.casefold())
        codes = sorted({a[:3] for a in x["atc_classifications"] or []})
        if len(codes) != 1:
            continue
        peak = max(DataStructs.BulkTanimotoSimilarity(fp, fps))
        if peak >= .70:
            continue
        rows.append(dict(subject=name, chembl_id=cid, ik14=key, smiles=sm, scaffold=sc,
                         atc=codes[0], stem=x["usan_stem"], prior_peak=peak,
                         prior_scaffold=bool(sc and sc in rings), strict_group=strict.get(cid),
                         length=length, atlas_length=len(gpt.encode(" "+name).ids)))
        fingerprints.append(fp)
    for key in ("ik14","subject","chembl_id"):
        old = {v[key] for v in previous["rows"]}
        fresh = {v[key] for v in rows}
        if old & fresh or len(fresh) != len(rows):
            raise ValueError(key)
    return rows, np.array([DataStructs.BulkTanimotoSimilarity(fp,fingerprints) for fp in fingerprints])


def spelling(name):
    s = "^" + name.lower() + "$"
    return {s[i:i+n] for n in (1,2,3) for i in range(len(s)-n+1)}


def select(rows, tc):
    n = len(rows)
    def equality(key):
        a = np.array([v[key] for v in rows])
        return a[:,None] == a
    sc = np.array([v["scaffold"] for v in rows])
    ok = (tc < .4) & ((sc[:,None]!=sc) | (sc=="")) & equality("length")
    strict = [r["strict_group"] for r in rows]
    atc = equality("atc")
    strict_pairs = [[i,j] for i,j in combinations(range(n),2) if ok[i,j] and atc[i,j]
                    and None not in (strict[i],strict[j]) and strict[i]!=strict[j]]
    ok &= equality("atlas_length")
    same, other = ok & atc, ok & ~atc
    grams = [spelling(v["subject"]) for v in rows]
    sim = np.array([[len(a&b)/np.sqrt(len(a)*len(b)) for b in grams] for a in grams])

    # Disjoint primary triples in a fixed random order independent of all outcomes.
    admissible = [(i,int(j),int(k)) for i in range(n)
                  for j,k in combinations(np.flatnonzero(same[i] & (np.arange(n)>i)),2) if same[j,k]]
    triples, used = [], set()
    for index in np.random.default_rng(891718).permutation(len(admissible)):
        triple = admissible[index]
        if used.isdisjoint(triple):
            triples.append(triple)
            used.update(triple)

    # Keep the focal donor fixed. Same-class near and far must admit cross-class matches.
    crossed = []
    for i in range(n):
        candidates = np.flatnonzero(other[i])
        matched = {}
        for j in np.flatnonzero(same[i]):
            ds = abs(sim[i,candidates] - sim[i,j])
            dc = abs(tc[i,candidates] - tc[i,j])
            eligible = np.flatnonzero((ds <= .03) & (dc <= .06))
            if len(eligible):
                k = min(eligible,key=lambda h: ds[h]/.03 + dc[h]/.06)
                matched[int(j)] = int(candidates[k])
        pairs = [(j,k) for j in matched for k in matched
                 if sim[i,j]-sim[i,k] >= .10 and abs(tc[i,j]-tc[i,k]) <= .10]
        if not pairs:
            continue
        near, far = max(pairs,key=lambda jk: sim[i,jk[0]]-sim[i,jk[1]])
        indices = [i,near,far,matched[near],matched[far]]
        if len(set(indices)) != 5:
            raise ValueError("Repeated candidate")
        crossed.append(dict(indices=indices, spelling=sim[i,indices[1:]].tolist(),
                            chemistry=tc[i,indices[1:]].tolist()))
    return dict(triples=triples,crossed=crossed,strict_pairs=strict_pairs)


def build(src, tok, base, *older):
    rows, tc = inventory(src,tok,base,*older)
    return dict(tier=TIER, i5=PANEL, source="ChEMBL Database release 37. CC BY-SA 3.0.",
                attribution="https://chembl.gitbook.io/chembl-interface-documentation/about",
                rows=rows, **select(rows,tc))


if __name__ == "__main__":
    commit = clean()
    dest = Path(sys.argv[1])
    p = build(*map(Path,sys.argv[2:]))
    dest.mkdir()
    save(dest/"panel.json", p)
    counts = {k:len(p[k]) for k in ("rows","crossed","triples","strict_pairs")}
    save(dest/"lock.json",dict(tier=TIER, commit=commit, sha256=digest(dest/"panel.json"), counts=counts))
    print(counts)

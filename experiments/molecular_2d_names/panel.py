"""Build a spelling-matched ChEMBL panel without opening any decoder outputs."""
import ast
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import networkx as nx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

from experiments.molecular_2d_alignment.mechanisms import PAGES, read_locked
from experiments.molecular_2d_scaling.cohort import sources, supplementary
from experiments.molecular_2d_matrix.prepare import components
from experiments.molecular_2d_sites.panel import (
    ORDER, RESULTS as I2, ROOT, TIER, WIDTH, clean, completion, digest,
    inputs, layout, prompt, save, tokenizer,
)

HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/molecular_2d_names"
LIST = HERE.parent/"r3d_v1_molecular_resonance/compute_r3d_v1_cohort.py"
EARLY = HERE.parent/"zero_nn_e7_frontier/cache/e7c_molecules_dataset.json"
EXTRA = ROOT/"results/molecular_2d_scaling/raw/cohort.json"


def vocabulary():
    if digest(LIST) != "05e80c7240d39a5c74f6c30a7fb183b57bf774903efe7891824cec7143ac9d76":
        raise ValueError("Stem table changed")
    tree = ast.parse(LIST.read_text())
    return {n.target.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.AnnAssign)
            and n.target.id in ("CLASS_MAP_V1","INN_STEMS_V3")}


def grams(name):
    return {name[i:i+3].lower() for i in range(len(name)-2)}


def overlap(x, y):
    return len(x & y)/len(x | y)


def reference():
    file = I2/"panel/panel.json"
    if digest(file) != "5bcfb66a6294075acf1c59d1566ec9a77a3c929a2d083865dcafb35f7c7f7562":
        raise ValueError("I2 reference set")
    train = json.loads(file.read_text())["train"]
    rows = inputs()[0]
    early = read_locked(EARLY,"cdfd39348ef928d0f3cc4f250d9b2211faa2e952ea44a93cc790a7b93b7e760d")["items"]
    return train, rows + early


def pool(base, cache, encoders, *, extra_molecules=()):
    from experiments.molecular_2d_subspace.prepare import OLD, N
    path = base/"input/cohort.jsonl"
    if digest(path) != json.loads((OLD/"input/manifest.json").read_text())[path.name]:
        raise ValueError("Anchor table changed")
    with path.open() as f:
        bath = {json.loads(next(f))[3] for _ in range(N)}
    vocab = vocabulary()
    train, prior = reference()
    refgrams = [grams(prior[i]["subject"]) for i in train]
    keys = {x["ik14"] for x in prior}
    seen = {x["subject"].casefold() for x in prior}
    past = [components(Chem.MolFromSmiles(x["smiles"])) for x in prior]
    rings = {s for k,s,fp in past if s}
    oldfps = [fp for k,s,fp in past]
    extras = set(read_locked(EXTRA, "242cdac12380337bbd7d551fe96168e08105ad8bf35de948a987b7c77a7af6c8")["extra_ids"])
    # A salt and a parent can have different IDs despite shared connectivity.
    historic = supplementary(sources()[3:], prior[:1011], oldfps[:1011])
    if {r["chembl_id"] for r in historic} != extras:
        raise ValueError("M2D-01 supplementary pool changed")
    extra_keys = {r["ik14"]:r["chembl_id"] for r in historic}
    phrases = defaultdict(set)
    for name, pin in PAGES.items():
        for item in read_locked(cache/name, pin)["mechanisms"]:
            text = (item["mechanism_of_action"] or "").strip()
            if text and text.casefold() != "unknown":
                phrases[item["parent_molecule_chembl_id"]].add(text)
    molecules = [m for p in sources()[3:] for m in json.loads(p.read_bytes())["molecules"]]
    molecules.extend(extra_molecules)
    valid_names = {m["pref_name"].casefold() for m in molecules if
                   re.fullmatch("[a-zA-Z]{4,22}",m["pref_name"] or "")}
    mask = re.compile("|".join(sorted(seen | valid_names)), re.I)
    rows, fps, log = [], [], {}
    for m in sorted(molecules, key=lambda x:x["molecule_chembl_id"]):
        cid = m["molecule_chembl_id"]
        name = (m["pref_name"] or "").strip().capitalize()
        sm = (m["molecule_structures"] or {}).get("canonical_smiles")
        atc = sorted(m["atc_classifications"] or [])
        codes = {a[:3] for a in atc}
        if not sm or "." in sm or not re.fullmatch("[A-Za-z]{4,22}", name) or not atc:
            log[cid] = "name, ATC or single-component structure unavailable"
            continue
        if len(codes) != 1:
            log[cid] = "multiple ATC subgroups"
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None or not 4 <= mol.GetNumHeavyAtoms() <= 50:
            log[cid] = "invalid structure or size"
            continue
        key, scaf, fp = components(mol)
        if key in keys or name.casefold() in seen or key in bath:
            log[cid] = "prior or repeated name, connectivity or exact anchor"
            continue
        sim = max(DataStructs.BulkTanimotoSimilarity(fp,oldfps))
        if sim >= .4 or scaf in rings:
            log[cid] = "prior scaffold or high similarity"
            continue
        keys.add(key)
        seen.add(name.casefold())
        generic = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
        terms = sorted(phrases[cid])
        desc = terms[0] if len(terms)==1 and not mask.search(terms[0]) else None
        stem = sorted({s for s in vocab["INN_STEMS_V3"] if s in name.casefold()})
        rows.append(dict(chembl_id=cid, subject=name, smiles=sm, ik14=key, atc=atc,
                         label=atc[0][:3], scaffold=scaf, generic=Chem.MolToSmiles(generic),
                         prior_peak=sim, stems=stem, mechanism=desc, supplementary_id=cid in extras,
                         supplementary=key in extra_keys, prior_id=extra_keys.get(key),
                         closest_spelling=max(overlap(grams(name),g) for g in refgrams)))
        fps.append(fp)
        log[cid] = "candidate"
    # Collapse connected components before matching so a chain of close
    # structures cannot put the same group on both sides or in multiple pairs.
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rows)))
    for i,x in enumerate(rows):
        for j,similarity in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])):
            if similarity >= .4 or (x["scaffold"] and x["scaffold"]==rows[j]["scaffold"]):
                graph.add_edge(i,j)
    for cc in nx.connected_components(graph):
        for i in cc:
            rows[i]["group"] = min(cc)
    names = [x["subject"] for x in rows]
    layouts = [layout(enc,names,"mechanism") for enc in encoders]
    for i,x in enumerate(rows):
        x["lengths"] = [int(v[2][i]) for v in layouts]
        if max(x["lengths"]) > WIDTH:
            log[x["chembl_id"]] = "subject too long"
            continue
        if x["mechanism"]:
            sizes = [len(completion(enc,prompt("unknown","mechanism"),x["mechanism"])) for enc in encoders]
            if max(sizes)>24:
                x["mechanism"] = None
    return [r for r in rows if max(r["lengths"])<=WIDTH], train, log


def edges(rows,encoders):
    for i,j in combinations(range(len(rows)),2):
        x,y = rows[i],rows[j]
        if x["label"]!=y["label"] or x["group"]==y["group"]:
            continue
        g,h = grams(x["subject"]),grams(y["subject"])
        length = abs(len(x["subject"])-len(y["subject"]))
        lexical = abs(x["closest_spelling"]-y["closest_spelling"])
        distinct = bool(x["mechanism"] and y["mechanism"] and
                        x["mechanism"].casefold()!=y["mechanism"].casefold())
        if distinct:
            distinct = all(completion(enc,prompt("unknown","mechanism"),x["mechanism"]) !=
                           completion(enc,prompt("unknown","mechanism"),y["mechanism"]) for enc in encoders)
        yield dict(i=i,j=j, groups=sorted([x["group"],y["group"]]), label=x["label"],
                   same_tokens=x["lengths"]==y["lengths"], same_stems=x["stems"]==y["stems"],
                   lexical_gap=lexical, chars=length, common=sorted(g & h), mechanisms=distinct,
                   spelling=overlap(g,h), neither_supplementary=not (x["supplementary"] or y["supplementary"]))


def maximum(options, score=lambda e: 1):
    graph = nx.Graph()
    for edge in options:
        i,j = edge["groups"]
        weight = score(edge)
        if not graph.has_edge(i,j) or graph[i][j]["weight"] < weight:
            graph.add_edge(i,j,weight=weight,record=edge)
    picked = nx.max_weight_matching(graph,maxcardinality=True)
    return sorted([graph[i][j]["record"] for i,j in picked], key=lambda e:(e["label"],e["i"],e["j"]))


def census(options):
    out = {}
    for key, test in (("same_class",lambda e: True), ("tokens",lambda e:e["same_tokens"]),
                      ("stems",lambda e:e["same_stems"]), ("letters",lambda e:e["chars"]<=2),
                      ("spelling",lambda e:e["lexical_gap"]<=.15), ("fragment",lambda e:e["common"]),
                      ("no_supplement",lambda e:e["neither_supplementary"])):
        options = [e for e in options if test(e)]
        out[key] = dict(any=len(maximum(options)),
                        mechanism=len(maximum(e for e in options if e["mechanisms"])))
    return out


def build(base, cache, encoders):
    rows, train, log = pool(base, cache, encoders)
    candidates = list(edges(rows, encoders))
    counts = census(candidates)
    g = nx.Graph()
    for edge in candidates:
        if not (edge["same_tokens"] and edge["same_stems"]
                and edge["chars"] <= 2 and edge["lexical_gap"] <= .15):
            continue
        # Prefer strict mechanism pairs, strict pairs, mechanism pairs, then
        # total pairs. Keep aggregate tie-break costs below one pair unit.
        strict = bool(edge["common"])
        mech = edge["mechanisms"]
        bonus = round(60*edge["spelling"] - 50*edge["lexical_gap"] - 10*edge["chars"])
        weight = 10**14*(strict and mech) + 10**11*strict + 10**8*mech + 10**5 + bonus
        i,j = edge["groups"]
        if not g.has_edge(i,j) or g[i][j]["weight"] < weight:
            g.add_edge(i,j,weight=weight,record=edge)
    chosen = [g[i][j]["record"] for i,j in nx.max_weight_matching(g)]
    chosen.sort(key=lambda e:(not bool(e["common"]),not e["mechanisms"],e["label"],e["i"],e["j"]))
    flat = [rows[e[k]] for e in chosen for k in ("i","j")]
    if len({x["group"] for x in flat}) != len(flat):
        raise ValueError("Repeated structure group")
    for x in flat:
        log[x["chembl_id"]] = "selected"
    for i,e in enumerate(chosen):
        e.update(i=2*i, j=2*i+1, strict=bool(e["common"]))
    return dict(tier=TIER, source="Data from the ChEMBL Database. Four archived phase 4 small-molecule pages and eight archived mechanism pages.",
                attribution="https://chembl.gitbook.io/chembl-interface-documentation/about",
                rows=flat, pairs=chosen, train=train, feasibility=counts,
                candidate_rows=len(rows), candidate_groups=len({r["group"] for r in rows}),
                status=log, counts=dict(Counter(log.values())))


def main(out, base, cache, *paths):
    stamp = clean()
    encoders = [tokenizer(p,tag) for p,tag in zip(paths,ORDER,strict=True)]
    panel = build(base, cache, encoders)
    out.mkdir()
    save(out/"panel.json", panel)
    save(out/"lock.json", dict(tier=TIER,commit=stamp,panel=digest(out/"panel.json"),
                              molecules={f.name:digest(f) for f in sources()[3:]},mechanisms=PAGES))
    print(panel["feasibility"])
    print("Joint matching", Counter((e["strict"],e["mechanisms"]) for e in panel["pairs"]))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))

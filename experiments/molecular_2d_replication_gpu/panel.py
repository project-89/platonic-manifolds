"""Outcome-blind screening of ChEMBL clinical-phase compounds for M2D-I5."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import networkx as nx
from rdkit import Chem, DataStructs

from experiments.molecular_2d_names.panel import (
    ROOT, clean, completion, components, digest, layout, prompt, reference, save, tokenizer)
from experiments.molecular_2d_replication.inventory import exclusions

HERE = Path(__file__).resolve().parent
RESULTS = ROOT/"results/molecular_2d_replication_gpu"
TIER = "PRELIMINARY / EXPLORATORY"
HISTORY = "5eb34273c8a0199113add7e9de224cf6d572d0dd28282af0ff0892814fdaa2dd"
API = "https://www.ebi.ac.uk/chembl/api/data/"
QUERY = "molecule.json?max_phase__gte=1&limit=1000&offset={}&only=molecule_chembl_id,pref_name,molecule_structures,atc_classifications,usan_stem,usan_stem_definition,max_phase,molecule_type"


def history(base, recent, dual, aspects, paired):
    keys, _, texts = exclusions(base, recent, dual, aspects)
    filename = "panel.jsonl"
    pin = json.loads((ROOT/"results/molecular_2d_replication/panel/manifest.json").read_bytes())
    if digest(paired/filename) != pin[filename]:
        raise ValueError("Replication cohort changed")
    keys.update(json.loads(line)["key"] for line in (paired/filename).read_text().splitlines())
    train, past = reference()
    for name in ("names", "names/history", "triples"):
        path = ROOT/("results/molecular_2d_"+name)/"panel/panel.json"
        past.extend(json.loads(path.read_bytes())["rows"])
    keys.update(r["ik14"] for r in past)
    rejected = recent.parent/"panels/queries.jsonl"
    rejected_pin = ROOT/"results/molecular_2d_subspace/rejected_before_scoring/manifest.json"
    if digest(rejected) != json.loads(rejected_pin.read_bytes())[rejected.name]:
        raise ValueError("Pre-scoring archive changed")
    keys.update(json.loads(line)[3] for line in rejected.read_text().splitlines())
    if sha256(("\n".join(sorted(keys))+"\n").encode()).hexdigest()!=HISTORY:
        raise ValueError("Unexpected identity history")
    names = {r["subject"].casefold() for r in past} | {s.casefold() for s in texts}
    ids = {r.get("chembl_id") for r in past}
    ids.update(json.loads((ROOT/"results/molecular_2d_scaling/raw/cohort.json").read_bytes())["extra_ids"])
    structures = [components(Chem.MolFromSmiles(r["smiles"])) for r in past]
    return train, keys, names, ids, {s for _,s,_ in structures if s}, [f for _,_,f in structures]


def pages(src):
    pins = json.loads((HERE/"pages.json").read_bytes())
    molecules = []
    for i in range(0,16784,1000):
        path = src/f"page{i}.json"
        if digest(path)!=pins[path.name]:
            raise ValueError("ChEMBL page changed")
        data = json.loads(path.read_bytes())
        if data["page_meta"]["offset"] != i or data["page_meta"]["total_count"] != 16784:
            raise ValueError("Changed page")
        molecules.extend(data["molecules"])
    if len(molecules) != 16784 or len({x["molecule_chembl_id"] for x in molecules}) != 16784:
        raise ValueError("Incomplete clinical inventory")
    return sorted(molecules, key=lambda x:x["molecule_chembl_id"])


def screen(src, tok, *paths):
    train, keys, names, ids, rings, fps = history(*paths)
    enc = tokenizer(tok,"qwen")
    rows, bits, counts = [], [], Counter()
    for x in pages(src):
        cid = x["molecule_chembl_id"]
        name = (x["pref_name"] or "").strip().capitalize()
        sm = (x["molecule_structures"] or {}).get("canonical_smiles")
        if (x["molecule_type"] != "Small molecule" or not sm or "." in sm or
                not re.fullmatch("[a-zA-Z]{4,22}", name)):
            counts["type_name_or_components"] += 1
            continue
        m = Chem.MolFromSmiles(sm)
        if m is None or not 4 <= m.GetNumHeavyAtoms() <= 50:
            counts["structure"] += 1
            continue
        key, scaf, fp = components(m)
        if len(key)!=14 or key in keys or name.casefold() in names or cid in ids:
            counts["prior_or_duplicate"] += 1
            continue
        peak = max(DataStructs.BulkTanimotoSimilarity(fp, fps))
        if peak >= .4 or scaf in rings:
            counts["prior_neighbour"] += 1
            continue
        length = int(layout(enc,[name],"name")[2][0])
        answer = completion(enc,prompt("unknown","name"),name)
        if length>6 or length!=len(answer):
            counts["tokens"] += 1
            continue
        keys.add(key)
        names.add(name.casefold())
        atc = sorted({a[:3] for a in x["atc_classifications"] or []})
        rows.append(dict(subject=name, chembl_id=cid, ik14=key, smiles=sm, scaffold=scaf,
                         phase=x["max_phase"], prior_peak=peak, length=length,
                         heavy=m.GetNumHeavyAtoms(), rings=m.GetRingInfo().NumRings(),
                         atc=atc[0] if len(atc)==1 else None, stem=x["usan_stem"]))
        bits.append(fp)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rows)))
    for i,row in enumerate(rows):
        for j,v in enumerate(DataStructs.BulkTanimotoSimilarity(bits[i],bits[:i])):
            if v>=.4 or (row["scaffold"] and row["scaffold"]==rows[j]["scaffold"]):
                graph.add_edge(i,j)
    for group in nx.connected_components(graph):
        for i in group:
            rows[i]["group"] = min(group)
    counts["eligible"] = len(rows)
    return rows, train, counts


def allocate(rows):
    """A structural component can supply at most one drug to either stratum."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    import numpy as np
    bins = defaultdict(dict)
    for i,row in enumerate(rows):
        for stratum in ("atc","stem"):
            if row[stratum]:
                key = (stratum,row[stratum],row["length"])
                bins[key].setdefault(row["group"], i)
    bins = {k:v for k,v in sorted(bins.items()) if len(v)>=3}
    edges = [(k,g) for k in bins for g in bins[k]]
    groups = sorted({g for _,g in edges})
    ix = {g:j for j,g in enumerate(groups)}
    bi = {k:j+len(groups) for j,k in enumerate(bins)}
    m = len(edges)
    # Count selected groups for each label and length in multiples of three.
    a = coo_matrix((np.r_[np.ones(2*m),np.full(len(bins),-3)],
                    (np.r_[[ix[g] for _,g in edges],[bi[k] for k,_ in edges],list(bi.values())],
                     np.r_[np.arange(m),np.arange(m+len(bins))])))
    bounds = Bounds(0,np.r_[np.ones(m),[len(v)//3 for v in bins.values()]])
    limit = np.r_[np.ones(len(groups)),np.zeros(len(bins))]
    # Maximize the scarce therapeutic stratum first, then the stem stratum.
    cost = np.r_[np.zeros(m),[-len(rows) if k[0]=="atc" else -1 for k in bins]]
    fit = milp(cost,integrality=1,bounds=bounds,constraints=LinearConstraint(a,0,limit),
               options={"mip_rel_gap":0.0})
    if not fit.success:
        raise ValueError(fit.message)
    sets = defaultdict(list)
    for j,(k,g) in enumerate(edges):
        if fit.x[j]>.5:
            sets[k].append(bins[k][g])
    rng = np.random.default_rng(891685)
    triples = defaultdict(list)
    for k,v in sets.items():
        for ids in rng.permutation(v).reshape(-1,3).tolist():
            triples[k[0]].append(ids)
    return triples


def build(src, tok, *paths):
    rows,train,counts = screen(src,tok,*paths)
    sets = allocate(rows)
    chosen, matched = [], []
    for kind in ("atc","stem"):
        for triple in sets[kind]:
            members = [rows[i] for i in triple]
            if len({(r[kind],r["length"]) for r in members})!=1:
                raise ValueError("Inconsistent class or length")
            matched.append(dict(kind=kind,label=members[0][kind],length=members[0]["length"]))
            chosen.extend(members)
    for field in ("group","ik14","subject","chembl_id"):
        if len({x[field] for x in chosen})!=len(chosen):
            raise ValueError("Repeated "+field)
    if len(sets["stem"])<257 or len(sets["atc"])<2:
        raise ValueError("Insufficient support")
    return dict(tier=TIER,source="Data from the ChEMBL Database, release 37. CC BY-SA 3.0.",
                attribution="https://chembl.gitbook.io/chembl-interface-documentation/about",
                history_sha256=HISTORY, pages_sha256=digest(HERE/"pages.json"),
                counts=counts,groups=len({r["group"] for r in rows}),train=train,
                triples=matched,rows=chosen)


if __name__=="__main__":
    if sys.argv[1]=="fetch":
        import urllib.request
        for i in range(0,16784,1000):
            dest = Path(sys.argv[2])/f"page{i}.json"
            if not dest.exists():
                urllib.request.urlretrieve(API+QUERY.format(i),dest)
        pages(Path(sys.argv[2]))
    else:
        stamp = clean()
        dest = Path(sys.argv[1])
        panel = build(*map(Path,sys.argv[2:]))
        dest.mkdir()
        save(dest/"panel.json",panel)
        save(dest/"lock.json",dict(commit=stamp,tier=TIER,panel=digest(dest/"panel.json")))
        print(panel["counts"],Counter(t["kind"] for t in panel["triples"]))

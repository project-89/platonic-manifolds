"""I4. Match two rivals to a common donor without loading recipient outcomes."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, DataStructs
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from experiments.molecular_2d_names.panel import (
    ORDER, RESULTS as I3, ROOT, TIER, PAGES, clean, components, digest, edges,
    grams, pool, read_locked, save, sources, tokenizer,
)

HERE = Path(__file__).resolve().parent
RESULTS = ROOT/"results/molecular_2d_triples"
I3_PANEL = "0071e461087365afdfa16f0e5a91cfb6c2162ea33d5dddb9561e1b9476048426"


def extension(cache):
    """Prefer the original ChEMBL record for IDs present in both archives."""
    known = {x["molecule_chembl_id"] for p in sources()[3:]
             for x in json.loads(p.read_bytes())["molecules"]}
    extra = []
    for name,pin in json.loads((HERE/"pages.json").read_bytes()).items():
        for x in read_locked(cache/name,pin)["molecules"]:
            key = x["molecule_chembl_id"]
            if key in known:
                continue
            known.add(key)
            x["atc_classifications"] = [a.rsplit("/",1)[-1] for a in x["atc_classifications"] or []]
            extra.append(x)
    return extra


def options(rows, encoders):
    # Match the alternatives to one another. The donor is identical on both trials.
    pairs = list(edges(rows,encoders))
    eligible = {(p["i"],p["j"]) for p in pairs if p["mechanisms"]}
    fps = [components(Chem.MolFromSmiles(x["smiles"]))[2] for x in rows]
    words = [grams(x["subject"]) for x in rows]
    for p in pairs:
        if not (p["same_tokens"] and p["same_stems"] and p["chars"] <= 2 and p["lexical_gap"] <= .15):
            continue
        j,k = p["i"],p["j"]
        for d,x in enumerate(rows):
            if x["label"] != p["label"] or x["group"] in p["groups"]:
                continue
            a,b = words[d] & words[j], words[d] & words[k]
            if bool(a) == bool(b):
                continue
            c,f = (j,k) if a else (k,j)
            if x["i3_pair"] is not None and x["i3_pair"] in (rows[c]["i3_pair"],rows[f]["i3_pair"]):
                continue
            tc,tf = [DataStructs.TanimotoSimilarity(fps[d],fps[i]) for i in (c,f)]
            if abs(tc-tf) > .05:
                continue
            mc,mf = [tuple(sorted((d,i))) in eligible for i in (c,f)]
            if mc != mf:
                continue
            yield dict(label=x["label"], ids=[d,c,f], groups=[rows[i]["group"] for i in (d,c,f)],
                       close=tc, far=tf, common=sorted(a or b), lexical_gap=p["lexical_gap"],
                       chars=p["chars"], mechanisms=mc, new_donor=x["i3_pair"] is None,
                       new_set=all(rows[i]["i3_pair"] is None for i in (d,c,f)))


def select(items):
    """Maximum disjoint group packing, then mechanism coverage and novel donors."""
    if not items:
        return []
    g = np.array([t["groups"] for t in items]).ravel()
    a = coo_matrix((np.ones(g.size),(g,np.arange(g.size)//3)))
    # Lexicographic for the locked inventory. Final term prefers tighter distances.
    cost = np.array([1e6 + 1e4*t["mechanisms"] + 100*t["new_donor"]
                     - abs(t["close"]-t["far"])*10 - t["lexical_gap"] - .05*t["chars"]
                     for t in items])
    if len(set(g)) >= 297:
        raise ValueError("Recheck priority scales for a larger inventory")
    r = milp(-cost, integrality=1, bounds=Bounds(0,1), constraints=LinearConstraint(a,0,1),
             options={"mip_rel_gap":0.0})
    if not r.success:
        raise ValueError(r.message)
    return [items[i] for i in np.flatnonzero(r.x>.5)]


def build(base, cache, more, encoders):
    prior = read_locked(I3/"panel/panel.json",I3_PANEL)["rows"]
    past = {r["ik14"]:i//2 for i,r in enumerate(prior)}
    extra = extension(more)
    ext = {r["molecule_chembl_id"]:r["max_phase"] for r in extra}
    rows,train,log = pool(base,cache,encoders,extra_molecules=extra)
    for r in rows:
        cid = r["chembl_id"]
        r.update(i3_pair=past.get(r["ik14"]), extension=cid in ext, phase=ext.get(cid,"4.0"))
    candidates = list(options(rows,encoders))
    chosen = sorted(select(candidates),key=lambda t:(t["label"],t["ids"]))
    flat = [rows[i] for t in chosen for i in t["ids"]]
    if len({x["group"] for x in flat}) != len(flat):
        raise ValueError("Repeated structural group")
    counts = dict(candidates=len(rows),extension=sum(r["extension"] for r in rows),
                  options=len(candidates),chosen=len(chosen),mechanism=sum(t["mechanisms"] for t in chosen),
                  new_donors=sum(t["new_donor"] for t in chosen),
                  new_sets=sum(t["new_set"] for t in chosen),
                  max_all_new=len(select([t for t in candidates if t["new_set"]])),
                  max_all_tokens=len(select([t for t in candidates if
                                    len({tuple(rows[i]["lengths"]) for i in t["ids"]})==1])))
    for i,t in enumerate(chosen):
        t["ids"] = list(range(3*i,3*i+3))
    return dict(tier=TIER, source="Data from the ChEMBL Database, archived phase 4 and R3D v3 records.",
                attribution="https://chembl.gitbook.io/chembl-interface-documentation/about",
                rows=flat, triples=chosen, train=train, counts=counts, screen=dict(Counter(log.values())))


def main(out,base,cache,more,*paths):
    stamp = clean()
    enc = [tokenizer(p,k) for p,k in zip(paths,ORDER,strict=True)]
    panel = build(base,cache,more,enc)
    out.mkdir()
    save(out/"panel.json",panel)
    save(out/"lock.json",dict(tier=TIER,commit=stamp,panel=digest(out/"panel.json"),
                             molecules={f.name:digest(f) for f in sources()[3:]},
                             extension=digest(HERE/"pages.json"),mechanisms=PAGES,i3=I3_PANEL))
    print(panel["counts"],flush=True)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))

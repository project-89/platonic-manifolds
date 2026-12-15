"""Post hoc. Keep both molecular queries and the candidate pool fixed while changing rivals."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem, DataStructs

from experiments.molecular_2d_matrix.prepare import components, save
from .measure import TIER, UNIFORM, clean, measure_maps, write
from .prepare import HERE, design, digest
from .report import credit, compare
from .targets import build


def blocks(p):
    rows = p["rows"][:2*p["primary"]]
    fp = [components(Chem.MolFromSmiles(r["smiles"]))[2] for r in rows]
    graph = nx.Graph()
    for i,j in combinations(range(0,len(rows),2),2):
        a,b = rows[i],rows[j]
        if a["stem"]==b["stem"] or a["length"]!=b["length"] or a["atlas_length"]!=b["atlas_length"]:
            continue
        def ok(u,v):
            ring = rows[u]["scaffold"]
            return not (ring and ring==rows[v]["scaffold"]) and DataStructs.TanimotoSimilarity(fp[u],fp[v]) < .4
        if all(ok(u,v) for u in (i,i+1) for v in (j,j+1)):
            graph.add_edge(i,j)
    # Sorted pair insertion, unweighted maximum matching. Every donor gets two new rivals.
    matches = sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph,maxcardinality=True))
    group = np.array([[i,i+1,j,j+1] for i,j in matches])
    if len(np.unique(group)) != group.size:
        raise ValueError("Overlapping blocks")
    return group


def order(g):
    return np.stack((g,g[:,[0,2,1,3]],g[:,[0,3,1,2]]))


def score(dest):
    commit = clean()
    p, sets = design()
    g = blocks(p)
    ix = sets[0]
    ids = order(g).ravel()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,analysis="post hoc",commit=commit,
                               original=digest(HERE/"report.json"),blocks=g.tolist()))
    data = dict(np.load(HERE/"charts.npz"))
    setup = dict(np.load(HERE/"scores/setup.npz"))
    state, atlas, _ = build(HERE,data)
    all_rows = {"groups":g}
    for name in ("state","atlas","gaussian0","fixed","fp"):
        y, truth = (atlas if name=="atlas" else state)[:2]
        source = name if name in ("fixed","fp") else "live"
        if name=="gaussian0":
            y, truth = data["gaussian0_x"], dict(raw=data["gaussian0_q"])
        if name in ("fixed","fp"):
            truth = dict(raw=truth["raw"],full=truth["full"])
        count = 1+UNIFORM if name in ("state","atlas") else 200
        v = measure_maps(data[source+"_x"][ix], y[ix], data[source+"_q"][ids],
                         {k:t[ids] for k,t in truth.items()},setup["permutations"][:count])
        with np.load(HERE/"scores"/(name+".npz")) as orig:
            for k in truth:
                a = v[k].reshape(count,3,len(g),4)
                np.testing.assert_allclose(a[:,0],orig[k][:count,g],atol=1e-11,rtol=0)
                all_rows[name+"_"+k] = a
    write(dest, "margins", all_rows)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
                                margins=digest(dest/"margins.npz")))


def report(dest):
    lock = json.loads((dest/"lock.json").read_bytes())
    if digest(dest/"pre.json")!=lock["pre_run_bundle_sha256"] or digest(dest/"margins.npz")!=lock["margins"]:
        raise ValueError("Changed comparison")
    a = dict(np.load(dest/"margins.npz"))
    g = a.pop("groups")
    np.testing.assert_array_equal(g,blocks(design()[0]))
    summary = dict(tier=TIER,analysis="post hoc",blocks=len(g),donors=int(g.size),results={})
    for name,m in a.items():
        result = summary["results"][name] = {}
        for kind,x in (("margin",m), ("accuracy",credit(m))):
            # Each of the four molecules appears once per round. Average the two cross-stem rounds.
            block = x.mean(-1)
            same = block[:,0]
            cross = block[:,1:].mean(1)
            result[kind] = dict(same=compare(same), different=compare(cross), change=compare(cross-same))
    return json.dumps(summary,indent=1,allow_nan=False)+"\n"


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--create",type=Path)
    args = cli.parse_args()
    dest = args.create or HERE/"alternatives"
    if args.create:
        score(dest)
        with (dest/"summary.json").open("x") as f:
            f.write(report(dest))
    if (dest/"summary.json").read_text()!=report(dest):
        raise ValueError("Post hoc mismatch")
    print("Post hoc summary",digest(dest/"summary.json"))

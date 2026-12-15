"""Replay the fixed I5G reference maps, changing only held-out pairs and wording."""
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from rdkit import Chem

from experiments.molecular_2d_hydration import measure as old
from .panel import HERE, TIER, clean, save, digest
from .prepare import GROUPS, panel, rows_of

SCALES = ("AB","CD")
N = old.N


def strata(rows):
    # Compare rounded values, never binary roundoff in sums of identical fragments.
    p = np.round([r["logp"] for r in rows],6)
    e = np.array([r["dg"] for r in rows])
    return np.sign((p[::2]-p[1::2])*(e[::2]-e[1::2])).astype(int)


def weights(order):
    n = len(order)
    out = np.full(n,1./n)
    for sign in (1,-1):
        use = order==sign
        if not use.any():
            raise ValueError("Both strict order strata are required")
        out[use] = np.count_nonzero(order)/(2*n*use.sum())
    np.testing.assert_allclose([out.sum(),out@order],[1.,0.],atol=1e-14)
    return out


def components(rows):
    """Partition pairs by transitive overlap of study or multi-ring scaffold."""
    g = nx.Graph()
    last = {}
    for i,r in enumerate(rows):
        pair = i//2
        g.add_node(pair)
        tags = [("study",o["ref"]) for o in r["observations"]]
        if r["scaffold"]:
            tags.append(("ring",r["scaffold"]))
        for key in tags:
            if key in last:
                g.add_edge(pair,last[key])
            last[key] = pair
    return [sorted(c) for c in nx.connected_components(g)]


def sensitivity(rows):
    queries = [Chem.MolFromSmarts(s) for s in ("c1ccccc1-c1ccccc1","[O]-[O]","[C;R]=[N;R]")]
    flagged = np.array([any(Chem.MolFromSmiles(r["smiles"]).HasSubstructMatch(q)
                            for q in queries) for r in rows])
    return ~flagged.reshape(-1,2).any(1)


def inputs():
    groups = panel()
    rows = rows_of(groups)
    original,bands = old.inputs()
    pre = json.loads((HERE/"pre.json").read_bytes())
    meta = json.loads((HERE/"features.json").read_bytes())
    q = json.loads((HERE/"qwen.json").read_bytes())
    if (pre["panel"]!=digest(HERE/"panel/lock.json") or meta["features"]!=digest(HERE/"features.npz")
            or meta["pre_run_bundle_sha256"]!=digest(HERE/"pre.json")
            or q["panel"]!=digest(HERE/"texts.json") or q["output_sha256"]!=digest(HERE/"qwen.npz")):
        raise ValueError("Unsealed inputs")
    with np.load(HERE/"features.npz") as z, np.load(HERE/"qwen.npz") as a:
        fresh = dict(z)
        fresh["qwen"] = a["states"].astype(float)
        for lens in (fresh["lengths"],a["lengths"]):
            if any(np.ptp(line[:4]) for line in lens.reshape(2,5)):
                raise ValueError("Length imbalance")
    for k in ("ordinal","distinct"):
        fresh[k] = original[k]
    physical = {k:np.vstack([original[k][:2*N],fresh[k]]) for k in ("live","fp","fixed","descriptors")}
    test = np.array([r["band"] for r in rows]).reshape(-1,2)
    return groups,physical,{"AB":original,"CD":fresh},np.vstack([bands[:N],test])


def measure(dest):
    stamp = clean()
    groups,x,langs,bands = inputs()
    swaps = old.signs()
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,protocol=digest(Path(__file__).with_name("PROTOCOL.md")),
        inputs={k:digest(HERE/k) for k in ("panel/lock.json","features.json","qwen.json")},
        original={k:digest(old.HERE/k) for k in ("panel/lock.json","features.json","qwen.json")}))
    order = np.concatenate([strata(groups[name]) for name in GROUPS])
    boundaries = np.cumsum([0]+[len(groups[k])//2 for k in GROUPS])
    np.savez_compressed(dest/"setup.npz",bands=bands,swaps=swaps,order=order,bounds=boundaries,
                        mass=old.scalar(np.round(x["descriptors"][:,0],6),bands,swaps[:200]),
                        permutations=old.PERMS,sensitivity=sensitivity(groups["henry"]))
    charts = {}
    for key,source,target,d in old.arms():
        if (source,d) not in charts:
            z = old.chart(x[source],d,source=="descriptors",n=2*N)
            charts[source,d] = old.normalized(z[::2]-z[1::2])
        for code in SCALES:
            result = old.polar_scores(charts[source,d],langs[code][target].reshape(2,5,-1),bands,
                     swaps if key in old.MAIN else swaps[:200],rank=1 if target=="ordinal" else 4)
            np.savez_compressed(dest/(code+"_"+key+".npz"),**result)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
          files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))
    print("Seal",digest(dest/"lock.json"))


if __name__=="__main__":
    measure(Path(sys.argv[1]))

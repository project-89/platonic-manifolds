"""Allocate new I5E pairs from the remaining I5D inventory before reading language states."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from rdkit import Chem, DataStructs

from experiments.molecular_2d_anchors.bundle import TIER, clean
from experiments.molecular_2d_anchors.measure import checked
from experiments.molecular_2d_differences import panel as earlier
from experiments.molecular_2d_differences.prepare import HERE as I5D, PANEL as I5D_PIN
from experiments.molecular_2d_matrix.prepare import digest, save


def inventory(*paths):
    rows, bits = earlier.inventory(*paths)
    used = json.loads(checked(I5D/"panel/panel.json", I5D_PIN))["rows"]
    keys = {r["ik14"] for r in used}
    names = {r["subject"].casefold() for r in used}
    ids = {r["chembl_id"] for r in used}
    rings = {r["scaffold"] for r in used if r["scaffold"]}
    prior = [earlier.i5.components(Chem.MolFromSmiles(r["smiles"]))[2] for r in used]
    fresh, fps = [], []
    for r, fp in zip(rows, bits):
        if r["ik14"] in keys or r["subject"].casefold() in names or r["chembl_id"] in ids:
            continue
        peak = max(r["prior_peak"], max(DataStructs.BulkTanimotoSimilarity(fp, prior)))
        if peak < .70:
            fresh.append(dict(r, prior_peak=peak, prior_scaffold=r["prior_scaffold"] or r["scaffold"] in rings))
            fps.append(fp)
    return fresh, fps


def allocate(rows, bits):
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[r["length"], r["atlas_length"]].append(i)
    same, other = [], []
    for _, group in sorted(buckets.items()):
        for i,j in combinations(group, 2):
            ring = rows[i]["scaffold"]
            if ring and ring == rows[j]["scaffold"]:
                continue
            if DataStructs.TanimotoSimilarity(bits[i], bits[j]) >= .40:
                continue
            arm = same if rows[i]["stem"] == rows[j]["stem"] else other
            arm.append((i,j))
    # Use every possible same-stem pair. Lexicographically earlier edges break ties.
    graph = nx.Graph()
    for k,(i,j) in enumerate(sorted(same)):
        graph.add_edge(i, j, weight=1 << (len(same)-1-k))
    primary = sorted(tuple(sorted(pair)) for pair in nx.max_weight_matching(graph, maxcardinality=True))
    used = {i for pair in primary for i in pair}
    secondary = []
    for k in np.random.default_rng(891724).permutation(len(other)):
        i,j = other[k]
        if i not in used and j not in used:
            secondary.append((i,j))
            used.update((i,j))
    pairs = primary + secondary
    chosen = [rows[i] for pair in pairs for i in pair]
    for key in ("ik14", "subject", "chembl_id"):
        if len({r[key] for r in chosen}) != len(chosen):
            raise ValueError("Repeated identity")
    return dict(tier=TIER, source="ChEMBL Database release 37. CC BY-SA 3.0.",
                attribution="https://chembl.gitbook.io/chembl-interface-documentation/about",
                eligible=len(rows), same_edges=len(same), primary=len(primary), different=len(secondary),
                stems=len({rows[i]["stem"] for i,_ in primary}), rows=chosen,
                similarity=[DataStructs.TanimotoSimilarity(bits[i],bits[j]) for i,j in pairs])


if __name__ == "__main__":
    commit = clean()
    dest = Path(sys.argv[1])
    p = allocate(*inventory(*map(Path, sys.argv[2:])))
    dest.mkdir()
    save(dest/"panel.json", p)
    save(dest/"lock.json", dict(tier=TIER, commit=commit, previous=I5D_PIN, sha256=digest(dest/"panel.json")))
    print({k:p[k] for k in ("eligible", "same_edges", "primary", "different", "stems")}, digest(dest/"panel.json"))

"""M2D-I1. Insert each 2D structure independently into the pinned 100k bath."""
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import rdkit
from rdkit import Chem

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import (
    ROOT, clean, cohort, components, digest, features, save)
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_multiview.study import graph_queries
from experiments.molecular_2d_subspace.prepare import N, OLD, TIER, external


def structures(items, keys, scaffolds):
    """Fingerprint records in original order. Never use their names or drug classes."""
    bits = np.zeros((len(items), 536), np.uint8)
    desc = np.empty((len(items), 15))
    overlap = np.empty(len(items), bool)
    for i, item in enumerate(items):
        sm = item["smiles"]
        key, scaf, _ = components(Chem.MolFromSmiles(sm))
        if key != item["ik14"] or key in keys:
            raise ValueError(f"Changed or anchored connectivity at row {i}")
        overlap[i] = bool(scaf and scaf in scaffolds)
        packed, desc[i] = features((str(i), sm, "", key))
        bits[i, :len(packed)] = np.frombuffer(packed, np.uint8)
    return bits, desc, overlap


def main(base, out):
    stamp = clean()
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("Use a fresh output directory outside the checkout")
    inp = base / "input"
    if digest(inp / "manifest.json") != digest(OLD / "input/manifest.json"):
        raise ValueError("Unpinned anchor table")
    verify(inp)
    if json.loads((inp / "bounds.json").read_bytes())["iupac_train"] != [0, N]:
        raise ValueError("Unexpected anchor boundaries")
    dataset = cohort.sources()[0]
    items = json.loads(dataset.read_bytes())["items"]
    if [row["id"] for row in items] != list(range(1011)):
        raise ValueError("Unexpected cohort order")
    out.mkdir()
    save(out / "lock.json", dict(
        tier=TIER, commit=stamp, cohort=digest(dataset), anchors=N,
        inputs=digest(inp / "manifest.json"), graph=digest(OLD / "graphs/manifest.json"),
        bath=digest(OLD / "baths/manifest.json"), rdkit=rdkit.__version__, numpy=np.__version__))
    with (inp / "cohort.jsonl").open() as stream:
        anchors = [json.loads(line) for line in islice(stream, N)]
    keys = {r[3] for r in anchors}
    if len(keys) != N:
        raise ValueError("Incomplete or repeated anchor connectivity")
    bits, desc, overlap = structures(items, keys, {r[4] for r in anchors if r[4]})
    lib = out / "query.so"
    subprocess.run(["clang++", "-O3", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC",
                    "-pthread", str(ROOT / "experiments/molecular_2d_subspace/query.cpp"),
                    "-o", str(lib)], check=True)
    # Exclude all rows after the anchor prefix, especially the older drug probes.
    j, w, peak = external(lib, np.vstack((np.load(inp / "bits.npy")[:N], bits)),
                          np.vstack((np.load(inp / "descriptors.npy")[:N], desc)), N, N)
    live, fixed, motion = graph_queries(base, out, j, w)
    fp = np.unpackbits(bits[:, :256], axis=1)
    with (out / "molecules.npz").open("xb") as stream:
        np.savez(stream, ids=np.arange(len(items)), live=unit(live.astype(float)),
                 fixed=unit(fixed.astype(float)), fp=unit(fp.astype(float)),
                 peak=peak, scaffold_overlap=overlap)
    save(out / "setup.json", dict(
        tier=TIER, pre_run_bundle_sha256=digest(out / "lock.json"), count=len(items),
        dimensions=live.shape[1], relative_edge_motion=motion,
        anchor_scaffold_overlap=int(overlap.sum()), anchor_ecfp4_ge_40=int((peak >= .4).sum())))
    save(out / "manifest.json", {f.name: digest(f) for f in sorted(out.iterdir())
                                 if f.suffix != ".so"})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

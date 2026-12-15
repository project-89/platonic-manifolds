"""M2D-I3. Insert new 2D donors and pool their names in the frozen I1 views."""
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import rdkit

from experiments.molecular_2d_intervention.molecules import structures
from experiments.molecular_2d_intervention.prepare import RESULTS as I1, inputs
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import ROOT, SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_multiview.study import graph_queries
from experiments.molecular_2d_subspace.prepare import N, OLD, TIER, external
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool, write

WORDS = I1 / "raw/smol/words.npz"
WORDS_SHA256 = "41e5694c7335972135f1abe65a6698a23b8f76006c7bdb7a555a034f4d8d7d85"


def language(base, rows):
    """Rebuild old and new pooled rows together, saving only the new suffix."""
    if digest(WORDS) != WORDS_SHA256:
        raise ValueError("I1 token pools changed")
    old = [r["subject"] for r in inputs()[0]]
    names = old + [r["subject"] for r in rows]
    counts, _, vocab, p, vectors = count_table(base, names)
    result = {}
    with np.load(WORDS) as prior:
        for key, code in dictionaries(vocab, p, vectors):
            if key in ("atlas", "gaussian0"):
                pooled = pool(counts[-len(names):], code)
                if not np.array_equal(pooled[:len(old)], prior[key]):
                    raise ValueError(f"I1 {key} pooling changed")
                result[key] = pooled[len(old):]
            if key == "gaussian0":
                break
    return result


def physical(base, rows, out):
    """The I1 top-25 insertion uses only the first 100,000 bath rows as anchors."""
    inp = base / "input"
    with (inp / "cohort.jsonl").open() as stream:
        anchors = [json.loads(line) for line in islice(stream, N)]
    keys = {r[3] for r in anchors}
    if len(keys) != N:
        raise ValueError("Incomplete or repeated anchor connectivity")
    bits, desc, overlap = structures(rows, keys, {r[4] for r in anchors if r[4]})
    lib = out / "query.so"
    subprocess.run(["clang++", "-O3", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC",
                    "-pthread", str(ROOT / "experiments/molecular_2d_subspace/query.cpp"),
                    "-o", str(lib)], check=True)
    j, w, peak = external(lib, np.vstack((np.load(inp / "bits.npy")[:N], bits)),
                          np.vstack((np.load(inp / "descriptors.npy")[:N], desc)), N, N)
    # graph_queries also verifies the graph, bath, tokenizer, token table and atlas pins.
    live, fixed, motion = graph_queries(base, out, j, w)
    fp = np.unpackbits(bits[:, :256], axis=1)
    return dict(live=unit(live.astype(float)), fixed=unit(fixed.astype(float)),
                fp=unit(fp.astype(float)), peak=peak, scaffold_overlap=overlap), motion


def main(base, panel, out):
    stamp = clean()
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("Use a fresh external output directory")
    inp = base / "input"
    if digest(inp / "manifest.json") != digest(OLD / "input/manifest.json"):
        raise ValueError("Unpinned anchor table")
    verify(inp)
    if json.loads((inp / "bounds.json").read_bytes())["iupac_train"] != [0, N]:
        raise ValueError("Unexpected anchor boundaries")
    rows = json.loads(panel.read_bytes())["rows"]
    if not rows or len({r["ik14"] for r in rows}) != len(rows):
        raise ValueError("Empty or repeated donor connectivity")
    out.mkdir()
    save(out / "lock.json", dict(
        tier=TIER, commit=stamp, panel=digest(panel), anchors=N, prior_words=WORDS_SHA256,
        inputs=digest(inp / "manifest.json"), graph=digest(OLD / "graphs/manifest.json"),
        bath=digest(OLD / "baths/manifest.json"), atlas=SOURCES["spectral_prefix.npz"],
        tokenizer=SOURCES["gpt2_tokenizer.json"], rdkit=rdkit.__version__, numpy=np.__version__))
    mol, motion = physical(base, rows, out)
    words = language(base, rows)
    write(out / "features.npz", {**mol, **words})
    save(out / "setup.json", dict(
        tier=TIER, pre_run_bundle_sha256=digest(out / "lock.json"), count=len(rows),
        dimensions=mol["live"].shape[1], relative_edge_motion=motion,
        anchor_scaffold_overlap=int(mol["scaffold_overlap"].sum()),
        anchor_ecfp4_ge_40=int((mol["peak"] >= .4).sum()),
        prior_pools_reproduced=sorted(words)))
    save(out / "manifest.json", {p.name: digest(p) for p in sorted(out.iterdir())
                                 if p.suffix != ".so"})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

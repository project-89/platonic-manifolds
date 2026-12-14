"""Structure-only M2D-02 representations. Names and class labels stay outside."""

import json
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist

from experiments.molecular_2d_scaling import cohort as source
from experiments.molecular_2d_scaling.sweep import KNN

ROOT = source.ROOT
BASE = ROOT / "results/molecular_2d_scaling"
METHODS = ("e7c", "ecfp4", "maccs", "atom_pairs", "bond_heat", "equal_mix")
N, D = 768, 128
POOLS = (128, N)


def heat(mol):
    """Trace per atom of exp(-t L) for the bond-order normalized Laplacian."""
    from rdkit import Chem

    adj = Chem.GetAdjacencyMatrix(mol, useBO=True).astype(float)
    degree = adj.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("Isolated atom in archived parent graph")
    z = 1 / np.sqrt(degree)
    lap = np.eye(len(adj)) - (z[:, None] * adj * z[None, :])
    spectrum = np.linalg.eigvalsh((lap + lap.T) / 2)
    return np.exp(-np.outer(np.geomspace(.125, 16., 16), spectrum)).mean(1)


def features():
    from rdkit import Chem, DataStructs, __version__
    from rdkit.Chem import rdFingerprintGenerator as gen
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics

    cohort = source.sources()[0]
    items = json.loads(cohort.read_bytes())["items"]
    for line in (BASE / "receipts.sha256").read_text().splitlines():
        digest, path = line.split()
        if path.startswith("raw/") and sha256((BASE / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed parent receipt {path}")
    meta = json.loads((BASE / "raw/cohort.json").read_bytes())
    if (meta["groups"] != [x["cluster_id"] for x in items] or
            [meta["classes"][y] for y in meta["labels"]] != [x["object"] for x in items] or
            [x["id"] for x in items] != list(range(len(items)))):
        raise ValueError("Changed row order")
    mols = [Chem.MolFromSmiles(x["smiles"]) for x in items]
    phys = [compute_rdkit_physics(x["smiles"]) for x in items]
    if any(p["ik14"] != x["ik14"] for p, x in zip(phys, items)):
        raise ValueError("Connectivity mismatch")

    def matrix(fps):
        return np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])

    fp4, fp6, maccs = (matrix([p[k] for p in phys]) for k in ("fp4", "fp6", "maccs"))
    atom_pairs = gen.GetAtomPairGenerator(includeChirality=False, use2D=True)
    pairs = matrix([atom_pairs.GetSparseCountFingerprint(m) for m in mols])
    desc = np.stack([p["desc"] for p in phys])
    traces = np.stack([heat(m) for m in mols])
    # Reverse atom indexing, preserving each molecule's connectivity.
    reverse = np.stack([heat(Chem.RenumberAtoms(m, list(reversed(range(m.GetNumAtoms())))))
                        for m in mols])
    gap = float(np.abs(reverse - traces).max())
    if not gap < 1e-10:
        raise ValueError("Heat trace depends on atom order")
    diag = dict(rdkit=__version__, max_heat_reindex_error=gap)
    inputs = dict(e7c=.45 * fp4 + .25 * fp6 + .20 * maccs, ecfp4=fp4, maccs=maccs,
                  atom_pairs=pairs, desc=desc, traces=traces)
    return meta, inputs, diag


def rbf(x, n):
    train = x[:n]
    x = (x - train.mean(0)) / np.maximum(train.std(0), 1e-6)
    return np.exp(-cdist(x, x[:n], "sqeuclidean") / (2 * x.shape[1]))


def kernel(inputs, name, tr, te):
    rows = np.r_[tr, te]
    index = np.ix_(rows, tr)
    if name == "e7c":
        sim = inputs[name][index] + .10 * rbf(inputs["desc"][rows], len(tr))
    elif name in ("bond_heat", "equal_mix"):
        sim = rbf(inputs["traces"][rows], len(tr))
        if name == "equal_mix":
            sim = (inputs["ecfp4"][index] + inputs["maccs"][index]
                   + inputs["atom_pairs"][index] + sim) / 4
    else:
        sim = inputs[name][index]
    np.fill_diagonal(sim[:len(tr)], 0.)
    if not np.isfinite(sim).all() or np.any(sim < 0):
        raise ValueError("Invalid 2D similarities")
    return sim


def blocks(sim):
    """As in M2D-01. Preserve the pre-normalization profile for stage contrasts."""
    n = sim.shape[1]
    idx = np.argpartition(-sim, KNN, axis=1)[:, :KNN]
    sparse = np.zeros_like(sim)
    i = np.arange(len(sim))[:, None]
    sparse[i, idx] = sim[i, idx]
    sym = np.maximum(sparse[:n], sparse[:n].T)
    degree = sparse.sum(1)
    if np.any(degree <= 0):
        raise ValueError("No affinity to any reference")
    d = 1 / np.sqrt(sym.sum(1))
    kt = sym * d[:, None] * d[None, :]
    cross = sparse * (1 / np.sqrt(degree))[:, None] * d[None, :]
    return (kt + kt.T) / 2, sparse, cross

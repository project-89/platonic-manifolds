"""Offline targets for direct 2D → ZeroNN transfer. No model weights or hidden states."""
import json

import numpy as np

from experiments.molecular_2d_alignment.language import TEXT, unit
from experiments.molecular_2d_scaling import cohort
from .atlas import HERE, ROOT, sha

COHORT = ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
SLICES = HERE / "atlas_rows.npz"
SEEDS = tuple(range(20262215, 20262220))
MAIN = "prefix1024"


def molecular():
    """Construct only the primary 1,011 structure rows of M2D-01."""
    from rdkit import DataStructs, __version__
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics
    items = json.loads(COHORT.read_bytes())["items"]
    if [x["id"] for x in items] != list(range(1011)):
        raise ValueError("Bad item order")
    groups = np.array([x["cluster_id"] for x in items])
    folds = cohort.grouped_folds(groups)
    classes, y = np.unique([x["object"] for x in items], return_inverse=True)
    props = [compute_rdkit_physics(x["smiles"]) for x in items]
    if any(p["ik14"] != x["ik14"] for p, x in zip(props, items)):
        raise ValueError("Structure mismatch")

    def matrix(k):
        fp = [p[k] for p in props]
        return np.array([DataStructs.BulkTanimotoSimilarity(f, fp) for f in fp])

    fp4 = matrix("fp4")
    if fp4[folds[:, None] != folds[None, :]].max() >= .4:
        raise ValueError("Cross-fold ECFP4 overlap")
    for field in ("ik14", "bm_scaffold"):
        membership = {}
        for f, x in zip(folds, items):
            if field == "bm_scaffold" and x["bm_scaffold_n_rings"] < 2:
                continue
            if membership.setdefault(x[field], f) != f:
                raise ValueError(f"Cross-fold {field} overlap")
    kernel = .45 * fp4 + .25 * matrix("fp6") + .20 * matrix("maccs")
    desc = np.stack([p["desc"] for p in props])
    return dict(groups=groups.tolist(), folds=folds.tolist(), classes=classes.tolist(),
                labels=y.tolist(), rdkit=__version__), (kernel, desc)


def pooled(rows, vectors, freq):
    weights = 1e-4 / (1e-4 + np.maximum(freq, 1e-12))
    w = vectors * weights[:, None]
    z = np.zeros((len(rows), w.shape[1]))
    for i, phrases in enumerate(rows):
        if phrases:
            z[i] = unit(np.stack([w[p].sum(0) for p in phrases])).mean(0)
    return unit(z)


def spectra(x):
    return np.hstack([unit(h) for h in np.hsplit(x.astype(float), 2)]) / np.sqrt(2.)


def views():
    origin = json.loads((HERE/"origin.json").read_bytes())
    if sha(SLICES) != origin["subset_sha256"]:
        raise ValueError("Wrong slice of large atlas")
    with np.load(TEXT, allow_pickle=False) as f, np.load(SLICES, allow_pickle=False) as h:
        ids = f["ids"]
        if not np.array_equal(h["ids"], ids):
            raise ValueError("Mismatched token order")
        names = [[row] for row in json.loads(str(f["names"]))]
        mech = json.loads(str(f["phrases"]))
        forms = [tuple(sorted(map(tuple, row))) for row in mech]
        classes = {v: i for i, v in enumerate(sorted(set(forms) - {()}))}
        keys = np.asarray([classes.get(form, -1) for form in forms])
        rows = {}
        for label, texts in (("name", names), ("mech", mech)):
            rows[label] = [[np.searchsorted(ids, phrase) for phrase in row] for row in texts]
        targets = {k: {} for k in rows}

        def add(label, w, f1):
            for k in rows:
                z = pooled(rows[k], w, f1)
                mask = keys >= 0 if k == "mech" else np.ones(len(names), bool)
                if not np.isfinite(z).all() or not z[mask].any(1).all():
                    raise ValueError(f"Invalid text vector for {k}/{label}")
                targets[k][label] = z

        add("spec768", spectra(f["1b_spec"]), f["1b_freq"])
        add("capital512", unit(f["cc"].astype(float)), f["1b_freq"])
        for factor in ("u2", "w2", "u1", "w1"):
            add(factor, unit(h[factor + "_pmi"].astype(float)), f["1b_freq"])
        for d in (768, 1024):
            add("prefix" + str(d), spectra(h[f"z_spec_d{d}"]), h["p1"])
        for i, seed in enumerate(SEEDS):
            v = unit(np.random.default_rng(seed).standard_normal((len(ids), 1024)))
            add("tokens" + str(i), v, h["p1"])
    return targets, keys

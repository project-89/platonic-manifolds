"""Cross-fit I1 patches on named prompts. No answer scores enter any fit."""
import json

import numpy as np
from scipy.linalg import eigh

from experiments.molecular_2d_matrix.prepare import SOURCES, digest
from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_subspace.prepare import OLD
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool
from .prepare import SEED, inputs

RANK = 256
ARMS = ("live", "fixed", "fp", "shuffle", "random_donor", "zeronn", "random",
        "name", "centroid", "native")


def language(base):
    """Pool the same SIF-weighted tokens in the spectral and Gaussian dictionaries."""
    for name in ("spectral_prefix.npz", "gpt2_tokenizer.json"):
        if digest(base / name) != SOURCES[name]:
            raise ValueError(name)
    pins = json.loads((OLD / "input/manifest.json").read_bytes())
    if digest(base / "input/tokens.npz") != pins["tokens.npz"]:
        raise ValueError("Unpinned count table")
    names = [r["subject"] for r in inputs()[0]]
    counts, _, vocab, p, vectors = count_table(base, names)
    result = {}
    for key, code in dictionaries(vocab, p, vectors):
        if key in ("atlas", "gaussian0"):
            result[key] = pool(counts[-len(names):], code)
        if key == "gaussian0":
            break
    return result


def _pairs(panel):
    return np.array([[p["i"], p["j"]] for p in panel["pairs"]])


def controls(panel):
    """Train positions for Y and absolute donor IDs, shared across tasks and models."""
    pairs = _pairs(panel)
    folds = np.array(panel["folds"])[pairs]
    shuffle = np.empty_like(panel["train"])
    donors = np.empty_like(pairs)
    for f, tr in enumerate(panel["train"]):
        rng = np.random.default_rng(SEED + f)
        while True:
            perm = rng.permutation(len(tr))
            if np.all(perm != np.arange(len(tr))):
                shuffle[f] = perm
                break
        here = folds[:, 0] == f
        if here.sum() < 2 or not np.all(folds[here] == f):
            raise ValueError("Need at least two intact pairs per fold")
        # Conditional uniform permutations preserve the entire donor multiset.
        rng = np.random.default_rng(SEED + 10 + f)
        rows = pairs[here].ravel()
        while True:
            perm = rng.permutation(len(rows))
            if np.all(perm // 2 != np.arange(len(rows)) // 2):
                donors[here] = rows[perm].reshape(-1, 2)
                break
    return dict(shuffle=shuffle, random_donor=donors)


def _chart(train):
    """Training PCA with a retained basis for reconstruction in residual space."""
    mu = train.mean(axis=0, dtype=float)
    centered = train - mu
    n, d = centered.shape
    gram = centered @ centered.T if n < d else centered.T @ centered
    vals, vecs = eigh(gram, driver="evd")
    if len(vals) < RANK or vals[-RANK] <= vals[-1] * 1e-12:
        raise ValueError("Insufficient PCA rank")
    top = slice(None, -RANK - 1, -1)
    basis = vecs[:, top]
    if n < d:
        basis = centered.T @ (basis / np.sqrt(vals[top]))
    return unit(centered @ basis), mu, basis


def project(panel, physical, words, states):
    """Return [pair, donor, hidden] patches in selection order for each arm."""
    pairs = _pairs(panel)
    folds = np.asarray(panel["folds"])
    ctrl = controls(panel)
    classes = np.array([r["object"] for r in inputs()[0]])
    out = {k: np.empty((*pairs.shape, states.shape[1]), np.float32) for k in ARMS}
    sources = {k: physical[k] for k in ("live", "fixed", "fp")}
    for f, rows in enumerate(panel["train"]):
        tr = np.array(rows)
        if len(np.unique(tr)) != 768 or len(tr) != 768 or np.any(folds[tr] == f):
            raise ValueError("Invalid reference split")
        here = folds[pairs[:, 0]] == f
        ids = pairs[here].ravel()
        reference = states[tr]
        y, mu, basis = _chart(reference)
        radius = np.linalg.norm(reference - mu, axis=1).mean()

        def patch(key, predictions):
            full = mu + radius * (predictions @ basis.T)
            out[key][here] = full.reshape(-1, 2, states.shape[1])

        for key, source in sources.items():
            x, center, axes = _chart(source[tr])
            query = unit((source[ids] - center) @ axes)
            rotation = rotate(x, y)[0]
            patch(key, query @ rotation)
            if key != "live":
                continue
            patch("shuffle", query @ rotate(x, y[ctrl["shuffle"][f]])[0])
            others = ctrl["random_donor"][here].ravel()
            patch("random_donor", unit((source[others] - center) @ axes) @ rotation)
            for arm, dictionary in (("zeronn", "atlas"), ("random", "gaussian0")):
                codes = words[dictionary]
                z, offset, directions = _chart(codes[tr])
                to_state = rotate(z, y)[0]
                # Both legs train on references. No held-out words in either bridge.
                patch(arm, query @ rotate(x, z)[0] @ to_state)
                if arm == "zeronn":
                    patch("name", unit((codes[ids] - offset) @ directions) @ to_state)

        # Privileged controls alone can use the held-out class or actual named state.
        labels = classes[pairs[here, 0]]
        means = [reference[classes[tr] == label].mean(0, dtype=float) for label in labels]
        out["centroid"][here] = np.asarray(means)[:, None, :]
        out["native"][here] = states[pairs[here]]
    if not all(np.isfinite(a).all() for a in out.values()):
        raise ValueError("Nonfinite patch")
    return out

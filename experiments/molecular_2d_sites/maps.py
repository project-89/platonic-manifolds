"""M2D-I2 transfer. The entire selected residual span shares one I1 map."""
import numpy as np

from experiments.molecular_2d_intervention.maps import ARMS as I1_ARMS, _chart
from experiments.molecular_2d_intervention.prepare import RESULTS, digest, inputs
from experiments.molecular_2d_matrix.views import rotate, unit

ARMS = I1_ARMS + ("oracle",)
SEED = 891282
I1_MANIFEST = "038c7c885cee1fc6a5397292ff3be1cd24b2ab65d2517b748e8d22114c1d37d4"


def _sources():
    """Read the two pinned I1 input arrays without loading any I1 outcomes."""
    manifest = RESULTS / "receipts.sha256"
    if digest(manifest) != I1_MANIFEST:
        raise ValueError("I1 manifest mismatch")
    pins = {file: sha for sha, file in (line.split() for line in manifest.read_text().splitlines())}
    physical, words = "./physical/molecules.npz", "./raw/smol/words.npz"
    for filename in (physical, words):
        if digest(RESULTS / filename) != pins[filename]:
            raise ValueError(filename)
    with np.load(RESULTS / physical) as mol, np.load(RESULTS / words) as codes:
        if not np.array_equal(mol["ids"], np.arange(1011)):
            raise ValueError("I1 row order")
        return {k: mol[k] for k in ("live", "fixed", "fp")}, dict(codes)


def controls(train, pairs):
    """Position derangement (seed 891282) and absolute donor IDs (seed 891292)."""
    pairs = np.asarray(pairs)
    if len(train) != 768 or pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2:
        raise ValueError("Need 768 references and at least two donor pairs")
    rng = np.random.default_rng(SEED)
    while True:
        shuffle = rng.permutation(len(train))
        if np.all(shuffle != np.arange(len(train))):
            break
    rng = np.random.default_rng(SEED + 10)
    while True:
        perm = rng.permutation(pairs.size)
        if np.all(perm // 2 != np.arange(pairs.size) // 2):
            break
    return dict(shuffle=shuffle, random_donor=pairs.ravel()[perm].reshape(pairs.shape))


def project(train, pairs, states):
    """Fit on references only. Return float32 [pair, donor, slot, hidden] patches."""
    tr, pairs, states = map(np.asarray, (train, pairs, states))
    ctrl = controls(tr, pairs)
    ids = pairs.ravel()
    rows = inputs()[0]
    groups = np.array([r["cluster_id"] for r in rows])
    classes = np.array([r["object"] for r in rows])
    if states.ndim != 3 or states.shape[0] != len(rows):
        raise ValueError("Residuals need a slot axis and original cohort order")
    if (tr.ndim != 1 or np.unique(tr).size != len(tr)
            or np.unique(groups[ids]).size != len(ids)
            or np.intersect1d(groups[tr], groups[ids]).size):
        raise ValueError("Invalid structure group split")
    labels = classes[pairs[:, 0]]
    if np.any(labels != classes[pairs[:, 1]]) or not np.isin(labels, classes[tr]).all():
        raise ValueError("Need same-class pairs with a reference centroid")

    # Concatenating slots before PCA keeps the rank at 256 even for the full span.
    flat = states.reshape(len(rows), -1)
    reference = flat[tr]
    y, mu, basis = _chart(reference)
    radius = np.linalg.norm(reference - mu, axis=1).mean()
    shape = (*pairs.shape, *states.shape[1:])
    out = {}

    def patch(key, predictions):
        out[key] = (mu + radius * (predictions @ basis.T)).reshape(shape).astype(np.float32)

    sources, words = _sources()
    for key, source in sources.items():
        x, center, axes = _chart(source[tr])
        query = unit((source[ids] - center) @ axes)
        patch(key, query @ rotate(x, y)[0])
        if key != "live":
            continue
        patch("shuffle", query @ rotate(x, y[ctrl["shuffle"]])[0])
        positions = np.empty(len(rows), dtype=int)
        positions[ids] = np.arange(len(ids))
        out["random_donor"] = out["live"].reshape(-1, *states.shape[1:])[positions[ctrl["random_donor"]]]
        for arm, dictionary in (("zeronn", "atlas"), ("random", "gaussian0")):
            codes = words[dictionary]
            z, offset, directions = _chart(codes[tr])
            to_state = rotate(z, y)[0]
            patch(arm, query @ rotate(x, z)[0] @ to_state)
            if arm == "zeronn":
                patch("name", unit((codes[ids] - offset) @ directions) @ to_state)

    # Privileged diagnostics. Oracle isolates the loss from the target chart and
    # shared radius by encoding the actual held-out state through those steps.
    means = [reference[classes[tr] == label].mean(0, dtype=float) for label in labels]
    out["centroid"] = np.repeat(means, 2, axis=0).reshape(shape).astype(np.float32)
    out["native"] = states[pairs].astype(np.float32)
    patch("oracle", unit((flat[ids] - mu) @ basis))
    if not all(np.isfinite(out[key]).all() for key in ARMS):
        raise ValueError("Nonfinite residual patch")
    return {key: out[key] for key in ARMS}

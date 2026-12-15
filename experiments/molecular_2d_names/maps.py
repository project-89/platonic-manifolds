"""I3. One frozen early-span fit per recipient, paired controls for each route."""
import json

import numpy as np

from experiments.molecular_2d_intervention.maps import _chart
from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_sites.maps import _sources
from experiments.molecular_2d_sites.panel import ORDER, RESULTS as I2, WIDTH, digest

SOURCES = ("live", "fixed", "fp", "zeronn", "random")
SEED = 891483
I2_MANIFEST = "cdee6297e979103b493ab45e405dc39512196f07e6b14ba6422b95a58587cf05"


def controls(n, width=2):
    """One training derangement and one held-out permutation shared by all arms."""
    if n < 2:
        raise ValueError("An unrelated donor requires at least two groups")
    rng = np.random.default_rng(SEED)
    while True:
        shuffle = rng.permutation(768)
        if np.all(shuffle != np.arange(768)):
            break
    rng = np.random.default_rng(SEED + 10)
    while True:
        donor = rng.permutation(width*n)
        if np.all(donor//width != np.arange(width*n)//width):
            break
    return dict(shuffle=shuffle, donor=donor.reshape(n, width))


def _reference(tag, train):
    """Slice only the original I2 training rows, in their exact fitted order."""
    manifest = I2 / "receipts.sha256"
    if tag not in ORDER or digest(manifest) != I2_MANIFEST:
        raise ValueError("Unexpected recipient or I2 manifest")
    pins = {name: sha for sha, name in (line.split() for line in manifest.read_text().splitlines())}
    panel = "./panel/panel.json"
    states = f"./raw/transfer/{tag}_mechanism_states.npz"
    for path in (panel, states):
        if digest(I2 / path) != pins[path]:
            raise ValueError(path)
    if train.shape != (768,) or train.tolist() != json.loads((I2 / panel).read_text())["train"]:
        raise ValueError("Changed I2 reference split")
    # The six slots precede the question. The I2 mechanism and name archives
    # have identical digests and contain the same subject states.
    with np.load(I2 / states) as data:
        if not np.array_equal(data["ids"][:768], train):
            raise ValueError("Mismatched named residual IDs")
        return data["values"][:768]


def project(tag, panel, features, states, *, width=2):
    """Return float32 patches [group, donor, slot, hidden] in new-panel order."""
    tr = np.asarray(panel["train"])
    reference = _reference(tag, tr)
    states = np.asarray(states, dtype=np.float32)
    size = len(panel["rows"])
    if size % width or states.shape != (size, WIDTH, reference.shape[-1]):
        raise ValueError("Expected complete groups of aligned six-token states")
    n = size // width
    ctrl = controls(n, width)
    physical, words = _sources()
    target = reference.reshape(len(tr), -1)
    y, mu, basis = _chart(target)
    shuffled = y[ctrl["shuffle"]]
    radius = np.linalg.norm(target - mu, axis=1).mean()
    shape = (n, width, *states.shape[1:])
    out = {}

    def decode(prediction):
        return (mu + radius * (prediction @ basis.T)).reshape(shape).astype(np.float32)

    def route(key, query, anchors):
        # In the two-leg routes keep the first leg fixed and break only the
        # final reference-to-residual correspondence. The budget stays fixed.
        aligned = query @ rotate(anchors, y)[0]
        out[key] = decode(aligned)
        out[key + "_shuffle"] = decode(query @ rotate(anchors, shuffled)[0])
        out[key + "_donor"] = out[key].reshape(states.shape)[ctrl["donor"]]

    for key in ("live", "fixed", "fp"):
        x, center, axes = _chart(physical[key][tr])
        query = unit((features[key] - center) @ axes)
        route(key, query, x)
        if key == "live":
            for arm, code in (("zeronn", "atlas"), ("random", "gaussian0")):
                z, offset, directions = _chart(words[code][tr])
                route(arm, query @ rotate(x, z)[0], z)
                if arm == "zeronn":
                    # Only the explicit name control reads new token vectors.
                    named = unit((features[code] - offset) @ directions)
                    out["name"] = decode(named @ rotate(z, y)[0])

    out["native"] = states.reshape(shape)
    out["oracle"] = decode(unit((states.reshape(size, -1) - mu) @ basis))
    out["shared"] = np.repeat(out["native"].mean(1, keepdims=True), width, axis=1)
    if not all(np.isfinite(a).all() for a in out.values()):
        raise ValueError("Nonfinite residual patch")
    return out

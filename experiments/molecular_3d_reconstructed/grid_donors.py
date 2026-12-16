"""Post hoc specificity and donor accounting, using only locked M3D-10 rows."""

import gzip
import json

import numpy as np

from .adapter import digest, require
from .grid_atlas import NREF
from .grid_run import FOLDER
from .insertion_trace import TEST, TRAIN
from .native_run import TIER, check, encode


def summarize(raw):
    refs, queries = raw["ids"][:NREF], raw["ids"][NREF:]
    labels = np.asarray(raw["targets"])[:, 0]
    donors = np.array([r for r, _, _ in refs])
    result = {}
    for rid in TEST:
        idx = np.array([j for j, (r, _, _) in enumerate(queries) if r == rid])
        direction = np.array([queries[j][2] for j in idx])
        y = labels[NREF:][idx]
        floor = ((y[::2]-y[1::2])**2).mean()/4
        weights, metrics = {}, {}
        for arm in ("h60", "h120", "window60"):
            w = np.array(raw["fits"][arm]["own"]["live"]["weights"])[idx]
            weights[arm] = w
            pred = w @ labels[:NREF]
            # Signed allocation of squared error above predicting no change.
            terms = w * labels[:NREF] * (pred-2*y)[:, None] / floor
            excess = float(np.mean((pred-y)**2-y*y)/floor)
            require(abs(terms.sum(1).mean()-excess) < 1e-10, "Donor allocation drift")
            metrics[arm] = dict(excess=excess,
                size=float(np.mean(pred**2)/floor), agreement=float(2*np.mean(pred*y)/floor),
                mass={r: float(w[:, donors == r].sum(1).mean()) for r in TRAIN},
                contribution={r: float(terms[:, donors == r].sum(1).mean()) for r in TRAIN})
        overlap = {}
        for key in ("h60", "window60"):
            matrix = np.minimum(weights[key][:, None, :], weights["h120"][None, :, :]).sum(2)
            # All other centers on the same path, with traversal direction matched.
            others = (direction[:, None] == direction[None, :]) & ~np.eye(len(y), dtype=bool)
            overlap[key] = dict(same_center=float(np.diag(matrix).mean()),
                                different_center=float(matrix[others].mean()))
        result[rid] = dict(forecasts=metrics, overlap=overlap)
    return result


if __name__ == "__main__":
    check(FOLDER)
    path = FOLDER / "raw.json.gz"
    raw = json.loads(gzip.decompress(path.read_bytes()))
    print(encode(dict(tier=TIER, post_hoc=True, source=digest(path), paths=summarize(raw))).decode(), end="")

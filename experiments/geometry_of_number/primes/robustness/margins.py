"""Descriptive follow-up on masked live count rejections at the first breach."""
import gzip
import json

import numpy as np

from ...living.study import require
from .run import PRIOR, RESULTS


def margins():
    folder = RESULTS/"sweep"
    masked = json.loads((folder/"report.json").read_bytes())["groups"]["masked"]
    level = masked["bounds"]["live"]["table"][1]
    require(level is not None and level > 0, "no noisy crossing")
    samples = []
    for d, cap, mask, seed in json.loads((folder/"lock.json").read_bytes())["cases"]:
        if mask != "masked":
            continue
        with np.load(PRIOR/f"{seed}.npz", allow_pickle=False) as data:
            key = data["key"]
            n = len(key)
            x = data["live_x"][-1]
            signal = (x[1:n+1] - x[n+1:2*n+1]).T / .04
        raw = json.loads(gzip.decompress((folder/f"{seed}.json.gz").read_bytes()))
        for path in raw["paths"]:
            entry = next(p for p in path["samples"] if p["level"] == level)
            out = entry["predictions"]["live"]
            axes = out["axes"]
            if (out["rank"] != d or out["counts"] is None or
                    axes != np.flatnonzero(key.sum(axis=1) == 1).tolist()):
                continue
            truth = key[:, key[axes].argmax(axis=1)]
            counts = np.array(out["counts"])
            if np.array_equal(counts, truth):
                continue
            pos, neg = np.array(path["normal"])
            U, s, _ = np.linalg.svd(signal + level*1e-6*(pos-neg)/.04)
            X = U[:, s >= .90]
            residual = np.linalg.norm(X - truth @ X[axes], axis=1)
            bound = residual / out["smin"]
            error = np.abs(out["coef"] - truth).max(axis=1)
            require((error <= bound+1e-12).all(), "norm bound")
            for i in np.flatnonzero((counts < 0).any(axis=1)):
                samples.append(dict(seed=seed, path=path["path"], slot=int(i),
                                    count_error=float(error[i]), bound=float(bound[i]),
                                    relative=float(residual[i]/np.linalg.norm(X[i]))))
    return dict(tier="PRELIMINARY / EXPLORATORY", microradians=level, rejected_rows=samples)


if __name__ == "__main__":
    print(json.dumps(margins(), sort_keys=True, allow_nan=False, indent=2))

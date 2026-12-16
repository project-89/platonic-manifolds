"""Post hoc audit of stored path spacing. No refitting or placement calls."""

import gzip
import json

import numpy as np
from scipy.spatial.distance import cdist

from .adapter import HERE, RESULTS, ROOT, digest, require
from .insertion_trace import TEST, TRAIN
from .native_run import TIER, check, encode
from .origins_run import FOLDER

SOURCE = RESULTS / "transition01/raw.json.gz"


def audit(source):
    """Share of standardized squared distance before nonlinear affinity and voting."""
    def rows(r):
        return np.array(source["states"][r]["live"]).reshape(-1, 2, 12)

    ref = np.concatenate([rows(r) for r in TRAIN])
    scale = ref.std((0, 1))
    scale[scale < 1e-12] = 1.
    h = ref[:, 0, 8]
    paths = {}
    for r in TRAIN + TEST:
        a = rows(r)
        grid = next(p["s"] for p in source["paths"] if p["id"] == r)
        steps = np.diff(grid)
        expected = np.stack((steps[:-1], steps[1:]), axis=1).ravel()
        require(np.array_equal(a[:, 0, 8], expected) and np.array_equal(a[:, 1, 8], expected),
                "Spacing does not match incoming grid")
        info = dict(count=len(expected), low=float(expected.min()), high=float(expected.max()),
                    median=float(np.median(expected)), above_reference=int((expected > h.max()).sum()),
                    mean_reference_sd=float((expected.mean()-h.mean())/scale[8]))
        if r in TEST:
            def flat(x):
                return (x/scale).reshape(len(x), -1)
            distance = np.minimum(*(cdist(flat(a), flat(b), "sqeuclidean")
                                    for b in (ref, ref[:, ::-1])))
            # Spacing is the same in both channels, independent of their assignment.
            component = 2 * ((expected[:, None] - h) / scale[8])**2
            require(np.all(distance > 0) and np.all(component <= distance + 1e-10),
                    "Invalid distance component")
            info["median_pair_share"] = float(np.median(component / distance))
            info["mean_pair_share"] = float(np.mean(component / distance))
        paths[r] = info
    return dict(tier=TIER, post_hoc=True, source_sha256=digest(SOURCE),
                reference_sd=float(scale[8]), reference_max=float(h.max()), paths=paths)


if __name__ == "__main__":
    check(FOLDER)
    hashes = dict(line.split()[::-1] for line in (HERE / "origins_inputs.sha256").read_text().splitlines())
    require(digest(SOURCE) == hashes[str(SOURCE.relative_to(ROOT))], "Source changed")
    print(encode(audit(json.loads(gzip.decompress(SOURCE.read_bytes())))).decode(), end="")

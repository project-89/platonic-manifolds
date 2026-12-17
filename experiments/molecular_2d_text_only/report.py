"""Build a standalone, interactive comparison from the archived outcome tables."""
import json
from pathlib import Path
import sys

import numpy as np

from .pack import HERE, digest, verify


def main(raw, analysis, out):
    verify(raw)
    verify(analysis)
    decision = json.loads((analysis/"decision.json").read_bytes())
    assert decision["raw"] == digest(raw/"manifest.json")
    grid = json.loads((analysis/"grid.json").read_bytes())
    stats = {}
    for prefix in ("", "100a_", "100b_"):
        chemistry = grid[prefix+"chemistry"]
        labels = ("chemistry", "general", "scrambled", "counts", "random")
        cells = [grid[(prefix if name in labels[:3] else "")+name] for name in labels]
        stats[prefix] = dict(scores={view: [c[view]["individual"] for c in cells]
                             for view in ("primary", "centroid", "bare", "centered")},
                             control=chemistry["control"]["individual"])
    both = []
    for prefix in ("100a_", "100b_"):
        with np.load(raw/(prefix+"chemistry.npz")) as z:
            both.append(z["binary"][0])
            stats[prefix]["binary"] = both[-1].tolist()
    stats[""]["binary"] = np.mean(both, axis=0).tolist()
    with out.open("x") as f:
        f.write((HERE/"comparison.html.in").read_text().replace("@DATA@", json.dumps(stats)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

"""Descriptive averages over all five negative-control seeds, retaining all rows."""
import json
from pathlib import Path
import sys

import numpy as np

from .views import MAIN, SEEDS
from .study import LARGE


def report(path):
    run = json.loads(path.read_bytes())
    source = run["cells"]
    data = {}
    for task in ("name", "mech"):
        def group(label, methods):
            cells = [source[f"{task}/{m}"] for m in methods]
            stats = {}
            for name in cells[0]["draws"]:
                draws = np.array([c["draws"][name] for c in cells])
                stats[name] = dict(mean=float(draws.mean()), by_draw=draws.mean(0).tolist(),
                                   by_code=draws.mean(1).tolist())
            data[task + "/" + label] = stats

        for target in LARGE:
            for arm in ("shuffle", "within", "noise"):
                group(target + "/" + arm, [f"{target}/{arm}{i}" for i in range(len(SEEDS))])
        for method in ("live", "fixed", "noise"):
            group("tokens/" + method, [f"tokens{i}/" + (f"noise{i}" if method == "noise" else method)
                                       for i in range(len(SEEDS))])
        for target in ("spec768", "capital512", "u1", "w1", "u2", "w2", "prefix768", MAIN):
            for arm in (["live", "fixed", "r64"] if task == "name" else ["live", "fixed"]):
                group(target + "/" + arm, [target + "/" + arm])
    return dict(tier=run["tier"], measurements=data)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=1, sort_keys=True, allow_nan=False))

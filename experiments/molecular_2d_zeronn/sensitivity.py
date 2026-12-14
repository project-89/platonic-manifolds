"""Post hoc conditional sensitivity of name retrieval to query-group weights."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from .study import TASKS, LARGE
from .views import SEEDS, MAIN
from experiments.molecular_2d_scaling.cohort import DRAWS, SEED


def deltas(path):
    info = json.loads((path / "cohort.json").read_bytes())
    _, g = np.unique(info["groups"], return_inverse=True)
    series = {}
    for f, d in TASKS:
        rec = json.loads(gzip.decompress((path/f"f{f}d{d}.json.gz").read_bytes()))["name"]

        def hits(method):
            s = rec["scores"][method]
            return np.clip((10 - np.array(s["ahead"])) / s["tied"], 0., 1.)

        def add(label, a, b):
            v = series.setdefault(label, np.full((DRAWS, len(g)), np.nan))
            v[d, rec["test"]] = a - b

        for target in LARGE:
            head = target + "/"
            y = hits(head+"live")
            for arm in ("shuffle", "within", "noise"):
                controls = [hits(head+arm+str(i)) for i in range(len(SEEDS))]
                add(head+arm, y, np.mean(controls, axis=0))
            for arm in ("fixed", "r64"):
                add(head+arm, y, hits(head+arm))
        big = hits(MAIN + "/live")
        add("1024_minus_768", big, hits("prefix768/live"))
        add("prefix_minus_1b_at_768", hits("prefix768/live"), hits("spec768/live"))
        add("1024_minus_random_tokens", big,
            np.mean([hits(f"tokens{i}/live") for i in range(len(SEEDS))], axis=0))
    data = np.stack(list(series.values()), axis=2)
    if not np.isfinite(data).all():
        raise ValueError("Missing paired retrieval outcome")
    group_totals = np.zeros((g.max()+1, len(series)))
    np.add.at(group_totals, g, data.mean(0))
    n = len(group_totals)
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=4000)
    delta = (counts @ group_totals) / (counts @ np.bincount(g))[:, None]
    band = np.percentile(delta, [2.5, 97.5], axis=0)
    return dict(tier="PRELIMINARY / EXPLORATORY", post_hoc=True,
                note="Conditional on all fits. No correction for multiple comparisons.",
                top10={k:dict(diff=data[:,:,i].mean(), band=band[:,i].tolist())
                       for i,k in enumerate(series)})


if __name__ == "__main__":
    print(json.dumps(deltas(Path(sys.argv[1])), sort_keys=True, indent=1, allow_nan=False))

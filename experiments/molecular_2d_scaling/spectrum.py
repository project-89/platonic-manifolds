"""Post hoc label-free width diagnostic on the locked M2D-01 training graphs."""

from hashlib import sha256
import json
import subprocess

import numpy as np

from .cohort import ALL_SIZES, DIMS, DRAWS, FOLDS, ROOT, prepare
from .sweep import TIER, graph

RESULTS = ROOT / "results/molecular_2d_scaling"


def reference(eigenvalues):
    """Participation in the positive part and width for 95% squared Frobenius mass."""
    values = np.maximum(eigenvalues[::-1], 0.)
    if not np.isfinite(values).all() or values[0] <= 0:
        raise ValueError("Expected a nonempty positive spectrum")
    mass = np.cumsum(values ** 2)
    return dict(relaxed_pr=float(values.sum() ** 2 / mass[-1]),
                d95=int(np.searchsorted(mass, .95 * mass[-1]) + 1),
                retained=[float(mass[min(d, len(mass)) - 1] / mass[-1]) for d in DIMS])


def summarize(rows):
    out = []
    for n in ALL_SIZES:
        block = [reference(np.asarray(row["eigenvalues"])) for row in rows if row["n"] == n]
        if len(block) != FOLDS * DRAWS:
            raise ValueError("Incomplete training graph set")
        out.append(dict(n=n, relaxed_pr=float(np.mean([x["relaxed_pr"] for x in block])),
                        d95=np.percentile([x["d95"] for x in block], [0, 50, 100]).tolist(),
                        retained=np.mean([x["retained"] for x in block], axis=0).tolist()))
    return out


def diagnostic():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise SystemExit("Use a clean checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    meta, (kernel, desc, _, _) = prepare()
    raw = RESULTS / "raw"
    cohort = json.loads((raw / "cohort.json").read_bytes())
    if any(cohort[key] != meta[key] for key in ("folds", "extra_ids")):
        raise ValueError("Changed row ordering")
    rows = []
    for f in range(FOLDS):
        for r in range(DRAWS):
            rec = json.loads((raw / f"fold{f}_draw{r}.json").read_bytes())
            for n in ALL_SIZES:
                train = np.array(rec["train"][:n])
                kt, _, _ = graph(kernel, desc, train, np.array([], dtype=int))
                rows.append(dict(fold=f, draw=r, n=n,
                                 eigenvalues=np.linalg.eigvalsh(kt).tolist()))
    return dict(tier=TIER, post_hoc=True, commit=commit, dims=DIMS,
                source=sha256((RESULTS / "receipts.sha256").read_bytes()).hexdigest(),
                rows=rows, summary=summarize(rows))


if __name__ == "__main__":
    print(json.dumps(diagnostic(), sort_keys=True, allow_nan=False, separators=(",", ":")))

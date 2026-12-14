"""Reconstruct pooled descriptive scores from the individual fold receipts."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from experiments.molecular_2d_scaling import cohort, sweep
from .language import digest, HERE
from .study import TASKS


def summarize(raw):
    meta = json.loads((raw / "cohort.json").read_bytes())
    lock = json.loads((raw / "lock.json").read_bytes())
    if (meta["pre_run_bundle_sha256"] != digest(raw / "lock.json")
            or lock["inputs"] != digest(HERE / "inputs.sha256")):
        raise ValueError("Input lock mismatch")
    y, g, folds, mech = (np.array(meta[k]) for k in ("labels", "groups", "folds", "mech_id"))
    if not np.array_equal(folds, cohort.grouped_folds(g)):
        raise ValueError("Bad fold grouping")
    count = len(meta["classes"])
    totals = defaultdict(lambda: np.zeros((cohort.DRAWS, 4 + count)))
    support = np.zeros((2, count))
    ranks, widths = defaultdict(list), defaultdict(list)
    n_rows = np.array([len(y), (mech >= 0).sum()])
    keys = None
    for f, d in TASKS:
        with gzip.open(raw / f"f{f}d{d}.json.gz") as handle:
            item = json.load(handle)
        tr, seed = cohort.training(f, d, folds, len(meta["extra_ids"]))
        te = np.flatnonzero(folds == f)
        if (item["fold"], item["draw"], item["seed"], item["train"], item["test"]) != (
                f, d, seed, tr.tolist(), te.tolist()) or set(g[te]) & set(g[tr[:768]]):
            raise ValueError("Split mismatch")
        a, b = sweep.pairs(y[te], g[te])
        ia, ib = mech[te[a]], mech[te[b]]
        labs = [y[te[a]], y[te[a[(ia >= 0) & (ib >= 0) & (ia != ib)]]]]
        if d == 0:
            for h, labels in enumerate(labs):
                support[h] += np.bincount(labels, minlength=count)
        if keys is None:
            keys = set(item["records"])
        if set(item["records"]) != keys:
            raise ValueError("Coverage differs across runs")
        for key, rec in item["records"].items():
            h = int(key.split("/")[-1].startswith("mech"))
            m = int((mech[te] >= 0).sum()) if h else len(te)
            cos = np.asarray(rec["cos"])
            swap = (np.frombuffer(rec["swaps"].encode("ascii"), np.uint8).astype(float) - 48) / 2
            if (cos.shape != (m,) or not np.isfinite(cos).all() or swap.shape != labs[h].shape
                    or np.any((swap < 0) | (swap > 1))):
                raise ValueError("Bad row or pair")
            row = totals[key][d]
            row[0] += cos.sum()
            row[1] += m
            if not h:
                above, tie = np.array(rec["ahead"]), np.array(rec["tied"])
                if (above.shape != (m,) or tie.shape != (m,) or np.any(tie < 1)
                        or np.any(above < 0) or np.any(above + tie > m)):
                    raise ValueError("Bad rank")
                for i, k in enumerate((1, 10)):
                    row[2+i] += np.clip((k - above) / tie, 0., 1.).sum()
            row[4:] += np.bincount(labs[h], weights=swap, minlength=count)
            ranks[key].append(rec["source_rank"])
            widths[key].append(rec["width"])
    cells = {}
    for key, values in sorted(totals.items()):
        h = int(key.split("/")[-1].startswith("mech"))
        if not np.all(values[:, 1] == n_rows[h]):
            raise ValueError("Missing rows")
        ok = support[h] > 0
        scores = dict(cosine=values[:, 0] / n_rows[h],
                      pair=(values[:, 4:][:, ok] / support[h, ok]).mean(1))
        if not h:
            scores.update(top1=values[:, 2] / n_rows[h], top10=values[:, 3] / n_rows[h])
        cells[key] = dict(**{k: v.mean() for k, v in scores.items()},
                          draws={k: v.tolist() for k, v in scores.items()},
                          min_rank=min(ranks[key]), width_range=[min(widths[key]), max(widths[key])])
    return dict(tier=sweep.TIER, lock=meta["pre_run_bundle_sha256"], rows=n_rows.tolist(),
                class_counts=support.astype(int).tolist(), cells=cells)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), sort_keys=True, indent=1, allow_nan=False))

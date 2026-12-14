"""Summaries from original ranks, swap decisions and held-out fold geometry."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from .study import TASKS, indices
from .views import HERE, sha
from experiments.molecular_2d_scaling import cohort, sweep


def reduce_trial(path):
    meta = json.loads((path/"cohort.json").read_bytes())
    lock = json.loads((path/"lock.json").read_bytes())
    if (meta["pre_run_bundle_sha256"] != sha(path/"lock.json")
            or lock["inputs"] != sha(HERE/"inputs.sha256")):
        raise ValueError("Wrong input lock")
    folds, y, g, codes = (np.asarray(meta[k]) for k in ("folds", "labels", "groups", "sets"))
    if not np.array_equal(folds, cohort.grouped_folds(g)):
        raise ValueError("Grouping changed")
    sizes = len(meta["classes"])
    counts = {k: np.zeros(sizes) for k in ("name", "mech")}
    sums, observed, converged = {}, {}, 0
    for f, d in TASKS:
        tr, seed = cohort.training(f, d, folds, cohort.EXTRA)
        tr = tr[:768]
        te = np.flatnonzero(folds == f)
        record = json.loads(gzip.decompress((path/f"f{f}d{d}.json.gz").read_bytes()))
        if (record["fold"], record["draw"], record["seed"]) != (f, d, seed) or set(g[te]) & set(g[tr]):
            raise ValueError("Split disagreement")
        converged += record["capital"]["converged"]
        for task in counts:
            obj = record[task]
            ii, (a, _) = indices(te, y, g, codes, task)
            refs = tr if task == "name" else tr[codes[tr] >= 0]
            test = te[ii]
            labs = y[test[a]]
            if obj["refs"] != refs.tolist() or obj["test"] != test.tolist():
                raise ValueError("Row order disagreement")
            if d == 0:
                counts[task] += np.bincount(labs, minlength=sizes)
            current = set(obj["scores"])
            if current != observed.setdefault(task, current):
                raise ValueError("Missing cell")
            for method, row in obj["scores"].items():
                key = task + "/" + method
                vals = sums.setdefault(key, np.zeros((cohort.DRAWS, 6 + sizes)))[d]
                swap = (np.frombuffer(row["swaps"].encode(), np.uint8).astype(float) - 48)/2
                if swap.shape != labs.shape or len(row["cos"]) != len(test) or np.any((swap < 0) | (swap > 1)):
                    raise ValueError("Trial length or assignment error")
                vals[0] += len(test)
                vals[1] += sum(row["cos"])
                vals[6:] += np.bincount(labs, weights=swap, minlength=sizes)
                if task == "name":
                    above = np.array(row["ahead"])
                    tied = np.array(row["tied"])
                    if (above.shape != test.shape or tied.shape != test.shape or np.any(above < 0)
                            or np.any(tied < 1) or np.any(above + tied > len(test))):
                        raise ValueError("Invalid ranks")
                    for j, k in enumerate((1, 10)):
                        vals[j+2] += np.clip((k - above) / tied, 0, 1).sum()
                if "cka" in row:
                    vals[4:6] += [row["cka"], row["same_class"]]
    cells = {}
    for key, vals in sorted(sums.items()):
        task, target, method = key.split("/")
        valid = counts[task] > 0
        scores = dict(pair=(vals[:, 6:][:, valid] / counts[task][valid]).mean(1),
                      cosine=vals[:, 1] / vals[:, 0])
        if task == "name":
            scores.update(top1=vals[:, 2] / vals[:, 0], top10=vals[:, 3] / vals[:, 0])
        if method == "live" or method.startswith("noise"):
            scores.update(cka=vals[:, 4] / cohort.FOLDS, same_class=vals[:, 5] / cohort.FOLDS)
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite summary")
        cells[key] = dict(**{k:v.mean() for k,v in scores.items()},
                          draws={k:v.tolist() for k,v in scores.items()})
    return dict(tier=sweep.TIER, pre_run_bundle_sha256=meta["pre_run_bundle_sha256"], rows=len(y),
                mechanisms=int((codes >= 0).sum()), groups=len(set(g)), converged=converged,
                pairs_per_class={k:v.astype(int).tolist() for k,v in counts.items()}, cells=cells)


if __name__ == "__main__":
    print(json.dumps(reduce_trial(Path(sys.argv[1])), sort_keys=True, indent=1, allow_nan=False))

"""Paired exploratory M2D-02 estimates from out-of-fold predictions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_scaling.analyze import sensitivity, weights
from .experiment import CONTROLS, STAGES, baseline, split
from .representations import BASE, D, METHODS, N, POOLS, source


def summarize(path):
    env = json.loads((path / "environment.json").read_bytes())
    if sha256((path / "lock.json").read_bytes()).hexdigest() != env["pre_run_bundle_sha256"]:
        raise ValueError("Lock mismatch")
    cohort = json.loads((BASE / "raw/cohort.json").read_bytes())
    labels = np.array(cohort["labels"])
    groups = np.array(cohort["groups"])
    w = weights(labels, np.ones(len(labels), bool))
    strict = weights(labels, np.array(cohort["strict"]))
    stages = STAGES + CONTROLS
    shape = (len(METHODS), len(POOLS), len(stages), source.DRAWS, len(labels))
    hits, tied, zeros, retention = (np.full(shape, np.nan) for _ in range(4))
    sparse_short = np.zeros(shape[:2] + shape[-2:], bool)
    fits = {k: [] for k in METHODS}
    mismatches = 0
    for f in range(source.FOLDS):
        for r in range(source.DRAWS):
            filename = f"fold{f}_draw{r}.json"
            rec = json.loads((path / filename).read_bytes())
            tr, te, seed = split(cohort, f, r)
            if (tr.tolist(), te.tolist(), seed) != (rec["train"], rec["test"], rec["seed"]):
                raise ValueError("Changed order")
            old = json.loads((BASE / "raw" / filename).read_bytes())["sizes"][str(N)]
            old_arms = {**old["base"], **old["fits"][str(D)]["arms"]}
            for i, method in enumerate(METHODS):
                m = rec["methods"][method]
                fits[method].append(m["diagnostics"])
                for j, count in enumerate(POOLS):
                    read = m["readouts"][str(count)]
                    sparse_short[i, j, r, te] = np.asarray(read["positive_edges"]) < 10
                    for k, stage in enumerate(stages):
                        row = read[stage]
                        pred = np.array(row["pred"])
                        if pred.shape != te.shape or not np.isfinite(pred).all():
                            raise ValueError("Missing prediction")
                        hits[i, j, k, r, te] = pred == labels[te]
                        tied[i, j, k, r, te] = row["tied"]
                        zeros[i, j, k, r, te] = row["zero_cut"]
                        retention[i, j, k, r, te] = np.array(row["retained"]) / 10
                    if method == "e7c":
                        pool = ("fixed_labels", "available")[j]
                        for new, prior in (("direct", "raw"), ("degree", "profile"),
                                           ("fixed", "fixed"), ("gain", "gain"),
                                           ("supercritical", "saturated"), ("live", "live")):
                            mismatches += int(np.count_nonzero(
                                np.array(read[new]["pred"]) != old_arms[prior][pool]))
    if not all(np.isfinite(x).all() for x in (hits, tied, zeros, retention)):
        raise ValueError("Incomplete receipt")
    summary, contrasts = {}, {}
    for i, method in enumerate(METHODS):
        diag = fits[method]
        info = dict(converged=sum(x["converged"] for x in diag),
                    pr=float(np.mean([x["pr"] for x in diag])),
                    median_gradient=float(np.median([x["gradient"] for x in diag])),
                    median_edge_motion=float(np.median([x["motion"] for x in diag])))
        for j, count in enumerate(POOLS):
            rows = dict(zip(stages, hits[i, j]))
            scores = {}
            for k, stage in enumerate(stages):
                draw = rows[stage] @ w
                scores[stage] = dict(macro=draw.mean(), draws=draw.tolist(),
                                     strict=(rows[stage] @ strict).mean(),
                                     tie_rate=tied[i, j, k].mean(), zero_cut_rate=zeros[i, j, k].mean(),
                                     neighbor_retention=retention[i, j, k].mean())
            info[str(count)] = dict(sparse_under_ten=sparse_short[i, j].mean(), scores=scores)
            for before, after in [*zip(STAGES, STAGES[1:]), ("direct", "live"),
                                  *((s, "live") for s in CONTROLS)]:
                contrasts[f"{method}/{count}/{after}-{before}"] = (
                    rows[after] - rows[before]).mean(0)
            if i:
                for stage in ("direct", "live"):
                    contrasts[f"{method}/{count}/{stage}-e7c"] = (
                        rows[stage] - hits[0, j, stages.index(stage)]).mean(0)
        summary[method] = info
    return dict(tier=baseline.TIER, fits=sum(map(len, fits.values())), methods=summary,
                parent_prediction_mismatches=mismatches, contrasts=sensitivity(groups, w, contrasts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(summarize(parser.parse_args().path), sort_keys=True, indent=2, allow_nan=False))

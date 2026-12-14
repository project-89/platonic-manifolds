"""Reconstruct all development endpoints from retained row predictions and swap signs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .cohort import (ALL_SIZES, DIMS, DRAWS, FOLDS, SEED, SIZES, TARGETS,
                     grouped_folds, training)
from .sweep import ARMS, TIER, pairs

POOLS = ("fixed_labels", "available")
LANG = (*ARMS[1:], "spelling")


def weights(labels, selected):
    """Fixed case weights. Each represented class contributes equal total mass."""
    counts = np.bincount(labels[selected], minlength=labels.max() + 1)
    w = selected / np.maximum(counts[labels], 1)
    return w / w.sum()


def sensitivity(groups, w, contrasts):
    """Paired structure-cluster resamples of already fitted predictions."""
    rng = np.random.default_rng(SEED)
    _, index = np.unique(groups, return_inverse=True)
    count = int(index.max() + 1)
    mult = rng.multinomial(count, np.full(count, 1 / count), size=4000)
    scale = mult @ np.bincount(index, weights=w)
    out = {}
    for key, delta in contrasts.items():
        by_group = np.bincount(index, weights=delta * w)
        spread = mult @ by_group / scale
        out[key] = dict(delta=float(w @ delta), interval=np.quantile(spread, [.025, .975]).tolist())
    return out


def contrasts(hits):
    """Marginal size and width contrasts on the main grid, plus the context extension."""
    if hits.shape[:2] == (2, 2):
        # No context extension in the numerical sensitivity run.
        main = hits
    else:
        main = hits[:-1]
    live = main[:, :, ARMS.index("live")]
    out = {}
    for j, pool in enumerate(POOLS):
        x = live[:, :, j]
        out[pool + "_size"] = (x[-1] - x[0]).mean(0)
        out[pool + "_width"] = (x[:, -1] - x[:, 0]).mean(0)
        if len(hits) > len(main):
            extra = hits[-1, :, ARMS.index("live"), j]
            out[pool + "_extension"] = (extra - x[-1]).mean(0)
        out[pool + "_interaction"] = (x[-1, -1] - x[0, -1]) - (x[-1, 0] - x[0, 0])
        for i, arm in enumerate(ARMS[:-1]):
            out[pool + "_vs_" + arm] = (x - main[:, :, i, j]).mean((0, 1))
    out["more_labels_at_768"] = (live[-1, :, 1] - live[-1, :, 0]).mean(0)
    return out


def disjoint_count(ids, groups, allowed):
    """Deterministic greedy lower bound. A group can supply only one molecule."""
    used = set()
    for i, j in ids:
        if allowed[i] and allowed[j] and groups[i] not in used and groups[j] not in used:
            used.update([groups[i], groups[j]])
    return len(used) // 2


def outcomes(s):
    digits = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
    if not np.isin(digits, [48, 49, 50]).all():
        raise ValueError("Invalid pair outcome")
    return (digits - 48) / 2


def analyze(path):
    meta = json.loads((path / "cohort.json").read_bytes())
    if meta["pre_run_bundle_sha256"] != sha256((path / "lock.json").read_bytes()).hexdigest():
        raise ValueError("Pre-run lock mismatch")
    y, groups, folds, strict = (np.array(meta[k]) for k in ("labels", "groups", "folds", "strict"))
    if not np.array_equal(folds, grouped_folds(groups)):
        raise ValueError("Group split mismatch")
    full = np.ones_like(strict)
    sizes, dims = ALL_SIZES, DIMS
    if meta.get("step_cap") == 1600:
        sizes, dims = (SIZES[0], SIZES[-1]), (DIMS[0], DIMS[-1])
    if meta["sizes"] != list(sizes) or meta["dims"] != list(dims):
        raise ValueError("Unexpected grid")
    grid = (len(sizes), len(dims))
    hits = np.full((*grid, len(ARMS), len(POOLS), DRAWS, len(y)), np.nan)
    wins = np.zeros((*grid, len(LANG), len(TARGETS), len(meta["classes"])))
    counts = np.zeros(len(meta["classes"]), dtype=int)
    rank = np.empty((*grid, FOLDS, DRAWS))
    diagnostics, ids, coverage = [], [], []
    by_cell = {(n, d): [] for n in sizes for d in dims}
    for f in range(FOLDS):
        te = np.flatnonzero(folds == f)
        a, b = pairs(y[te], groups[te])
        expected = list(zip(te[a].tolist(), te[b].tolist()))
        ids.extend(expected)
        labels = y[te[a]]
        counts += np.bincount(labels, minlength=len(counts))
        for r in range(DRAWS):
            rec = json.loads((path / f"fold{f}_draw{r}.json").read_bytes())
            order, seed = training(f, r, folds, len(meta["extra_ids"]))
            if (rec["train"] != order.tolist() or rec["test"] != te.tolist()
                    or rec["seed"] != seed or rec["pairs"] != [list(p) for p in expected]
                    or np.intersect1d(order, te).size):
                raise ValueError("Split, seed or pair mismatch")
            coverage.append(len(np.unique(y[order[:SIZES[0]]])))
            for i, n in enumerate(sizes):
                cell = rec["sizes"][str(n)]
                for j, d in enumerate(dims):
                    fit = cell["fits"][str(d)]
                    info = fit["diagnostics"]
                    rank[i, j, f, r] = info["pr"]
                    diagnostics.append(info)
                    by_cell[n, d].append(info)
                    arms = {**cell["base"], **fit["arms"], "spelling": rec["spelling"]}
                    for k, arm in enumerate(ARMS):
                        for l, pool in enumerate(POOLS):
                            pred = np.array(arms[arm][pool])
                            if pred.shape != te.shape or not np.isfinite(pred).all():
                                raise ValueError("Missing prediction")
                            hits[i, j, k, l, r, te] = pred == y[te]
                    for k, arm in enumerate(LANG):
                        for l, target in enumerate(TARGETS):
                            v = outcomes(arms[arm][target])
                            wins[i, j, k, l] += np.bincount(labels, weights=v, minlength=len(counts))
    if not np.isfinite(hits).all() or not np.isfinite(rank).all():
        raise ValueError("Incomplete grid")
    supported = counts > 0
    swaps = (wins[..., supported] / (DRAWS * counts[supported])).mean(-1)
    per_draw = hits @ weights(y, full)
    mean_hits = hits.mean(-2)
    metrics = {"macro": mean_hits @ weights(y, full), "strict": mean_hits @ weights(y, strict)}
    cells = []
    for i, n in enumerate(sizes):
        for j, d in enumerate(dims):
            runs = by_cell[n, d]
            cell = dict(n=n, d=d, pr=rank[i, j].mean(), arms={},
                        converged=sum(x["converged"] for x in runs),
                        stops=dict(Counter(x["stop"] for x in runs)),
                        final_gradient=np.percentile([x["relative_gradient"] for x in runs],
                                                    [0, 50, 100]).tolist())
            for k, arm in enumerate(ARMS):
                cell["arms"][arm] = {
                    key: dict(zip(POOLS, values[i, j, k].tolist())) for key, values in metrics.items()}
                cell["arms"][arm]["draws"] = dict(zip(POOLS, per_draw[i, j, k].tolist()))
            cell["assignment"] = {arm: dict(zip(TARGETS, swaps[i, j, k].tolist()))
                                  for k, arm in enumerate(LANG)}
            cells.append(cell)
    return dict(tier=TIER, molecules=len(y), groups=len(set(groups)), classes=len(counts),
                strict_molecules=int(strict.sum()), strict_groups=len(set(groups[strict])),
                strict_classes=len(set(y[strict])), covered_classes_128=coverage,
                pairs=len(ids), pair_classes=int(supported.sum()), pairs_per_class=counts.tolist(),
                strict_pairs=sum(int(strict[i] and strict[j]) for i, j in ids),
                strict_disjoint_greedy=disjoint_count(ids, groups, strict),
                fits=len(diagnostics), stops=dict(Counter(x["stop"] for x in diagnostics)),
                converged=sum(x["converged"] for x in diagnostics),
                edge_motion=np.percentile([x["motion"] for x in diagnostics], [0, 50, 100]).tolist(),
                final_gradient=np.percentile([x["relative_gradient"] for x in diagnostics],
                                            [0, 50, 100]).tolist(),
                contrasts=sensitivity(groups, weights(y, full), contrasts(mean_hits)), cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory), indent=2, sort_keys=True, allow_nan=False))

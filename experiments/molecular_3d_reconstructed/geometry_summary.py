"""Reconstruct M3D-02 development scores and paired bands from row receipts."""

import numpy as np

from .adapter import require

METHODS = {"live_2d", "live_graph", "live_space", "live_sham", "live_wk95_free",
           "live_frozen", "live_permuted", "fixed_2d", "fixed_graph", "fixed_space",
           "raw_2d", "spelling"}
TARGETS = ("qwen", "zeronn")
POOLS = {"fixed_labels": 128, "available": 768}
DRAWS = 3


def _contrasts(hits, weights, index, mult):
    """Resample intact structure groups conditional on all fitted predictions."""
    pairs = [("live_space", other) for other in sorted(hits) if other != "live_space"]
    pairs += [("live_graph", "live_2d"), ("fixed_space", "fixed_graph"), ("fixed_space", "fixed_2d")]
    scale = mult @ np.bincount(index, weights=weights)
    out = {}
    for a, b in pairs:
        changes = hits[a] - hits[b]
        delta = changes.mean(0)
        spread = (mult @ np.bincount(index, weights=weights * delta)) / scale
        entry = dict(delta=float(weights @ delta), interval=np.quantile(spread, [.025, .975]).tolist())
        if a == "live_space" and b in ("live_graph", "live_2d"):
            entry.update(draws=(changes @ weights).tolist(), wins=int((changes > 0).sum()),
                         losses=int((changes < 0).sum()), ties=int((changes == 0).sum()))
        out[a + "_minus_" + b] = entry
    return out


def _retrieval(cell, test, labels):
    require({"ahead", "tied", "cos", "swaps"} <= cell.keys(), "Missing retrieval predictions")
    ahead, tied, cos = (np.asarray(cell[k], dtype=float) for k in ("ahead", "tied", "cos"))
    require(all(a.shape == test.shape and np.isfinite(a).all() for a in (ahead, tied, cos))
            and np.all((ahead >= 0) & (tied >= 1) & (ahead + tied <= len(test))), "Invalid ranks or cosines")
    digits = np.frombuffer(cell["swaps"].encode("ascii"), dtype=np.uint8)
    require(digits.shape == labels.shape and np.all((digits >= 48) & (digits <= 50)), "Invalid swaps")
    # Ties share the remaining places, including when a tie straddles the cutoff.
    return (np.clip((1 - ahead) / tied, 0, 1), np.clip((10 - ahead) / tied, 0, 1),
            cos, (digits - 48) / 2)


def _diagnostics(records):
    info = [r["diagnostics"] for r in records]
    ranges = {}
    for key in ("pr", "motion", "relative_gradient", "steps"):
        values = np.array([d[key] for d in info], dtype=float)
        require(np.isfinite(values).all(), "Nonfinite fit diagnostic")
        ranges[key] = np.percentile(values, [0, 50, 100]).tolist()
    reasons = [d["stop"] for d in info]
    return dict(fits=len(info), converged=sum(d["converged"] for d in info),
                stops={s: reasons.count(s) for s in sorted(set(reasons))}, **ranges)


def summarize(meta, records):
    y, groups, folds, strict = (np.asarray(meta[k]) for k in ("labels", "groups", "folds", "strict"))
    require(all(v.shape == (1011,) for v in (y, groups, folds, strict))
            and set(folds) == set(range(5)) and strict.dtype.kind == "b" and strict.any(), "Bad cohort")
    grid = {(f, d) for f in range(5) for d in range(DRAWS)}
    require(len(records) == len(grid) and {(r["fold"], r["draw"]) for r in records} == grid,
            "Incomplete fold/draw grid")
    targets = {m: set(v) for m, v in records[0]["scores"].items()}
    methods = sorted(records[0]["classes"])
    require(METHODS <= set(targets) and all(set(TARGETS) <= v for v in targets.values())
            and set(targets) - {"spelling"} <= set(methods), "Missing method or target")
    counts = np.bincount(y)
    support = np.zeros(len(counts), dtype=int)
    # Index results by global molecule ID, preserving common rows across methods and draws.
    shape = (DRAWS, len(y))
    ranks = {(m, t): np.full((3, *shape), np.nan) for m, ts in targets.items() for t in sorted(ts)}
    swaps = {key: np.zeros(len(counts)) for key in ranks}
    correct = {p: {m: np.full(shape, np.nan) for m in methods} for p in POOLS}
    for r in records:
        f, d = r["fold"], r["draw"]
        te, pool = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        seed = 20261214 + 5 * d + f
        tr = np.random.default_rng(seed).permutation(pool)[:768]
        require(r["seed"] == seed and len(tr) == 768 and r["train"] == tr.tolist()
                and r["test"] == te.tolist() and not np.intersect1d(groups[te], groups[pool]).size,
                "Split mismatch or structure leakage")
        i, j = (te[x] for x in np.triu_indices(len(te), 1))
        keep = (y[i] == y[j]) & (groups[i] != groups[j])
        require(r["pairs"] == np.column_stack((i[keep], j[keep])).tolist(), "Pair mismatch")
        labels = y[i[keep]]
        if d == 0:
            support += np.bincount(labels, minlength=len(counts))
        require({m: set(v) for m, v in r["scores"].items()} == targets
                and sorted(r["classes"]) == methods, "Inconsistent method or target coverage")
        for key, (top1, top10, cosine) in ranks.items():
            m, t = key
            top1[d, te], top10[d, te], cosine[d, te], v = _retrieval(r["scores"][m][t], te, labels)
            swaps[key] += np.bincount(labels, weights=v, minlength=len(counts))
        for m, preds in r["classes"].items():
            require(set(preds) == set(POOLS), "Missing label pool")
            for p, size in POOLS.items():
                pred = np.asarray(preds[p])
                require(pred.shape == te.shape and np.isin(pred, y[tr[:size]]).all(), "Bad prediction")
                correct[p][m][d, te] = pred == y[te]

    valid = support > 0
    require(valid.any() and all(np.isfinite(x).all() for x in ranks.values())
            and all(np.isfinite(x).all() for hits in correct.values() for x in hits.values()), "Missing rows")
    scores = {m: {} for m in targets}
    for (m, t), (top1, top10, cos) in ranks.items():
        balanced = (swaps[m, t][valid] / (DRAWS * support[valid])).mean()
        scores[m][t] = dict(top1=float(top1.mean()), top10=float(top10.mean(0).mean()), cosine=float(cos.mean()),
                            swaps=float(balanced), top10_draws=top10.mean(1).tolist(),
                            strict_top10=float(top10[:, strict].mean()))
    macro = 1 / counts[y]
    macro /= macro.sum()
    classes = {m: {p: float(correct[p][m].mean(0) @ macro) for p in POOLS} for m in methods}
    group_ids, index = np.unique(groups, return_inverse=True)
    n = len(group_ids)
    mult = np.random.default_rng(20261215).multinomial(n, np.full(n, 1 / n), size=4000).astype(float)
    uniform = np.full(len(y), 1 / len(y))
    contrasts = {t: _contrasts({m: ranks[m, t][1] for m in targets}, uniform, index, mult) for t in TARGETS}
    contrasts.update({p: _contrasts(correct[p], macro, index, mult) for p in POOLS})
    passed = all(contrasts["qwen"]["live_space_minus_" + m]["interval"][0] > 0
                 for m in ("live_2d", "live_graph", "live_sham"))
    return dict(tier="PRELIMINARY / EXPLORATORY", molecules=len(y), groups=n, class_count=len(counts),
                strict_molecules=int(strict.sum()), pairs=int(support.sum()), pair_classes=int(valid.sum()),
                pairs_per_class=support.tolist(), diagnostics=_diagnostics(records),
                scores=scores, classes=classes, contrasts=contrasts,
                verdict="DEVELOPMENT GAIN" if passed else "NO CLEAR GAIN")

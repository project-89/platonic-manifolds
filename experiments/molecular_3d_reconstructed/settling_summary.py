"""M3D-06. Recompute settling diagnostics and original decisions from fixed rows."""

from collections import Counter

import numpy as np

from .adapter import require
from .readout import hard_weights
from .transition_summary import ARMS, LIVE, TARGETS, summarize as score


BUDGETS = (200, 400, 800, 1600, 3200, 6400)


def _distribution(values):
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and x.size and np.isfinite(x).all(), "Invalid settling diagnostic")
    median, p95 = np.quantile(x, [.5, .95], method="linear")
    return dict(count=x.size, mean=float(x.mean()), median=float(median), p95=float(p95),
                min=float(x.min()), max=float(x.max()))


def _neighbors(fold):
    live = fold["diagnostics"]["live"]
    z, q, w = (np.asarray(x, dtype=float) for x in
               (live["anchors"], live["queries"], fold["weights"]))
    require(z.ndim == q.ndim == 2 and len(z) > 10 and z.shape[1] == q.shape[1]
            and w.shape == (len(q), len(z)) and all(np.isfinite(x).all() for x in (z, q, w)),
            "Malformed live coordinates or vote rows")
    # Solver outputs are unit rows. Exclude self before assigning fractional cutoff ties.
    ref = z @ z.T
    np.fill_diagonal(ref, -2.)
    return hard_weights(ref), hard_weights(q @ z.T), w


def neighborhoods(old_folds, new_folds):
    """Pool all aligned rows, including each reference occurrence across folds."""
    ref, query, tv = [], [], []
    for old, new in zip(old_folds, new_folds, strict=True):
        a, b, u = _neighbors(old)
        x, y, v = _neighbors(new)
        require(u.shape == v.shape, "Unmatched neighborhood rows")
        ref.append(np.minimum(a, x).sum(axis=1))
        query.append(np.minimum(b, y).sum(axis=1))
        tv.append(.5 * np.abs(u - v).sum(axis=1))
    return dict(reference_retention=_distribution(np.concatenate(ref)),
                query_retention=_distribution(np.concatenate(query)),
                query_tv=_distribution(np.concatenate(tv)))


def _solver(folds, first):
    def group(rows):
        return dict(fits=len(rows), converged=sum(d["converged"] for d in rows),
                    stops=dict(Counter(d["stop"] for d in rows)),
                    steps=_distribution([d["steps"] for d in rows]),
                    gradient=_distribution([d["gradient"] for d in rows]))

    fits = [f["diagnostics"][arm] for f in folds for arm in ARMS]
    live = [f["diagnostics"]["live"] for f in folds]
    base = [f["diagnostics"]["live"]["capital"][-1] for f in first]
    capital = [d["capital"][-1] for d in live]
    return dict(all=group(fits), live=dict(
        **group(live), gradient_le_1e_6=sum(d["gradient"] <= 1e-6 for d in live),
        pr=_distribution([d["pr"] for d in live]), capital=_distribution(capital),
        relative_gain=_distribution([c / b - 1 for c, b in zip(capital, base, strict=True)])))


def _comparison(points, target):
    series = [points[str(n)]["scores"]["endpoints"][target] for n in BUDGETS]

    def changes(gate):
        verdicts = [s["gate"][gate] for s in series]
        changed = [n for n, a, b in zip(BUDGETS[1:], verdicts[:-1], verdicts[1:]) if a != b]
        return dict(initial=verdicts[0], final=verdicts[-1], changed_at=changed)

    losses = [s["methods"][LIVE]["loss"] for s in series]
    # As in M3D-05, a positive margin means lower loss with older memory.
    margins = [s["gate"]["margins"]["one/atlas"] for s in series]
    return dict(initial_loss=losses[0], final_loss=losses[-1], loss_change=losses[-1] - losses[0],
                initial_margin_vs_one=margins[0], final_margin_vs_one=margins[-1],
                history=changes("history"), atlas=changes("atlas"))


def summarize(parent, records):
    require(tuple(r["budget"] for r in records) == BUDGETS, "Unexpected checkpoint grid")
    bundle = records[0]["pre_run_bundle_sha256"]
    first, prev = records[0]["folds"], None
    points = {}
    for record in records:
        require(record["pre_run_bundle_sha256"] == bundle, "Mixed settling bundles")
        folds = record["folds"]
        # The original scorer checks the family splits, seeds and row dimensions.
        scores = score(dict(parent, folds=folds, pre_run_bundle_sha256=bundle))
        points[str(record["budget"])] = dict(
            solver=_solver(folds, first), scores=scores, from_200=neighborhoods(first, folds),
            from_previous=None if prev is None else neighborhoods(prev, folds))
        prev = folds

    final = points[str(BUDGETS[-1])]
    live = final["solver"]["live"]
    interval = final["from_previous"]
    stable = (interval["query_tv"]["p95"] <= .01 and interval["reference_retention"]["mean"] >= .99
              and interval["query_retention"]["mean"] >= .99)
    endpoint = dict(budget=BUDGETS[-1], live_converged=live["converged"] == live["fits"],
                    neighborhoods_stable=stable,
                    targets={key: _comparison(points, key) for key in TARGETS})
    return dict(tier=parent["tier"], pre_run_bundle_sha256=bundle,
                checkpoints=points, endpoint=endpoint)

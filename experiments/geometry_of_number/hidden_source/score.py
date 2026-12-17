"""Expose answers after planning. Score each history as one independent draw."""
import numpy as np

from ..living.study import require
from .world import NAMES


def predictions(worlds, labels, benchmark):
    truth = worlds["source"]
    result = {}
    for name, prediction in dict(labels, mixture=benchmark["direction"]).items():
        matrix = np.bincount(3*truth+prediction, minlength=9).reshape(3, 3)
        recall = np.diag(matrix)/matrix.sum(axis=1)
        result[name] = dict(matrix=matrix.tolist(), recall=recall.tolist(),
                            balanced=float(recall.mean()),
                            recognized=bool(recall.min() >= .6 and recall.mean() >= .75))
    return result


def measure(log, worlds, benchmark):
    p = worlds["posterior"]
    marginal = benchmark["marginal"]
    ranks = log["stop"][:, :-1]
    actual = log["actual"]
    source_cost = (ranks*p).sum(axis=1)
    hidden_cost = (ranks*marginal).sum(axis=1)
    for cost, mass in ((source_cost, p), (hidden_cost, marginal)):
        optimum = np.sort(mass, axis=1)[:, ::-1] @ np.arange(1, 16)
        require((cost >= optimum-1e-10).all(), "cost below optimum")
    require(np.max(abs(source_cost[worlds["source"] == 2]-8)) < 1e-10, "uniform cost")
    return dict(conditional=source_cost, hidden=hidden_cost, sampled=actual,
                discovery=np.take_along_axis(p, ranks.argsort(axis=1), axis=1).cumsum(axis=1),
                hits=(actual[:, None] <= np.arange(1, 16)),
                abstain=np.stack([(log["stop"] > b).sum(axis=1) for b in range(16)], axis=1))


def policy(record, source):
    def group(mask):
        selected = {k: v[mask] for k, v in record.items()}
        return dict(**{k: float(selected[k].mean()) for k in ("conditional", "hidden", "sampled")},
                    discovery=selected["discovery"].mean(axis=0).tolist(),
                    hits=selected["hits"].sum(axis=0).tolist(),
                    abstain=selected["abstain"].sum(axis=0).tolist())

    return dict(all=group(np.ones(len(source), bool)),
                **{name: group(source == i) for i, name in enumerate(NAMES)})


def verdict(cost, direction, name):
    def value(m, source="all", metric="conditional"):
        return cost[m][source][metric]
    accuracy = direction[name]["recognized"]
    search = (all(value(name) < value(m) for m in
                  ("near", "far", "frozen", "scrambled", "shuffled")) and
              all(value(name, s) < 8 for s in ("near", "far")) and
              all(value(name, metric="sampled") < value(m, metric="sampled") for m in ("near", "far")))
    order = (value(name) < value("transfer") and
             direction[name]["balanced"] > direction["shuffled"]["balanced"])
    added = (search and accuracy and order and
             all(value(name)+.05 <= value(m) for m in ("count", "count_log")) and
             all(value(name, s) <= value("count", s) for s in ("near", "far")))
    return dict(search=search, direction=accuracy, order=order, added=added)


def summarize(worlds, benchmark, plans, labels, records):
    source = worlds["source"]
    require((np.bincount(source) == len(source)//3).all(), "unbalanced sources")
    require(np.array_equal(plans["live"], plans["restored"]), "restoration")
    cost = {m: policy(r, source) for m, r in records.items()}
    expected = np.sort(benchmark["marginal"], axis=1)[:, ::-1] @ np.arange(1, 16)
    require(np.max(abs(records["mixture"]["hidden"]-expected)) < 1e-10, "mixture bound")
    best = np.sort(worlds["posterior"], axis=1)[:, ::-1] @ np.arange(1, 16)
    require(np.max(abs(records["privileged"]["conditional"]-best)) < 1e-10, "source bound")
    direction = predictions(worlds, labels, benchmark)
    passed = verdict(cost, direction, "live")
    fine = verdict(cost, direction, "fine")
    changed = int((plans["live"] != plans["fine"]).any(axis=1).sum())
    require(passed == fine, "verdict changes with refinement")
    return dict(histories=len(source), labels=NAMES, policies=cost, direction=direction,
                passed=passed, changed_orders=changed, all_resolved=True)

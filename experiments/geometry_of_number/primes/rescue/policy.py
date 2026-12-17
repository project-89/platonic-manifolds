"""Apply the old reader exactly once, then check its rounded integers on visible rows."""
import numpy as np

from ...living.study import require
from ...living.worlds import incidence
from ..measure import simulate
from ..robustness.measure import sample, signals
from .worlds import LEVELS, noise

POLICIES = ("guard", "round", "check", "rescue")


def violations(rounded, visible):
    """Count visible equations that fail, using exact Python integer addition."""
    return sum(any(x+y != z for x, y, z in zip(rounded[a], rounded[b], rounded[c]))
               for a, b, c in visible)


def issue(pred, visible):
    """Return one list of optional rows per policy. None is an abstention."""
    if pred["counts"] is None:
        return None, dict.fromkeys(POLICIES)
    guard = [None if min(row) < 0 else row for row in pred["counts"]]
    rounded = [[round(value) for value in row] for row in pred["coef"]]
    failures = violations(rounded, visible)
    return failures, dict(guard=guard, round=rounded, check=None if failures else rounded,
                          rescue=guard if failures else rounded)


def questions(traces, visible, draws):
    matrices, nullity = signals(dict(visible=visible, **traces))
    n = len(matrices["live"])
    readings = []
    pairs = [(-1, 0, np.zeros((2, n, n)))]
    pairs.extend((i, level, pair) for i, pair in enumerate(draws) for level in LEVELS[1:])
    for path, level, pair in pairs:
        item = sample(matrices, pair, level)
        item["path"] = path
        for pred in item["predictions"].values():
            pred["violations"] = issue(pred, visible)[0]
        readings.append(item)
    return dict(nullity=nullity, readings=readings)


def trial(case, data):
    B = incidence(len(data["key"]), data["visible"])
    draws = noise(case[-1], B.shape[1])
    traces = simulate(B)
    answers = questions(traces, data["visible"], draws)
    return dict(**data, noise=draws, **traces), answers


def score(pred, visible, key):
    """All rows issued in a wrong basis are wrong. Never align columns per row."""
    axes = pred["axes"]
    primitive = axes == np.flatnonzero(key.sum(axis=1) == 1).tolist()
    truth = key[:, key[axes].argmax(axis=1)].tolist() if primitive else None
    failed, reports = issue(pred, visible)
    require(failed == pred["violations"], "visible check")
    scores = {}
    for name, rows in reports.items():
        issued = sum(row is not None for row in rows) if rows is not None else 0
        hits = sum(row == t for row, t in zip(rows, truth)) if rows and primitive else 0
        full = issued == len(key)
        scores[name] = dict(correct=int(hits == len(key)), wrong=int(full and hits < len(key)),
                            abstain=int(not full), row_hits=hits, row_wrong=issued-hits,
                            row_abstain=len(key)-issued)
    return dict(axes=int(primitive), solved=int(failed is not None), policies=scores)

"""Experimenter side. The query planner sees the visible rows only."""
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from .reader import ABSENT, UNASKED, decide, plans, require


ROOT = Path(__file__).resolve().parents[4]
PRIMES = Path("results/geometry_of_number/primes")
PRIOR = "93b2d2a8c400aeab2e51e629ece41c152827b2a9"
ARCHIVE = {str(i): PRIMES / f"rescue/run/{i}.npz" for i in range(317300, 317308)}
FIXTURE = ("tree", 417999)
CASES = [(name, 418000 + 2*i + j)
         for i, name in enumerate([*ARCHIVE, "symmetric"]) for j in range(2)]


def base(name):
    if name in ARCHIVE:
        with np.load(ROOT / ARCHIVE[name]) as f:
            return f["key"].tolist(), f["visible"].tolist()
    key = [[(i >> j) & 1 for j in range(4)] for i in range(1, 16)]
    rows = [[a-1, b-1, a+b-1] for a, b in combinations(range(1, 16), 2) if not a & b]
    if name == "tree":
        # Development only. Keep the first decomposition of each nonsingleton.
        rows = [next(r for r in rows if r[2] == c) for c in sorted({r[2] for r in rows})]
    else:
        require(name == "symmetric", "unknown mask")
    return key, rows


def permute(case):
    name, seed = case
    key, rows = base(name)
    rng = np.random.default_rng(seed)
    labels = rng.permutation(15).tolist()  # old slot to anonymous slot
    binary = [None] * 15
    for old, new in enumerate(labels):
        binary[new] = key[old]
    visible = []
    for i in rng.permutation(len(rows)):
        a, b, c = rows[i]
        if rng.integers(2):
            a, b = b, a
        visible.append([labels[a], labels[b], labels[c]])
    return dict(source=name, seed=seed, labels=labels, visible=visible, binary=binary)


def fingerprint(visible):
    facts = sorted([min(a, b), max(a, b), c] for a, b, c in visible)
    return sha256(json.dumps(facts).encode()).hexdigest()


def keys(binary):
    yield "binary", None, binary
    for a, A, b, B in permutations(range(4)):
        if a < b:
            yield "packed", [a, A, b, B], [[r[a]+2*r[A], r[b]+2*r[B]] for r in binary]


def oracle(key, x):
    if x is None:
        return UNASKED
    doubled = [2*c for c in key[x]]
    return key.index(doubled) if doubled in key else ABSENT


def trial(case):
    panel = permute(case)
    actions, models = plans(panel["visible"])
    worlds = []
    for family, order, key in keys(panel["binary"]):
        # Enumerate mutually exclusive one-query branches. No answer carries over.
        branches = []
        for x in [None, *range(15)]:
            reply = oracle(key, x)
            branches.append(dict(ask=x, answer=reply, decision=decide(models, x, reply)))
        worlds.append(dict(family=family, order=order, key=key, branches=branches))
    return dict(**panel, actions=actions, worlds=worlds)

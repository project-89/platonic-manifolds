"""Generator and scorer keys. Only anonymous visible rows go to the instrument."""
from itertools import combinations
import numpy as np

from ..living.study import require
from ..role_blind.study import canonical

DIM = 8
SEEDS = tuple(range(98201, 98207))
CASES = ("ordinary1", "ordinary2", "ordinary3", "A", "B")


def strata(d):
    """Enumerate each line once in hidden coordinates, independently of reader packing."""
    out = {"ordinary": [], "A": [], "B": []}
    for x, y in combinations(range(1, 1 << d), 2):
        z = x ^ y
        if z <= y:
            continue
        if not x & y:
            out["ordinary"].append((x, y, z))
        else:
            joint = sorted([(x & y).bit_count(), (x & ~y).bit_count(),
                            (y & ~x).bit_count(), 1+d-(x | y).bit_count()])
            if joint == [1, 1, 3, 4]:
                out["A"].append((x, y, z))
            if joint == [2, 2, 2, 3]:
                out["B"].append((x, y, z))
    return {key: np.asarray(rows, dtype=np.int16).reshape(-1, 3) for key, rows in out.items()}


def make(seed):
    parts = strata(DIM)
    require([len(v) for v in parts.values()] == [3025, 1260, 1260], "design counts")
    generators = [np.random.default_rng(g) for g in np.random.SeedSequence(seed).spawn(4)]
    ids = generators[0].permutation((1 << DIM)-1)
    return dict(ids=ids, **{name: np.sort(ids[rng.permutation(rows)-1], axis=1)
                          for (name, rows), rng in zip(parts.items(), generators[1:])})


def split(key, case):
    if case not in CASES:
        raise ValueError(case)
    budget = 3 if case in ("A", "B") else int(case[-1])
    data = [key["ordinary"]]
    if case in ("A", "B"):
        data.append(key[case])
    visible = canonical(np.vstack([x[:len(x)*budget//4] for x in data]))
    test = canonical(np.vstack([x[len(x)*budget//4:] for x in data]))
    return visible, test

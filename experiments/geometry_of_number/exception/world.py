"""Private generator and answer key. No code from this module in the reader."""
from itertools import combinations

import numpy as np

from ..living.study import require
from ..unknown_rules.chain import inputs

LOCI = tuple(combinations(range(6), 4))


def draw(seed, arm, locus):
    rng = np.random.default_rng([seed, arm])
    table = inputs(6)
    offset = rng.integers(2)
    valid = table[:, locus].sum(axis=1) % 2 == offset
    hole = rng.choice(np.flatnonzero(valid))
    rest = valid.copy()
    rest[hole] = False
    addresses = []
    for t in range(17):
        pool = np.flatnonzero(rest)
        if arm and t:
            distance = np.count_nonzero(table[pool] != table[addresses[-1]], axis=1)
            w = np.power(4., 1-distance)
            a = rng.choice(pool, p=w/w.sum())
        else:
            a = rng.choice(pool)
        rest[a] = False
        addresses.append(a)
    require(len(set(addresses)) == 17 and hole not in addresses, "positive split")
    return dict(seed=seed, arm=arm, locus=locus, offset=offset, valid=valid,
                hole=hole, examples=table[addresses])


def histories(arm, n=480, start=108101):
    rows = [draw(start+i, arm, LOCI[i % len(LOCI)]) for i in range(n)]
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}

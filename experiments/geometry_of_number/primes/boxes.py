"""Experimenter only. Permute sites afresh and partition distinct operand pairs."""
from hashlib import sha256
from itertools import product

import numpy as np

from ..living.study import require


FAMILIES = ((2, 3), (3, 2), (4, 1))  # dimension, inclusive cap
MASKS = ("complete", "masked", "sparse")
CASES = [(d, cap, mask, 1612000 + 100*i + 10*j + k)
         for i, (d, cap) in enumerate(FAMILIES)
         for j, mask in enumerate(MASKS) for k in range(8)]
FIXTURE = (2, 2, "masked", 1611999)


def pairs(rows):
    return {sha256(np.sort(pair).astype("<i8").tobytes()).digest() for pair in rows[:, :2]}


def partition(d, cap, mask, seed):
    rng = np.random.default_rng([seed, 0])
    key = rng.permutation(np.array(list(product(range(cap + 1), repeat=d))[1:], dtype=np.int64))
    index = {tuple(v): i for i, v in enumerate(key)}
    a, b = np.triu_indices(len(key))
    sums = key[a] + key[b]
    legal = (sums <= cap).all(axis=1)
    c = [index[tuple(v)] for v in sums[legal]]
    rows = np.column_stack((a[legal], b[legal], c))
    m = len(rows)
    take = np.ones(m, dtype=bool)
    if mask == "masked":
        # Mask one unique decomposition of a symbol also used as a factor.
        # No selection on rank, panel answers, number values or recovered axes.
        unique = np.bincount(rows[:, 2])[rows[:, 2]] == 1
        eligible = unique & np.isin(rows[:, 2], rows[:, :2])
        withheld = rng.choice(np.flatnonzero(eligible))
        take[withheld] = False
        drop = m - 4*m//5 - 1
        take[rng.choice(np.flatnonzero(take), drop, replace=False)] = False
    elif mask == "sparse":
        take[rng.permutation(m)[3*len(key)//5:]] = False
    else:
        require(mask == "complete", "mask")
    # Boolean selection retains lexicographic order in the fresh anonymous slots.
    visible, hidden = rows[take], rows[~take]
    left, right = pairs(visible), pairs(hidden)
    require(not left & right and len(left | right) == m, "operand reuse")
    return dict(key=key, visible=visible, hidden=hidden,
                noise=np.random.default_rng([seed, 1]).standard_normal((2, 2, len(key), len(key))))


def check_plan():
    ids = [seed for _, _, _, seed in [FIXTURE, *CASES]]
    require(len(ids) == len(set(ids)) and FIXTURE[:2] not in FAMILIES, "fixture overlap")

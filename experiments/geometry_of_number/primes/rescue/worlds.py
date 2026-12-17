"""Fresh masks and a deliberate ambiguity. The simulator receives only visible B."""
from hashlib import sha256
from itertools import product

import numpy as np

from ...living.study import require
from ..boxes import CASES as OLD, FAMILIES, pairs, partition

FIXTURE = (2, 2, "masked", 316999)
CASES = [(d, c, kind, 317000+100*i+10*j+k)
         for i, (d, c) in enumerate(FAMILIES)
         for j, kind in enumerate(("masked", "sparse")) for k in range(8)]
CASES += [(4, 1, "twins", 317300+k) for k in range(8)]
LEVELS = (0, 60, 90, 200, 320)
PATHS = 2
DOMAIN = 16121603


def table(key):
    indices = {tuple(x): i for i, x in enumerate(key)}
    return np.array([(a, b, indices[t]) for a in range(len(key)) for b in range(a, len(key))
                     if (t := tuple(key[a]+key[b])) in indices], dtype=np.int64)


def twins(seed):
    """Complete binary and packed inventories, one common 21-edge observation."""
    rng = np.random.default_rng([seed, 0])
    key = rng.permutation(np.array(list(product(range(2), repeat=4))[1:]))
    rows = table(key)
    # Include one decomposition for every nonsingleton, then ten extra rows.
    keep = np.zeros(len(rows), dtype=bool)
    for c in np.unique(rows[:, 2]):
        keep[rng.choice(np.flatnonzero(rows[:, 2] == c))] = True
    keep[rng.choice(np.flatnonzero(~keep), 10, replace=False)] = True
    visible = rows[keep]
    packed = key[:, ::2] + 2*key[:, 1::2]
    all_packed = table(packed)
    seen = set(map(tuple, visible))
    other = np.array([r for r in all_packed if tuple(r) not in seen])
    require(seen <= set(map(tuple, all_packed)) and len(seen) == 21 and len(other) == 15,
            "common products")
    require(len(np.unique(visible)) == len(key), "inactive twin site")
    return dict(key=key, visible=visible, hidden=rows[~keep], packed=packed, other=other)


def world(case):
    if case[2] == "twins":
        data = twins(case[-1])
    else:
        data = partition(*case)
        del data["noise"]  # P1-style pair unused. Use a new seed domain throughout.
    for h in ("hidden", "other") if "other" in data else ("hidden",):
        left, right = data["visible"], data[h]
        require(len(pairs(left) | pairs(right)) == len(left)+len(right), "split overlap")
    return data


def fingerprint(key, visible):
    """Same coordinate-labelled mask hashes identically after site and row permutations."""
    rows = []
    for i, j, k in visible:
        a, b = sorted([tuple(key[i]), tuple(key[j])])
        rows.append(a+b+tuple(key[k]))
    return sha256(np.asarray(sorted(rows), dtype="<i8").tobytes()).hexdigest()


def archive_masks():
    require(len({c[-1] for c in [FIXTURE, *CASES, *OLD]}) == 1+len(CASES)+len(OLD),
            "seed reuse")
    require(FIXTURE[:2] not in FAMILIES, "development shape")
    seen = set()
    for case in OLD:
        data = partition(*case)
        seen.add(fingerprint(data["key"], data["visible"]))
    return seen


def register(data, seen):
    ids = []
    for name in ("key", "packed"):
        if name in data:
            tag = fingerprint(data[name], data["visible"])
            require(tag not in seen, "repeated mask")
            seen.add(tag)
            ids.append(tag)
    return ids


def noise(seed, n):
    return np.stack([np.random.default_rng([DOMAIN, seed, j]).standard_normal((2, n, n))
                     for j in range(PATHS)])

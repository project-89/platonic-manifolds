"""Private evaluation data. The blind reader sees only a matrix of paid bits."""
from itertools import combinations
import numpy as np
from ..compatibility import world as source
from ..discover.world import SPECIAL
from ..living.study import require
from .chain import inputs

SEEDS = tuple(range(106101, 106109))
LOCATIONS = tuple(combinations(range(6), 4))
SOURCES = ("tags", "nonempty", "free")


def ordinary(seed):
    data = source.make(seed)
    visible, _ = source.split(data, "ordinary2")
    return dict(ids=data["ids"], visible=visible)


def oracle(data, plan):
    words = np.argsort(data["ids"])+1
    seen = set(map(tuple, data["visible"]))
    menu = plan["menu"]
    require(len(set(menu.ravel())) == 18, "menu overlap")
    types = []
    for t in menu:
        a, b, c = map(int, words[t])
        require((a ^ b) == c and tuple(t) not in seen, "observed or invalid group")
        cells = sorted([(a & b).bit_count(), (a & ~b).bit_count(),
                        (b & ~a).bit_count(), 9-(a | b).bit_count()])
        types.append(int("".join(map(str, cells))))
    require(types == SPECIAL, "menu type")
    replies = inputs(6)
    even = replies[:, 2:].sum(axis=1) % 2 == 0
    truth = np.column_stack((even, even & replies.any(axis=1), np.ones(64, bool)))
    return dict(replies=replies, truth=truth)


def panel(seed, family, location, boundary=False):
    transform = np.random.default_rng([seed, 5])
    sampling = np.random.default_rng([seed, 6, family])
    order = np.empty(6, int)
    support = np.isin(np.arange(6), location)
    order[support] = transform.permutation([2, 3, 4, 5])
    order[~support] = transform.permutation([0, 1])
    flip = transform.integers(2, size=6, dtype=np.int8)
    rows = inputs(6)
    parity = rows[:, 2:].sum(axis=1) % 2
    valid = (parity == 0) if family != 2 else np.ones(64, bool)
    if family == 1:
        valid[0] = False
    # Transform every table into the same anonymous channel convention.
    encoded = rows[:, order] ^ flip
    train = sampling.permutation(np.flatnonzero(valid))[:17]
    if boundary:
        first = sampling.permutation(np.flatnonzero(valid & (rows[:, 0] == 0)))
        last = sampling.choice(np.flatnonzero(valid & (rows[:, 0] == 1)))
        train = np.r_[first, last]
    require(len(np.unique(train)) == 17 and valid[train].all(), "distinct valid examples")
    return dict(seed=seed, family=family, order=order, flip=flip, valid=valid,
                encoded=encoded, support=support, expected=int(flip[support].sum() % 2),
                train=train, examples=encoded[train], boundary=boundary)


def panels():
    rows = [panel(107101+i, f, locus) for i, locus in enumerate(LOCATIONS) for f in range(3)]
    rows.append(panel(107116, 0, LOCATIONS[0], True))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}

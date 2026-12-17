"""Independent generator and delayed audit. No observer uses the private keys."""
from itertools import combinations, product
import numpy as np
from ..compatibility import world as source
from ..living.study import require

SEEDS = tuple(range(105101, 105109))
SPECIAL = [1116, 1125, 1134, 1224, 1233, 2223]


def key(seed):
    base = source.make(seed)
    visible, _ = source.split(base, "ordinary2")
    ids = base["ids"]
    bins = [[] for _ in SPECIAL]
    for x, y in combinations(range(1, len(ids)+1), 2):
        z = x ^ y
        if z > y and x & y:
            cells = sorted([(x & y).bit_count(), (x & ~y).bit_count(),
                            (y & ~x).bit_count(), 9-(x | y).bit_count()])
            code = int("".join(map(str, cells)))
            bins[SPECIAL.index(code)].append(sorted(ids[[x-1, y-1, z-1]]))
    rng = np.random.default_rng([seed, 4])
    used = set()
    picks = []
    for group in bins:
        free = [t for t in group if not used.intersection(t)]
        triple = free[rng.integers(len(free))]
        picks.append(triple)
        used.update(triple)

    rows = []
    for goal in range(6):
        others = [i for i in range(6) if i != goal]
        for count in range(3):
            for indices in combinations(others, count):
                for bits in product(range(2), repeat=count):
                    rows.append((picks[goal], [picks[i] for i in indices]+[[-1]*3]*(2-count),
                                 list(bits)+[-1]*(2-count)))
    rng.shuffle(rows)
    goals, clues, labels = map(np.asarray, zip(*rows))
    return dict(ids=ids, visible=visible, goals=goals, clues=clues, labels=labels)


def catalogue():
    # Independent enumeration via the sole cycle constraint, with no tag search.
    raw = np.array(list(product(range(2), repeat=6)), dtype=np.int8)
    cycle = raw[raw[:, 2:].sum(axis=1) % 2 == 0]
    out = np.full((3, 64, 6), -1, np.int8)
    out[0, :32], out[1, :31], out[2] = cycle, cycle[1:], raw
    return out


def oracle(data, plan):
    words = np.argsort(data["ids"])+1
    def identify(t):
        a, b, c = map(int, words[t])
        require(a ^ b == c, "invalid group")
        sizes = sorted([(a & b).bit_count(), (a & ~b).bit_count(),
                        (b & ~a).bit_count(), 9-(a | b).bit_count()])
        return SPECIAL.index(int("".join(map(str, sizes))))

    truth = catalogue()
    require(np.array_equal(plan["laws"], truth), "hypothesis catalogue")
    visible = set(map(tuple, data["visible"]))
    membership = np.full((*plan["active"].shape, 6), -1, np.int8)
    goals = np.full(plan["active"].shape, -1, np.int8)
    good = np.zeros((*goals.shape[:2], 6), bool)
    for i, target in enumerate(data["goals"]):
        current = truth[:, :, 0] >= 0
        fixed = set(target)
        g = identify(target)
        require(g == plan["target"][i] and tuple(target) not in visible, "target")
        taken = {g}
        for triple, bit in zip(data["clues"][i], data["labels"][i]):
            if bit >= 0:
                kind = identify(triple)
                require(kind not in taken and not fixed.intersection(triple)
                        and tuple(triple) not in visible, "prior")
                current &= truth[:, :, kind] == bit
                taken.add(kind)
                fixed.update(triple)
        require(np.array_equal(current, plan["active"][i]), "false or missing explanation")
        goals[i][current] = truth[:, :, g][current]
        for q, group in enumerate(plan["menu"][i]):
            if q in taken:
                require((group == -1).all(), "reserved question")
                continue
            require((group >= 0).all() and identify(group) == q and not fixed.intersection(group)
                    and tuple(group) not in visible, "leaked question")
            membership[i, :, :, q][current] = truth[:, :, q][current]
            for f, possible in enumerate(current):
                table = truth[f, possible]
                # Does any pair with a different target give the same answer?
                a, b = table[table[:, g] == 1, q], table[table[:, g] == 0, q]
                good[i, f, q] = bool(len(a) and len(b) and not np.isin(a, b).any())
    return dict(replies=membership, goals=goals, separators=good)

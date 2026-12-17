"""Two square lookups. All hypotheses and action distributions use visible rows only."""
from collections import defaultdict
from itertools import permutations

from ..square.reader import ABSENT, plans, require, simple, supports


GOALS = ("inventory", "units", "family")


def candidates(rows):
    """Rebuild all counts. Pairing uses visible singleton labels, never a hidden key."""
    words = supports(rows)
    _, models = plans(rows)
    pool = []
    for family, units, sq in models:
        axes = sorted(units)
        key = [[int(a in words[x]) + 2*int(sq.get(a) in words[x]) for a in axes]
               for x in range(len(words))]
        pool.append(dict(family=family, units=axes, key=key,
                         replies=[sq.get(x, ABSENT) for x in range(len(words))]))
    return pool


def partition(pool, ids, x):
    buckets = defaultdict(list)
    for i in ids:
        buckets[pool[i]["replies"][x]].append(i)
    return buckets


def decision(pool, ids):
    """One inventory index refers to all rows of the corresponding candidate key."""
    require(ids, "answer incompatible with the promise")
    out = {"inventory": ids[0] if len(ids) == 1 else None}
    for goal in ("units", "family"):
        value = pool[ids[0]][goal]
        out[goal] = value if all(pool[i][goal] == value for i in ids) else None
    return out


def value(pool, ids, y):
    """Integer mass out of 24, including binary weight 12. No posterior renormalization."""
    scores = [0] * len(GOALS)
    for leaf in partition(pool, ids, y).values():
        weight = sum(12 if pool[i]["family"] == "binary" else 1 for i in leaf)
        d = decision(pool, leaf)
        for k, goal in enumerate(GOALS):
            scores[k] += weight * int(d[goal] is not None)
    return scores


def best(mapping, k):
    top = max(score[k] for score in mapping.values())
    return top, [a for a, score in mapping.items() if score[k] == top]


def policy_name(kind, goal):
    return kind if goal == "inventory" else kind+"_"+goal


def optimize(rows):
    pool = candidates(rows)
    roots = simple(rows)
    sites = list(range(len(pool[0]["key"])))
    fixed, adaptive, nodes = {}, {}, []
    for x in sites:
        parts = partition(pool, range(len(pool)), x)
        choices = [y for y in sites if y != x]
        branches = []
        for a, members in parts.items():
            by_y = {y: value(pool, members, y) for y in choices}
            branches.append(by_y)
            nodes.append(dict(x=x, answer=a, members=members,
                              scores=[[y, *score] for y, score in by_y.items()]))
        # Fixed must share y across replies. Adaptive can maximize inside each branch.
        for y in choices:
            fixed[x, y] = [sum(b[y][k] for b in branches) for k in range(len(GOALS))]
        adaptive[x] = [sum(best(b, k)[0] for b in branches) for k in range(len(GOALS))]

    policies, optimum = {}, {}
    for k, goal in enumerate(GOALS):
        fv, pairs = best(fixed, k)
        av, first = best(adaptive, k)
        follow = []
        ways = {x: 1 for x in first}
        for node in nodes:
            x = node["x"]
            if x in first:
                _, tied = best({y: scores for y, *scores in node["scores"]}, k)
                ways[x] *= len(tied)
                follow.append([x, node["answer"], tied])
        policies[policy_name("fixed", goal)] = dict(pairs=[list(p) for p in pairs])
        policies[policy_name("adaptive", goal)] = dict(first=first, follow=follow)
        optimum[goal] = dict(fixed=fv, adaptive=av, ordered_pairs=len(pairs),
                             trees=sum(ways.values()))

    policies["random"] = dict(pairs=[list(p) for p in permutations(sites, 2)])
    policies["two_roots"] = dict(pairs=[list(p) for p in permutations(roots, 2)])
    policies["skip"] = dict(first=roots, follow=[
        [x, a, [y for y in roots if y != x and y != a]]
        for x in roots for a in [ABSENT, *(z for z in roots if z != x)]])
    return dict(pool=pool, nodes=nodes, policies=policies, optimum=optimum,
                fixed=[[x, y, *v] for (x, y), v in fixed.items()],
                adaptive=[[x, *v] for x, v in adaptive.items()])


def read(pool, x, a, y, b):
    kept = [i for i, c in enumerate(pool) if c["replies"][x] == a and c["replies"][y] == b]
    return dict(kept=kept, **decision(pool, kept))

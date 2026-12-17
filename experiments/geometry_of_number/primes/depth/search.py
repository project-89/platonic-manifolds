"""Exact partitions of a small version space. A bit denotes one candidate key."""
from functools import cache


def split(replies):
    blocks = {}
    for i, r in enumerate(replies):
        blocks[r] = blocks.get(r, 0) | (1 << i)
    return tuple(sorted(blocks.values()))


def refine(partition, action):
    return tuple(sorted(a & b for a in partition for b in action if a & b))


def search(columns, budget):
    """Compute both objectives independently. Retain all distinct fixed partitions."""
    full = (1 << len(next(iter(columns.values())))) - 1
    actions = {}
    for index, replies in columns.items():
        actions.setdefault(split(replies), index)  # identical partitions are equivalent

    fixed = {(full,): []}
    layers = []
    for depth in range(budget+1):
        if depth:
            expanded = fixed.copy()  # at most this many, including stopping
            for partition, path in fixed.items():
                for action, q in actions.items():
                    expanded.setdefault(refine(partition, action), path + [q])
            fixed = expanded
        layers.append([[list(p), fixed[p]] for p in sorted(fixed)])

    table = {}

    @cache
    def solve(state, left):
        value = (state.bit_count(), int(state.bit_count() == 1))
        if left and state.bit_count() > 1:
            worst, singles = value
            for action in actions:
                children = [solve(state & b, left-1) for b in action if state & b]
                worst = min(worst, max(v[0] for v in children))
                singles = max(singles, sum(v[1] for v in children))
            value = worst, singles
        table[state, left] = value
        return value

    for depth in range(budget+1):
        solve(full, depth)
    return dict(fixed=layers, adaptive=[[s, k, *v] for (s, k), v in sorted(table.items())],
                distinct_actions=len(actions))


def metrics(result, n):
    full = (1 << n) - 1
    adaptive = {k: [worst, singles] for s, k, worst, singles in result["adaptive"] if s == full}
    rows = []
    for k, layer in enumerate(result["fixed"]):
        partitions = [p for p, _ in layer]
        worst = min(max(b.bit_count() for b in p) for p in partitions)
        singles = max(sum(b.bit_count() == 1 for b in p) for p in partitions)
        # A single adaptive path can always be asked in advance on that path.
        unresolved = sorted({b for p in partitions for b in p if b.bit_count() > 1})
        rows.append(dict(fixed=[worst, singles], adaptive=adaptive[k],
                         partitions=len(layer), unresolved=unresolved))
    return rows

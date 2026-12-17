"""Visible product equations in, exact action distributions and certificates out."""
from collections import Counter
from itertools import permutations


ABSENT = "ABSENT"
UNASKED = "UNASKED"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def simple(rows):
    """Uniform on symbols with no visible decomposition. No model enumeration."""
    return sorted({x for a, b, _ in rows for x in (a, b)} - {c for _, _, c in rows})


def supports(rows):
    """In the promised masks every nonsingleton has a visible decomposition."""
    sites = {x for triple in rows for x in triple}
    roots = sites - {c for _, _, c in rows}
    require(len(roots) == 4 and len(sites) == 15, "outside twin design")
    words = {x: frozenset([x]) for x in roots}
    while len(words) < len(sites):
        before = len(words)
        for a, b, c in rows:
            if a in words and b in words:
                words[c] = words[a] | words[b]
        require(len(words) > before, "undecomposed site")
    require(len(set(words.values())) == 15, "incomplete supports")
    for a, b, c in rows:
        require(words[a].isdisjoint(words[b]) and words[a] | words[b] == words[c],
                "not a disjoint product")
    return words


def plans(rows):
    """Lists encode uniform lotteries, with multiplicity for operand occurrences."""
    words = supports(rows)
    site = {w: x for x, w in words.items()}
    roots = sorted(x for x in words if len(words[x]) == 1)
    # Each model stores its units and the complete map of available squares.
    models = [("binary", frozenset(roots), {})]
    for a, A, b, B in permutations(roots):
        if a < b:  # remove only the duplicate coordinate swap
            units = frozenset((a, b))
            squares = {a: A, b: B, site[units]: site[frozenset((A, B))]}
            models.append(("packed", units, squares))
    hits = {x: sum(x in sq for _, _, sq in models) for x in words}
    best = max(hits.values())
    freq = Counter(x for a, b, _ in rows for x in (a, b))
    most = max(freq.values())
    actions = dict(frequent=sorted(x for x in freq if freq[x] == most),
                   target=sorted(x for x in words if hits[x] == best),
                   nonoutput=simple(rows), uniform=sorted(words),
                   operand=sorted(x for a, b, _ in rows for x in (a, b)),
                   pair=sorted(x for x in words if len(words[x]) == 2),
                   none=[None])
    return actions, models


def decide(models, query, answer):
    """Filter only on this one observation. An unasked square supplies no evidence."""
    kept = [(family, units) for family, units, sq in models
            if query is None or sq.get(query, ABSENT) == answer]
    require(kept, "outside both families")
    names = {family for family, _ in kept}
    sets = {units for _, units in kept}
    return dict(family=next(iter(names)) if len(names) == 1 else None,
                units=sorted(next(iter(sets))) if len(sets) == 1 else None,
                certain=sorted(frozenset.intersection(*sets)),
                binary="binary" in names, packings=sum(k == "packed" for k, _ in kept),
                possible_sets=len(sets))

"""Archive mutually exclusive two-query transcripts and rescore exact lotteries."""
from collections import Counter
from fractions import Fraction
from itertools import permutations

from ..square.panels import ARCHIVE, keys, oracle, permute
from ..square.reader import require
from .search import GOALS, optimize, policy_name, read


FIXTURE = ("tree", 517999)
CASES = [(name, 518000 + 2*i + j)
         for i, name in enumerate([*ARCHIVE, "symmetric"]) for j in range(2)]
PRIOR = "667e1b38004cbd01bab18f7236ec365dd34655b9"


def trial(case):
    panel = permute(case)
    search = optimize(panel["visible"])
    worlds = []
    for family, order, key in keys(panel["binary"]):
        branches = []
        for x, y in permutations(range(len(key)), 2):
            a, b = oracle(key, x), oracle(key, y)
            d = read(search["pool"], x, a, y, b)
            branches.append(dict(x=x, a=a, y=y, b=b, decision=d))
        worlds.append(dict(family=family, order=order, key=key, branches=branches))
    return dict(**panel, search=search, worlds=worlds)


def canonical(key):
    return tuple(sorted(zip(*key)))


def tickets(policy, ask):
    """Yield (first, second, inverse probability). Only adaptive choices see a reply."""
    if "pairs" in policy:
        for x, y in policy["pairs"]:
            yield x, y, len(policy["pairs"])
    else:
        menu = {(x, a): ys for x, a, ys in policy["follow"]}
        for x in policy["first"]:
            ys = menu[x, ask(x)]
            for y in ys:
                yield x, y, len(policy["first"]) * len(ys)


def rates(policy, replies, scores):
    out = Counter()
    mass = Fraction()
    for x, y, denominator in tickets(policy, replies.__getitem__):
        require(x != y, "repeated query")
        weight = Fraction(1, denominator)
        mass += weight
        for event in scores[x, y]:
            out[event] += weight
    require(mass == 1, "query lottery")
    return out


def rescore(case, raw):
    panel = permute(case)
    require(all(raw[k] == v for k, v in panel.items()), "relabeling")
    search = raw["search"]
    require(search == optimize(raw["visible"]), "visible strategy")
    pool = search["pool"]
    inventory = [canonical(c["key"]) for c in pool]
    require(len(set(inventory)) == 13, "duplicate models")
    for c in pool:
        key = c["key"]
        for a, b, z in raw["visible"]:
            require(a != b and [i+j for i, j in zip(key[a], key[b])] == key[z],
                    "visible product")
    tables = []
    for w, (family, order, key) in zip(raw["worlds"], keys(raw["binary"]), strict=True):
        require((w["family"], w["order"], w["key"]) == (family, order, key), "truth")
        actual = dict(inventory=canonical(key), family=family,
                      units=[x for x, v in enumerate(key) if sum(v) == 1])
        replies, scores = {}, {}
        for t, (x, y) in zip(w["branches"], permutations(range(len(key)), 2), strict=True):
            a, b = oracle(key, x), oracle(key, y)
            require((t["x"], t["a"], t["y"], t["b"]) == (x, a, y, b), "transcript")
            replies[x] = a
            d = t["decision"]
            require(d == read(pool, x, a, y, b), "readout")
            events = []
            for g in GOALS:
                v = d[g]
                if g == "inventory" and v is not None:
                    v = inventory[v]
                mark = "abstain" if v is None else "correct" if v == actual[g] else "wrong"
                events.append(g+"_"+mark)
            scores[x, y] = events
        tables.append({p: rates(policy, replies, scores) for p, policy in search["policies"].items()})
    return tables


def invariant(raw):
    """Semantic signatures in the source labels, independent of model and query order."""
    inv = {x: i for i, x in enumerate(raw["labels"])}
    back = lambda x: inv.get(x, x)
    rename = lambda key: canonical([key[j] for j in raw["labels"]])
    design = raw["search"]
    actions = {}
    for p, policy in design["policies"].items():
        if "pairs" in policy:
            actions[p] = {(back(x), back(y)) for x, y in policy["pairs"]}
        else:
            actions[p] = (set(map(back, policy["first"])),
                          {(back(x), back(a)): set(map(back, ys))
                           for x, a, ys in policy["follow"]})
    keys_by_id = [rename(c["key"]) for c in design["pool"]]
    answers = {}
    for w in raw["worlds"]:
        truth = rename(w["key"])
        for t in w["branches"]:
            d = t["decision"]
            units = None if d["units"] is None else sorted(map(back, d["units"]))
            full = None if d["inventory"] is None else keys_by_id[d["inventory"]]
            answers[truth, back(t["x"]), back(t["y"])] = (
                back(t["a"]), back(t["b"]), d["family"], units, full,
                frozenset(keys_by_id[i] for i in d["kept"]))
    return actions, answers


def summarize(panels):
    worlds = [w for tables, _ in panels for w in tables]
    binary = [tables[0] for tables, _ in panels]
    packed = [w for tables, _ in panels for w in tables[1:]]
    optimum = panels[0][1]
    require(all(o == optimum for _, o in panels), "unequal optima")
    policies = list(worlds[0])
    safe = all(not w[p][g+"_wrong"] for w in worlds for p in policies for g in GOALS)
    results = {}
    for p in policies:
        cells = {}
        for g in GOALS:
            def stats(group):
                v = [w[p][g+"_correct"] for w in group]
                return {k: str(sum((w[p][g+"_"+k] for w in group), Fraction())/len(group))
                        for k in ("correct", "wrong", "abstain")} | {"min": str(min(v)),
                                                                    "max": str(max(v))}
            a, b = stats(binary), stats(packed)
            balanced = (Fraction(a["correct"])+Fraction(b["correct"]))/2
            cells[g] = dict(binary=a, packed=b, balanced=str(balanced))
        results[p] = cells

    def exact(p, g):
        return Fraction(results[p][g]["balanced"])

    for g in GOALS:
        for kind in ("fixed", "adaptive"):
            require(24*exact(policy_name(kind, g), g) == optimum[g][kind], "optimum not achieved")
    gains = [w["adaptive"]["inventory_correct"]-w["fixed"]["inventory_correct"] for w in packed]
    binary_safe = all(w["adaptive"]["inventory_correct"] >= w["fixed"]["inventory_correct"]
                      for w in binary)
    benefit = (exact("adaptive", "inventory") > exact("fixed", "inventory")
               and min(gains) > 0 and binary_safe)
    checks = dict(inventory_gain=benefit,
                  family_gain=optimum["family"]["adaptive"] > optimum["family"]["fixed"],
                  units_gain=optimum["units"]["adaptive"] > optimum["units"]["fixed"],
                  beats_skip=exact("adaptive", "inventory") > exact("skip", "inventory"))
    decisions = {k: "PASS" if safe and ok else "HONEST NULL" for k, ok in checks.items()}
    return dict(views=len(panels), binary=len(binary), packed=len(packed), branches=len(worlds)*210,
                min_packed_gain=str(min(gains)), max_packed_gain=str(max(gains)),
                zero_wrong=safe, decisions=decisions, optimum=optimum, rates=results)


def report(panels):
    return dict(tier="PRELIMINARY / EXPLORATORY", all=summarize(panels),
                masked=summarize(panels[:-2]), symmetric=summarize(panels[-2:]))

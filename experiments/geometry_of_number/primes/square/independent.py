"""Read-only R-P4 rescore from the leaf root. No study code is imported."""
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np


BASE = Path("results/geometry_of_number/primes")
RUN = BASE / "square/run"
LOCK = "8f06aff352e7984ec847a22bc08226bf7d616065"
# Pinned at raw commit 0b13d25e9d819db00c212ef2c419ae9b3fd7e5b1.
MANIFEST = "356421b5446e2022dc4b6fbc22658bd408ab57bedc3a37f0b22fafb4f69971fe"
SITES = range(15)
SOURCES = [str(n) for n in range(317300, 317308)] + ["symmetric"]
CASES = [[SOURCES[i // 2], 418000 + i] for i in range(18)]
FIXTURE = ["tree", 417999]


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return sha256(data).hexdigest()


def provenance():
    manifest = (RUN / "receipts.sha256").read_bytes()
    check(digest(manifest) == MANIFEST, "raw manifest")
    for line in manifest.decode().splitlines():
        expected, name = line.split()
        check(digest((RUN / name).read_bytes()) == expected, name)
    header = json.loads((RUN / "lock.json").read_bytes())
    hashes = {path: digest(Path(path).read_bytes()) for path in header["files"]}
    bundle = dict(files=hashes, cases=CASES, fixture=FIXTURE,
                  prior="93b2d2a8c400aeab2e51e629ece41c152827b2a9")
    encoded = (json.dumps(bundle, indent=2, sort_keys=True) + "\n").encode()
    check(header["commit"] == LOCK and bundle.items() <= header.items(), "locked inputs")
    check(digest(encoded) == header["pre_run_bundle_sha256"], "bundle")


def sources():
    masks = {}
    for name in SOURCES[:-1]:
        with np.load(BASE / f"rescue/run/{name}.npz") as f:
            masks[name] = f["key"], f["visible"]
    bits = np.array([[int(b) for b in f"{x:04b}"[::-1]] for x in range(1, 16)])
    rows = np.array([(a, b, (a+1) | (b+1)) for a, b in combinations(SITES, 2)
                     if (a+1) & (b+1) == 0])
    rows[:, 2] -= 1
    masks["symmetric"] = bits, rows
    masks["tree"] = bits, rows[np.unique(rows[:, 2], return_index=True)[1]]
    return masks


def fingerprint(rows):
    return digest(json.dumps(sorted([min(a, b), max(a, b), c] for a, b, c in rows)).encode())


def views():
    masks = sources()
    seen = {fingerprint(rows.tolist()) for _, rows in masks.values()}
    for name, seed in [FIXTURE, *CASES]:
        raw = json.loads((RUN / f"{seed}.json").read_bytes())
        check([raw["source"], raw["seed"]] == [name, seed], "case")
        key, rows = masks[name]
        check(len(rows) == {"tree": 11, "symmetric": 25}.get(name, 21), "mask")
        rng = np.random.default_rng(seed)
        mapping = rng.permutation(15)
        shuffled = mapping[rows[rng.permutation(len(rows))]]
        swap = rng.integers(2, size=len(rows)).astype(bool)
        shuffled[swap, :2] = shuffled[swap, 1::-1]
        check(mapping.tolist() == raw["labels"] and shuffled.tolist() == raw["visible"], seed)
        check(np.array_equal(np.array(raw["binary"])[mapping], key), "inverse permutation")
        token = fingerprint(raw["visible"])
        check(token not in seen, "repeat labeled panel")
        seen.add(token)
        yield raw


@cache
def bases(width, side):
    """Try every four distinct starting vectors, without assuming a packing rule."""
    box = set(product(range(side), repeat=width)) - {(0,) * width}
    answers = []
    for roots in combinations(sorted(box), 4):
        # Their sum is the top corner since every subset occurs and digits are nonnegative.
        if any(sum(col) != side - 1 for col in zip(*roots)):
            continue
        sums = {(0,) * width}
        for v in roots:
            sums |= {tuple(map(sum, zip(u, v))) for u in sums}
        if box <= sums:
            answers.extend(permutations(roots))
    return answers


def canonical(key):
    return tuple(sorted(zip(*key)))  # forget the order of axes


def reconstruct(rows):
    """Only the visible equations enter the planner."""
    parts = {c: (a, b) for a, b, c in rows}
    roots = sorted(set(SITES) - parts.keys())
    check(len(roots) == 4, "starting sites")

    @cache
    def leaves(x):
        if x in roots:
            return (roots.index(x),)
        a, b = parts[x]
        return tuple(sorted(leaves(a) + leaves(b)))

    words = [leaves(x) for x in SITES]
    check(len(set(words)) == 15 and all(len(set(w)) == len(w) for w in words), "subsets")
    check(all(tuple(sorted(words[a] + words[b])) == words[c] for a, b, c in rows), "facts")
    models = {}
    for width, side, family in [(4, 2, "binary"), (2, 4, "packed")]:
        for vectors in bases(width, side):
            key = [tuple(sum(col) for col in zip(*(vectors[j] for j in w))) for w in words]
            units = frozenset(i for i, v in enumerate(key) if sum(v) == 1)
            lookup = {v: i for i, v in enumerate(key)}
            replies = {i: lookup.get(tuple(2*d for d in v), "ABSENT") for i, v in enumerate(key)}
            replies[None] = "UNASKED"
            models[canonical(key)] = family, units, replies
    check(Counter(m[0] for m in models.values()) == {"binary": 1, "packed": 12}, "boxes")
    hits = [sum(r[x] != "ABSENT" for _, _, r in models.values()) for x in SITES]
    check(hits == [{1: 6, 2: 2}.get(len(w), 0) for w in words], "family bound")
    freq = Counter(x for a, b, _ in rows for x in (a, b))
    draws = dict(target=[x for x in SITES if hits[x] == max(hits)], uniform=list(SITES),
                 operand=list(freq.elements()), nonoutput=roots, none=[None],
                 frequent=[x for x in SITES if freq[x] == max(freq.values())],
                 pair=[x for x in SITES if len(words[x]) == 2])
    return models, draws


def decision(models, ask, answer):
    possible = [(f, u) for f, u, responses in models.values() if responses[ask] == answer]
    names = {f for f, _ in possible}
    sets = {u for _, u in possible}
    check(len(possible) >= 2, "empty or uniquely resolved inventory")
    if isinstance(answer, int):
        check(len(possible) == 2 and names == {"packed"}, "hit")
    else:
        check(len(names) == 2, "absence cannot settle family")
    return dict(family=next(iter(names)) if len(names) == 1 else None,
                units=sorted(next(iter(sets))) if len(sets) == 1 else None,
                certain=sorted(frozenset.intersection(*sets)), binary="binary" in names,
                packings=sum(f == "packed" for f, _ in possible), possible_sets=len(sets))


def score(row, models, truth):
    family, units, replies = truth
    x, y = row["ask"], row["answer"]
    check(y == replies[x], "square reply")
    d = decision(models, x, y)
    check(d == row["decision"], "one-reply inference")
    hit = isinstance(y, int)
    claimed = set(d["certain"])
    fields = dict(queries=x is not None, returned=hit, absent=y == "ABSENT",
                  forced_wrong=x is not None and hit != (family == "packed"),
                  single_inventory=d["packings"] + d["binary"] == 1,
                  certain_correct=len(claimed & units), certain_wrong=len(claimed - units))
    for name, pred, actual in [("family", d["family"], family), ("set", d["units"], sorted(units))]:
        fields[name + "_correct"] = pred == actual
        fields[name + "_wrong"] = pred is not None and pred != actual
        fields[name + "_abstain"] = pred is None
    return fields


def rescore(raw):
    models, draws = reconstruct(raw["visible"])
    check({p: Counter(a) for p, a in draws.items()} ==
          {p: Counter(a) for p, a in raw["actions"].items()}, "lottery multiplicities")
    if raw["source"] != "tree":
        check(set(draws["frequent"]) <= set(draws["target"]), "frequency comparator")
    totals = {p: {"binary": [], "packed": []} for p in draws}
    set_counts = Counter()
    seen = set()
    for world in raw["worlds"]:
        key, order = world["key"], world["order"]
        label = canonical(key)
        check(label in models and label not in seen, "hidden inventory")
        seen.add(label)
        family = models[label][0]
        check(world["family"] == family, "family")
        if family == "packed":
            check(sorted(order) == list(range(4)) and order[0] < order[2], "packing order")
            packed = np.array(raw["binary"])[:, order].reshape(15, 2, 2) @ [1, 2]
            check(packed.tolist() == key, "hidden packing")
        else:
            check(order is None and key == raw["binary"], "hidden binary")
        rows = world["branches"]
        check(Counter(r["ask"] for r in rows) == Counter([None, *SITES]), "branch coverage")
        values = {r["ask"]: score(r, models, models[label]) for r in rows}
        set_counts.update(x for x in values if values[x]["set_correct"])
        for policy, tickets in draws.items():
            rates = {k: Fraction(sum(values[x][k] for x in tickets), len(tickets))
                     for k in values[None]}
            check(rates["returned"] + rates["absent"] == rates["queries"] ==
                  int(policy != "none"), "query cost")
            totals[policy][family].append(rates)
    check(seen == models.keys(), "omitted alternative")
    check(set_counts == Counter({x: 2 for x in draws["pair"]}), "generator-set bound")
    return totals


def verify(panels, reported):
    n = len(panels)
    check([reported[k] for k in ("views", "binary", "packed")] == [n, n, 12*n], "denominators")
    means = {}
    safe = True
    check(panels[0].keys() == reported["rates"].keys(), "policies")
    for policy in panels[0]:
        expected = {}
        for family in ("binary", "packed"):
            trials = [trial for view in panels for trial in view[policy][family]]
            check(len(trials) == reported[family], "family weight")
            avg = {k: sum(t[k] for t in trials)/len(trials) for k in trials[0]}
            avg["min_family_correct"] = min(t["family_correct"] for t in trials)
            safe &= not any(avg[k] for k in ("family_wrong", "set_wrong", "certain_wrong"))
            means[policy, family] = avg
            expected[family] = {k: str(v) for k, v in avg.items()}
        for k in ("family_correct", "family_wrong", "family_abstain", "set_correct"):
            expected["balanced_" + k] = str((means[policy, "binary"][k] +
                                             means[policy, "packed"][k])/2)
        check(expected == reported["rates"][policy], f"rates for {policy} across {n} views")
    check(safe == reported["zero_wrong"], "safety")
    coverage = {p: means[p, "packed"]["family_correct"] for p in panels[0]}
    target = coverage["target"]
    binary = means["target", "binary"]["family_correct"]
    passes = dict(
        target_vs_random=(target >= coverage["uniform"] + Fraction(1, 5)
                          and target > coverage["operand"]
                          and means["target", "packed"]["min_family_correct"] >= Fraction(1, 2)
                          and binary >= means["uniform", "binary"]["family_correct"]),
        better_than_simple=all(target > coverage[p] for p in ("frequent", "nonoutput")),
        both_families=binary > 0 and target > 0,
        target_recovers_set=means["target", "packed"]["set_correct"] > 0)
    check(reported["decisions"] == {k: "PASS" if safe and ok else "HONEST NULL"
                                    for k, ok in passes.items()}, "gates")


def main():
    provenance()
    results = [rescore(raw) for raw in views()]
    panels = results[1:]  # excluded development tree
    check(len(panels) == 18 and panels[::2] == panels[1::2], "relabeling invariance")
    report = json.loads((RUN / "report.json").read_bytes())
    verify(panels, report["all"])
    verify(panels[:16], report["archived"])
    verify(panels[16:], report["symmetric"])
    print("R-P4 independent rescore PASS", report["all"]["decisions"])


if __name__ == "__main__":
    main()

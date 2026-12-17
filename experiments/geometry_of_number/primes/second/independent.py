"""Read-only R-P5 audit from the leaf root. Enumerate entire decision trees."""
from fractions import Fraction
import gzip
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from ..square import independent as prior
from ..square.independent import SITES, canonical, check, digest, fingerprint


RUN = prior.BASE / "second/run"
LOCK = "0c166dc57b80831de0155eff80f460812eb30586"
PARENT = "667e1b38004cbd01bab18f7236ec365dd34655b9"
# SHA-256 of receipts.sha256 in 95a786af0680f8225c4bdbf9ebacea5de36e0062.
MANIFEST = "c1ca4932977a74d92a6efb589e7e70be7c511ea83ead0ba72f0a3652d8f16828"
CASES = [[name, seed + 100000] for name, seed in [prior.FIXTURE, *prior.CASES]]
PAIRS = list(permutations(SITES, 2))
GOALS = ("inventory", "units", "family")


def provenance():
    check(digest(Path(prior.__file__).read_bytes()) ==
          "bbc09a7519a2ac5d2ddb8b45997abbe095897f207803a1f49ed0bf6df0510b0a",
          "R-P4 independent reconstruction at parent")
    prior.provenance()
    manifest = (RUN / "receipts.sha256").read_bytes()
    check(digest(manifest) == MANIFEST, "raw commit manifest")
    for line in manifest.decode().splitlines():
        expected, name = line.split()
        check(digest((RUN / name).read_bytes()) == expected, name)
    header = json.loads((RUN / "lock.json").read_bytes())
    files = {name: digest(Path(name).read_bytes()) for name in header["files"]}
    bundle = dict(prior=PARENT, files=files, fixture=CASES[0], cases=CASES[1:])
    check(bundle.items() <= header.items() and header["commit"] == LOCK, "source lock")
    encoded = (json.dumps(bundle, sort_keys=True, indent=2) + "\n").encode()
    check(digest(encoded) == header["pre_run_bundle_sha256"], "bundle")


def views():
    masks = prior.sources()
    seen = {fingerprint(rows.tolist()) for _, rows in masks.values()}
    seeds = set()

    def fresh(seed, rows):
        token = fingerprint(rows)
        check(seed not in seeds and token not in seen, "overlap")
        seeds.add(seed)
        seen.add(token)

    for old in prior.views():
        fresh(old["seed"], old["visible"])
    for name, seed in [["tree", 417998], ["tree", 517998], *CASES]:
        key, rows = masks[name]
        rng = np.random.default_rng(seed)
        labels = rng.permutation(15)
        shuffled = labels[rows[rng.permutation(len(rows))]]
        swap = rng.integers(2, size=len(rows)).astype(bool)
        shuffled[swap, :2] = shuffled[swap, 1::-1]
        fresh(seed, shuffled.tolist())
        if seed < 517999:
            continue
        raw = json.loads(gzip.decompress((RUN / f"{seed}.json.gz").read_bytes()))
        check([raw["source"], raw["seed"]] == [name, seed], "case")
        check(raw["labels"] == labels.tolist() and raw["visible"] == shuffled.tolist(), seed)
        check(np.array_equal(np.array(raw["binary"])[labels], key), "source matrix")
        yield raw


def reconstruct(raw):
    # Enumerate all admissible starting vectors in both boxes from visible sums.
    models, draws = prior.reconstruct(raw["visible"])
    keys = []
    for m in raw["search"]["pool"]:
        key = canonical(m["key"])
        family, units, doubles = models[key]
        check(m["family"] == family and m["units"] == sorted(units), "pool targets")
        check(m["replies"] == [doubles[x] for x in SITES], "pool replies")
        keys.append(key)
    check(len(keys) == len(set(keys)) == len(models), "complete pool")
    worlds = {}
    for w in raw["worlds"]:
        order = w["order"]
        if order is None:
            truth = raw["binary"]
        else:
            check(sorted(order) == list(range(4)) and order[0] < order[2], "pairing")
            a, b, c, d = order
            truth = [[v[a] + 2*v[b], v[c] + 2*v[d]] for v in raw["binary"]]
        key = canonical(truth)
        check(w["key"] == truth and w["family"] == models[key][0], "truth")
        check(key not in worlds, "repeated key")
        worlds[key] = w["branches"]
    check(worlds.keys() == models.keys(), "complete hidden keys")
    return models, keys, worlds, draws["nonoutput"]


def transcripts(models, keys, worlds, labels):
    """Compute the two-reply collision set from scratch in every world."""
    indices = {k: i for i, k in enumerate(keys)}
    restored = {k: tuple(sorted(tuple(col[i] for i in labels) for col in k)) for k in keys}
    rename = dict(zip(labels, SITES)) | {"ABSENT": "ABSENT"}
    signature, outcomes = {}, {}
    for k, branches in worlds.items():
        family, units, replies = models[k]
        scores = {}
        for row in branches:
            x, y = row["x"], row["y"]
            a, b = replies[x], replies[y]
            check((row["a"], row["b"]) == (a, b), "two responses")
            kept = [j for j, (_, _, r) in models.items() if (r[x], r[y]) == (a, b)]
            target = k if len(kept) == 1 else None
            group = family if all(models[j][0] == family for j in kept) else None
            unit_set = units if all(models[j][1] == units for j in kept) else None
            expected = dict(kept=sorted(indices[j] for j in kept), inventory=indices.get(target),
                            units=None if unit_set is None else sorted(unit_set), family=group)
            check(row["decision"] == expected, "agreement and abstention")
            decision = row["decision"]
            claim = decision["inventory"]
            # The inventory comparison permutes whole columns once for all rows.
            predictions = (keys[claim] if claim is not None else None,
                           decision["units"], decision["family"])
            scores[x, y] = tuple(0 if pred is None else 1 if pred == actual else -1
                                 for pred, actual in zip(predictions, (k, sorted(units), family)))
            if family == "binary":
                check(group is unit_set is target is None and len(kept) >= 3, "two misses")
            signature[restored[k], rename[x], rename[y]] = (
                rename[a], rename[b], frozenset(restored[j] for j in kept),
                restored.get(target), None if unit_set is None else frozenset(map(rename.get, units)),
                group)
        check(len(branches) == len(PAIRS) and scores.keys() == set(PAIRS), "query budget")
        outcomes[k] = scores
    return outcomes, signature


def optimize(search, models, keys, outcomes, roots):
    """The diagonal of each tree grid uses a common follow-up for every reply."""
    nodes = {(n["x"], n["answer"]): n for n in search["nodes"]}
    first = {x: {r[x] for _, _, r in models.values()} for x in SITES}
    check(len(nodes) == len(search["nodes"]) == sum(map(len, first.values())), "nodes")
    fixed, adaptive, ties, counts = {}, {}, {}, {}
    for x, answers in first.items():
        ys = [y for y in SITES if y != x]
        slices = []
        for a in answers:
            members = [i for i, k in enumerate(keys) if models[k][2][x] == a]
            values = np.zeros((14, 3), dtype=int)
            for i in members:
                k = keys[i]
                mass = 12 if models[k][0] == "binary" else 1
                values += mass * (np.array([outcomes[k][x, y] for y in ys]) == 1)
            node = nodes[x, a]
            check(node["members"] == members and
                  node["scores"] == [[y, *v] for y, v in zip(ys, values.tolist())], "action values")
            slices.append(values)
        # Axes represent reachable answers only. Each cell is one deterministic tree.
        grid = np.zeros((14,)*len(answers) + (3,), dtype=int)
        for axis, values in enumerate(slices):
            shape = [1]*len(answers) + [3]
            shape[axis] = 14
            grid += values.reshape(shape)
        for i, y in enumerate(ys):
            fixed[x, y] = grid[(i,)*len(answers)].tolist()
        adaptive[x] = grid.reshape(-1, 3).max(axis=0).tolist()
        for g, best in enumerate(adaptive[x]):
            choices = np.nonzero(grid[..., g] == best)
            counts[x, g] = len(choices[0])
            for a, indices in zip(answers, choices):
                ties[x, a, g] = [ys[i] for i in np.unique(indices)]
    check(search["fixed"] == [[*xy, *v] for xy, v in fixed.items()], "fixed values")
    check(search["adaptive"] == [[x, *v] for x, v in adaptive.items()], "adaptive values")
    policies = dict(random=PAIRS, two_roots=list(permutations(roots, 2)),
                    skip={(x, a): [y for y in roots if y != x and y != a]
                          for x in roots for a in first[x]})
    optimum = {}
    for g, name in enumerate(GOALS):
        f = max(v[g] for v in fixed.values())
        h = max(v[g] for v in adaptive.values())
        check((f, h) == ((10, 10) if name == "family" else (6, 8)), "sharp bounds")
        pairs = [xy for xy, v in fixed.items() if v[g] == f]
        starts = [x for x, v in adaptive.items() if v[g] == h]
        suffix = "" if g == 0 else "_" + name
        policies["fixed" + suffix] = pairs
        policies["adaptive" + suffix] = {(x, a): ties[x, a, g] for x in starts for a in first[x]}
        optimum[name] = dict(fixed=f, adaptive=h, ordered_pairs=len(pairs),
                             trees=sum(counts[x, g] for x in starts))
    check(optimum == search["optimum"], "optimal tree counts")
    check(policies.keys() == search["policies"].keys(), "policy list")
    for p, plan in policies.items():
        saved = search["policies"][p]
        if isinstance(plan, list):
            check(saved["pairs"] == [list(xy) for xy in plan], p)
        else:
            check(saved["first"] == sorted({x for x, _ in plan}), p)
            recorded = {(x, a): ys for x, a, ys in saved["follow"]}
            check(recorded == plan and len(recorded) == len(saved["follow"]), p)
    return policies, optimum


def lottery(plan, replies):
    if isinstance(plan, list):
        return dict.fromkeys(plan, Fraction(1, len(plan)))
    starts = {x for x, _ in plan}
    draws = {}
    for x in starts:
        ys = plan[x, replies[x]]
        for y in ys:
            draws[x, y] = Fraction(1, len(starts)*len(ys))
    return draws


def rescore(raw):
    models, keys, worlds, roots = reconstruct(raw)
    labels = raw["labels"]
    outcomes, signature = transcripts(models, keys, worlds, labels)
    policies, optimum = optimize(raw["search"], models, keys, outcomes, roots)
    unlabel = dict(zip(labels, SITES))
    rows = []
    for k, (family, _, replies) in models.items():
        rates = {}
        restored = tuple(sorted(tuple(col[i] for i in labels) for col in k))
        for name, plan in policies.items():
            draws = lottery(plan, replies)
            check(sum(draws.values()) == 1 and draws.keys() <= outcomes[k].keys(), "lottery")
            signature[restored, name] = {(unlabel[x], unlabel[y]): p for (x, y), p in draws.items()}
            for g, goal in enumerate(GOALS):
                totals = dict.fromkeys((1, -1, 0), Fraction())
                for xy, p in draws.items():
                    totals[outcomes[k][xy][g]] += p
                rates[name, goal] = totals
        rows.append((family, rates))
    return (rows, optimum), signature


def summary(panels):
    rows = [row for trials, _ in panels for row in trials]
    optimum = panels[0][1]
    check(all(opt == optimum for _, opt in panels), "view optima")
    groups = {f: [r for t, r in rows if f == t] for f in ("binary", "packed")}
    n = len(panels)
    check(len(groups["binary"]) == n and len(groups["packed"]) == 12*n, "weights")
    rates, balanced = {}, {}
    safe = all(not totals[-1] for _, row in rows for totals in row.values())
    for p, goal in rows[0][1]:
        result, means = {}, []
        for family, trials in groups.items():
            values = [r[p, goal][1] for r in trials]
            correct, wrong, abstain = [sum(r[p, goal][i] for r in trials)/len(trials)
                                       for i in (1, -1, 0)]
            means.append(correct)
            result[family] = dict(correct=str(correct), abstain=str(abstain), wrong=str(wrong),
                                  min=str(min(values)), max=str(max(values)))
        balanced[p, goal] = sum(means)/2
        result["balanced"] = str(balanced[p, goal])
        rates.setdefault(p, {})[goal] = result
    diff = {f: [r["adaptive", "inventory"][1] - r["fixed", "inventory"][1] for r in trials]
            for f, trials in groups.items()}
    passes = dict(inventory_gain=(balanced["adaptive", "inventory"] > balanced["fixed", "inventory"]
                                  and min(diff["packed"]) > 0 and min(diff["binary"]) >= 0),
                  units_gain=balanced["adaptive_units", "units"] > balanced["fixed_units", "units"],
                  family_gain=balanced["adaptive_family", "family"] > balanced["fixed_family", "family"],
                  beats_skip=balanced["adaptive", "inventory"] > balanced["skip", "inventory"])
    decisions = {gate: "PASS" if safe and ok else "HONEST NULL" for gate, ok in passes.items()}
    return dict(views=n, binary=n, packed=12*n, branches=len(rows)*len(PAIRS),
                zero_wrong=safe, rates=rates, decisions=decisions, optimum=optimum,
                min_packed_gain=str(min(diff["packed"])), max_packed_gain=str(max(diff["packed"])))


def main():
    provenance()
    panels = []
    for raw in views():
        panel, signature = rescore(raw)
        if raw["source"] == "tree":
            continue
        if len(panels) % 2:
            check(signature == reference, "relabeling changed outputs or lottery")
        else:
            reference = signature
        panels.append(panel)
    check(len(panels) == 18, "views")
    report = json.loads((RUN / "report.json").read_bytes())
    for name, subset in [("all", panels), ("masked", panels[:16]), ("symmetric", panels[16:])]:
        check(summary(subset) == report[name], name)
    print("R-P5 independent rescore PASS", report["all"]["decisions"])


if __name__ == "__main__":
    main()

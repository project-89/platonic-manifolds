"""Read-only R-P6 check from the leaf root. Uses only the earlier independent auditor."""
import gzip
from itertools import combinations, combinations_with_replacement, permutations
import json
from pathlib import Path

import numpy as np

from ..square.independent import BASE, SITES, canonical, check, digest, fingerprint, reconstruct


RUN = BASE / "depth/run"
LOCK = "a6a105d55d9997f316820e93c3ef68a3a0d92d73"
# Manifest at d0f787532803c6f6907cecdd0f4e24f7d99bf93d.
MANIFEST = "0f5038735c8132bcf13f7724eb1c9f05e9073fdf3b121ad09d6f7399c0d66014"
PAIRS = list(combinations_with_replacement(SITES, 2))
SQUARES = [PAIRS.index((x, x)) for x in SITES]
ALL = (1 << 13) - 1
MODES = ("fixed", "adaptive")


def evidence():
    data = (RUN / "receipts.sha256").read_bytes()
    check(digest(data) == MANIFEST, "raw manifest")
    for row in data.decode().splitlines():
        value, name = row.split()
        check(digest((RUN / name).read_bytes()) == value, name)
    lock = json.loads((RUN / "lock.json").read_bytes())
    bundle = dict(budget=3, case=["317300", 618000], prior="aaddd73094400315038836d29285349706a4b5da",
                  files={f: digest(Path(f).read_bytes()) for f in lock["files"]})
    check(lock["commit"] == LOCK and bundle.items() <= lock.items(), "lock inputs")
    encoded = (json.dumps(bundle, sort_keys=True, indent=2) + "\n").encode()
    check(digest(encoded) == lock["pre_run_bundle_sha256"], "bundle")
    raw = json.loads(gzip.decompress((RUN / "worlds.json.gz").read_bytes()))
    check([raw["source"], raw["seed"]] == bundle["case"], "case")
    with np.load(BASE / "rescue/run/317300.npz") as source:
        rng = np.random.default_rng(618000)
        labels = rng.permutation(15)
        rows = labels[source["visible"][rng.permutation(21)]]
        swap = rng.integers(2, size=21).astype(bool)
        rows[swap, :2] = rows[swap, 1::-1]
        check(labels.tolist() == raw["labels"] and rows.tolist() == raw["visible"], "view")
        check(np.array_equal(np.array(raw["binary"])[labels], source["key"]), "source key")
        earlier = {fingerprint(source["visible"].tolist())}
    for i in range(2):
        earlier.add(fingerprint(json.loads((BASE / f"square/run/{418000+i}.json").read_bytes())["visible"]))
        with gzip.open(BASE / f"second/run/{518000+i}.json.gz") as f:
            earlier.add(fingerprint(json.load(f)["visible"]))
    check(fingerprint(raw["visible"]) not in earlier, "fresh labeling")
    return raw, json.loads((RUN / "report.json").read_bytes())


def grid(raw, report):
    models, draws = reconstruct(raw["visible"])  # exhaustive starting vectors in both boxes
    design = raw["design"]
    check(design["pairs"] == list(map(list, PAIRS)), "menu")
    keys = [canonical(c["key"]) for c in design["pool"]]
    check(len(keys) == 13 and set(keys) == models.keys(), "complete key set")
    answers = []
    for key, candidate in zip(keys, design["pool"]):
        family, units, replies = models[key]
        check((family, sorted(units), [replies[i] for i in SITES]) ==
              (candidate["family"], candidate["units"], candidate["replies"]), "candidate")
        lookup = {v: i for i, v in enumerate(zip(*key))}
        answers.append([lookup.get(tuple(axis[a]+axis[b] for axis in key), "ABSENT")
                        for a, b in PAIRS])
    check(list(map(list, zip(*answers))) == design["predictions"], "product grid")
    binary = raw["binary"]
    orders = [p for p in permutations(range(4)) if p[0] < p[2]]
    expected = [binary] + [[[v[a]+2*v[b], v[c]+2*v[d]] for v in binary]
                           for a, b, c, d in orders]
    mapping = [keys.index(canonical(k)) for k in expected]
    check(sorted(mapping) == list(range(13)) and mapping == report["world_to_candidate"], "bijection")
    check([w["order"] for w in raw["worlds"]] == [None, *map(list, orders)], "truth orders")
    for i, world in enumerate(raw["worlds"]):
        check(world["key"] == expected[i] and world["answers"] == answers[mapping[i]]
              and world["family"] == models[keys[mapping[i]]][0], "truth")

    # Canonical binary columns give the visible supports independent of hidden labels.
    supports = [frozenset(j for j, bit in enumerate(v) if bit) for v in zip(*keys[mapping[0]])]
    reductions = []
    for q, (a, b) in enumerate(PAIRS):
        common, rest = supports[a] & supports[b], supports[a] ^ supports[b]
        sq = SQUARES[supports.index(common)] if common else None
        reductions.append(sq)
        for row in answers:
            reply = row[sq] if common else None
            carry = supports[reply] if isinstance(reply, int) else set()
            result = "ABSENT" if reply == "ABSENT" or carry & rest else supports.index(carry | rest)
            check(result == row[q], "square simulation")
    check(reductions == report["product_to_square"], "reduction list")
    return answers, mapping, draws["nonoutput"]


def optimum(values):
    return [min(x for x, _ in values), max(y for _, y in values)]


def search(answers, binary, menu, saved):
    # Each entry is the set of keys giving the same reply as the indexed key.
    same = {q: tuple(sum(1 << j for j, b in enumerate(answers) if a[q] == b[q])
                     for a in answers) for q in menu}
    actions = set(same.values())
    check(len(actions) == saved["distinct_actions"], "distinct partitions")
    parts, levels, budgets = set(), [], []
    for k in range(4):
        # Direct combinations suffice because ordering and repetition cannot change a partition.
        for questions in combinations(actions, k):
            leaves = [ALL] * 13
            for action in questions:
                leaves = [a & b for a, b in zip(leaves, action)]
            check(leaves[binary].bit_count() >= (13, 7, 3, 1)[k], "binary path lower bound")
            parts.add(tuple(sorted(set(leaves))))
        recorded = saved["fixed"][k]
        check(len(parts) == len(recorded) and parts == {tuple(p) for p, _ in recorded}, "partitions")
        for p, queries in recorded:
            check(len(queries) <= k and set(queries) <= same.keys(), "fixed budget")
            groups = {}
            for i, a in enumerate(answers):
                transcript = tuple(a[q] for q in queries)
                groups[transcript] = groups.get(transcript, 0) | (1 << i)
            check(sorted(groups.values()) == p, "fixed transcript")
        levels.append({s for p in parts for s in p})
        scores = [list(map(int.bit_count, p)) for p in parts]
        budgets.append(dict(partitions=len(parts), unresolved=sorted(s for s in levels[k] if s.bit_count()>1),
                            fixed=optimum([(max(v), v.count(1)) for v in scores])))

    # A transcript is reachable adaptively iff its list can be asked in advance.
    # Tabulate both objectives bottom up over every such leaf.
    dp = {}
    for k in range(4):
        for s in levels[3-k]:
            if k == 0:
                dp[s, k] = [s.bit_count(), int(s.bit_count() == 1)]
                continue
            options = []
            for action in actions:
                children = [dp[t, k-1] for t in {s & b for b in action} if t]
                options.append((max(x for x, _ in children), sum(y for _, y in children)))
            dp[s, k] = optimum(options)
        budgets[k]["adaptive"] = dp[ALL, k]
    check(sorted([s, k, *v] for (s, k), v in dp.items()) == saved["adaptive"], "adaptive states")
    return budgets


def witnesses(raw, answers, mapping, roots):
    check(sorted(tuple(w["order"]) for w in raw["strategies"]) == sorted(permutations(roots)), "orders")
    profiles = {}
    for w in raw["strategies"]:
        for mode in MODES:
            groups = [{ALL}, set(), set(), set()]
            paths = []
            for truth in mapping:
                unused = w["order"].copy()
                possible = list(range(13))
                trace = []
                for k in range(3):
                    avoid = trace[0][1] if mode == "adaptive" and k == 1 else None
                    x = next(i for i in unused if i != avoid)
                    unused.remove(x)
                    q = SQUARES[x]
                    reply = answers[truth][q]
                    possible = [i for i in possible if answers[i][q] == reply]
                    check(truth in possible, "truth survival")
                    mask = sum(1 << i for i in possible)
                    trace.append([q, reply, mask])
                    groups[k+1].add(mask)
                paths.append(trace)
            check(paths == w["traces"][mode], "explicit paths")
            profile = []
            for group in groups:
                sizes = sorted(map(int.bit_count, group), reverse=True)
                binary = next(s.bit_count() for s in group if s & (1 << mapping[0]))
                profile.append(dict(binary=binary, classes=sizes, correct=sizes.count(1),
                                    abstain=13-sizes.count(1), wrong=0))
            check(profiles.setdefault(mode, profile) == profile, "order invariance")
    return profiles


def main():
    raw, report = evidence()
    answers, mapping, roots = grid(raw, report)
    menus = dict(square=SQUARES, product=range(len(PAIRS)))
    budgets, depth = {}, {}
    for name, menu in menus.items():
        check(len({tuple(a[q] for q in menu) for a in answers}) == report["signatures"][name] == 13,
              "identifiability")
        budgets[name] = search(answers, mapping[0], menu, raw["design"]["menus"][name])
        depth[name] = {m: next(k for k, b in enumerate(budgets[name]) if b[m][0] == 1) for m in MODES}
    check(budgets == report["budgets"] and depth == report["depth"], "optima")
    diff = []
    for square, product in zip(budgets["square"], budgets["product"]):
        a, b = set(square["unresolved"]), set(product["unresolved"])
        diff.append(dict(common=len(a & b), product_only=sorted(b-a), square_only=sorted(a-b)))
    check(diff == report["unresolved_comparison"], "unresolved differences")
    profiles = witnesses(raw, answers, mapping, roots)
    optimal = all([p["classes"][0], p["correct"]] == budgets[n][k][m]
                  for n in menus for m in MODES for k, p in enumerate(profiles[m]))
    check(profiles == report["witnesses"] and optimal == report["witness_optimal"], "witness scores")
    gates = dict(three_sufficient_and_necessary=optimal and all(depth[n][m] == 3 for n in menus for m in MODES),
                 fewer_with_products=any(depth["product"][m] < depth["square"][m] for m in MODES),
                 fewer_with_feedback=any(d["adaptive"] < d["fixed"] for d in depth.values()),
                 earlier_feedback_gain=all(b[2]["adaptive"][1] > b[2]["fixed"][1] for b in budgets.values()))
    check({k: "PASS" if v else "HONEST NULL" for k, v in gates.items()} == report["decisions"], "gates")
    print("R-P6 independent rescore PASS", report["decisions"])


if __name__ == "__main__":
    main()

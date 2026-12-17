"""R-P6. Plan from visible facts, then test every strategy against every hidden table."""
from itertools import combinations_with_replacement, permutations

from ..second.search import candidates
from ..square.panels import keys, permute
from ..square.reader import ABSENT, require, simple, supports
from .search import metrics, search


CASE = ("317300", 618000)
BUDGET = 3
MODES = ("fixed", "adaptive")
MENUS = ("square", "product")


def canonical(key):
    return tuple(sorted(zip(*key)))


def replies(key, pairs):
    index = {tuple(v): i for i, v in enumerate(key)}
    return [index.get(tuple(u+v for u, v in zip(key[x], key[y])), ABSENT) for x, y in pairs]


def plan(visible):
    pool = candidates(visible)
    pairs = [list(p) for p in combinations_with_replacement(range(len(pool[0]["key"])), 2)]
    responses = [replies(m["key"], pairs) for m in pool]
    columns = [list(col) for col in zip(*responses)]
    menus = {}
    for menu in MENUS:
        eligible = {i: columns[i] for i, (x, y) in enumerate(pairs)
                    if menu == "product" or x == y}
        menus[menu] = search(eligible, BUDGET)
    return dict(pool=pool, pairs=pairs, predictions=columns, menus=menus)


def reduction(visible, pairs, columns):
    """Check each product is a function of at most one square and visible supports."""
    words = supports(visible)
    slots = {w: x for x, w in words.items()}
    diagonal = {x: i for i, (x, y) in enumerate(pairs) if x == y}
    witness = []
    for i, (x, y) in enumerate(pairs):
        shared = words[x] & words[y]
        rest = words[x] ^ words[y]
        q = diagonal[slots[shared]] if shared else None
        for j, actual in enumerate(columns[i]):
            if q is None:
                answer = slots[rest]
            else:
                hit = columns[q][j]
                answer = (ABSENT if hit == ABSENT or words[hit] & rest
                          else slots[words[hit] | rest])
            require(actual == answer, "product reduction")
        witness.append(q)
    return witness


def follow(order, mode, ask, columns, diagonal):
    """Ask three distinct singleton squares. Only the adaptive second site sees a reply."""
    state = (1 << len(columns[0])) - 1
    used, trace = [], []
    for step in range(BUDGET):
        skip = trace[0][1] if mode == "adaptive" and step == 1 else None
        x = next(v for v in order if v not in used and v != skip)
        used.append(x)
        q = diagonal[x]
        answer = ask(q)
        state &= sum(1 << i for i, r in enumerate(columns[q]) if r == answer)
        require(state, "impossible answer")
        trace.append([q, answer, state])
    return trace


def strategies(visible, design, answers):
    diagonal = {x: i for i, (x, y) in enumerate(design["pairs"]) if x == y}
    records = []
    for order in permutations(simple(visible)):
        by_mode = {m: [follow(order, m, row.__getitem__, design["predictions"], diagonal)
                       for row in answers] for m in MODES}
        records.append(dict(order=list(order), traces=by_mode))
    return records


def trial():
    panel = permute(CASE)
    design = plan(panel["visible"])
    worlds = [dict(family=f, order=o, key=k, answers=replies(k, design["pairs"]))
              for f, o, k in keys(panel["binary"])]
    records = strategies(panel["visible"], design, [w["answers"] for w in worlds])
    return dict(**panel, design=design, worlds=worlds, strategies=records)


def profiles(records, truth):
    """Judge the actual retained candidate keys, including every unresolved world."""
    result = {}
    for mode in MODES:
        reference = None
        for record in records:
            paths = record["traces"][mode]
            profile = []
            for k in range(BUDGET+1):
                blocks = [path[k-1][2] if k else (1 << len(truth))-1 for path in paths]
                require(all(mask & (1 << t) for mask, t in zip(blocks, truth, strict=True)),
                        "lost true inventory")
                sizes = sorted((mask.bit_count() for mask in set(blocks)), reverse=True)
                require(sum(sizes) == len(truth), "transcripts are not a partition")
                profile.append(dict(classes=sizes, binary=blocks[0].bit_count(),
                                    correct=sizes.count(1), wrong=0,
                                    abstain=len(truth)-sizes.count(1)))
            if reference is None:
                reference = profile
            require(profile == reference, "label-sensitive rates")
        result[mode] = reference
    return result


def compare(reports, witnesses, n):
    depth, differences = {}, []
    for name, rows in reports.items():
        depth[name] = {}
        for mode in MODES:
            depth[name][mode] = next((k for k, r in enumerate(rows) if r[mode][0] == 1), None)
    for s, p in zip(reports["square"], reports["product"], strict=True):
        a, b = set(s["unresolved"]), set(p["unresolved"])
        differences.append(dict(common=len(a & b), product_only=sorted(b-a), square_only=sorted(a-b)))
    attained = all(r[mode] == [witnesses[mode][k]["classes"][0], witnesses[mode][k]["correct"]]
                   for rows in reports.values() for k, r in enumerate(rows) for mode in MODES)
    complete = all(witnesses[m][-1]["correct"] == n for m in MODES)
    exact = attained and complete and all(v == BUDGET for d in depth.values() for v in d.values())
    def earlier(a, b):
        return a is not None and (b is None or a < b)

    decisions = dict(three_sufficient_and_necessary=exact,
                     fewer_with_products=any(earlier(depth["product"][m], depth["square"][m]) for m in MODES),
                     fewer_with_feedback=any(earlier(d["adaptive"], d["fixed"]) for d in depth.values()),
                     earlier_feedback_gain=all(rows[2]["adaptive"][1] > rows[2]["fixed"][1]
                                               for rows in reports.values()))
    return dict(depth=depth, unresolved_comparison=differences, witness_optimal=attained,
                decisions={k: "PASS" if ok else "HONEST NULL" for k, ok in decisions.items()})


def rescore(raw):
    panel = permute(CASE)
    require(all(raw[k] == v for k, v in panel.items()), "case")
    visible, design = raw["visible"], raw["design"]
    require(design == plan(visible), "visible search")
    pool = design["pool"]
    predicted = [canonical(m["key"]) for m in pool]
    require(len(set(predicted)) == len(pool) == 13, "distinct inventories")
    pairs, columns = design["pairs"], design["predictions"]
    truth, answers = [], []
    for w, (family, order, key) in zip(raw["worlds"], keys(panel["binary"]), strict=True):
        require((w["family"], w["order"], w["key"]) == (family, order, key), "hidden key")
        t = predicted.index(canonical(key))
        row = replies(key, pairs)
        require(row == w["answers"] == [col[t] for col in columns], "response")
        for x, y, z in visible:
            require(row[pairs.index(sorted([x, y]))] == z, "visible fact")
        answers.append(row)
        truth.append(t)
    require(sorted(truth) == list(range(13)), "world coverage")
    distinct = {}
    for name in MENUS:
        indices = [i for i, (x, y) in enumerate(pairs) if name == "product" or x == y]
        distinct[name] = len({tuple(row[i] for i in indices) for row in answers})
    require(all(v == 13 for v in distinct.values()), "indistinguishable full signatures")
    mapping = reduction(visible, pairs, columns)
    reports = {m: metrics(design["menus"][m], len(pool)) for m in MENUS}
    records = raw["strategies"]
    require(records == strategies(visible, design, answers), "strategy traces")
    witnesses = profiles(records, truth)
    return dict(tier="PRELIMINARY / EXPLORATORY", world_to_candidate=truth,
                signatures=distinct, product_to_square=mapping, budgets=reports, witnesses=witnesses,
                **compare(reports, witnesses, len(pool)))

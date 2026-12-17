"""Exact expectations over query lotteries, then over labelings and hidden keys."""
from collections import Counter, defaultdict
from fractions import Fraction

from .panels import keys, oracle, permute
from .reader import ABSENT, UNASKED, decide, plans, require


def mark(pred, actual):
    if pred is None:
        return "abstain"
    return "correct" if pred == actual else "wrong"


def branch(row, family, units):
    answer, d = row["answer"], row["decision"]
    hit = answer not in (ABSENT, UNASKED)
    out = Counter({"family_"+mark(d["family"], family): 1,
                   "set_"+mark(d["units"], units): 1})
    out.update(queries=int(answer != UNASKED), returned=int(hit), absent=int(answer == ABSENT),
               certain_correct=len(set(d["certain"]) & set(units)),
               certain_wrong=len(set(d["certain"]) - set(units)),
               single_inventory=int(d["binary"] + d["packings"] == 1))
    if answer != UNASKED:
        forced = "packed" if hit else "binary"
        out["forced_wrong"] = int(forced != family)
    return out


def rescore(case, raw):
    panel = permute(case)
    require(all(raw[k] == v for k, v in panel.items()), "visible input or hidden key")
    visible = raw["visible"]
    actions, models = plans(visible)
    require(actions == raw["actions"], "lotteries")
    require(all(a != b for a, b, _ in visible), "square already visible")
    require(len({tuple(sorted((a, b))) for a, b, _ in visible}) == len(visible), "reused pair")
    result = []
    for w, (family, order, key) in zip(raw["worlds"], keys(raw["binary"]), strict=True):
        require((w["family"], w["order"], w["key"]) == (family, order, key), "truth")
        require(len(set(map(tuple, key))) == 15, "duplicate symbol")
        for a, b, c in visible:
            require([i+j for i, j in zip(key[a], key[b])] == key[c], "incompatible key")
        units = [x for x, r in enumerate(key) if sum(r) == 1]
        scores = {}
        for row, x in zip(w["branches"], [None, *range(15)], strict=True):
            reply = oracle(key, x)
            require(row["ask"] == x and row["answer"] == reply, "square oracle")
            require(row["decision"] == decide(models, x, reply), "deduction")
            scores[x] = branch(row, family, units)
        for policy, choices in actions.items():
            tally = Counter()
            for x in choices:
                tally.update(scores[x])
            rates = Counter({k: Fraction(v, len(choices)) for k, v in tally.items()})
            require(rates["queries"] == int(policy != "none"), "budget")
            result.append((family, policy, rates))
    return result


def invariant(raw):
    """Pull every action, queried symbol, answer and output back to source slots."""
    inverse = {x: i for i, x in enumerate(raw["labels"])}
    undo = lambda x: inverse.get(x, x)
    actions = {p: Counter(undo(x) for x in xs) for p, xs in raw["actions"].items()}
    rows = {}
    for i, w in enumerate(raw["worlds"]):
        for r in w["branches"]:
            d = dict(r["decision"])
            for key in ("units", "certain"):
                if d[key] is not None:
                    d[key] = sorted(undo(x) for x in d[key])
            rows[i, undo(r["ask"])] = (undo(r["answer"]), d)
    return actions, rows


def summary(panels):
    groups = defaultdict(list)
    for _, rows in panels:
        for family, policy, rates in rows:
            groups[family, policy].append(rates)
    fields = ("queries", "returned", "absent", "family_correct", "family_wrong",
              "family_abstain", "set_correct", "set_wrong", "set_abstain",
              "certain_correct", "certain_wrong", "single_inventory", "forced_wrong")
    fractions = {}
    for key, entries in groups.items():
        average = {k: sum((r[k] for r in entries), Fraction())/len(entries) for k in fields}
        average["min_family_correct"] = min(r["family_correct"] for r in entries)
        fractions[key] = average
    policies = sorted({p for _, p in groups})
    records = {}
    for policy in policies:
        b, p = (fractions[f, policy] for f in ("binary", "packed"))
        records[policy] = {f: {k: str(v) for k, v in fractions[f, policy].items()}
                           for f in ("binary", "packed")}
        for k in ("family_correct", "family_wrong", "family_abstain", "set_correct"):
            records[policy]["balanced_"+k] = str((b[k]+p[k])/2)
    safe = all(v[k] == 0 for v in fractions.values()
               for k in ("family_wrong", "set_wrong", "certain_wrong"))
    cert = lambda pol: fractions["packed", pol]["family_correct"]
    target = cert("target")
    improves = (target - cert("uniform") >= Fraction(1, 5) and target > cert("operand")
                and fractions["packed", "target"]["min_family_correct"] >= Fraction(1, 2)
                and fractions["binary", "target"]["family_correct"] >=
                fractions["binary", "uniform"]["family_correct"])
    decisions = dict(target_vs_random=safe and improves,
                     better_than_simple=safe and target > max(cert("nonoutput"), cert("frequent")),
                     both_families=safe and min(fractions[f, "target"]["family_correct"]
                                               for f in ("binary", "packed")) > 0,
                     target_recovers_set=safe and fractions["packed", "target"]["set_correct"] > 0)
    verdicts = {k: "PASS" if v else "HONEST NULL" for k, v in decisions.items()}
    return dict(views=len(panels), binary=len(groups["binary", "target"]),
                packed=len(groups["packed", "target"]), rates=records,
                zero_wrong=safe, decisions=verdicts)


def report(panels):
    sections = {"all": panels, "archived": [v for v in panels if v[0] != "symmetric"],
                "symmetric": [v for v in panels if v[0] == "symmetric"]}
    return dict(tier="PRELIMINARY / EXPLORATORY", **{k: summary(v) for k, v in sections.items()})

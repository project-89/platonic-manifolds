"""Independent replay of the anonymous table using exact integer arithmetic."""
from collections import defaultdict
import json
from math import gcd
from pathlib import Path
from time import perf_counter

import numpy as np


ARCHIVE = Path(__file__).resolve().parents[3] / "results/geometry_of_number/anonymous"


def coordinates(size, facts):
    """Columns span all rational scores compatible with the facts so far."""
    columns = [[int(i == j) for i in range(size)] for j in range(size)]
    for a, b, c in facts:
        if not columns:
            break
        d = [v[a] + v[b] - v[c] for v in columns]
        active = [i for i, x in enumerate(d) if x]
        if not active:
            continue
        j = min(active, key=lambda i: abs(d[i]))
        # Eliminate one free coefficient. Each remaining column now satisfies
        # this equation too. Removing a common divisor preserves the span.
        for i in active:
            if i != j:
                v = [d[j]*x - d[i]*y for x, y in zip(columns[i], columns[j])]
                factor = gcd(*v)
                columns[i] = [x // factor for x in v] if factor > 1 else v
        del columns[j]
    return list(zip(*columns)) if columns else [()] * size


def predict(coords, pairs):
    """Equality in every basis direction forces a product. Ties abstain."""
    by_value = defaultdict(list)
    for i, row in enumerate(coords):
        by_value[row].append(i)
    for a, b in pairs:
        value = tuple(x + y for x, y in zip(coords[a], coords[b]))
        matches = by_value[value]
        yield len(matches), matches[0] if len(matches) == 1 else -1


def main():
    start = perf_counter()
    pre = json.loads((ARCHIVE / "pre.json").read_bytes())
    report = json.loads((ARCHIVE / "report.json").read_bytes())
    rows = {(r["seed"], r["budget"], r["arm"]): r for r in report["worlds"]}
    held = pre["held"]
    trials = decisions = 0
    for seed in pre["seeds"]:
        with np.load(ARCHIVE / f"{seed}.npz") as z:
            size = len(z["codes"])
            table = z["triples"].tolist()
            test = [(a, b) for a, b, _ in table[:held]]
            for budget in pre["budgets"]:
                train = table[held:held+budget]
                outputs = z[f"control_{budget}"].tolist()
                shuffled = [(a, b, c) for (a, b, _), c in zip(train, outputs)]
                for arm, facts in (("observed", train), ("shuffled", shuffled)):
                    key = seed, budget, arm
                    prefix = f"{arm}_{budget}_"
                    coords = coordinates(size, facts)
                    counts, answers = zip(*predict(coords, test))
                    nullity = len(coords[0])
                    if (nullity != rows[key]["nullity"] or
                            nullity != size - np.count_nonzero(z[prefix+"singular"] >= 1e-7)):
                        raise ValueError(f"Nullity mismatch at {key}")
                    if not np.array_equal(counts, z[prefix+"count"]):
                        raise ValueError(f"Match count mismatch at {key}")
                    if not np.array_equal(answers, z[prefix+"answer"]):
                        raise ValueError(f"Answer mismatch at {key}")
                    trials += 1
                    decisions += len(answers)
    print(f"Exact agreement on {trials} nullities and {decisions} match counts "
          f"and decisions in {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()

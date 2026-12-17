"""Reconstruct the selected loop example from archived trials and measured phases."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "results/geometry_of_number/discover"
RUN = DATA / "run"


def example():
    def load(tag):
        with np.load(RUN / f"105101_{tag}.npz") as data:
            return dict(data)

    world, plan, choices, oracle = map(load, ("world", "plan", "choices", "oracle"))
    lookup = load("index")["address"]
    t, q = [int(np.flatnonzero(plan["profiles"] == p)[0]) for p in (1233, 1134)]
    words = np.argsort(world["ids"])+1

    def code(row):
        a, b, c = map(int, words[row])
        if a ^ b != c:
            raise ValueError("not a parity group")
        cells = sorted([(a & b).bit_count(), (a & ~b).bit_count(),
                        (b & ~a).bit_count(), 9-(a | b).bit_count()])
        return int("".join(map(str, cells)))

    def history(i):
        return {code(g): int(b) for g, b in zip(world["clues"][i], world["labels"][i]) if b >= 0}

    cases = []
    for seen in ({1224: 0, 2223: 0}, {1224: 0, 2223: 1}, {1224: 0}, {}):
        i, = [i for i in np.flatnonzero(plan["target"] == t) if history(i) == seen]
        if code(world["goals"][i]) != 1233 or code(plan["menu"][i, q]) != 1134:
            raise ValueError("wrong example")
        row = []
        for f in range(3):
            laws = plan["active"][i, f]
            goal = oracle["goals"][i, f, laws]
            reply = oracle["replies"][i, f, laws, q]
            table = np.bincount(2*reply+goal, minlength=4).reshape(2, 2)
            decisive = bool(((table > 0).sum(axis=1) == 1).all())
            n, j = lookup[i, f]
            with np.load(RUN / f"pulse_{n}_live.npz") as trace:
                y = trace["profiles"][-1, j, q]
            gap = abs(float(y[0]-y[1]))
            if (not np.isclose(gap, choices["live_gap"][i, f, q], atol=1e-14, rtol=0) or
                    decisive != choices["live_match"][i, f, q] or int(n) != len(reply)):
                raise ValueError("raw example disagrees with archived choice")
            row.append(dict(counts=table.tolist(), match=decisive, readings=int(n),
                            gap=round(1000*gap, 4), asks=bool(choices["live_contrast"][i, f].any())))
        cases.append(row)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    page = (HERE / "comparison.html.in").read_text().replace("{{CASES}}", json.dumps(example()))
    output = DATA / "comparison.html"
    if args.write:
        output.write_text(page)
    if output.read_text() != page:
        raise ValueError("stale comparison")
    print("PASS loop examples, answer branches and pulse contrasts")

"""Extract the first eligible four-law comparison from the saved R-X3b arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "results/geometry_of_number"
OUT = DATA / "ask_once/comparison.html"


def illustration():
    def load(name):
        with np.load(DATA / "ask_closure/run" / f"104101_{name}.npz") as f:
            return dict(f)

    original, reverse = load("menu"), load("reverse")
    i = int(reverse["sources"][0])
    graph = original["graph"][i]
    target = graph[original["target"][i]]
    order = np.r_[np.flatnonzero(target), np.flatnonzero(~target)]
    names = np.array(list("ABCD"))

    def pair(support):
        return "".join(names[support[order]])

    keys = np.flatnonzero((original["popularity"][i] >= 0) & (graph.sum(axis=1) == 2))
    indices = {pair(graph[k]): k for k in keys}
    if sorted(indices) != ["AC", "AD", "BC", "BD", "CD"]:
        raise ValueError("unexpected menu")
    labels = ["CD", "AC", "AD", "BC", "BD"]
    keys = [indices[k] for k in labels]
    j, = np.flatnonzero((reverse["sources"] == i) & (reverse["flip"] == keys[0]))
    rows = []
    for menu, reading, policy, row in [(original, "live", "choices", i),
                                       (reverse, "reverse_live", "changed", j)]:
        amps = np.abs(load(reading)["profiles"][2, row, keys])
        decisions = load(policy)
        quiet = amps <= amps.min() + 1e-9
        distance = np.abs(amps - np.median(amps))
        extreme = distance >= distance.max() - 1e-9
        if not (np.array_equal(quiet, decisions["balanced_quiet"][row, keys])
                and np.array_equal(extreme, decisions["tail"][row, keys])):
            raise ValueError("archived selection mismatch")
        data = []
        for k, label, amp, q, e in zip(keys, labels, amps, quiet, extreme):
            yes = menu["graph"][row, k]
            pred = decisions["predictions"][row, k]
            for bit in (0, 1):
                outcomes = np.unique(target[yes == bit])
                if pred[bit] != (int(outcomes[0]) if len(outcomes) == 1 else -1):
                    raise ValueError("incorrect forecast")
            data.append(dict(label=label, yes=pair(yes), no=pair(~yes), value=round(float(amp)*1000, 6),
                             quiet=bool(q), extreme=bool(e), answers=pred.tolist()))
        rows.append(data)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    page = (HERE / "comparison.html.in").read_text().replace("{{DATA}}", json.dumps(illustration()))
    if args.write:
        OUT.write_text(page)
    if OUT.read_text() != page:
        raise ValueError("stale figure")
    print("PASS worked example and both answer branches")


if __name__ == "__main__":
    main()

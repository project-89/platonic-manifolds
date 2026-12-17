"""Exploratory only. Look inside neutral calls, preserving the locked label rule."""
import argparse
from pathlib import Path
import numpy as np

from ..living.run import read, encode
from ..living.study import require

ROOT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/hidden_source"


def describe(folder):
    view = read(folder, "ordered")
    start = view["counts"][:, 0]
    bins = np.arange(1, 7)
    labels = read(folder, "directions")
    weights = read(folder, "profiles")
    truth = read(folder, "answers")["source"]
    mask = (labels["live"] == 2) & (truth != 2)
    result = {}
    for name, restrict in (("near", truth == 0), ("far", truth == 1), ("both", truth < 2)):
        selected = mask & restrict
        result[name] = dict(n=int(selected.sum()), sign={}, cost={})
        for mode in ("live", "count", "shuffled"):
            w = start*weights[mode]
            shift = (w @ bins)/w.sum(axis=1)-(start @ bins)/start.sum(axis=1)
            require(np.array_equal(labels[mode],
                                   np.where(shift < -.5, 0, np.where(shift > .5, 1, 2))),
                    "locked labels")
            right = ((truth == 0) & (shift < 0)) | ((truth == 1) & (shift > 0))
            result[name]["sign"][mode] = int(right[selected].sum())
        for method in ("live", "count", "shuffled", "transfer", "near", "far", "privileged"):
            costs = read(folder, "cost_"+method)
            result[name]["cost"][method] = {
                k: float(costs[k][selected].mean()) for k in ("conditional", "sampled")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    target = ROOT/"diagnostic.json"
    content = encode(dict(tier="PRELIMINARY / EXPLORATORY", post_run=True,
                          primary=describe(ROOT/"run"), weak=describe(ROOT/"weak/run")))
    if parser.parse_args().write:
        target.write_text(content)
    require(target.read_text() == content, "diagnostic drift")
    print("PASS direction and cost within directional paths labeled neutral")

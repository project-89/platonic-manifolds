"""Post-run view. Read ranks and model weights, then check against the report."""
import argparse
import json
from pathlib import Path
import numpy as np

from ..living.run import read
from ..living.study import require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "results/geometry_of_number/exception"


def series(folder, arm):
    results = json.loads((folder/"report.json").read_text())[arm]
    p = read(folder, arm+"_options")["posterior"]
    data = {}
    for name, verdict in results["policies"].items():
        log = read(folder, arm+"_ask_"+name)
        ranks = log["stop"][:, :-1]
        observed = log["actual"]
        hits = [float((p*(ranks <= n)).sum(axis=1).mean()) for n in range(1, 16)]
        counts = [int((observed <= n).sum()) for n in range(1, 16)]
        avg = float((p*ranks).sum(axis=1).mean())
        require(hits == verdict["conditional_hit"] and counts == verdict["actual_hits"] and
                avg == verdict["conditional"] and observed.mean() == verdict["sampled"],
                "raw metric mismatch")
        data[name] = dict(expected=[avg, hits],
                          actual=[observed.mean(), [x/len(observed) for x in counts]])
    return data


def build():
    data = {arm: series(ROOT/"run", arm) for arm in ("uniform", "walk")}
    template = (HERE/"comparison.html.in").read_text()
    return template.replace("@@SERIES@@", json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    target = ROOT/"comparison.html"
    content = build()
    if parser.parse_args().write:
        target.write_text(content)
    require(content == target.read_text(), "chart drift")
    print("PASS comparison from recorded ranks")

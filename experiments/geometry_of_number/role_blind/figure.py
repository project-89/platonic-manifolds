"""Post hoc only. Check the full-table consequence and draw locked partial-mask results."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import study as s

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "results/geometry_of_number/role_blind"


def complete(dim):
    # One naming per size. Hidden bits enter the verification only after prediction.
    with np.load(DATA / f"run/d{dim}_{s.SEEDS[0]}.npz") as archive:
        ids = archive["ids"]
        full = s.incidence(len(ids), archive["events"])
    predictions, _ = s.read(full)
    a, b = np.where(np.triu(full < 0, 1))
    bits = np.argsort(ids) + 1
    expected = ids[(bits[a] ^ bits[b]) - 1]
    if not np.array_equal(predictions[a, b], expected):
        raise ValueError("Full-table prediction disagrees with the XOR consequence")
    return {"dim": dim, "invalid": len(a), "answered": int((predictions[a,b] >= 0).sum())}


def points():
    totals = json.loads((DATA / "run/report.json").read_bytes())["totals"]
    def pair(dim, b):
        t = totals[f"{dim}_{b}"]
        good, bad = t["held"]["live"], t["invalid"]["live"]
        return [good["correct"], good["total"], bad["wrong"], bad["total"]]
    return {d: [pair(d, b) for b in s.BUDGETS] for d in s.DIMS}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    endpoint = dict(tier="PRELIMINARY / EXPLORATORY", design="post hoc full incidence, no probes",
                    seed=s.SEEDS[0], counts=[complete(d) for d in s.DIMS])
    template = (HERE / "comparison.html.in").read_text()
    outputs = {"full.json": json.dumps(endpoint, indent=2) + "\n",
               "comparison.html": template.replace("{{DATA}}", json.dumps(points()))}
    for name, text in outputs.items():
        if args.write:
            (DATA / name).write_text(text)
        if (DATA / name).read_text() != text:
            raise ValueError(name)
    print("PASS full-table predictions and locked comparison")

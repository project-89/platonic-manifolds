"""Rebuild the sample-size comparison from the locked selections and exact reference."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "results/geometry_of_number/unknown_rules"


def rows():
    report = json.loads((DATA/"run/report.json").read_text())["blind"]["groups"]
    laws = json.loads((DATA/"calibration.json").read_text())["distributions"]
    with np.load(DATA/"run/samples.npz") as inputs, np.load(DATA/"run/blind.npz") as raw:
        numbers = []
        for n in (1, 4, 6, 8, 12, 16, 17):
            entry = {"n": n}
            for i, family in enumerate(("tags", "nonempty", "free")):
                mask = (inputs["family"] == i) & ~inputs["boundary"]
                candidates = (raw[f"{n}_live"][mask] >= 0).sum(axis=1)
                record = report[family]["budgets"][str(n)]
                if len(candidates) != 15 or candidates.tolist() != record["candidates"]:
                    raise ValueError("panel count")
                reference = laws["free" if family == "free" else "tags"][str(n)]
                entry[family] = dict(unique=int((candidates == 1).sum()),
                                     prob=float(Fraction(reference.get("1", "0"))),
                                     wrong=record["false_permission"]+record["false_rejection"])
            numbers.append(entry)
    return numbers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    page = (HERE/"comparison.html.in").read_text().replace("{{ROWS}}", json.dumps(rows()))
    path = DATA/"comparison.html"
    if args.write:
        path.write_text(page)
    if path.read_text() != page:
        raise ValueError("stale sample-size comparison")
    print("PASS seven observation budgets and three sources")

"""Post-run descriptions of archived living proposals. No new decision rule."""
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

RUN = Path("results/geometry_of_number/primes/rescue/run")


def describe():
    reasons, withheld, vetoed, sparse = Counter(), Counter(), Counter(), Counter()
    for panel in json.loads((RUN / "report.json").read_bytes())["panels"]:
        seed, group = panel["seed"], panel["kind"]
        if group not in ("masked", "sparse"):
            continue
        with np.load(RUN / f"{seed}.npz") as data:
            units = np.flatnonzero(data["key"].sum(axis=1) == 1).tolist()
        raw = json.loads(gzip.decompress((RUN / f"{seed}.json.gz").read_bytes()))
        for item in raw["readings"]:
            level = item["level"]
            if not level:
                continue
            p = item["predictions"]["live"]
            primary = group == "masked" and level == 90
            if primary:
                reasons[p["reason"]] += 1
            if p["counts"] is None:
                continue
            coef = np.asarray(p["coef"])
            rounded = np.rint(coef)
            gaps = np.asarray(p["counts"])[:, 0] < 0
            if p["violations"]:
                if group == "masked":
                    vetoed["right units" if p["axes"] == units else "wrong units"] += 1
                continue
            if primary:
                for i in np.flatnonzero(gaps):
                    failed = []
                    if p["relative"][i] > .05:
                        failed.append("fit")
                    if np.max(np.abs(rounded[i] - coef[i])) > .2:
                        failed.append("coefficient")
                    if rounded[i].min() < 0 or rounded[i].max() == 0:
                        failed.append("sign or zero")
                    withheld[" and ".join(failed)] += 1
            if group == "sparse":
                label = "new" if gaps.any() else "existing"
                distinct = len(np.unique(rounded, axis=0)) == len(rounded)
                if distinct and rounded.min() >= 0 and np.all(rounded.max(axis=1) > 0):
                    label += " distinct nonzero nonnegative"
                else:
                    label += " other"
                sparse[label] += 1
    return dict(masked_primary_guard=reasons, masked_primary_filled_rows=withheld,
                masked_positive_vetoes=vetoed, sparse_positive_consistent=sparse)


if __name__ == "__main__":
    print(json.dumps(describe(), sort_keys=True, indent=2))

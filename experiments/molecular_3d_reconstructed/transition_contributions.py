"""M3D-05. Descriptive accounting from locked predictions only, after scoring.

Break the one-to-live loss difference at clamp, first retaining the same
query, then retaining the same reference atlas. Use original denominators.
"""

import gzip
import json
from math import fsum

import numpy as np

from .adapter import require
from .native_run import check, encode
from .transition_run import FOLDER, reconstruct
from .transition_summary import GAP, TARGETS


def contributions(raw, summary):
    states = raw["states"]
    masks, results = {}, {}
    for rid, arms in states.items():
        delta = np.array(arms["live"]) - np.array(arms["one"])
        gap = np.max(np.abs(delta[..., -1]), axis=-1)
        masks[rid] = {"equal": gap == 0, "small": (gap > 0) & (gap <= GAP), "changed": gap > GAP}
    counts = {k: sum(int(mask[k].sum()) for mask in masks.values()) for k in masks["R1"]}
    for j, key in enumerate(TARGETS):
        score = summary["endpoints"][key]
        pieces = {k: [] for k in counts}
        for fold in raw["folds"]:
            for rid in fold["test"]:
                p = next(path for path in raw["paths"] if path["id"] == rid)
                slope = np.diff(p[key]) / np.diff(p["s"])
                truth = np.stack([slope[1:], -slope[:-1]], axis=1)
                scale = score["floors"][rid] * truth.size * len(fold["test"]) * len(raw["folds"])

                def costs(arm):
                    pred = np.array(fold["predictions"][arm + "/atlas"][rid])[..., j]
                    return (pred - truth) ** 2 / scale

                one, clamp, live = map(costs, ("one", "clamp", "live"))
                for group, mask in masks[rid].items():
                    pieces[group].append(((clamp - one)[mask].sum(), (live - clamp)[mask].sum()))

        def totals(items):
            refit = fsum(a for a, _ in items)
            query = fsum(b for _, b in items)
            return dict(reference=refit, query=query, total=refit + query)

        parts = {group: totals(rows) for group, rows in pieces.items()}
        parts["all"] = totals([row for rows in pieces.values() for row in rows])
        methods = score["methods"]
        for field, left, right in (("reference", "clamp", "one"), ("query", "live", "clamp"),
                                   ("total", "live", "one")):
            diff = methods[left + "/atlas"]["loss"] - methods[right + "/atlas"]["loss"]
            require(abs(parts["all"][field] - diff) < 1e-12, "Loss accounting mismatch")
        results[key] = parts
    return dict(tier=summary["tier"], pre_run_bundle_sha256=summary["pre_run_bundle_sha256"],
                rows=counts, increase_in_loss=results)


if __name__ == "__main__":
    check(FOLDER)
    summary = reconstruct()
    require(encode(summary) == (FOLDER / "summary.json").read_bytes(), "Score drift")
    trial = json.loads(gzip.decompress((FOLDER / "raw.json.gz").read_bytes()))
    print(encode(contributions(trial, summary)).decode(), end="")

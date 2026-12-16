"""Descriptive decompositions of the locked outcomes. No dynamics or new decisions."""
from pathlib import Path
import json
import argparse
import numpy as np

from .evaluate import derivative, residual, maxabs
from .worlds import incidence, projector
from .run import read, encode


def prediction(cost, *, forced=False):
    threshold = 1e-9 if forced else cost.min(axis=1, keepdims=True)+1e-8
    matches = cost <= threshold
    return np.where(matches.sum(axis=1)==1, matches.argmax(axis=1), -1)


def describe(folder, report):
    results = {}
    for item in report["panels"]:
        raw = read(folder, item["id"])
        n = item["n"]
        B = incidence(n, raw["train"])
        query = raw["test"][:, :2]
        target = raw["test"][:, 2]
        P = projector(B)[0]
        forced = prediction(residual(P, query), forced=True) == target
        live = derivative(raw["live_x"])[2]
        equal = derivative(raw["matched_x"])[2]
        hits = np.stack([prediction(residual(M, query)) for M in live])
        matched = np.stack([prediction(residual(M, query)) for M in equal])
        correct = hits == target
        final = correct[-1]
        key = f"{n}_{item['m']}"
        counters = results.setdefault(key, [])
        counters.append(dict(seed=item["seed"], forced=int(forced.sum()),
                             hits_forced=int(final[forced].sum()),
                             unforced=int((~forced).sum()), hits_unforced=int(final[~forced].sum()),
                             changed_at_equal_pull=int((hits != matched).sum()),
                             lost_after_t2=int((correct[2] & ~final).sum()),
                             gained_after_t2=int((~correct[2] & final).sum()),
                             max_live_matched=maxabs(live-equal),
                             peak_k_difference=maxabs(raw["live_k"]-raw["live_k"][:, :1]),
                             endpoint_error=maxabs(live[-1]-P)))
    counts = ("forced", "hits_forced", "unforced", "hits_unforced", "changed_at_equal_pull",
              "lost_after_t2", "gained_after_t2")
    summaries = {}
    for group, items in results.items():
        data = {k: sum(row[k] for row in items) for k in counts}
        for k in ("max_live_matched", "peak_k_difference", "endpoint_error"):
            data[k] = max(row[k] for row in items)
        summaries[group] = data
    return dict(tier="PRELIMINARY / EXPLORATORY", scope="post hoc, descriptive only",
                panels=results, groups=summaries)


def output(folder, write):
    report = json.loads((folder/"run/report.json").read_text())
    template = Path(__file__).with_name("comparison.html.in").read_text()
    chart = template.replace("groups=DATA", "groups="+json.dumps(report["groups"], sort_keys=True))
    for name, text in (("comparison.html",chart), ("diagnostic.json",encode(describe(folder/"run", report)))):
        path = folder/name
        if write:
            with path.open("x") as out:
                out.write(text)
        if text != path.read_text():
            raise ValueError(f"Changed {name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    output(a.folder, a.write)

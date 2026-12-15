"""Descriptive breakdown after scoring. Never used to select a route or pair."""
import argparse
import json
import numpy as np

from .analysis import ENDPOINTS, extract, load_panel, subset
from .maps import SOURCES
from .panel import RESULTS, TIER, save


def breakdown():
    panel = load_panel()
    result = dict(tier=TIER, status="post hoc, descriptive only", endpoints={})
    for task in ENDPOINTS:
        idx = subset(panel,task)
        blocks = extract(RESULTS/"raw",task,idx)
        mask = np.array([panel["pairs"][i]["strict"] for i in idx])
        classes = np.array([panel["pairs"][i]["label"] for i in idx])
        item = dict(common_classes=sorted(set(classes[mask]) & set(classes[~mask])))
        for name, use in (("shared",mask),("other",~mask)):
            stats = {}
            for key in SOURCES:
                data = blocks[key]
                scores = data["credit"][:,use]
                stats[key] = dict(credit=float(scores.sum()), comparisons=scores.size,
                                  mean=float(scores.mean()),
                                  mean_contrast=float(data["contrast"][:,use].mean()))
            item[name] = dict(pairs=idx[use].tolist(),classes=sorted(set(classes[use])),
                              listed_stem_pairs=sum(bool(panel["rows"][2*i]["stems"]) for i in idx[use]),
                              scores=stats)
        result["endpoints"][task] = item
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    opts = p.parse_args()
    dest = RESULTS/"fragments.json"
    record = breakdown()
    if opts.write:
        save(dest,record)
    elif record != json.loads(dest.read_text()):
        raise ValueError("Breakdown changed")
    else:
        print("PASS exact disjoint breakdown")

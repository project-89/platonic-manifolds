"""Post hoc only. How weak were the weakest bonds at the free-start horizon?"""
import argparse
from pathlib import Path

import numpy as np

from .free import FREE_CASES, _classify
from .run import encode, read
from .worlds import incidence


def describe(folder):
    records = []
    for period, _ in FREE_CASES:
        data = read(folder/"run", f"free_{period}")
        labels = _classify(data["live_x"][-1], data["key"])
        frozen = _classify(data["fixed1_x"][-1], data["key"])
        B = incidence(period, data["train"])
        for idx, label in enumerate(labels):
            strengths = data["live_k"][:, idx]
            edge = int(strengths[-1].argmin())
            cos = np.cos(data["live_x"][:, idx] @ B[edge])
            records.append(dict(period=period, draw=idx, character=int(label), fixed=int(frozen[idx]),
                                weakest_edge_at_end=edge, strength=strengths[:, edge].tolist(),
                                alignment=cos.tolist(), capital=data["live_F"][:, idx].tolist()))
    groups = {}
    for failed, name in [(False,"resolved"),(True,"unresolved")]:
        subset = [row for row in records if (row["character"] < 0) == failed]
        k = [row["strength"][-1] for row in subset]
        groups[name] = dict(draws=len(subset), min_k=min(k, default=None), max_k=max(k, default=None),
                            negative_at_end=sum(row["alignment"][-1] < 0 for row in subset),
                            min_gain=min((row["capital"][-1]-row["capital"][0] for row in subset),
                                         default=None))
    return dict(tier="PRELIMINARY / EXPLORATORY", scope="post hoc, no causal inference",
                groups=groups, per_draw=records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    result = encode(describe(args.folder))
    out = args.folder/"bonds.json"
    if args.write:
        with out.open("x") as f:
            f.write(result)
    if out.read_text() != result:
        raise ValueError("Changed bond diagnostic")

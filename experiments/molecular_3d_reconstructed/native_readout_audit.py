"""Post hoc accounting on the saved live coordinates. No new fit or decision."""

from pathlib import Path
import json
from statistics import fmean

import numpy as np

from .adapter import RESULTS, digest, require

PILOT = RESULTS / "native01"
RAW_SHA = "2c3b21356e2e4f337510fe0016defb543d9e67add0ca7e7957ba6129905b95f9"


def audit(folder: Path):
    require(digest(folder / "raw.json") == RAW_SHA, "Wrong M3D-03 raw file")
    raw = json.loads((folder / "raw.json").read_bytes())
    paths = {p["id"]: p for p in raw["paths"]}
    rows, family_terms = {}, []
    for fold in raw["folds"]:
        # Reconstruct the stored vote, without assuming small cosine changes
        # change a neighbor or that a new neighbor has a different label.
        z = fold["diagnostics"]["live"]
        query, anchors = np.array(z["queries"]), np.array(z["anchors"])
        similarity = query @ anchors.T
        cutoff = np.sort(similarity, axis=1)[:, -10, None]
        gap = similarity - cutoff
        above, tied = gap > 1e-12, np.abs(gap) <= 1e-12
        votes = (above + tied * ((10 - above.sum(1)) / tied.sum(1))[:, None]) / 10

        def targets(rid):
            p = paths[rid]
            e, s = np.array(p["energy"]), np.array(p["s"])
            return np.column_stack([(e[2:] - e[1:-1]) / (s[2:] - s[1:-1]),
                                    (e[:-2] - e[1:-1]) / (s[1:-1] - s[:-2])])

        train = np.concatenate([targets(rid).ravel() for rid in fold["train"]])
        recomputed = votes @ train
        offset, terms = 0, []
        for rid in fold["test"]:
            y = targets(rid)
            pred = np.array(fold["predictions"]["live/atlas"][rid])
            block = slice(offset, offset + y.size)
            offset += y.size
            require(np.max(abs(recomputed[block] - pred.ravel())) < 1e-12, "Vote mismatch")
            v, q = votes[block], query[block]
            k = np.array(paths[rid]["couplings"]["500"])[:, 1:-1]
            k_gap = np.linalg.norm(k[0] - k[1], axis=1)
            q_gap = np.linalg.norm(q[0::2] - q[1::2], axis=1)
            vote_gap = np.abs(v[0::2] - v[1::2]).sum(1) / 2
            forecast_gap = np.abs(pred[:, 0] - pred[:, 1])
            err = pred - y
            floor = np.mean((y[:, 0] - y[:, 1])**2) / 4
            center = float(np.mean(err.mean(1)**2) / floor)
            contrast = float(np.mean((err[:, 0] - err[:, 1])**2) / (4 * floor))
            terms.append((center, contrast))
            rows[rid] = dict(pairs=len(y), k_distinct=int(sum(k_gap > 1e-9)),
                             query_distinct=int(sum(q_gap > 1e-9)), vote_changed=int(sum(vote_gap > 0)),
                             forecast_changed=int(sum(forecast_gap > 1e-12)),
                             k_distance=k_gap.tolist(), query_distance=q_gap.tolist(),
                             vote_total_variation=vote_gap.tolist(), prediction_gap=forecast_gap.tolist(),
                             mean_loss_ratio=center, contrast_loss_ratio=contrast)
        require(offset == len(query), "Missed held-out pair")
        family_terms.append(np.mean(terms, axis=0))
    counts = {name: sum(row[name] for row in rows.values()) for name in
              ("pairs", "k_distinct", "query_distinct", "vote_changed", "forecast_changed")}
    return dict(tier="PRELIMINARY / EXPLORATORY", post_hoc=True, raw_sha256=RAW_SHA,
                thresholds=dict(k_and_query_norm=1e-9, vote_total_variation=0., forecast_gap=1e-12),
                totals=counts, paths=rows, mean_loss_ratio=fmean(t[0] for t in family_terms),
                contrast_loss_ratio=fmean(t[1] for t in family_terms))


if __name__ == "__main__":
    print(json.dumps(audit(PILOT), allow_nan=False, sort_keys=True, separators=(",", ":")))

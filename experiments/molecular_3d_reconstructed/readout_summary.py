"""Rebuild the paired readout and transfer tests from original and new row receipts."""

from statistics import fmean

import numpy as np

from .adapter import require
from .native_atlas import labels
from .native_summary import CONTROLS, FAMILIES, METHODS, summarize
from .readout import LIVE

MARGIN = 1e-10


def balanced(by_id):
    return fmean(fmean(by_id[rid] for rid in ids) for ids in FAMILIES.values())


def components(pred, y, floor):
    diff = pred - y
    center = diff.mean(axis=1) ** 2 / floor
    contrast = ((diff[:, 0] - diff[:, 1]) / 2) ** 2 / floor
    return np.stack((center + contrast, center, contrast), axis=1)


def paired_audit(old, raw, audit, floors):
    """Masks apply only here. Prediction never sees the held-out partner or outcomes."""
    targets = {p["id"]: labels(p) for p in old["paths"]}
    changes, rows = {}, {}
    for before, after in zip(old["folds"], raw["folds"], strict=True):
        require(all(before[k] == after[k] for k in ("test", "train", "seed", "family")),
                "Different comparison folds")
        train = np.concatenate([targets[rid].ravel() for rid in after["train"]])
        offset = 0
        for rid in after["test"]:
            y = targets[rid]
            unchanged = np.array(audit["paths"][rid]["vote_total_variation"]) == 0
            block = slice(offset, offset + y.size)
            offset += y.size
            pair, losses = {}, {}
            for key, fold in (("hard", before), ("soft", after)):
                pred = np.array(fold["predictions"][LIVE][rid])
                w = np.asarray(after["weights"][key][block])
                require(w.shape == (y.size, train.size) and np.all(w >= 0)
                        and np.max(abs(w.sum(1) - 1)) < 1e-12
                        and np.max(abs(w @ train - pred.ravel())) < 1e-12, "Vote replay failed")
                tv = np.abs(w[::2] - w[1::2]).sum(1) / 2
                if key == "hard":
                    require(np.array_equal(tv == 0, unchanged), "Changed original vote mask")
                gap = abs(pred[:, 0] - pred[:, 1])
                bound = tv * np.ptp(train)
                require(np.all(gap <= bound + 1e-12), "Prediction exceeds range bound")
                pair[key] = dict(weight_tv=tv.tolist(), label_gap_bound=bound.tolist(),
                                 prediction_gap=gap.tolist(), changed=int(np.sum(gap > 1e-12)),
                                 changed_on_unchanged=int(np.sum((gap > 1e-12) & unchanged)))
                losses[key] = components(pred, y, floors[rid])
            gain = losses["hard"] - losses["soft"]
            masks = dict(all=np.ones(len(y), bool), unchanged=unchanged, changed=~unchanged)
            changes[rid] = {k: (gain * mask[:, None]).mean(0) for k, mask in masks.items()}
            rows[rid] = dict(unchanged=int(sum(unchanged)), hard=pair["hard"], soft=pair["soft"])
    totals = {k: {name: balanced({r: vals[k][i] for r, vals in changes.items()})
                  for i, name in enumerate(("total", "mean", "contrast"))}
              for k in ("all", "unchanged", "changed")}
    counts = {k: sum(p[k]["changed"] for p in rows.values()) for k in ("hard", "soft")}
    counts.update(unchanged=sum(p["unchanged"] for p in rows.values()),
                  recovered=sum(p["soft"]["changed_on_unchanged"] for p in rows.values()))
    require(counts["unchanged"] == 108 and counts["hard"] == 12, "Original audit changed")
    return dict(gain=totals, counts=counts, by_path=rows)


def decisions(hard, soft, gains, capped, zero_skill):
    primary = soft[LIVE]
    by_family = {k: loss - hard[LIVE]["families"][k] for k, loss in primary["families"].items()}
    improved = sum(d > MARGIN for d in by_family.values())
    required_gains = [gains[group][part] for group in ("all", "unchanged")
                      for part in ("total", "contrast")]
    passed = improved >= 4 and min(required_gains) > MARGIN and capped[LIVE] == 0
    controls = (*CONTROLS, "previous/direct")
    margins = {k: primary["skill"] - soft[k]["skill"] for k in controls}
    margins.update(hard_previous_direct=primary["skill"] - hard["previous/direct"]["skill"],
                   zero=primary["skill"] - zero_skill)
    positive = sum(s > MARGIN for s in primary["families"].values())
    transfer = (passed and primary["skill"] > MARGIN and positive >= 4
                and min(margins.values()) > MARGIN and all(capped[k] == 0 for k in controls))
    return dict(readout="PASS" if passed else "HONEST NULL",
                transfer="PASS" if transfer else "HONEST NULL", family_gain=by_family,
                improved_families=improved, positive_families=positive, margins=margins)


def reconstruct(old, raw, audit):
    hard = summarize(old)
    # Reuse the M3D-03 fold and score algebra. Its original verdict stays separate.
    soft = summarize(dict(paths=old["paths"], folds=raw["folds"]))
    floors = hard["oracle_floors"]
    zero_skill = 1 - balanced({p["id"]: float(np.mean(labels(p)**2)) / floors[p["id"]]
                               for p in old["paths"]})
    pair = paired_audit(old, raw, audit, floors)
    change = soft["methods"][LIVE]["skill"] - hard["methods"][LIVE]["skill"]
    require(abs(pair["gain"]["all"]["total"] - change) < 1e-12, "Inconsistent paired gains")
    counts = {}
    for key in METHODS:
        ds = [f["diagnostics"][key] for f in raw["folds"]]
        counts[key] = dict(capped=sum(sum(d["capped"]) for d in ds))
        for stat in ("hard_eff", "soft_eff", "beta"):
            values = np.concatenate([d[stat] for d in ds])
            require(values.size == 240 and np.isfinite(values).all(), "Missing concentrations")
            counts[key][stat] = np.percentile(values, [0, 50, 100]).tolist()
    gate = decisions(hard["methods"], soft["methods"], pair["gain"],
                     {k: d["capped"] for k, d in counts.items()}, zero_skill)
    return dict(tier=hard["tier"], pre_run_bundle_sha256=raw["pre_run_bundle_sha256"],
                gate=gate, hard=hard["methods"], soft=soft["methods"], zero_skill=zero_skill,
                readout=pair, diagnostics=counts, floors=floors)

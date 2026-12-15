"""M3D-03. Reconstruct signed secants and the family-balanced decision from raw rows."""

from statistics import fmean

import numpy as np

from .adapter import require


FAMILIES = {"R1": ["R1"], "R2": ["R2"], "substitution": ["R3", "R6"],
            "R4": ["R4"], "R5": ["R5"]}
IMAGES = {"R1": 25, "R2": 23, "R3": 21, "R4": 21, "R5": 21, "R6": 21}
BASELINES = ("snapshot", "reset", "frozen", "uniform", "mean", "swap", "shuffle", "previous")
ARMS = ("live", "tau20", "tau100", *BASELINES)
READOUTS = ("atlas", "fixed", "direct")
METHODS = tuple(f"{arm}/{readout}" for arm in ARMS for readout in READOUTS)
CONTROLS = tuple(f"{arm}/atlas" for arm in BASELINES) + ("live/direct", "live/fixed")


def _targets(path):
    rid = path["id"]
    n = IMAGES[rid]
    s, energy = (np.asarray(path[k], dtype=float) for k in ("s", "energy"))
    live = np.asarray(path["couplings"]["500"], dtype=float)
    require(s.shape == energy.shape == (n,) and live.shape == (2, n, 2)
            and all(np.isfinite(a).all() for a in (s, energy, live))
            and np.all(np.diff(s) > 0), f"Invalid path {rid}")
    # Both directions are indexed by the same interior image. Reverse travels downhill in s.
    slopes = np.diff(energy) / np.diff(s)
    y = np.column_stack((slopes[1:], -slopes[:-1]))
    floor = float(np.mean(((y[:, 0] - y[:, 1]) / 2) ** 2))
    require(np.isfinite(floor) and floor > 0, f"Invalid oracle floor {rid}")
    distinct = np.any(live[0, 1:-1] != live[1, 1:-1], axis=1)
    return y, floor, int(distinct.sum())


def _score(method, rid, predictions, y, floor):
    pred = np.asarray(predictions, dtype=float)
    require(pred.shape == y.shape and np.isfinite(pred).all(),
            f"Invalid predictions {method} {rid}")
    if method.split("/")[0] in ("snapshot", "reset", "uniform"):
        require(np.max(np.abs(pred[:, 0] - pred[:, 1])) <= 1e-10,
                f"Direction-dependent static prediction {method} {rid}")
    err = pred - y
    mse = float(np.mean(err ** 2))
    mean_mse = float(np.mean(err.mean(axis=1) ** 2))
    contrast_mse = float(np.mean(((err[:, 0] - err[:, 1]) / 2) ** 2))
    skill = 1 - mse / floor
    require(np.isfinite([mse, mean_mse, contrast_mse, skill]).all(),
            f"Invalid score {method} {rid}")
    return dict(mse=mse, mean_mse=mean_mse, contrast_mse=contrast_mse, skill=skill)


def summarize(raw):
    paths, folds = raw["paths"], raw["folds"]
    require(sorted(p["id"] for p in paths) == sorted(IMAGES)
            and sorted(f["family"] for f in folds) == sorted(FAMILIES), "Incomplete path or fold grid")
    targets, floors, distinct = {}, {}, 0
    for path in paths:
        rid = path["id"]
        require(rid in FAMILIES[path["family"]], f"Wrong family for {rid}")
        targets[rid], floors[rid], count = _targets(path)
        distinct += count

    scores = {key: {} for key in METHODS}
    for fold in folds:
        test = FAMILIES[fold["family"]]
        require(sorted(fold["test"]) == test
                and sorted(fold["train"]) == sorted(set(IMAGES) - set(test)), "Family split mismatch")
        predictions = fold["predictions"]
        require(set(predictions) == set(METHODS)
                and all(sorted(p) == test for p in predictions.values()), "Incomplete prediction grid")
        for rid in test:
            for key in METHODS:
                scores[key][rid] = _score(key, rid, predictions[key][rid], targets[rid], floors[rid])
            for readout in READOUTS:
                require(predictions[f"uniform/{readout}"][rid] == predictions[f"snapshot/{readout}"][rid],
                        f"Uniform differs from snapshot {readout} {rid}")

    methods = {}
    for key, by_path in scores.items():
        losses = {family: fmean(by_path[rid]["mse"] / floors[rid] for rid in ids)
                  for family, ids in FAMILIES.items()}
        methods[key] = dict(skill=1 - fmean(losses.values()), paths=by_path,
                            families={family: 1 - loss for family, loss in losses.items()})

    primary = methods["live/atlas"]
    positive = sum(value > 0 for value in primary["families"].values())
    margins = {key: primary["skill"] - methods[key]["skill"] for key in CONTROLS}
    gate = dict(positive_skill=primary["skill"] > 0, positive_families=positive,
                at_least_four=positive >= 4, margins=margins, beats_all=min(margins.values()) > 0)
    passed = gate["positive_skill"] and gate["at_least_four"] and gate["beats_all"]
    pairs = sum(len(y) for y in targets.values())
    counts = dict(paths=len(paths), families=len(folds), pairs=pairs, rows=2 * pairs,
                  distinct_live_pairs=distinct)
    return dict(tier="PRELIMINARY / EXPLORATORY", verdict="PASS" if passed else "HONEST NULL",
                methods=methods, oracle_floors=floors, distinct_live_fraction=distinct / pairs,
                counts=counts, gate=gate)

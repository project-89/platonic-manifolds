"""M3D-05. Recompute family-balanced losses and decisions from held-out rows."""

from statistics import fmean

import numpy as np

from .adapter import require
from .native_summary import FAMILIES, IMAGES

ARMS = ("snapshot", "motion", "last", "one", "live", "clamp", "frozen", "uniform",
        "mean", "swap", "shuffle", "previous")
TARGETS = ("force", "energy")
READOUTS = ("atlas", "fixed", "direct")
METHODS = tuple(f"{arm}/{name}" for arm in ARMS for name in READOUTS)
LIVE = "live/atlas"
MARGIN = 1e-10
GAP = 1e-12


def _rows(raw):
    """Keep every image in original order, with forward then reverse at each one."""
    paths, folds = raw["paths"], raw["folds"]
    require([p["id"] for p in paths] == list(IMAGES)
            and [f["family"] for f in folds] == list(FAMILIES), "Incomplete paths or folds")
    targets, changed = {}, {}
    for path in paths:
        rid = path["id"]
        n = IMAGES[rid]
        s = np.asarray(path["s"], float)
        values = np.array([path[name] for name in TARGETS], float).T
        require(rid in FAMILIES[path["family"]] and s.shape == (n,) and values.shape == (n, 2)
                and np.isfinite(s).all() and np.all(np.diff(s) > 0) and np.isfinite(values).all(),
                f"Invalid path {rid}")
        slopes = np.diff(values, axis=0) / np.diff(s)[:, None]
        targets[rid] = np.stack((slopes[1:], -slopes[:-1]), axis=1)
        live, one = (np.asarray(raw["states"][rid][a], float) for a in ("live", "one"))
        require(live.shape == one.shape == (n - 2, 2, 2, 12) and np.isfinite(live).all()
                and np.isfinite(one).all() and np.array_equal(live[..., :-1], one[..., :-1]),
                f"Unmatched one-interval states {rid}")
        changed[rid] = np.any(abs(live[..., -1] - one[..., -1]) > GAP, axis=-1)

    predictions = {k: {} for k in METHODS}
    caps = dict.fromkeys(METHODS, 0)
    for i, fold in enumerate(folds):
        test = FAMILIES[fold["family"]]
        n_rows = sum(changed[rid].size for rid in test)
        require(fold["test"] == test and fold["train"] == [r for r in IMAGES if r not in test]
                and fold["seed"] == 20261215 + i, "Unexpected transition split or seed")
        require(set(fold["predictions"]) == set(fold["votes"]) == set(METHODS),
                "Incomplete method grid")
        for key in METHODS:
            cell = fold["predictions"][key]
            flags = np.asarray(fold["votes"][key]["capped"])
            require(sorted(cell) == test and flags.shape == (n_rows,) and flags.dtype == bool,
                    f"Missing prediction or cap rows {key}")
            caps[key] += int(flags.sum())
            for rid in test:
                pred = np.asarray(cell[rid], float)
                require(pred.shape == targets[rid].shape and np.isfinite(pred).all(),
                        f"Invalid predictions {key} {rid}")
                predictions[key][rid] = pred
    for rid in IMAGES:
        for name in READOUTS:
            require(np.array_equal(predictions[f"last/{name}"][rid], predictions[f"uniform/{name}"][rid]),
                    f"Uniform control mismatch {name} {rid}")
    predictions["zero"] = {rid: np.zeros_like(y) for rid, y in targets.items()}
    return targets, predictions, np.concatenate(list(changed.values())), caps


def _score(targets, predictions, floors, j):
    paths = {}
    for rid, y in targets.items():
        diff = predictions[rid][..., j] - y[..., j]
        mse = float(np.mean(diff ** 2))
        mean = float(np.mean(diff.mean(axis=1) ** 2))
        contrast = float(np.mean(((diff[:, 0] - diff[:, 1]) / 2) ** 2))
        floor = floors[rid]
        paths[rid] = dict(mse=mse, loss=mse / floor, mean=mean / floor, contrast=contrast / floor)
        require(np.isfinite(list(paths[rid].values())).all(), f"Invalid loss {rid}")

    def families(field):
        return {f: fmean(paths[r][field] for r in ids) for f, ids in FAMILIES.items()}

    losses = families("loss")
    return dict(loss=fmean(losses.values()), families=losses, paths=paths,
                mean=fmean(families("mean").values()), contrast=fmean(families("contrast").values()))


def decisions(methods, capped):
    """Positive margins favor the live atlas. Both verdicts use unrounded errors."""
    primary = methods[LIVE]
    margins = {k: v["loss"] - primary["loss"] for k, v in methods.items() if k != LIVE}
    matched = ("last/atlas", "one/atlas")
    directional = {k: methods[k]["contrast"] - primary["contrast"] for k in matched}
    improved = {k: sum(methods[k]["families"][f] - primary["families"][f] > MARGIN
                       for f in FAMILIES) for k in matched}
    controls = (*matched, "motion/atlas", "clamp/atlas", "frozen/atlas", "uniform/atlas",
                "mean/atlas", "swap/atlas", "shuffle/atlas")
    history = (capped == 0 and min(improved.values()) >= 4 and min(directional.values()) > MARGIN
               and all(margins[k] > MARGIN for k in controls))
    positive = sum(1 - value > MARGIN for value in primary["families"].values())
    # The remaining comparisons cover both other atlases, every fixed/direct vote and zero.
    atlas = (history and 1 - primary["loss"] > MARGIN and positive >= 4
             and min(margins.values()) > MARGIN)
    return dict(history="PASS" if history else "HONEST NULL", atlas="PASS" if atlas else "HONEST NULL",
                margins=margins, directional_margins=directional, improved_families=improved,
                positive_families=positive)


def _gaps(predictions, changed, j):
    """Clamp changes query K only. One also refits the reference atlas at the same query K."""
    def vote(arm):
        return np.concatenate([predictions[f"{arm}/atlas"][rid][..., j] for rid in IMAGES])

    live, clamp, one = map(vote, ("live", "clamp", "one"))
    masks = dict(all=np.ones_like(changed), changed=changed, unchanged=~changed)
    return {group: dict(rows=int(mask.sum()),
                        live_vs_clamp=int(np.sum(mask & (abs(live - clamp) > GAP))),
                        live_vs_one=int(np.sum(mask & (abs(live - one) > GAP))),
                        clamp_vs_one=int(np.sum(mask & (abs(clamp - one) > GAP))))
            for group, mask in masks.items()}


def summarize(raw):
    targets, predictions, changed, caps = _rows(raw)
    counts = dict(paths=len(IMAGES), families=len(FAMILIES), pairs=len(changed), rows=changed.size,
                  changed_k=int(changed.sum()), capped=sum(caps.values()))
    endpoints = {}
    for j, target in enumerate(TARGETS):
        floors = {rid: float(np.mean(((y[:, 0, j] - y[:, 1, j]) / 2) ** 2))
                  for rid, y in targets.items()}
        require(min(floors.values()) > 0 and np.isfinite(list(floors.values())).all(),
                f"Invalid oracle floor {target}")
        methods = {k: _score(targets, p, floors, j) for k, p in predictions.items()}
        endpoints[target] = dict(methods=methods, floors=floors, gaps=_gaps(predictions, changed, j),
                                 gate=decisions(methods, counts["capped"]))
    return dict(tier=raw["tier"], pre_run_bundle_sha256=raw["pre_run_bundle_sha256"],
                counts=counts, caps=caps, endpoints=endpoints)

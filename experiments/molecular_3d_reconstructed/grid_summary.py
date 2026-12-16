"""M3D-10. Compare votes on the same directed reference identities."""

import numpy as np

from .adapter import require
from .grid_atlas import CELLS, CROSS, EXTRA, NREF
from .grid_states import COUNTS
from .insertion_trace import SEED, TEST, TRAIN
from .transition_summary import MARGIN, TARGETS

METHODS = ("direct", "fixed", "live")
# Left and right name the fitted map. A cross suffix exchanges the input queries only.
PAIRS = {
    "primary": ("h60", "h120"),
    "refined": ("refine60", "refine120"),
    "mesh60": ("h60", "refine60"), "mesh120": ("h120", "refine120"),
    "second": ("second_h60", "second_h120"),
    "seed60": ("h60", "second_h60"), "seed120": ("h120", "second_h120"),
    "fine": ("h30", "h60"), "span": ("h30", "h120"),
    "window": ("window60", "h120"), "window_fine": ("window30", "window60"),
    "window_span": ("window30", "h120"), "window_refined": ("refine_window60", "refine120"),
    "window_second": ("second_window60", "second_h120"),
    "lag_only": ("h60", "window60"),
    "frozen": ("frozen60", "frozen120"), "absent": ("absent60", "absent120"),
    "native_slot": ("native", "native_blind"), "native60": ("native", "h60"),
    "blind60": ("native_blind", "h60"), "blind120": ("native_blind", "h120"),
    "query_on60": ("h60", "h60_cross"), "query_on120": ("h120_cross", "h120"),
    "map_at60": ("h60", "h120_cross"), "map_at120": ("h60_cross", "h120"),
}


def path_mean(values, path_ids):
    result = {rid: float(np.mean(values[path_ids == rid])) for rid in TEST}
    result["family"] = sum(result.values())/len(TEST)
    return result


def errors(pred, target, ids):
    result = {}
    for j, name in enumerate(TARGETS):
        paths = {}
        for rid in TEST:
            y = target[ids == rid, j].reshape(-1, 2)
            err = pred[ids == rid, j].reshape(-1, 2) - y
            floor = float(np.mean(((y[:, 0]-y[:, 1])/2)**2))
            require(floor > 0, "Degenerate directional target")
            paths[rid] = float(np.mean(err**2)/floor)
        paths["family"] = sum(paths.values())/len(TEST)
        result[name] = paths
    return result


def verify(row, labels, n):
    w, top = np.asarray(row["weights"]), np.asarray(row["top"])
    require(w.shape == top.shape == (n, len(labels))
            and all(a.min() >= 0 and np.max(abs(a.sum(1)-1)) < 1e-12 for a in (w, top))
            and np.array_equal(w @ labels, row["pred"]), "Vote reconstruction failed")


def compare(a, b, labels, targets, donors, ids):
    u, v = np.asarray(a["weights"]), np.asarray(b["weights"])
    tv = abs(u-v).sum(1)/2
    common = np.minimum(u, v).sum(1)
    require(np.max(abs(common + tv - 1)) <= 1e-12, "Overlap identity drift")
    p, q = u @ labels, v @ labels
    bound = np.ptp(labels, axis=0) * tv[:, None]
    require(np.all(abs(p-q) <= bound + 1e-10)
            and np.all(abs((p-targets)**2-(q-targets)**2)
                       <= bound*abs(p+q-2*targets) + 1e-10), "Vote or loss bound failed")

    def masses(w):
        return np.column_stack([w[:, donors == r].sum(1) for r in TRAIN])

    aggregate = np.minimum(masses(u), masses(v)).sum(1)
    return dict(retained=path_mean(common, ids), donor=path_mean(aggregate, ids),
                top10=path_mean(np.minimum(a["top"], b["top"]).sum(1), ids),
                top_change=path_mean(u.argmax(1) != v.argmax(1), ids),
                caps=a["caps"] + b["caps"])


def decision(pairs):
    for key, threshold in (("primary", .75), ("refined", .75), ("mesh60", .95), ("mesh120", .95)):
        row = pairs[key]["live"]
        if row["caps"] or any(row["retained"][r] < threshold for r in TEST):
            return "HONEST NULL"
    return "PASS"


def forecasting(scores):
    for k in ("60", "120"):
        arm = scores["h"+k]
        others = [scores["zero"], arm["direct"], arm["fixed"], scores["absent"+k]["live"]]
        if any(alt["force"][r] - arm["live"]["force"][r] <= MARGIN
               for r in TEST for alt in others):
            return "HONEST NULL"
    return "PASS"


def summarize(row):
    names = set(CELLS) | {"second_"+k for k in EXTRA}
    require(set(row["fits"]) == names and set(row["states"]) == set(CELLS), "Missing cells")
    expected = [[rid, i, d] for rid in TRAIN + TEST for i in row["selected"][rid] for d in (1, -1)]
    require(row["ids"] == expected and all(len(row["selected"][r]) == n for r, n in COUNTS.items())
            and len({tuple(t) for t in expected}) == 140, "Unmatched centers")
    path_ids = np.array([r for r, _, _ in expected])
    donors, ids = path_ids[:NREF], path_ids[NREF:]
    values = np.asarray(row["targets"])
    require(values.shape == (140, 2) and np.isfinite(values).all(), "Invalid labels")
    labels, target = values[:NREF], values[NREF:]
    cells, fits, arms = {}, {}, {}
    for key, fit in row["fits"].items():
        require(fit["seed"] == SEED + int(key.startswith("second_")), "Seed drift")
        fits[key] = {field: fit[field] for field in ("seed", "pr", "steps", "stop", "converged", "gradient")}
        cells[key] = fit["own"]
        arms[key] = key.removeprefix("second_")
        if key in CROSS:
            cells[key+"_cross"] = fit["cross"]
            arms[key+"_cross"] = CROSS[key]
    scores = {"zero": errors(np.zeros_like(target), target, ids)}
    caps = 0
    for key, cell in cells.items():
        scores[key] = {}
        for method in METHODS:
            v = cell[method]
            verify(v, labels, len(ids))
            caps += v["caps"]
            scores[key][method] = errors(np.array(v["pred"]), target, ids)
    pairs = {}
    for key, (left, right) in PAIRS.items():
        pairs[key] = {m: compare(cells[left][m], cells[right][m], labels, target, donors, ids)
                      for m in METHODS}
        k1, k2 = (np.asarray(row["states"][arms[x]])[..., 11] for x in (left, right))
        diff = abs(k1-k2)
        pairs[key]["query_k"] = path_mean(diff[NREF:].mean(1), ids)
        pairs[key]["max_k"] = float(diff[NREF:].max())
        if "_cross" not in left+right:
            pairs[key]["reference_k"] = float(diff[:NREF].mean())
    return dict(scores=scores, fits=fits, pairs=pairs, caps=caps, primary=decision(pairs),
                force_benefit=forecasting(scores), native_max_error=row["native_max_error"])

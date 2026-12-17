"""M3D-15. Score the nominal correction, prediction of changes and settling separately."""

import numpy as np

from .adapter import require
from .opposed_atlas import ARMS, METHODS
from .opposed_score import GROUPS, LIBRARIES, _parts
from .tension_score import MARGIN, metrics, vector

PRIMARY, UNCAL = "response/live/cal", "response/live/uncal"
MAGNITUDES = ("0.15", "0.25")
SIMPLE = ("constant", "linear")
CONTROLS = ("response/direct/cal", "response/fixed/cal", "response/matched/cal",
            "response/shuffled/cal", "static/live/cal", "base/live/cal")
MAPS = tuple(a+"/"+m for a in ARMS for m in METHODS)
EXPECTED = {name+s for name in MAPS for s in ("/cal", "/uncal")} | {
    *SIMPLE, "rotate1", "rotate2", "rotate3"}


def _values(k, t, b0):
    """Rows are minus/plus pairs within each magnitude, then grouped by molecule."""
    return dict(**_parts(k, t), change=(k-t-np.repeat(b0, 4)).reshape(8, 2))


def _pair_data(p, y):
    mse = np.mean((p["k"]-y["k"])**2, axis=1)
    mean_error = (p["m"]-y["m"])**2
    reversal_error = (p["d"]-y["d"])**2
    require(np.max(abs(mse-mean_error-reversal_error)) < 1e-12 and
            np.max(abs((p["k"]-y["k"])-(p["change"]-y["change"]))) < 1e-12,
            "Response decomposition changed")
    return dict(m=p["m"].tolist(), d=p["d"].tolist(), change=p["change"].ravel().tolist(),
                mean_mse=mean_error.tolist(), reversal_mse=reversal_error.tolist())


def _gates(overall, groups, magnitudes, caps):
    """Each test is local to a single reference library and electronic calculation."""
    best = overall[PRIMARY]

    def gain(scores):
        return scores[UNCAL]["k"]["rmse"]-scores[PRIMARY]["k"]["rmse"]

    calibration = dict(no_caps=caps == 0, overall=gain(overall) > MARGIN,
                       magnitudes=all(gain(r) > MARGIN for r in magnitudes.values()),
                       groups=all(gain(r) >= -MARGIN for r in groups.values()),
                       signs=best["k"]["correct"] >= overall[UNCAL]["k"]["correct"])

    def beats(methods):
        checks = dict(no_caps=caps == 0, both_signs=min(best["d"]["positive"],
                                                       best["d"]["negative"]) > 0)
        for key in methods:
            checks[key] = all(overall[key][v]["rmse"]-best[v]["rmse"] > MARGIN and
                              best[v]["correct"] >= overall[key][v]["correct"] for v in ("k", "d"))
        return checks

    out = {}
    for name, checks in (("calibration", calibration), ("prediction", beats(SIMPLE)),
                         ("settling", beats(CONTROLS))):
        out[name+"_checks"] = checks
        out[name] = "PASS" if all(checks.values()) else "HONEST NULL"
    return out


def _library(row, y, t, b0):
    require(set(row["pred"]) == EXPECTED, "Forecast set changed")
    pred = {key: _values(vector(v), t, b0) for key, v in row["pred"].items()}
    pairs = {key: _pair_data(p, y) for key, p in pred.items()}

    # Offset.lean uses nominal errors p0 - B0. Every shifted row retains its own tension.
    for key in MAPS:
        old, new = pred[key+"/uncal"], pred[key+"/cal"]
        anchor_error = vector(row["p0"][key], 4)-b0
        e0 = np.repeat(anchor_error, 2)
        old_error, new_error = old["k"]-y["k"], new["k"]-y["k"]
        gain = old_error**2-new_error**2
        require(np.max(abs(new_error-(old_error-e0[:, None]))) < 1e-12 and
                np.max(abs(gain-(2*old_error*e0[:, None]-e0[:, None]**2))) < 1e-12 and
                np.max(abs(new["d"]-old["d"])) < 1e-12 and
                np.max(abs(new["m"]-old["m"]+e0)) < 1e-12, "Nominal correction identity")
        pairs[key+"/cal"].update(nominal_error=anchor_error.tolist(), gain=gain.ravel().tolist())

    def scores(index):
        return {key: {v: metrics(p[v][index], y[v][index]) for v in y} for key, p in pred.items()}

    overall = scores(slice(None))
    groups = {g: scores(slice(i*2, i*2+2)) for i, g in enumerate(GROUPS)}
    magnitudes = {v: scores(slice(i, None, 2)) for i, v in enumerate(MAGNITUDES)}
    return dict(overall=overall, groups=groups, magnitudes=magnitudes, pairs=pairs,
                caps=int(row["caps"]), **_gates(overall, groups, magnitudes, row["caps"]))


def assess(rows, truth):
    """Each library uses the same 4 nominal observations and 16 straight tensions."""
    require(set(rows) == set(LIBRARIES), "Library drift")
    t = vector(rows["opposed"]["t"])
    b0 = vector(rows["opposed"]["b0"], 4)
    require(np.array_equal(rows["together"]["t"], t) and
            np.array_equal(rows["together"]["b0"], b0), "Starting measurement or tension changed")
    k = vector(truth)
    y = _values(k, t, b0)
    return dict(truth=k.tolist(), t=t.tolist(), b0=b0.tolist(), m=y["m"].tolist(),
                d=y["d"].tolist(), change=y["change"].ravel().tolist(),
                libraries={key: _library(rows[key], y, t, b0) for key in LIBRARIES})

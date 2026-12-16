"""M3D-13. Compute vote limits before measurement and score equal-size libraries."""

import numpy as np

from .adapter import require
from .readout import EFFECTIVE
from .tension_score import CONTROLS, DEADBAND, MARGIN, PRIMARY, RAW, metrics, vector

LIBRARIES = ("original", "compressed", "stretched", "wide")
GROUPS = ("FCN", "FCO", "HCC", "NNH")
SCALES = (.90, .96, 1., 1.08)
C = 1 / (EFFECTIVE - 1e-8)


def _ceiling(b):
    """Return a dual upper bound and a matching feasible convex vote."""
    peak = b.max()
    tied = b == peak
    if tied.sum() >= EFFECTIVE:
        w = tied / tied.sum()
        bound = peak
    else:
        # Rescale to [-1, 0]. At h=-2, the largest normalized weight
        # is at most 2/25 < C. Raising h concentrates mass on the maxima.
        span = peak - b.min()
        z = (b - peak) / span
        lo, hi = -2., 0.
        for _ in range(64):
            h = (lo + hi) / 2
            v = np.maximum(z - h, 0.)
            trial = v / v.sum()
            if trial @ trial <= C:
                lo = h
            else:
                hi = h
        v = np.maximum(z - lo, 0.)
        w = v / v.sum()
        bound = peak + span * (lo + np.sqrt(C) * np.linalg.norm(v))
    require(w.min() >= 0 and abs(w.sum() - 1) < 1e-12 and w @ w <= C
            and -1e-12 <= bound - w @ b <= 1e-8, "Vote bound lacks a matching witness")
    return float(bound), w.tolist()


def interval(b, tq):
    """Relax the particular map to all convex votes at or below its concentration."""
    b, tq = vector(b, 25), vector(tq)
    hi, high_vote = _ceiling(b)
    neg_lo, low_vote = _ceiling(-b)
    return dict(min_b=float(b.min()), max_b=float(b.max()), lo_b=-neg_lo, hi_b=hi,
                lower=(tq - neg_lo - 1e-12).tolist(), upper=(tq + hi + 1e-12).tolist(),
                lo_witness=low_vote, hi_witness=high_vote)


def _library(row, y):
    p = {key: vector(v) for key, v in row["pred"].items()}
    require({PRIMARY, RAW, *CONTROLS} <= p.keys(), "Missing forecast")
    lo, hi = (vector(row["interval"][key]) for key in ("lower", "upper"))
    require(np.all((lo <= p[PRIMARY]) & (p[PRIMARY] <= hi)), "Forecast outside vote limits")
    impossible = ((y < -DEADBAND) & (lo >= -DEADBAND)) | ((y > DEADBAND) & (hi <= DEADBAND))
    floor = np.abs(y - np.clip(y, lo, hi))

    def scores(indices):
        return {key: metrics(v[indices], y[indices]) for key, v in p.items()}

    return dict(overall=scores(slice(None)), caps=int(row["caps"]),
                groups={g: scores(slice(4*i, 4*i+4)) for i, g in enumerate(GROUPS)},
                scales={str(round(100*s)): scores(slice(i, None, 4)) for i, s in enumerate(SCALES)},
                floor=float(np.mean(floor**2)**.5), distance=floor.tolist(),
                outside=np.flatnonzero(floor > 0).tolist(),
                impossible=np.flatnonzero(impossible).tolist())


def _change(rows, y):
    """Replace resistances first, then move votes. Positive gain means less squared error."""
    old = vector(rows["original"]["pred"][PRIMARY])
    mid = vector(rows["wide"]["pred"]["substitute"])
    wide = vector(rows["wide"]["pred"][PRIMARY])
    replacement, redistribution = mid - old, wide - mid
    delta = replacement + redistribution
    gain = (y - old)**2 - (y - wide)**2
    require(np.max(abs(wide - old - delta)) < 1e-12 and
            np.max(abs(gain - delta * (2 * (y - old) - delta))) < 1e-12,
            "Forecast change or squared error mismatch")
    return dict(replacement=replacement.tolist(), redistribution=redistribution.tolist(),
                gain=gain.tolist(), replacement_gain=((y - old)**2 - (y - mid)**2).tolist(),
                redistribution_gain=((y - mid)**2 - (y - wide)**2).tolist())


def assess(rows, truth):
    """Queries in composition order, then design scale. All four groups have equal size."""
    y = vector(truth)
    require(set(rows) == set(LIBRARIES), "Library drift")
    libraries = {key: _library(rows[key], y) for key in LIBRARIES}
    caps = sum(row["caps"] for row in libraries.values())
    old, wide = libraries["original"], libraries["wide"]
    a, b = old["overall"][PRIMARY], wide["overall"][PRIMARY]
    pairs = [(old["groups"][g][PRIMARY], wide["groups"][g][PRIMARY]) for g in GROUPS]
    coverage = dict(
        no_caps=caps == 0, overall=a["rmse"] - b["rmse"] > MARGIN,
        compressed=old["scales"]["90"][PRIMARY]["rmse"] -
                   wide["scales"]["90"][PRIMARY]["rmse"] > MARGIN,
        floor=old["floor"] - wide["floor"] > MARGIN,
        group_error=all(after["rmse"] - before["rmse"] <= MARGIN for before, after in pairs),
        group_signs=all(after["correct"] >= before["correct"] for before, after in pairs),
        false_alarms=b["false_alarms"] <= a["false_alarms"])
    settling = dict(no_caps=caps == 0, both_signs=min(b["positive"], b["negative"]) > 0)
    for key in CONTROLS:
        settling[key] = (all(row[key]["rmse"] - row[PRIMARY]["rmse"] > MARGIN
                             for row in wide["groups"].values())
                         and b["correct"] >= wide["overall"][key]["correct"])
    return dict(coverage="PASS" if all(coverage.values()) else "HONEST NULL",
                settling="PASS" if all(settling.values()) else "HONEST NULL",
                coverage_checks=coverage, settling_checks=settling, libraries=libraries,
                change=_change(rows, y), truth=y.tolist(), caps=caps)

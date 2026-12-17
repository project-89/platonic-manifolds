"""M3D-14. Score held-out bends and the signed effect of exchanging bond lengths."""

import numpy as np

from .adapter import require
from .spread_score import GROUPS
from .tension_score import (CONTROLS as BASELINES, DEADBAND, MARGIN, PRIMARY, RAW,
                            metrics, vector)

LIBRARIES = ("together", "opposed")
CONTROLS = (*BASELINES, "response/matched/split")
MAGNITUDES = ("0.10", "0.20")


def _parts(k, t):
    """Rows are (minus, plus). Subtract the corresponding tension before pairing."""
    b = (k-t).reshape(-1, 2)
    return dict(k=k.reshape(-1, 2), m=b.mean(axis=1), d=(b[:, 1]-b[:, 0])/2)


def _pairs(p, y, t):
    """Check the local Lean identities per pair. Swap only B, leaving T in place."""
    t = t.reshape(-1, 2)
    swap = t + (p["k"]-t)[:, ::-1]
    mse = np.mean((p["k"]-y["k"])**2, axis=1)
    gain = np.mean((swap-y["k"])**2, axis=1) - mse
    mean_error = (p["m"]-y["m"])**2
    require(np.max(abs(mse-mean_error-(p["d"]-y["d"])**2)) < 1e-12 and
            np.max(abs(gain-4*p["d"]*y["d"])) < 1e-12, "Paired response identity")
    # The zero-D ablation retains the forecast mean of each pair.
    return dict(m=p["m"].tolist(), d=p["d"].tolist(), swap_gain=gain.tolist(),
                swap_k=metrics(swap, y["k"]), swap_d=metrics(-p["d"], y["d"]),
                zero_d_k_rmse=float(np.sqrt(np.mean(mean_error+y["d"]**2))))


def _library(row, y, t, zero_d):
    require({PRIMARY, RAW, *CONTROLS} <= row["pred"].keys(), "Missing forecast")
    pred = {key: _parts(vector(values), t) for key, values in row["pred"].items()}
    lo, hi = (vector(row["interval"][key]) for key in ("lower", "upper"))
    k, forecast = y["k"].ravel(), pred[PRIMARY]["k"].ravel()
    require(np.all((lo <= forecast) & (forecast <= hi)), "Forecast outside vote limits")
    impossible = ((k < -DEADBAND) & (lo >= -DEADBAND)) | ((k > DEADBAND) & (hi <= DEADBAND))
    gap = np.abs(k - np.clip(k, lo, hi))

    def scores(index):
        return {key: {name: metrics(p[name][index], y[name][index]) for name in y}
                for key, p in pred.items()}

    overall = scores(slice(None))
    groups = {g: scores(slice(2*i, 2*i+2)) for i, g in enumerate(GROUPS)}
    magnitudes = {v: scores(slice(i, None, 2)) for i, v in enumerate(MAGNITUDES)}
    displacements = {}
    for i, value in enumerate(MAGNITUDES):
        for j, sign in enumerate(("-", "+")):
            displacements[sign+value] = {
                key: metrics(p["k"][i::2, j], y["k"][i::2, j]) for key, p in pred.items()}
    return dict(overall=overall, groups=groups, magnitudes=magnitudes, displacements=displacements,
                pairs={key: _pairs(p, y, t) for key, p in pred.items()},
                beats_zero_d=zero_d["rmse"] - overall[PRIMARY]["d"]["rmse"] > MARGIN,
                caps=int(row["caps"]), floor=float(np.sqrt(np.mean(gap**2))), distance=gap.tolist(),
                outside=np.flatnonzero(gap > 0).tolist(), impossible=np.flatnonzero(impossible).tolist())


def assess(rows, truth):
    """Score 4 groups × 2 magnitudes × 2 signs, with equal weight on each row.

    Each library's overall, group and magnitude scores map method to k, m, d
    metrics. Its pairs contain the corresponding mean and signed half-change
    forecasts plus swap diagnostics. Signed displacement scores concern k only.
    """
    require(set(rows) == set(LIBRARIES), "Library drift")
    t = vector(rows["together"]["pred"]["tension"])
    require(np.array_equal(t, rows["opposed"]["pred"]["tension"]), "Tension mismatch")
    k = vector(truth)
    y = _parts(k, t)
    zero_d = metrics(np.zeros_like(y["d"]), y["d"])
    libraries = {key: _library(rows[key], y, t, zero_d) for key in LIBRARIES}
    caps = sum(r["caps"] for r in libraries.values())
    together, opposed = (libraries[key] for key in LIBRARIES)
    a, b = together["overall"][PRIMARY], opposed["overall"][PRIMARY]
    common = dict(no_caps=caps == 0, both_signs=min(zero_d["positive"], zero_d["negative"]) > 0)
    coverage = dict(**common, k=a["k"]["rmse"]-b["k"]["rmse"] > MARGIN,
                    d=a["d"]["rmse"]-b["d"]["rmse"] > MARGIN,
                    zero_d=opposed["beats_zero_d"], k_signs=b["k"]["correct"] >= a["k"]["correct"],
                    d_signs=b["d"]["correct"] >= a["d"]["correct"],
                    group_error=all(opposed["groups"][g][PRIMARY]["k"]["rmse"] -
                                    together["groups"][g][PRIMARY]["k"]["rmse"] <= MARGIN
                                    for g in GROUPS))
    settling = common.copy()
    for key in CONTROLS:
        baseline = opposed["overall"][key]
        settling[key] = all(baseline[v]["rmse"]-b[v]["rmse"] > MARGIN and
                            b[v]["correct"] >= baseline[v]["correct"] for v in ("k", "d"))
    return dict(coverage="PASS" if all(coverage.values()) else "HONEST NULL",
                settling="PASS" if all(settling.values()) else "HONEST NULL",
                coverage_checks=coverage, settling_checks=settling, libraries=libraries,
                truth=k.tolist(), t=t.tolist(), m=y["m"].tolist(), d=y["d"].tolist(),
                zero_d=zero_d, caps=caps)

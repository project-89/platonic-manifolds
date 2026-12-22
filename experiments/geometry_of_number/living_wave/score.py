"""Locked paired decisions. One independent pulse/device draw per statistical unit."""
from math import comb
import numpy as np

from source import NOISE, QUIET

MARGIN = .02
RIVALS = ("frozen", "stop", "rational", "elastic", "kalman", "zero")
SPATIAL = ("uniform", "shuffle", "mean_path")
PLANNED = ([("live", b) for b in RIVALS + SPATIAL +
            ("cut", "frozen_match", "rational_match", "tangent", "reset")]
           + [("cut", b) for b in ("frozen_match", "reset", "cut_uniform", "cut_shuffle")]
           + [("stop", "frozen")])


def loss(y, truth):
    if y.shape != truth.shape or y.ndim != 2 or y.shape[1] != QUIET:
        raise ValueError("One full trace per device required")
    err = np.mean((y-truth)**2, axis=1) / (np.mean(truth**2, axis=1) + NOISE**2)
    if not np.isfinite(err).all():
        raise FloatingPointError("Nonfinite score")
    return err


def paired(a, b):
    # Treat near ties as unsuccessful for *both* one-sided practical claims.
    wins = int(np.sum(a < (1-MARGIN)*b))
    losses = int(np.sum(b < (1-MARGIN)*a))
    n = len(a)
    p = min(1., 2*sum(comb(n, i) for i in range(max(wins, losses), n+1))/2**n)
    return dict(wins=wins, losses=losses, ties=n-wins-losses, p=p,
                delta=float(np.mean(b-a)), mean_a=float(a.mean()), mean_b=float(b.mean()))


def holm(rows):
    running = 0.
    for j, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        running = min(1., max(running, (len(rows)-j)*row["p"]))
        row["p_holm"] = running
        row["result"] = "unresolved"
        if running <= .05:
            if row["wins"] > row["losses"] and row["mean_a"] < (1-MARGIN)*row["mean_b"]:
                row["result"] = "first"
            if row["losses"] > row["wins"] and row["mean_b"] < (1-MARGIN)*row["mean_a"]:
                row["result"] = "second"


def summarize(truth, forecasts, rows):
    if len(rows) != len(truth) or not len(rows):
        raise ValueError("Count mismatch")
    rms = np.sqrt(np.mean(truth**2, axis=1))
    if np.median(rms) <= 4*NOISE:
        raise ValueError("Inadequate ring-down signal, retain all histories")
    if not np.array_equal(forecasts["live"], forecasts["restore"]):
        raise ValueError("Restoration mismatch")
    strong = np.array([r["amplitude"] == .48 for r in rows])
    arms, scores = {}, {}
    for name, pred in sorted(forecasts.items()):
        err = scores[name] = loss(pred, truth)
        raw = (pred-truth)**2
        arms[name] = dict(mean=float(err.mean()), median=float(np.median(err)),
                          rms_error=float(np.sqrt(raw.mean())),
                          rms_ratio=float(np.linalg.norm(pred)/np.linalg.norm(truth)),
                          weak=float(err[~strong].mean()), strong=float(err[strong].mean()),
                          thirds=[float(np.sqrt(x.mean())) for x in np.split(raw, 3, axis=1)])
    pairs = {a+"__"+b: paired(scores[a], scores[b]) for a, b in PLANNED}
    holm(list(pairs.values()))

    def beats(a, names):
        return all(pairs[a+"__"+b]["result"] == "first" for b in names)

    gates = dict(rivals=beats("live", RIVALS),
                 ongoing=beats("live", ("cut",)),
                 spatial=beats("live", SPATIAL),
                 matched=beats("live", ("frozen_match", "rational_match", "tangent", "reset")),
                 written_memory=(beats("cut", ("frozen_match", "reset", "cut_uniform", "cut_shuffle"))
                                 and beats("stop", ("frozen",))))
    passed = all(gates[g] for g in ("rivals", "ongoing", "spatial", "matched"))
    return dict(verdict="PASS" if passed else "HONEST NULL", gates=gates, arms=arms,
                pairs=pairs, n=len(rows), strong=int(strong.sum()),
                median_target_rms=float(np.median(rms)),
                below_noise=int((rms <= NOISE).sum()),
                counts_by_site={str(i): sum(r["site"] == i for r in rows) for i in (0,2,4,6)})

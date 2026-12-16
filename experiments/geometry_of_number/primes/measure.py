"""The physical instrument receives only anonymous signed incidence."""
import numpy as np

from ..living.evaluate import derivative, health, healthy, maxabs, spectral
from ..living.study import EPS, impulses
from ..living.worlds import projector
from .reader import read


ARMS = ("live", "fixed", "strong", "matched")
TIMES = np.array([0., .25, 2.])
SIGMA = 2e-5


def simulate(B):
    return impulses(B, TIMES)


def predict(B, traces, noise):
    """Use one common pair of fresh read errors per delay across all arms."""
    readings = {}
    clean = {}
    for arm in ARMS:
        coarse, _, _ = derivative(traces[arm+"_x"])
        clean[arm] = coarse[-1]
        for i, name in [(1, arm+"_early"), (2, arm)]:
            plus, minus = noise[i-1]
            error = SIGMA * (plus-minus) / (2*EPS[0])
            readings[name] = read(coarse[i] + error)
        if arm == "live":
            readings["clean"] = read(clean[arm])
            readings["stress"] = read(clean[arm] + 10*error)
            readings["unfiltered"] = read(clean[arm] + error, filtered=False)
    # These controls use visible facts directly, with no access to measurements.
    Q, nullity, gap = projector(B)
    readings["direct"] = read(Q)
    absent = np.flatnonzero((B >= 0).all(axis=0)).tolist()
    perturbations = SIGMA * (noise[:, 0] - noise[:, 1]) / (2*EPS[0])
    return readings, absent, dict(nullity=nullity, gap=gap,
                                  noise_norm=float(np.linalg.norm(perturbations, 2, axis=(1, 2)).max()),
                                  conserved_gap=float(np.linalg.norm(Q @ clean["live"] - Q, 2)),
                                  endpoint_gap=maxabs(clean["live"] - Q),
                                  paired_gap=maxabs(clean["live"] - clean["matched"]))


def instrument(B, data):
    checks = health(data, ARMS)
    exact_error, half_gap, slopes = [], [], {}
    for arm in ARMS:
        coarse, fine, slopes[arm] = derivative(data[arm+"_x"])
        reference = spectral(B, data[arm+"_tau"][:, 0])
        exact_error.append(maxabs(slopes[arm] - reference))
        half_gap.append(maxabs(coarse - fine))
    jump = data["live_F"][0, 1:] - data["live_F"][0, 0]
    checks.update(kick_min=float(jump.min()), kick_max=float(jump.max()),
                  tangent_gap=max(exact_error), halving_gap=max(half_gap),
                  matched_gap=maxabs(slopes["live"] - slopes["matched"]),
                  clock_gap=maxabs(data["live_tau"][:, 0] - data["matched_tau"][:, 0]),
                  quiet=max(maxabs(data[a+"_x"][:, 0]) for a in ARMS),
                  angle=max(maxabs(data[a+"_x"]) for a in ARMS),
                  frozen=max(maxabs(data[a+"_k"] - data[a+"_k"][0]) for a in ARMS[1:]),
                  live_min_gain=float((data["live_k"][-1] - data["live_k"][0]).min()),
                  pull=float(data["live_tau"][-1, 0]),
                  steps={a: int(data[a+"_steps"][-1]) for a in ARMS},
                  trajectories_per_arm=len(data["live_x"][0]))
    checks["valid"] = (healthy(checks) and checks["angle"] <= .021 and checks["quiet"] <= 1e-12
                       and checks["live_min_gain"] > .1 and checks["frozen"] == 0
                       and checks["tangent_gap"] <= 1e-5 and checks["halving_gap"] <= 1e-4
                       and checks["matched_gap"] <= 1e-5 and checks["clock_gap"] <= 1e-10)
    return checks

"""Noisy metrology on the archived signed turns. Only matrices reach the reader."""
import numpy as np
from scipy.optimize import lsq_linear

from ...living.study import require
from ...living.worlds import incidence, projector

# Standard deviation in microradians per sign, before subtraction.
LEVELS = (0, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 240, 320)
PATHS = 3
PHYSICAL = ("live", "fixed", "matched", "strong")
ARMS = (*PHYSICAL, "projector")
DOMAIN = 16121602


def signals(data):
    n = data["live_x"].shape[-1]
    out = {}
    for arm in PHYSICAL:
        phases = data[arm+"_x"][-1]
        out[arm] = (phases[1:n+1] - phases[n+1:2*n+1]).T / .04
    B = incidence(n, data["visible"])
    out["projector"], nullity, _ = projector(B)
    return out, nullity


def errors(seed, path, n):
    return np.random.default_rng([DOMAIN, seed, path]).standard_normal((2, n, n))


def observe(signal):
    """P1 thresholds. Recompute distances using BVLS to avoid the sparse NNLS issue."""
    U, s, _ = np.linalg.svd(signal, full_matrices=False)
    X = U[:, s >= .90]
    n, rank = X.shape
    info = dict(rank=rank, last=float(s[rank-1]) if rank else None,
                next=float(s[rank]) if rank < n else None, axes=[], counts=None)

    def stop(why):
        return dict(**info, reason=why)

    size = np.linalg.norm(X, axis=1)
    if size.min() <= 1e-8:
        return stop("silent")
    u = X / size[:, None]
    near = np.linalg.norm(u[:, None] - u[None, :], axis=2) <= .04
    if any(not np.all(near[g] == g) for g in near):
        return stop("angular overlap")
    groups = [np.flatnonzero(g) for g in np.unique(near, axis=0)]
    centers = np.stack([u[g].mean(axis=0) for g in groups])
    centers /= np.linalg.norm(centers, axis=1)[:, None]
    axes = []
    for i, g in enumerate(groups):
        if len(groups) > 1:
            others = np.delete(centers, i, axis=0).T
            fit = lsq_linear(others, centers[i], bounds=(0, np.inf), method="bvls", max_iter=20*n)
            if not fit.success:
                return stop("cone solver")
            if np.linalg.norm(others @ fit.x - centers[i]) <= .05:
                continue
        shortest = g[size[g] <= 1.1 * size[g].min()]
        if len(shortest) != 1:
            return stop("ambiguous scale")
        axes.append(int(shortest[0]))
    axes.sort()
    info["axes"] = axes
    if len(axes) != rank:
        return stop("axis count")

    G = X[axes]
    coef, _, found, sv = np.linalg.lstsq(G.T, X.T, rcond=1e-8)
    if found != rank:
        return stop("dependent")
    coef = coef.T
    nearest = np.rint(coef)
    relative = np.linalg.norm(X - nearest @ G, axis=1) / size
    gap = np.max(np.abs(coef - nearest), axis=1)
    valid = ((gap <= .2) & (relative <= .05) & (nearest.min(axis=1) >= 0)
             & (nearest.max(axis=1) > 0))
    info["counts"] = np.where(valid[:, None], nearest, -1).astype(int).tolist()
    # Save the unrounded estimate and diagnostics. No labels enter these operations.
    info.update(coef=coef.tolist(), relative=relative.tolist(), smin=float(sv[-1]))
    return stop("ok" if valid.all() else "rounding")


def sample(matrices, pair, level, arms=ARMS):
    change = level * 1e-6 * (pair[0] - pair[1]) / .04
    return dict(level=level, perturbation=float(np.linalg.norm(change, 2)),
                predictions={a: observe(matrices[a] + change) for a in arms})


def panel(data, seed):
    matrices, nullity = signals(data)
    n = len(matrices["live"])
    baseline = sample(matrices, np.zeros((2, n, n)), 0)
    paths = []
    for i in range(PATHS):
        z = errors(seed, i, n)
        paths.append(dict(path=i, normal=z.tolist(),
                          samples=[sample(matrices, z, level) for level in LEVELS[1:]]))
    return dict(seed=seed, nullity=nullity, clean=baseline, paths=paths)

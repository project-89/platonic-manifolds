"""External cone reader. Each row is a measured site. No product table or key."""
import numpy as np
from scipy.optimize import nnls


def decode(chart, rank):
    """Identify exposed directions, their smallest samples and integer weights.

    rank is the number of retained signal modes, or None for the raw control.
    Each -1 row is an abstention. No choices are made using a site index.
    """
    n = len(chart)
    lengths = np.linalg.norm(chart, axis=1)

    def failure(reason, axes=(), rays=()):
        return dict(axes=sorted(axes), rays=sorted(rays), reason=reason,
                    counts=np.full((n, len(axes)), -1, dtype=int))

    if lengths.min() <= 1e-8:
        return failure("silent")
    unit = chart / lengths[:, None]
    near = np.linalg.norm(unit[:, None] - unit[None, :], axis=2) <= .04
    # Accept only unambiguous cliques. No greedy tie-breaking by input order.
    if any(not np.all(near[row] == row) for row in near):
        return failure("angular overlap")
    groups = [np.flatnonzero(row) for row in np.unique(near, axis=0)]
    centers = np.stack([unit[g].mean(axis=0) for g in groups])
    centers /= np.linalg.norm(centers, axis=1)[:, None]
    axes, rays, ambiguous = [], [], False
    for i, group in enumerate(groups):
        if len(groups) > 1:
            try:
                _, distance = nnls(np.delete(centers, i, axis=0).T, centers[i],
                                   maxiter=20*n)
            except RuntimeError:
                return failure("cone solver")
            if distance <= .05:
                continue
        rays.extend(group.tolist())
        shortest = group[lengths[group] <= 1.1 * lengths[group].min()]
        if len(shortest) == 1:
            axes.append(int(shortest[0]))
        else:
            ambiguous = True

    if ambiguous:
        return failure("ambiguous scale", rays=rays)
    axes.sort()
    if not axes or (rank is not None and len(axes) != rank):
        return failure("axis count", axes, rays)
    generators = chart[axes].T
    coef, _, found, _ = np.linalg.lstsq(generators, chart.T, rcond=1e-8)
    if found != len(axes):
        return failure("dependent", axes, rays)
    nearest = np.rint(coef)
    relative = np.linalg.norm(generators @ nearest - chart.T, axis=0) / lengths
    valid = ((np.abs(nearest - coef).max(axis=0) <= .2) & (relative <= .05)
             & (nearest.min(axis=0) >= 0) & (nearest.max(axis=0) > 0))
    counts = np.where(valid[:, None], nearest.T, -1).astype(int)
    return dict(axes=axes, rays=sorted(rays), counts=counts,
                reason="ok" if valid.all() else "rounding")


def read(signal, filtered=True):
    """At finite delay, retain only near-undamped left singular directions."""
    if not filtered:
        return decode(signal, None)
    u, s, _ = np.linalg.svd(signal, full_matrices=False)
    keep = s >= .90
    rank = int(keep.sum())
    return dict(**decode(u[:, keep], rank), rank=rank, spectrum=s)

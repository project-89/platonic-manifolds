"""Account for movement and signed local cost drops in archived M3D-08 placements."""

import numpy as np
from scipy.special import i0e, i1e

from .adapter import require


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _dot(x, y):
    return np.sum(x * y, axis=-1)


def _check(x, y, message):
    require(np.allclose(x, y, atol=1e-10, rtol=0), message)


def mechanics(stages, z, gamma):
    """Return stage-by-query lists for one arm, using its already scaled gamma.

    Work is signed in local cost units. Distances are unit-sphere chords.
    Link contributions and initial tangent fields are in atlas pull units.
    Only link contributions accumulate across placement boundaries.
    """
    z = np.asarray(z, dtype=float)
    trace, edges, cost = (np.asarray([s[key] for s in stages], dtype=float)
                          for key in ("trace", "edges", "cost"))
    require(z.ndim == 2 and edges.ndim == 3, "Invalid anchor or link dimensions")
    n = edges.shape[1]
    require(edges.shape == (9, n, len(z)) and trace.shape == (9, 41, n, z.shape[1])
            and cost.shape == (9, 41, n)
            and all(a.size and np.isfinite(a).all() for a in (z, trace, edges, cost))
            and np.isfinite(gamma), "Invalid insertion trajectory")
    start, end = trace[:, 0], trace[:, -1]
    pull, cov = edges @ z, z.T @ z
    coef = gamma / (2 * len(z))

    def tangent(field):
        return _norm(field - _dot(field, start)[..., None] * start)

    _check(_norm(trace), 1., "Nonunit placement")
    _check(pull, _norm(pull)[..., None] * start, "Placement reset off pull")
    initial_tangent = tangent(pull)
    _check(initial_tangent, 0., "Initial tangential attraction")

    # The midpoint field integrates the quadratic cost exactly along each chord.
    delta = np.diff(trace, axis=1)
    attraction = _dot(delta, pull[:, None])
    crowding = -coef * _dot(delta, (trace[:, :-1] + trace[:, 1:]) @ cov)
    _check(attraction + crowding, -np.diff(cost, axis=1), "Step work drift")
    attraction, crowding = attraction.sum(axis=1), crowding.sum(axis=1)
    drop = cost[:, 0] - cost[:, -1]
    _check(attraction + crowding, drop, "Placement work drift")
    turn = _norm(end - start)
    _check(attraction, -0.5 * _norm(pull) * turn**2, "Attraction sign drift")

    # An outer update replaces the old endpoint with a new normalized start.
    reset = start - np.concatenate((start[:1], end[:-1]))
    shift = np.diff(start, axis=0, prepend=start[:1])
    _check(delta.sum(axis=1), end - start, "Inner displacement drift")
    _check(np.cumsum(reset + (end - start), axis=0), end - start[0], "Reset drift")

    # Stage t includes the link updates made after stages 0 through t-1.
    def cumulative(change):
        return np.concatenate((np.zeros_like(edges[:1]), change.cumsum(axis=0)))

    old = edges[:-1]
    growth = cumulative((end[:-1] @ z.T) * i1e(old) / i0e(old) / 8)
    maintenance = cumulative(-old / 100)
    _check(growth + maintenance, edges - edges[0], "Link update drift")
    growth, maintenance = growth @ z, maintenance @ z
    net = pull - pull[0]
    _check(growth + maintenance, net, "Pull update drift")

    rows = dict(attraction=attraction, crowding=crowding, drop=drop,
                inner_length=_norm(delta).sum(axis=1), turn=turn, reset=_norm(reset),
                shift=_norm(shift), growth=_norm(growth), maintenance=_norm(maintenance),
                net=_norm(net), initial_tangent=initial_tangent,
                initial_push=tangent(-2 * coef * (start @ cov)))
    require(all(np.isfinite(a).all() for a in rows.values()), "Nonfinite mechanics")
    return {key: a.tolist() for key, a in rows.items()}

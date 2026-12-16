"""Feasible scale intervals conditional on the supplied product-additive subspace."""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection

TOL = 1e-8


def polytope(z, clues):
    """Return distinct normalized extreme scores, one column per vertex.

    Each score is z @ w with mean 1, nonnegative entries and score[hi] >=
    score[lo] for each [lo, hi] clue. Require a strictly feasible interior.
    No axes, probes, target weights or numerical labels enter this calculation.
    """
    z = np.asarray(z, dtype=float)
    pairs = np.asarray(clues, dtype=int).reshape(-1, 2)
    if z.ndim != 2 or min(z.shape) == 0 or not np.isfinite(z).all():
        raise ValueError("Expected a finite, nonempty coordinate basis")
    if (pairs < 0).any() or (pairs >= len(z)).any():
        raise ValueError("Comparison ID outside table")
    low, high = pairs.T
    inequalities = np.vstack((z, z[high] - z[low]))

    # Eliminate the unit-mean constraint. Write w = origin + axes @ u.
    mean = z.mean(0)
    if np.linalg.norm(mean) < 1e-12:
        raise ValueError("No mean-one normalization")
    origin = mean / (mean @ mean)
    axes = null_space(mean[None, :])
    a, b = inequalities @ axes, inequalities @ origin
    norm = np.linalg.norm(a, axis=1)
    varying = norm > 1e-12
    if (b[~varying] <= 1e-12).any():
        raise ValueError("Strictly feasible scores required")
    a, b = a[varying] / norm[varying, None], b[varying] / norm[varying]

    d = axes.shape[1]
    if d == 0:
        return (z @ origin)[:, None]
    if d == 1:
        # Two generators leave just a segment in the normalized slice.
        lo = np.max(-b[a[:, 0] > 0])
        hi = np.min(b[a[:, 0] < 0])
        if hi - lo <= 1e-10:
            raise ValueError("No well-resolved interior")
        points = np.array([[lo], [hi]])
    else:
        # Largest inscribed ball for a @ u + b >= 0 with unit row normals.
        center = linprog(np.r_[np.zeros(d), -1.], A_ub=np.c_[-a, np.ones(len(a))],
                         b_ub=b, bounds=(None, None), method="highs")
        if not center.success:
            raise ValueError("Failed to find an interior point")
        c = center.x[:-1]
        slack = a @ c + b
        radius = slack.min()
        if radius <= 1e-10:
            raise ValueError("No well-resolved interior")
        # Translate and scale before intersecting. No random perturbations.
        hull = HalfspaceIntersection(np.c_[-a, -slack / radius], np.zeros(d),
                                     qhull_options="C-1e-11")
        points = c + radius * hull.intersections

    values = z @ (origin[:, None] + axes @ points.T)
    if (not np.isfinite(values).all() or np.min(values) < -TOL or
            np.any(values[high] < values[low] - TOL) or
            np.max(np.abs(values.mean(0) - 1)) > TOL):
        raise ValueError("Invalid extreme scores")
    # Coincident planes/degenerate vertices can produce repeated intersections.
    keep = []
    for j, score in enumerate(values.T):
        if all(np.max(np.abs(score - values[:, k])) > TOL for k in keep):
            keep.append(j)
    return values[:, keep]

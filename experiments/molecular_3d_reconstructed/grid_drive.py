"""Batched endpoint replay of the native living bonds on supplied prefix grids."""

import numpy as np

from .adapter import require
from .native_paths import NUC_SEED, SUBSTEPS, _rate


def integrate_batch(grids, drives, starts):
    """Return final couplings for independent increasing grids at tau=500."""
    n = len(grids)
    out = np.array(starts, dtype=float, copy=True)
    require(n > 0 and len(drives) == n and out.shape == (n, 2)
            and np.isfinite(out).all(), "Invalid CLR batch or starts")
    grids = [np.asarray(s, dtype=float) for s in grids]
    require(all(s.ndim == 1 and s.size and np.isfinite(s).all()
                and np.all(np.diff(s) > 0) for s in grids), "Invalid CLR grids")

    width = max(s.size for s in grids)
    steps = np.zeros((width - 1, n))
    alignment = np.zeros((width, n, 2))
    for row, (s, c) in enumerate(zip(grids, drives)):
        c = np.asarray(c, dtype=float)
        require(c.shape == (s.size, 2) and np.isfinite(c).all(), "Invalid CLR drive")
        steps[:s.size - 1, row] = 500 * np.diff(s) / SUBSTEPS
        alignment[:s.size, row] = c

    for i, durations in enumerate(steps):
        # Completed rows must skip even the external nucleation and positivity rules.
        active = durations > 0
        dt = durations[active, None]
        k = out[active]
        start = alignment[i, active]
        dc = (alignment[i + 1, active] - start) / SUBSTEPS
        for j in range(SUBSTEPS):
            a = start + j * dc
            mid, b = a + 0.5 * dc, a + dc
            above = (a > 2/3) | (mid > 2/3) | (b > 2/3)
            k = np.where(above & (k < NUC_SEED), NUC_SEED, k)
            k1 = _rate(k, a)
            k2 = _rate(np.maximum(0, k + 0.5 * dt * k1), mid)
            k3 = _rate(np.maximum(0, k + 0.5 * dt * k2), mid)
            k4 = _rate(np.maximum(0, k + dt * k3), b)
            k = np.maximum(0, k + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4))
        require(np.isfinite(k).all(), "Nonfinite CLR trajectory")
        out[active] = k
    return out

"""Probe two answer channels per profile with equal and opposite fixed drives."""
import numpy as np

from ..living import flow
from ..living.study import require

TIMES = np.array([0., 1/16, 1/4])
HIGH = 0.9


def simulate(laws, targets, eta, refine=1):
    """Each possible world has six free profile bonds and one driver bond.

    In each independent copy the target pair is free, like the other pairs.
    Only the two added sources are clamped. Their initial displacement supplies
    external work. With the sources stationary there is no further clamp work.
    """
    laws, targets = np.asarray(laws), np.asarray(targets)
    require(laws.ndim == 3 and laws.shape[2] == 6 and laws.size > 0
            and ((laws == 0) | (laws == 1)).all(), "six binary profile replies")
    batch, count, _ = laws.shape
    require(targets.shape == (batch,) and np.issubdtype(targets.dtype, np.integer)
            and ((targets >= 0) & (targets < 6)).all(), "target addresses")
    require(eta in (0, 1) and refine in (1, 2), "pulse mode")

    # Local addresses 0..11 are free no/yes pairs, 12..13 are drives.
    # A world follows its own answer about the target, never the hidden truth.
    row = np.arange(batch)
    start = row*(14+count)
    pairs = 2*np.arange(6) + laws
    drive = 12 + laws[row, :, targets.astype(np.intp)]
    u = (start[:, None, None] + np.concatenate((pairs, drive[:, :, None]), axis=2)).ravel()
    v = np.repeat(start[:, None] + 14 + np.arange(count), 7)
    fixed = start[:, None] + np.array([12, 13])
    n = batch*(14+count)
    state = np.zeros(n+len(u))
    state[fixed] = [-HIGH, HIGH]
    state[n:] = 1.

    def rhs(s):
        k = s[n:]
        require((k > 0).all(), "nonpositive active bond")
        delta = s[v]-s[u]
        torque = k*np.sin(delta)
        ds = np.zeros_like(s)
        ds[:n] = (np.bincount(u, weights=torque, minlength=n)
                  - np.bincount(v, weights=torque, minlength=n))
        ds[fixed] = 0.
        if eta:
            ds[n:] = flow._ratio(k)*np.cos(delta) - k/4
        return ds

    def capital(s):
        k = s[n:]
        free = k*np.cos(s[v]-s[u])
        if eta:
            for i in range(0, len(k), 16384):
                width = k[i:i+16384]-1.
                grid = 1.+width[:, None]*flow._nodes
                free[i:i+16384] -= width*(flow._slope(grid, 8.)*flow._weights).sum(axis=1)
        return free.reshape(batch, count*7).sum(axis=1)

    ticks = (256*refine*TIMES).astype(int)
    dt = 1./(256*refine)
    phases = np.empty((len(ticks), batch, 14+count))
    bonds = np.empty((len(ticks), batch, count, 7))
    values = np.empty((len(ticks), batch))
    step = 0
    for i, stop in enumerate(ticks):
        while step < stop:
            a = rhs(state)
            b = rhs(state+0.5*dt*a)
            c = rhs(state+0.5*dt*b)
            d = rhs(state+dt*c)
            state += (dt/6)*(a+2*b+2*c+d)
            step += 1
        require(np.isfinite(state).all() and (state[n:] > 0).all(), "pulse state")
        phases[i] = state[:n].reshape(batch, 14+count)
        bonds[i] = state[n:].reshape(batch, count, 7)
        values[i] = capital(state)

    require(np.isfinite(values).all() and (np.diff(values, axis=0) >= -1e-9).all(),
            "free capital at checkpoints")
    if eta:
        require((np.abs(state[n:]-1.) > 1e-6).all(), "missing bond motion")
    else:
        require((bonds == 1.).all(), "frozen bonds changed")
    return dict(times=TIMES.copy(), profiles=phases[:, :, :12].reshape(len(ticks), batch, 6, 2),
                worlds=phases[:, :, 14:], bonds=bonds, capital=values,
                clamp_work=values[0]-7*count)

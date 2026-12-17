"""Response of an externally clamped profile in a bipartite oscillator network."""
import numpy as np

from ..living import flow
from ..living.study import require

TIMES = np.array([0., 1/16, 1/4, 1., 4.])
HIGH = 0.9


def simulate(graph, target, eta, refine=1):
    """Integrate all active edges together. Missing edges have no maintenance cost.

    The pulse changes free capital once, at t=0. Holding each target fixed
    gives zero subsequent displacement there. Each batch row is independent.
    """
    graph, target = np.asarray(graph), np.asarray(target)
    require(graph.ndim == 3 and graph.shape[1:] == (13, 4) and len(graph) > 0
            and ((graph == 0) | (graph == 1)).all(), "binary profile-world graph")
    batch = len(graph)
    require(target.shape == (batch,) and np.issubdtype(target.dtype, np.integer)
            and ((0 <= target) & (target < 13)).all(), "target addresses")
    require(eta in (0, 1) and refine in (1, 2), "pulse mode")

    # Flatten the disjoint copies so that only active bonds enter the Bessel law.
    row, p, w = np.nonzero(graph)
    n = batch * 17
    u, v = 17*row+p, 17*row+13+w
    clamp = 17*np.arange(batch)+target.astype(np.intp)
    state = np.zeros(n+len(row))
    state[clamp] = HIGH
    state[n:] = 1.

    def rhs(s):
        k = s[n:]
        require((k > 0).all(), "nonpositive active bond")
        delta = s[v]-s[u]
        torque = k*np.sin(delta)
        ds = np.zeros_like(s)
        ds[:n] = (np.bincount(u, weights=torque, minlength=n)
                  - np.bincount(v, weights=torque, minlength=n))
        ds[clamp] = 0.
        if eta:
            ds[n:] = flow._ratio(k)*np.cos(delta) - k/4
        return ds

    def capital(s):
        k = s[n:]
        width = k-1.
        cost = width*(flow._slope(1.+width[:, None]*flow._nodes, 8.)*flow._weights).sum(axis=1)
        free = k*np.cos(s[v]-s[u])-cost
        return np.bincount(row, weights=free, minlength=batch)

    ticks = (128*refine*TIMES).astype(int)
    dt = 1./(128*refine)
    phases = np.empty((len(ticks), batch, 17))
    bonds = np.zeros((len(ticks), batch, 13, 4))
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
        phases[i] = state[:n].reshape(batch, 17)
        bonds[i, row, p, w] = state[n:]
        values[i] = capital(state)

    require(np.isfinite(values).all() and (np.diff(values, axis=0) >= -1e-9).all(),
            "free capital at checkpoints")
    if eta:
        require((np.abs(state[n:]-1.) > 1e-6).all(), "missing bond motion")
    else:
        require((bonds == graph[None]).all(), "frozen bonds changed")
    return dict(times=TIMES.copy(), profiles=phases[:, :, :13], worlds=phases[:, :, 13:],
                bonds=bonds, capital=values, clamp_work=values[0]-graph.sum(axis=(1, 2)))

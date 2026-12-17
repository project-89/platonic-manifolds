"""External probes on identical event oscillators with clamped site phases."""
from itertools import combinations, product

import numpy as np

from ..living.flow import _ratio, _slope
from ..living.study import require

HIGH = .9
DETECT = 1e-7
INPUTS = np.array(list(product((0, 1), repeat=3)))
CODE = np.array([4, 2, 1])


def rhs(state, phase, eta):
    k = state[:, 1:]
    require(k.min() > 0, "positive bonds")
    delta = phase-state[:, :1]
    return np.column_stack(((k*np.sin(delta)).sum(axis=1),
                            eta*(_ratio(k)*np.cos(delta)-k/4)))


def capital(states):
    k = states[..., 1:]
    x, w = np.polynomial.legendre.leggauss(32)
    cost = .5*(k-1)*(_slope(1+.5*(k[..., None]-1)*(1+x), 8.)@w)
    return (k*np.cos(HIGH*INPUTS-states[..., :1])-cost).sum(axis=-1)


def simulate(eta, steps):
    phase = HIGH*INPUTS
    state = np.ones((len(INPUTS), 4))
    state[:, 0] = 0.
    history = [state]
    dt = .5/steps
    for _ in range(steps):
        a = rhs(state, phase, eta)
        b = rhs(state+dt*a/2, phase, eta)
        c = rhs(state+dt*b/2, phase, eta)
        d = rhs(state+dt*c, phase, eta)
        state = state + dt/6*(a+2*b+2*c+d)
        history.append(state)
    states = np.stack(history)
    # Release torques at each site from one event. K is symmetric.
    force = state[:, 1:]*np.sin(state[:, :1]-phase)
    return dict(states=states, force=force, capital=capital(states),
                clamp_work=capital(states[:1])[0]-3.)


def signal(values, live):
    state = values["states"]
    require(np.all(np.isfinite(state)) and state[..., 1:].min() > 0, "trajectory")
    motion = np.max(np.abs(state[-1, :, 1:]-1.), axis=1)
    require(np.all(motion > 1e-6) if live else np.all(state[..., 1:] == 1.), "bond motion")
    require(np.array_equal(values["capital"], capital(state)), "capital")
    inc = np.diff(values["capital"], axis=0)
    require(inc.min() >= -1e-9, "capital loss")
    g = []
    for j in range(3):
        replies = values["force"][(INPUTS.sum(axis=1)[:, None] == j) & (INPUTS == 0)]
        require(np.ptp(replies) < 1e-12, "different response within one class")
        g.append(float(replies[0]))
    single = g[1]-g[0]
    mixed = g[2]-2*g[1]+g[0]
    require(min(abs(single), abs(mixed)) > 1e-5, "sensor floor")
    return dict(g=g, single=single, mixed=mixed, min_increment=float(inc.min()),
                min_movement=float(motion.min()), max_movement=float(motion.max()))


def measure(n, events, force, gains):
    """Construct pulse effects by exact class superposition, then check raw release sums."""
    pulse = np.zeros((n, n))
    mixed = np.zeros((n, n, n))
    for i, j, k in ((0,1,2), (1,2,0), (2,0,1)):
        a, b, c = events[:, [i,j,k]].T
        for u, v in ((a,b), (b,a)):
            np.add.at(pulse, (u, v), gains["single"])
            np.add.at(mixed, (u, v, c), gains["mixed"])

    # Every distinct boundary pattern was integrated. Gather the actual signed forces.
    def release(*clamps):
        bits = np.isin(events, clamps)
        torques = force[bits@CODE]
        return np.bincount(events.ravel(), weights=torques.ravel(), minlength=n)

    silent = release()
    deviations = []
    for a, b in list(combinations(range(n), 2))[:32]:
        first, second = release(a), release(b)
        actual = release(a, b)-first-second+silent
        keep = (np.arange(n) != a) & (np.arange(n) != b)
        deviations.append([np.max(np.abs((actual-mixed[a,b])[keep])),
                           np.max(np.abs((first-silent-pulse[a])[keep])),
                           np.max(np.abs((second-silent-pulse[b])[keep]))])
    require(np.max(deviations) < 1e-10, "class superposition")
    return pulse, mixed, np.array(deviations)


def recover(mixed):
    """Read only response magnitudes, without seeing input rows, coordinates or role labels."""
    hits = np.abs(mixed) > DETECT
    counts = hits.sum(axis=2)
    require(np.max(counts) <= 1, "nonlinear hypergraph")
    return np.where(counts, hits.argmax(axis=2), -1).astype(np.int16)

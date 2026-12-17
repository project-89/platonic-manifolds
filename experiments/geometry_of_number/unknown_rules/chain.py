"""Signed angle transports with a positive clamped source. No product shortcut."""
from itertools import product
import numpy as np

from ..living import flow
from ..living.study import require

TIMES = np.array([0., .25, .5, 1.])
MODES = {"live": (1, 128), "frozen": (0, 128), "fine": (1, 256)}
HIGH = .9
TOL = 1e-7


def address(bits):
    return np.asarray(bits, dtype=int) @ (1 << np.arange(bits.shape[-1]-1, -1, -1))


def inputs(length):
    return np.array(list(product([0, 1], repeat=length)), np.int8)


def rhs(x, k, signs, eta):
    parent = np.empty_like(x)
    parent[:, 0] = HIGH
    parent[:, 1:] = x[:, :-1]
    delta = signs*parent - x
    dx = k*np.sin(delta)
    dx[:, :-1] -= signs[:, 1:]*dx[:, 1:]
    dk = flow._ratio(k)*np.cos(delta) - k*.25 if eta else np.zeros_like(k)
    return dx, dk


def capital(x, k, signs):
    parent = np.column_stack((np.full(len(x), HIGH), x[:, :-1]))
    # The existing quadrature takes one displacement per row of the incidence matrix.
    return flow.capital(np.eye(x.shape[1]), signs*parent-x, k, 8.)


def simulate(length, eta, steps):
    bits = inputs(length)
    signs = 1-2*bits
    x = np.zeros(bits.shape)
    k = np.ones_like(x)
    dt = 1./steps
    step = 0
    states = []
    for tick in np.rint(TIMES*steps).astype(int):
        while step < tick:
            a, p = rhs(x, k, signs, eta)
            b, q = rhs(x + dt*a/2, k + dt*p/2, signs, eta)
            c, r = rhs(x + dt*b/2, k + dt*q/2, signs, eta)
            d, s = rhs(x + dt*c, k + dt*r, signs, eta)
            x += (dt/6)*(a+2*b+2*c+d)
            k += (dt/6)*(p+2*q+2*r+s)
            require(np.all(k > 0.), "nonpositive bond")
            step += 1
        states.append((x.copy(), k.copy(), capital(x, k, signs)))
    angles, bonds, value = map(np.stack, zip(*states))
    return dict(times=TIMES, bits=bits, angles=angles, bonds=bonds, capital=value,
                clamp_work=value[0]-length)


def readings(traces):
    output, checks = {}, {}
    for mode, arr in traces.items():
        x, k = arr["angles"], arr["bonds"]
        length = x.shape[-1]
        require(np.array_equal(inputs(length), arr["bits"]) and
                np.array_equal(TIMES, arr["times"]), "response grid")
        require((k > 0.).all() and (np.diff(arr["capital"], axis=0) >= -1e-9).all(), "capital")
        require((k == 1.).all() if mode == "frozen" else
                (np.abs(k[-1]-1.) > 1e-6).all(), "motion")
        end = x[-1, :, -1]
        require(end[0] > 1e-6, "small reference")
        output[mode] = end/end[0]
        checks[mode] = dict(reference=float(end[0]), delta_k=float(np.max(np.abs(k[-1]-1))))
    error = max(float(np.max(np.abs(traces["fine"][k]-traces["live"][k])))
                for k in ("angles", "bonds"))
    require(error < 1e-6, "refinement")
    checks["refinement"] = error
    return output, checks

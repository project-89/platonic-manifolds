"""Continuous signed-product flow on a fixed table, in dimensionless time.

Each row of B counts +1 per input occurrence and -1 per output. States are
batched float64 arrays, with unwrapped angles x[trial, site] in radians and
positive physical strengths k[trial, row]. There is no degree normalization,
drive, projection, clipping or stopping rule here. The caller controls dt.
"""
import numpy as np
from scipy.special import i0e, i1e, roots_legendre


_nodes, _weights = roots_legendre(32)
_nodes = (_nodes + 1.0) / 2.0
_weights = _weights / 2.0


def _check(B, x, k, eta, r):
    if x.ndim != 2 or B.ndim != 2 or B.shape[1] != x.shape[1] or not B.shape[0]:
        raise ValueError("Expected a nonempty edge table and batched phases")
    if k.shape != (x.shape[0], B.shape[0]):
        raise ValueError("Each trial needs its own row of physical strengths")
    if not (0 <= eta < np.inf and 0 < r < np.inf):
        raise ValueError("Expected nonnegative eta and positive r")
    if not (np.isfinite(x).all() and np.isfinite(k).all() and (k > 0).all()):
        raise FloatingPointError("Nonfinite state or nonpositive strength")


def _ratio(k):
    # The two exponential scaling factors cancel for every positive strength.
    return i1e(k) / i0e(k)


def _slope(k, r):
    return 2.0 * k / (r * _ratio(k))


def capital(B, x, k, r):
    """Free capital per trial. Foundation's clrCost integrates from 1 to k.

    Use Gauss–Legendre quadrature on the oriented interval for each bond.
    A repeated factor doubles its incidence but does not duplicate the cost.
    """
    _check(B, x, k, 0.0, r)
    agreement = k * np.cos(x @ B.T)
    if (k == 1.0).all():
        return agreement.sum(axis=1)
    # Bound the temporary quadrature arrays independently of the trial count.
    widths = k.ravel() - 1.0
    cost = np.empty_like(widths)
    chunk = 16384
    for start in range(0, widths.size, chunk):
        width = widths[start:start+chunk]
        samples = 1.0 + width[:, None] * _nodes
        cost[start:start+chunk] = width * np.sum(_slope(samples, r) * _weights, axis=1)
    return np.sum(agreement - cost.reshape(k.shape), axis=1)


def rhs(B, x, k, eta, r):
    """Phase velocity and aligned CliffordCLR drift, with eta=0 as control."""
    _check(B, x, k, eta, r)
    delta = x @ B.T
    dx = -(k * np.sin(delta)) @ B
    if eta == 0:
        return dx, np.zeros_like(k)
    dk = eta * (_ratio(k) * np.cos(delta) - 2.0 * k / r)
    return dx, dk


def rate(B, x, k, eta, r):
    """Predicted autonomous dF/dt per trial from product_ascent_nonneg."""
    _check(B, x, k, eta, r)
    delta = x @ B.T
    dx = -(k * np.sin(delta)) @ B
    phase = np.sum(dx**2, axis=1)
    if eta == 0:
        return phase
    R = _ratio(k)
    gap = np.cos(delta) - 2.0 * k / (r * R)
    return phase + np.sum(eta * R * gap**2, axis=1)


def step(B, x, k, dt, eta, r):
    """One coupled classical RK4 step. Return x, k and the per-trial
    increment of integral(mean over edges of k) with the same stage weights.
    Every intermediate state must stay in the positive-strength domain.
    """
    if not (0 < dt < np.inf):
        raise ValueError("Expected a positive finite time step")
    half = dt / 2.0
    dx1, dk1 = rhs(B, x, k, eta, r)
    k2 = k + half * dk1
    dx2, dk2 = rhs(B, x + half * dx1, k2, eta, r)
    k3 = k + half * dk2
    dx3, dk3 = rhs(B, x + half * dx2, k3, eta, r)
    k4 = k + dt * dk3
    dx4, dk4 = rhs(B, x + dt * dx3, k4, eta, r)
    scale = dt / 6.0
    new_x = x + scale * (dx1 + 2.0 * (dx2 + dx3) + dx4)
    new_k = k + scale * (dk1 + 2.0 * (dk2 + dk3) + dk4)
    _check(B, new_x, new_k, eta, r)
    tau_delta = scale * np.mean(k + 2.0 * (k2 + k3) + k4, axis=1)
    return new_x, new_k, tau_delta

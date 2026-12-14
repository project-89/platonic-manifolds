"""M2D-03B static-graph controls on a product of unit row spheres.

With I = <Z,KZ>, B = ZᵀZ, PR = N²/‖B‖², maximize either C = I PR^p
or F = I/2 − γ‖B‖²/(4N). No centering or mean penalty. The raw C extends
smoothly through I = 0, so every arm starts at the same Z without warm-up.
The tangent gradient is the projected Lohe force times 2 PR^p for C or 1
for F. In C the force uses γ = 2pI PR/N at the current state only.
"""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from scipy.sparse import csr_matrix


def _dot(a, b):
    return float(np.einsum("ij,ij->", a, b))


def _rows(a, b):
    return np.einsum("ij,ij->i", a, b)[:, None]


def _unit(z):
    return z / np.sqrt(_rows(z, z))


@dataclass
class _State:
    objective: float
    grad: np.ndarray
    multiplier: float
    gamma: float
    alignment: float
    pr: float


def _evaluate(k, z, p, gamma):
    """One joint objective and Riemannian gradient evaluation."""
    n = len(z)
    pull = k @ z
    alignment = _dot(z, pull)
    b = z.T @ z
    b2 = _dot(b, b)
    pr = n**2 / b2
    if p is None:
        value = alignment / 2 - gamma * b2 / (4 * n)
        multiplier = 1.
    else:
        value = alignment * pr**p
        gamma = 2 * p * alignment * pr / n
        multiplier = 2 * pr**p
    force = pull - (gamma / n) * (z @ b)
    grad = multiplier * (force - _rows(force, z) * z)
    return _State(value, grad, multiplier, gamma, alignment, pr)


def _lbfgs(grad, history, inverse):
    """Two-loop recursion for minimizing the negative objective."""
    q = grad.copy()
    coefficients = []
    for s, y, rho in reversed(history):
        alpha = rho * _dot(s, q)
        q -= alpha * y
        coefficients.append(alpha)
    r = inverse * q
    if history:
        _, y, rho = history[-1]
        r /= rho * _dot(y, inverse * y)
    for (s, y, rho), alpha in zip(history, reversed(coefficients)):
        r += (alpha - rho * _dot(y, r)) * s
    return r


def _update(history, z, new, step, grad, new_grad):
    """Parallel transport along each short great-circle arc. Consumes step and grad."""
    axis = (z + new) / (1 + _rows(z, new))

    def transport(v):
        v -= axis * _rows(v, new)

    # Isometry preserves the curvature inner products of earlier pairs.
    for s, y, _ in history:
        transport(s)
        transport(y)
    transport(step)
    transport(grad)
    y = grad - new_grad
    sy = _dot(step, y)
    if sy > 1e-10 * sqrt(_dot(step, step) * _dot(y, y)):
        history.append((step, y, 1 / sy))
        if len(history) > 5:
            history.pop(0)


def solve(K, Z0, *, p=None, gamma=None, method="gradient", caps=(100, 400),
          tol=1e-6, on_cap=None, on_state=None):
    """Return independent (Z, diagnostics) snapshots of one deterministic path.

    Both methods retract by row normalization and require Armijo ascent
    (c = 1e-4, halve up to 30 trials). Gradient uses unit max-row direction,
    starting at 0.5 then 1.25 times the last step, capped at 2. L-BFGS
    starts each search at 1. Its initial inverse is row diagonal, reciprocal
    to the objective multiplier times (absolute row sum of K + |γ|/D),
    rescaled by s·y/(y·H₀y) when history exists. An invalid ascent direction
    clears history and falls back to gradient. Counts include rejected trials.

    gradient is max tangent force per row divided by max(|I|/N, ‖K‖F/√N).
    raw_gradient is max row norm of the actual tangent objective derivative.
    Convergence uses only gradient at the returned state. Run in a single
    BLAS thread. on_cap(cap) and on_state(step, evaluations, objective,
    gradient) let the caller keep timings out of replay data.
    """
    if (p is None) == (gamma is None):
        raise ValueError("Supply exactly one of p and gamma")
    if p is not None:
        p = float(p)
        if p not in (.5, 1.):
            raise ValueError("Expected Capital p = 0.5 or 1")
    else:
        gamma = float(gamma)
        if not isfinite(gamma) or gamma < 0:
            raise ValueError("Expected finite nonnegative gamma")
    if method not in ("gradient", "lbfgs") or not isfinite(tol) or tol < 0:
        raise ValueError("Invalid method or tolerance")
    caps = tuple(caps)
    if not caps or any(not isinstance(c, (int, np.integer)) or c < 0 for c in caps):
        raise ValueError("Expected nonnegative integer caps")
    k = csr_matrix(K, dtype=float)
    z = np.asarray(Z0, dtype=float)
    if (z.ndim != 2 or not z.size or k.shape != (len(z), len(z))
            or not np.isfinite(k.data).all() or (k != k.T).nnz
            or not np.isfinite(z).all() or np.any(_rows(z, z) == 0)):
        raise ValueError("Expected symmetric finite K and finite nonzero rows of Z0")
    z = _unit(z)
    n, d = z.shape
    degree = np.asarray(abs(k).sum(axis=1))
    rms = float(np.linalg.norm(k.data)) / sqrt(n)
    state = _evaluate(k, z, p, gamma)
    evaluations = 1
    iterations = fallbacks = 0
    history = []
    step_size = .5
    stop = None
    results = {}
    recorded = -1
    for cap in sorted(set(map(int, caps))):
        while True:
            g = state.grad
            raw = sqrt(float(_rows(g, g).max()))
            scale = max(abs(state.alignment) / n, rms) or state.gamma / d or 1.
            relative = raw / state.multiplier / scale
            if not isfinite(relative) or not isfinite(state.objective):
                raise FloatingPointError("Nonfinite solver state")
            if on_state is not None and recorded != iterations:
                on_state(iterations, evaluations, state.objective, relative)
                recorded = iterations
            if relative <= tol:
                stop = "grad_tol"
            if stop or iterations == cap:
                break

            if method == "lbfgs":
                diag = degree + abs(state.gamma) / d
                inverse = 1 / (state.multiplier * np.where(diag > 0, diag, 1.))
                direction = _lbfgs(g, history, inverse)
                direction -= _rows(direction, z) * z
                slope = _dot(g, direction)
                alpha = 1.
                if not isfinite(slope) or slope <= 0:
                    history.clear()
                    fallbacks += 1
                    direction, alpha = g / raw, .5
            else:
                direction, alpha = g / raw, step_size
            slope = _dot(g, direction)
            for _ in range(30):
                candidate = _unit(z + alpha * direction)
                trial = _evaluate(k, candidate, p, gamma)
                evaluations += 1
                if trial.objective - state.objective >= 1e-4 * alpha * slope:
                    if method == "lbfgs":
                        _update(history, z, candidate, alpha * direction, g, trial.grad)
                    step_size = min(2., 1.25 * alpha)
                    z, state = candidate, trial
                    iterations += 1
                    break
                alpha *= .5
            else:
                stop = "line_search_rollback"
        diagnostics = dict(iterations=iterations, evaluations=evaluations,
                           backtracks=evaluations - iterations - 1, fallbacks=fallbacks,
                           stop=stop or "max_steps", converged=stop == "grad_tol",
                           gradient=relative, gradient_scale=scale, raw_gradient=raw,
                           gradient_frobenius=sqrt(_dot(g, g)), objective=state.objective,
                           gamma=state.gamma, I_phi=state.alignment, pr=state.pr)
        results[cap] = z.copy(), diagnostics
        if on_cap is not None:
            on_cap(cap)
    return results

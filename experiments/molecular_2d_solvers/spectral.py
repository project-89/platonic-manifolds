"""M2D-03B frozen spectral controls, fitted to the training operator alone.

Write K U = U diag(λ), in descending algebraic order. For ideal coordinates
U diag(f), the Nyström extension of a degree-scaled row q is q U diag(f/λ).
Both queries and self-excluded references use q @ B. Return the operator
B = s U diag(w), never the fitted coordinates. The one scalar per chart
s = sqrt(n / sum(w²)) matches the Frobenius norm of n unit Lohe anchors
while retaining all within-chart radius ratios. Individual rows stay raw.

Take the first d columns including the leading mode. Zero columns with
λ ≤ n eps64 max|λ| instead of turning null or negative modes positive.
Weights on the surviving columns are fixed before evaluation.

* diffusion   1 / sqrt(max(λ, 1e-6)), t=1/2 in zero_nn/nystrom.py
* whitening   h = 1 / (λ + 0.05), t=0 in spectral_tikhonov_bundle in
  experiments/r3d_v3_kabsch_bioisostere/bench_spectral_duality_v3_2.py
* resolvent   h / sqrt(λ_max + 1 − λ), the fixed-shift extension in
  zero_nn/burg_resolvent.py (solve_tikhonov_resolvent)
* burg        h sqrt(3 / (τ − λ)), with sum_all 3 / (τ − λ) = n

Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean uses the
full spectrum for nematicLohe_eq_diffusionNystrom_half_at_trace_gamma
and burgLogDetLohe_eq_laplacianResolvent_full_rank. Thus γ = sum_all λ⁺,
including every stationary mode, without any numerical rank threshold.
The Burg trace constraint fixes τ before truncation, using α=3 in the
Lean energy. Its regularized finite-width extension is a spectral control.
Neither the historical finite-step Burg dynamics nor a full-rank optimum
is claimed for the returned chart.
"""

import numpy as np
from scipy.optimize import brentq


_FLOOR = 1e-6
_RIDGE = 0.05
_SHIFT = 1.0
_ALPHA = 3.0


def _burg_tau(values):
    # For x = τ − λ_max, the largest term is α/x. At x=α/n it
    # supplies the entire required trace. At x=α every term is ≤1.
    gaps = values[0] - values
    x = brentq(lambda x: np.mean(_ALPHA / (x + gaps)) - 1,
               _ALPHA / len(values), _ALPHA, xtol=np.finfo(float).eps)
    return float(values[0] + x)


def spectral(K, d):
    """Return {name: (n × d extension basis, diagnostics)} and full γ.

    The diffusion diagnostics carry the shared descending eigenvalues.
    Rank and participation ratio describe B before applying any rows.
    A tie cut at d selects the eigensolver's frame inside that eigenspace,
    so the truncated projection can depend on the training row order.
    """
    K = np.asarray(K, dtype=np.float64)
    if (K.ndim != 2 or K.shape[0] != K.shape[1] or not np.isfinite(K).all()
            or not np.array_equal(K, K.T)):
        raise ValueError("Expected a finite symmetric training operator")
    n = len(K)
    if not isinstance(d, (int, np.integer)) or not 1 <= d <= n:
        raise ValueError("Expected an integer width in [1, n]")

    values, vectors = np.linalg.eigh(K)
    values = values[::-1]
    gamma = float(np.maximum(values, 0).sum())
    tol = float(n * np.finfo(float).eps * np.max(np.abs(values)))
    positive = int(np.count_nonzero(values > tol))
    if not positive:
        raise ValueError("Training graph has no positive mode")
    rank = min(d, positive)
    lam = values[:rank]
    u = vectors[:, ::-1][:, :rank]
    # Deterministic sign for each column, with the first peak winning ties.
    u *= np.sign(u[np.abs(u).argmax(axis=0), np.arange(rank)])
    gap = float(values[d - 1] - values[d]) if d < n else None
    charts = {}

    def add(name, weights, **details):
        mass = weights ** 2
        scale = float(np.sqrt(n / mass.sum()))
        basis = np.zeros((n, d))
        basis[:, :rank] = u * (scale * weights)
        charts[name] = basis, dict(
            stop="closed_form", gamma_trace=gamma, rank=int(rank),
            pr=float(mass.sum() ** 2 / (mass @ mass)), scale=scale,
            positive_modes=positive, mode_tolerance=tol,
            stationary_modes=int(np.count_nonzero(np.abs(values - 1) <= tol)),
            cutoff_gap=gap, cutoff_tie=gap is not None and gap <= tol,
            **details)

    add("diffusion", 1 / np.sqrt(np.maximum(lam, _FLOOR)),
        floor=_FLOOR, floored=int(np.count_nonzero(lam < _FLOOR)),
        eigenvalues=values.tolist())
    h = 1 / (lam + _RIDGE)
    add("whitening", h, ridge=_RIDGE)
    shift = float(lam[0] + _SHIFT)
    add("resolvent", h / np.sqrt(shift - lam), ridge=_RIDGE, delta=_SHIFT, tau=shift)
    tau = _burg_tau(values)
    add("burg", h * np.sqrt(_ALPHA / (tau - lam)), ridge=_RIDGE, alpha=_ALPHA,
        tau=tau, trace_residual=float(np.sum(_ALPHA / (tau - values)) - n))
    return charts, gamma

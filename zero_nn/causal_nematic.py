"""
Strictly Causal Prefix Nematic Repulsion (O(T D^2), 0.0e+00 Future Leakage).

Replaces global sequence covariance C with the strictly causal prefix covariance:
    C_{<= t} = (1 / t) sum_{tau=1}^t z_tau z_tau^T    (or EMA decay alpha)
and applies the exact algebraic quadrupole repulsion:
    F_nem(t) = -gamma_nem * (C_{<= t} z_t)

Prevents rank-1 collapse in deep recurrent Lohe / geometric sequence layers while
guaranteeing exact bitwise causality (0.0e+00 perturbation from future tokens tau > t).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .nematic_lohe import _tangent_project, row_l2_normalize


def causal_prefix_nematic_force(
    Z_seq: np.ndarray,
    gamma_nem: float = 4.0,
    ema_decay: Optional[float] = None,
) -> np.ndarray:
    """
    Compute strictly causal prefix nematic repulsion -gamma_nem * C_{<= t} z_t
    for a sequence Z_seq of shape (T, D) in O(T D^2) time without materializing
    any (T, T) matrix or accessing future tokens tau > t.
    """
    Z = np.asarray(Z_seq)
    dtype = Z.dtype
    T, D = Z.shape
    out = np.empty((T, D), dtype=dtype)
    C = np.zeros((D, D), dtype=dtype)

    if ema_decay is None:
        for t in range(T):
            zt = Z[t]
            C = C + np.outer(zt, zt)
            out[t] = (-gamma_nem / float(t + 1)) * (C @ zt)
    else:
        alpha = float(ema_decay)
        w_sum = 0.0
        for t in range(T):
            zt = Z[t]
            C = alpha * C + np.outer(zt, zt)
            w_sum = alpha * w_sum + 1.0
            out[t] = (-gamma_nem / w_sum) * (C @ zt)
    return out


def causal_nematic_lohe_rollout(
    Z_init: np.ndarray,
    causal_attn: np.ndarray,
    gamma_nem: float = 4.0,
    steps: int = 16,
    dt: float = 0.15,
    ema_decay: Optional[float] = None,
) -> np.ndarray:
    """
    Multi-step strictly causal spherical Lohe rollout with prefix nematic anti-collapse.
    causal_attn must be lower-triangular (shape (T, T)); strictly enforced via np.tril.
    """
    Z = row_l2_normalize(Z_init)
    A = np.tril(np.asarray(causal_attn, dtype=np.float64))
    for _ in range(int(steps)):
        g_att = A @ Z
        g_nem = causal_prefix_nematic_force(Z, gamma_nem=gamma_nem, ema_decay=ema_decay)
        Z = row_l2_normalize(Z + dt * _tangent_project(Z, g_att + g_nem))
    return Z

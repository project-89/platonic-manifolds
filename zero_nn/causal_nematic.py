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

from typing import Optional, Tuple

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
    dtype = np.asarray(Z_init).dtype
    eps_norm = 1e-7 if dtype == np.float32 else 1e-12
    Z = row_l2_normalize(Z_init, eps=eps_norm).astype(dtype)
    A = np.tril(np.asarray(causal_attn, dtype=dtype))
    dt_v = dtype.type(dt)
    for _ in range(int(steps)):
        g_att = A @ Z
        g_nem = causal_prefix_nematic_force(Z, gamma_nem=gamma_nem, ema_decay=ema_decay)
        Z = row_l2_normalize(Z + dt_v * _tangent_project(Z, g_att + g_nem), eps=eps_norm).astype(dtype)
    return Z


def causal_sherman_morrison_resolvent_force(
    Z_seq: np.ndarray,
    gamma_eff: float = 6.0,
    eps_0: float = 60.0,
    mode: str = "huber",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal O(T D^2) Sherman-Morrison Resolvent / Burg Log-Det repulsive force
    on (S^{D-1})^T with ZERO matrix inversions and exact 0.0e+00 future leakage:

      S_t = eps_0 I_D + sum_{tau=0..t} z_tau z_tau^T
      P_t = P_{t-1} - (u_t u_t^T) / (1 + q_t),   u_t = P_{t-1} z_t,  q_t = z_t^T u_t >= 0
      P_t z_t = u_t / (1 + q_t)                  [exact identity!]

    On the unit sphere S^{D-1}, the tangent projection of +eps_0 P_t z_t equals
    -G_{<=t} (G_{<=t} + eps_0 I_D)^{-1} z_t exactly:
      - mode="huber": f_t = +(gamma_eff * eps_0^2 / (t + 1)) * (P_t z_t)
        Smoothly suppresses dominant cones while sparing individual keys and leaving
        empty orthogonal noise dimensions untouched (recovers quadratic nematic as eps_0 -> inf).
      - mode="burg":  f_t = +gamma_eff * (eps_0 + (t + 1) / D) * (P_t z_t)
        Full-rank whitening regime (strongest anti-collapse when all D dimensions carry signal).

    Returns:
      F_rep: (T, D) strictly causal force (row t depends ONLY on Z_seq[0..t])
      info_gains: (T,) exact per-token Burg / Kalman predictive information gain log(1 + q_t)
        satisfying sum_t info_gains[t] == log det(S_T) - D * log(eps_0).
    """
    Z = np.asarray(Z_seq)
    dtype = Z.dtype
    T, D = Z.shape
    one = dtype.type(1.0)
    eps_v = dtype.type(eps_0)
    g_v = dtype.type(gamma_eff)
    inv_D = dtype.type(1.0 / float(D))

    if mode not in ("huber", "burg"):
        raise ValueError(f"Unknown mode '{mode}'; expected 'huber' or 'burg'")
    is_huber = (mode == "huber")

    P = np.eye(D, dtype=dtype) / eps_v
    F = np.empty((T, D), dtype=dtype)
    gains = np.empty(T, dtype=np.float64)
    g_eps2 = g_v * (eps_v * eps_v)

    for t in range(T):
        zt = Z[t]
        u = P @ zt
        q = dtype.type(np.dot(zt, u))
        denom = one + q
        pz = u / denom
        if is_huber:
            scale = g_eps2 / dtype.type(t + 1)
        else:
            scale = g_v * (eps_v + dtype.type(t + 1) * inv_D)
        F[t] = scale * pz
        gains[t] = float(np.log1p(max(float(q), 0.0)))
        P = P - np.outer(u, u) / denom
    return F, gains


def causal_sherman_morrison_rollout(
    Z_init: np.ndarray,
    causal_attn: np.ndarray,
    gamma_eff: float = 6.0,
    eps_0: float = 60.0,
    steps: int = 16,
    dt: float = 0.25,
    mode: str = "huber",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal spherical Lohe rollout using O(T D^2) Sherman-Morrison Resolvent repulsion.
    Uses a strictly row-wise adaptive step cap so distinct sequence positions never couple.
    Returns (Z_final, last_step_info_gains).
    """
    dtype = np.asarray(Z_init).dtype
    eps_norm = 1e-7 if dtype == np.float32 else 1e-12
    Z = row_l2_normalize(Z_init, eps=eps_norm).astype(dtype)
    A = np.tril(np.asarray(causal_attn, dtype=dtype))
    gains = np.zeros(Z.shape[0], dtype=np.float64)
    for _ in range(int(steps)):
        g_att = A @ Z
        g_rep, gains = causal_sherman_morrison_resolvent_force(Z, gamma_eff=gamma_eff, eps_0=eps_0, mode=mode)
        v = _tangent_project(Z, g_att + g_rep)
        vnorm = np.linalg.norm(v, axis=1, keepdims=True)
        step = np.minimum(dtype.type(dt), dtype.type(0.5) / np.maximum(vnorm, dtype.type(eps_norm)))
        Z = row_l2_normalize(Z + step * v, eps=eps_norm).astype(dtype)
    return Z, gains

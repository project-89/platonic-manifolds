"""
Closed-form Fenichel Nyström spectral manifolds and sub-millisecond,
zero-anchor-drift online insertion (Nyström & Frozen-Bath Nematic Lohe).

Lean 4 references (project-89/Foundation, 0 sorry):
    - ZeroNNFrontierTheorems.lean: `frozen_bath_retraction_norm_sq`,
      `frozen_bath_zero_anchor_drift`, `nystrom_operator_lipschitz`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .nematic_lohe import _tangent_project, row_l2_normalize


@dataclass(frozen=True)
class NystromBath:
    """Frozen closed-form Nyström operator for O(n_anc * dim) online insertion."""
    Z_anc: np.ndarray     # (n_anc, dim)
    P_op: np.ndarray      # (n_anc, dim) operator: z_new = normalize(k_new @ P_op)
    eigvals: np.ndarray   # (dim,)


@dataclass(frozen=True)
class FrozenLoheBath:
    """Frozen Nematic Lohe anchor bath for zero-drift online spherical settling."""
    Z_anc: np.ndarray     # (n_anc, dim)
    C_anc: np.ndarray     # (dim, dim) = Z_anc^T Z_anc / n_anc
    m_anc: np.ndarray     # (1, dim)   = mean(Z_anc)
    gamma_nem: float
    gamma_mean: float


def solve_nystrom(
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    dim: int = 128,
    diffusion_t: float = 0.5,
) -> Tuple[np.ndarray, NystromBath]:
    """
    Closed-form Fenichel Nyström spectral manifold on S^{dim-1}.
    Computes top non-trivial eigenmodes of symmetric normalized coupling Kt_tt,
    applies diffusion weighting lambda^t, and returns exact out-of-sample operator P_op.
    """
    Kt_tt = np.asarray(Kt_tt, dtype=np.float64)
    Kt_sym = 0.5 * (Kt_tt + Kt_tt.T)
    n_tr = Kt_sym.shape[0]
    w, V = np.linalg.eigh(Kt_sym)
    order = np.argsort(-w)
    w = w[order]
    V = V[:, order]

    # Drop trivial Perron mode if eigenvalue ~ 1.0 and enough modes exist
    start = 1 if (n_tr > dim + 1 and w[0] > 0.999) else 0
    d_eff = min(int(dim), n_tr - start)
    lam = np.maximum(w[start : start + d_eff], 1e-6)
    U = V[:, start : start + d_eff]

    # Exact Nyström out-of-sample operator: P = U * diag(lam^{t - 1})
    scale_in = lam ** float(diffusion_t)
    scale_op = lam ** (float(diffusion_t) - 1.0)
    Z_tr = row_l2_normalize(U * scale_in[None, :])
    P_op = U * scale_op[None, :]
    bath = NystromBath(Z_anc=Z_tr, P_op=P_op, eigvals=lam)

    if Kt_at is None:
        return Z_tr, bath

    Kt_at = np.asarray(Kt_at, dtype=np.float64)
    Z_all = row_l2_normalize(Kt_at @ P_op)
    return Z_all, bath


def insert_online_nystrom(k_new: np.ndarray, bath: NystromBath) -> np.ndarray:
    """
    Closed-form zero-drift online insertion into a frozen Nyström bath.
    Accepts k_new of shape (n_anc,) or (B, n_anc); leaves bath.Z_anc untouched (0.0 drift).
    """
    k = np.asarray(k_new, dtype=np.float64)
    single = k.ndim == 1
    if single:
        k = k[None, :]
    Z_new = row_l2_normalize(k @ bath.P_op)
    return Z_new[0] if single else Z_new


def insert_online_frozen_bath(
    k_new: np.ndarray,
    bath: FrozenLoheBath,
    steps: int = 20,
    dt: float = 0.20,
    warm_start: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """
    Sub-millisecond zero-drift online insertion into a frozen Nematic Lohe bath.
    Settles new point(s) on S^{D-1} under frozen (Z_anc, C_anc, m_anc); anchor drift == 0.0.
    """
    k = np.asarray(k_new, dtype=np.float64)
    single = k.ndim == 1
    if single:
        k = k[None, :]
    pull = k @ bath.Z_anc  # (B, D)
    B, D = pull.shape
    if warm_start:
        pnorm = np.linalg.norm(pull, axis=1, keepdims=True)
        rng = np.random.default_rng(int(seed))
        fallback = row_l2_normalize(rng.standard_normal((B, D)))
        z = np.where(pnorm > 1e-12, pull / np.maximum(pnorm, 1e-12), fallback)
    else:
        rng = np.random.default_rng(int(seed))
        z = row_l2_normalize(rng.standard_normal((B, D)))

    for _ in range(int(steps)):
        g = pull - bath.gamma_nem * (z @ bath.C_anc) - bath.gamma_mean * bath.m_anc
        z = row_l2_normalize(z + dt * _tangent_project(z, g))

    return z[0] if single else z

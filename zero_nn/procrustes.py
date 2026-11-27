"""
Rigid Orthogonal Procrustes Alignment, CSLS-ICP Symmetry Breaking, Intrinsic
Manifold Geometry Metrics (CKA / RSA / Grassmann Principal Angles), and
Cluster-Level Paired Bootstrap + Holm-Bonferroni Statistics.

Lean 4 references (project-89/Foundation, 0 sorry):
    - PlatonicProcrustes.lean: `OrthogonalHubFactorization`
    - ZeroNNFrontierTheorems.lean: `gwQuadraticLoss_eq_zero_iff`,
      `gramAut_card_ge_factorial`, `cross_modal_procrustes_compose`,
      `grassmann_chordal_identity`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

from .nematic_lohe import row_l2_normalize


@dataclass(frozen=True)
class ProcrustesChart:
    """Strictly train-fit rigid orthogonal chart Z -> H (cannot warp or stretch)."""
    z_mu: np.ndarray   # (1, d_z)
    h_mu: np.ndarray   # (1, d_h)
    Pz: np.ndarray     # (d_z, d_eff) orthonormal columns
    Ph: np.ndarray     # (d_h, d_eff) orthonormal columns
    R: np.ndarray      # (d_eff, d_eff) orthogonal matrix R^T R = I

    def transform_source(self, Z: np.ndarray) -> np.ndarray:
        Zp = row_l2_normalize((np.asarray(Z, dtype=np.float64) - self.z_mu) @ self.Pz)
        return row_l2_normalize(Zp @ self.R)

    def project_target(self, H: np.ndarray) -> np.ndarray:
        return row_l2_normalize((np.asarray(H, dtype=np.float64) - self.h_mu) @ self.Ph)


def fit_rigid_procrustes(
    Z_tr: np.ndarray,
    H_tr: np.ndarray,
    d_proj: Optional[int] = None,
) -> ProcrustesChart:
    """Fit strictly train-only PCA chart + orthogonal Procrustes rotation R in O(d_eff)."""
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    H_tr = np.asarray(H_tr, dtype=np.float64)
    n_tr = Z_tr.shape[0]
    d_max = min(Z_tr.shape[1], H_tr.shape[1], n_tr - 1)
    d_eff = d_max if d_proj is None else min(int(d_proj), d_max)

    z_mu = Z_tr.mean(axis=0, keepdims=True)
    h_mu = H_tr.mean(axis=0, keepdims=True)
    _, _, Vt_z = np.linalg.svd(Z_tr - z_mu, full_matrices=False)
    _, _, Vt_h = np.linalg.svd(H_tr - h_mu, full_matrices=False)
    Pz = Vt_z[:d_eff].T
    Ph = Vt_h[:d_eff].T

    Z_p = row_l2_normalize((Z_tr - z_mu) @ Pz)
    H_p = row_l2_normalize((H_tr - h_mu) @ Ph)
    R, _ = orthogonal_procrustes(Z_p, H_p)
    return ProcrustesChart(z_mu=z_mu, h_mu=h_mu, Pz=Pz, Ph=Ph, R=R)


def fit_csls_icp(
    Z_tr: np.ndarray,
    H_tr: np.ndarray,
    anchor_idx: np.ndarray,
    d_proj: int = 32,
    n_iters: int = 10,
    csls_k: int = 10,
    anchor_weight: float = 2.0,
) -> ProcrustesChart:
    """
    Semi-supervised minimal-anchor CSLS-ICP symmetry breaking (E7b).
    Initializes R on labeled anchor_idx, then iteratively refines R via
    Cross-Domain Similarity Local Scaling (CSLS) mutual nearest pairs on unlabeled points.
    """
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    H_tr = np.asarray(H_tr, dtype=np.float64)
    anc = np.asarray(anchor_idx, dtype=np.int64)
    d_eff = min(int(d_proj), Z_tr.shape[1], H_tr.shape[1], len(Z_tr) - 1)

    z_mu = Z_tr.mean(axis=0, keepdims=True)
    h_mu = H_tr.mean(axis=0, keepdims=True)
    _, _, Vt_z = np.linalg.svd(Z_tr - z_mu, full_matrices=False)
    _, _, Vt_h = np.linalg.svd(H_tr - h_mu, full_matrices=False)
    Pz = Vt_z[:d_eff].T
    Ph = Vt_h[:d_eff].T

    Zp = row_l2_normalize((Z_tr - z_mu) @ Pz)
    Hp = row_l2_normalize((H_tr - h_mu) @ Ph)
    R, _ = orthogonal_procrustes(Zp[anc], Hp[anc])

    k_eff = min(int(csls_k), len(Zp) - 1)
    for _ in range(int(n_iters)):
        Zrot = row_l2_normalize(Zp @ R)
        S = Zrot @ Hp.T
        r_z = np.mean(np.partition(S, -k_eff, axis=1)[:, -k_eff:], axis=1, keepdims=True)
        r_h = np.mean(np.partition(S, -k_eff, axis=0)[-k_eff:, :], axis=0, keepdims=True)
        csls = 2.0 * S - r_z - r_h
        nn_h = np.argmax(csls, axis=1)
        nn_z = np.argmax(csls, axis=0)
        mutual = [i for i in range(len(Zp)) if nn_z[nn_h[i]] == i]
        if len(mutual) < d_eff:
            break
        A_z = np.vstack([anchor_weight * Zp[anc], Zp[mutual]])
        A_h = np.vstack([anchor_weight * Hp[anc], Hp[nn_h[mutual]]])
        R, _ = orthogonal_procrustes(A_z, A_h)

    return ProcrustesChart(z_mu=z_mu, h_mu=h_mu, Pz=Pz, Ph=Ph, R=R)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased-style centered linear CKA between two representation matrices."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    hsic = float(np.sum((Xc.T @ Yc) ** 2))
    nx = float(np.linalg.norm(Xc.T @ Xc, "fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, "fro"))
    return hsic / max(nx * ny, 1e-12)


def pairwise_rsa_spearman(X: np.ndarray, K_target: np.ndarray) -> float:
    """Intrinsic zero-mapping Spearman RSA between unit-sphere Gram matrix and K_target."""
    Xn = row_l2_normalize(X)
    Gx = Xn @ Xn.T
    iu = np.triu_indices(len(Xn), k=1)
    r, _ = spearmanr(Gx[iu], np.asarray(K_target, dtype=np.float64)[iu])
    return float(r)


def grassmann_principal_cosines(A: np.ndarray, B: np.ndarray, r: int = 12) -> np.ndarray:
    """Top-r Grassmannian principal cosines cos(Theta) between column spaces of A and B."""
    Qa, _, _ = np.linalg.svd(np.asarray(A, dtype=np.float64), full_matrices=False)
    Qb, _, _ = np.linalg.svd(np.asarray(B, dtype=np.float64), full_matrices=False)
    r_eff = min(int(r), Qa.shape[1], Qb.shape[1])
    svals = np.linalg.svd(Qa[:, :r_eff].T @ Qb[:, :r_eff], compute_uv=False)
    return np.clip(svals, 0.0, 1.0)


def cluster_paired_test(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired cluster-level bootstrap 95% CI + sign-flip permutation p-values."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    obs = float(np.mean(diff))
    uniq_c = np.unique(clusters)
    C = len(uniq_c)
    c_sums = np.array([diff[clusters == c].sum() for c in uniq_c], dtype=np.float64)
    c_cnts = np.array([np.sum(clusters == c) for c in uniq_c], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, C, size=(n_boot, C))
    boot_deltas = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])

    signs = rng.choice([-1.0, 1.0], size=(n_boot, C))
    perm_deltas = (signs @ c_sums) / float(len(diff))
    p_one = float((1 + np.sum(perm_deltas >= obs)) / (n_boot + 1))
    p_two = float((1 + np.sum(np.abs(perm_deltas) >= abs(obs))) / (n_boot + 1))

    return {
        "mean_a": float(np.mean(vals_a)),
        "mean_b": float(np.mean(vals_b)),
        "delta": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_one_sided": p_one,
        "p_two_sided": p_two,
        "n_clusters": int(C),
        "n_items": int(len(diff)),
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down familywise error adjustment."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]

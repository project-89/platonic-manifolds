"""
Mean-centered Nematic Lohe spherical dynamics (= Higham Nearest Correlation Matrix
= 2nd-order spherical cumulant expansion of contrastive InfoNCE uniformity).

Free energy on (S^{D-1})^N:
    F(Z) = 1/2 Tr(Z^T Kt Z) - (gamma_nem / 4N) ||Z^T Z||_F^2 - (gamma_mean / 2) ||z_bar||^2

Lean 4 references (project-89/Foundation, 0 sorry):
    - CouplingLaplacianPlatonic.lean
    - ZeroNNFrontierTheorems.lean: `infonce_second_order_eq_mean_plus_nematic`,
      `covariance_frobenius_lower_bound`, `nematic_repulsion_hasDerivAt`
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def row_l2_normalize(Z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Project rows of Z onto the unit hypersphere S^{D-1}."""
    Z = np.asarray(Z, dtype=np.float64)
    norms = np.linalg.norm(Z, axis=-1, keepdims=True)
    return Z / np.maximum(norms, eps)


def build_sym_knn_coupling(
    K_at: np.ndarray,
    n_train: int,
    knn_k: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct strictly train-only, symmetric leave-one-out degree-normalized
    sparse k-NN coupling blocks (Kt_tt, Kt_at) from a raw similarity matrix
    K_at of shape (N_all, n_train) where rows [:n_train] are training anchors.
    """
    K = np.asarray(K_at, dtype=np.float64).copy()
    N, n_tr = K.shape
    if n_tr != n_train:
        raise ValueError(f"Expected K_at.shape[1] == n_train ({n_train}), got {n_tr}")
    for i in range(n_tr):
        K[i, i] = 0.0

    k_eff = min(int(knn_k), max(1, n_tr - 2))

    K_tt = K[:n_tr, :n_tr].copy()
    mask_tt = np.zeros_like(K_tt, dtype=bool)
    idx_tt = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
    mask_tt[np.arange(n_tr)[:, None], idx_tt] = True
    mask_tt = mask_tt | mask_tt.T
    K_tt_s = np.where(mask_tt, np.maximum(K_tt, 0.0), 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(np.maximum(deg_tr, 1e-12)), 0.0)
    Kt_tt = (K_tt_s * isq_tr[:, None]) * isq_tr[None, :]
    Kt_tt = 0.5 * (Kt_tt + Kt_tt.T)

    mask_at = np.zeros_like(K, dtype=bool)
    idx_at = np.argpartition(-K, kth=k_eff, axis=1)[:, :k_eff]
    mask_at[np.arange(N)[:, None], idx_at] = True
    K_at_s = np.where(mask_at, np.maximum(K, 0.0), 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]
    return Kt_tt, Kt_at


def _tangent_project(Z: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Riemannian tangent projection P_{T_z S^{D-1}}(g) = g - <g, z> z."""
    return G - np.sum(G * Z, axis=1, keepdims=True) * Z


def solve_nematic_lohe(
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    dim: int = 128,
    gamma_nem: float = 10.0,
    gamma_mean: float = 1.0,
    steps: int = 250,
    dt: float = 0.15,
    seed: int = 42,
    inductive_steps: int = 25,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Solve the mean-centered Nematic Lohe equilibrium on (S^{dim-1})^{n_tr} in O(N D^2)
    per step, with optional zero-leakage inductive frozen-bath settling for all rows
    in Kt_at (N_all, n_tr).

    Returns:
      Z: (N_all, dim) unit-norm coordinates (or (n_tr, dim) if Kt_at is None)
      info: dict with final free energy, participation ratio, and uniformity
    """
    Kt_tt = np.asarray(Kt_tt, dtype=np.float64)
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(int(seed))
    Z = row_l2_normalize(rng.standard_normal((n_tr, dim)))

    for _ in range(int(steps)):
        C = (Z.T @ Z) / float(n_tr)
        m = Z.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z) - gamma_nem * (Z @ C) - gamma_mean * m
        Z = row_l2_normalize(Z + dt * _tangent_project(Z, G))

    C_anc = (Z.T @ Z) / float(n_tr)
    m_anc = Z.mean(axis=0, keepdims=True)

    # Compute final training energy & diagnostics
    e_att = 0.5 * float(np.sum(Z * (Kt_tt @ Z)))
    e_nem = 0.25 * gamma_nem * float(n_tr) * float(np.sum(C_anc * C_anc))
    e_mean = 0.5 * gamma_mean * float(n_tr) * float(np.sum(m_anc * m_anc))
    info = {
        "free_energy": e_att - e_nem - e_mean,
        "train_pr": participation_ratio(Z),
        "train_uniformity_t2": wang_isola_uniformity(Z, t=2.0),
    }

    if Kt_at is None:
        return Z, info

    Kt_at = np.asarray(Kt_at, dtype=np.float64)
    # Warm-start inductive points from linear anchor pull, then settle in frozen bath (0 anchor drift!)
    pull = Kt_at @ Z
    pull_norm = np.linalg.norm(pull, axis=1, keepdims=True)
    Z_all = np.where(pull_norm > 1e-12, pull / np.maximum(pull_norm, 1e-12), row_l2_normalize(rng.standard_normal((len(Kt_at), dim))))

    for _ in range(int(inductive_steps)):
        G_all = pull - gamma_nem * (Z_all @ C_anc) - gamma_mean * m_anc
        Z_all = row_l2_normalize(Z_all + dt * _tangent_project(Z_all, G_all))

    # Preserve exact training anchor equilibrium on [:n_tr] if caller evaluates train anchors directly
    # (Inductive symmetric-LOO setting keeps Z_all[:n_tr] from Kt_at[:n_tr] so train and test share identical map!)
    return Z_all, info


def solve_boltzmann_lohe(
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    dim: int = 128,
    beta: float = 3.0,
    lam: float = 1.0,
    steps: int = 200,
    dt: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Full-order exponential Boltzmann / InfoNCE uniformity Lohe solver (O(N^2 D) per step):
        F_Boltz(Z) = 1/2 Tr(Z^T Kt Z) - (lam / beta) * N * log( (1/N^2) sum_{i,j} exp(beta <z_i, z_j>) )
    Useful as exact reference against the O(N D^2) 2nd-order Nematic Lohe factorization.
    """
    Kt_tt = np.asarray(Kt_tt, dtype=np.float64)
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(int(seed))
    Z = row_l2_normalize(rng.standard_normal((n_tr, dim)))

    for _ in range(int(steps)):
        S = Z @ Z.T
        logits = beta * S
        logits = logits - np.max(logits, axis=1, keepdims=True)
        W = np.exp(logits)
        W = W / np.sum(W, axis=1, keepdims=True)
        G = (Kt_tt @ Z) - lam * (W @ Z)
        Z = row_l2_normalize(Z + dt * _tangent_project(Z, G))

    info = {
        "train_pr": participation_ratio(Z),
        "train_uniformity_t2": wang_isola_uniformity(Z, t=2.0),
    }
    if Kt_at is None:
        return Z, info
    Kt_at = np.asarray(Kt_at, dtype=np.float64)
    return row_l2_normalize(Kt_at @ Z), info


def verify_infonce_nematic_identity(Z: np.ndarray, beta: float = 1.0) -> Dict[str, float]:
    """
    Verify the exact algebraic identity (Lean 4 `infonce_second_order_eq_mean_plus_nematic`):
        (1/N^2) sum_{i,j} (1 + beta <z_i, z_j> + (beta^2 / 2) <z_i, z_j>^2)
        == 1 + beta ||z_bar||^2 + (beta^2 / 2) ||C||_F^2
    and measure truncation error against exact E[exp(beta <z_i, z_j>)].
    """
    Zn = row_l2_normalize(Z)
    N = Zn.shape[0]
    G = Zn @ Zn.T
    lhs_2nd = float(np.mean(1.0 + beta * G + 0.5 * (beta ** 2) * (G * G)))

    z_bar = Zn.mean(axis=0)
    C = (Zn.T @ Zn) / float(N)
    rhs_2nd = float(1.0 + beta * np.dot(z_bar, z_bar) + 0.5 * (beta ** 2) * np.sum(C * C))

    exact_exp = float(np.mean(np.exp(beta * G)))
    return {
        "lhs_pairwise_2nd": lhs_2nd,
        "rhs_nematic_moment": rhs_2nd,
        "abs_identity_error": abs(lhs_2nd - rhs_2nd),
        "exact_exp_uniformity": exact_exp,
        "truncation_rel_error": abs(exact_exp - rhs_2nd) / max(abs(exact_exp), 1e-12),
    }


def participation_ratio(Z: np.ndarray) -> float:
    """Effective rank / participation ratio PR = (Tr C)^2 / Tr(C^2)."""
    Zn = row_l2_normalize(Z)
    C = (Zn.T @ Zn) / float(len(Zn))
    tr = float(np.trace(C))
    tr2 = float(np.sum(C * C))
    return (tr * tr) / max(tr2, 1e-12)


def wang_isola_uniformity(Z: np.ndarray, t: float = 2.0) -> float:
    """Wang & Isola (2020) spherical uniformity log E_{i!=j}[exp(-t ||z_i - z_j||^2)]."""
    Zn = row_l2_normalize(Z)
    N = len(Zn)
    G = Zn @ Zn.T
    sq_d = np.maximum(2.0 - 2.0 * G, 0.0)
    iu = np.triu_indices(N, k=1)
    vals = -t * sq_d[iu]
    m = float(np.max(vals))
    return float(m + np.log(np.mean(np.exp(vals - m))))

"""
Spectral Lohe–Nyström–Resolvent Duality & Directed Product-Sphere Solvers.

Pure NumPy/SciPy implementation of the exact analytical cures for Nematic Lohe
gamma-rank-saturation and the Jordan-Wielandt directed product-sphere duality:
  - Exact water-filling spectral diagnostics (Fiedler gap mu_F, gamma_Nys = Tr(K_+))
  - Purely local, zero-eigendecomposition Burg Log-Det Lohe oscillator dynamics
    (exact spectrahedron minimizer = Graph Laplacian Resolvent (tau I - K)^{-1})
  - Zero-anchor-drift online insertion into a FrozenBurgBath
  - Closed-form floor-free Tikhonov Graph Laplacian Resolvent & Graph Heat Kernel
  - Jordan-Wielandt directed bipartite product-sphere manifold S^{d/2-1} x S^{d/2-1}

Lean 4 references (project-89/Foundation, 0 sorry, Fable 5.2 PASS):
  - Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean:
      `spectral_waterfilling_global_minimizer`,
      `nematicLohe_eq_diffusionNystrom_half_at_trace_gamma`,
      `fiedler_bifurcation_threshold_and_rank1_collapse`,
      `nematicLohe_rank_saturation_ceiling`,
      `entropicLohe_eq_graphHeatKernel_full_rank`,
      `burgLogDetLohe_eq_laplacianResolvent_full_rank`,
      `burg_logDet_sitewise_directional_deriv`,
      `jordanWielandt_eigenpair_iff_svd`,
      `bipartite_productSphere_frobSq_identity`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import eigh

from .nematic_lohe import _tangent_project, participation_ratio, row_l2_normalize
from .nystrom import NystromBath


@dataclass(frozen=True)
class FrozenBurgBath:
    """Frozen Burg Log-Det Lohe anchor bath for bit-for-bit zero-drift online insertion."""

    Z_anc: np.ndarray     # (n_anc, dim)
    C_inv: np.ndarray     # (dim, dim) = (C_anc + eps I_dim)^{-1}
    m_anc: np.ndarray     # (1, dim)   = mean(Z_anc)
    alpha: float
    eps: float
    gamma_mean: float


def _canonicalize_eigenvector_signs(U: np.ndarray) -> np.ndarray:
    """Fix deterministic sign per column: largest-magnitude entry is strictly positive."""
    idx = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[idx, np.arange(U.shape[1])])
    signs = np.where(signs == 0.0, 1.0, signs)
    return U * signs[None, :]


def water_filling_diagnostics(
    Kt_tt: np.ndarray,
    gamma: float = 10.0,
    dim: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute exact analytical spectral water-filling diagnostics for symmetric coupling Kt_tt:
      - `fiedler_gap`: lambda_1 - lambda_2 (= gamma_crit(1), rank-1 consensus threshold)
      - `gamma_nys`: Tr(K_+) over all positive non-trivial eigenvalues (or top-`dim` when `dim` given
        in `gamma_nys_top_dim`; exact Nyström t=1/2 trace match on the spectrahedron)
      - `wf_tau`: water-filling Lagrange threshold tau(gamma)
      - `wf_rank`: exact active rank k*(gamma)
      - `wf_pr`: exact predicted participation ratio of the spectrahedron minimizer
    """
    Kt_sym = 0.5 * (np.asarray(Kt_tt, dtype=np.float64) + np.asarray(Kt_tt, dtype=np.float64).T)
    ev = np.linalg.eigvalsh(Kt_sym)[::-1]
    fiedler_gap = float(ev[0] - ev[1]) if len(ev) >= 2 else 0.0
    # Drop stationary mode only when top eigenvalue is ~1 and matrix has >= 3 modes
    lam = ev[1:] if (len(ev) >= 3 and ev[0] > 0.999) else ev
    pos_lam = lam[lam > 0.0]
    gamma_nys = float(np.sum(pos_lam))
    gamma_nys_top = float(np.sum(pos_lam[: int(dim)])) if dim is not None else gamma_nys

    if len(lam) == 0 or gamma <= 0.0:
        return {
            "fiedler_gap": fiedler_gap,
            "gamma_nys": gamma_nys,
            "gamma_nys_top_dim": gamma_nys_top,
            "n_pos_eigs": float(len(pos_lam)),
            "wf_tau": float(ev[0]) if len(ev) else 0.0,
            "wf_rank": 1,
            "wf_pr": 1.0,
        }

    csum = np.cumsum(lam)
    k_star = 1
    tau = float(lam[0]) - float(gamma)
    for k in range(1, len(lam) + 1):
        cand_tau = (float(csum[k - 1]) - float(gamma)) / float(k)
        if cand_tau < float(lam[k - 1]) and (k == len(lam) or cand_tau >= float(lam[k])):
            k_star = k
            tau = cand_tau
            break
    sig = np.maximum(lam - tau, 0.0)
    p = sig / max(float(sig.sum()), 1e-12)
    wf_pr = float(1.0 / max(float(np.sum(p * p)), 1e-12))
    return {
        "fiedler_gap": fiedler_gap,
        "gamma_nys": gamma_nys,
        "gamma_nys_top_dim": gamma_nys_top,
        "n_pos_eigs": float(len(pos_lam)),
        "wf_tau": tau,
        "wf_rank": int(k_star),
        "wf_pr": wf_pr,
    }


def solve_burg_logdet_lohe(
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    dim: int = 128,
    alpha: float = 3.0,
    eps_scale: float = 0.2,
    gamma_mean: float = 0.5,
    steps: int = 350,
    query_steps: int = 150,
    dt: float = 0.20,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, FrozenBurgBath, Dict[str, float]]:
    """
    Purely local, zero-eigendecomposition Burg Log-Det Lohe oscillator solver on (S^{dim-1})^N:
      E(Z) = -(1/2N) Tr(K Z Z^T) - (alpha / 2D) log det(C + eps I_D) + (gamma_mean / 2) ||z_bar||^2
    where C = (1/N) Z^T Z and eps = eps_scale / dim.

    In the unregularized spectrahedron relaxation (eps = 0, D = N), the exact minimizer
    is the strictly full-rank Graph Laplacian Resolvent (tau I - K)^{-1} for all alpha > 0.
    With finite ridge eps = eps_scale / dim > 0 (required for well-conditioning when D < N),
    the log-det barrier is finite, so sufficiently small alpha (e.g., alpha <= 0.5) can still
    collapse to low effective rank; moderate alpha (e.g., alpha in [1.0, 3.0]) preserves high PR.
    Inductive query rows in Kt_at settle deterministically from `row_l2_normalize(Kt_at @ Z_anc)`,
    guaranteeing exact 0.0 anchor drift and exact 0.0 inter-query transductive drift.
    """
    Kt_tt = np.asarray(Kt_tt, dtype=np.float64)
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(int(seed))
    Z = row_l2_normalize(rng.standard_normal((n_tr, int(dim))))
    eps = float(eps_scale) / float(dim)
    I_D = np.eye(int(dim), dtype=np.float64)

    def _energy(Z_cur: np.ndarray) -> float:
        C_cur = (Z_cur.T @ Z_cur) / float(n_tr)
        _, ld = np.linalg.slogdet(C_cur + eps * I_D)
        m_cur = Z_cur.mean(axis=0)
        return (
            (-0.5 / float(n_tr)) * float(np.sum(Z_cur * (Kt_tt @ Z_cur)))
            - 0.5 * (float(alpha) / float(dim)) * float(ld)
            + 0.5 * float(gamma_mean) * float(m_cur @ m_cur)
        )

    e0 = _energy(Z)
    tr_run = 0
    for st in range(int(steps)):
        C = (Z.T @ Z) / float(n_tr)
        C_inv = np.linalg.inv(C + eps * I_D)
        m = Z.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z) + (float(alpha) / float(dim)) * (Z @ C_inv) - float(gamma_mean) * m
        V = _tangent_project(Z, G)
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(float(dt), 0.5 / max(vmax, 1e-12))
        Zn = row_l2_normalize(Z + step * V)
        mx = float(np.linalg.norm(Zn - Z, axis=1).max())
        Z = Zn
        tr_run = st + 1
        if mx < tol and st >= 30:
            break
    e1 = _energy(Z)

    C_anc = (Z.T @ Z) / float(n_tr)
    C_inv = np.linalg.inv(C_anc + eps * I_D)
    m_anc = Z.mean(axis=0, keepdims=True)
    bath = FrozenBurgBath(
        Z_anc=Z.copy(),
        C_inv=C_inv,
        m_anc=m_anc,
        alpha=float(alpha),
        eps=eps,
        gamma_mean=float(gamma_mean),
    )
    info = {
        "energy_init": e0,
        "energy_final": e1,
        "energy_delta": e1 - e0,
        "train_pr": participation_ratio(Z),
        "train_steps": float(tr_run),
    }

    if Kt_at is None:
        return Z, bath, info

    Z_all = insert_online_burg_lohe(Kt_at, bath, steps=query_steps, dt=dt, tol=tol)
    return Z_all, bath, info


def insert_online_burg_lohe(
    k_new: np.ndarray,
    bath: FrozenBurgBath,
    steps: int = 150,
    dt: float = 0.20,
    tol: float = 1e-4,
) -> np.ndarray:
    """
    Strictly row-wise, zero-drift inductive insertion into a FrozenBurgBath.
    Each row settles independently from `row_l2_normalize(k_row @ bath.Z_anc)`,
    guaranteeing 0.0 anchor drift and 0.0 coupling between distinct query rows.
    """
    k = np.asarray(k_new, dtype=np.float64)
    single = k.ndim == 1
    if single:
        k = k[None, :]
    pull = k @ bath.Z_anc
    pnorm = np.linalg.norm(pull, axis=1, keepdims=True)
    iso = (pnorm[:, 0] < 1e-12)
    z = np.where(pnorm > 1e-12, pull / np.maximum(pnorm, 1e-12), 0.0)
    dim = bath.Z_anc.shape[1]

    active = ~iso
    for st in range(int(steps)):
        if not np.any(active):
            break
        g = pull + (bath.alpha / float(dim)) * (z @ bath.C_inv) - bath.gamma_mean * bath.m_anc
        v = _tangent_project(z, g)
        # Strictly row-wise adaptive step cap & row-wise stopping so rows NEVER couple!
        vnorm = np.linalg.norm(v, axis=1, keepdims=True)
        step = np.minimum(float(dt), 0.5 / np.maximum(vnorm, 1e-12))
        zn = row_l2_normalize(z + step * v)
        row_diff = np.linalg.norm(zn - z, axis=1)
        z = np.where(active[:, None], zn, z)
        if st >= 20:
            active = active & (row_diff >= tol)
    z[iso] = 0.0
    return z[0] if single else z


def adiabatic_burg_step(
    bath_prev: FrozenBurgBath,
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    steps: int = 15,
    query_steps: int = 40,
    dt: float = 0.20,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, FrozenBurgBath, Dict[str, float]]:
    """
    Warm-started adiabatic Burg Log-Det Lohe tracking step for an evolving
    world coupling graph K(t) (dK/dt != 0).

    Continues the local Burg ODE smoothly from `bath_prev.Z_anc` without
    recomputing eigendecompositions (avoiding discontinuous eigenspace jumps
    observed in recomputed `eigh`), returning the updated bath and step-to-step
    frame cosine. Note: when a downstream Procrustes interface R_0 is held
    frozen to t=0 anchors and t=0 anchors are already rich, zero-drift online
    insertion into the frozen t=0 bath (`insert_online_burg_lohe`) can
    outperform anchor tracking by avoiding drift relative to R_0.
    """
    Kt_tt = np.asarray(Kt_tt, dtype=np.float64)
    Z_prev = bath_prev.Z_anc
    n_tr, dim = Z_prev.shape
    Z = Z_prev.copy()
    eps = bath_prev.eps
    alpha = bath_prev.alpha
    gamma_mean = bath_prev.gamma_mean
    I_D = np.eye(dim, dtype=np.float64)

    for _ in range(int(steps)):
        C = (Z.T @ Z) / float(n_tr)
        C_inv = np.linalg.inv(C + eps * I_D)
        m = Z.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z) + (alpha / float(dim)) * (Z @ C_inv) - gamma_mean * m
        V = _tangent_project(Z, G)
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(float(dt), 0.5 / max(vmax, 1e-12))
        Z = row_l2_normalize(Z + step * V)

    C_anc = (Z.T @ Z) / float(n_tr)
    C_inv = np.linalg.inv(C_anc + eps * I_D)
    m_anc = Z.mean(axis=0, keepdims=True)
    new_bath = FrozenBurgBath(
        Z_anc=Z.copy(),
        C_inv=C_inv,
        m_anc=m_anc,
        alpha=alpha,
        eps=eps,
        gamma_mean=gamma_mean,
    )
    frame_cos = float(np.mean(np.sum(Z * Z_prev, axis=1)))
    info = {
        "frame_cos": frame_cos,
        "train_pr": participation_ratio(Z),
    }
    if Kt_at is None:
        return Z, new_bath, info
    Z_all = insert_online_burg_lohe(Kt_at, new_bath, steps=query_steps, dt=dt, tol=tol)
    return Z_all, new_bath, info


def solve_tikhonov_resolvent(
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    dim: int = 128,
    delta: float = 1.0,
    eta: float = 0.05,
) -> Tuple[np.ndarray, NystromBath]:
    """
    Closed-form floor-free Graph Laplacian Resolvent manifold on S^{dim-1}
    (exact spectral optimum of Burg Log-Det Lohe):
      G* propto (tau I - K)^{-1},  tau = lambda_max + delta
      P_op = U diag( 1 / ((max(lambda, 0) + eta) * sqrt(tau - lambda)) )
    """
    Kt_sym = 0.5 * (np.asarray(Kt_tt, dtype=np.float64) + np.asarray(Kt_tt, dtype=np.float64).T)
    n_tr = Kt_sym.shape[0]
    start = 1 if (n_tr > int(dim) + 2) else 0
    d_eff = min(int(dim), n_tr - start)
    evals, evecs = eigh(Kt_sym, subset_by_index=[n_tr - (d_eff + start), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    if start == 1 and evals[0] <= 0.999:
        start = 0
    lam = evals[start : start + d_eff]
    U = _canonicalize_eigenvector_signs(evecs[:, start : start + d_eff])
    # Restrict out-of-sample operator weight to nonnegative spectrum so negative eigenvalues do not mix signs
    pos_mask = lam > 0.0
    tau = float(lam[0]) + float(delta)
    w_in = np.where(pos_mask, 1.0 / np.sqrt(np.maximum(tau - lam, 1e-6)), 0.0)
    w_op = np.where(pos_mask, w_in / (np.maximum(lam, 0.0) + float(eta)), 0.0)
    Z_tr = row_l2_normalize(U * w_in[None, :])
    P_op = U * w_op[None, :]
    bath = NystromBath(Z_anc=Z_tr, P_op=P_op, eigvals=lam)
    if Kt_at is None:
        return Z_tr, bath
    Z_all = row_l2_normalize(np.asarray(Kt_at, dtype=np.float64) @ P_op)
    return Z_all, bath


def solve_tikhonov_heat_kernel(
    Kt_tt: np.ndarray,
    Kt_at: Optional[np.ndarray] = None,
    dim: int = 128,
    beta: float = 2.0,
    eta: float = 0.05,
) -> Tuple[np.ndarray, NystromBath]:
    """
    Closed-form floor-free Graph Heat Kernel manifold on S^{dim-1}
    (exact spectral optimum of Von Neumann Entropic Lohe):
      G* propto exp(beta K)
      P_op = U diag( exp(0.5 * beta * lambda) / (max(lambda, 0) + eta) )  on lambda > 0
    """
    Kt_sym = 0.5 * (np.asarray(Kt_tt, dtype=np.float64) + np.asarray(Kt_tt, dtype=np.float64).T)
    n_tr = Kt_sym.shape[0]
    start = 1 if (n_tr > int(dim) + 2) else 0
    d_eff = min(int(dim), n_tr - start)
    evals, evecs = eigh(Kt_sym, subset_by_index=[n_tr - (d_eff + start), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    if start == 1 and evals[0] <= 0.999:
        start = 0
    lam = evals[start : start + d_eff]
    U = _canonicalize_eigenvector_signs(evecs[:, start : start + d_eff])
    pos_mask = lam > 0.0
    w_in = np.where(pos_mask, np.exp(0.5 * float(beta) * lam), 0.0)
    w_op = np.where(pos_mask, w_in / (np.maximum(lam, 0.0) + float(eta)), 0.0)
    Z_tr = row_l2_normalize(U * w_in[None, :])
    P_op = U * w_op[None, :]
    bath = NystromBath(Z_anc=Z_tr, P_op=P_op, eigvals=lam)
    if Kt_at is None:
        return Z_tr, bath
    Z_all = row_l2_normalize(np.asarray(Kt_at, dtype=np.float64) @ P_op)
    return Z_all, bath


def solve_directed_bipartite_product_sphere(
    M: np.ndarray,
    dim: int = 128,
    power: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Jordan-Wielandt directed bipartite product-sphere manifold on S^{d/2-1} x S^{d/2-1}:
      E = [ row_l2_normalize(U_r Sigma_r^power) / sqrt(2)  ||  row_l2_normalize(V_r Sigma_r^power) / sqrt(2) ]
    For a square directed affinity / shifted-PMI matrix M (N x N), encodes incoming-past (U)
    and outgoing-future (V) directional fibers on orthogonal hemispheres of S^{2r-1},
    satisfying the exact Lean 4 harmonic-mean PR lower bound:
      2 / (1/PR_L + 1/PR_R) <= PR(E), with equality iff G(Z_L) == G(Z_R).
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Expected square directed coupling matrix (N, N), got {M.shape}")
    r = min(int(dim) // 2, M.shape[0])
    if r < 1:
        raise ValueError(f"dim must be >= 2, got {dim}")
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    w = np.power(np.maximum(s[:r], 1e-12), float(power))
    Z_L = row_l2_normalize(U[:, :r] * w[None, :])
    Z_R = row_l2_normalize(Vt[:r, :].T * w[None, :])
    E = np.hstack([Z_L, Z_R]) / np.sqrt(2.0)

    pr_l = participation_ratio(Z_L)
    pr_r = participation_ratio(Z_R)
    pr_e = participation_ratio(E)
    pr_harm = 2.0 / (1.0 / pr_l + 1.0 / pr_r)
    return E, {
        "half_dim": float(r),
        "pr_left": pr_l,
        "pr_right": pr_r,
        "pr_harmonic_lower_bound": pr_harm,
        "pr_product_sphere": pr_e,
        "pr_asymmetry_gain": pr_e - pr_harm,
    }

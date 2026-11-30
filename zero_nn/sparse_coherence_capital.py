"""
Sparse Full-Vocabulary & Sentence Coherence Capital Solvers on S^{D-1} and S^{d-1} x S^{d-1}.

Scales Foundation/Rung0_Substrate/CoherenceCapitalPlatonicLohe.lean (`C_p(Z) = I_phi(Z) * PR(Z)^p`)
directly to large sparse co-occurrence graphs (e.g., V = 50,257 GPT-2 vocabulary tokens with >10M
nonzeros) with O(nnz * D + V * D^2) work per step, zero dense V x V allocations, zero SVD, zero QR,
and zero coupling-strength hyperparameter gamma:

  1. `solve_sparse_coherence_capital`:
     Symmetric sparse coupling M_sym on (S^{D-1})^V via certified CapitalLegal monotone ascent.
  2. `solve_sparse_directed_coherence_capital`:
     Alternating Gauss-Seidel Jordan-Wielandt bipartite Coherence Capital ascent on
     S^{d-1} x S^{d-1} (d = dim // 2; outgoing speaking sphere U x incoming listening sphere W):
         C_p^{JW}(U, W) = (2 <M_dir, U W^T>) * ((N_eff)^2 / ||U^T U + W^T W||_F^2)^p,
     where N_eff = |has_out| + |has_in| counts active nodes across both fibers, and holding one
     fiber fixed makes the sparse alignment linear in the other fiber, so all backtracking line-
     search trials and inner micro-steps require ZERO extra sparse matmuls.
  3. `insert_online_sparse_directed_coherence_capital`:
     Zero-drift (0.0 anchor drift, 0.0 inter-query drift) frozen-bath online insertion for
     previously unseen tokens given only their sparse outgoing/incoming co-occurrence rows.
  4. `embed_sentence_coherence_capital`:
     Zero-NN sentence/combination embedding on top of a unit-sphere token atlas:
       - Tier 1 (`mean`, `sif_consensus`, `frozen_bath`): Growth.lean S^{D-1} consensus spawn
         and frozen-bath Coherence Capital relaxation (removes generic English frequency cone).
       - Tier 2 (`ordered_uv_phase`, `ordered_causal`): Order-sensitive zero-NN embeddings using
         UV positional phase rotation (M8) or directed Speaking(U)->Listening(W) transitions +
         causal running-sum nematic relaxation.

Every iterative step enforces strict float64 CapitalLegal monotonicity (`logC_cand >= logC`) and
exact internal Frobenius normalization of M, giving exact invariance under M -> c M (c > 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .causal_nematic import causal_nematic_lohe_rollout
from .nematic_lohe import row_l2_normalize


@dataclass(frozen=True)
class SparseCoherenceCapitalBath:
    """Frozen symmetric sparse Coherence Capital equilibrium on (S^{D-1})^V."""

    Z_anchors: np.ndarray          # (V, D) float32/float64 unit-norm rows
    C_cov: np.ndarray              # (D, D) float64 active-row covariance Z_act^T Z_act
    active_mask: np.ndarray        # (V,) bool
    n_active: int
    p: float
    gamma_self: float              # self-determined gamma in original M scale
    I_phi: float                   # phase alignment <M, Z Z^T> in original M scale
    pr_active: float               # active-token participation ratio
    log_capital: float             # log C_p in original M scale
    log_capital_history: Tuple[float, ...]
    monotone_legal: bool
    n_spmm: int
    n_accepted_steps: int
    n_rejected_steps: int
    degree_norm: bool
    scale_factor: float


@dataclass(frozen=True)
class SparseDirectedCoherenceCapitalBath:
    """Frozen directed Jordan-Wielandt Coherence Capital equilibrium on S^{d-1} x S^{d-1}."""

    Z_concat: np.ndarray           # (V, 2d) unit-norm concatenation [U/sqrt(2) || W/sqrt(2)]
    U_out: np.ndarray              # (V, d) outgoing/speaking fiber (unit on has_out, 0 else)
    W_in: np.ndarray               # (V, d) incoming/listening fiber (unit on has_in, 0 else)
    C_jw: np.ndarray               # (d, d) float64 U^T U + W^T W over active fibers
    has_out: np.ndarray            # (V,) bool
    has_in: np.ndarray             # (V,) bool
    active_mask: np.ndarray        # (V,) bool (has_out | has_in)
    n_eff: int                     # int(has_out.sum() + has_in.sum())
    p: float
    gamma_self: float              # self-determined Jordan-Wielandt gamma in original M scale
    I_phi: float                   # 2 <M_dir, U W^T> in original M scale
    pr_jw: float                   # (n_eff)^2 / ||C_jw||_F^2
    log_capital: float             # log C_p^{JW} in original M scale
    log_capital_history: Tuple[float, ...]
    monotone_legal: bool
    n_spmm: int
    n_accepted_steps: int
    n_rejected_steps: int
    degree_norm: bool
    scale_factor: float


def _row_l2_norm_masked(X: np.ndarray, mask: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize rows where mask is True to unit L2 norm; zero out rows where mask is False."""
    out = np.zeros_like(X)
    if np.any(mask):
        Xm = X[mask]
        norms = np.linalg.norm(Xm, axis=1, keepdims=True)
        safe = norms > eps
        out_m = np.zeros_like(Xm)
        if np.any(safe[:, 0]):
            out_m[safe[:, 0]] = Xm[safe[:, 0]] / norms[safe[:, 0]]
        out[mask] = out_m
    return out


def _tangent_proj_inplace_safe(Z: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Unit-sphere tangent projection G - <Z, G> Z row-wise."""
    dots = np.sum(Z * G, axis=1, keepdims=True)
    return G - dots * Z


def _sparse_frob_norm(M: sp.csr_matrix) -> float:
    if M.nnz == 0:
        return 0.0
    data64 = M.data.astype(np.float64, copy=False)
    return float(math.sqrt(float(np.dot(data64, data64))))


def _sym_degree_normalize(M: sp.csr_matrix) -> sp.csr_matrix:
    d = np.asarray(M.sum(axis=1)).ravel().astype(np.float64)
    inv_s = np.where(d > 0.0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    D = sp.diags(inv_s)
    return (D @ M @ D).tocsr()


def _bip_degree_normalize(M: sp.csr_matrix) -> sp.csr_matrix:
    dr = np.asarray(M.sum(axis=1)).ravel().astype(np.float64)
    dc = np.asarray(M.sum(axis=0)).ravel().astype(np.float64)
    ir = np.where(dr > 0.0, 1.0 / np.sqrt(np.maximum(dr, 1e-12)), 0.0)
    ic = np.where(dc > 0.0, 1.0 / np.sqrt(np.maximum(dc, 1e-12)), 0.0)
    return (sp.diags(ir) @ M @ sp.diags(ic)).tocsr()


def solve_sparse_coherence_capital(
    M_sym: sp.spmatrix,
    dim: int = 256,
    p: float = 0.5,
    steps: int = 60,
    seed: int = 42,
    tol: float = 1e-6,
    degree_norm: bool = False,
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, SparseCoherenceCapitalBath]:
    """
    Build a full-vocabulary unit-sphere embedding space from a sparse symmetric coupling matrix
    M_sym purely by certified CapitalLegal monotone ascent on C_p(Z) = I_phi(Z) * PR(Z)^p.

    Zero SVD, zero QR, zero gamma hyperparameter; exact M -> c M (c > 0) scale invariance.
    """
    if not sp.issparse(M_sym):
        raise TypeError("M_sym must be a scipy.sparse matrix.")
    M_csr = M_sym.tocsr()
    V, V2 = M_csr.shape
    if V != V2 or V == 0:
        raise ValueError(f"M_sym must be non-empty square, got shape {M_csr.shape}.")
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}.")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"p must be finite and >= 0, got {p}.")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")
    if not np.all(np.isfinite(M_csr.data)):
        raise ValueError("M_sym contains non-finite entries.")

    # Symmetrize defensively so alignment gradient matches exact derivative
    M_csr = (0.5 * (M_csr + M_csr.T)).tocsr()
    M_csr.eliminate_zeros()

    row_abs = np.asarray(np.abs(M_csr).sum(axis=1)).ravel()
    active_mask = row_abs > 0.0
    n_active = int(active_mask.sum())
    if n_active == 0:
        raise ValueError("M_sym has zero active rows.")

    M_a = M_csr[active_mask][:, active_mask].tocsr()
    if degree_norm:
        M_a = _sym_degree_normalize(M_a)
        scale_factor = 1.0
    else:
        scale_factor = _sparse_frob_norm(M_a)
        if scale_factor <= 0.0:
            raise ValueError("M_sym active submatrix has zero Frobenius norm.")
        M_a = M_a.copy()
        M_a.data = (M_a.data.astype(np.float64) / scale_factor).astype(dtype)

    M_work = M_a.astype(dtype, copy=False)
    rng = np.random.default_rng(seed)
    Za = rng.standard_normal((n_active, dim)).astype(dtype)
    Za = row_l2_normalize(Za).astype(dtype, copy=False)

    MZa = M_work @ Za
    n_spmm = 1
    I_phi = float(np.sum(Za * MZa, dtype=np.float64))
    if I_phi <= 0.0:
        # One alignment orientation step (positive semi-step in M Z direction)
        pnorms = np.linalg.norm(MZa, axis=1, keepdims=True)
        valid = pnorms[:, 0] > 1e-12
        if np.any(valid):
            Za[valid] = (MZa[valid] / pnorms[valid]).astype(dtype, copy=False)
        MZa = M_work @ Za
        n_spmm += 1
        I_phi = float(np.sum(Za * MZa, dtype=np.float64))
    if I_phi <= 0.0:
        raise ValueError(
            "Unable to obtain positive initial phase alignment I_phi > 0 on M_sym; "
            "matrix may be negative semidefinite."
        )

    C_cov = (Za.T @ Za).astype(np.float64)
    frob2 = float(np.sum(C_cov * C_cov))
    na_f = float(n_active)
    log_scale = math.log(scale_factor) if scale_factor > 0.0 else 0.0
    logC = math.log(I_phi) + p_val * math.log((na_f * na_f) / max(frob2, 1e-30))
    history = [logC + log_scale]

    eta_init = 0.8
    monotone_legal = True
    n_acc = 0
    n_rej = 0

    for it in range(steps):
        prev_logC_outer = logC
        scale_rep = (2.0 * p_val * I_phi) / max(frob2, 1e-30)
        g = MZa - np.asarray(scale_rep, dtype=dtype) * (Za @ C_cov.astype(dtype))
        g_tan = _tangent_proj_inplace_safe(Za, g)
        rn = np.linalg.norm(g_tan, axis=1, keepdims=True)
        med = float(np.median(rn)) + 1e-12
        d = g_tan / (rn + np.asarray(0.25 * med, dtype=dtype))

        eta = eta_init
        accepted = False
        for _bt in range(10):
            Z_cand = row_l2_normalize(Za + np.asarray(eta, dtype=dtype) * d).astype(dtype, copy=False)
            MZ_c = M_work @ Z_cand
            n_spmm += 1
            I_c = float(np.sum(Z_cand * MZ_c, dtype=np.float64))
            if I_c > 0.0:
                Cc = (Z_cand.T @ Z_cand).astype(np.float64)
                f2_c = float(np.sum(Cc * Cc))
                logC_c = math.log(I_c) + p_val * math.log((na_f * na_f) / max(f2_c, 1e-30))
                if logC_c >= logC:
                    Za, MZa, I_phi, C_cov, frob2, logC = Z_cand, MZ_c, I_c, Cc, f2_c, logC_c
                    accepted = True
                    n_acc += 1
                    eta_init = min(eta * 1.15, 2.0)
                    history.append(logC + log_scale)
                    break
            eta *= 0.5
        if not accepted:
            n_rej += 1
            eta_init = max(eta_init * 0.5, 1e-5)
            history.append(logC + log_scale)
            if eta_init <= 1e-5:
                break
        elif (logC - prev_logC_outer) < tol and it >= 5:
            break

    for k in range(1, len(history)):
        if history[k] < history[k - 1]:
            monotone_legal = False

    # Place active embeddings and deterministic unit-sphere probes for isolated tokens
    rng_iso = np.random.default_rng(seed + 9999)
    Z_full = row_l2_normalize(rng_iso.standard_normal((V, dim)).astype(dtype)).astype(dtype, copy=False)
    Z_full[active_mask] = Za

    I_orig = I_phi * scale_factor
    pr_act = (na_f * na_f) / max(frob2, 1e-30)
    gamma_orig = (2.0 * p_val * na_f * I_orig) / max(frob2, 1e-30)

    bath = SparseCoherenceCapitalBath(
        Z_anchors=Z_full.copy(),
        C_cov=C_cov.copy(),
        active_mask=active_mask.copy(),
        n_active=n_active,
        p=p_val,
        gamma_self=float(gamma_orig),
        I_phi=float(I_orig),
        pr_active=float(pr_act),
        log_capital=float(logC + log_scale),
        log_capital_history=tuple(history),
        monotone_legal=bool(monotone_legal),
        n_spmm=int(n_spmm),
        n_accepted_steps=int(n_acc),
        n_rejected_steps=int(n_rej),
        degree_norm=bool(degree_norm),
        scale_factor=float(scale_factor),
    )
    return Z_full, bath


def solve_sparse_directed_coherence_capital(
    M_dir: sp.spmatrix,
    dim: int = 256,
    p: float = 0.5,
    steps: int = 60,
    inner_steps: int = 2,
    seed: int = 42,
    tol: float = 1e-7,
    degree_norm: bool = False,
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, SparseDirectedCoherenceCapitalBath]:
    """
    Build a directed bipartite product-sphere (S^{d-1} x S^{d-1}, d = dim // 2) embedding space
    from a sparse directed coupling matrix M_dir purely via Alternating Gauss-Seidel Jordan-Wielandt
    Coherence Capital ascent:
        C_p^{JW}(U, W) = (2 <M_dir, U W^T>) * ((N_eff)^2 / ||U^T U + W^T W||_F^2)^p.

    Holding W fixed during the U half-step (and U fixed during the W half-step) makes alignment
    exact and linear in the active fiber, so all backtracking trials & inner micro-steps cost
    ZERO extra sparse matrix multiplications.

    Guarantees:
      - Zero SVD, zero QR, zero gamma hyperparameter.
      - Exact M_dir -> c M_dir (c > 0) scale invariance via internal Frobenius normalization.
      - Strict float64 CapitalLegal monotone ascent (logC_cand >= logC) on every accepted update.
    """
    if not sp.issparse(M_dir):
        raise TypeError("M_dir must be a scipy.sparse matrix.")
    M_csr = M_dir.tocsr(copy=True)
    V, V2 = M_csr.shape
    if V != V2 or V == 0:
        raise ValueError(f"M_dir must be non-empty square, got shape {M_csr.shape}.")
    if dim < 4 or dim % 2 != 0:
        raise ValueError(f"dim must be an even integer >= 4, got {dim}.")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"p must be finite and >= 0, got {p}.")
    if steps < 0 or inner_steps < 1:
        raise ValueError(f"Expected steps >= 0 and inner_steps >= 1, got {steps}, {inner_steps}.")
    if not np.all(np.isfinite(M_csr.data)):
        raise ValueError("M_dir contains non-finite entries.")

    rdim = dim // 2
    M_csr.eliminate_zeros()
    has_out = np.asarray(np.abs(M_csr).sum(axis=1)).ravel() > 0.0
    has_in = np.asarray(np.abs(M_csr).sum(axis=0)).ravel() > 0.0
    active_mask = has_out | has_in
    n_active = int(active_mask.sum())
    if n_active == 0 or not np.any(has_out) or not np.any(has_in):
        raise ValueError("M_dir must have at least one non-zero entry.")

    M_a = M_csr[active_mask][:, active_mask].tocsr()
    if degree_norm:
        M_a = _bip_degree_normalize(M_a)
        scale_factor = 1.0
    else:
        scale_factor = _sparse_frob_norm(M_a)
        if scale_factor <= 0.0:
            raise ValueError("M_dir active submatrix has zero Frobenius norm.")
        M_a = M_a.copy()
        M_a.data = (M_a.data.astype(np.float64) / scale_factor).astype(dtype)

    M_work = M_a.astype(dtype, copy=False)
    MT_work = M_work.T.tocsr()
    has_l = has_out[active_mask]
    has_r = has_in[active_mask]
    n_eff = int(has_l.sum()) + int(has_r.sum())
    n_eff_f = float(n_eff)

    rng = np.random.default_rng(seed)
    U = _row_l2_norm_masked(rng.standard_normal((n_active, rdim)).astype(dtype), has_l)
    W = _row_l2_norm_masked(rng.standard_normal((n_active, rdim)).astype(dtype), has_r)

    MW = M_work @ W
    n_spmm = 1
    I_phi = 2.0 * float(np.sum(U * MW, dtype=np.float64))
    if I_phi <= 0.0:
        U = _row_l2_norm_masked(MW, has_l)
        I_phi = 2.0 * float(np.sum(U * MW, dtype=np.float64))
    if I_phi <= 0.0:
        # Fallback: align W to M^T U if initial MW happened to vanish on has_l
        U = _row_l2_norm_masked(rng.standard_normal((n_active, rdim)).astype(dtype), has_l)
        MTU_tmp = MT_work @ U
        n_spmm += 1
        W = _row_l2_norm_masked(MTU_tmp, has_r)
        MW = M_work @ W
        n_spmm += 1
        I_phi = 2.0 * float(np.sum(U * MW, dtype=np.float64))
    if I_phi <= 0.0:
        raise ValueError("Unable to obtain positive initial Jordan-Wielandt alignment I_phi > 0.")

    C_u = (U.T @ U).astype(np.float64)
    C_w = (W.T @ W).astype(np.float64)
    C_jw = C_u + C_w
    frob2 = float(np.sum(C_jw * C_jw))
    log_scale = math.log(scale_factor) if scale_factor > 0.0 else 0.0
    logC = math.log(I_phi) + p_val * math.log((n_eff_f * n_eff_f) / max(frob2, 1e-30))
    history = [logC + log_scale]

    eta_u, eta_w = 1.0, 1.0
    n_acc = 0
    n_rej = 0

    for it in range(steps):
        prev_logC_outer = logC

        # Half-step 1: Update U with W and MW fixed (ZERO extra SpMMs!)
        for _ in range(inner_steps):
            scale_rep = np.asarray((2.0 * p_val * I_phi) / max(frob2, 1e-30), dtype=dtype)
            gU = MW - scale_rep * (U @ C_jw.astype(dtype))
            gU_t = _tangent_proj_inplace_safe(U, gU)
            gU_t[~has_l] = 0.0
            rn = np.linalg.norm(gU_t, axis=1, keepdims=True)
            med = float(np.median(rn[has_l])) + 1e-12
            dU = gU_t / (rn + np.asarray(0.15 * med, dtype=dtype))

            eta = eta_u
            accepted = False
            for _bt in range(10):
                Uc = _row_l2_norm_masked(U + np.asarray(eta, dtype=dtype) * dU, has_l)
                Ic = 2.0 * float(np.sum(Uc * MW, dtype=np.float64))
                if Ic > 0.0:
                    Cu_c = (Uc.T @ Uc).astype(np.float64)
                    Cjw_c = Cu_c + C_w
                    f2c = float(np.sum(Cjw_c * Cjw_c))
                    logCc = math.log(Ic) + p_val * math.log((n_eff_f * n_eff_f) / max(f2c, 1e-30))
                    if logCc >= logC:
                        U, I_phi, C_u, C_jw, frob2, logC = Uc, Ic, Cu_c, Cjw_c, f2c, logCc
                        accepted = True
                        n_acc += 1
                        eta_u = min(eta * 1.25, 4.0)
                        break
                eta *= 0.5
            if not accepted:
                n_rej += 1
                eta_u = max(eta_u * 0.5, 1e-5)

        MTU = MT_work @ U
        n_spmm += 1

        # Half-step 2: Update W with U and MTU fixed (ZERO extra SpMMs!)
        for _ in range(inner_steps):
            scale_rep = np.asarray((2.0 * p_val * I_phi) / max(frob2, 1e-30), dtype=dtype)
            gW = MTU - scale_rep * (W @ C_jw.astype(dtype))
            gW_t = _tangent_proj_inplace_safe(W, gW)
            gW_t[~has_r] = 0.0
            rn = np.linalg.norm(gW_t, axis=1, keepdims=True)
            med = float(np.median(rn[has_r])) + 1e-12
            dW = gW_t / (rn + np.asarray(0.15 * med, dtype=dtype))

            eta = eta_w
            accepted = False
            for _bt in range(10):
                Wc = _row_l2_norm_masked(W + np.asarray(eta, dtype=dtype) * dW, has_r)
                Ic = 2.0 * float(np.sum(Wc * MTU, dtype=np.float64))
                if Ic > 0.0:
                    Cw_c = (Wc.T @ Wc).astype(np.float64)
                    Cjw_c = C_u + Cw_c
                    f2c = float(np.sum(Cjw_c * Cjw_c))
                    logCc = math.log(Ic) + p_val * math.log((n_eff_f * n_eff_f) / max(f2c, 1e-30))
                    if logCc >= logC:
                        W, I_phi, C_w, C_jw, frob2, logC = Wc, Ic, Cw_c, Cjw_c, f2c, logCc
                        accepted = True
                        n_acc += 1
                        eta_w = min(eta * 1.25, 4.0)
                        break
                eta *= 0.5
            if not accepted:
                n_rej += 1
                eta_w = max(eta_w * 0.5, 1e-5)

        history.append(logC + log_scale)
        if it + 1 < steps:
            if (logC - prev_logC_outer) < tol and it >= 5:
                break
            MW = M_work @ W
            n_spmm += 1

    monotone_legal = all(history[k] >= history[k - 1] for k in range(1, len(history)))

    U_full = np.zeros((V, rdim), dtype=dtype)
    W_full = np.zeros((V, rdim), dtype=dtype)
    U_full[active_mask] = U
    W_full[active_mask] = W

    # Product-sphere concatenation on S^{dim-1}: [U/sqrt(2) || W/sqrt(2)] normalized
    inv_sqrt2 = np.asarray(1.0 / math.sqrt(2.0), dtype=dtype)
    E_act = np.concatenate([U * inv_sqrt2, W * inv_sqrt2], axis=1)
    E_act = row_l2_normalize(E_act).astype(dtype, copy=False)

    rng_iso = np.random.default_rng(seed + 9999)
    Z_concat = row_l2_normalize(rng_iso.standard_normal((V, dim)).astype(dtype)).astype(dtype, copy=False)
    Z_concat[active_mask] = E_act

    I_orig = I_phi * scale_factor
    pr_jw = (n_eff_f * n_eff_f) / max(frob2, 1e-30)
    gamma_orig = (2.0 * p_val * n_eff_f * I_orig) / max(frob2, 1e-30)

    bath = SparseDirectedCoherenceCapitalBath(
        Z_concat=Z_concat.copy(),
        U_out=U_full.copy(),
        W_in=W_full.copy(),
        C_jw=C_jw.copy(),
        has_out=has_out.copy(),
        has_in=has_in.copy(),
        active_mask=active_mask.copy(),
        n_eff=n_eff,
        p=p_val,
        gamma_self=float(gamma_orig),
        I_phi=float(I_orig),
        pr_jw=float(pr_jw),
        log_capital=float(logC + log_scale),
        log_capital_history=tuple(history),
        monotone_legal=bool(monotone_legal),
        n_spmm=int(n_spmm),
        n_accepted_steps=int(n_acc),
        n_rejected_steps=int(n_rej),
        degree_norm=bool(degree_norm),
        scale_factor=float(scale_factor),
    )
    return Z_concat, bath


def insert_online_sparse_directed_coherence_capital(
    M_out_cross: sp.spmatrix,
    M_in_cross: sp.spmatrix,
    bath: SparseDirectedCoherenceCapitalBath,
    query_steps: int = 25,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly row-wise, zero-drift online insertion of M unseen tokens into a frozen
    SparseDirectedCoherenceCapitalBath given their sparse outgoing rows M_out_cross (M, V)
    and incoming rows M_in_cross (M, V) against the frozen vocabulary.

    Guarantees exact 0.0 anchor drift and exact 0.0 inter-query drift under certified local
    energy descent:
        E_loc(z) = -<pull_i, z> + (gamma_self / (2 N_eff)) z^T C_jw z.

    Returns (Z_concat_q, U_q, W_q). Isolated zero-pull fibers return 0 vectors; if both fibers
    are isolated, Z_concat_q row is 0.
    """
    V, rdim = bath.U_out.shape
    if bath.degree_norm:
        raise ValueError(
            "insert_online_sparse_directed_coherence_capital requires bath.degree_norm=False "
            "(raw matrix scale so query pull and frozen bath gamma_self match exactly)."
        )
    M_out = sp.csr_matrix(M_out_cross, dtype=np.float64)
    M_in = sp.csr_matrix(M_in_cross, dtype=np.float64)
    if M_out.shape[1] != V or M_in.shape[1] != V or M_out.shape[0] != M_in.shape[0]:
        raise ValueError(f"Expected (M, {V}) matrices, got {M_out.shape} and {M_in.shape}.")

    # bath.gamma_self is in original M scale, matching unnormalized M_out / M_in directly:
    # rep_coeff = gamma_self / N_eff = (2 p I_orig) / ||C_jw||_F^2.
    rep_coeff = bath.gamma_self / float(max(bath.n_eff, 1))
    C_jw = np.ascontiguousarray(bath.C_jw, dtype=np.float64)

    def _relax_fiber(pull: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Strictly per-row 1D relaxation guarantees exact 0.0 bit-for-bit inter-query drift
        # (eliminating even BLAS dgemm-vs-dgemv floating-point rounding between batch and single queries).
        m = pull.shape[0]
        Z = np.zeros((m, rdim), dtype=np.float64)
        active_flags = np.zeros(m, dtype=bool)
        for i in range(m):
            p_i = pull[i]
            pn = float(np.linalg.norm(p_i))
            if pn <= 1e-12:
                continue
            active_flags[i] = True
            z = p_i / pn
            if query_steps <= 0:
                Z[i] = z
                continue
            zc = C_jw @ z
            E_cur = -float(np.dot(p_i, z)) + 0.5 * rep_coeff * float(np.dot(z, zc))
            eta = 0.5
            for st in range(query_steps):
                g = p_i - rep_coeff * zc
                g_tan = g - float(np.dot(g, z)) * z
                gn = float(np.linalg.norm(g_tan))
                if gn <= 1e-14:
                    break
                d_dir = g_tan / gn
                eta_try = min(eta * 1.25, 2.0) if st > 0 else eta
                accepted = False
                disp = 0.0
                for _bt in range(16):
                    cand = z + eta_try * d_dir
                    cn = float(np.linalg.norm(cand))
                    if cn > 1e-15:
                        cand = cand / cn
                        cand_c = C_jw @ cand
                        Ec = -float(np.dot(p_i, cand)) + 0.5 * rep_coeff * float(np.dot(cand, cand_c))
                        if Ec <= E_cur:
                            disp = float(np.linalg.norm(cand - z))
                            z = cand
                            zc = cand_c
                            E_cur = Ec
                            eta = eta_try
                            accepted = True
                            break
                    eta_try *= 0.5
                    if eta_try < 1e-10:
                        break
                if (not accepted) or (disp < tol):
                    break
            Z[i] = z
        return Z, active_flags

    pull_u = np.asarray(M_out @ bath.W_in.astype(np.float64), dtype=np.float64)
    pull_w = np.asarray(M_in @ bath.U_out.astype(np.float64), dtype=np.float64)
    U_q, has_u = _relax_fiber(pull_u)
    W_q, has_w = _relax_fiber(pull_w)

    inv_s2 = 1.0 / math.sqrt(2.0)
    Z_cat = np.concatenate([U_q * inv_s2, W_q * inv_s2], axis=1)
    both_iso = (~has_u) & (~has_w)
    Z_cat = _row_l2_norm_masked(Z_cat, ~both_iso)
    return Z_cat, U_q, W_q


def build_sif_weights(tok_counts: np.ndarray, a: float = 1e-3) -> np.ndarray:
    """Smooth Inverse Frequency weights w_i = a / (a + P(i)) (Arora et al., 2017)."""
    c = np.asarray(tok_counts, dtype=np.float64)
    total = max(float(np.sum(c)), 1.0)
    probs = np.maximum(c, 0.0) / total
    return (a / (a + probs)).astype(np.float64)


def _apply_uv_phase_rotation(vecs: np.ndarray, positions: np.ndarray, omega_base: float = 10000.0) -> np.ndarray:
    """
    Apply M8 UV rotary positional phase e^{i * pos * theta_k} to consecutive 2D pairs of vecs (L, D).
    Strictly isometric (preserves row L2 norms to machine precision).
    """
    L, D = vecs.shape
    half = D // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (omega_base ** (idx / float(max(half, 1))))
    angles = positions[:, None].astype(np.float64) * inv_freq[None, :]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x0 = vecs[:, 0 : 2 * half : 2]
    x1 = vecs[:, 1 : 2 * half : 2]
    out = vecs.copy()
    out[:, 0 : 2 * half : 2] = x0 * cos_a - x1 * sin_a
    out[:, 1 : 2 * half : 2] = x0 * sin_a + x1 * cos_a
    return out


def embed_sentence_coherence_capital(
    token_ids: Sequence[int],
    Z_vocab: np.ndarray,
    tok_weights: Optional[np.ndarray] = None,
    mode: str = "frozen_bath",
    bath_cov: Optional[np.ndarray] = None,
    bath_rep_scale: float = 0.0,
    query_steps: int = 20,
    U_out: Optional[np.ndarray] = None,
    W_in: Optional[np.ndarray] = None,
    uv_omega_base: float = 100.0,
    causal_gamma: float = 4.0,
    causal_steps: int = 8,
    order_weight: float = 0.35,
) -> np.ndarray:
    """
    Zero-NN sentence/combination embedding on S^{D-1} built purely from a token atlas Z_vocab:

      Tier 1 (Order-Invariant Topic / Semantic Spawn):
        - "mean": Unweighted unit-sphere consensus of tokens.
        - "sif_consensus": SIF-weighted Growth.lean S^{D-1} consensus spawn z* = v / ||v||.
        - "frozen_bath": SIF consensus relaxed inside the frozen Coherence Capital repulsive bath
          E_loc(z) = -<pull, z> + 0.5 * bath_rep_scale * z^T bath_cov z (removes generic English
          mean cone via certified local energy descent with 0.0 drift on the vocabulary).

      Tier 2 (Order-Sensitive Zero-NN Physics):
        - "ordered_uv_phase": Combines frozen-bath/SIF IR semantic consensus with M8 UV rotary
          positional phase consensus (strictly breaks bag-of-words symmetry while retaining topic).
        - "ordered_causal": Runs strictly causal running-sum nematic relaxation across the sentence
          tokens (with directed U_out -> W_in bigram transition weighting when U_out/W_in provided)
          and pools the final/weighted causal trajectory alongside semantic consensus.
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    D = Z_vocab.shape[1]
    if ids.size == 0:
        return np.zeros(D, dtype=np.float64)

    V_vecs = Z_vocab[ids].astype(np.float64, copy=False)
    if tok_weights is None or mode == "mean":
        w = np.ones(ids.size, dtype=np.float64)
    else:
        w = np.asarray(tok_weights[ids], dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(ids.size, dtype=np.float64)
        w_sum = float(ids.size)
    w_norm = w / w_sum

    pull = np.sum(w_norm[:, None] * V_vecs, axis=0)
    pnorm = float(np.linalg.norm(pull))
    if pnorm <= 1e-12:
        return np.zeros(D, dtype=np.float64)
    z_base = pull / pnorm

    if mode in ("mean", "sif_consensus"):
        return z_base

    if mode == "frozen_bath" and bath_cov is None:
        raise ValueError("mode='frozen_bath' requires a non-None bath_cov matrix.")

    # Relax inside frozen Coherence Capital bath (used by frozen_bath and as IR anchor for Tier 2)
    z_bath = z_base.copy()
    if bath_cov is not None and bath_rep_scale > 0.0 and query_steps > 0:
        C64 = np.asarray(bath_cov, dtype=np.float64)
        # Match pull scale to unit-normalized weighted consensus (bath_rep_scale scales C64/N)
        zC = C64 @ z_bath
        E_cur = -float(np.dot(pull, z_bath)) + 0.5 * bath_rep_scale * float(np.dot(z_bath, zC))
        eta = 0.5
        for _ in range(query_steps):
            g = pull - bath_rep_scale * zC
            g_tan = g - float(np.dot(z_bath, g)) * z_bath
            gn = float(np.linalg.norm(g_tan))
            if gn <= 1e-12:
                break
            d = g_tan / gn
            accepted = False
            for _bt in range(12):
                zc = z_bath + eta * d
                zc /= max(float(np.linalg.norm(zc)), 1e-12)
                zCc = C64 @ zc
                Ec = -float(np.dot(pull, zc)) + 0.5 * bath_rep_scale * float(np.dot(zc, zCc))
                if Ec <= E_cur:
                    z_bath, zC, E_cur = zc, zCc, Ec
                    eta = min(eta * 1.2, 1.5)
                    accepted = True
                    break
                eta *= 0.5
            if not accepted:
                break

    if mode == "frozen_bath":
        return z_bath

    if mode == "ordered_uv_phase":
        pos = np.arange(ids.size, dtype=np.float64)
        # Normalize relative position to [0, 1] so phase shift encodes syntactic relative order
        rel_pos = pos / float(max(ids.size - 1, 1))
        V_rot = _apply_uv_phase_rotation(V_vecs, rel_pos * 4.0, omega_base=uv_omega_base)
        v_ord = np.sum(w_norm[:, None] * V_rot, axis=0)
        v_ord_n = v_ord / max(float(np.linalg.norm(v_ord)), 1e-12)
        z_comb = (1.0 - order_weight) * z_bath + order_weight * v_ord_n
        return z_comb / max(float(np.linalg.norm(z_comb)), 1e-12)

    if mode == "ordered_causal":
        # Strictly causal Boltzmann/directed attention + running-sum nematic Lohe rollout
        L = ids.size
        pos = np.arange(L, dtype=np.float64)
        rel_pos = pos / float(max(L - 1, 1))
        V_pos = _apply_uv_phase_rotation(V_vecs, rel_pos * 3.0, omega_base=uv_omega_base)
        # Build strictly lower-triangular causal attention weights A[t, s] (s <= t)
        if U_out is not None and W_in is not None:
            u_seq = U_out[ids].astype(np.float64, copy=False)
            w_seq = W_in[ids].astype(np.float64, copy=False)
            # Token t listens (W_in[t]) to preceding token s speaking (U_out[s])
            logits = 2.0 * (w_seq @ u_seq.T)
        else:
            logits = 2.0 * (V_pos @ V_pos.T)
        dist = pos[:, None] - pos[None, :]
        logits = logits - 0.15 * np.maximum(dist, 0.0)
        mask = np.tril(np.ones((L, L), dtype=bool))
        logits = np.where(mask, logits, -1e9)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        attn = np.where(mask, np.exp(logits), 0.0)
        attn = attn / np.maximum(np.sum(attn, axis=1, keepdims=True), 1e-12)

        Z_seq = causal_nematic_lohe_rollout(
            V_pos,
            attn,
            gamma_nem=float(causal_gamma),
            steps=int(causal_steps),
            dt=0.15,
        )
        # Weight tokens by causal surprise / directed transition coherence if U_out & W_in provided
        w_causal = w_norm.copy()
        if U_out is not None and W_in is not None and L >= 2:
            u_prev = U_out[ids[:-1]].astype(np.float64, copy=False)
            w_next = W_in[ids[1:]].astype(np.float64, copy=False)
            trans = np.sum(u_prev * w_next, axis=1)  # asymmetric Speaking -> Listening transition
            # Novel/informative transitions (lower predictable transition) get mild surprise boost
            surp = np.clip(1.0 - trans, 0.25, 2.0)
            w_causal[1:] *= surp
            w_causal /= max(float(np.sum(w_causal)), 1e-12)
        # Pool causal trajectory with mild recency ramp so order asymmetry is strictly preserved
        ramp = 0.5 + rel_pos
        w_pool = w_causal * ramp
        w_pool /= max(float(np.sum(w_pool)), 1e-12)
        v_causal = np.sum(w_pool[:, None] * Z_seq, axis=0)
        v_causal /= max(float(np.linalg.norm(v_causal)), 1e-12)
        z_comb = (1.0 - order_weight) * z_bath + order_weight * v_causal
        return z_comb / max(float(np.linalg.norm(z_comb)), 1e-12)

    raise ValueError(
        f"Unknown sentence embedding mode '{mode}'. "
        "Expected one of: mean, sif_consensus, frozen_bath, ordered_uv_phase, ordered_causal."
    )

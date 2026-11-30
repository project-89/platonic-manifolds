"""
Pure-Physics Wave 14 Continuous-Curve Fiber & Symbolic Transport Primitives (`zero_nn v0.6.0`).

Zero neural networks, zero backpropagation, zero autograd, zero SGD.
Directly operationalizes all five kernel-verified theorems of Wave 14-D
(`Foundation/Rung0_Substrate/ContinuousCurveFiberSymbolicTransport.lean`,
`Foundation/main @ e84238aae`, 2,579 unified zero-sorry Lean 4 nodes) alongside
Wave 14-A (`MetricCompatibilityAndShrinkage.lean`) and Wave 14-B
(`BipartiteFiberFoldingVsEMA.lean`):

  1. Theorem 1 — Spectral Fiber-Routing Overhead (`d_eff = exp(H_2) <= d_total = exp(H_1)`)
     and train-only subspace truncation (`spectral_fiber_dimensions`,
     `truncate_atlas_subspace`).
  2. Theorem 2 — Continuous-Curve Token Lifting, Zero-Curvature Geodesic Arcs,
     Curvature-Pivot + Causal Sherman-Morrison Innovation Detection,
     Single-Stage-Shrunk Base-Sector Vertical `O(d)` Fibers, Exact Textbook 4-Level
     Recursive Chen & Goodman (1999) `MKN-4`, and Causal Article Unigram Cache
     (`rollout_continuous_curve_with_pivots`, `fit_true_recursive_mkn4_eval_tables`,
     `build_true_recursive_mkn4_prob_batch`, `fit_base_sector_operators_single_stage`,
     `rollout_article_unigram_cache`).
  3. Theorem 3 + Wave 14-A — Subspace-Factored Block-Orthogonal Multi-Slot Transport
     (`I_outer (+) Q_in`) & Symmetric Mahalanobis Readout vs. Asymmetric Whitening
     (`block_diag_orthogonal`, `symmetric_mahalanobis_cosine`,
     `asymmetric_whitened_cosine`).
  4. Theorem 4 — Affine Midpoint-Centered Fiber-Localized Involution
     (`affineReflect m P x = m + (I - 2 P)(x - m)`) vs. Origin-Anchored Householder
     Reflections (`householder_origin_reflection`, `fit_affine_domain_reflections`,
     `apply_affine_reflection`).
  5. Theorem 5 — Contrastive Dark-Knowledge Trajectory Basin Separation
     (`E_alpha(z) = -(1/2)(z_pos . z)^2 + (alpha/2)(z_err . z)^2`), Goldilocks Window
     `c^2 < alpha < 1/c^2`, Target-Bias Slope `-alpha c sqrt(1 - c^2)`, and `S^3 ~= SU(2)`
     `BridgeLohe` Spherical Gradient Flow (`contrastive_basin_energy`,
     `contrastive_spherical_gradient_force`, `contrastive_spherical_relaxation`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from zero_nn.fiber_bundle_lm import mkn_discounts_from_counts
from zero_nn.procrustes_gauge import fit_procrustes_orthogonal


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > eps, arr / np.maximum(norms, eps), 0.0)


# =============================================================================
# 1. WAVE 14 THM 1 — SPECTRAL FIBER-ROUTING OVERHEAD & TRUNCATION
# =============================================================================


def spectral_fiber_dimensions(
    eigvals_or_matrix: np.ndarray,
    *,
    is_spectrum: bool = False,
    tol: float = 1e-15,
) -> Dict[str, Any]:
    """
    Compute exact Wave 14 Theorem 1 spectral fiber-bundle dimensions from either a
    non-negative spectrum (squared singular values / eigenvalues) or a 2D data matrix X
    (using squared singular values of X):

      p_i = sigma_i^2 / sum_j sigma_j^2
      d_eff   = (sum_i p_i^2)^(-1) = exp(H_2)     (base effective coupling dimension / PR)
      d_total = exp(-sum_i p_i log p_i) = exp(H_1) (total safe fiber-bundle dimension)
      fiber_multiplier = d_total / d_eff = exp(H_1 - H_2) >= 1.
    """
    arr = np.asarray(eigvals_or_matrix, dtype=np.float64)
    if is_spectrum:
        s2 = np.asarray(arr, dtype=np.float64).ravel()
    else:
        _require(arr.ndim == 2, "Expected 2D matrix when is_spectrum=False.")
        # Use smaller Gram matrix for fast exact squared singular values
        m, n = arr.shape
        if n <= m:
            gram = arr.T @ arr
        else:
            gram = arr @ arr.T
        gram = 0.5 * (gram + gram.T)
        s2 = np.linalg.eigvalsh(gram)[::-1]
    s2 = np.maximum(s2, 0.0)
    pos = s2[s2 > tol]
    _require(len(pos) > 0, "Spectrum has no strictly positive mass.")
    p = pos / float(np.sum(pos))
    sum_p2 = float(np.sum(p * p))
    d_eff = 1.0 / sum_p2
    h2 = float(np.log(d_eff))
    h1 = float(-np.sum(p * np.log(p)))
    d_total = float(np.exp(h1))
    mult = float(d_total / d_eff)
    return {
        "n_positive": int(len(pos)),
        "probs": p,
        "d_eff": float(d_eff),
        "d_total": float(d_total),
        "fiber_multiplier": float(mult),
        "H2": float(h2),
        "H1": float(h1),
        "cumsum_energy": np.cumsum(p),
    }


def truncate_atlas_subspace(
    U_train_active: np.ndarray,
    U_all: np.ndarray,
    W_all: np.ndarray,
    rank: int,
) -> Dict[str, Any]:
    """
    Project atlas matrices `U_all` and `W_all` onto the top-`rank` right-singular subspace
    fitted strictly on `U_train_active` (zero test leakage!), returning unit-normalized
    projected atlases and exact truncated energy fraction `eps_lost`.
    """
    U_act = np.asarray(U_train_active, dtype=np.float64)
    U = np.asarray(U_all, dtype=np.float64)
    W = np.asarray(W_all, dtype=np.float64)
    d = U.shape[1]
    r = int(rank)
    _require(1 <= r <= d, f"rank={r} must lie in [1, {d}].")
    gram = U_act.T @ U_act
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    V_r = eigvecs[:, :r]  # (d, r)
    tot_energy = float(np.sum(eigvals))
    kept_energy = float(np.sum(eigvals[:r]))
    lost_energy_frac = float(1.0 - kept_energy / max(tot_energy, 1e-30))

    U_proj = _normalize_rows(U @ V_r)
    W_proj = _normalize_rows(W @ V_r)
    return {
        "rank": r,
        "V_r": V_r,
        "U_proj": U_proj,
        "W_proj": W_proj,
        "kept_energy_frac": float(kept_energy / max(tot_energy, 1e-30)),
        "lost_energy_frac": lost_energy_frac,
    }


# =============================================================================
# 2. WAVE 14 THM 2 — CONTINUOUS-CURVE TOKEN LIFTING, PIVOTS, TRUE MKN-4 & CACHE
# =============================================================================


def rollout_continuous_curve_with_pivots(
    token_ids: np.ndarray,
    U_centered: np.ndarray,
    *,
    decay_lambda: float = 0.995,
    eos_id: int = 50256,
    V_sm: Optional[np.ndarray] = None,
    eps_sm: float = 1.0,
    adaptive_lambda_lo: Optional[float] = None,
    pivot_deflection_thresh: Optional[float] = None,
    pivot_pgeo_thresh: Optional[float] = None,
    pgeo_norm_stats: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, np.ndarray]:
    """
    Strictly causal, article-reset continuous-curve lifting of token stream `token_ids`
    onto S^{d-1} (Wave 14 Thm 2):

      At step t (observing x_t, predicting x_{t+1} — ZERO future leakage!):
        - On the first non-EOS token of each article, initialize unbiased zero-init EMA:
            b_raw_0 = (1 - lam_hi) * u_0,  b_0 = u_0 / ||u_0||
          so every token receives equal relative exponential weight lam^{t-j} (matching
          `rollout_causal_semantic_base` to < 1e-14 when non-adaptive and unit-weighted).
        - Before incorporating u_t = U_centered[x_t], measure Wave 14 Thm 2 deflection
          on the unit-normalized pair `(b_{t-1}, u_hat_t = u_t / ||u_t||)`:
            * c_t = <b_{t-1}, u_hat_t>
            * raw orthogonal deflection  d_raw(t)  = (1 - lam_hi) * sqrt(max(0, 1 - c_t^2))
            * norm orthogonal deflection d_norm(t) = d_raw(t) / ||lam_hi * b_{t-1} + (1 - lam_hi) * u_hat_t||
            * causal Sherman-Morrison log-det innovation:
                Delta_t = log(1 + v_t^T P_{t-1} v_t),  v_t = normalize(u_t @ V_sm)
              followed by exact rank-1 Sherman-Morrison update:
                P_t = P_{t-1} - (P_{t-1} v_t)(P_{t-1} v_t)^T / (1 + v_t^T P_{t-1} v_t)
        - Update causal EMA base state:
            if `pivot_pgeo_thresh` and `pgeo_norm_stats = (dm, ds, sm, ss)` are provided:
              p_geo(t) = (d_norm(t) - dm) / ds + (Delta_t - sm) / ss
              trigger = (p_geo(t) > pivot_pgeo_thresh)
            elif `pivot_deflection_thresh` is provided:
              trigger = (d_norm(t) > pivot_deflection_thresh)
            lam_t   = adaptive_lambda_lo if trigger else lam_hi
            b_raw_t = lam_t * b_raw_{t-1} + (1 - lam_t) * u_t
            b_t     = b_raw_t / ||b_raw_t||
        - Reset both `b_raw` and `P = (1/eps_sm) I` cleanly whenever `x_t == eos_id`.

    Returns dict of arrays of length T = len(token_ids):
      `B_curve` (T, d), `deflection_raw` (T,), `deflection_norm` (T,),
      `cos_prev` (T,), `step_angle` (T,), `sm_innovation` (T,).
    """
    toks = np.asarray(token_ids, dtype=np.int64)
    U = np.asarray(U_centered, dtype=np.float64)
    T = int(len(toks))
    d = int(U.shape[1])
    lam_hi = float(decay_lambda)
    _require(0.0 < lam_hi < 1.0, "decay_lambda must lie in (0, 1).")
    use_pgeo_adapt = (
        adaptive_lambda_lo is not None
        and pivot_pgeo_thresh is not None
        and pgeo_norm_stats is not None
    )
    use_def_adapt = (
        not use_pgeo_adapt
        and adaptive_lambda_lo is not None
        and pivot_deflection_thresh is not None
    )
    use_adapt = use_pgeo_adapt or use_def_adapt
    lam_lo = float(adaptive_lambda_lo) if use_adapt else lam_hi
    tau_piv = float(pivot_pgeo_thresh) if use_pgeo_adapt else (float(pivot_deflection_thresh) if use_def_adapt else 2.0)
    if use_pgeo_adapt:
        dm_stat, ds_stat, sm_stat, ss_stat = [float(x) for x in pgeo_norm_stats]
    else:
        dm_stat = ds_stat = sm_stat = ss_stat = 1.0

    use_sm = V_sm is not None
    if use_sm:
        V_proj = np.asarray(V_sm, dtype=np.float64)
        d_sm = int(V_proj.shape[1])
        U_sm = _normalize_rows(U @ V_proj)
        inv_eps = 1.0 / float(eps_sm)
        P_sm = np.eye(d_sm, dtype=np.float64) * inv_eps
    else:
        d_sm = 0
        U_sm = None
        P_sm = None
        inv_eps = 1.0

    B_curve = np.zeros((T, d), dtype=np.float64)
    deflection_raw = np.zeros(T, dtype=np.float64)
    deflection_norm = np.zeros(T, dtype=np.float64)
    cos_prev = np.zeros(T, dtype=np.float64)
    step_angle = np.zeros(T, dtype=np.float64)
    sm_innov = np.zeros(T, dtype=np.float64)

    state = np.zeros(d, dtype=np.float64)
    b_prev = np.zeros(d, dtype=np.float64)
    has_prev = False

    for t in range(T):
        wid = int(toks[t])
        if wid == eos_id:
            state.fill(0.0)
            b_prev.fill(0.0)
            has_prev = False
            if use_sm:
                P_sm.fill(0.0)
                np.fill_diagonal(P_sm, inv_eps)
            continue

        u = U[wid]
        u_norm = float(np.linalg.norm(u))
        if use_sm:
            v = U_sm[wid]
            if float(np.dot(v, v)) > 1e-12:
                Pv = P_sm @ v
                q = float(np.dot(v, Pv))
                sm_innov[t] = float(np.log1p(max(q, 0.0)))
                P_sm -= np.outer(Pv, Pv) / (1.0 + max(q, 0.0))

        if u_norm <= 1e-12:
            if has_prev:
                B_curve[t] = b_prev
                cos_prev[t] = 1.0
            continue

        if not has_prev:
            # Unbiased zero-init EMA: every token receives weight (1 - lam_hi) * lam_hi^{age}
            state = (1.0 - lam_hi) * u
            b_cur = u / u_norm
            B_curve[t] = b_cur
            b_prev = b_cur
            has_prev = True
            cos_prev[t] = 1.0
            continue

        # Measure exact Wave 14 Thm 2 unit-sphere step deflection on (b_prev, u / u_norm)
        c = float(np.clip(np.dot(b_prev, u) / u_norm, -1.0, 1.0))
        cos_prev[t] = c
        sin_c = float(np.sqrt(max(0.0, 1.0 - c * c)))
        d_raw = (1.0 - lam_hi) * sin_c
        unit_step_norm = float(np.sqrt(max(lam_hi * lam_hi + (1.0 - lam_hi) * (1.0 - lam_hi) + 2.0 * lam_hi * (1.0 - lam_hi) * c, 1e-24)))
        d_norm = d_raw / unit_step_norm
        deflection_raw[t] = d_raw
        deflection_norm[t] = d_norm
        # Provisional equal-weight EMA state step (strictly causal!)
        cand_raw = lam_hi * state + (1.0 - lam_hi) * u

        if use_pgeo_adapt:
            pgeo_t = (d_norm - dm_stat) / ds_stat + (sm_innov[t] - sm_stat) / ss_stat
            trigger = pgeo_t > tau_piv
        elif use_def_adapt:
            trigger = d_norm > tau_piv
        else:
            trigger = False

        if trigger:
            state = lam_lo * state + (1.0 - lam_lo) * u
        else:
            state = cand_raw

        sn = float(np.linalg.norm(state))
        if sn > 1e-12:
            b_cur = state / sn
            B_curve[t] = b_cur
            step_angle[t] = float(np.arccos(np.clip(np.dot(b_prev, b_cur), -1.0, 1.0)))
            b_prev = b_cur
        else:
            B_curve[t] = b_prev

    return {
        "B_curve": B_curve,
        "deflection_raw": deflection_raw,
        "deflection_norm": deflection_norm,
        "cos_prev": cos_prev,
        "step_angle": step_angle,
        "sm_innovation": sm_innov,
    }


@dataclass
class ExactRecursiveMKN4EvalTables:
    """
    Nested-continuation 4-level recursive Chen & Goodman (1999) Modified Kneser-Ney (MKN-4):
      - Level 4 (highest order): raw train 4-gram counts c4 -> D4, A4_csr, gamma4
      - Level 3 (lower order): exact 3-gram continuation counts N1+(*, w1, w2, w3)
        computed strictly across all unique non-EOS train 4-grams -> D3_cont, A3_csr, gamma3
      - Level 2 (lower order): exact 2-gram continuation counts N1+(*, w2, w3)
        computed recursively from unique 3-gram suffixes of non-EOS train 4-grams -> D2_cont, A2_csr, gamma2
      - Level 1 (lowest order): unigram continuation distribution N1+(*, w3) with additive
        `uni_eps` floor normalized over vocab_size -> p_uni_cont.
    """
    vocab_size: int
    discounts_4: Tuple[float, float, float]
    discounts_3_cont: Tuple[float, float, float]
    discounts_2_cont: Tuple[float, float, float]
    p_uni_cont: np.ndarray
    gamma2: np.ndarray
    A2_csr: sp.csr_matrix
    u_ctx2: np.ndarray
    gamma3: np.ndarray
    A3_csr: sp.csr_matrix
    ctx2_idx: np.ndarray
    u_ctx3: np.ndarray
    gamma4: np.ndarray
    A4_csr: sp.csr_matrix
    ctx3_idx: np.ndarray
    n_unique_train_4grams: int
    n_unique_train_3grams: int
    n_unique_train_2grams: int


def fit_true_recursive_mkn4_eval_tables(
    train_tokens: np.ndarray,
    eval_p2: np.ndarray,
    eval_p1: np.ndarray,
    eval_cur: np.ndarray,
    *,
    vocab_size: int,
    eos_id: int = 50256,
    uni_eps: float = 1e-6,
) -> ExactRecursiveMKN4EvalTables:
    """
    Build exact textbook 4-level recursive Chen & Goodman (1999) Modified Kneser-Ney
    evaluation tables strictly from `train_tokens` (skipping `eos_id`, ZERO eval peeking
    in discounts or lower-order continuation tables!). Every probability row sums to 1.0
    to < 1e-14 in float64 across every context (including block starts p2 = -1).
    """
    V = int(vocab_size)
    _require(V <= 65536, "16-bit packed 4-gram keys require vocab_size <= 65536.")
    tr = np.asarray(train_tokens, dtype=np.int64)
    p2 = np.asarray(eval_p2, dtype=np.int64)
    p1 = np.asarray(eval_p1, dtype=np.int64)
    cur = np.asarray(eval_cur, dtype=np.int64)

    # 1. Exact full-train 4-gram counts (64-bit packed: w0<<48 | w1<<32 | w2<<16 | w3)
    a = tr[:-3].astype(np.uint64)
    b = tr[1:-2].astype(np.uint64)
    c = tr[2:-1].astype(np.uint64)
    d_tok = tr[3:].astype(np.uint64)
    ok = (a != eos_id) & (b != eos_id) & (c != eos_id) & (d_tok != eos_id)
    k4_all = (a[ok] << np.uint64(48)) | (b[ok] << np.uint64(32)) | (c[ok] << np.uint64(16)) | d_tok[ok]
    del a, b, c, d_tok, ok
    k4_all.sort()
    chg4 = np.empty(len(k4_all) + 1, dtype=np.bool_)
    chg4[0] = True
    chg4[-1] = True
    chg4[1:-1] = k4_all[1:] != k4_all[:-1]
    idx4 = np.flatnonzero(chg4)
    del chg4
    u4_all = k4_all[idx4[:-1]]
    c4_all = np.diff(idx4).astype(np.int32)
    del k4_all, idx4
    n_uniq_4 = int(len(u4_all))
    D4 = mkn_discounts_from_counts(c4_all)

    # Filter level-4 raw counts to unique valid eval 3-gram contexts
    valid4 = (p2 >= 0) & (p2 != eos_id) & (p1 >= 0) & (p1 != eos_id) & (cur >= 0) & (cur != eos_id)
    q_ctx3_valid = (
        (p2[valid4].astype(np.uint64) << np.uint64(32))
        | (p1[valid4].astype(np.uint64) << np.uint64(16))
        | cur[valid4].astype(np.uint64)
    )
    u_ctx3 = np.unique(q_ctx3_valid)
    M4 = int(len(u_ctx3))
    ctx3_idx = np.full(len(cur), -1, dtype=np.int32)
    if M4 > 0:
        ctx3_idx[valid4] = np.searchsorted(u_ctx3, q_ctx3_valid).astype(np.int32)
        q4_ctx = u4_all >> np.uint64(16)
        pos4 = np.searchsorted(u_ctx3, q4_ctx)
        pos4_c = np.minimum(pos4, M4 - 1)
        hit4 = u_ctx3[pos4_c] == q4_ctx
        u4_ev = u4_all[hit4]
        c4_ev = c4_all[hit4]
        c4_i = pos4_c[hit4].astype(np.int32)
        w4_t = (u4_ev & np.uint64(0xFFFF)).astype(np.int32)
        del q4_ctx, pos4, pos4_c, hit4, u4_ev
        q4_tot = np.bincount(c4_i, weights=c4_ev.astype(np.float64), minlength=M4)
        q4_n1 = np.bincount(c4_i[c4_ev == 1], minlength=M4).astype(np.float64)
        q4_n2 = np.bincount(c4_i[c4_ev == 2], minlength=M4).astype(np.float64)
        q4_n3p = np.bincount(c4_i[c4_ev >= 3], minlength=M4).astype(np.float64)
        gamma4 = np.where(
            q4_tot > 0.0,
            (D4[0] * q4_n1 + D4[1] * q4_n2 + D4[2] * q4_n3p) / np.maximum(q4_tot, 1.0),
            1.0,
        )
        d4_val = np.where(c4_ev == 1, D4[0], np.where(c4_ev == 2, D4[1], D4[2]))
        a4_val = np.maximum(c4_ev.astype(np.float64) - d4_val, 0.0) / np.maximum(q4_tot[c4_i], 1.0)
        A4_csr = sp.csr_matrix((a4_val, (c4_i, w4_t)), shape=(M4, V), dtype=np.float64)
        del c4_ev, c4_i, w4_t, d4_val, a4_val
    else:
        gamma4 = np.empty(0, dtype=np.float64)
        A4_csr = sp.csr_matrix((0, V), dtype=np.float64)
    del c4_all

    # 2. Exact Level-3 continuation counts: N1+(*, w1, w2, w3) from ALL unique train 4-grams
    tri_from_4 = u4_all & np.uint64(0xFFFFFFFFFFFF)
    del u4_all
    tri_from_4.sort()
    chg3 = np.empty(len(tri_from_4) + 1, dtype=np.bool_)
    chg3[0] = True
    chg3[-1] = True
    chg3[1:-1] = tri_from_4[1:] != tri_from_4[:-1]
    idx3 = np.flatnonzero(chg3)
    del chg3
    u3_cont = tri_from_4[idx3[:-1]]
    c3_cont = np.diff(idx3).astype(np.int32)
    del tri_from_4, idx3
    n_uniq_3 = int(len(u3_cont))
    D3_cont = mkn_discounts_from_counts(c3_cont)

    # Filter Level-3 continuation table to unique valid eval 2-gram contexts
    valid3 = (p1 >= 0) & (p1 != eos_id) & (cur >= 0) & (cur != eos_id)
    q_ctx2_valid = (p1[valid3].astype(np.uint64) << np.uint64(16)) | cur[valid3].astype(np.uint64)
    u_ctx2 = np.unique(q_ctx2_valid)
    M3 = int(len(u_ctx2))
    ctx2_idx = np.full(len(cur), -1, dtype=np.int32)
    if M3 > 0:
        ctx2_idx[valid3] = np.searchsorted(u_ctx2, q_ctx2_valid).astype(np.int32)
        tri_ctx = u3_cont >> np.uint64(16)
        pos3 = np.searchsorted(u_ctx2, tri_ctx)
        pos3_c = np.minimum(pos3, M3 - 1)
        hit3 = u_ctx2[pos3_c] == tri_ctx
        u3_ev = u3_cont[hit3]
        c3_ev = c3_cont[hit3]
        c3_i = pos3_c[hit3].astype(np.int32)
        w3_t = (u3_ev & np.uint64(0xFFFF)).astype(np.int32)
        del tri_ctx, pos3, pos3_c, hit3, u3_ev
        q3_tot = np.bincount(c3_i, weights=c3_ev.astype(np.float64), minlength=M3)
        q3_n1 = np.bincount(c3_i[c3_ev == 1], minlength=M3).astype(np.float64)
        q3_n2 = np.bincount(c3_i[c3_ev == 2], minlength=M3).astype(np.float64)
        q3_n3p = np.bincount(c3_i[c3_ev >= 3], minlength=M3).astype(np.float64)
        gamma3 = np.where(
            q3_tot > 0.0,
            (D3_cont[0] * q3_n1 + D3_cont[1] * q3_n2 + D3_cont[2] * q3_n3p) / np.maximum(q3_tot, 1.0),
            1.0,
        )
        d3_val = np.where(c3_ev == 1, D3_cont[0], np.where(c3_ev == 2, D3_cont[1], D3_cont[2]))
        a3_val = np.maximum(c3_ev.astype(np.float64) - d3_val, 0.0) / np.maximum(q3_tot[c3_i], 1.0)
        A3_csr = sp.csr_matrix((a3_val, (c3_i, w3_t)), shape=(M3, V), dtype=np.float64)
        del c3_ev, c3_i, w3_t, d3_val, a3_val
    else:
        gamma3 = np.empty(0, dtype=np.float64)
        A3_csr = sp.csr_matrix((0, V), dtype=np.float64)
    del c3_cont

    # 3. Exact Level-2 continuation counts: N1+(*, w2, w3) from ALL unique 3-grams
    bi_from_3 = u3_cont & np.uint64(0xFFFFFFFF)
    del u3_cont
    bi_from_3.sort()
    chg2 = np.empty(len(bi_from_3) + 1, dtype=np.bool_)
    chg2[0] = True
    chg2[-1] = True
    chg2[1:-1] = bi_from_3[1:] != bi_from_3[:-1]
    idx2 = np.flatnonzero(chg2)
    del chg2
    u2_cont = bi_from_3[idx2[:-1]]
    c2_cont = np.diff(idx2).astype(np.int32)
    del bi_from_3, idx2
    n_uniq_2 = int(len(u2_cont))
    D2_cont = mkn_discounts_from_counts(c2_cont)

    w1_b = (u2_cont >> np.uint64(16)).astype(np.int32)
    w2_b = (u2_cont & np.uint64(0xFFFF)).astype(np.int32)
    uni_cont = np.bincount(w2_b, minlength=V).astype(np.float64)
    p_uni_cont = (uni_cont + float(uni_eps)) / float(np.sum(uni_cont + float(uni_eps)))

    b_tot = np.bincount(w1_b, weights=c2_cont.astype(np.float64), minlength=V)
    b_n1 = np.bincount(w1_b[c2_cont == 1], minlength=V).astype(np.float64)
    b_n2 = np.bincount(w1_b[c2_cont == 2], minlength=V).astype(np.float64)
    b_n3p = np.bincount(w1_b[c2_cont >= 3], minlength=V).astype(np.float64)
    gamma2 = np.where(
        b_tot > 0.0,
        (D2_cont[0] * b_n1 + D2_cont[1] * b_n2 + D2_cont[2] * b_n3p) / np.maximum(b_tot, 1.0),
        1.0,
    )
    d2_val = np.where(c2_cont == 1, D2_cont[0], np.where(c2_cont == 2, D2_cont[1], D2_cont[2]))
    a2_val = np.maximum(c2_cont.astype(np.float64) - d2_val, 0.0) / np.maximum(b_tot[w1_b], 1.0)
    A2_csr = sp.csr_matrix((a2_val, (w1_b, w2_b)), shape=(V, V), dtype=np.float64)

    return ExactRecursiveMKN4EvalTables(
        vocab_size=V,
        discounts_4=D4,
        discounts_3_cont=D3_cont,
        discounts_2_cont=D2_cont,
        p_uni_cont=p_uni_cont,
        gamma2=gamma2,
        A2_csr=A2_csr,
        u_ctx2=u_ctx2,
        gamma3=gamma3,
        A3_csr=A3_csr,
        ctx2_idx=ctx2_idx,
        u_ctx3=u_ctx3,
        gamma4=gamma4,
        A4_csr=A4_csr,
        ctx3_idx=ctx3_idx,
        n_unique_train_4grams=n_uniq_4,
        n_unique_train_3grams=n_uniq_3,
        n_unique_train_2grams=n_uniq_2,
    )


def build_true_recursive_mkn4_prob_batch(
    mkn4: ExactRecursiveMKN4EvalTables,
    cur_batch: np.ndarray,
    ctx2_batch: np.ndarray,
    ctx3_batch: np.ndarray,
    *,
    dtype: Any = np.float64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct exact full-vocabulary probability matrix `P (B, V)` and exact top-order
    backoff gate `gamma_bo (B,)` for textbook 4-level recursive Chen–Goodman `MKN-4`.
    """
    cur_b = np.asarray(cur_batch, dtype=np.int32)
    c2_b = np.asarray(ctx2_batch, dtype=np.int32)
    c3_b = np.asarray(ctx3_batch, dtype=np.int32)
    B = len(cur_b)
    V = mkn4.vocab_size
    p_u = mkn4.p_uni_cont.astype(dtype, copy=False)

    # Level 2 + Level 1
    P = np.broadcast_to(p_u[None, :], (B, V)).copy()
    has2 = (cur_b >= 0) & (cur_b < V)
    if np.any(has2):
        g2 = mkn4.gamma2[cur_b[has2]].astype(dtype, copy=False)
        P[has2] = mkn4.A2_csr[cur_b[has2]].toarray().astype(dtype, copy=False) + g2[:, None] * p_u[None, :]

    # Level 3 continuation
    gate = np.ones(B, dtype=dtype)
    has3 = c2_b >= 0
    if np.any(has3):
        idx3 = c2_b[has3]
        g3 = mkn4.gamma3[idx3].astype(dtype, copy=False)
        P[has3] = mkn4.A3_csr[idx3].toarray().astype(dtype, copy=False) + g3[:, None] * P[has3]
        gate[has3] = g3

    # Level 4 top-order
    has4 = c3_b >= 0
    if np.any(has4):
        idx4 = c3_b[has4]
        g4 = mkn4.gamma4[idx4].astype(dtype, copy=False)
        P[has4] = mkn4.A4_csr[idx4].toarray().astype(dtype, copy=False) + g4[:, None] * P[has4]
        gate[has4] = g4

    return P, gate


def fit_base_sector_operators_single_stage(
    B_train: np.ndarray,
    U_prev_train: np.ndarray,
    W_next_train: np.ndarray,
    *,
    n_sectors: int = 16,
    shrink_lambda: float = 1e4,
    n_lloyd_iters: int = 20,
    seed: int = 14001,
) -> Dict[str, Any]:
    """
    Wave 14 Thm 2 + Wave 14-A (single-stage shrinkage) + Wave 14-B (U_out -> W_in typing):
    Fit `n_sectors` spherical Lloyd centroids on train causal base states `B_train` and
    fit dense `O(d)` sector-conditioned vertical fiber operators with SINGLE-STAGE
    shrinkage toward the global cross-covariance prior `M_0`:

      M_sec[k] = sum_{t in sector k} U_prev[t]^T W_next[t]   (row convention u @ R ~ w)
      M_eff[k] = (M_sec[k] + shrink_lambda * M_0_mean) / (n_k + shrink_lambda)
      R_sec[k] = polar(M_eff[k]) in O(d).
    """
    B = _normalize_rows(np.asarray(B_train, dtype=np.float64))
    U = np.asarray(U_prev_train, dtype=np.float64)
    W = np.asarray(W_next_train, dtype=np.float64)
    N, d = U.shape
    K = int(n_sectors)
    _require(1 <= K <= N, "Invalid n_sectors.")
    rng = np.random.default_rng(int(seed))

    # Spherical k-means++ initialization on base states
    centroids = np.zeros((K, B.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, N))
    centroids[0] = B[first]
    min_dist = np.maximum(0.0, 1.0 - B @ centroids[0])
    for k in range(1, K):
        probs = min_dist / max(float(np.sum(min_dist)), 1e-12)
        nxt = int(rng.choice(N, p=probs))
        centroids[k] = B[nxt]
        d_new = np.maximum(0.0, 1.0 - B @ centroids[k])
        min_dist = np.minimum(min_dist, d_new)

    labels = np.zeros(N, dtype=np.int32)
    for _ in range(int(n_lloyd_iters)):
        sims = B @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                c = np.mean(B[mask], axis=0)
                cn = float(np.linalg.norm(c))
                if cn > 1e-12:
                    centroids[k] = c / cn

    # Global prior mean cross-covariance M_0_mean = (U^T W) / N  (row convention u @ R ~ w; U_out -> W_in)
    M_global = (U.T @ W) / float(N)
    R_global = fit_procrustes_orthogonal(M_global)
    lam = float(shrink_lambda)

    R_sectors = np.zeros((K, d, d), dtype=np.float64)
    M_sectors = np.zeros((K, d, d), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    for k in range(K):
        mask = labels == k
        nk = int(np.sum(mask))
        counts[k] = nk
        if nk > 0:
            M_k = U[mask].T @ W[mask]
            M_sectors[k] = M_k
            M_eff = (M_k + lam * M_global) / (float(nk) + lam)
            R_sectors[k] = fit_procrustes_orthogonal(M_eff)
        else:
            R_sectors[k] = R_global.copy()

    return {
        "centroids": centroids,
        "R_sectors": R_sectors,
        "M_sectors": M_sectors,
        "M_global": M_global,
        "R_global": R_global,
        "counts": counts,
    }


def rollout_article_unigram_cache_logprobs(
    token_ids: np.ndarray,
    targets: np.ndarray,
    *,
    vocab_size: int,
    decay: float = 0.995,
    eos_id: int = 50256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal, article-reset exponentially decayed Kuhn-De Mori discrete unigram
    cache: at step t (having observed x_0..x_t in the current article, predicting target
    y_t = x_{t+1}), returns:
      - `p_cache_target[t]`: cache probability assigned to `targets[t]`
      - `cache_mass_total[t]`: total decayed count mass Z_t (> 0 once >=1 non-eos token seen)
    Exact 0.0e+00 future leakage and exact reset at `eos_id`.
    """
    toks = np.asarray(token_ids, dtype=np.int64)
    tgts = np.asarray(targets, dtype=np.int64)
    T = int(len(toks))
    V = int(vocab_size)
    dec = float(decay)
    p_tgt = np.zeros(T, dtype=np.float64)
    z_tot = np.zeros(T, dtype=np.float64)

    # Sparse article-local cache (exact float64 arithmetic via scale factor)
    counts: Dict[int, float] = {}
    scale = 1.0
    total_scaled = 0.0
    for t in range(T):
        wid = int(toks[t])
        if wid == eos_id:
            counts.clear()
            scale = 1.0
            total_scaled = 0.0
            continue
        # Decay existing counts by `dec` via inverse scale factor (exact, O(1)/token!)
        scale *= dec
        if scale < 1e-20:
            for k in list(counts.keys()):
                counts[k] *= scale
            total_scaled *= scale
            scale = 1.0
        inv_s = 1.0 / scale
        counts[wid] = counts.get(wid, 0.0) + inv_s
        total_scaled += inv_s
        z_tot[t] = total_scaled * scale
        tgt = int(tgts[t])
        if 0 <= tgt < V and total_scaled > 0.0:
            p_tgt[t] = counts.get(tgt, 0.0) / total_scaled
    return p_tgt, z_tot


def build_sparse_article_cache_rows(
    token_ids: np.ndarray,
    eval_positions: np.ndarray,
    *,
    decay: float = 0.995,
    eos_id: int = 50256,
    dtype: Any = np.float32,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """
    Strictly causal, article-reset sparse exponentially decayed Kuhn-De Mori discrete
    unigram cache distributions at `eval_positions` (zero future leakage, float64 division
    before output cast so long articles at aggressive decay never overflow float32).
    """
    toks = np.asarray(token_ids, dtype=np.int64)
    ev_pos = np.asarray(eval_positions, dtype=np.int64)
    N = len(ev_pos)
    pos_map = {int(p): i for i, p in enumerate(ev_pos.tolist())}
    rows_k: List[Optional[np.ndarray]] = [None] * N
    rows_v: List[Optional[np.ndarray]] = [None] * N
    dec = float(decay)
    counts: Dict[int, float] = {}
    scale = 1.0
    total_scaled = 0.0
    for t in range(len(toks)):
        wid = int(toks[t])
        if wid == eos_id:
            counts.clear()
            scale = 1.0
            total_scaled = 0.0
            continue
        scale *= dec
        if scale < 1e-20:
            for k in list(counts.keys()):
                counts[k] *= scale
            total_scaled *= scale
            scale = 1.0
        inv_s = 1.0 / scale
        counts[wid] = counts.get(wid, 0.0) + inv_s
        total_scaled += inv_s
        ev_i = pos_map.get(t)
        if ev_i is not None and total_scaled > 0.0:
            ks = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
            vs64 = np.fromiter(counts.values(), dtype=np.float64, count=len(counts)) / total_scaled
            rows_k[ev_i] = ks
            rows_v[ev_i] = vs64.astype(dtype, copy=False)
    return rows_k, rows_v


# =============================================================================
# 3. WAVE 14 THM 3 + WAVE 14-A — SUBSPACE-FACTORED SLOTS & SYMMETRIC MAHALANOBIS
# =============================================================================


def block_diag_orthogonal(Q_outer: np.ndarray, Q_inner: np.ndarray) -> np.ndarray:
    """Construct block-diagonal orthogonal matrix `Q_outer (+) Q_inner`."""
    Qo = np.asarray(Q_outer, dtype=np.float64)
    Qi = np.asarray(Q_inner, dtype=np.float64)
    do, di = Qo.shape[0], Qi.shape[0]
    M = np.zeros((do + di, do + di), dtype=np.float64)
    M[:do, :do] = Qo
    M[do:, do:] = Qi
    return M


def fit_symmetric_mahalanobis_whitener(
    X_bath: np.ndarray,
    *,
    eps: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Wave 14-A (`MetricCompatibilityAndShrinkage.lean`): compute symmetric positive-definite
    bath Gram matrix `G = eps * I + X_bath^T X_bath / N`, its exact inverse `G_inv`, and
    symmetric inverse square root `W = G^(-1/2)` satisfying `W^T W = G_inv`.
    """
    X = np.asarray(X_bath, dtype=np.float64)
    N, d = X.shape
    G = float(eps) * np.eye(d, dtype=np.float64) + (X.T @ X) / float(max(N, 1))
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 1e-12)
    G_inv = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    W_inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return {
        "G": G,
        "G_inv": 0.5 * (G_inv + G_inv.T),
        "W_inv_sqrt": 0.5 * (W_inv_sqrt + W_inv_sqrt.T),
        "cond_number": float(np.max(eigvals) / np.min(eigvals)),
    }


def symmetric_mahalanobis_cosine(
    queries: np.ndarray,
    anchors: np.ndarray,
    W_inv_sqrt: np.ndarray,
) -> np.ndarray:
    """
    Exact symmetric Mahalanobis cosine `mahalCos G x y = <W x, W y> / (||W x|| ||W y||)`
    where `W^T W = G^(-1)` (Wave 14-A Thm 1b: strict global max 1 at `x = alpha * y`,
    zero rank-inversion collapse at any condition number `kappa`).
    """
    Q_w = _normalize_rows(np.asarray(queries, dtype=np.float64) @ np.asarray(W_inv_sqrt, dtype=np.float64).T)
    A_w = _normalize_rows(np.asarray(anchors, dtype=np.float64) @ np.asarray(W_inv_sqrt, dtype=np.float64).T)
    return Q_w @ A_w.T


def asymmetric_whitened_cosine(
    queries: np.ndarray,
    anchors: np.ndarray,
    G_inv: np.ndarray,
) -> np.ndarray:
    """
    One-sided asymmetric precision whitening `unit(G^(-1) q) . unit(a)` (Wave 14-A Thm 1a
    negative control demonstrating dominant-subspace O(1/kappa) metric collapse).
    """
    Q_asym = _normalize_rows(np.asarray(queries, dtype=np.float64) @ np.asarray(G_inv, dtype=np.float64).T)
    A_unit = _normalize_rows(np.asarray(anchors, dtype=np.float64))
    return Q_asym @ A_unit.T


# =============================================================================
# 4. WAVE 14 THM 4 — AFFINE MIDPOINT-CENTERED FIBER-LOCALIZED INVOLUTION
# =============================================================================


def householder_origin_reflection(q: np.ndarray) -> np.ndarray:
    """Origin-anchored rank-1 Householder reflection `R_q = I - 2 q q^T` (`det = -1`, `R^2 = I`)."""
    v = np.asarray(q, dtype=np.float64).ravel()
    vn = float(np.linalg.norm(v))
    _require(vn > 1e-12, "Reflection axis q must be nonzero.")
    u = v / vn
    return np.eye(len(u), dtype=np.float64) - 2.0 * np.outer(u, u)


def apply_affine_reflection(
    X: np.ndarray,
    midpoint: np.ndarray,
    projector: np.ndarray,
) -> np.ndarray:
    """
    Wave 14 Thm 4 exact affine fiber-localized midpoint-centered involution:
      T_{m, P}(x) = m + (x - m) - 2 P (x - m)
    where P = P^T = P^2 is an orthogonal projector onto the active polarity fiber.
    Satisfies exact T(T(x)) = x, T(m) = m, bilateral swap on range(P), and exact
    identity on ker(P) (orthogonal neutral directions).
    """
    arr = np.asarray(X, dtype=np.float64)
    m = np.asarray(midpoint, dtype=np.float64).ravel()
    P = np.asarray(projector, dtype=np.float64)
    diff = arr - m
    return m + diff - 2.0 * (diff @ P.T)


def fit_affine_domain_reflections(
    A_cal: np.ndarray,
    B_cal: np.ndarray,
    *,
    n_domains: int = 1,
    rank: int = 1,
    domain_labels: Optional[np.ndarray] = None,
    seed: int = 14004,
) -> Dict[str, Any]:
    """
    Fit `n_domains` affine midpoint-centered fiber involutions `(m_c, P_c)` strictly on
    calibration antonym pairs `(A_cal, B_cal)`:
      m_i = (a_i + b_i) / 2,  d_i = (a_i - b_i) / 2.
    If `domain_labels` is None and `n_domains > 1`, cluster pair midpoints unsupervised
    via spherical Lloyd k-means (zero test labels!). Inside each domain cluster c:
      - midpoint `m_c` = mean of pair midpoints `m_i` in cluster c
      - polarity fiber projector `P_c = Q_c Q_c^T` from top-`rank` right singular vectors
        of cluster half-differences `D_c` (capped at `min(rank, n_c)`).
    """
    A = np.asarray(A_cal, dtype=np.float64)
    B = np.asarray(B_cal, dtype=np.float64)
    N, d = A.shape
    M = 0.5 * (A + B)
    D = 0.5 * (A - B)
    K = int(n_domains)
    r_req = int(rank)
    _require(1 <= K <= N and 1 <= r_req <= d, "Invalid n_domains or rank.")

    if domain_labels is not None:
        labels = np.asarray(domain_labels, dtype=np.int32)
        uniq = np.unique(labels)
        K = int(len(uniq))
        # Remap to 0..K-1
        remapped = np.zeros_like(labels)
        for idx_u, uval in enumerate(uniq):
            remapped[labels == uval] = idx_u
        labels = remapped
    elif K == 1:
        labels = np.zeros(N, dtype=np.int32)
    else:
        M_unit = _normalize_rows(M)
        rng = np.random.default_rng(int(seed))
        cents = np.zeros((K, d), dtype=np.float64)
        cents[0] = M_unit[int(rng.integers(0, N))]
        min_d = np.maximum(0.0, 1.0 - M_unit @ cents[0])
        for k in range(1, K):
            pr = min_d / max(float(np.sum(min_d)), 1e-12)
            cents[k] = M_unit[int(rng.choice(N, p=pr))]
            min_d = np.minimum(min_d, np.maximum(0.0, 1.0 - M_unit @ cents[k]))
        labels = np.zeros(N, dtype=np.int32)
        for _ in range(30):
            nl = np.argmax(M_unit @ cents.T, axis=1).astype(np.int32)
            if np.array_equal(nl, labels):
                break
            labels = nl
            for k in range(K):
                mk = labels == k
                if np.any(mk):
                    c = np.mean(M_unit[mk], axis=0)
                    cn = float(np.linalg.norm(c))
                    if cn > 1e-12:
                        cents[k] = c / cn

    midpoints = np.zeros((K, d), dtype=np.float64)
    routing_centroids = np.zeros((K, d), dtype=np.float64)
    projectors = np.zeros((K, d, d), dtype=np.float64)
    effective_ranks = np.zeros(K, dtype=np.int32)
    counts = np.zeros(K, dtype=np.int32)

    # Global fallback projector in case a cluster is empty
    _, _, Vt_g = np.linalg.svd(D, full_matrices=False)
    r_g = min(r_req, Vt_g.shape[0])
    P_global = Vt_g[:r_g].T @ Vt_g[:r_g]
    m_global = np.mean(M, axis=0)

    for k in range(K):
        mk = labels == k
        nk = int(np.sum(mk))
        counts[k] = nk
        if nk == 0:
            midpoints[k] = m_global
            routing_centroids[k] = _normalize_rows(m_global[None, :])[0]
            projectors[k] = P_global
            effective_ranks[k] = r_g
            continue
        m_c = np.mean(M[mk], axis=0)
        midpoints[k] = m_c
        routing_centroids[k] = _normalize_rows(m_c[None, :])[0]
        D_c = D[mk]
        _, s_c, Vt_c = np.linalg.svd(D_c, full_matrices=False)
        r_eff = int(min(r_req, int(np.sum(s_c > 1e-12))))
        r_eff = max(r_eff, 1)
        Q_c = Vt_c[:r_eff].T  # (d, r_eff)
        projectors[k] = Q_c @ Q_c.T
        effective_ranks[k] = r_eff

    return {
        "n_domains": K,
        "midpoints": midpoints,
        "routing_centroids": routing_centroids,
        "projectors": projectors,
        "effective_ranks": effective_ranks,
        "counts": counts,
        "labels": labels,
    }


def route_and_apply_affine_reflection(
    X: np.ndarray,
    model: Dict[str, Any],
    *,
    domain_override: Optional[np.ndarray] = None,
    renormalize_sphere: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Route each query row x to its nearest midpoint centroid (purely unsupervised unless
    `domain_override` is explicitly given as an oracle diagnostic) and apply the exact
    Wave 14 Thm 4 affine involution `T_{m_c, P_c}(x)`.
    """
    arr = np.asarray(X, dtype=np.float64)
    if domain_override is not None:
        dom_idx = np.asarray(domain_override, dtype=np.int32)
    else:
        X_unit = _normalize_rows(arr)
        dom_idx = np.argmax(X_unit @ model["routing_centroids"].T, axis=1).astype(np.int32)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        c = int(dom_idx[i])
        out[i] = apply_affine_reflection(arr[i], model["midpoints"][c], model["projectors"][c])
    if renormalize_sphere:
        out = _normalize_rows(out)
    return out, dom_idx


# =============================================================================
# 5. WAVE 14 THM 5 — CONTRASTIVE DARK-KNOWLEDGE BASIN SEPARATION & SU(2) LOHE
# =============================================================================


def contrastive_basin_energy(
    z: np.ndarray,
    z_pos: np.ndarray,
    z_err: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Wave 14 Thm 5 contrastive dark-knowledge trajectory energy on S^{D-1}:
      E_alpha(z) = -(1/2) (z_pos . z)^2 + (alpha / 2) (z_err . z)^2.
    """
    Z = np.asarray(z, dtype=np.float64)
    zp = np.asarray(z_pos, dtype=np.float64)
    ze = np.asarray(z_err, dtype=np.float64)
    sp_pos = np.sum(Z * zp, axis=-1)
    sp_err = np.sum(Z * ze, axis=-1)
    return -0.5 * (sp_pos ** 2) + 0.5 * float(alpha) * (sp_err ** 2)


def contrastive_spherical_gradient_force(
    z: np.ndarray,
    z_pos: np.ndarray,
    z_err: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Exact negative spherical gradient (tangent descent force = BridgeLohe.loheRHS
    on S^{D-1} / S^3 ~= SU(2)) for `E_alpha(z)`:
      g_ambient = -grad E_alpha(z) = (z_pos . z) z_pos - alpha (z_err . z) z_err
      F_tan(z)  = g_ambient - <g_ambient, z> z.
    """
    Z = np.asarray(z, dtype=np.float64)
    zp = np.asarray(z_pos, dtype=np.float64)
    ze = np.asarray(z_err, dtype=np.float64)
    sp_pos = np.sum(Z * zp, axis=-1, keepdims=True)
    sp_err = np.sum(Z * ze, axis=-1, keepdims=True)
    g_amb = sp_pos * zp - float(alpha) * sp_err * ze
    rad = np.sum(g_amb * Z, axis=-1, keepdims=True)
    return g_amb - rad * Z


def contrastive_spherical_relaxation(
    z_init: np.ndarray,
    z_pos: np.ndarray,
    z_err: np.ndarray,
    *,
    alpha: float,
    step_size: float = 0.15,
    n_steps: int = 40,
) -> Dict[str, Any]:
    """
    Run normalized spherical gradient descent (`BridgeLohe.loheRHS` retraction) under
    contrastive dark-knowledge coupling `J^+ - alpha J^-`, with Armijo monotone safety.
    """
    Z = _normalize_rows(np.asarray(z_init, dtype=np.float64))
    zp = _normalize_rows(np.asarray(z_pos, dtype=np.float64))
    ze = _normalize_rows(np.asarray(z_err, dtype=np.float64))
    E_init = contrastive_basin_energy(Z, zp, ze, alpha)
    Z_cur = Z.copy()
    E_cur = E_init.copy()
    if Z_cur.ndim == 1:
        eta = float(step_size)
        for _ in range(int(n_steps)):
            F = contrastive_spherical_gradient_force(Z_cur, zp, ze, alpha)
            cand = _normalize_rows(Z_cur + eta * F)
            E_cand = contrastive_basin_energy(cand, zp, ze, alpha)
            if bool(E_cand <= E_cur + 1e-15):
                Z_cur = cand
                E_cur = E_cand
            else:
                eta *= 0.5
    else:
        eta_vec = np.full(Z_cur.shape[0], float(step_size), dtype=np.float64)
        for _ in range(int(n_steps)):
            F = contrastive_spherical_gradient_force(Z_cur, zp, ze, alpha)
            cand = _normalize_rows(Z_cur + eta_vec[:, None] * F)
            E_cand = contrastive_basin_energy(cand, zp, ze, alpha)
            improved = E_cand <= E_cur + 1e-15
            Z_cur = np.where(improved[:, None], cand, Z_cur)
            E_cur = np.where(improved, E_cand, E_cur)
            eta_vec = np.where(improved, eta_vec, 0.5 * eta_vec)

    return {
        "z_final": Z_cur,
        "E_init": E_init,
        "E_final": E_cur,
        "cos_pos_final": np.sum(Z_cur * zp, axis=-1),
        "cos_err_final": np.sum(Z_cur * ze, axis=-1),
    }


__all__ = [
    "ExactRecursiveMKN4EvalTables",
    "apply_affine_reflection",
    "asymmetric_whitened_cosine",
    "block_diag_orthogonal",
    "build_sparse_article_cache_rows",
    "build_true_recursive_mkn4_prob_batch",
    "contrastive_basin_energy",
    "contrastive_spherical_gradient_force",
    "contrastive_spherical_relaxation",
    "fit_affine_domain_reflections",
    "fit_base_sector_operators_single_stage",
    "fit_symmetric_mahalanobis_whitener",
    "fit_true_recursive_mkn4_eval_tables",
    "householder_origin_reflection",
    "rollout_article_unigram_cache_logprobs",
    "rollout_continuous_curve_with_pivots",
    "route_and_apply_affine_reflection",
    "spectral_fiber_dimensions",
    "symmetric_mahalanobis_cosine",
    "truncate_atlas_subspace",
]

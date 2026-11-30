"""
Analytical Non-Abelian Procrustes Gauge Transport, Associative NPD Super-Node Folding,
and Backtracking Spherical Nematic Relaxation (`zero_nn/procrustes_gauge.py`).

Directly implements Wave 12 Lean 4 Rung-0 theorems (`ChiralStrategyAndGaugeComposition.lean`,
Theorems 4, 5, and 6) at full-vocabulary scale (e.g., V = 50,257 English tokens, d = 128):

  1. `fit_procrustes_orthogonal(M)`:
     Closed-form SVD polar projection R* = P Q^T in O(d) globally maximizing tr(R^T M)
     (Wave 12 Thm 4a: exact Frobenius-MotherSpine equivalence).
  2. `fit_abelian_torus_u1(M, Q_basis)`:
     Closed-form commuting maximal-torus operator R_ab = Q^T D Q in SO(2)^{floor(d/2)}
     sharing a common Real-Schur orthogonal basis Q (||[R_a, R_b]||_F < 1e-12).
  3. `fit_ridge_linear_operator(G_uu, M_uv, reg_lam)`:
     Closed-form unconstrained Tikhonov/Ridge linear transport operator A in R^{d x d}
     (fair matched-matrix-size non-orthogonal comparator per d425 D4).
  4. `fit_trigram_gauge_operators(...)`:
     Fast single-pass unsupervised analytical operator fitter from raw train-only token
     streams (zero neural nets, zero autograd, zero SGD, zero LLM labels), returning
     matched Procrustes O(d), Ridge linear, Abelian torus, and Permuted-operator families
     for both next-token predictive transitions (U_out -> W_in) and same-fiber bidirectional
     sentence transport (U_out -> U_out, W_in -> W_in).
  5. `transport_sentence_bidirectional_gauge(...)`:
     Path-ordered forward + reciprocal-backward gauge recurrence on S^{d-1} x S^{d-1},
     producing unit-sphere sentence representations in S^{2d-1} with matched identity-operator
     and operator-family controls.
  6. `fold_sequence_with_r_super(...)`:
     Associative super-node NPD folding over disjoint non-overlapping spans: computes AND applies
     the composed orthogonal operator R_super = prod R_w in O(d) (or locked clause operator
     R_locked) while retaining folded clause internal state z_super.
  7. `relax_spherical_nematic_batch(...)` & `relax_spherical_nematic_batch_diagnostics(...)`:
     Backtracking spherical Riemannian gradient descent on E(z) = -<h, z> + (gamma/2) z^T C z
     with informative optimization diagnostics (fraction of rows moved, gradient norms before
     and after, backtrack rejections, and mean energy drop).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import schur

from .nematic_lohe import row_l2_normalize


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def fit_procrustes_orthogonal(M: np.ndarray) -> np.ndarray:
    """
    Closed-form Orthogonal Procrustes maximizer R* in O(d) of tr(R^T M)
    (Wave 12 Thm 4a: R* = P Q^T where M = P Sigma Q^T).
    Maps row vectors u -> u @ R* to match v when M = U^T V + lam * I.
    """
    M64 = np.asarray(M, dtype=np.float64)
    _require(M64.ndim == 2 and M64.shape[0] == M64.shape[1] and M64.shape[0] >= 1,
             f"Expected non-empty square matrix M, got shape {M64.shape}.")
    _require(bool(np.all(np.isfinite(M64))), "M contains non-finite values.")
    P, _, Qt = np.linalg.svd(M64, full_matrices=False)
    return (P @ Qt).astype(np.float64, copy=False)


def real_schur_torus_basis(R_gen: np.ndarray) -> np.ndarray:
    """
    Build an orthogonal change-of-basis Q_ab in O(d) from the Real Schur form of R_gen
    such that 2x2 rotation blocks align onto canonical (2j, 2j+1) coordinate pairs.
    """
    R64 = np.asarray(R_gen, dtype=np.float64)
    d = R64.shape[0]
    T_s, Q_s = schur(R64, output="real")
    Q_ab = Q_s.T
    pairs: List[int] = []
    singles: List[int] = []
    i = 0
    while i < d:
        if i + 1 < d and abs(float(T_s[i + 1, i])) > 1e-8:
            pairs.extend([i, i + 1])
            i += 2
        else:
            singles.append(i)
            i += 1
    pairs.extend(singles)
    return np.ascontiguousarray(Q_ab[pairs, :], dtype=np.float64)


def fit_abelian_torus_u1(M: np.ndarray, Q_basis: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Closed-form maximal-torus operator R_ab = Q^T D Q in SO(2)^{floor(d/2)} maximizing
    tr(R^T M) over all block-2x2 proper rotations sharing orthogonal basis Q_basis.
    Any family sharing Q_basis commutes identically (||R_a R_b - R_b R_a||_F < 1e-12).
    """
    M64 = np.asarray(M, dtype=np.float64)
    d = M64.shape[0]
    _require(M64.ndim == 2 and M64.shape[1] == d and d >= 2, f"Expected square d>=2, got {M64.shape}.")
    Mq = M64 if Q_basis is None else (Q_basis @ M64 @ Q_basis.T)
    D_mat = np.eye(d, dtype=np.float64)
    for j in range(0, d - 1, 2):
        a = float(Mq[j, j] + Mq[j + 1, j + 1])
        b = float(Mq[j, j + 1] - Mq[j + 1, j])
        n = math.hypot(a, b)
        if n <= 1e-15:
            c, s = 1.0, 0.0
        else:
            c, s = a / n, b / n
        D_mat[j, j] = c
        D_mat[j, j + 1] = s
        D_mat[j + 1, j] = -s
        D_mat[j + 1, j + 1] = c
    if Q_basis is None:
        return D_mat
    return (Q_basis.T @ D_mat @ Q_basis).astype(np.float64, copy=False)


def fit_commuting_signed_orthogonal(
    M: np.ndarray,
    Q_basis: Optional[np.ndarray] = None,
    *,
    n_sign_axes: int = 8,
) -> np.ndarray:
    """
    Closed-form exact maximizer of tr(R^T M) over the commuting orthogonal subgroup
    Q^T (SO(2)^m x O(1)^s) Q subset O(d), where s = min(n_sign_axes, d) and 2m = d - s (even).

    Unlike pure SO(2)^{d/2}, this commuting family allows det = -1 reflections (eigenvalues +/-1)
    on the s designated sign axes while preserving exact pairwise commutation across ALL operators
    sharing Q_basis (||R_a R_b - R_b R_a||_F < 1e-12), separating commutativity from determinant!
    """
    M64 = np.asarray(M, dtype=np.float64)
    d = M64.shape[0]
    _require(M64.ndim == 2 and M64.shape[1] == d and d >= 2, f"Expected square d>=2, got {M64.shape}.")
    s_axes = max(0, min(int(n_sign_axes), d))
    rot_dim = d - s_axes
    if rot_dim % 2 == 1:
        rot_dim -= 1
    Mq = M64 if Q_basis is None else (Q_basis @ M64 @ Q_basis.T)
    D_mat = np.eye(d, dtype=np.float64)
    for j in range(0, rot_dim, 2):
        a = float(Mq[j, j] + Mq[j + 1, j + 1])
        b = float(Mq[j, j + 1] - Mq[j + 1, j])
        n = math.hypot(a, b)
        if n <= 1e-15:
            c, s = 1.0, 0.0
        else:
            c, s = a / n, b / n
        D_mat[j, j] = c
        D_mat[j, j + 1] = s
        D_mat[j + 1, j] = -s
        D_mat[j + 1, j + 1] = c
    for j in range(rot_dim, d):
        D_mat[j, j] = 1.0 if float(Mq[j, j]) >= 0.0 else -1.0
    if Q_basis is None:
        return D_mat
    return (Q_basis.T @ D_mat @ Q_basis).astype(np.float64, copy=False)


def fit_ridge_linear_operator(
    G_uu: np.ndarray,
    M_uv: np.ndarray,
    reg_lam: float = 10.0,
    *,
    shrink_to_identity: bool = True,
) -> np.ndarray:
    """
    Closed-form unconstrained Ridge linear transport operator A in R^{d x d} minimizing:
        ||U A - V||_F^2 + reg_lam * ||A - A_0||_F^2,
    where A_0 = I (if shrink_to_identity=True, matching Procrustes identity prior) or 0.
    """
    G = np.asarray(G_uu, dtype=np.float64)
    M = np.asarray(M_uv, dtype=np.float64)
    d = G.shape[0]
    _require(G.shape == (d, d) and M.shape == (d, d), f"Shape mismatch: {G.shape} vs {M.shape}.")
    _require(reg_lam > 0.0 and math.isfinite(reg_lam), f"reg_lam must be positive finite, got {reg_lam}.")
    eye = np.eye(d, dtype=np.float64)
    lhs = G + float(reg_lam) * eye
    rhs = M + float(reg_lam) * eye if shrink_to_identity else M
    return np.linalg.solve(lhs, rhs).astype(np.float64, copy=False)


def max_orthogonality_error(R_ops: np.ndarray) -> float:
    """Maximum Frobenius orthogonality error max_k ||R_k^T R_k - I||_F."""
    arr = np.asarray(R_ops, dtype=np.float64)
    if arr.ndim == 2:
        d = arr.shape[0]
        return float(np.linalg.norm(arr.T @ arr - np.eye(d), ord="fro"))
    d = arr.shape[1]
    eye = np.eye(d, dtype=np.float64)
    return float(max(np.linalg.norm(arr[k].T @ arr[k] - eye, ord="fro") for k in range(arr.shape[0])))


def max_pairwise_commutator(R_ops: np.ndarray, max_pairs_n: int = 32) -> float:
    """Maximum pairwise commutator norm ||R_i R_j - R_j R_i||_F across first max_pairs_n ops."""
    arr = np.asarray(R_ops, dtype=np.float64)
    n = min(arr.shape[0], int(max_pairs_n))
    best = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            c = float(np.linalg.norm(arr[i] @ arr[j] - arr[j] @ arr[i], ord="fro"))
            if c > best:
                best = c
    return best


@dataclass(frozen=True)
class TrigramGaugeOperatorBank:
    """
    Analytical unsupervised word-operator bank fitted strictly from train trigrams (w_{t-1}, w_t, w_{t+1}).
    Stores matched operator families on slot indices [0..K_op-1] plus fallback operator at slot K_op.
    """

    vocab_size: int
    dim_fiber: int
    k_ops: int
    tok_to_slot: np.ndarray           # (V,) int32, maps token_id -> 0..K_op (K_op = fallback)
    counts: np.ndarray                # (K_op + 1,) int64 trigram occurrence counts per slot
    n_ops_fitted: int
    Q_ab_basis: np.ndarray            # (d, d) shared Real-Schur orthogonal basis for Abelian torus
    R_procrustes: np.ndarray          # (K_op + 1, d, d) float32 in O(d)
    R_abelian: np.ndarray             # (K_op + 1, d, d) float32 in SO(2)^{d/2} (shared Q_ab)
    R_ridge: np.ndarray               # (K_op + 1, d, d) float32 unconstrained Ridge linear
    R_permuted: np.ndarray            # (K_op + 1, d, d) float32 scrambled lexical binding null
    max_orth_err_procrustes: float
    max_orth_err_abelian: float
    max_commutator_procrustes_top32: float
    max_commutator_abelian_top32: float


def fit_trigram_gauge_operators(
    token_stream: np.ndarray,
    X_left: np.ndarray,
    Y_right: np.ndarray,
    top_k_tok_ids: Sequence[int],
    *,
    reg_lam_proc: float = 25.0,
    reg_lam_ridge: float = 25.0,
    min_count: int = 50,
    perm_seed: int = 911,
    boundary_token_id: Optional[int] = None,
    reverse: bool = False,
) -> TrigramGaugeOperatorBank:
    """
    Fit unsupervised analytical word gauge operators conditioned on center word w_t across
    a raw train-only token stream:
      - If `reverse=False` (forward): maps X_left[w_{t-1}] -> Y_right[w_{t+1}]
      - If `reverse=True`  (backward): maps X_left[w_{t+1}] -> Y_right[w_{t-1}]

    Produces FOUR matched operator banks from the exact same trigram sufficient statistics:
      - Procrustes O(d) (Wave 12 Thm 4a)
      - Shared-basis Abelian maximal torus SO(2)^{floor(d/2)} (Real-Schur Q_ab)
      - Unconstrained Ridge linear operator (d425 D4 control, identity shrinkage)
      - Permuted-operator null (bijective permutation of fitted Procrustes operators)

    Zero neural networks, zero autograd, zero SGD, zero validation/test leakage.
    """
    toks = np.asarray(token_stream, dtype=np.int64)
    _require(toks.ndim == 1 and toks.size >= 3, "token_stream must be 1D with length >= 3.")
    Xl = np.asarray(X_left, dtype=np.float32)
    Yr = np.asarray(Y_right, dtype=np.float32)
    V, d = Xl.shape
    _require(Yr.shape == (V, d), f"Expected Y_right shape {(V, d)}, got {Yr.shape}.")
    top_ids = np.asarray(top_k_tok_ids, dtype=np.int64)
    K_op = int(top_ids.size)
    _require(K_op >= 1 and int(np.max(top_ids)) < V and int(np.min(top_ids)) >= 0,
             "top_k_tok_ids out of range.")

    tok_to_slot = np.full(V, K_op, dtype=np.int32)
    tok_to_slot[top_ids] = np.arange(K_op, dtype=np.int32)

    p2 = toks[2:] if reverse else toks[:-2]
    mid = toks[1:-1]
    nxt = toks[:-2] if reverse else toks[2:]
    valid = (p2 >= 0) & (p2 < V) & (mid >= 0) & (mid < V) & (nxt >= 0) & (nxt < V)
    if boundary_token_id is not None:
        b = int(boundary_token_id)
        valid &= (p2 != b) & (mid != b) & (nxt != b)
    p2 = p2[valid]
    mid = mid[valid]
    nxt = nxt[valid]
    _require(mid.size > 0, "No valid trigrams found in token_stream.")

    # Accumulate global fallback sufficient statistics in chunks (memory-bounded O(chunk * d))
    M_glob = np.zeros((d, d), dtype=np.float64)
    G_glob = np.zeros((d, d), dtype=np.float64)
    chunk = 250_000
    for s0 in range(0, mid.size, chunk):
        s1 = min(s0 + chunk, mid.size)
        U_c = Xl[p2[s0:s1]]
        V_c = Yr[nxt[s0:s1]]
        M_glob += (U_c.T @ V_c).astype(np.float64)
        G_glob += (U_c.T @ U_c).astype(np.float64)

    eye_proc = float(reg_lam_proc) * np.eye(d, dtype=np.float64)
    R_fallback_proc = fit_procrustes_orthogonal(M_glob + eye_proc)
    Q_ab = real_schur_torus_basis(R_fallback_proc)
    R_fallback_ab = fit_abelian_torus_u1(M_glob + eye_proc, Q_basis=Q_ab)
    R_fallback_ridge = fit_ridge_linear_operator(G_glob, M_glob, reg_lam=reg_lam_ridge, shrink_to_identity=True)

    # Single-pass grouping of mid tokens belonging to top K_op slots
    slots_all = tok_to_slot[mid]
    in_top = slots_all < K_op
    slots_k = slots_all[in_top]
    p2_k = p2[in_top]
    nxt_k = nxt[in_top]

    order = np.argsort(slots_k, kind="mergesort")
    slots_s = slots_k[order]
    p2_s = p2_k[order]
    nxt_s = nxt_k[order]
    bounds = np.searchsorted(slots_s, np.arange(K_op + 1))

    R_proc = np.empty((K_op + 1, d, d), dtype=np.float64)
    R_ab = np.empty((K_op + 1, d, d), dtype=np.float64)
    R_ridge = np.empty((K_op + 1, d, d), dtype=np.float64)
    R_proc[:] = R_fallback_proc
    R_ab[:] = R_fallback_ab
    R_ridge[:] = R_fallback_ridge

    counts = np.zeros(K_op + 1, dtype=np.int64)
    counts[K_op] = int(mid.size)
    n_fitted = 0
    fitted_slots: List[int] = []

    for s in range(K_op):
        lo, hi = int(bounds[s]), int(bounds[s + 1])
        cnt = hi - lo
        counts[s] = cnt
        if cnt < int(min_count):
            continue
        # Accumulate in chunks if a stopword has >250k occurrences
        if cnt <= chunk:
            U_w = Xl[p2_s[lo:hi]]
            V_w = Yr[nxt_s[lo:hi]]
            M_w = (U_w.T @ V_w).astype(np.float64)
            G_w = (U_w.T @ U_w).astype(np.float64)
        else:
            M_w = np.zeros((d, d), dtype=np.float64)
            G_w = np.zeros((d, d), dtype=np.float64)
            for c0 in range(lo, hi, chunk):
                c1 = min(c0 + chunk, hi)
                U_c = Xl[p2_s[c0:c1]]
                V_c = Yr[nxt_s[c0:c1]]
                M_w += (U_c.T @ V_c).astype(np.float64)
                G_w += (U_c.T @ U_c).astype(np.float64)

        R_proc[s] = fit_procrustes_orthogonal(M_w + eye_proc)
        R_ab[s] = fit_abelian_torus_u1(M_w + eye_proc, Q_basis=Q_ab)
        R_ridge[s] = fit_ridge_linear_operator(G_w, M_w, reg_lam=reg_lam_ridge, shrink_to_identity=True)
        n_fitted += 1
        fitted_slots.append(s)

    # Permuted-operator null: random permutation across fitted slots (guaranteed non-identity, same spectrum)
    R_perm = R_proc.copy()
    if len(fitted_slots) >= 2:
        rng = np.random.default_rng(int(perm_seed))
        perm_idx = np.asarray(fitted_slots, dtype=np.int64)
        shuffled = rng.permutation(perm_idx)
        # Ensure no accidental identity permutation
        if np.array_equal(shuffled, perm_idx):
            shuffled = np.roll(perm_idx, 1)
        R_perm[perm_idx] = R_proc[shuffled]

    orth_proc = max_orthogonality_error(R_proc)
    orth_ab = max_orthogonality_error(R_ab)
    comm_proc = max_pairwise_commutator(R_proc, max_pairs_n=32)
    comm_ab = max_pairwise_commutator(R_ab, max_pairs_n=32)

    return TrigramGaugeOperatorBank(
        vocab_size=V,
        dim_fiber=d,
        k_ops=K_op,
        tok_to_slot=tok_to_slot,
        counts=counts,
        n_ops_fitted=n_fitted,
        Q_ab_basis=Q_ab,
        R_procrustes=R_proc.astype(np.float32),
        R_abelian=R_ab.astype(np.float32),
        R_ridge=R_ridge.astype(np.float32),
        R_permuted=R_perm.astype(np.float32),
        max_orth_err_procrustes=orth_proc,
        max_orth_err_abelian=orth_ab,
        max_commutator_procrustes_top32=comm_proc,
        max_commutator_abelian_top32=comm_ab,
    )


def transport_sentence_bidirectional_gauge(
    token_ids: Sequence[int],
    U_out: np.ndarray,
    W_in: np.ndarray,
    tok_to_slot: Optional[np.ndarray],
    R_fwd: Optional[np.ndarray],
    R_bwd: Optional[np.ndarray],
    *,
    alpha_gauge: float = 0.45,
    pool: str = "mean",
    identity_mode: bool = False,
    normalize_rot: bool = False,
) -> np.ndarray:
    """
    Path-ordered bidirectional gauge transport sentence embedding on S^{d-1} x S^{d-1} -> S^{2d-1}:
      Forward  (t = 0..L-1): h_t^-> = norm((1 - alpha) U_out[w_t] + alpha * rot_f)
      Backward (t = L-1..0): h_t^<- = norm((1 - alpha) W_in[w_t]  + alpha * rot_b)

    When `identity_mode=True`, uses R_fwd = R_bwd = I_d at identical alpha_gauge (exact recurrence control!).
    When `normalize_rot=True`, unit-normalizes `h @ R` prior to mixing (an exact no-op for all orthogonal
    operators in O(d), while preventing OLS norm-shrinkage bias for non-orthogonal Ridge operators).
    Supports `pool in {"mean", "last"}` ("mean" averages trajectory states; "last" takes final states).
    Returns a unit-norm vector on S^{2d-1} (exact same ambient dimension as CC_dirJW product sphere).
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    d = int(U_out.shape[1])
    if ids.size == 0:
        return np.zeros(2 * d, dtype=np.float64)
    L = int(ids.size)
    a = float(alpha_gauge)
    one_m_a = 1.0 - a
    _require(0.0 <= a <= 1.0, f"alpha_gauge must be in [0, 1], got {a}.")
    _require(pool in ("mean", "last"), f"pool must be 'mean' or 'last', got {pool}.")

    H_f = np.empty((L, d), dtype=np.float64)
    h = np.zeros(d, dtype=np.float64)
    for t in range(L):
        wid = int(ids[t])
        u_t = U_out[wid].astype(np.float64, copy=False)
        if t == 0:
            h = u_t.copy()
        else:
            if identity_mode or R_fwd is None or tok_to_slot is None:
                rot = h
            else:
                sl = int(tok_to_slot[wid])
                rot = h @ R_fwd[sl].astype(np.float64, copy=False)
                if normalize_rot:
                    nr = float(np.linalg.norm(rot))
                    if nr > 1e-12:
                        rot = rot / nr
            cand = one_m_a * u_t + a * rot
            n = float(np.linalg.norm(cand))
            h = cand / n if n > 1e-12 else u_t.copy()
        H_f[t] = h

    H_b = np.empty((L, d), dtype=np.float64)
    hb = np.zeros(d, dtype=np.float64)
    for t in range(L - 1, -1, -1):
        wid = int(ids[t])
        w_t = W_in[wid].astype(np.float64, copy=False)
        if t == L - 1:
            hb = w_t.copy()
        else:
            if identity_mode or R_bwd is None or tok_to_slot is None:
                rot_b = hb
            else:
                sl = int(tok_to_slot[wid])
                rot_b = hb @ R_bwd[sl].astype(np.float64, copy=False)
                if normalize_rot:
                    nrb = float(np.linalg.norm(rot_b))
                    if nrb > 1e-12:
                        rot_b = rot_b / nrb
            cand_b = one_m_a * w_t + a * rot_b
            nb = float(np.linalg.norm(cand_b))
            hb = cand_b / nb if nb > 1e-12 else w_t.copy()
        H_b[t] = hb

    if pool == "mean":
        vf = np.mean(H_f, axis=0)
        vb = np.mean(H_b, axis=0)
    else:
        vf = H_f[-1]
        vb = H_b[0]

    nf = float(np.linalg.norm(vf))
    nb = float(np.linalg.norm(vb))
    vf = vf / nf if nf > 1e-12 else np.zeros(d, dtype=np.float64)
    vb = vb / nb if nb > 1e-12 else np.zeros(d, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    out = np.concatenate([vf * inv_s2, vb * inv_s2], axis=0)
    no = float(np.linalg.norm(out))
    return out / no if no > 1e-12 else np.zeros(2 * d, dtype=np.float64)


def relax_spherical_nematic_batch_diagnostics(
    H_field: np.ndarray,
    C_cov: np.ndarray,
    *,
    gamma_nem: float = 0.25,
    steps: int = 6,
    eta_init: float = 0.25,
) -> Dict[str, Any]:
    """
    Backtracking spherical Riemannian gradient descent on:
        E_i(z) = -<h_i, z> + 0.5 * gamma_nem * z^T C_cov z,   z in S^{d-1}.

    Returns relaxed vectors `Z` together with informative optimization diagnostics:
    `frac_rows_moved`, `steps_accepted`, `backtrack_rejections`, `mean_energy_init`,
    `mean_energy_final`, `mean_energy_drop`, `mean_grad_norm_init`, `mean_grad_norm_final`,
    and `max_unit_norm_err`.
    """
    H = np.asarray(H_field, dtype=np.float64)
    C = np.asarray(C_cov, dtype=np.float64)
    Z0 = row_l2_normalize(H)
    Z = Z0.copy()
    ZC = Z @ C
    E_init = -np.sum(H * Z, axis=1) + 0.5 * float(gamma_nem) * np.sum(Z * ZC, axis=1)
    E_cur = E_init.copy()

    def _mean_tan_grad_norm(Zv: np.ndarray, ZCv: np.ndarray) -> float:
        G = H - float(gamma_nem) * ZCv
        G_tan = G - np.sum(Zv * G, axis=1, keepdims=True) * Zv
        return float(np.mean(np.linalg.norm(G_tan, axis=1)))

    grad_norm_init = _mean_tan_grad_norm(Z, ZC)
    steps_accepted = 0
    backtrack_rejections = 0

    if steps > 0 and gamma_nem != 0.0:
        eta = np.full(Z.shape[0], float(eta_init), dtype=np.float64)
        for _ in range(int(steps)):
            G = H - float(gamma_nem) * ZC
            dots = np.sum(Z * G, axis=1, keepdims=True)
            G_tan = G - dots * Z
            gn = np.linalg.norm(G_tan, axis=1, keepdims=True)
            moving = gn[:, 0] > 1e-12
            if not np.any(moving):
                break
            D_dir = np.where(moving[:, None], G_tan / np.where(moving[:, None], gn, 1.0), 0.0)
            pending = moving.copy()
            eta_try = eta.copy()
            for _bt in range(8):
                if not np.any(pending):
                    break
                Z_cand = np.where(pending[:, None], row_l2_normalize(Z + eta_try[:, None] * D_dir), Z)
                ZC_cand = Z_cand @ C
                E_cand = -np.sum(H * Z_cand, axis=1) + 0.5 * float(gamma_nem) * np.sum(Z_cand * ZC_cand, axis=1)
                ok = pending & (E_cand <= E_cur)
                rej = pending & (~ok)
                steps_accepted += int(np.sum(ok))
                backtrack_rejections += int(np.sum(rej))
                if np.any(ok):
                    Z = np.where(ok[:, None], Z_cand, Z)
                    ZC = np.where(ok[:, None], ZC_cand, ZC)
                    E_cur = np.where(ok, E_cand, E_cur)
                    eta = np.where(ok, np.minimum(eta_try * 1.15, 1.0), eta)
                    pending = pending & (~ok)
                if np.any(pending):
                    eta_try = np.where(pending, eta_try * 0.5, eta_try)
                    pending = pending & (eta_try >= 1e-6)

    ZC_final = Z @ C
    E_final = -np.sum(H * Z, axis=1) + 0.5 * float(gamma_nem) * np.sum(Z * ZC_final, axis=1)
    grad_norm_final = _mean_tan_grad_norm(Z, ZC_final)
    row_disp = np.linalg.norm(Z - Z0, axis=1)
    return {
        "Z": Z,
        "n_rows": int(Z.shape[0]),
        "frac_rows_moved": float(np.mean(row_disp > 1e-9)),
        "mean_displacement": float(np.mean(row_disp)),
        "steps_accepted": int(steps_accepted),
        "backtrack_rejections": int(backtrack_rejections),
        "mean_energy_init": float(np.mean(E_init)),
        "mean_energy_final": float(np.mean(E_final)),
        "mean_energy_drop": float(np.mean(E_final - E_init)),
        "mean_grad_norm_init": float(grad_norm_init),
        "mean_grad_norm_final": float(grad_norm_final),
        "max_unit_norm_err": float(np.max(np.abs(np.linalg.norm(Z, axis=1) - 1.0))),
        "n_energy_increases": int(np.sum(E_final > E_init + 1e-12)),
    }


def relax_spherical_nematic_batch(
    H_field: np.ndarray,
    C_cov: np.ndarray,
    *,
    gamma_nem: float = 0.25,
    steps: int = 6,
    eta_init: float = 0.25,
) -> Tuple[np.ndarray, int, float]:
    """
    Backtracking spherical Riemannian gradient descent on:
        E_i(z) = -<h_i, z> + 0.5 * gamma_nem * z^T C_cov z,   z in S^{d-1}.

    Returns `(Z_relaxed, n_energy_increases, mean_energy_drop)`. Note that backtracking only
    accepts non-increasing steps, so `n_energy_increases == 0` is a loop-invariant sanity check;
    use `relax_spherical_nematic_batch_diagnostics` for informative optimization telemetry.
    """
    diag = relax_spherical_nematic_batch_diagnostics(
        H_field, C_cov, gamma_nem=gamma_nem, steps=steps, eta_init=eta_init
    )
    return diag["Z"], diag["n_energy_increases"], diag["mean_energy_drop"]


@dataclass(frozen=True)
class SuperNodeFoldResult:
    """Result of TRUE Wave 12 Thm 5 associative NPD super-node folding."""

    outer_state: np.ndarray            # (D,) final transported outer-clause state with R_super APPLIED
    super_states: Tuple[np.ndarray, ...]   # tuple of preserved internal folded clause states z_super
    r_supers: Tuple[np.ndarray, ...]       # tuple of composed orthogonal operators R_super in O(D)
    n_folds: int
    max_r_super_orth_err: float


def fold_sequence_with_r_super(
    token_vecs: np.ndarray,
    op_mats: np.ndarray,
    spans: Sequence[Tuple[int, int]],
    *,
    r_locked_override: Optional[Sequence[Optional[np.ndarray]]] = None,
    apply_r_super: bool = True,
    inject_super_state: bool = True,
) -> SuperNodeFoldResult:
    """
    TRUE Wave 12 Theorem 5 Associative NPD Super-Node Folding:

    Given a sequence of token vectors X_0..X_{L-1} in R^D, step operators R_0..R_{L-1} in O(D),
    and disjoint non-overlapping clause spans `(i, j)` (inclusive; overlapping or nested spans
    raise `ValueError` and should be peeled recursively by the caller):
      1. For each span `(i, j)`, computes:
         - Composed orthogonal operator R_super = R_i @ R_{i+1} @ ... @ R_j in O(D)
           (or uses calibrated locked clause operator R_locked when provided, per Wave 12 Thm 5b!).
         - Preserved internal clause state z_super = sum_{m=i}^j X_m @ (R_m @ ... @ R_j).
      2. ACTUALLY APPLIES R_super (when `apply_r_super=True`) during outer sequence transport:
             h <- (h @ R_super) + z_super    (if `inject_super_state=True`: exact flat associativity!)
             h <- (h @ R_super)              (if `inject_super_state=False`: pure modifier transport
                                              on the outer channel while isolating inner tokens in `z_super`!)
         Exact operator-chain associativity holds to machine precision (<1e-12) when
         `r_locked_override=None` and `inject_super_state=True`, AND hop-count error compression +
         non-identity modifier transport hold when `r_locked_override` supplies a clause-level
         locked operator R_locked in O(D)!
      3. Retains EVERY folded clause's internal state `z_super` in `super_states`, enabling
         joint outer-clause + inner-clause decoding (impossible under span deletion!).

    Setting `apply_r_super=False` reproduces span-deletion-only ablation cleanly.
    """
    X = np.asarray(token_vecs, dtype=np.float64)
    R = np.asarray(op_mats, dtype=np.float64)
    L, D = X.shape
    _require(R.shape == (L, D, D), f"Expected op_mats {(L, D, D)}, got {R.shape}.")

    # Validate non-overlapping spans sorted by start index
    sorted_spans = sorted((int(a), int(b)) for a, b in spans)
    for idx, (a, b) in enumerate(sorted_spans):
        _require(0 <= a <= b < L, f"Invalid span {(a, b)} for length {L}.")
        if idx > 0:
            _require(sorted_spans[idx - 1][1] < a, f"Overlapping spans {sorted_spans[idx - 1]} and {(a, b)}.")

    super_states: List[np.ndarray] = []
    r_supers: List[np.ndarray] = []
    span_lookup: Dict[int, Tuple[int, int]] = {a: (b, k) for k, (a, b) in enumerate(sorted_spans)}

    for k, (a, b) in enumerate(sorted_spans):
        R_comp = np.eye(D, dtype=np.float64)
        z_sup = np.zeros(D, dtype=np.float64)
        for m in range(a, b + 1):
            R_comp = R_comp @ R[m]
            z_sup = (z_sup + X[m]) @ R[m]
        if r_locked_override is not None and r_locked_override[k] is not None:
            R_use = np.asarray(r_locked_override[k], dtype=np.float64)
        else:
            R_use = R_comp
        super_states.append(z_sup)
        r_supers.append(R_use)

    # Outer sequence transport applying R_super (or deleting span if apply_r_super=False)
    h = np.zeros(D, dtype=np.float64)
    t = 0
    while t < L:
        if t in span_lookup:
            b, k = span_lookup[t]
            if apply_r_super:
                h = h @ r_supers[k] + (super_states[k] if inject_super_state else 0.0)
            t = b + 1
        else:
            h = (h + X[t]) @ R[t]
            t += 1

    max_err = max((max_orthogonality_error(Rm) for Rm in r_supers), default=0.0)
    return SuperNodeFoldResult(
        outer_state=h,
        super_states=tuple(super_states),
        r_supers=tuple(r_supers),
        n_folds=len(sorted_spans),
        max_r_super_orth_err=max_err,
    )

"""
Past-Future Hankel Realization, Weighted Amplitude Born-QMPS, Living CliffordCLR
Operator Plasticity, and Operator-Intertwining O(r) Symmetry Breaking.

Pure Python stdlib + NumPy ONLY (ZERO neural networks, ZERO backpropagation,
ZERO scipy, ZERO pickle, ZERO MKN-4, ZERO organ3_inf, ZERO bare asserts).

Implements the exact algebraic identities synthesized in
`docs/PAST_FUTURE_HANKEL_REALIZATION_GUIDE.md` against:
  - Foundation/Rung0_Substrate/MotherPrimitive.lean
  - Foundation/Rung0_Substrate/CoherenceCapitalPlatonicLohe.lean

Key structures:
  1. Weighted Amplitude Hankel H_amp(u, v) = sqrt(p(u) P(v | u)) with exact
     reduced densities rho_past = H_amp H_amp^T, rho_fut = H_amp^T H_amp,
     and exact Renyi-2 entanglement identity:
         S_2(rho_past) = S_2(rho_fut) = log PR(H_amp) <= log rank(H_amp).
  2. Jordan-Wielandt bipartite embedding J(H) = [[0, H], [H^T, 0]] recovering
     balanced realization factors (P, F) = (U Sigma^{1/2}, V Sigma^{1/2})
     at trace-relaxed p = 1/2 Coherence Capital up to R in O(r).
  3. Exact Reset/Forgetting contraction (rank-1 Kraus channel vs. SO(r)/O(r)
     isometry obstruction) and explicit Stinespring unitary/orthogonal
     Mother-Primitive dilation U_{sys+env} in O(m r).
  4. Four comparable discrete-sequence models:
       - StaticPairwiseWPMISVD   (dK/dt = 0, immediate-bigram shifted-PPMI SVD)
       - StaticBalancedHankelWFA (dK/dt = 0, classical truncated Hankel WFA)
       - StaticBornQMPSHankel    (dK/dt = 0, weighted amplitude CPTP Born-QMPS)
       - LivingCliffordCLRHankel (dK/dt != 0, O(r)-covariant CliffordCLR
                                  surprise-gated online Kraus plasticity)
  5. Operator-Intertwining O(r) recovery (A_a R = R B_a via Sylvester/Kronecker
     kernel with ZERO word labels, recovering det(R) = +-1 up to +-I) and the
     Two-Path Update Commutation test (update->rotate vs. rotate->update).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _normalize_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    nrm = float(np.linalg.norm(arr))
    if nrm <= eps:
        out = np.zeros_like(arr, dtype=np.float64)
        if out.size > 0:
            out[0] = 1.0
        return out
    return arr / nrm


def _polar_orthogonal(M: np.ndarray) -> np.ndarray:
    """Closest orthogonal matrix in O(r) (allows det = +1 or -1) via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64), full_matrices=False)
    return U @ Vt


def _inv_sqrt_spd(G: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Exact symmetric inverse square root G^{-1/2} for symmetric PSD G."""
    Gs = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(Gs)
    evals_clamped = np.maximum(evals, floor)
    return (evecs * (1.0 / np.sqrt(evals_clamped))) @ evecs.T


def _cptp_right_normalize(
    kraus_raw: np.ndarray,
    reg_eps: float = 1e-12,
) -> Tuple[np.ndarray, float]:
    """
    Right-polar CPTP normalization of Kraus tensor K of shape (V, r, r):
        G = sum_a K_a^T K_a + reg_eps * I,
        K_a <- K_a @ G^{-1/2}.
    Preserves exact O(r)-covariance: if K_a -> R^T K_a R, then G -> R^T G R
    and K_a_norm -> R^T K_a_norm R.
    Returns (kraus_norm, cptp_completeness_err).
    """
    V, r, r2 = kraus_raw.shape
    _require(r == r2 and r > 0, "Kraus operators must be non-empty square matrices")
    G = np.einsum("aij,aik->jk", kraus_raw, kraus_raw)
    G = 0.5 * (G + G.T)
    if reg_eps > 0.0:
        G = G + reg_eps * np.eye(r, dtype=np.float64)
    G_inv_sqrt = _inv_sqrt_spd(G, floor=max(reg_eps, 1e-14))
    kraus_norm = np.einsum("aij,jk->aik", kraus_raw, G_inv_sqrt)
    G_check = np.einsum("aij,aik->jk", kraus_norm, kraus_norm)
    err = float(np.linalg.norm(G_check - np.eye(r, dtype=np.float64), ord="fro"))
    return kraus_norm, err


def sample_haar_orthogonal(r: int, rng: np.random.Generator, det: Optional[int] = None) -> np.ndarray:
    """Deterministic Haar-distributed orthogonal matrix in O(r), optional forced det in {+1, -1}."""
    _require(r >= 1, "Dimension r must be >= 1")
    Z = rng.standard_normal((r, r))
    Q, R = np.linalg.qr(Z)
    d = np.sign(np.diag(R))
    d[d == 0.0] = 1.0
    Q = Q * d[None, :]
    if det is not None:
        _require(det in (-1, 1), "Forced determinant must be +1 or -1")
        cur_det = float(np.linalg.det(Q))
        if (det > 0 and cur_det < 0.0) or (det < 0 and cur_det > 0.0):
            Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float64)


# --------------------------------------------------------------------------- #
# 1. Weighted Amplitude Hankel, Jordan-Wielandt & Renyi-2 Entanglement
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AmplitudeHankelResult:
    """Exact bipartite past-future weighted amplitude Hankel and entanglement state."""

    H_amp: np.ndarray
    Psi_cond: np.ndarray
    rho_past: np.ndarray
    rho_fut: np.ndarray
    singular_values: np.ndarray
    rank: int
    tr_rho_past: float
    tr_rho_fut: float
    purity_past: float
    purity_fut: float
    pr: float
    s2_past: float
    s2_fut: float
    log_pr: float
    log_rank: float
    max_row_norm_err: float
    max_identity_residual: float


def weighted_amplitude_hankel(
    p_past: np.ndarray,
    P_fut_given_past: np.ndarray,
    rank_tol: float = 1e-12,
) -> AmplitudeHankelResult:
    """
    Construct weighted amplitude Hankel H_amp(u, v) = sqrt(p(u) P(v | u)) and verify
    exact bipartite reduced-density Renyi-2 entanglement identities:
        Tr(rho_past) = Tr(rho_fut) = 1
        S_2(rho_past) = S_2(rho_fut) = -log Tr(rho^2) = log PR(H_amp) <= log rank(H_amp).
    """
    p = np.asarray(p_past, dtype=np.float64).reshape(-1)
    P = np.asarray(P_fut_given_past, dtype=np.float64)
    _require(P.ndim == 2 and P.shape[0] == p.shape[0] and P.shape[0] > 0 and P.shape[1] > 0,
             "Invalid shapes for p_past and P_fut_given_past")
    _require(bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(P))), "Non-finite probability input")
    _require(float(np.min(p)) >= -1e-15, "Negative history prior probability")
    _require(float(np.min(P)) >= -1e-15, "Negative conditional future probability")
    p = np.maximum(p, 0.0)
    P = np.maximum(P, 0.0)
    p_sum = float(np.sum(p))
    _require(abs(p_sum - 1.0) <= 1e-10, f"History prior p_past must sum to 1 (got {p_sum})")
    p = p / p_sum
    row_sums = np.sum(P, axis=1)
    active = p > 0.0
    _require(bool(np.all(np.abs(row_sums[active] - 1.0) <= 1e-10)),
             "Active conditional future rows must sum to 1")
    P_norm = P.copy()
    P_norm[active] = P_norm[active] / row_sums[active, None]

    Psi_cond = np.sqrt(P_norm)
    row_norms = np.linalg.norm(Psi_cond[active], axis=1)
    max_row_norm_err = float(np.max(np.abs(row_norms - 1.0))) if np.any(active) else 0.0

    H_amp = np.sqrt(p[:, None]) * Psi_cond
    rho_past = H_amp @ H_amp.T
    rho_fut = H_amp.T @ H_amp

    svals = np.linalg.svd(H_amp, compute_uv=False)
    rank = int(np.sum(svals > rank_tol))
    _require(rank >= 1, "Weighted amplitude Hankel must have rank >= 1")

    tr_past = float(np.trace(rho_past))
    tr_fut = float(np.trace(rho_fut))
    purity_past = float(np.trace(rho_past @ rho_past))
    purity_fut = float(np.trace(rho_fut @ rho_fut))
    s2_sq = float(np.sum(svals ** 2))
    s4_sum = float(np.sum(svals ** 4))
    pr = float((s2_sq * s2_sq) / max(s4_sum, 1e-30))
    s2_past = float(-math.log(max(purity_past, 1e-30)))
    s2_fut = float(-math.log(max(purity_fut, 1e-30)))
    log_pr = float(math.log(max(pr, 1e-30)))
    log_rank = float(math.log(float(rank)))

    # Clamp numerical noise near 0 only for display; measure exact raw residual first
    bound_violation = max(0.0, log_pr - log_rank)
    max_residual = max(
        abs(tr_past - 1.0),
        abs(tr_fut - 1.0),
        abs(purity_past - purity_fut),
        abs(purity_past - 1.0 / pr),
        abs(s2_past - s2_fut),
        abs(s2_past - log_pr),
        max_row_norm_err,
        bound_violation,
    )
    return AmplitudeHankelResult(
        H_amp=H_amp,
        Psi_cond=Psi_cond,
        rho_past=rho_past,
        rho_fut=rho_fut,
        singular_values=svals,
        rank=rank,
        tr_rho_past=tr_past,
        tr_rho_fut=tr_fut,
        purity_past=purity_past,
        purity_fut=purity_fut,
        pr=pr,
        s2_past=s2_past,
        s2_fut=s2_fut,
        log_pr=log_pr,
        log_rank=log_rank,
        max_row_norm_err=max_row_norm_err,
        max_identity_residual=float(max_residual),
    )


@dataclass(frozen=True)
class JordanWielandtCheckResult:
    """Verification of Identities 1 & 2 (Mother Primitive -> JW Coherence Capital p=1/2)."""

    rank: int
    jw_pos_gram_residual: float
    energy_identity_residual: float
    capital_cauchy_schwarz_gap: float
    pr_balanced: float
    max_residual: float


def verify_jordan_wielandt_coherence_capital(
    H: np.ndarray,
    rank_tol: float = 1e-12,
) -> JordanWielandtCheckResult:
    """
    Verify directly on Hankel matrix H:
      1. J(H) = [[0, H], [H^T, 0]] has positive spectral part 2 J(H)_+ = W W^T
         with balanced factor W = [U Sigma^{1/2}; V Sigma^{1/2}].
      2. Mother Primitive bipartite alignment equals 2 Tr(P^T H F) = Tr(W^T J(H) W).
      3. Trace-relaxed p=1/2 Coherence Capital C_{1/2}(G) = Tr(G) <J(H), G> / ||G||_F
         attains its exact Cauchy-Schwarz global maximum Tr(G) ||J(H)_+||_F at G = W W^T.
    """
    H64 = np.asarray(H, dtype=np.float64)
    _require(H64.ndim == 2 and H64.shape[0] > 0 and H64.shape[1] > 0, "H must be a non-empty 2D matrix")
    m, n = H64.shape
    U, s, Vt = np.linalg.svd(H64, full_matrices=False)
    keep = s > rank_tol
    r = int(np.sum(keep))
    _require(r >= 1, "H must have positive rank")
    Ur = U[:, keep]
    sr = s[keep]
    Vr = Vt[keep, :].T

    sqrt_s = np.sqrt(sr)
    P_bal = Ur * sqrt_s[None, :]
    F_bal = Vr * sqrt_s[None, :]
    W = np.vstack([P_bal, F_bal])
    G_bal = W @ W.T

    J = np.zeros((m + n, m + n), dtype=np.float64)
    J[:m, m:] = H64
    J[m:, :m] = H64.T
    evals, evecs = np.linalg.eigh(J)
    evals_pos = np.maximum(evals, 0.0)
    J_pos = (evecs * evals_pos[None, :]) @ evecs.T
    two_J_pos = 2.0 * J_pos

    jw_res = float(np.linalg.norm(G_bal - two_J_pos, ord="fro"))

    i_phi_jw = float(np.sum(J * G_bal))
    i_phi_bip = float(2.0 * np.sum((P_bal.T @ H64) * F_bal.T))
    energy_res = abs(i_phi_jw - i_phi_bip)

    tr_G = float(np.trace(G_bal))
    frob_G = float(np.linalg.norm(G_bal, ord="fro"))
    frob_J_pos = float(np.linalg.norm(J_pos, ord="fro"))
    c_half_val = tr_G * i_phi_jw / max(frob_G, 1e-30)
    c_half_bound = tr_G * frob_J_pos
    cs_gap = abs(c_half_val - c_half_bound) / max(c_half_bound, 1.0)
    pr_bal = (tr_G * tr_G) / max(frob_G * frob_G, 1e-30)

    return JordanWielandtCheckResult(
        rank=r,
        jw_pos_gram_residual=jw_res,
        energy_identity_residual=energy_res,
        capital_cauchy_schwarz_gap=float(cs_gap),
        pr_balanced=float(pr_bal),
        max_residual=float(max(jw_res, energy_res, cs_gap)),
    )


# --------------------------------------------------------------------------- #
# 2. Constructive 3-Bit Parity Separation & Reset/Forgetting + Stinespring Gate
# --------------------------------------------------------------------------- #


def evaluate_3bit_parity_separation() -> Dict[str, Any]:
    """
    Identity 5 exact sanity gate:
      C_unif = all 8 binary triples in {0,1}^3 (uniform 1/8)
      C_par  = 4 even-parity triples {000, 011, 101, 110} (uniform 1/4)
    Verifies:
      - Every ordered pairwise position marginal (1,2), (2,3), (1,3) AND pooled
        pairwise shifted-PPMI is identically equal across C_unif and C_par (<= 1e-15),
        yielding 50.0% predictive accuracy and 0.0 separation.
      - (2-bit past) x (1-bit future) weighted amplitude Hankel gives:
          C_unif: rank 1, PR = 1.0, S_2 = 0.0, acc = 50.0%
          C_par : rank 2, PR = 2.0, S_2 = log(2), acc = 100.0%, 0 negative scores.
    """
    unif_docs = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
    par_docs = [d for d in unif_docs if ((d[0] ^ d[1] ^ d[2]) == 0)]

    def _pair_marginals(docs: Sequence[Tuple[int, int, int]]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        w = 1.0 / float(len(docs))
        for i, j in ((0, 1), (1, 2), (0, 2)):
            M = np.zeros((2, 2), dtype=np.float64)
            for d in docs:
                M[d[i], d[j]] += w
            out[f"pos_{i+1}_{j+1}"] = M
        # Pooled adjacent bigrams
        M_adj = 0.5 * (out["pos_1_2"] + out["pos_2_3"])
        out["pooled_adjacent"] = M_adj
        return out

    m_unif = _pair_marginals(unif_docs)
    m_par = _pair_marginals(par_docs)
    max_marginal_diff = max(
        float(np.max(np.abs(m_unif[k] - m_par[k]))) for k in m_unif
    )

    # Shifted PMI matrices on pooled adjacent bigrams
    def _pmi_mat(M: np.ndarray) -> np.ndarray:
        p_row = np.sum(M, axis=1, keepdims=True)
        p_col = np.sum(M, axis=0, keepdims=True)
        return np.log(np.maximum(M, 1e-30) / np.maximum(p_row * p_col, 1e-30))

    pmi_unif = _pmi_mat(m_unif["pooled_adjacent"])
    pmi_par = _pmi_mat(m_par["pooled_adjacent"])
    max_pmi_diff = float(np.max(np.abs(pmi_unif - pmi_par)))

    # Pairwise predictor for bit 3 from bit 2 alone (exact conditional P(b3 | b2))
    def _pairwise_bit3_acc(docs: Sequence[Tuple[int, int, int]], M23: np.ndarray) -> float:
        correct = 0.0
        for d in docs:
            row = M23[d[1]]
            # Exact tie -> 0.5 expected accuracy (deterministic tie-break also gives 0.5 on both)
            if abs(row[0] - row[1]) <= 1e-15:
                correct += 0.5
            else:
                pred = int(np.argmax(row))
                correct += 1.0 if pred == d[2] else 0.0
        return correct / float(len(docs))

    pairwise_acc_unif = _pairwise_bit3_acc(unif_docs, m_unif["pos_2_3"])
    pairwise_acc_par = _pairwise_bit3_acc(par_docs, m_par["pos_2_3"])

    # (2-bit past) x (1-bit future) weighted amplitude Hankel
    pasts = [(0, 0), (0, 1), (1, 0), (1, 1)]
    past_to_i = {u: i for i, u in enumerate(pasts)}

    def _build_hankel(docs: Sequence[Tuple[int, int, int]]) -> Tuple[AmplitudeHankelResult, float, int]:
        counts = np.zeros((4, 2), dtype=np.float64)
        for d in docs:
            counts[past_to_i[(d[0], d[1])], d[2]] += 1.0
        p_u = np.sum(counts, axis=1) / float(len(docs))
        P_v_u = counts / np.sum(counts, axis=1, keepdims=True)
        res = weighted_amplitude_hankel(p_u, P_v_u)
        # Born-QMPS POVM readout from exact future Schmidt basis V_r: E_b = V_r[b]^T V_r[b]
        _, _, Vt = np.linalg.svd(res.H_amp, full_matrices=False)
        Vr = Vt[: res.rank, :].T  # (2, r)
        neg_scores = 0
        correct = 0.0
        for d in docs:
            u_idx = past_to_i[(d[0], d[1])]
            phi = Vr.T @ res.Psi_cond[u_idx]
            phi = _normalize_vec(phi)
            probs = np.array([float((Vr[b] @ phi) ** 2) for b in (0, 1)], dtype=np.float64)
            if float(np.min(probs)) < -1e-15:
                neg_scores += 1
            if abs(probs[0] - probs[1]) <= 1e-12:
                correct += 0.5
            else:
                correct += 1.0 if int(np.argmax(probs)) == d[2] else 0.0
        return res, correct / float(len(docs)), neg_scores

    h_unif, acc_unif, neg_unif = _build_hankel(unif_docs)
    h_par, acc_par, neg_par = _build_hankel(par_docs)
    jw_par = verify_jordan_wielandt_coherence_capital(h_par.H_amp)

    s2_unif_err = abs(h_unif.s2_past - 0.0)
    s2_par_err = abs(h_par.s2_past - math.log(2.0))
    passed = (
        max_marginal_diff <= 1e-13
        and max_pmi_diff <= 1e-13
        and abs(pairwise_acc_unif - 0.5) <= 1e-13
        and abs(pairwise_acc_par - 0.5) <= 1e-13
        and h_unif.rank == 1
        and h_par.rank == 2
        and s2_unif_err <= 1e-13
        and s2_par_err <= 1e-13
        and h_unif.max_identity_residual <= 1e-13
        and h_par.max_identity_residual <= 1e-13
        and jw_par.max_residual <= 1e-12
        and abs(acc_unif - 0.5) <= 1e-13
        and abs(acc_par - 1.0) <= 1e-13
        and neg_unif == 0
        and neg_par == 0
    )
    return {
        "passed": bool(passed),
        "max_pairwise_marginal_diff": float(max_marginal_diff),
        "max_pairwise_pmi_diff": float(max_pmi_diff),
        "pairwise_acc_unif": float(pairwise_acc_unif),
        "pairwise_acc_par": float(pairwise_acc_par),
        "hankel_unif_rank": int(h_unif.rank),
        "hankel_par_rank": int(h_par.rank),
        "hankel_unif_s2": float(h_unif.s2_past),
        "hankel_par_s2": float(h_par.s2_past),
        "hankel_par_s2_minus_log2": float(s2_par_err),
        "hankel_unif_pr": float(h_unif.pr),
        "hankel_par_pr": float(h_par.pr),
        "hankel_unif_identity_residual": float(h_unif.max_identity_residual),
        "hankel_par_identity_residual": float(h_par.max_identity_residual),
        "jw_coherence_capital_residual": float(jw_par.max_residual),
        "hankel_acc_unif": float(acc_unif),
        "hankel_acc_par": float(acc_par),
        "negative_scores_unif": int(neg_unif),
        "negative_scores_par": int(neg_par),
    }


def build_stinespring_dilation(kraus_ops: np.ndarray) -> np.ndarray:
    """
    Construct explicit closed unitary/orthogonal Mother-Primitive dilation
    U_{sys+env} in O((m*r) x (m*r)) from a CPTP Kraus channel {K_a}_{a=0}^{m-1}
    satisfying sum_a K_a^T K_a = I_r.
    The first r columns of U_{sys+env} equal the vertical stack [K_0; K_1; ...; K_{m-1}],
    completed to an exact orthogonal matrix via QR/SVD complement.
    """
    m, r, r2 = kraus_ops.shape
    _require(r == r2 and m >= 1 and r >= 1, "Invalid Kraus tensor shape")
    V = kraus_ops.reshape(m * r, r)
    iso_err = float(np.linalg.norm(V.T @ V - np.eye(r, dtype=np.float64), ord="fro"))
    _require(iso_err <= 1e-8, f"Kraus operators are not CPTP isometric (err={iso_err:.3e})")
    # Complete V to full orthogonal matrix U in O(m*r) using full SVD of V
    U_full, _, Vt_small = np.linalg.svd(V, full_matrices=True)
    # First r columns of U_full @ diag(Vt_small, I) reproduce V identically
    U_dil = U_full.copy()
    U_dil[:, :r] = U_full[:, :r] @ Vt_small
    return U_dil


def evaluate_reset_forgetting_gate(seed: int = 20261221) -> Dict[str, Any]:
    """
    Identity 3 exact Reset/Forgetting & Stinespring Dilation gate:
      - 4-state stochastic automaton with 3 symbols:
          sym 0 (cycle + emit), sym 1 (swap + emit), sym 2 (RESET -> state 0).
      - Distinct states {0, 1, 2, 3} have orthogonal/distinct future distributions.
      - Verifies:
          1. Irreversible Born-QMPS Kraus operator K_reset has rank 1 and merges
             all 4 distinct state vectors onto the exact same normalized reset
             state (max_post_reset_pairwise_dist <= 1e-13).
          2. Pure O(r) orthogonal rotation (including optimal Procrustes Q_orth
             fitted to reset transitions) strictly preserves all pairwise
             distances (min_orth_post_reset_dist == min_pre_reset_dist > 1.0),
             proving SO(r)/O(r) cannot merge distinct histories.
          3. Explicit Stinespring dilation U_{sys+env} in O(m r) satisfies
             U^T U = I and Tr_env(U (rho x |0><0|) U^T) = sum_a K_a rho K_a^T
             to <= 1e-13 on random density matrices.
    """
    # Exact 4-state automaton transition probabilities T[s, a, s_next]
    # Symbol 2 is the exact RESET symbol sending EVERY state s to state 0 with prob 0.25!
    # Symbols 0 and 1 have distinct state-dependent emission probabilities so all 4 states
    # have linearly independent, distinguishable 1-step & 2-step future distributions.
    n_states = 4
    n_syms = 3
    # Transition probs P(a, s' | s):
    #   s=0: a=0 -> s'=1 (p=0.55), a=1 -> s'=2 (p=0.20), a=2(RESET) -> s'=0 (p=0.25)
    #   s=1: a=0 -> s'=2 (p=0.20), a=1 -> s'=3 (p=0.55), a=2(RESET) -> s'=0 (p=0.25)
    #   s=2: a=0 -> s'=3 (p=0.45), a=1 -> s'=0 (p=0.30), a=2(RESET) -> s'=0 (p=0.25)
    #   s=3: a=0 -> s'=0 (p=0.15), a=1 -> s'=1 (p=0.60), a=2(RESET) -> s'=0 (p=0.25)
    next_state = np.array(
        [
            [1, 2, 0],
            [2, 3, 0],
            [3, 0, 0],
            [0, 1, 0],
        ],
        dtype=np.int64,
    )
    emit_prob = np.array(
        [
            [0.55, 0.20, 0.25],
            [0.20, 0.55, 0.25],
            [0.45, 0.30, 0.25],
            [0.15, 0.60, 0.25],
        ],
        dtype=np.float64,
    )

    # Exact 4-state automaton with two coherent shift/branch operators (sym 0, sym 1)
    # and an irreversible Landauer/Kraus RESET channel (sym 2, prob = 0.25) that maps
    # EVERY state s -> state 0:
    #   - Pure-state Hankel reset operator A_reset = sqrt(0.25) |0><1_all| has exact rank 1
    #     and maps every basis state |s> to the identical normalized reset state |0>.
    #   - Exact CPTP quantum Kraus channel decomposes the irreversible erasure into
    #     rank-1 Kraus operators K_{reset, s} = sqrt(0.25) |0><s| (s=0..3) so that:
    #         sum_mu K_mu^T K_mu = (1 - 0.25) I_4 + 0.25 sum_s |s><s| = I_4  (EXACT CPTP!)
    #     and for ANY density matrix rho, sum_s K_{reset, s} rho K_{reset, s}^T = 0.25 |0><0|!
    rng = np.random.default_rng(seed)
    R_star = sample_haar_orthogonal(n_states, rng, det=-1)
    K_shift = np.zeros((2, n_states, n_states), dtype=np.float64)
    for s in range(n_states):
        for a in range(2):
            sp = int(next_state[s, a])
            K_shift[a, sp, s] = math.sqrt(float(emit_prob[s, a]))

    # Rank-1 Hankel linear reset operator (for pure-state collapse check)
    A_reset_canon = np.zeros((n_states, n_states), dtype=np.float64)
    for s in range(n_states):
        A_reset_canon[0, s] = math.sqrt(float(emit_prob[s, 2]))

    # Full CPTP Kraus bank: 2 shift operators + 4 rank-1 reset Kraus operators (m = 6)
    K_reset_kraus = np.zeros((n_states, n_states, n_states), dtype=np.float64)
    for s in range(n_states):
        K_reset_kraus[s, 0, s] = math.sqrt(float(emit_prob[s, 2]))
    K_canon_all = np.concatenate([K_shift, K_reset_kraus], axis=0)  # (6, 4, 4)

    # Rotate into generic O(4) frame (det = -1)
    A_reset = R_star.T @ A_reset_canon @ R_star
    K_ops = np.einsum("ij,ajk,kl->ail", R_star.T, K_canon_all, R_star)
    G_sum = np.einsum("aij,aik->jk", K_ops, K_ops)
    cptp_err = float(np.linalg.norm(G_sum - np.eye(n_states), ord="fro"))

    # Orthonormal distinct state vectors phi_s = R_star^T e_s
    states = R_star.T  # columns are state vectors; states[:, s] is phi_s
    pre_dists = []
    post_reset_states = []
    for s in range(n_states):
        post = A_reset @ states[:, s]
        post_reset_states.append(_normalize_vec(post))
        for s2 in range(s + 1, n_states):
            pre_dists.append(float(np.linalg.norm(states[:, s] - states[:, s2])))
    post_dists = [
        float(np.linalg.norm(post_reset_states[i] - post_reset_states[j]))
        for i in range(n_states)
        for j in range(i + 1, n_states)
    ]
    max_post_reset_dist = max(post_dists)
    min_pre_dist = min(pre_dists)
    sv_reset = np.linalg.svd(A_reset, compute_uv=False)
    rank_reset = int(np.sum(sv_reset > 1e-12))

    # Best possible orthogonal Procrustes map Q in O(4) trying to map all 4 states to phi_0
    target_mat = np.repeat(states[:, 0:1], n_states, axis=1)  # (4, 4)
    Q_orth = _polar_orthogonal(target_mat @ states.T)
    orth_post = Q_orth @ states
    orth_dists = [
        float(np.linalg.norm(orth_post[:, i] - orth_post[:, j]))
        for i in range(n_states)
        for j in range(i + 1, n_states)
    ]
    min_orth_dist = min(orth_dists)
    max_orth_isometry_err = max(abs(orth_dists[k] - pre_dists[k]) for k in range(len(pre_dists)))

    # Explicit Stinespring dilation U_{sys+env} in O(24) (6 Kraus branches x 4 dims)
    m_kraus = int(K_ops.shape[0])
    U_dil = build_stinespring_dilation(K_ops)
    u_orth_err = float(np.linalg.norm(U_dil.T @ U_dil - np.eye(m_kraus * n_states), ord="fro"))

    # Verify Tr_env(U (rho x |0><0|) U^T) == sum_mu K_mu rho K_mu^T on 5 random density matrices
    # AND verify the reset Kraus sub-channel merges every rho onto |phi_0><phi_0|!
    phi0_proj = np.outer(states[:, 0], states[:, 0])
    max_stinespring_err = 0.0
    max_density_reset_err = 0.0
    for _ in range(5):
        A_rand = rng.standard_normal((n_states, n_states))
        rho = A_rand @ A_rand.T
        rho /= float(np.trace(rho))
        rho_kraus = sum(K_ops[mu] @ rho @ K_ops[mu].T for mu in range(m_kraus))
        rho_reset_only = sum(K_ops[2 + s] @ rho @ K_ops[2 + s].T for s in range(n_states))
        max_density_reset_err = max(
            max_density_reset_err,
            float(np.linalg.norm(rho_reset_only - 0.25 * phi0_proj, ord="fro")),
        )
        rho_full = np.zeros((m_kraus * n_states, m_kraus * n_states), dtype=np.float64)
        rho_full[:n_states, :n_states] = rho
        evolved = U_dil @ rho_full @ U_dil.T
        rho_ptrace = np.zeros((n_states, n_states), dtype=np.float64)
        for mu in range(m_kraus):
            sl = slice(mu * n_states, (mu + 1) * n_states)
            rho_ptrace += evolved[sl, sl]
        max_stinespring_err = max(max_stinespring_err, float(np.linalg.norm(rho_kraus - rho_ptrace, ord="fro")))

    passed = (
        cptp_err <= 1e-13
        and rank_reset == 1
        and max_post_reset_dist <= 1e-13
        and max_density_reset_err <= 1e-13
        and min_orth_dist >= 1.0
        and max_orth_isometry_err <= 1e-13
        and u_orth_err <= 1e-13
        and max_stinespring_err <= 1e-13
    )
    return {
        "passed": bool(passed),
        "cptp_completeness_err": float(cptp_err),
        "reset_operator_rank": int(rank_reset),
        "min_pre_reset_pairwise_dist": float(min_pre_dist),
        "max_post_reset_pairwise_dist": float(max_post_reset_dist),
        "max_density_reset_collapse_err": float(max_density_reset_err),
        "min_orthogonal_post_reset_dist": float(min_orth_dist),
        "orthogonal_isometry_preservation_err": float(max_orth_isometry_err),
        "stinespring_dilation_dim": int(U_dil.shape[0]),
        "stinespring_unitarity_err": float(u_orth_err),
        "stinespring_partial_trace_err": float(max_stinespring_err),
    }


# --------------------------------------------------------------------------- #
# 3. Sequence Realization Baselines (Static dK/dt=0) & Living CliffordCLR
# --------------------------------------------------------------------------- #


def _extract_history_future_tables(
    tokens: np.ndarray,
    vocab_size: int,
    max_past_hist: int = 128,
    max_fut_cols: int = 128,
    past_len: int = 2,
    fut_len: int = 2,
) -> Dict[str, Any]:
    """
    Build empirical past-history x future-continuation joint counts H(u, v) and
    symbol-shifted blocks H^{(a)}(u, v) = count(u, a, v) strictly from a single
    token stream (no future test leakage).
    Includes the empty history () and all active 1..past_len histories, and all
    1-step futures (b,) plus top 2-step futures (b, b2) so every symbol b has
    explicit support in V.
    """
    tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
    n = int(tok.shape[0])
    _require(n >= past_len + fut_len + 2, "Token stream too short for Hankel extraction")

    # 1. Select canonical past history basis U (empty + top 1..past_len histories)
    past_counts: Dict[Tuple[int, ...], int] = {(): n}
    for L in range(1, past_len + 1):
        for t in range(L, n - fut_len):
            u = tuple(int(x) for x in tok[t - L : t])
            past_counts[u] = past_counts.get(u, 0) + 1

    # Keep empty history first + top unigrams + top multi-token histories
    sorted_pasts = sorted(
        (kv for kv in past_counts.items() if kv[0] != ()),
        key=lambda kv: (-kv[1], len(kv[0]), kv[0]),
    )
    past_list: List[Tuple[int, ...]] = [()]
    for u, _ in sorted_pasts:
        if len(past_list) >= max_past_hist:
            break
        past_list.append(u)
    past_to_idx = {u: i for i, u in enumerate(past_list)}

    # 2. Select future basis V:
    #    - For Born-QMPS & exact next-symbol POVM: partition futures cleanly by
    #      exact length-fut_len continuations (or length-1 when fut_len == 1).
    fut_counts: Dict[Tuple[int, ...], int] = {}
    for t in range(past_len, n - fut_len + 1):
        v = tuple(int(x) for x in tok[t : t + fut_len])
        fut_counts[v] = fut_counts.get(v, 0) + 1

    # Ensure every single-token 1-step future also tracked for classical WFA readout
    sorted_futs = sorted(fut_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    fut_list: List[Tuple[int, ...]] = [v for v, _ in sorted_futs[:max_fut_cols]]
    # Add fallback coarse 1-step buckets for any symbol missing from top fut_list
    fut_to_idx = {v: j for j, v in enumerate(fut_list)}
    fallback_col: Dict[int, int] = {}
    for b in range(vocab_size):
        has_b = any(v[0] == b for v in fut_list)
        if not has_b:
            key = (b, -1)
            fut_to_idx[key] = len(fut_list)
            fut_list.append(key)
            fallback_col[b] = fut_to_idx[key]

    n_u = len(past_list)
    n_v = len(fut_list)

    # 1. Disjoint canonical history counts (for weighted amplitude Born-QMPS prior p(u))
    # 2. Prefix-closed Hankel counts H_wfa(u, v) & H_wfa^{(a)}(u, v) = P(u a v) for textbook WFA
    H_counts = np.zeros((n_u, n_v), dtype=np.float64)
    H_wfa_counts = np.zeros((n_u, n_v), dtype=np.float64)
    H_shift_counts = np.zeros((vocab_size, n_u, n_v), dtype=np.float64)
    H_next1_counts = np.zeros((n_u, vocab_size), dtype=np.float64)
    trans_counts = np.zeros((vocab_size, n_u, n_u), dtype=np.float64)

    def _canonical_past(seq: Tuple[int, ...]) -> int:
        for L in range(min(len(seq), past_len), 0, -1):
            sub = seq[-L:]
            idx = past_to_idx.get(sub)
            if idx is not None:
                return idx
        return 0

    # Precompute fallback map for every symbol b0
    sym_default_col = np.zeros(vocab_size, dtype=np.int64)
    for b in range(vocab_size):
        if b in fallback_col:
            sym_default_col[b] = fallback_col[b]
        else:
            found = 0
            for jj, v in enumerate(fut_list):
                if v[0] == b:
                    found = jj
                    break
            sym_default_col[b] = found

    for t in range(past_len, n - fut_len - 1):
        v_now = tuple(int(x) for x in tok[t : t + fut_len])
        j_now = fut_to_idx.get(v_now, int(sym_default_col[v_now[0]]))
        a_sym = int(tok[t])
        v_after = tuple(int(x) for x in tok[t + 1 : t + 1 + fut_len])
        j_after = fut_to_idx.get(v_after, int(sym_default_col[v_after[0]]))

        past_win = tuple(int(x) for x in tok[t - past_len : t])
        next_win = tuple(int(x) for x in tok[t + 1 - past_len : t + 1])
        u_canon = _canonical_past(past_win)
        u_next_canon = _canonical_past(next_win)

        # Disjoint canonical partition for Born-QMPS prior p(u) and transition counts
        H_counts[u_canon, j_now] += 1.0
        H_next1_counts[u_canon, a_sym] += 1.0
        trans_counts[a_sym, u_canon, u_next_canon] += 1.0
        if u_canon != 0:
            H_counts[0, j_now] += 1.0
            H_next1_counts[0, a_sym] += 1.0
            trans_counts[a_sym, 0, _canonical_past((a_sym,))] += 1.0

        # Exact prefix-closed Hankel H_wfa(u, v) = count(u v) and H^{(a)}(u, v) = count(u a v)
        H_wfa_counts[0, j_now] += 1.0
        H_shift_counts[a_sym, 0, j_after] += 1.0
        for L in range(1, past_len + 1):
            u_sub = past_win[-L:]
            idx_sub = past_to_idx.get(u_sub)
            if idx_sub is not None:
                H_wfa_counts[idx_sub, j_now] += 1.0
                H_shift_counts[a_sym, idx_sub, j_after] += 1.0

    # Unigram distribution over training tokens
    uni = np.bincount(tok, minlength=vocab_size).astype(np.float64)
    uni = (uni + 1e-6) / float(np.sum(uni) + 1e-6 * vocab_size)

    return {
        "past_list": past_list,
        "fut_list": fut_list,
        "H_counts": H_counts,
        "H_wfa_counts": H_wfa_counts,
        "H_shift_counts": H_shift_counts,
        "H_next1_counts": H_next1_counts,
        "trans_counts": trans_counts,
        "unigram": uni,
    }


class StaticPairwiseWPMISVD:
    """
    Static pairwise co-occurrence / shifted-PPMI SVD baseline (dK/dt = 0).
    Uses ONLY immediate bigram co-occurrence (w_t, w_{t+1}); mathematically blind
    to multi-step non-Markovian history.
    """

    def __init__(self, vocab_size: int, rank: int, shift_k: float = 1.0, smooth: float = 0.5) -> None:
        self.vocab_size = int(vocab_size)
        self.rank = int(min(rank, vocab_size))
        self.shift_k = float(shift_k)
        self.smooth = float(smooth)
        self.E_in: Optional[np.ndarray] = None
        self.E_out: Optional[np.ndarray] = None
        self.log_uni: Optional[np.ndarray] = None
        self.unigram: Optional[np.ndarray] = None

    def fit(self, tokens: np.ndarray) -> "StaticPairwiseWPMISVD":
        tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
        V = self.vocab_size
        bi = np.full((V, V), self.smooth, dtype=np.float64)
        np.add.at(bi, (tok[:-1], tok[1:]), 1.0)
        tot = float(np.sum(bi))
        P_xy = bi / tot
        P_x = np.sum(P_xy, axis=1, keepdims=True)
        P_y = np.sum(P_xy, axis=0, keepdims=True)
        pmi = np.log(np.maximum(P_xy, 1e-30) / np.maximum(P_x * P_y, 1e-30)) - math.log(max(self.shift_k, 1e-12))
        ppmi = np.maximum(pmi, 0.0)
        U, s, Vt = np.linalg.svd(ppmi, full_matrices=False)
        r = min(self.rank, int(s.shape[0]))
        sr = np.sqrt(np.maximum(s[:r], 0.0))
        self.E_in = U[:, :r] * sr[None, :]
        self.E_out = Vt[:r, :].T * sr[None, :]
        uni = P_y.reshape(-1)
        self.unigram = uni / float(np.sum(uni))
        self.log_uni = np.log(np.maximum(self.unigram, 1e-12))
        return self

    def predict_next_probs(self, prev_token: Optional[int]) -> np.ndarray:
        _require(self.E_in is not None and self.E_out is not None and self.log_uni is not None and self.unigram is not None,
                 "Model not fitted")
        if prev_token is None or prev_token < 0 or prev_token >= self.vocab_size:
            return self.unigram.copy()
        logits = self.log_uni + (self.E_in[prev_token] @ self.E_out.T)
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        return probs / float(np.sum(probs))

    def evaluate_stream(self, tokens: np.ndarray, floor_eps: float = 1e-6) -> Dict[str, Any]:
        tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
        nll_sum = 0.0
        n_pred = 0
        correct = 0
        prev: Optional[int] = None
        for t in range(int(tok.shape[0])):
            y = int(tok[t])
            p = self.predict_next_probs(prev)
            p_safe = (1.0 - floor_eps) * p + floor_eps * self.unigram
            nll_sum += -math.log(max(float(p_safe[y]), 1e-30))
            if int(np.argmax(p)) == y:
                correct += 1
            n_pred += 1
            prev = y
        return {
            "n_steps": n_pred,
            "mean_nll": float(nll_sum / max(n_pred, 1)),
            "top1_acc": float(correct / max(n_pred, 1)),
            "raw_negative_score_rate": 0.0,
            "raw_negative_score_count": 0,
            "total_dk_norm": 0.0,
        }


class StaticBalancedHankelWFA:
    """
    Classical static spectral Balanced Hankel WFA (dK/dt = 0):
        H = U_r Sigma_r V_r^T,   A_a = Sigma_r^{-1/2} U_r^T H^{(a)} V_r Sigma_r^{-1/2}.
    Explicitly tracks the raw unclipped negative-score rate on predicted next-symbol
    linear weights alpha_t^T A_b omega before non-negative clipping/renormalization.
    """

    def __init__(
        self,
        vocab_size: int,
        rank: int,
        past_len: int = 2,
        fut_len: int = 2,
        max_past_hist: int = 128,
        max_fut_cols: int = 128,
        reg_sv: float = 1e-6,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.past_len = int(past_len)
        self.fut_len = int(fut_len)
        self.max_past_hist = int(max_past_hist)
        self.max_fut_cols = int(max_fut_cols)
        self.reg_sv = float(reg_sv)
        self.r_eff: int = 0
        self.A_ops: Optional[np.ndarray] = None
        self.alpha0: Optional[np.ndarray] = None
        self.omega: Optional[np.ndarray] = None
        self.unigram: Optional[np.ndarray] = None

    def fit(self, tokens: np.ndarray) -> "StaticBalancedHankelWFA":
        tbl = _extract_history_future_tables(
            tokens,
            vocab_size=self.vocab_size,
            max_past_hist=self.max_past_hist,
            max_fut_cols=self.max_fut_cols,
            past_len=self.past_len,
            fut_len=self.fut_len,
        )
        H_raw = tbl["H_wfa_counts"]
        H_shift = tbl["H_shift_counts"]
        tot = max(float(np.sum(H_raw[0])), 1.0)
        # Normalize jointly as empirical probability Hankel H(u, v)
        H = H_raw / tot
        H_a = H_shift / tot

        U, s, Vt = np.linalg.svd(H, full_matrices=False)
        keep = s > self.reg_sv
        r = min(self.rank, int(np.sum(keep)))
        _require(r >= 1, "Classical Hankel has zero effective rank")
        self.r_eff = r
        Ur = U[:, :r]
        sr = s[:r]
        Vr = Vt[:r, :].T
        inv_sqrt_s = 1.0 / np.sqrt(sr)

        # Balanced operators A_a = Sigma^{-1/2} U^T H^{(a)} V Sigma^{-1/2}
        left = inv_sqrt_s[:, None] * Ur.T  # (r, n_u)
        right = Vr * inv_sqrt_s[None, :]   # (n_v, r)
        A = np.zeros((self.vocab_size, r, r), dtype=np.float64)
        for a in range(self.vocab_size):
            A[a] = left @ H_a[a] @ right

        # Initial state alpha0^T = H[empty, :] V Sigma^{-1/2}; omega = Sigma^{-1/2} U^T (H 1)
        alpha0 = H[0] @ right
        h_row_sums = np.sum(H, axis=1)
        omega = left @ h_row_sums
        z0 = float(alpha0 @ omega)
        if abs(z0) > 1e-12:
            alpha0 = alpha0 / z0

        self.A_ops = A
        self.alpha0 = alpha0
        self.omega = omega
        self.unigram = tbl["unigram"]
        return self

    def evaluate_stream(self, tokens: np.ndarray, floor_eps: float = 1e-4) -> Dict[str, Any]:
        _require(self.A_ops is not None and self.alpha0 is not None and self.omega is not None and self.unigram is not None,
                 "Classical WFA not fitted")
        tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
        alpha = self.alpha0.copy()
        nll_sum = 0.0
        n_pred = 0
        correct = 0
        neg_scores = 0
        total_scores = 0
        min_raw_score = 0.0

        # Precompute A_b @ omega for fast 1-step linear readout
        readout_vecs = np.einsum("aij,j->ai", self.A_ops, self.omega)  # (V, r)

        for t in range(int(tok.shape[0])):
            y = int(tok[t])
            raw_scores = readout_vecs @ alpha  # (V,)
            neg_mask = raw_scores < -1e-12
            neg_scores += int(np.sum(neg_mask))
            total_scores += self.vocab_size
            cur_min = float(np.min(raw_scores))
            if cur_min < min_raw_score:
                min_raw_score = cur_min

            clipped = np.maximum(raw_scores, 0.0)
            csum = float(np.sum(clipped))
            if csum > 1e-12:
                probs = clipped / csum
            else:
                probs = self.unigram.copy()
            p_safe = (1.0 - floor_eps) * probs + floor_eps * self.unigram
            nll_sum += -math.log(max(float(p_safe[y]), 1e-30))
            if int(np.argmax(probs)) == y:
                correct += 1
            n_pred += 1

            # Advance WFA state alpha <- alpha @ A_y / norm
            alpha_next = alpha @ self.A_ops[y]
            denom = float(alpha_next @ self.omega)
            if abs(denom) > 1e-10 and math.isfinite(denom):
                alpha = alpha_next / denom
            else:
                nrm = float(np.linalg.norm(alpha_next))
                alpha = (alpha_next / nrm) if nrm > 1e-10 else self.alpha0.copy()

        return {
            "n_steps": n_pred,
            "mean_nll": float(nll_sum / max(n_pred, 1)),
            "top1_acc": float(correct / max(n_pred, 1)),
            "raw_negative_score_rate": float(neg_scores / max(total_scores, 1)),
            "raw_negative_score_count": int(neg_scores),
            "min_raw_score": float(min_raw_score),
            "total_dk_norm": 0.0,
        }


class StaticBornQMPSHankel:
    """
    Static Weighted-Amplitude Born-QMPS Hankel Realization (dK/dt = 0):
      - Builds H_amp(u, v) = sqrt(p(u) P(v | u)), extracting rank-r future Schmidt
        basis V_r and exact past-future Renyi-2 entanglement S_2(rho) = log PR(H_amp).
      - Solves analytical amplitude-transition Kraus operators K_a in R^{r x r}
        mapping phi_u -> sqrt(P(a | u)) phi_{u, a}, right-polar CPTP normalized
        so sum_a K_a^T K_a = I_r.
      - Born readout P_Born(b | phi) = ||K_b phi||_2^2 >= 0 has EXACTLY ZERO
        negative scores everywhere and sums to 1.0 on S^{r-1}.
    """

    def __init__(
        self,
        vocab_size: int,
        rank: int,
        past_len: int = 2,
        fut_len: int = 2,
        max_past_hist: int = 128,
        max_fut_cols: int = 128,
        ridge: float = 1e-4,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.past_len = int(past_len)
        self.fut_len = int(fut_len)
        self.max_past_hist = int(max_past_hist)
        self.max_fut_cols = int(max_fut_cols)
        self.ridge = float(ridge)

        self.r_eff: int = 0
        self.K_ops: Optional[np.ndarray] = None
        self.phi0: Optional[np.ndarray] = None
        self.sym_anchors: Optional[np.ndarray] = None
        self.unigram: Optional[np.ndarray] = None
        self.entanglement: Optional[AmplitudeHankelResult] = None
        self.cptp_completeness_err: float = 0.0

    def fit(self, tokens: np.ndarray) -> "StaticBornQMPSHankel":
        tbl = _extract_history_future_tables(
            tokens,
            vocab_size=self.vocab_size,
            max_past_hist=self.max_past_hist,
            max_fut_cols=self.max_fut_cols,
            past_len=self.past_len,
            fut_len=self.fut_len,
        )
        H_counts = tbl["H_counts"]
        trans_counts = tbl["trans_counts"]  # (V, n_u, n_u)
        n_u = H_counts.shape[0]
        row_sums = np.sum(H_counts, axis=1)
        active_idx = np.where(row_sums > 0.0)[0]
        _require(len(active_idx) >= 1, "No active histories in training stream")

        # Weighted amplitude Hankel over active histories (excluding duplicate root row 0
        # if non-empty histories exist, so p_past is a true history prior; keep row 0 if only root)
        if len(active_idx) > 1 and active_idx[0] == 0:
            non_empty_idx = active_idx[1:]
        else:
            non_empty_idx = active_idx

        p_act = row_sums[non_empty_idx] / float(np.sum(row_sums[non_empty_idx]))
        P_act = H_counts[non_empty_idx] / row_sums[non_empty_idx, None]
        amp_res = weighted_amplitude_hankel(p_act, P_act)
        self.entanglement = amp_res

        _, s, Vt = np.linalg.svd(amp_res.H_amp, full_matrices=False)
        keep = s > 1e-12
        r = min(self.rank, int(np.sum(keep)))
        _require(r >= 1, "Amplitude Hankel has zero effective rank")
        self.r_eff = r
        Vr = Vt[:r, :].T  # (n_v, r)

        # Embed every history u onto S^{r-1} via phi_u = normalize(V_r^T psi_u)
        phi_all = np.zeros((n_u, r), dtype=np.float64)
        for u in active_idx:
            psi_u = np.sqrt(H_counts[u] / row_sums[u])
            phi_all[u] = _normalize_vec(Vr.T @ psi_u)
        self.phi0 = phi_all[0].copy()

        # Analytical weighted transition Kraus operators:
        #   For each history u and symbol a, target vector is sqrt(P(a | u)) * phi_{u, a}
        #   where phi_{u, a} is the weighted mean post-symbol state across observed u_next.
        C_phi = np.zeros((r, r), dtype=np.float64)
        B_ops = np.zeros((self.vocab_size, r, r), dtype=np.float64)
        sym_anchors = np.zeros((self.vocab_size, r), dtype=np.float64)

        w_tot = float(np.sum(row_sums[non_empty_idx]))
        for u in non_empty_idx:
            pu = float(row_sums[u]) / max(w_tot, 1.0)
            phi_u = phi_all[u]
            C_phi += pu * np.outer(phi_u, phi_u)
            t_u_total = float(np.sum(trans_counts[:, u, :]))
            if t_u_total <= 0.0:
                continue
            for a in range(self.vocab_size):
                cnt_a = float(np.sum(trans_counts[a, u, :]))
                if cnt_a <= 0.0:
                    continue
                p_a_u = cnt_a / t_u_total
                # Post-symbol target amplitude state
                w_next = trans_counts[a, u, :] / cnt_a
                phi_next = _normalize_vec(w_next @ phi_all)
                B_ops[a] += pu * math.sqrt(p_a_u) * np.outer(phi_next, phi_u)
                sym_anchors[a] += (pu * p_a_u) * phi_next

        # Ensure every symbol has a well-defined O(r)-covariant anchor state on S^{r-1}
        mean_phi = _normalize_vec(np.sum(p_act[:, None] * phi_all[non_empty_idx], axis=0))
        for a in range(self.vocab_size):
            if float(np.linalg.norm(sym_anchors[a])) > 1e-12:
                sym_anchors[a] = _normalize_vec(sym_anchors[a])
            else:
                sym_anchors[a] = mean_phi.copy()
        self.sym_anchors = sym_anchors

        C_inv = np.linalg.inv(C_phi + self.ridge * np.eye(r, dtype=np.float64))
        K_raw = np.einsum("aij,jk->aik", B_ops, C_inv)
        # Ensure non-zero operator floor for zero-count symbols so CPTP normalization is well-conditioned
        K_norm, cptp_err = _cptp_right_normalize(K_raw, reg_eps=1e-10)
        self.K_ops = K_norm
        self.cptp_completeness_err = float(cptp_err)
        self.unigram = tbl["unigram"]
        return self

    def predict_born_probs(self, phi: np.ndarray) -> np.ndarray:
        _require(self.K_ops is not None, "Born-QMPS not fitted")
        # ||K_a phi||_2^2 >= 0 identically
        v = np.einsum("aij,j->ai", self.K_ops, phi)
        probs = np.sum(v * v, axis=1)
        return probs

    def step_state(self, phi: np.ndarray, symbol: int) -> np.ndarray:
        _require(self.K_ops is not None and self.sym_anchors is not None, "Born-QMPS not fitted")
        nxt = self.K_ops[symbol] @ phi
        if float(np.linalg.norm(nxt)) <= 1e-10:
            return self.sym_anchors[symbol].copy()
        return _normalize_vec(nxt)

    def evaluate_stream(self, tokens: np.ndarray, floor_eps: float = 1e-4) -> Dict[str, Any]:
        _require(self.K_ops is not None and self.phi0 is not None and self.unigram is not None,
                 "Born-QMPS not fitted")
        tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
        phi = self.phi0.copy()
        nll_sum = 0.0
        n_pred = 0
        correct = 0
        neg_scores = 0
        max_sum_err = 0.0
        n_two_step = 0
        two_step_correct = 0

        for t in range(int(tok.shape[0])):
            y = int(tok[t])
            probs = self.predict_born_probs(phi)
            if float(np.min(probs)) < -1e-15:
                neg_scores += 1
            max_sum_err = max(max_sum_err, abs(float(np.sum(probs)) - 1.0))
            p_safe = (1.0 - floor_eps) * probs + floor_eps * self.unigram
            nll_sum += -math.log(max(float(p_safe[y]), 1e-30))
            if int(np.argmax(probs)) == y:
                correct += 1
            n_pred += 1

            # 2-step predictive check (predict y_{t+1} from predicted next state)
            if t + 1 < int(tok.shape[0]):
                y1_hat = int(np.argmax(probs))
                phi_hat1 = self.step_state(phi, y1_hat)
                probs2 = self.predict_born_probs(phi_hat1)
                if int(np.argmax(probs2)) == int(tok[t + 1]):
                    two_step_correct += 1
                n_two_step += 1

            phi = self.step_state(phi, y)

        return {
            "n_steps": n_pred,
            "mean_nll": float(nll_sum / max(n_pred, 1)),
            "top1_acc": float(correct / max(n_pred, 1)),
            "two_step_top1_acc": float(two_step_correct / max(n_two_step, 1)),
            "raw_negative_score_rate": float(neg_scores / max(n_pred * self.vocab_size, 1)),
            "raw_negative_score_count": int(neg_scores),
            "max_born_prob_sum_err": float(max_sum_err),
            "cptp_completeness_err": float(self.cptp_completeness_err),
            "s2_entanglement": float(self.entanglement.s2_past) if self.entanglement is not None else 0.0,
            "pr": float(self.entanglement.pr) if self.entanglement is not None else 0.0,
            "total_dk_norm": 0.0,
        }


@dataclass
class LivingCliffordCLRConfig:
    """Parameters for living O(r)-covariant CliffordCLR Born-QMPS operator plasticity."""

    eta_clr: float = 0.25         # CliffordCLR scalar coupling rate
    r_coord: float = 3.0          # Supercritical coordination (r_e > 2 -> stable k* > 0 at c=1)
    k_init: float = 1.2878        # Supercritical CliffordCLR crystal equilibrium (tanh(k*) = 2k*/3)
    k_min: float = 0.18           # Minimum CLR coupling floor (melted plastic regime)
    k_max: float = 2.5            # Maximum CLR coupling ceiling
    alpha_base: float = 0.45      # Base Kraus update step magnitude
    alpha_max: float = 0.72       # Max gated Kraus step per tick (strictly < 1)
    anchor_mix: float = 0.25      # O(r)-covariant post-slot stabilization when K_y phi ~ 0
    contradiction_thresh: float = 0.05  # Ignore numerical jitter near calibrated uniformity
    ungated_ablation: bool = False      # Control: bypass CliffordCLR calibration & k_clr gating
    fixed_k_ablation: bool = False      # Control: hold k_clr fixed at k_init (tests dynamic k_clr role)
    frozen_ablation: bool = False       # Control: freeze dK/dt = 0 exactly


class LivingCliffordCLRHankel:
    """
    Living ZeroNN Online Operator Plasticity (dK/dt != 0) under CliffordCLR:
      - Initializes both dynamical transport operators {K_a} and living Born
        measurement/readout Kraus operators {M_b(t)} from StaticBornQMPSHankel
        (M_b(0) = K_b, both CPTP: sum K_a^T K_a = I_r, sum M_b(t)^T M_b(t) = I_r).
      - Separates phase-locked dynamical state transport (phi_{t+1} = normalize(K_{y_t} phi_t))
        from living plastic Born readout {M_b(t)} so mid-stream rule reversals rewire
        predictions cleanly without scrambling the sequence clock phase!
      - Maintains per-symbol supercritical CliffordCLR bond strength k_a(t) evolving via:
            Delta k_a = eta_clr * (c_t * tanh(k_a) - 2 * k_a / r_coord)   (r_coord > 2)
        where c_t = 1 - max(0, p_max - p_y) in [0, 1] is the exact O(r)-invariant
        Born margin coherence (c_t ~ 1 on both calibrated uniform slots and correct
        deterministic slots; c_t -> 0 ONLY on confident contradictions!).
      - Surprise s_t = 1 - c_t gated by 1 / k_a(t) drives an EXACTLY O(r)-covariant
        rank-1 Born Kraus update on {M_b(t)}, followed by exact right-polar CPTP
        renormalization so sum_b M_b(t)^T M_b(t) = I_r and P_Born >= 0 at every tick!
      - Strictly causal: predicts token t BEFORE updating on token t.
    """

    def __init__(
        self,
        K_ops: np.ndarray,
        phi0: np.ndarray,
        sym_anchors: np.ndarray,
        unigram: np.ndarray,
        config: Optional[LivingCliffordCLRConfig] = None,
        M_ops: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = config if config is not None else LivingCliffordCLRConfig()
        self.K_ops = np.asarray(K_ops, dtype=np.float64).copy()
        self.M_ops = self.K_ops.copy() if M_ops is None else np.asarray(M_ops, dtype=np.float64).copy()
        self.vocab_size, self.r_eff, r2 = self.K_ops.shape
        _require(self.r_eff == r2 and self.r_eff > 0, "Invalid Kraus tensor shape")
        _require(self.M_ops.shape == self.K_ops.shape, "M_ops shape must match K_ops")
        self.phi0 = _normalize_vec(np.asarray(phi0, dtype=np.float64))
        self.phi = self.phi0.copy()
        self.sym_anchors = np.asarray(sym_anchors, dtype=np.float64).copy()
        self.unigram = np.asarray(unigram, dtype=np.float64).copy()
        self.k_clr = np.full(self.vocab_size, self.cfg.k_init, dtype=np.float64)
        self.total_dk_norm: float = 0.0
        self.max_cptp_err: float = 0.0
        self.n_updates: int = 0

    @classmethod
    def from_static_born(
        cls,
        static_model: StaticBornQMPSHankel,
        config: Optional[LivingCliffordCLRConfig] = None,
    ) -> "LivingCliffordCLRHankel":
        _require(
            static_model.K_ops is not None
            and static_model.phi0 is not None
            and static_model.sym_anchors is not None
            and static_model.unigram is not None,
            "StaticBornQMPSHankel must be fitted first",
        )
        return cls(
            K_ops=static_model.K_ops,
            phi0=static_model.phi0,
            sym_anchors=static_model.sym_anchors,
            unigram=static_model.unigram,
            config=config,
        )

    def clone(self) -> "LivingCliffordCLRHankel":
        other = LivingCliffordCLRHankel(
            K_ops=self.K_ops,
            phi0=self.phi0,
            sym_anchors=self.sym_anchors,
            unigram=self.unigram,
            config=self.cfg,
            M_ops=self.M_ops,
        )
        other.phi = self.phi.copy()
        other.k_clr = self.k_clr.copy()
        other.total_dk_norm = self.total_dk_norm
        other.max_cptp_err = self.max_cptp_err
        other.n_updates = self.n_updates
        return other

    def rotated_copy(self, R: np.ndarray) -> "LivingCliffordCLRHankel":
        """Exact O(r) gauge transformation: K_a -> R^T K_a R, M_b -> R^T M_b R, phi -> R^T phi."""
        R64 = np.asarray(R, dtype=np.float64)
        _require(R64.shape == (self.r_eff, self.r_eff), "Rotation shape mismatch")
        K_rot = np.einsum("ij,ajk,kl->ail", R64.T, self.K_ops, R64)
        M_rot = np.einsum("ij,ajk,kl->ail", R64.T, self.M_ops, R64)
        phi0_rot = R64.T @ self.phi0
        anchors_rot = self.sym_anchors @ R64  # row vectors: (R^T a)^T = a^T R
        other = LivingCliffordCLRHankel(
            K_ops=K_rot,
            phi0=phi0_rot,
            sym_anchors=anchors_rot,
            unigram=self.unigram,
            config=self.cfg,
            M_ops=M_rot,
        )
        other.phi = R64.T @ self.phi
        other.k_clr = self.k_clr.copy()
        other.total_dk_norm = self.total_dk_norm
        other.max_cptp_err = self.max_cptp_err
        other.n_updates = self.n_updates
        return other

    def reset_state(self) -> None:
        self.phi = self.phi0.copy()

    def predict_born_probs(self, phi: Optional[np.ndarray] = None) -> np.ndarray:
        state = self.phi if phi is None else phi
        v = np.einsum("aij,j->ai", self.M_ops, state)
        return np.sum(v * v, axis=1)

    def _step_state_from(self, phi: np.ndarray, symbol: int) -> np.ndarray:
        nxt = self.K_ops[symbol] @ phi
        if float(np.linalg.norm(nxt)) <= 1e-10:
            return self.sym_anchors[symbol].copy()
        return _normalize_vec(nxt)

    def step_observe(self, y: int) -> Tuple[np.ndarray, float]:
        """
        Strictly causal tick:
          1. Compute Born prediction P_Born(. | phi_t) = ||M_b(t) phi_t||_2^2 BEFORE update.
          2. Compute strictly O(r)-invariant Born margin coherence
                 margin_err = max(0, p_max - p_y),    c_t = 1 - margin_err in [0, 1]
             so calibrated uniform slots (e.g. [0.25, 0.25, 0.25, 0.25]) report
             margin_err ~ 0 (zero false alarm), while contradicted slots report
             margin_err -> 1!
          3. Advance supercritical CliffordCLR bond strength k_y(t) via
                 Delta k_y = eta_clr * (c_t * tanh(k_y) - 2 * k_y / r_coord)
             and apply strictly O(r)-covariant CPTP Born Kraus plasticity on {M_b(t)}.
          4. Advance phase-locked state phi_{t+1} = normalize(K_y phi_t).
        Returns (pre_update_probs, dk_step_norm).
        """
        phi_cur = self.phi
        probs = self.predict_born_probs(phi_cur)
        p_y = float(np.clip(probs[y], 0.0, 1.0))
        b_pred = int(np.argmax(probs))
        p_max = float(np.clip(probs[b_pred], 1e-12, 1.0))
        margin_err = max(0.0, p_max - p_y)
        c_t = float(np.clip(1.0 - margin_err, 0.0, 1.0))
        dk_norm = 0.0

        if not self.cfg.frozen_ablation:
            # 1. Supercritical CliffordCLR scalar coupling dynamics (r_coord > 2):
            #    at c_t = 1.0, k crystallizes to k* > 0; at c_t < 2/r_coord, k melts to k_min!
            k_prev = float(self.k_clr[y])
            if self.cfg.fixed_k_ablation:
                k_new = k_prev
            else:
                dk_clr = self.cfg.eta_clr * (c_t * math.tanh(k_prev) - (2.0 * k_prev) / self.cfg.r_coord)
                k_new = float(np.clip(k_prev + dk_clr, self.cfg.k_min, self.cfg.k_max))
                self.k_clr[y] = k_new

            # 2. Surprise-gated plasticity rate alpha_t
            if self.cfg.ungated_ablation:
                # Ungated control: raw (1 - P(y)) error without margin calibration or k_clr gating
                alpha_t = min(self.cfg.alpha_base * (1.0 - p_y), self.cfg.alpha_max)
            elif margin_err <= self.cfg.contradiction_thresh:
                alpha_t = 0.0
            else:
                rel_contradiction = margin_err / max(p_max, 1e-12)
                alpha_t = min(
                    self.cfg.alpha_base * (rel_contradiction / max(k_new, self.cfg.k_min)),
                    self.cfg.alpha_max,
                )

            if alpha_t > 1e-12:
                M_prev = self.M_ops.copy()
                # Strictly O(r)-covariant target output vector on S^{r-1} for observed symbol y:
                u_y = M_prev[y] @ phi_cur
                u_pred = M_prev[b_pred] @ phi_cur
                target_raw = u_y + self.cfg.anchor_mix * u_pred
                if float(np.linalg.norm(target_raw)) <= 1e-12:
                    target_raw = self.sym_anchors[y]
                psi_target = _normalize_vec(target_raw)

                # Rank-1 O(r)-covariant Kraus update on living Born readout {M_b}:
                #   M_y <- M_y + alpha_t * (psi_target - M_y phi_cur) phi_cur^T
                #   M_{b != y} <- M_b - alpha_t * (M_b phi_cur) phi_cur^T
                M_u = np.einsum("aij,j->ai", M_prev, phi_cur)  # (V, r)
                delta = -alpha_t * np.einsum("ai,j->aij", M_u, phi_cur)
                delta[y] += alpha_t * np.outer(psi_target, phi_cur)
                M_cand = M_prev + delta
                M_next, cptp_err = _cptp_right_normalize(M_cand, reg_eps=1e-10)
                dk_norm = float(np.linalg.norm(M_next - M_prev))
                self.M_ops = M_next
                self.total_dk_norm += dk_norm
                self.max_cptp_err = max(self.max_cptp_err, cptp_err)
                self.n_updates += 1

        self.phi = self._step_state_from(phi_cur, y)
        return probs, dk_norm

    def evaluate_stream(
        self,
        tokens: np.ndarray,
        floor_eps: float = 1e-4,
        reset_before: bool = True,
    ) -> Dict[str, Any]:
        if reset_before:
            self.reset_state()
        tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
        nll_sum = 0.0
        correct = 0
        neg_scores = 0
        n_two_step = 0
        two_step_correct = 0
        n_steps = int(tok.shape[0])
        per_step_acc = np.zeros(n_steps, dtype=np.float64)
        per_step_nll = np.zeros(n_steps, dtype=np.float64)

        for t in range(n_steps):
            y = int(tok[t])
            # 2-step lookahead strictly before observing y_t
            if t + 1 < n_steps:
                p_pre = self.predict_born_probs(self.phi)
                y1_hat = int(np.argmax(p_pre))
                phi_hat1 = self._step_state_from(self.phi, y1_hat)
                p2 = self.predict_born_probs(phi_hat1)
                if int(np.argmax(p2)) == int(tok[t + 1]):
                    two_step_correct += 1
                n_two_step += 1

            probs, _ = self.step_observe(y)
            if float(np.min(probs)) < -1e-15:
                neg_scores += 1
            p_safe = (1.0 - floor_eps) * probs + floor_eps * self.unigram
            nll_t = -math.log(max(float(p_safe[y]), 1e-30))
            nll_sum += nll_t
            hit = 1.0 if int(np.argmax(probs)) == y else 0.0
            correct += int(hit)
            per_step_acc[t] = hit
            per_step_nll[t] = nll_t

        return {
            "n_steps": n_steps,
            "mean_nll": float(nll_sum / max(n_steps, 1)),
            "top1_acc": float(correct / max(n_steps, 1)),
            "two_step_top1_acc": float(two_step_correct / max(n_two_step, 1)),
            "raw_negative_score_rate": float(neg_scores / max(n_steps * self.vocab_size, 1)),
            "raw_negative_score_count": int(neg_scores),
            "total_dk_norm": float(self.total_dk_norm),
            "max_cptp_err": float(self.max_cptp_err),
            "n_updates": int(self.n_updates),
            "per_step_acc": per_step_acc,
            "per_step_nll": per_step_nll,
        }


# --------------------------------------------------------------------------- #
# 4. Minimal-Anchor O(r) Symmetry Breaking (A_a R = R B_a) vs. Word Anchors
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class OperatorIntertwiningResult:
    """Result of solving A_a R = R B_a over O(r) with ZERO labeled word/state anchors."""

    R_hat: np.ndarray
    det_R_hat: float
    orthogonality_err: float
    intertwining_residual: float
    kernel_sv_min: float
    kernel_sv_second: float
    spectral_gap_ratio: float
    sign_invariant_err: Optional[float]


def solve_operator_intertwining_orthogonal(
    A_ops: Sequence[np.ndarray],
    B_ops: Sequence[np.ndarray],
    R_true: Optional[np.ndarray] = None,
    include_transpose: bool = True,
) -> OperatorIntertwiningResult:
    """
    Identity 6 (Schur / Centralizer Operator Symmetry Breaking):
      Recover R in O(r) (including det(R) = -1!) satisfying A_a R = R B_a
      for a = 1..m with ZERO labeled word/state anchors via the linear
      Sylvester/Kronecker operator. Because R in O(r) satisfies R^{-1} = R^T,
      A_a R = R B_a implies A_a^T R = R B_a^T identically; setting
      `include_transpose=True` enforces both linear constraints over the
      orthogonal commutant, while `include_transpose=False` benchmarks the
      unconstrained one-sided linear intertwining kernel.
    """
    m = len(A_ops)
    _require(m >= 1 and len(B_ops) == m, "A_ops and B_ops must be non-empty matching sequences")
    r = int(np.asarray(A_ops[0]).shape[0])
    _require(r >= 2, "Operator dimension r must be >= 2")
    I_r = np.eye(r, dtype=np.float64)

    # Row-major vec(A R - R B) = (A (x) I_r - I_r (x) B^T) vec_row(R)
    blocks = []
    for a in range(m):
        A = np.asarray(A_ops[a], dtype=np.float64)
        B = np.asarray(B_ops[a], dtype=np.float64)
        _require(A.shape == (r, r) and B.shape == (r, r), "All operators must share shape (r, r)")
        blocks.append(np.kron(A, I_r) - np.kron(I_r, B.T))
        if include_transpose:
            blocks.append(np.kron(A.T, I_r) - np.kron(I_r, B))
    L = np.vstack(blocks)
    _, s, Vt = np.linalg.svd(L, full_matrices=False)
    sv_min = float(s[-1])
    sv_second = float(s[-2]) if len(s) >= 2 else float("inf")
    gap_ratio = float(sv_second / max(sv_min, 1e-16))

    R_tilde = Vt[-1].reshape(r, r)
    R_hat = _polar_orthogonal(R_tilde)
    orth_err = float(np.linalg.norm(R_hat.T @ R_hat - I_r, ord="fro"))
    inter_res = float(
        math.sqrt(
            sum(
                float(np.linalg.norm(np.asarray(A_ops[a]) @ R_hat - R_hat @ np.asarray(B_ops[a]), ord="fro") ** 2)
                for a in range(m)
            )
            / float(m)
        )
    )
    sign_err: Optional[float] = None
    if R_true is not None:
        Rt = np.asarray(R_true, dtype=np.float64)
        sign_err = float(
            min(
                np.linalg.norm(R_hat - Rt, ord="fro"),
                np.linalg.norm(R_hat + Rt, ord="fro"),
            )
            / math.sqrt(float(r))
        )
    return OperatorIntertwiningResult(
        R_hat=R_hat,
        det_R_hat=float(np.linalg.det(R_hat)),
        orthogonality_err=orth_err,
        intertwining_residual=inter_res,
        kernel_sv_min=sv_min,
        kernel_sv_second=sv_second,
        spectral_gap_ratio=gap_ratio,
        sign_invariant_err=sign_err,
    )


def fit_orthogonal_procrustes_anchors(
    X_anc: np.ndarray,
    Y_anc: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy orthogonal Procrustes R in O(r) minimizing ||X R - Y||_F (handles det = +-1)."""
    X = np.asarray(X_anc, dtype=np.float64)
    Y = np.asarray(Y_anc, dtype=np.float64)
    _require(X.ndim == 2 and Y.ndim == 2 and X.shape == Y.shape, "Anchor matrices must match shape")
    if X.shape[0] == 0:
        return np.eye(X.shape[1], dtype=np.float64)
    return _polar_orthogonal(X.T @ Y)


# --------------------------------------------------------------------------- #
# 5. Two-Path Update Commutation Test (Update->Rotate vs. Rotate->Update)
# --------------------------------------------------------------------------- #


def _prob_divergences(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    p64 = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    q64 = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    p64 = p64 / max(float(np.sum(p64)), eps)
    q64 = q64 / max(float(np.sum(q64)), eps)
    tvd = 0.5 * float(np.sum(np.abs(p64 - q64)))
    m = 0.5 * (p64 + q64)
    kl_pm = float(np.sum(np.where(p64 > eps, p64 * np.log(np.maximum(p64, eps) / np.maximum(m, eps)), 0.0)))
    kl_qm = float(np.sum(np.where(q64 > eps, q64 * np.log(np.maximum(q64, eps) / np.maximum(m, eps)), 0.0)))
    jsd = max(0.0, 0.5 * (kl_pm + kl_qm))
    kl_pq = max(0.0, float(np.sum(np.where(p64 > eps, p64 * np.log(np.maximum(p64, eps) / np.maximum(q64, eps)), 0.0))))
    top1_agree = 1.0 if int(np.argmax(p64)) == int(np.argmax(q64)) else 0.0
    return {"tvd": tvd, "jsd": jsd, "kl": kl_pq, "top1_agree": top1_agree}


def run_two_path_commutation_test(
    donor_init: LivingCliffordCLRHankel,
    update_tokens: Sequence[int],
    query_prefixes: Sequence[Sequence[int]],
    R_true: np.ndarray,
    R_est: np.ndarray,
    R_wrong: np.ndarray,
    recipient_nonlin_eps: float = 0.08,
) -> Dict[str, Any]:
    """
    Two-Path Update Commutation Test (Guide Section 3.4):
      - Path A (Update Donor -> Rotate into Recipient):
          Apply living CliffordCLR updates `update_tokens` inside Donor -> rotate
          updated Donor state & operators via R_est -> query held-out prefixes.
      - Path B (Rotate Start State -> Apply Same Update Directly in Recipient):
          Start Recipient in true unknown gauge R_true (det = -1 allowed!) ->
          apply identical living CliffordCLR updates directly in Recipient ->
          query identical held-out prefixes.
      - Controls:
          1. Wrong-rotation Haar control (R_wrong).
          2. Frozen dK/dt = 0 no-update control (tests that updates actually moved predictions!).
          3. Nonlinear recipient distortion control (applies smooth radial-tanh
             perturbation of strength `recipient_nonlin_eps` inside Recipient to
             verify behavioral commutation without strict linearity!).
    """
    # Exact gauge setup: Donor lives in Frame A; Recipient lives in Frame B = R_true^T Frame A
    # Align R_est's global sign to R_true (sign +-I leaves Born probabilities ||K phi||^2 strictly invariant!)
    donor_a = donor_init.clone()
    donor_a.reset_state()
    for tok in update_tokens:
        donor_a.step_observe(int(tok))
    path_a_model = donor_a.rotated_copy(R_est)

    # Path B: native Recipient in true frame R_true receives identical update stream
    path_b_model = donor_init.rotated_copy(R_true)
    path_b_model.reset_state()
    for tok in update_tokens:
        path_b_model.step_observe(int(tok))

    # Wrong-rotation control: Path A rotated with unrelated Haar R_wrong
    wrong_rot_model = donor_a.rotated_copy(R_wrong)

    # Frozen dK/dt = 0 control in Recipient frame (no update applied!)
    frozen_recip = donor_init.rotated_copy(R_true)

    def _eval_prefix_probs(
        model: LivingCliffordCLRHankel,
        prefix: Sequence[int],
        nonlin_eps: float = 0.0,
    ) -> np.ndarray:
        phi = model.phi0.copy()
        for sym in prefix:
            nxt = model.K_ops[int(sym)] @ phi
            if nonlin_eps > 0.0:
                nxt = nxt + nonlin_eps * np.tanh(nxt)
            if float(np.linalg.norm(nxt)) <= 1e-10:
                phi = model.sym_anchors[int(sym)].copy()
            else:
                phi = _normalize_vec(nxt)
        return model.predict_born_probs(phi)

    # Operator-level commutation error in Recipient's frame on living Born readout M_ops:
    #   ||(R_est^T M_A' R_est) - M_B'||_F  vs.  ||(R_wrong^T M_A' R_wrong) - M_B'||_F
    op_comm_err_est = float(np.linalg.norm(path_a_model.M_ops - path_b_model.M_ops))
    op_comm_err_wrong = float(np.linalg.norm(wrong_rot_model.M_ops - path_b_model.M_ops))
    op_shift_from_frozen = float(np.linalg.norm(path_b_model.M_ops - frozen_recip.M_ops))

    # Build a recipient with NATIVE un-updated transport K_B^{(0)} and Donor's ROTATED updated
    # Born readout M_{A->B}' = R^T M_A' R (genuinely tests Donor-update transfer into an
    # untouched Recipient, and FAILS sharply under R_wrong because K_B^{(0)} stays in R_true!)
    transplanted_est_model = frozen_recip.clone()
    transplanted_est_model.M_ops = path_a_model.M_ops.copy()
    transplanted_wrong_model = frozen_recip.clone()
    transplanted_wrong_model.M_ops = wrong_rot_model.M_ops.copy()

    transplant_est_metrics: List[Dict[str, float]] = []
    transplant_wrong_metrics: List[Dict[str, float]] = []
    exact_inject_metrics: List[Dict[str, float]] = []
    nonlin_metrics: List[Dict[str, float]] = []
    wrong_inject_metrics: List[Dict[str, float]] = []
    frozen_metrics: List[Dict[str, float]] = []

    for pref in query_prefixes:
        # 1) Path A (Donor updated -> M_A' rotated via R_est into untouched Recipient K_B^{(0)})
        #    vs Path B (native updated Recipient) — STRICTLY non-tautological: fails under R_wrong!
        p_tr_est = _eval_prefix_probs(transplanted_est_model, pref, nonlin_eps=0.0)
        p_tr_wrong = _eval_prefix_probs(transplanted_wrong_model, pref, nonlin_eps=0.0)
        p_b_full = _eval_prefix_probs(path_b_model, pref, nonlin_eps=0.0)
        p_b_nl = _eval_prefix_probs(path_b_model, pref, nonlin_eps=recipient_nonlin_eps)
        p_f = _eval_prefix_probs(frozen_recip, pref, nonlin_eps=0.0)

        # 2) Single-state cross-injection into Recipient's Born readout (tests gauge R_est vs R_wrong)
        phi_a = donor_a.phi0.copy()
        phi_b = path_b_model.phi0.copy()
        for sym in pref:
            phi_a = donor_a._step_state_from(phi_a, int(sym))
            phi_b = path_b_model._step_state_from(phi_b, int(sym))
        phi_a_in_b = _normalize_vec(R_est.T @ phi_a)
        phi_a_wrong = _normalize_vec(R_wrong.T @ phi_a)

        p_inject_a = path_b_model.predict_born_probs(phi_a_in_b)
        p_inject_w = path_b_model.predict_born_probs(phi_a_wrong)
        p_native_b = path_b_model.predict_born_probs(phi_b)

        transplant_est_metrics.append(_prob_divergences(p_tr_est, p_b_full))
        transplant_wrong_metrics.append(_prob_divergences(p_tr_wrong, p_b_full))
        exact_inject_metrics.append(_prob_divergences(p_inject_a, p_native_b))
        nonlin_metrics.append(_prob_divergences(p_tr_est, p_b_nl))
        wrong_inject_metrics.append(_prob_divergences(p_inject_w, p_native_b))
        frozen_metrics.append(_prob_divergences(p_f, p_b_full))

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        n = max(len(rows), 1)
        return {
            "mean_tvd": float(sum(x["tvd"] for x in rows) / n),
            "max_tvd": float(max(x["tvd"] for x in rows)) if rows else 0.0,
            "mean_jsd": float(sum(x["jsd"] for x in rows) / n),
            "mean_kl": float(sum(x["kl"] for x in rows) / n),
            "top1_agree": float(sum(x["top1_agree"] for x in rows) / n),
        }

    return {
        "n_queries": len(query_prefixes),
        "donor_total_dk_norm": float(donor_a.total_dk_norm),
        "recipient_total_dk_norm": float(path_b_model.total_dk_norm),
        "operator_commutation_fro_err_est": op_comm_err_est,
        "operator_commutation_fro_err_wrong_rot": op_comm_err_wrong,
        "operator_shift_vs_frozen": op_shift_from_frozen,
        "path_a_donor_update_transplanted_into_recipient": _agg(transplant_est_metrics),
        "wrong_rotation_transplant_control": _agg(transplant_wrong_metrics),
        "path_a_vs_path_b_state_injection": _agg(exact_inject_metrics),
        "path_a_vs_path_b_nonlinear_recipient": _agg(nonlin_metrics),
        "wrong_rotation_state_injection_control": _agg(wrong_inject_metrics),
        "frozen_no_update_control": _agg(frozen_metrics),
    }

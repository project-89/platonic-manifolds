"""
Wave 17-B / EXP-NEXT-13 Analytical Zero-NN Unsupervised Fiber Discovery,
Verifier-Free Self-Consistency, and Heteroscedastic Fisher D-Optimal Querying.

Implements pure NumPy/SciPy primitives corresponding to the four machine-checked Rung-0
theorems in `Foundation/Rung0_Substrate/HeteroscedasticFisherAndUnsupervisedFiber.lean`:
  1. Precision-weighted heteroscedastic Fisher D-optimal querying vs. homoscedastic noise trap (Thm 1)
  2. Verifier-free multi-draw self-consistency purity amplification & disagreement error split (Thm 2)
  3. Unsupervised transition-graph Coherence Capital fiber discovery & induced O(d) operators (Thm 3)
  4. Noisy transition-moment Procrustes geometric denoising on unsupervised fibers (Thm 4)

Zero neural networks, zero backpropagation, zero autograd, zero SGD, zero white-box teacher weights.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .coherence_capital import solve_coherence_capital_lohe
from .nematic_lohe import row_l2_normalize
from .trace_manifold_transfer import _polar_orth_canonical


def discover_unsupervised_transition_fiber(
    observed_transitions: Sequence[Tuple[Hashable, Hashable]],
    state_vocab: Sequence[Hashable],
    dim: int = 32,
    p: float = 1.0,
    n_steps: int = 80,
    self_loop: float = 0.5,
    seed: int = 13001,
) -> Dict[str, Any]:
    """
    Discover an analytical unit-sphere reasoning fiber Z in S^{dim-1} strictly from raw
    observed anonymous state transitions `(src_sym, dst_sym)` via pure Zero-NN Coherence
    Capital (`solve_coherence_capital_lohe`), with ZERO hand-built state frames, ZERO SVD,
    and ZERO neural networks (Wave 17-B Theorem 3).

    States in `state_vocab` are treated strictly as opaque discrete symbols; the symmetric
    degree-normalized transition adjacency kernel
        K = D^{-1/2} (W + W^T) D^{-1/2} + self_loop * I
    is equivariant under the empirical transition graph symmetries, so Coherence Capital
    crystallizes an orthogonal representation supporting non-Abelian O(dim) step transport.
    """
    vocab_list = list(dict.fromkeys(state_vocab))
    N = len(vocab_list)
    if N < 2:
        raise ValueError(f"Need at least 2 distinct state symbols to discover fiber, got {N}.")
    d_use = int(dim)
    if d_use < 4 or d_use % 2 != 0:
        raise ValueError(f"dim must be an even integer >= 4, got {d_use}.")

    state_to_idx: Dict[Hashable, int] = {s: i for i, s in enumerate(vocab_list)}
    W = np.zeros((N, N), dtype=np.float64)
    n_edges_used = 0
    for src, dst in observed_transitions:
        i = state_to_idx.get(src)
        j = state_to_idx.get(dst)
        if i is None or j is None:
            continue
        W[i, j] += 1.0
        W[j, i] += 1.0
        n_edges_used += 1

    deg = np.asarray(W.sum(axis=1), dtype=np.float64)
    inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    K_norm = (W * inv_sqrt_deg[:, None]) * inv_sqrt_deg[None, :]
    K = K_norm + float(self_loop) * np.eye(N, dtype=np.float64)

    Z_raw, res_cc = solve_coherence_capital_lohe(
        K,
        dim=d_use,
        p=float(p),
        steps=int(n_steps),
        seed=int(seed),
    )
    Z_u = row_l2_normalize(np.asarray(Z_raw, dtype=np.float64))
    G = Z_u @ Z_u.T
    off_mask = ~np.eye(N, dtype=bool)
    max_off_cos = float(np.max(G[off_mask])) if np.any(off_mask) else 0.0
    n_observed_states = int(np.sum(deg > 0.0))

    return {
        "state_vocab": vocab_list,
        "state_to_idx": state_to_idx,
        "Z_fiber": Z_u,
        "K_transition": K,
        "dim": d_use,
        "n_states": N,
        "n_observed_states": n_observed_states,
        "n_transitions_used": int(n_edges_used),
        "max_off_diag_cos": max_off_cos,
        "d_eff_pr": float(res_cc.pr),
        "monotone_legal": bool(res_cc.monotone_legal),
        "capital_final": float(res_cc.capital_value),
    }


def filter_transitions_by_self_consistency(
    draw_step_records: Sequence[Sequence[Optional[Tuple[Hashable, Hashable]]]],
    min_agree: int = 2,
) -> Dict[str, Any]:
    """
    Purely VERIFIER-FREE multi-draw self-consistency partitioning (Wave 17-B Theorem 2).

    Parameters
    ----------
    draw_step_records:
        Sequence of length `n_steps_total`, where entry `t` is a sequence over `R` black-box
        draws containing either `(prev_state, next_state)` or `None` if unparsed in that draw.
    min_agree:
        Minimum number of independent draws that must emit the exact same `(prev, next)`
        transition to enter `agree_indices` / `agree_transitions`.

    Returns
    -------
    Dict with:
      - `agree_step_indices`: list of step indices `t` with a consensus transition (`count >= min_agree`)
      - `agree_transitions`: consensus `(prev, next)` tuples for each index in `agree_step_indices`
      - `disagree_step_indices`: list of step indices `t` with singleton conflicting transitions
      - `disagree_transitions`: singleton `(prev, next)` tuples from contradicted steps (`count == 1` when `>= 2` draws parsed)
      - `step_agreement_rate`: per-step pairwise agreement fraction `sum c_j(c_j-1) / (n(n-1))` (`np.nan` if `< 2` parsed draws)
      - `mean_pairwise_agreement`: mean pairwise agreement over all steps with `>= 2` parsed draws
    """
    agree_idx: List[int] = []
    agree_trans: List[Tuple[Hashable, Hashable]] = []
    disagree_idx: List[int] = []
    disagree_trans: List[Tuple[Hashable, Hashable]] = []
    step_pair_agree = np.full(len(draw_step_records), np.nan, dtype=np.float64)

    for t, draws in enumerate(draw_step_records):
        valid = [tr for tr in draws if tr is not None]
        n_v = len(valid)
        if n_v >= 2:
            cnt = Counter(valid)
            pair_matches = sum(c * (c - 1) for c in cnt.values())
            step_pair_agree[t] = float(pair_matches) / float(n_v * (n_v - 1))
            # Pick most frequent transition for consensus if count >= min_agree (deterministic tie-break)
            most_common = cnt.most_common()
            top_tr, top_c = most_common[0]
            if top_c >= int(min_agree):
                # Ensure unique mode if multiple transitions tie at min_agree
                tied_top = [tr for tr, c in most_common if c == top_c]
                if len(tied_top) == 1:
                    agree_idx.append(t)
                    agree_trans.append(top_tr)
            # Every singleton transition on a contradicted step (`len(cnt) >= 2`) is error-enriched!
            if len(cnt) >= 2:
                for tr, c in cnt.items():
                    if c == 1:
                        disagree_idx.append(t)
                        disagree_trans.append(tr)
        elif n_v == 1 and int(min_agree) <= 1:
            agree_idx.append(t)
            agree_trans.append(valid[0])

    valid_rates = step_pair_agree[~np.isnan(step_pair_agree)]
    return {
        "agree_step_indices": agree_idx,
        "agree_transitions": agree_trans,
        "disagree_step_indices": disagree_idx,
        "disagree_transitions": disagree_trans,
        "step_agreement_rate": step_pair_agree,
        "mean_pairwise_agreement": float(np.mean(valid_rates)) if len(valid_rates) > 0 else 0.0,
        "n_steps_with_2plus_draws": int(len(valid_rates)),
    }


def fit_self_consistent_precision_weights(
    warm_sector_ids: Sequence[int],
    warm_agreement_scores: Sequence[float],
    n_sectors: int,
    prior_strength: float = 2.0,
    power: float = 2.0,
    baseline_floor: float = 0.0,
    min_tau: float = 0.05,
) -> Dict[str, Any]:
    """
    Purely VERIFIER-FREE empirical-Bayes sector precision estimator `tau_s` from warm-start
    multi-draw self-consistency agreement scores (Wave 17-B Theorems 1 & 2).

    Maps sector agreement rate `A_s in [0, 1]` to a strictly positive Fisher precision weight:
        tau_s = max(min_tau, (max(0, A_s - baseline_floor) / max(1 - baseline_floor, 1e-6)) ** power).
    Zero ground-truth labels are ever accessed.
    """
    K = max(1, int(n_sectors))
    secs = np.asarray(warm_sector_ids, dtype=np.int64)
    agrs = np.asarray(warm_agreement_scores, dtype=np.float64)
    valid = ~np.isnan(agrs)
    global_mean = float(np.mean(agrs[valid])) if np.any(valid) else 0.5

    sector_agreements = np.zeros(K, dtype=np.float64)
    sector_counts = np.zeros(K, dtype=np.int64)
    sector_taus = np.zeros(K, dtype=np.float64)
    denom = max(1.0 - float(baseline_floor), 1e-6)

    for s in range(K):
        mask = valid & (secs == s)
        n_s = int(np.sum(mask))
        sector_counts[s] = n_s
        sum_s = float(np.sum(agrs[mask])) if n_s > 0 else 0.0
        a_s = (sum_s + float(prior_strength) * global_mean) / (float(n_s) + float(prior_strength))
        sector_agreements[s] = a_s
        scaled = max(0.0, (a_s - float(baseline_floor)) / denom)
        sector_taus[s] = max(float(min_tau), scaled ** float(power))

    return {
        "sector_taus": sector_taus,
        "sector_agreements": sector_agreements,
        "sector_counts": sector_counts,
        "global_mean_agreement": global_mean,
    }


def select_precision_weighted_fisher_subset(
    X_prompts: np.ndarray,
    tau_weights: np.ndarray,
    budget_k: int,
    eps_reg: float = 0.1,
    fixed_prefix_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Greedy Sherman-Morrison Precision-Weighted Heteroscedastic Fisher D-Optimal Querying
    (Wave 17-B Theorem 1), maximizing:
        J_Fisher(S; tau) = log det(I + (1 / eps_reg) * sum_{i in S} tau_i * x_i x_i^T).

    When `fixed_prefix_indices` (e.g., warm-start self-consistency probe prompts) is provided,
    those prompts are counted INSIDE `budget_k` and pre-loaded into the inverse Fisher matrix
    `F_inv` before greedily selecting the remaining `budget_k - len(fixed_prefix_indices)`
    queries so total black-box teacher query budget is strictly identical across comparators.
    """
    X = row_l2_normalize(np.asarray(X_prompts, dtype=np.float64))
    tau = np.asarray(tau_weights, dtype=np.float64).ravel()
    N, D = X.shape
    if len(tau) != N:
        raise ValueError(f"tau_weights length {len(tau)} != N={N}")
    if np.any(tau <= 0.0):
        raise ValueError("All precision weights tau_weights must be strictly positive.")
    k_use = max(0, min(int(budget_k), N))
    inv_eps = 1.0 / float(eps_reg)

    F_inv = np.eye(D, dtype=np.float64)
    selected: List[int] = []
    used_mask = np.zeros(N, dtype=bool)
    step_gains: List[float] = []

    def _sherman_morrison_add(idx: int) -> float:
        x = X[idx]
        w = float(tau[idx]) * inv_eps
        Fx = F_inv @ x
        quad = float(np.dot(x, Fx))
        denom = 1.0 + w * quad
        gain = float(np.log(max(denom, 1e-15)))
        F_inv[:] = F_inv - (w / denom) * np.outer(Fx, Fx)
        return gain

    if fixed_prefix_indices is not None:
        for raw_idx in fixed_prefix_indices:
            ii = int(raw_idx)
            if 0 <= ii < N and not used_mask[ii] and len(selected) < k_use:
                g = _sherman_morrison_add(ii)
                used_mask[ii] = True
                selected.append(ii)
                step_gains.append(g)

    while len(selected) < k_use:
        # Vectorized leverage scores q_i = x_i^T F^{-1} x_i for all unused candidates
        XF = X @ F_inv
        quads = np.sum(XF * X, axis=1)
        gains = np.log1p(np.maximum(0.0, (tau * inv_eps) * quads))
        gains[used_mask] = -np.inf
        best_i = int(np.argmax(gains))
        g_actual = _sherman_morrison_add(best_i)
        used_mask[best_i] = True
        selected.append(best_i)
        step_gains.append(g_actual)

    idx_arr = np.asarray(selected, dtype=np.int64)
    Xs = X[idx_arr]
    ts = tau[idx_arr]
    F_mat = np.eye(D, dtype=np.float64) + inv_eps * (Xs.T * ts[None, :]) @ Xs
    G_mat = np.eye(D, dtype=np.float64) + inv_eps * (Xs.T @ Xs)
    _, fisher_logdet = np.linalg.slogdet(F_mat)
    _, homoscedastic_logdet = np.linalg.slogdet(G_mat)
    # Exact check: sum(step_gains) must equal fisher_logdet by Matrix Determinant Lemma!
    mdl_err = abs(float(np.sum(step_gains)) - float(fisher_logdet))

    return {
        "selected_indices": idx_arr,
        "fisher_logdet": float(fisher_logdet),
        "homoscedastic_logdet": float(homoscedastic_logdet),
        "step_gains": np.asarray(step_gains, dtype=np.float64),
        "mdl_telescoping_err": float(mdl_err),
    }


def polar_procrustes_denoising_margin(
    M_clean: np.ndarray,
    M_noisy: np.ndarray,
) -> Dict[str, float]:
    """
    Diagnostic helper for Wave 17-B Theorem 4: compare canonical orthogonal Procrustes
    operator recovered from noisy transitions against clean operator.
    """
    R_clean = _polar_orth_canonical(M_clean)
    R_noisy = _polar_orth_canonical(M_noisy)
    diff_frob = float(np.linalg.norm(R_noisy - R_clean, ord="fro"))
    cos_align = float(np.sum(R_noisy * R_clean) / max(float(R_clean.shape[0]), 1.0))
    return {
        "operator_frob_err": diff_frob,
        "operator_normalized_trace_align": cos_align,
    }

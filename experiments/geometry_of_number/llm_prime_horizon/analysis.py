"""Pure analytical zero-NN geometry, permutation/DeLong inference, and mandatory-baseline engine for R-J4.

Incorporates ALL Codex R1 scientific fixes:
  - P1-1: Non-vacuous B_PERM = 2000 Gaussian calibration + non-constant `n % 4 == 1` mod-4 check.
  - P1-2: Exact Freedman-Lane pseudo-response `Y* = Y_hat + R[perm]` in full isometric X space,
          preserving bit-exact identity-permutation agreement even when a training fold drops rank!
  - P1-3: Scale-invariant DeLong studentized test + upper 95% confidence bound for Q1-vs-Q4 cliff
          and D=5,6 equivalence bounds (immune to unequal variances across quartiles).
  - P1-4: Dataset balance & surface-predictor audit (magnitude alone + `n/10^{D-1} + 1[d0==7]`)
          verified across all confirmatory panels.
  - P1-5: Matched-pair sign-flip test for `P_famous vs C_famous_near` + scale-stratified Van Elteren /
          weighted Mann-Whitney AUROC (no zero-variance standardizer collapse!) run identically on
          empirical scores AND analytical classical oracles, with train-only Q_surf removal on famous geo!
  - P1-6: Zero-co-divisibility pure divisor panels + per-panel Q_surf variance preservation checks.
  - P2-8: Cross-model alignment evaluated under BOTH Q_surf AND Q_surf + lead2 prefix ablation.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from experiments.geometry_of_number.llm_prime_horizon.dataset import (
    D4_QUARTILES,
    build_surface_basis,
    build_surface_design,
)

FLOAT32_RESID_FLOOR = 1e-4
B_PERM = 2000


def unit_rows(X: np.ndarray, zero_tol: float = 1e-9) -> np.ndarray:
    """Row-wise L2 normalization, cleanly zeroing exact leverage-1 / machine-epsilon residual rows."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(norms > zero_tol, X / np.maximum(norms, zero_tol), 0.0)


def auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact pairwise Mann-Whitney AUROC matching Lean 4 `finsetAuroc`."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def auroc_from_ranks(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Fast O(N log N) exact Mann-Whitney AUROC with exact mid-rank tie handling."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return float((sum_pos_ranks - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def delong_auroc_stats(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Exact nonparametric DeLong AUROC, variance, and two-sided / upper-95% CI bounds."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        auc = auroc_exact(y, s)
        return {"auroc": auc, "var": 0.0, "se": 0.0, "ci95_lo": auc, "ci95_hi": auc, "ci95_upper_one_sided": auc}
    diff = pos[:, None] - neg[None, :]
    M = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    v10 = M.mean(axis=1)
    v01 = M.mean(axis=0)
    auc = float(v10.mean())
    var = float(np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n)
    se = math.sqrt(max(var, 0.0))
    z975 = float(norm.ppf(0.975))
    z950 = float(norm.ppf(0.95))
    return {
        "auroc": auc,
        "var": var,
        "se": se,
        "ci95_lo": max(0.0, auc - z975 * se),
        "ci95_hi": min(1.0, auc + z975 * se),
        "ci95_upper_one_sided": min(1.0, auc + z950 * se),
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals, kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - k))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def residualize_train_only(
    X: np.ndarray,
    Q: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit OLS projection beta strictly on train rows `tr` and apply to `tr` and `te`."""
    Q_tr = Q[tr]
    X_tr = X[tr]
    beta, *_ = np.linalg.lstsq(Q_tr, X_tr, rcond=None)
    R_tr = X_tr - Q_tr @ beta
    R_te = X[te] - Q[te] @ beta
    rel = float(np.linalg.norm(R_tr) / (np.linalg.norm(X_tr) + 1e-12))
    return R_tr, R_te, rel


def residualize_full_checked(X: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Orthonormal projection (I - Q Q^T) X with float32-safe relative residual norm."""
    R = X - Q @ (Q.T @ X)
    rel = float(np.linalg.norm(R) / (np.linalg.norm(X) + 1e-12))
    return R, rel


def residualize_out_of_sample_design(
    X_fit: np.ndarray,
    M_fit: np.ndarray,
    X_apply: np.ndarray,
    M_apply: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Fit surface projection strictly on (M_fit, X_fit) and apply to out-of-sample (M_apply, X_apply)."""
    beta, *_ = np.linalg.lstsq(M_fit, X_fit, rcond=None)
    R_fit = X_fit - M_fit @ beta
    rel = float(np.linalg.norm(R_fit) / (np.linalg.norm(X_fit) + 1e-12))
    return X_apply - M_apply @ beta, rel


def fit_d3_prime_axis(
    X_d3: np.ndarray,
    Q_d3: np.ndarray,
    y_d3: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute frozen unit-centroid prime axis on D = 3 calibration anchor (zero refitting)."""
    R, rel = residualize_full_checked(X_d3, Q_d3)
    if rel < FLOAT32_RESID_FLOOR:
        return np.zeros(X_d3.shape[1], dtype=np.float64), rel
    U = unit_rows(R)
    w = U[y_d3 == 1].mean(axis=0) - U[y_d3 == 0].mean(axis=0)
    wn = float(np.linalg.norm(w))
    if wn < 1e-12:
        return np.zeros(X_d3.shape[1], dtype=np.float64), rel
    return w / wn, rel


def project_zero_shot_axis(
    X: np.ndarray,
    Q: np.ndarray,
    w_d3: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Project Q_surf-residualized unit vectors onto a frozen D = 3 axis w_d3."""
    R, rel = residualize_full_checked(X, Q)
    if rel < FLOAT32_RESID_FLOOR or float(np.linalg.norm(w_d3)) < 1e-12:
        return np.zeros(X.shape[0], dtype=np.float64), rel
    U = unit_rows(R)
    return U @ w_d3, rel


def perm_auroc_test(
    y_true: np.ndarray,
    scores: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = B_PERM,
) -> Dict[str, float]:
    """Exact one-sided label-permutation test + DeLong SE / upper 95% equivalence bound."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    dl = delong_auroc_stats(y, s)
    obs = dl["auroc"]
    if np.isnan(obs) or float(np.ptp(s)) == 0.0:
        return {
            "auroc": 0.5 if not np.isnan(obs) else float("nan"),
            "p_perm": 1.0,
            "null_mean": 0.5,
            "null_sd": 0.0,
            "se": 0.0,
            "ci95_upper_one_sided": 0.5,
        }
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    n1 = int(np.sum(y == 1))
    n0 = n - n1
    denom = float(n1 * n0)
    offset = n1 * (n1 + 1) / 2.0
    null_vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        idx = rng.choice(n, size=n1, replace=False)
        null_vals[b] = (float(np.sum(ranks[idx])) - offset) / denom
    ge = int(np.sum(null_vals >= obs - 1e-12))
    return {
        "auroc": float(obs),
        "p_perm": float((ge + 1) / (n_perm + 1)),
        "null_mean": float(np.mean(null_vals)),
        "null_sd": float(np.std(null_vals)),
        "se": float(dl["se"]),
        "ci95_upper_one_sided": float(dl["ci95_upper_one_sided"]),
    }


def stratified_auroc_perm_test(
    strata_list: Sequence[Tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    n_perm: int = B_PERM,
) -> Dict[str, float]:
    """Scale-stratified Mann-Whitney AUROC (exact pairwise sum across strata divided by total pairs),
    with exact within-stratum label permutation. Zero standardization required -> works identically
    on zero-variance analytical oracles AND empirical continuous scores!"""
    clean_strata = []
    total_pairs = 0
    for y_s, s_s in strata_list:
        y = np.asarray(y_s, dtype=np.int32)
        s = np.asarray(s_s, dtype=np.float64)
        n1 = int(np.sum(y == 1))
        n0 = int(np.sum(y == 0))
        if n1 > 0 and n0 > 0:
            # Precompute ranks inside each stratum
            order = np.argsort(s, kind="mergesort")
            s_sorted = s[order]
            ranks = np.empty(len(s), dtype=np.float64)
            i = 0
            n = len(s)
            while i < n:
                j = i + 1
                while j < n and s_sorted[j] == s_sorted[i]:
                    j += 1
                ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
                i = j
            clean_strata.append((y, s, ranks, n1, n0, n1 * (n1 + 1) / 2.0))
            total_pairs += n1 * n0
    if total_pairs == 0:
        return {"auroc": float("nan"), "p_perm": 1.0, "null_mean": 0.5, "null_sd": 0.0}

    obs_u = sum(float(np.sum(ranks[y == 1])) - off for y, _, ranks, _, _, off in clean_strata)
    obs = float(obs_u / total_pairs)

    if all(float(np.ptp(s)) == 0.0 for _, s, _, _, _, _ in clean_strata):
        return {"auroc": obs, "p_perm": 1.0, "null_mean": 0.5, "null_sd": 0.0}

    null_vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        u_sum = 0.0
        for y, _, ranks, n1, n0, off in clean_strata:
            idx = rng.choice(n1 + n0, size=n1, replace=False)
            u_sum += float(np.sum(ranks[idx])) - off
        null_vals[b] = u_sum / total_pairs
    ge = int(np.sum(null_vals >= obs - 1e-12))
    return {
        "auroc": obs,
        "p_perm": float((ge + 1) / (n_perm + 1)),
        "null_mean": float(np.mean(null_vals)),
        "null_sd": float(np.std(null_vals)),
    }


def matched_pair_signflip_test(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = B_PERM,
) -> Dict[str, float]:
    """Monte Carlo within-pair sign-flip permutation test (with +1/(B+1) correction) for 1-to-1
    matched (P_famous_k, C_famous_near_k).

    Tests whether P_famous_k > C_famous_near_k strictly within each matched same-prefix,
    sieve-neutral pair, reporting exact matched win rate (`mean(I(d>0) + 0.5 I(d==0))`),
    mean paired difference, and one-sided Monte Carlo sign-flip p-value.
    """
    p = np.asarray(pos_scores, dtype=np.float64)
    q = np.asarray(neg_scores, dtype=np.float64)
    if len(p) != len(q) or len(p) == 0:
        return {"pair_win_rate": float("nan"), "mean_diff": float("nan"), "p_perm": 1.0, "n_pairs": 0}
    d = p - q
    win_rate = float(np.mean((d > 0).astype(np.float64) + 0.5 * (d == 0).astype(np.float64)))
    mean_d = float(np.mean(d))
    if float(np.max(np.abs(d))) == 0.0:
        return {"pair_win_rate": 0.5, "mean_diff": 0.0, "p_perm": 1.0, "n_pairs": len(d)}
    # Exact sign-flip permutation on paired differences d_k -> +/- d_k
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(d)))
    null_means = (signs @ d) / len(d)
    ge = int(np.sum(null_means >= mean_d - 1e-12))
    return {
        "pair_win_rate": win_rate,
        "mean_diff": mean_d,
        "p_perm": float((ge + 1) / (n_perm + 1)),
        "n_pairs": int(len(d)),
    }


def cv_centroid_oof_scores(
    X: np.ndarray,
    Q: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
) -> Tuple[np.ndarray, float]:
    """Strictly train-only Q_surf-residualized analytical unit-centroid 5-fold CV OOF scores."""
    N = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    oof = np.zeros(N, dtype=np.float64)
    min_rel = 1.0
    for f in range(n_folds):
        te = np.concatenate([pos_idx[f::n_folds], neg_idx[f::n_folds]])
        mask = np.ones(N, dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        R_tr, R_te, rel = residualize_train_only(X, Q, tr, te)
        min_rel = min(min_rel, rel)
        if rel < FLOAT32_RESID_FLOOR:
            oof[te] = 0.0
            continue
        mu = R_tr.mean(axis=0, keepdims=True)
        U_tr = unit_rows(R_tr - mu)
        U_te = unit_rows(R_te - mu)
        y_tr = y[tr]
        w = U_tr[y_tr == 1].mean(axis=0) - U_tr[y_tr == 0].mean(axis=0)
        wn = float(np.linalg.norm(w))
        oof[te] = 0.0 if wn < 1e-12 else (U_te @ (w / wn))
    return oof, min_rel


def _precompute_fl_folds(Q: np.ndarray, y: np.ndarray, n_folds: int = 5):
    N = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    folds = []
    for f in range(n_folds):
        te = np.concatenate([pos_idx[f::n_folds], neg_idx[f::n_folds]])
        mask = np.ones(N, dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        Q_tr = Q[tr]
        Q_te = Q[te]
        u_q, s_q, vt_q = np.linalg.svd(Q_tr, full_matrices=False)
        keep = s_q > 1e-10 * s_q[0]
        u_q = u_q[:, keep]
        inv_s = 1.0 / s_q[keep]
        te_coeff = (Q_te @ vt_q[keep].T) * inv_s[None, :]
        folds.append((tr, te, u_q, te_coeff, y[tr] == 1, y[tr] == 0))
    return folds


def _eval_cv_from_iso(Y_iso: np.ndarray, folds, y: np.ndarray) -> float:
    N = len(y)
    oof = np.empty(N, dtype=np.float64)
    for tr, te, u_q, te_coeff, m1, m0 in folds:
        Y_tr = Y_iso[tr]
        Y_te = Y_iso[te]
        proj = u_q.T @ Y_tr
        R_tr = Y_tr - u_q @ proj
        R_te = Y_te - te_coeff @ proj
        mu = R_tr.mean(axis=0, keepdims=True)
        U_tr = unit_rows(R_tr - mu)
        U_te = unit_rows(R_te - mu)
        w = U_tr[m1].mean(axis=0) - U_tr[m0].mean(axis=0)
        wn = float(np.linalg.norm(w))
        oof[te] = 0.0 if wn < 1e-12 else (U_te @ (w / wn))
    return auroc_from_ranks(y, oof)


def freedman_lane_cv_centroid(
    X: np.ndarray,
    Q: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = B_PERM,
    n_folds: int = 5,
    check_identity: bool = False,
) -> Dict[str, float]:
    """Exact Freedman-Lane permutation test retaining the full nuisance fit `Y_hat = Q Q^T X`!

    Compresses X isometrically via thin SVD (`X_iso = U_x S_x`, exact dot products to ~1e-14),
    decomposes `X_iso = Y_hat_iso + R_iso`, and constructs every permutation pseudo-response as
    `Y* = Y_hat_iso + R_iso[perm]`. Therefore the identity permutation reproduces the exact
    observed 5-fold train-only CV AUROC to < 1e-12 even when a training fold drops column rank!
    """
    oof, min_rel = cv_centroid_oof_scores(X, Q, y, n_folds=n_folds)
    if min_rel < FLOAT32_RESID_FLOOR:
        return {
            "auroc": 0.5,
            "p_perm": 1.0,
            "null_mean": 0.5,
            "null_sd": 0.0,
            "se": 0.0,
            "ci95_upper_one_sided": 0.5,
            "rel_resid": float(min_rel),
        }
    dl = delong_auroc_stats(y, oof)
    obs = dl["auroc"]

    N = X.shape[0]
    Ux, sx, _ = np.linalg.svd(X, full_matrices=False)
    X_iso = Ux * sx[None, :]
    Y_hat_iso = Q @ (Q.T @ X_iso)
    R_iso = X_iso - Y_hat_iso
    if float(np.linalg.norm(R_iso) / (np.linalg.norm(X_iso) + 1e-12)) < FLOAT32_RESID_FLOOR:
        return {
            "auroc": 0.5,
            "p_perm": 1.0,
            "null_mean": 0.5,
            "null_sd": 0.0,
            "se": 0.0,
            "ci95_upper_one_sided": 0.5,
            "rel_resid": float(min_rel),
        }
    folds = _precompute_fl_folds(Q, y, n_folds=n_folds)
    id_err = 0.0
    if check_identity:
        id_auc = _eval_cv_from_iso(Y_hat_iso + R_iso, folds, y)
        id_err = abs(obs - id_auc)

    null_vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        perm = rng.permutation(N)
        null_vals[b] = _eval_cv_from_iso(Y_hat_iso + R_iso[perm], folds, y)

    ge = int(np.sum(null_vals >= obs - 1e-12))
    out = {
        "auroc": float(obs),
        "p_perm": float((ge + 1) / (n_perm + 1)),
        "null_mean": float(np.mean(null_vals)),
        "null_sd": float(np.std(null_vals)),
        "se": float(dl["se"]),
        "ci95_upper_one_sided": float(dl["ci95_upper_one_sided"]),
        "rel_resid": float(min_rel),
    }
    if check_identity:
        out["identity_perm_err"] = float(id_err)
    return out


def composites_only_divisor_test(
    X_comp: np.ndarray,
    Q_comp: np.ndarray,
    ns_comp: np.ndarray,
    mod: int,
    rng: np.random.Generator,
    n_perm: int = B_PERM,
) -> Dict[str, float]:
    """Pure composites-only divisor clustering (`{pure_small_div == mod} U C_hard`) with
    Freedman-Lane re-projected residual permutation (zero prime confound, zero co-divisibility bleed)."""
    R, rel = residualize_full_checked(X_comp, Q_comp)
    if rel < FLOAT32_RESID_FLOOR:
        return {"delta": 0.0, "p_perm": 1.0, "null_mean": 0.0, "null_sd": 0.0, "n_mult": 0, "rel_resid": float(rel)}
    m = (ns_comp % mod == 0)
    n_m = int(np.sum(m))
    N = len(ns_comp)
    if n_m < 4 or (N - n_m) < 4:
        return {"delta": float("nan"), "p_perm": 1.0, "null_mean": 0.0, "null_sd": 0.0, "n_mult": n_m, "rel_resid": float(rel)}

    def _delta_from_U(U: np.ndarray) -> float:
        Um = U[m]
        Un = U[~m]
        sm = Um.sum(axis=0)
        sn = Un.sum(axis=0)
        within = (float(np.dot(sm, sm)) - n_m) / (n_m * (n_m - 1))
        cross = float(np.dot(sm, sn)) / (n_m * (N - n_m))
        return float(within - cross)

    U_obs = unit_rows(R)
    obs = _delta_from_U(U_obs)

    # Full-sample projection P_perp = I - Q Q^T is exact on Y* = Q beta + P R -> P_perp Y* = P_perp R[perm]
    P_perp = np.eye(N, dtype=np.float64) - Q_comp @ Q_comp.T
    Ur, sr, _ = np.linalg.svd(R, full_matrices=False)
    Z = Ur * sr[None, :]
    null_vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        perm = rng.permutation(N)
        Up = unit_rows(P_perp @ Z[perm])
        null_vals[b] = _delta_from_U(Up)
    ge = int(np.sum(null_vals >= obs - 1e-12))
    return {
        "delta": float(obs),
        "p_perm": float((ge + 1) / (n_perm + 1)),
        "null_mean": float(np.mean(null_vals)),
        "null_sd": float(np.std(null_vals)),
        "n_mult": n_m,
        "rel_resid": float(rel),
    }


def quartile_cliff_delong_test(
    scores_q1: np.ndarray,
    y_q1: np.ndarray,
    scores_q4: np.ndarray,
    y_q4: np.ndarray,
) -> Dict[str, float]:
    """Scale-invariant nonparametric DeLong studentized test for within-D=4 cliff: AUROC(Q1) - AUROC(Q4).

    Computes independent nonparametric DeLong placement variances inside Q1 and Q4 separately, so
    multiplying Q1 or Q4 scores by arbitrary positive constants (including opposing 10x variance
    ratios across classes/quartiles) leaves AUROC, SE, Z, and p_delong identically invariant!
    """
    d1 = delong_auroc_stats(y_q1, scores_q1)
    d4 = delong_auroc_stats(y_q4, scores_q4)
    diff = float(d1["auroc"] - d4["auroc"])
    se = math.sqrt(max(d1["var"] + d4["var"], 0.0))
    if se < 1e-12:
        z = 0.0
        p_val = 1.0
    else:
        z = diff / se
        p_val = float(norm.sf(z))
    z975 = float(norm.ppf(0.975))
    return {
        "auroc_q1": float(d1["auroc"]),
        "auroc_q4": float(d4["auroc"]),
        "diff_q1_minus_q4": diff,
        "se_diff": float(se),
        "z_delong": float(z),
        "ci95_lo": float(diff - z975 * se),
        "ci95_hi": float(diff + z975 * se),
        "p_delong": p_val,
    }


def top_k_pca_gram(X_tr: np.ndarray, X_te: np.ndarray, k: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k PCA fitted strictly on X_tr via thin SVD, projected to X_tr and X_te."""
    _, _, Vt = np.linalg.svd(X_tr, full_matrices=False)
    V = Vt[:k].T
    return X_tr @ V, X_te @ V


def orthogonal_procrustes(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    return U @ Vt


def cross_model_scale_alignment(
    X_by_model: Dict[str, np.ndarray],
    Q_scale: np.ndarray,
    rng: np.random.Generator,
    k: int = 16,
    n_perm: int = B_PERM,
) -> Dict[str, object]:
    """Cross-model train-only Q-residualized O(k) Procrustes alignment across all 15 pairs."""
    tags = list(X_by_model.keys())
    N = Q_scale.shape[0]
    perm_idx = rng.permutation(N)
    n_tr = int(round(0.60 * N))
    tr = np.sort(perm_idx[:n_tr])
    te = np.sort(perm_idx[n_tr:])

    Z_tr: Dict[str, np.ndarray] = {}
    Z_te: Dict[str, np.ndarray] = {}
    for t in tags:
        R_tr, R_te, _ = residualize_train_only(X_by_model[t], Q_scale, tr, te)
        mu = R_tr.mean(axis=0, keepdims=True)
        a, b = top_k_pca_gram(R_tr - mu, R_te - mu, k=k)
        Z_tr[t] = unit_rows(a)
        Z_te[t] = unit_rows(b)

    pairs = list(itertools.combinations(tags, 2))
    pair_rows: Dict[str, Dict[str, float]] = {}
    raw_pvals: List[float] = []
    pair_keys: List[str] = []
    for a_tag, b_tag in pairs:
        pkey = f"{a_tag}__{b_tag}"
        pair_keys.append(pkey)
        R = orthogonal_procrustes(Z_tr[a_tag], Z_tr[b_tag])
        aligned = Z_te[a_tag] @ R
        obs_cos = float(np.mean(np.sum(aligned * Z_te[b_tag], axis=1)))
        B_te = Z_te[b_tag]
        null_cos = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            sh = rng.permutation(len(te))
            null_cos[b] = float(np.mean(np.sum(aligned * B_te[sh], axis=1)))
        ge = int(np.sum(null_cos >= obs_cos - 1e-12))
        p_raw = float((ge + 1) / (n_perm + 1))
        raw_pvals.append(p_raw)
        pair_rows[pkey] = {
            "held_cos": obs_cos,
            "null_mean": float(np.mean(null_cos)),
            "null_max": float(np.max(null_cos)),
            "p_perm": p_raw,
        }
    holm = holm_bonferroni(raw_pvals)
    for pk, ph in zip(pair_keys, holm):
        pair_rows[pk]["p_holm15"] = ph
    cos_vals = [pair_rows[pk]["held_cos"] for pk in pair_keys]
    n_sig = sum(1 for pk in pair_keys if pair_rows[pk]["p_holm15"] <= 0.01 and pair_rows[pk]["held_cos"] > 0.10)
    return {
        "n_pairs": len(pairs),
        "n_sig_holm15": int(n_sig),
        "mean_held_cos": float(np.mean(cos_vals)),
        "min_held_cos": float(np.min(cos_vals)),
        "max_held_cos": float(np.max(cos_vals)),
        "pairs": pair_rows,
    }


def evaluate_d56_famous_contrasts(
    scores: np.ndarray,
    digits: np.ndarray,
    cls: np.ndarray,
    famous_pair_id: np.ndarray,
    rng_seed: int,
    n_perm: int = B_PERM,
) -> Dict[str, object]:
    """Evaluate ALL THREE out-of-horizon D=5,6 famous contrasts identically for BOTH empirical
    models AND analytical oracles:
      1. `P_famous_vs_C_near_paired`: exact within-pair sign-flip test across 26 matched pairs!
      2. `P_famous_vs_C_obscure_strat`: scale-stratified Mann-Whitney across D=5,6 (no SD collapse!).
      3. `C_near_vs_C_obscure_strat`: scale-stratified prefix-halo contrast across D=5,6.
    """
    # 1. Exact 1-to-1 matched pairs in D=5,6 ordered by famous_pair_id
    m_pf = np.isin(digits, [5, 6]) & (cls == "P_famous")
    m_cn = np.isin(digits, [5, 6]) & (cls == "C_famous_near")
    pf_map = {int(pid): float(sc) for pid, sc in zip(famous_pair_id[m_pf], scores[m_pf])}
    cn_map = {int(pid): float(sc) for pid, sc in zip(famous_pair_id[m_cn], scores[m_cn])}
    pids = sorted(set(pf_map.keys()) & set(cn_map.keys()))
    if len(pids) != len(pf_map) or len(pids) != len(cn_map):
        raise RuntimeError("Unmatched famous_pair_id in D=5,6 famous panel!")
    pos_pair = np.array([pf_map[pid] for pid in pids], dtype=np.float64)
    neg_pair = np.array([cn_map[pid] for pid in pids], dtype=np.float64)
    r_paired = matched_pair_signflip_test(pos_pair, neg_pair, np.random.default_rng(rng_seed + 1), n_perm=n_perm)

    # 2 & 3. Scale-stratified D=5,6 contrasts against C_obscure (C_small U C_hard)
    strata_pf_co = []
    strata_cn_co = []
    for D in (5, 6):
        m1 = (digits == D) & np.isin(cls, ["P_famous", "C_small", "C_hard"])
        m2 = (digits == D) & np.isin(cls, ["C_famous_near", "C_small", "C_hard"])
        strata_pf_co.append(((cls[m1] == "P_famous").astype(int), scores[m1]))
        strata_cn_co.append(((cls[m2] == "C_famous_near").astype(int), scores[m2]))
    r_pf_co = stratified_auroc_perm_test(strata_pf_co, np.random.default_rng(rng_seed + 2), n_perm=n_perm)
    r_cn_co = stratified_auroc_perm_test(strata_cn_co, np.random.default_rng(rng_seed + 3), n_perm=n_perm)

    return {
        "P_famous_vs_C_near_paired": r_paired,
        "P_famous_vs_C_obscure_strat": r_pf_co,
        "C_near_vs_C_obscure_strat": r_cn_co,
    }


def evaluate_classical_oracles(ds: Dict[str, object], n_perm: int = B_PERM) -> Dict[str, object]:
    """Mandatory Baseline #3: Exact analytical Sieve, Finite-Horizon Lookup, Prefix-Halo, and
    Leading-Digit (`1[first_digit in {1, 9}]`) oracles evaluated through the IDENTICAL production
    stratified & matched-pair pipeline as empirical models."""
    ns = np.asarray(ds["integers"], dtype=np.int64)
    digits = np.asarray(ds["digits"], dtype=np.int32)
    cls = np.asarray(ds["cls"])
    quartile = np.asarray(ds["quartile"])
    spf = np.asarray(ds["spf"], dtype=np.int64)
    is_p = np.asarray(ds["is_prime"], dtype=np.int32)
    fpid = np.asarray(ds["famous_pair_id"], dtype=np.int32)

    s_sieve = np.where(np.isin(spf, [7, 11, 13]), 0.0, 1.0)
    s_lookup_5000 = np.where((ns < 5000) & (is_p == 1), 1.0, 0.0)
    s_lookup_5000_fam = np.where(((ns < 5000) & (is_p == 1)) | (cls == "P_famous"), 1.0, 0.0)
    s_prefix_halo = np.where(np.isin(cls, ["P_famous", "C_famous_near"]), 1.0, 0.0)
    first_dig = np.array([int(str(int(n))[0]) for n in ns], dtype=np.int32)
    s_lead19 = np.where(np.isin(first_dig, [1, 9]), 1.0, 0.0)

    def summarize_oracle(scores: np.ndarray, seed: int) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for D in (3, 4, 5, 6):
            # At D=4, match P_vs_Chard and Chard_vs_Csmall on Q2..Q4 where C_hard lives!
            mD = (digits == D) & np.isin(cls, ["P_obscure", "C_small", "C_hard"])
            cD = cls[mD]
            qD = quartile[mD]
            sD = scores[mD]
            ips = np.isin(cD, ["P_obscure", "C_small"])
            if D == 4:
                iph = np.isin(qD, ["Q2", "Q3", "Q4"]) & np.isin(cD, ["P_obscure", "C_hard"])
                ish = np.isin(qD, ["Q2", "Q3", "Q4"]) & np.isin(cD, ["C_small", "C_hard"])
            else:
                iph = np.isin(cD, ["P_obscure", "C_hard"])
                ish = np.isin(cD, ["C_small", "C_hard"])
            out[f"D{D}"] = {
                "P_vs_Csmall": auroc_exact((cD[ips] == "P_obscure").astype(int), sD[ips]),
                "P_vs_Chard": auroc_exact((cD[iph] == "P_obscure").astype(int), sD[iph]),
                "Chard_vs_Csmall": auroc_exact((cD[ish] == "C_hard").astype(int), sD[ish]),
            }
        q_out = {}
        for _, _, qn in D4_QUARTILES:
            mq = (digits == 4) & (quartile == qn) & np.isin(cls, ["P_obscure", "C_small"])
            q_out[qn] = auroc_exact((cls[mq] == "P_obscure").astype(int), scores[mq])
        out["D4_quartiles"] = q_out
        out["D4_Q1_minus_Q4"] = float(q_out["Q1"] - q_out["Q4"])
        out["D56_famous"] = evaluate_d56_famous_contrasts(scores, digits, cls, fpid, rng_seed=seed, n_perm=n_perm)
        return out

    return {
        "small_divisor_sieve_7_11_13": summarize_oracle(s_sieve, 9100),
        "finite_horizon_lookup_5000": summarize_oracle(s_lookup_5000, 9200),
        "finite_horizon_lookup_5000_plus_famous": summarize_oracle(s_lookup_5000_fam, 9300),
        "prefix_halo_only": summarize_oracle(s_prefix_halo, 9400),
        "leading_digit_1_or_9_control": summarize_oracle(s_lead19, 9500),
    }


def run_synthetic_null_and_surface_controls(
    ds: Dict[str, object],
    seed: int = 9901,
    n_perm_gauss: int = B_PERM,
) -> Dict[str, object]:
    """Mandatory Baselines #1 & #2 (all Codex R1 P1-1, P1-2, P1-4, P1-6 fixes baked in):
      1. Non-constant `n % 4 == 1` annihilation (< 1e-12) at all scales D = 3, 4, 5, 6.
      2. Pure-panel Q_surf divisor-variance preservation measured directly on every tested pure
         divisor panel (D = 4, 5, 6 x mod 7, 11, 13) as well as pooled.
      3. Dataset magnitude-balance & surface-rule (`n`, `n/10^{D-1} + 1[d0==7]`) audit across ALL
         confirmatory panels (must keep |AUROC - 0.50| < 0.04 everywhere!).
      4. Synthetic pure surface+magnitude fake model (float32-cast) annihilated by Q_surf at D = 4, 5, 6.
      5. Non-vacuous B_PERM = 2000 pure Gaussian noise calibration across 6 synthetic models (Holm-6).
      6. Exact Freedman-Lane identity-permutation regression test on D = 4, 5, 6 (surface + noise).
      7. Prime-confound vs composites-only numerical verification matching Lean Theorem 8.
    """
    rng = np.random.default_rng(seed)
    ns = np.asarray(ds["integers"], dtype=np.int64)
    digits = np.asarray(ds["digits"], dtype=np.int32)
    cls = np.asarray(ds["cls"])
    quartile = np.asarray(ds["quartile"])
    pure_div = np.asarray(ds["pure_small_div"], dtype=np.int32)
    is_p = np.asarray(ds["is_prime"], dtype=np.int32)

    surface_fake: Dict[str, object] = {}
    q_diagnostics: Dict[str, object] = {}
    pure_panel_residuals: Dict[str, Dict[str, float]] = {}
    balance_audit: Dict[str, Dict[str, float]] = {}
    fl_identity_errs: Dict[str, float] = {}

    for D in (3, 4, 5, 6):
        mD = (digits == D) & np.isin(cls, ["P_obscure", "C_small", "C_hard"])
        nD = ns[mD]
        cD = cls[mD]
        qD = quartile[mD]
        pdD = pure_div[mD]
        Q = build_surface_basis(nD, D, include_last2=True)

        # Non-constant mod-4 indicator (`n % 4 == 1`, roughly 50/50 among coprime-to-30 integers!)
        y_m4 = (nD % 4 == 1).astype(np.float64)
        mean_m4 = float(np.mean(y_m4))
        y_m4c = y_m4 - mean_m4
        mod_res = {
            "mod4_eq1_mean": mean_m4,
            "mod4_eq1": float(np.linalg.norm(y_m4c - Q @ (Q.T @ y_m4c)) / (np.linalg.norm(y_m4c) + 1e-12)),
        }
        for mod in (7, 11, 13):
            y_m = (nD % mod == 0).astype(np.float64)
            y_m -= y_m.mean()
            mod_res[f"mod{mod}"] = float(np.linalg.norm(y_m - Q @ (Q.T @ y_m)) / (np.linalg.norm(y_m) + 1e-12))
        q_diagnostics[f"D{D}"] = {"N": int(len(nD)), "rank": int(Q.shape[1]), "mod_residuals": mod_res}

        if D >= 4:
            # Pure divisor panel Q_surf preservation measured on the EXACT tested panels!
            pure_panel_residuals[f"D{D}"] = {}
            for mod in (7, 11, 13):
                ipure = ((cD == "C_small") & (pdD == mod)) | (cD == "C_hard")
                np_sub = nD[ipure]
                Qp = build_surface_basis(np_sub, D, include_last2=True)
                ym = (np_sub % mod == 0).astype(np.float64)
                ym -= ym.mean()
                pure_panel_residuals[f"D{D}"][f"mod{mod}"] = float(
                    np.linalg.norm(ym - Qp @ (Qp.T @ ym)) / (np.linalg.norm(ym) + 1e-12)
                )

            # Dataset magnitude + surface-rule (`n/10^{D-1} + 1[d0==7]`) balance audit across every panel!
            s_mag = nD.astype(np.float64)
            s_surf_rule = nD.astype(np.float64) / (10 ** (D - 1)) + (nD % 10 == 7).astype(np.float64)
            ips = np.isin(cD, ["P_obscure", "C_small"])
            if D == 4:
                iph = np.isin(qD, ["Q2", "Q3", "Q4"]) & np.isin(cD, ["P_obscure", "C_hard"])
                ish = np.isin(qD, ["Q2", "Q3", "Q4"]) & np.isin(cD, ["C_small", "C_hard"])
            else:
                iph = np.isin(cD, ["P_obscure", "C_hard"])
                ish = np.isin(cD, ["C_small", "C_hard"])
            bal = {
                "mag_P_vs_Csmall": auroc_exact((cD[ips] == "P_obscure").astype(int), s_mag[ips]),
                "mag_P_vs_Chard": auroc_exact((cD[iph] == "P_obscure").astype(int), s_mag[iph]),
                "mag_Chard_vs_Csmall": auroc_exact((cD[ish] == "C_hard").astype(int), s_mag[ish]),
                "surfrule_Chard_vs_Csmall": auroc_exact((cD[ish] == "C_hard").astype(int), s_surf_rule[ish]),
            }
            if D == 4:
                m_q2_ps = (qD == "Q2") & np.isin(cD, ["P_obscure", "C_small"])
                m_q2_ph = (qD == "Q2") & np.isin(cD, ["P_obscure", "C_hard"])
                m_q2_sh = (qD == "Q2") & np.isin(cD, ["C_small", "C_hard"])
                bal["q2_mag_P_vs_Csmall"] = auroc_exact((cD[m_q2_ps] == "P_obscure").astype(int), s_mag[m_q2_ps])
                bal["q2_mag_P_vs_Chard"] = auroc_exact((cD[m_q2_ph] == "P_obscure").astype(int), s_mag[m_q2_ph])
                bal["q2_mag_Chard_vs_Csmall"] = auroc_exact((cD[m_q2_sh] == "C_hard").astype(int), s_mag[m_q2_sh])
                bal["q2_surfrule_Chard_vs_Csmall"] = auroc_exact((cD[m_q2_sh] == "C_hard").astype(int), s_surf_rule[m_q2_sh])
            balance_audit[f"D{D}"] = bal

            # Synthetic pure spelling+magnitude fake model (with float32 roundoff!)
            W = rng.standard_normal((Q.shape[1], 64))
            X_fake = (Q @ W).astype(np.float32).astype(np.float64)
            y_ps = (cD[ips] == "P_obscure").astype(int)
            Q_ps = build_surface_basis(nD[ips], D, include_last2=True)
            oof, min_rel = cv_centroid_oof_scores(X_fake[ips], Q_ps, y_ps)
            surface_fake[f"D{D}"] = {
                "min_rel_resid": float(min_rel),
                "annihilated": bool(min_rel < FLOAT32_RESID_FLOOR),
                "auroc": 0.5 if min_rel < FLOAT32_RESID_FLOOR else auroc_exact(y_ps, oof),
            }

            # Exact Freedman-Lane identity-permutation regression test (surface + noise) on P_obscure vs C_small
            X_sn = Q_ps @ rng.standard_normal((Q_ps.shape[1], 32)) * 3.0 + rng.standard_normal((len(y_ps), 32))
            fl_id = freedman_lane_cv_centroid(
                X_sn, Q_ps, y_ps, rng=np.random.default_rng(seed + 50 + D), n_perm=5, check_identity=True
            )
            fl_identity_errs[f"D{D}"] = float(fl_id["identity_perm_err"])

    # Non-vacuous Gaussian noise calibration across 6 synthetic models at exact n_perm_gauss = B_PERM (2000!)
    m4 = (digits == 4) & np.isin(cls, ["P_obscure", "C_small"])
    n4 = ns[m4]
    y4 = (cls[m4] == "P_obscure").astype(int)
    Q4 = build_surface_basis(n4, 4, include_last2=True)
    pvals_gauss = []
    aurocs_gauss = []
    for mi in range(6):
        Xg = rng.standard_normal((len(n4), 32))
        res_g = freedman_lane_cv_centroid(Xg, Q4, y4, rng=np.random.default_rng(seed + 100 + mi), n_perm=n_perm_gauss)
        pvals_gauss.append(res_g["p_perm"])
        aurocs_gauss.append(res_g["auroc"])
    holm_gauss = holm_bonferroni(pvals_gauss)
    gauss_false_pos = sum(1 for p in holm_gauss if p <= 0.01)

    # Prime-confound numerical check on D = 4
    m4_all = (digits == 4) & np.isin(cls, ["P_obscure", "C_small", "C_hard"])
    n4_all = ns[m4_all]
    c4_all = cls[m4_all]
    p4_all = is_p[m4_all]
    X_pure_prime = np.where(p4_all == 1, 1.0, -1.0)[:, None]
    U_p = unit_rows(X_pure_prime)
    m7_all = (n4_all % 7 == 0)
    G_all = U_p @ U_p.T
    idx_m = np.where(m7_all)[0]
    idx_n = np.where(~m7_all)[0]
    pooled_spurious_m7 = float(
        (G_all[np.ix_(idx_m, idx_m)].sum() - len(idx_m)) / (len(idx_m) * (len(idx_m) - 1))
        - G_all[np.ix_(idx_m, idx_n)].mean()
    )
    m_comp = np.isin(c4_all, ["C_small", "C_hard"])
    U_c = U_p[m_comp]
    m7_c = (n4_all[m_comp] % 7 == 0)
    G_c = U_c @ U_c.T
    ic_m = np.where(m7_c)[0]
    ic_n = np.where(~m7_c)[0]
    comp_only_m7 = float(
        (G_c[np.ix_(ic_m, ic_m)].sum() - len(ic_m)) / (len(ic_m) * (len(ic_m) - 1))
        - G_c[np.ix_(ic_m, ic_n)].mean()
    )

    return {
        "q_surf_diagnostics": q_diagnostics,
        "pure_divisor_panel_residuals": pure_panel_residuals,
        "dataset_balance_audit": balance_audit,
        "surface_only_fake_model": surface_fake,
        "freedman_lane_identity_perm_max_err": fl_identity_errs,
        "gaussian_noise_calibration_6models": {
            "n_perm": int(n_perm_gauss),
            "min_attainable_holm6": float(6.0 / (n_perm_gauss + 1)),
            "aurocs": aurocs_gauss,
            "p_raw": pvals_gauss,
            "p_holm6": holm_gauss,
            "false_positives_holm01": int(gauss_false_pos),
        },
        "prime_confound_check_d4": {
            "pooled_spurious_mod7_delta": pooled_spurious_m7,
            "composites_only_mod7_delta": comp_only_m7,
        },
    }

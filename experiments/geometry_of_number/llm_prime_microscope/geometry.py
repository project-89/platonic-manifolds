"""Pure analytical geometry, linear confound orthogonalization, rigid O(k) Procrustes,
and zero-parameter wave-sieve subharmonic probes for Experiment R-J2.

ZERO neural networks, ZERO trained classifiers, ZERO weight updates.

Epistemic note on orthogonalization:
  `residualize(X, Q_basis)` annihilates exact LINEAR covariance Q_basis^T X = 0 prior to
  row unit-normalization. Subsequent row unit-normalization onto the unit sphere can
  reintroduce nonzero nonlinear/weighted correlation with the confound basis, and linear
  orthogonalization does not exclude nonlinear functions of decimal digits (such as mod 4
  or mod 8). All Gate 3 full-panel and coprime-to-30 analyses are transductive on the
  fixed confirmatory panel 201..999, with randomization p-values testing label exchangeability
  conditional on the measured geometry.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import rankdata

ZERO_RESIDUAL_REL_TOL: float = 1e-10


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def is_perfect_square(n: int) -> bool:
    r = int(math.isqrt(n))
    return r * r == n


def build_decimal_basis(ns: np.ndarray, tok_lens: np.ndarray | None = None) -> np.ndarray:
    """Exact orthonormal linear decimal-spelling & token-length confound basis Q_dec (N x r).

    Includes intercept, one-hot hundreds/tens/ones digits, pairwise digit-equality
    (repdigit/palindrome) indicators (d1==d0, d2==d1, d2==d0), digit count, digit sum,
    digit_sum % 3 one-hot, digit_sum % 9 one-hot, and token length one-hot.
    On 201..999 with constant token length, exact rank is 37 (plus unique_tok_lens - 1 if varying).
    """
    n_arr = np.asarray(ns, dtype=np.int64)
    N = len(n_arr)
    d2 = (n_arr // 100) % 10
    d1 = (n_arr // 10) % 10
    d0 = n_arr % 10

    cols = [np.ones(N, dtype=np.float64)]
    for digits in (d2, d1, d0):
        for d in range(10):
            cols.append((digits == d).astype(np.float64))
    cols.append(((n_arr >= 10) & (d1 == d0)).astype(np.float64))
    cols.append(((n_arr >= 100) & (d2 == d1)).astype(np.float64))
    cols.append(((n_arr >= 100) & (d2 == d0)).astype(np.float64))

    ndig = np.array([len(str(int(v))) for v in n_arr], dtype=np.float64)
    for k in (1, 2, 3):
        cols.append((ndig == k).astype(np.float64))

    dsum = (d2 + d1 + d0).astype(np.int64)
    cols.append(dsum.astype(np.float64))
    for r in range(3):
        cols.append(((dsum % 3) == r).astype(np.float64))
    for r in range(9):
        cols.append(((dsum % 9) == r).astype(np.float64))

    if tok_lens is not None:
        tl = np.asarray(tok_lens, dtype=np.int64)
        for v in sorted(set(int(x) for x in tl)):
            cols.append((tl == v).astype(np.float64))

    B = np.column_stack(cols)
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * s[0]))
    return U[:, :rank]


def build_extended_basis(ns: np.ndarray, tok_lens: np.ndarray | None = None) -> np.ndarray:
    """Extended linear confound basis Q_ext = span(Q_dec, digit diffs, digit products, log(n), n^2).

    Note: digit differences (d0-d1, d1-d2, d0-d2) lie in span(Q_dec), and n^2 = (100 d2 + 10 d1 + d0)^2
    lies algebraically in span(Q_dec, d0*d1, d1*d2, d0*d2). To avoid ill-conditioning from an unscaled
    redundant O(10^6) n^2 column, we orthogonalize the 4 new features [d0*d1, d1*d2, d0*d2, log(n)]
    directly against Q_dec and append their orthonormalized complement. On 201..999 with constant
    token length, exact rank is 41 and Q_ext preserves exact ~1e-15 annihilation of Q_dec and n^2.
    """
    Q_dec = build_decimal_basis(ns, tok_lens)
    n_arr = np.asarray(ns, dtype=np.int64)
    d2 = ((n_arr // 100) % 10).astype(np.float64)
    d1 = ((n_arr // 10) % 10).astype(np.float64)
    d0 = (n_arr % 10).astype(np.float64)
    nf = n_arr.astype(np.float64)
    extra = np.column_stack([
        d0 * d1,
        d1 * d2,
        d0 * d2,
        np.log(nf),
    ])
    # Project orthogonal to Q_dec and normalize columns before SVD so condition number stays O(1)
    extra_perp = extra - Q_dec @ (Q_dec.T @ extra)
    col_norms = np.linalg.norm(extra_perp, axis=0, keepdims=True)
    keep = col_norms[0] > 1e-10
    if not np.any(keep):
        return Q_dec
    E = extra_perp[:, keep] / col_norms[:, keep]
    U_e, s_e, _ = np.linalg.svd(E, full_matrices=False)
    r_e = int(np.sum(s_e > 1e-10 * s_e[0]))
    Q_ext = np.hstack([Q_dec, U_e[:, :r_e]])
    # One classical re-orthogonalization pass against Q_dec for ~1e-16 orthonormality
    Q_tail = Q_ext[:, Q_dec.shape[1]:]
    Q_tail = Q_tail - Q_dec @ (Q_dec.T @ Q_tail)
    Q_tail, _ = np.linalg.qr(Q_tail, mode="reduced")
    return np.hstack([Q_dec, Q_tail])


def residualize(X: np.ndarray, Q_basis: np.ndarray) -> np.ndarray:
    """Exact full-panel orthogonal complement projection (I - Q Q^T) X (label-free)."""
    return X - Q_basis @ (Q_basis.T @ X)


def residualize_train_only(
    X: np.ndarray,
    Q_basis: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-leakage confound removal: fit spelling regression strictly on tr_idx ONLY,
    and subtract predicted spelling component from X[tr_idx] and X[te_idx].

    Guarantees 0.0 bit-exact sensitivity of training residuals and learned maps to any
    perturbation of held-out te_idx hidden states.
    """
    B_tr = Q_basis[tr_idx]
    B_te = Q_basis[te_idx]
    beta, *_ = np.linalg.lstsq(B_tr, X[tr_idx], rcond=None)
    X_tr_res = X[tr_idx] - B_tr @ beta
    X_te_res = X[te_idx] - B_te @ beta
    return X_tr_res, X_te_res


def center_and_unit(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    return Xc / np.maximum(norms, 1e-12)


def residualize_and_unit(
    X: np.ndarray,
    Q_basis: np.ndarray,
    zero_rel_tol: float = ZERO_RESIDUAL_REL_TOL,
) -> Tuple[np.ndarray, float, bool]:
    """Apply exact linear confound projection, then unit-normalize ONLY if residual exceeds zero_rel_tol.

    Pre-registered zero-signal rule: if ||(I - Q Q^T) X||_F / ||X||_F <= zero_rel_tol
    (e.g. digit-by-digit Layer-0 embeddings whose final token lies exactly inside span(Q_dec)),
    return an exact zero matrix and `is_annihilated = True` so floating-point roundoff is
    never amplified or ranked.
    """
    X_res = residualize(X, Q_basis)
    rel_norm = float(np.linalg.norm(X_res) / max(float(np.linalg.norm(X)), 1e-12))
    if rel_norm <= zero_rel_tol:
        return np.zeros_like(X_res, dtype=np.float64), rel_norm, True
    return center_and_unit(X_res), rel_norm, False


def max_abs_confound_proj(X: np.ndarray, Q_basis: np.ndarray) -> float:
    """Maximum absolute inner product |Q_basis^T X| (exact 0 pre-normalization; nonzero diagnostic post-unit)."""
    return float(np.max(np.abs(Q_basis.T @ X)))


def top_k_pca_gram(Xtr: np.ndarray, Xte: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k PCA coordinates via symmetric training Gram eigendecomposition.

    Sign-canonicalizes each eigenvector by the largest-magnitude entry so coordinates are
    deterministic across BLAS routines up to exact ties.
    """
    Ktr = Xtr @ Xtr.T
    Ktr = 0.5 * (Ktr + Ktr.T)
    evals, evecs = np.linalg.eigh(Ktr)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    pos = evals > max(1e-12 * max(float(evals[0]), 1e-12), 1e-14)
    kk = min(k, int(np.sum(pos)))
    if kk == 0:
        return np.zeros((Xtr.shape[0], 1), dtype=np.float64), np.zeros((Xte.shape[0], 1), dtype=np.float64)
    U = evecs[:, :kk].copy()
    for j in range(kk):
        idx_max = int(np.argmax(np.abs(U[:, j])))
        if U[idx_max, j] < 0.0:
            U[:, j] *= -1.0
    s = np.sqrt(evals[:kk])
    Ztr = U * s[None, :]
    Zte = (Xte @ Xtr.T) @ (U / s[None, :])
    return Ztr, Zte


def unit_rows(Z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.where(norms > 1e-12, Z / np.maximum(norms, 1e-12), 0.0)


def prepare_train_test_spheres(
    XA: np.ndarray,
    XB: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    k: int,
    Q_dec_A: np.ndarray | None = None,
    Q_dec_B: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit optional train-only confound removal and unsupervised top-k PCA strictly on tr_idx,
    then normalize onto S^{k-1}. Zero held-out leakage by construction."""
    if Q_dec_A is not None:
        XA_tr, XA_te = residualize_train_only(XA, Q_dec_A, tr_idx, te_idx)
    else:
        XA_tr, XA_te = XA[tr_idx], XA[te_idx]
    if Q_dec_B is not None:
        XB_tr, XB_te = residualize_train_only(XB, Q_dec_B, tr_idx, te_idx)
    else:
        XB_tr, XB_te = XB[tr_idx], XB[te_idx]

    muA = XA_tr.mean(axis=0, keepdims=True)
    muB = XB_tr.mean(axis=0, keepdims=True)
    ZA_tr, ZA_te = top_k_pca_gram(XA_tr - muA, XA_te - muA, k)
    ZB_tr, ZB_te = top_k_pca_gram(XB_tr - muB, XB_te - muB, k)
    kk = min(ZA_tr.shape[1], ZB_tr.shape[1])
    return (
        unit_rows(ZA_tr[:, :kk]),
        unit_rows(ZA_te[:, :kk]),
        unit_rows(ZB_tr[:, :kk]),
        unit_rows(ZB_te[:, :kk]),
    )


def eval_procrustes_split(
    XA: np.ndarray,
    XB: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    k: int,
    shuf_seed: int,
    Q_dec_A: np.ndarray | None = None,
    Q_dec_B: np.ndarray | None = None,
    n_shuf: int = 0,
) -> Dict[str, object]:
    """Strictly held-out rigid orthogonal Procrustes O(k), primary shuffled comparator, and
    optional design-aware `n_shuf` training-pairing permutation randomization test.

    When `n_shuf > 0`, refits orthogonal Procrustes across `n_shuf` independent permutations
    of the training pairing `(ZA_tr[perm], ZB_tr)` and evaluates the exact mean held-out
    cosine `tr(Q^T (ZA_te^T ZB_te)) / n_te`, yielding a design-aware finite-sample
    randomization p-value `p_shuf_perm` that respects the fixed panel, shared retrieval
    gallery, and rotation refitting.
    """
    ZA_tr, ZA_te, ZB_tr, ZB_te = prepare_train_test_spheres(
        XA, XB, tr_idx, te_idx, k, Q_dec_A=Q_dec_A, Q_dec_B=Q_dec_B
    )
    Q_rot, _ = orthogonal_procrustes(ZA_tr, ZB_tr)
    pred = ZA_te @ Q_rot
    cos_vec = np.sum(pred * ZB_te, axis=1)
    cos_obs = float(np.mean(cos_vec))
    sim = pred @ ZB_te.T
    order = np.argsort(-sim, axis=1)
    top1_vec = (order[:, 0] == np.arange(len(te_idx))).astype(np.float64)
    top5_vec = np.array([1.0 if i in order[i, :5] else 0.0 for i in range(len(te_idx))], dtype=np.float64)

    # Primary paired shuffled-train comparator (single deterministic shuffle for item-level paired comparison)
    rng = np.random.default_rng(shuf_seed)
    perm_tr = rng.permutation(len(tr_idx))
    Q_shuf, _ = orthogonal_procrustes(ZA_tr[perm_tr], ZB_tr)
    pred_s = ZA_te @ Q_shuf
    cos_shuf_vec = np.sum(pred_s * ZB_te, axis=1)
    sim_s = pred_s @ ZB_te.T
    order_s = np.argsort(-sim_s, axis=1)
    top1_shuf_vec = (order_s[:, 0] == np.arange(len(te_idx))).astype(np.float64)
    top5_shuf_vec = np.array([1.0 if i in order_s[i, :5] else 0.0 for i in range(len(te_idx))], dtype=np.float64)

    # Design-aware multi-shuffle Procrustes training-pairing randomization test
    if n_shuf > 0:
        M_te = (ZA_te.T @ ZB_te) / float(len(te_idx))
        rng_perm = np.random.default_rng(shuf_seed + 100000)
        ge_count = 0
        shuf_sum = 0.0
        shuf_max = -2.0
        n_tr = len(tr_idx)
        for _ in range(n_shuf):
            p_i = rng_perm.permutation(n_tr)
            C = ZA_tr[p_i].T @ ZB_tr
            U, _, Vt = np.linalg.svd(C)
            c_i = float(np.sum((U @ Vt) * M_te))
            shuf_sum += c_i
            if c_i > shuf_max:
                shuf_max = c_i
            if c_i >= cos_obs - 1e-15:
                ge_count += 1
        p_shuf_perm = float((ge_count + 1) / (n_shuf + 1))
        shuf_perm_mean = float(shuf_sum / n_shuf)
        shuf_perm_max = float(shuf_max)
    else:
        p_shuf_perm = 1.0
        shuf_perm_mean = float(np.mean(cos_shuf_vec))
        shuf_perm_max = float(np.mean(cos_shuf_vec))

    ortho_err = float(np.max(np.abs(Q_rot.T @ Q_rot - np.eye(Q_rot.shape[0]))))
    G_before = ZA_te @ ZA_te.T
    G_after = pred @ pred.T
    gram_inv_err = float(np.max(np.abs(G_after - G_before)))

    return {
        "cos_held": cos_obs,
        "top1_held": float(np.mean(top1_vec)),
        "top5_held": float(np.mean(top5_vec)),
        "cos_shuf": float(np.mean(cos_shuf_vec)),
        "top1_shuf": float(np.mean(top1_shuf_vec)),
        "top5_shuf": float(np.mean(top5_shuf_vec)),
        "n_shuf_perm": int(n_shuf),
        "p_shuf_perm": p_shuf_perm,
        "shuf_perm_mean_cos": shuf_perm_mean,
        "shuf_perm_max_cos": shuf_perm_max,
        "ortho_err": ortho_err,
        "gram_inv_err": gram_inv_err,
        "rank_used": int(Q_rot.shape[0]),
        "cos_vec": cos_vec,
        "cos_shuf_vec": cos_shuf_vec,
        "top1_vec": top1_vec,
        "top1_shuf_vec": top1_shuf_vec,
    }


def subharmonic_mult_clustering(
    X_unit: np.ndarray,
    ns: np.ndarray,
    moduli: Tuple[int, ...] = (4, 7, 8, 11, 12, 13),
    n_perm: int = 2000,
    seed: int = 0,
) -> Dict[str, Dict[str, object]]:
    """Zero-parameter full-panel multiple-clustering contrast: mean cosine(mult-m, mult-m) minus
    cosine(mult-m, non-mult-m).

    Monte Carlo permutation test permuting the multiple-membership mask `n_perm` times
    (tests exchangeability of the divisor-membership mask conditional on the measured geometry).
    """
    is_zero = bool(float(np.linalg.norm(X_unit)) <= ZERO_RESIDUAL_REL_TOL)
    if is_zero:
        return {
            str(m): {
                "n_mult": int(np.sum((ns % m) == 0)),
                "same": 0.0,
                "cross": 0.0,
                "diff": 0.0,
                "p_perm": 1.0,
                "zero_signal_annihilated": True,
            }
            for m in moduli
        }

    G = X_unit @ X_unit.T
    N = G.shape[0]
    np.fill_diagonal(G, 0.0)
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[str, object]] = {}

    for m in moduli:
        mask = (ns % m) == 0
        k_m = int(np.sum(mask))
        if k_m < 2 or k_m >= N - 1:
            out[str(m)] = {
                "n_mult": k_m,
                "same": 0.0,
                "cross": 0.0,
                "diff": 0.0,
                "p_perm": 1.0,
                "zero_signal_annihilated": False,
            }
            continue

        def stat(msk: np.ndarray) -> Tuple[float, float, float]:
            mf = msk.astype(np.float64)
            nf = (~msk).astype(np.float64)
            same_sum = float(mf @ G @ mf)
            cross_sum = float(mf @ G @ nf)
            same_mean = same_sum / (k_m * (k_m - 1))
            cross_mean = cross_sum / (k_m * (N - k_m))
            return same_mean, cross_mean, same_mean - cross_mean

        same_obs, cross_obs, diff_obs = stat(mask)
        ge_count = 0
        for _ in range(n_perm):
            pm = rng.permutation(mask)
            _, _, d_p = stat(pm)
            if d_p >= diff_obs - 1e-15:
                ge_count += 1
        p_perm = (ge_count + 1) / (n_perm + 1)
        out[str(m)] = {
            "n_mult": k_m,
            "same": same_obs,
            "cross": cross_obs,
            "diff": diff_obs,
            "p_perm": float(p_perm),
            "zero_signal_annihilated": False,
        }
    return out


def loo_centroid_auroc_from_gram(G: np.ndarray, pos_mask: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Exact leave-one-out normalized centroid margin and Mann-Whitney AUROC computed from Gram matrix G.

    Algebraically identical (to ~1e-16) to recomputing normalized mean vectors in ambient dimension:
        <x_i, sum_{j in P\\{i}} x_j> = (G m)_i - m_i G_{ii}
        ||sum_{j in P\\{i}} x_j||^2 = m^T G m - 2 m_i (G m)_i + m_i G_{ii}
    Returns `(scores, auroc, loo_acc)`.
    """
    m = pos_mask.astype(np.float64)
    c = 1.0 - m
    n_p = float(np.sum(m))
    n_c = float(np.sum(c))
    diag = np.diag(G)

    Gm = G @ m
    Gc = G @ c
    mGm = float(m @ Gm)
    cGc = float(c @ Gc)

    num_p = Gm - m * diag
    sq_p = np.maximum(mGm - 2.0 * m * Gm + m * diag, 0.0)
    denom_p = np.maximum(np.sqrt(sq_p), 1e-12 * (n_p - m))
    cos_p = num_p / denom_p

    num_c = Gc - c * diag
    sq_c = np.maximum(cGc - 2.0 * c * Gc + c * diag, 0.0)
    denom_c = np.maximum(np.sqrt(sq_c), 1e-12 * (n_c - c))
    cos_c = num_c / denom_c

    scores = cos_p - cos_c
    ranks = rankdata(scores, method="average")
    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    u = sum_pos_ranks - n_p * (n_p + 1.0) / 2.0
    auc = float(u / (n_p * n_c))
    ok = int(np.sum(scores[pos_mask] > 0.0)) + int(np.sum(scores[~pos_mask] <= 0.0))
    return scores, auc, float(ok / len(pos_mask))


def perm_loo_centroid_auroc(
    G: np.ndarray,
    pos_mask: np.ndarray,
    n_perm: int,
    seed: int,
    batch: int = 500,
) -> Tuple[np.ndarray, float, float, float]:
    """Exact full-recomputation label-permutation randomization test for LOO centroid AUROC.

    For every permutation of `pos_mask`, recomputes the complete leave-one-out normalized
    centroid scores and Mann-Whitney AUROC from scratch (eliminating LOO dependence bias).
    Tests label exchangeability conditional on the measured Gram geometry `G`.
    """
    obs_scores, obs_auc, obs_acc = loo_centroid_auroc_from_gram(G, pos_mask)
    if n_perm <= 0:
        return obs_scores, obs_auc, obs_acc, 1.0

    N = G.shape[0]
    n_p = int(np.sum(pos_mask))
    n_c = N - n_p
    diag = np.diag(G)[:, None]
    rng = np.random.default_rng(seed)

    ge_count = 0
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        M = np.zeros((N, b), dtype=np.float64)
        for j in range(b):
            M[rng.choice(N, size=n_p, replace=False), j] = 1.0
        C = 1.0 - M
        GM = G @ M
        GC = G @ C
        mGm = np.sum(M * GM, axis=0, keepdims=True)
        cGc = np.sum(C * GC, axis=0, keepdims=True)

        num_p = GM - M * diag
        sq_p = np.maximum(mGm - 2.0 * M * GM + M * diag, 0.0)
        denom_p = np.maximum(np.sqrt(sq_p), 1e-12 * (n_p - M))

        num_c = GC - C * diag
        sq_c = np.maximum(cGc - 2.0 * C * GC + C * diag, 0.0)
        denom_c = np.maximum(np.sqrt(sq_c), 1e-12 * (n_c - C))

        S = (num_p / denom_p) - (num_c / denom_c)
        ranks = rankdata(S, axis=0, method="average")
        sum_r = np.sum(ranks * M, axis=0)
        aucs = (sum_r - n_p * (n_p + 1.0) / 2.0) / (n_p * n_c)
        ge_count += int(np.sum(aucs >= obs_auc - 1e-15))
        done += b

    p_perm = float((ge_count + 1) / (n_perm + 1))
    return obs_scores, obs_auc, obs_acc, p_perm


def coprime30_wave_sieve_eval(
    X_unit: np.ndarray,
    ns: np.ndarray,
    beta_infonce: float = 8.0,
    n_perm: int = 9999,
    seed: int = 0,
    zero_signal_annihilated: bool = False,
) -> Dict[str, object]:
    """Zero-parameter wave-sieve prime-vs-composite separation & InfoNCE isolation on gcd(n, 30) = 1.

    On 201..999: 212 coprime-to-30 integers = 122 primes + 90 composites
    (5 perfect squares {289, 361, 529, 841, 961} + 85 non-square composites; 207 non-square total).

    Statistical calibration (exact full-recomputation randomization tests):
      1. `auroc_all` & `p_auroc_all`: full LOO centroid recomputation over `n_perm` permutations
         of the 122-prime / 90-composite labels across the 212 coprime-to-30 items.
      2. `auroc_nonsq` & `p_auroc_nonsq`: strictly restricted to the 207 non-square coprime-to-30
         items (122 primes vs 85 non-square composites; all 5 squares excluded from BOTH centroids
         and evaluation!), with full LOO recomputation over `n_perm` label permutations.
      3. `p_iso_primes_lower` & `p_iso_two_sided`: exact `n_perm` label-permutation randomization
         test of `mean(dens_c) - mean(dens_p)` over the 212 coprime-to-30 Boltzmann InfoNCE densities.
      4. Zero-signal rule: if `zero_signal_annihilated` or `||X_unit[cop_idx]||_F <= ZERO_RESIDUAL_REL_TOL`,
         assign exact tied scores (`auroc_all = 0.5`, `auroc_nonsq = 0.5`, `p = 1.0`) so IEEE-754
         roundoff is never ranked.
    """
    cop_idx = [i for i, n in enumerate(ns) if math.gcd(int(n), 30) == 1 and int(n) >= 7]
    p_idx = [i for i in cop_idx if is_prime(int(ns[i]))]
    c_idx = [i for i in cop_idx if not is_prime(int(ns[i]))]
    c_sq = [i for i in c_idx if is_perfect_square(int(ns[i]))]
    c_nsq = [i for i in c_idx if i not in c_sq]

    if len(p_idx) < 3 or len(c_nsq) < 3:
        raise ValueError("Insufficient coprime-to-30 primes or non-square composites.")

    is_zero = bool(zero_signal_annihilated or float(np.linalg.norm(X_unit[cop_idx])) <= ZERO_RESIDUAL_REL_TOL)
    if is_zero:
        return {
            "n_cop30_total": len(cop_idx),
            "n_cop30_primes": len(p_idx),
            "n_cop30_composites": len(c_idx),
            "n_cop30_nonsq_composites": len(c_nsq),
            "n_cop30_squares": len(c_sq),
            "n_perm": int(n_perm),
            "zero_signal_annihilated": True,
            "auroc_all": 0.5,
            "p_auroc_all": 1.0,
            "auroc_nonsq": 0.5,
            "p_auroc_nonsq": 1.0,
            "loo_acc": 0.5,
            "loo_acc_nonsq": 0.5,
            "pp_minus_pc": 0.0,
            "cc_minus_pc": 0.0,
            "infonce_dens_primes": 0.0,
            "infonce_dens_composites": 0.0,
            "infonce_dens_diff_c_minus_p": 0.0,
            "p_iso_primes_lower": 1.0,
            "p_iso_two_sided": 1.0,
        }

    G = X_unit @ X_unit.T
    N = G.shape[0]
    G_nod = G.copy()
    np.fill_diagonal(G_nod, -1e9)
    row_max = np.max(G_nod, axis=1, keepdims=True)
    # Exact log-sum-exp InfoNCE density over all N-1 other integers
    exp_s = np.exp(beta_infonce * (G_nod - row_max))
    np.fill_diagonal(exp_s, 0.0)
    infonce_dens = (np.log(np.sum(exp_s, axis=1) / max(N - 1, 1)) / beta_infonce) + row_max[:, 0]

    # 1. All 212 coprime-to-30 integers (122 primes vs 90 composites)
    cop_arr = np.array(cop_idx, dtype=np.int64)
    p_set = set(p_idx)
    pos_mask_all = np.array([i in p_set for i in cop_idx], dtype=bool)
    G_cop = G[np.ix_(cop_arr, cop_arr)]
    _, auc_all, loo_acc_all, p_all = perm_loo_centroid_auroc(
        G_cop, pos_mask_all, n_perm=n_perm, seed=seed
    )

    # 2. Strictly non-square 207 coprime-to-30 integers (122 primes vs 85 non-square composites;
    #    squares excluded completely from BOTH centroids and evaluation!)
    sq_set = set(c_sq)
    nsq_idx = [i for i in cop_idx if i not in sq_set]
    nsq_arr = np.array(nsq_idx, dtype=np.int64)
    pos_mask_nsq = np.array([i in p_set for i in nsq_idx], dtype=bool)
    G_nsq = G[np.ix_(nsq_arr, nsq_arr)]
    _, auc_nsq, loo_acc_nsq, p_nsq = perm_loo_centroid_auroc(
        G_nsq, pos_mask_nsq, n_perm=n_perm, seed=seed + 10000
    )

    # 3. Within/between cosine cohesion on cop30
    G_nan = G.copy()
    np.fill_diagonal(G_nan, np.nan)
    pp = float(np.nanmean(G_nan[np.ix_(p_idx, p_idx)]))
    cc = float(np.nanmean(G_nan[np.ix_(c_idx, c_idx)]))
    pc = float(np.nanmean(G_nan[np.ix_(p_idx, c_idx)]))

    # 4. Prime isolation exact label-permutation randomization test on InfoNCE density
    dens_cop = infonce_dens[cop_arr]
    dens_p = dens_cop[pos_mask_all]
    dens_c = dens_cop[~pos_mask_all]
    mean_p = float(np.mean(dens_p))
    mean_c = float(np.mean(dens_c))
    diff_obs = mean_c - mean_p

    if n_perm > 0:
        rng_iso = np.random.default_rng(seed + 20000)
        n_cop = len(cop_arr)
        n_p = int(np.sum(pos_mask_all))
        n_c = n_cop - n_p
        total_sum = float(np.sum(dens_cop))
        ge_one = 0
        ge_two = 0
        abs_obs = abs(diff_obs)
        for _ in range(n_perm):
            p_sel = rng_iso.choice(n_cop, size=n_p, replace=False)
            sp = float(np.sum(dens_cop[p_sel]))
            sc = total_sum - sp
            d_perm = (sc / n_c) - (sp / n_p)
            if d_perm >= diff_obs - 1e-15:
                ge_one += 1
            if abs(d_perm) >= abs_obs - 1e-15:
                ge_two += 1
        p_iso_less = float((ge_one + 1) / (n_perm + 1))
        p_iso_two = float((ge_two + 1) / (n_perm + 1))
    else:
        p_iso_less = 1.0
        p_iso_two = 1.0

    return {
        "n_cop30_total": len(cop_idx),
        "n_cop30_primes": len(p_idx),
        "n_cop30_composites": len(c_idx),
        "n_cop30_nonsq_composites": len(c_nsq),
        "n_cop30_squares": len(c_sq),
        "n_perm": int(n_perm),
        "zero_signal_annihilated": False,
        "auroc_all": auc_all,
        "p_auroc_all": p_all,
        "auroc_nonsq": auc_nsq,
        "p_auroc_nonsq": p_nsq,
        "loo_acc": loo_acc_all,
        "loo_acc_nonsq": loo_acc_nsq,
        "pp_minus_pc": pp - pc,
        "cc_minus_pc": cc - pc,
        "infonce_dens_primes": mean_p,
        "infonce_dens_composites": mean_c,
        "infonce_dens_diff_c_minus_p": diff_obs,
        "p_iso_primes_lower": p_iso_less,
        "p_iso_two_sided": p_iso_two,
    }

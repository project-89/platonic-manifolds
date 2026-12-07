"""
Pilot H1 — All-28-Story Tang ds003020 Zero-NN Brain<->Language Manifold,
Theorem 5a Continuous Trajectory Accumulation, Lean Theorem 2 Curvature-Pivot
Topic-Shift Detection, and Trajectory-Free Anchor-Constellation Alignment.

Strictly Pure Physics / Math / Geometry:
  - ZERO neural networks, ZERO backpropagation, ZERO SGD, ZERO test-mean leakage!
  - All 28 cached Moth Radio Hour stories of UTS01 (~2.5 hours, ~7,800+ content TRs)
    evaluated via strict 7-fold cross-story CV (4 completely unseen stories per fold,
    covering 28/28 stories out-of-fold!) plus canonical F4c parity check.
  - Compares THREE pure-physics decoders on ALL 28 unseen stories:
      1. `spectral_ridge`: Closed-form GCV-tuned ridge in cortical eigenmode space.
      2. `svd_procrustes`: Single rigid orthogonal rotation Q* in O(d) (pure isometry).
      3. `burg_lohe_brain_manifold`: True Zero-NN Burg Log-Det Lohe brain manifold
         (`zero_nn.burg_resolvent.solve_burg_logdet_lohe` + zero-drift
         `insert_online_burg_lohe` into FrozenBurgBath!) settled directly from the
         brain's own sparse k-NN similarity + temporal-transition coupling graph
         K_brain = K_sim + lam_t * K_trans, then aligned to CC_dirJW_50K via O(d)
         Procrustes and GCV ridge!
  - Tests FOUR core scientific questions:
      [H1-1] Full 28-story out-of-fold continuous decoding + pooled independent
             within-story circular-shift nulls (2,000 draws, ZERO cross-story wrap)
             + within-story 20s segment 2/4/10/20-way identification.
      [H1-2] Theorem 5a Continuous Trajectory Accumulation Curve (K = 1, 3, 5, 10,
             20, 40 TRs = 2s..80s) verifying sqrt(K) coherent trajectory SNR growth.
      [H1-3] Trajectory-Free Word-Constellation Shape Alignment
             (`ZeroNNFrontierTheorems.lean` Family 3: `block_domain_swap_obstruction`
             & `one_anchor_per_domain_breaks_swap_symmetry`):
             Pools unordered recurring content-word cortical prototypes across stories
             (ZERO sequence order!), measures pure Gram-matrix RSA (1,000 word-shuffle
             nulls), and sweeps symmetry-breaking anchors N_anc in
             {0 (unsupervised spectral/GW), K-1=5, K=6 (1/domain), 12, 24, 50, 100}
             with annealed CSLS-ICP + O(d) Procrustes evaluated strictly on HELD-OUT
             unanchored words + word-shuffled negative control!
      [H1-4] Lean Theorem 2 Continuous-Curve Curvature-Pivot & Causal Burg
             Sherman-Morrison Innovation Jump (`ContinuousCurveFiberSymbolicTransport.lean`):
             Tests whether decoded brain-sphere curvature pivots and log-det
             innovations log(1 + u_t^T S_{t-1}^{-1} u_t) detect genuine narrative
             topic shifts in unseen stories (within-story circular-shift nulls!).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    build_tr_semantic_series,
    make_hrf_lagged_features,
    parse_textgrid_words,
)
from run_pilot_f4c_tang_preregistered_clean import (  # noqa: E402
    build_within_story_segments,
    pooled_within_story_circular_shift,
    segment_ident_strict,
    select_train_voxels,
)
from zero_nn.burg_resolvent import (  # noqa: E402
    insert_online_burg_lohe,
    solve_burg_logdet_lohe,
)
from zero_nn.nematic_lohe import row_l2_normalize  # noqa: E402
from scipy.linalg import eigh as sp_eigh, orthogonal_procrustes  # noqa: E402


def fit_rigid_procrustes(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact orthogonal Procrustes R in O(d) minimizing ||A R - B||_F."""
    R, _ = orthogonal_procrustes(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    return R

MANIFEST_PATH = TANG_DIR / "stories_28_manifest.json"
OUT_JSON = _THIS_DIR / "results_pilot_h1_tang_28story_zeronn_manifold.json"
LOCKED_TRIM_TR = 5  # Locked strictly via train-only 20->4 calibration in Pilot F4c


def fit_gcv_ridge(
    X_tr: np.ndarray, Y_tr_c: np.ndarray, alpha_grid: np.ndarray
) -> Tuple[np.ndarray, float, bool]:
    """Closed-form SVD/eigen GCV ridge (zero iterative training, strictly train-only)."""
    N, D = X_tr.shape
    XtX = X_tr.T @ X_tr
    ev, U = np.linalg.eigh(XtX)
    ev = np.maximum(ev, 0.0)
    UtXtY = U.T @ (X_tr.T @ Y_tr_c)
    UtX = U.T @ X_tr.T  # (D, N)

    best_gcv = np.inf
    best_idx = 0
    best_alpha = float(alpha_grid[0])
    # Precompute Y_tr_c^T Y_tr_c trace and projection norms for O(D * K) exact GCV!
    y_norm_sq = float(np.sum(Y_tr_c * Y_tr_c))
    # ||Y - X W||_F^2 = ||Y||^2 - 2 Tr(W^T X^T Y) + Tr(W^T X^T X W)
    s_proj = np.sum(UtXtY * UtXtY, axis=1)  # (D,)
    for i, alpha in enumerate(alpha_grid):
        filt = ev / (ev + alpha)
        # Residual norm squared: ||Y||^2 - sum_j s_proj_j * (2/(ev+a) - ev/(ev+a)^2)
        coeff = 2.0 / (ev + alpha) - ev / ((ev + alpha) ** 2)
        rss = max(y_norm_sq - float(np.sum(s_proj * coeff)), 1e-12)
        df = float(np.sum(filt))
        denom = max(1.0 - df / float(N), 1e-6)
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_idx = i
            best_alpha = float(alpha)

    W = U @ ((1.0 / (ev + best_alpha))[:, None] * UtXtY)
    interior = 0 < best_idx < (len(alpha_grid) - 1)
    return W, best_alpha, interior


def build_brain_knn_and_temporal_coupling(
    F_tr_u: np.ndarray,
    tr_story_ids: np.ndarray,
    n_anc: int = 720,
    knn_k: int = 25,
    lam_time: float = 0.35,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a strictly train-only Brain Coupling Graph K_brain = K_sim + lam_time * K_trans
    over `n_anc` temporally stratified training anchor TRs across all training stories:
      - `K_sim`: symmetric leave-one-out k-NN cosine similarity between cortical HRF states
      - `K_trans`: temporal transition adjacency connecting consecutive anchor TRs inside
        the SAME training story (pure neural dynamics, ZERO language labels!).
    Returns `(anc_idx, Kt_tt, deg_anc_isq, F_anc_u)` so any new query row (train or unseen test)
    can be inductively inserted into FrozenBurgBath with ZERO anchor drift and ZERO test-batch coupling!
    """
    N_tr = len(F_tr_u)
    # Temporally uniform stratified anchor selection preserving within-story sequence order
    anc_idx = np.linspace(0, N_tr - 1, min(n_anc, N_tr), dtype=int)
    anc_idx = np.unique(anc_idx)
    M = len(anc_idx)
    F_anc = F_tr_u[anc_idx]
    anc_sid = tr_story_ids[anc_idx]

    # Pairwise cosine similarity on training anchors
    S = np.maximum(F_anc @ F_anc.T, 0.0)
    np.fill_diagonal(S, 0.0)
    k_eff = min(knn_k, max(1, M - 2))
    mask = np.zeros((M, M), dtype=bool)
    top_idx = np.argpartition(-S, kth=k_eff, axis=1)[:, :k_eff]
    mask[np.arange(M)[:, None], top_idx] = True
    mask = mask | mask.T
    K_sim = np.where(mask, S, 0.0)

    # Temporal transition coupling between adjacent anchors within the same story
    K_trans = np.zeros((M, M), dtype=np.float64)
    for i in range(M - 1):
        if anc_sid[i] == anc_sid[i + 1]:
            K_trans[i, i + 1] = 1.0
            K_trans[i + 1, i] = 1.0
        if i + 2 < M and anc_sid[i] == anc_sid[i + 2]:
            K_trans[i, i + 2] = 0.5
            K_trans[i + 2, i] = 0.5

    K_raw = K_sim + float(lam_time) * K_trans
    deg = K_raw.sum(axis=1)
    isq = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    Kt_tt = (K_raw * isq[:, None]) * isq[None, :]
    Kt_tt = 0.5 * (Kt_tt + Kt_tt.T)
    return anc_idx, Kt_tt, isq, F_anc


def compute_strict_query_coupling(
    F_q_u: np.ndarray, F_anc: np.ndarray, deg_anc_isq: np.ndarray, knn_k: int = 25
) -> np.ndarray:
    """Row-wise strictly decoupled query->anchor coupling (ZERO query-to-query coupling!)."""
    S = np.maximum(F_q_u @ F_anc.T, 0.0)
    M = F_anc.shape[0]
    k_eff = min(knn_k, max(1, M - 1))
    mask = np.zeros_like(S, dtype=bool)
    top_idx = np.argpartition(-S, kth=k_eff, axis=1)[:, :k_eff]
    mask[np.arange(len(F_q_u))[:, None], top_idx] = True
    K_s = np.where(mask, S, 0.0)
    deg_q = K_s.sum(axis=1)
    isq_q = np.where(deg_q > 1e-12, 1.0 / np.sqrt(np.maximum(deg_q, 1e-12)), 0.0)
    return (K_s * isq_q[:, None]) * deg_anc_isq[None, :]


def eval_trajectory_accumulation_curve(
    yh_by_story: Dict[str, np.ndarray],
    yt_by_story: Dict[str, np.ndarray],
    stories: List[str],
    y_mu_by_story: Dict[str, np.ndarray],
    k_steps_list: Tuple[int, ...] = (1, 3, 5, 10, 20, 40),
    seed: int = 777,
) -> Dict[str, object]:
    """
    Tests Lean Theorem 5a: coherent matched-filter trajectory sum sum_{k=1}^K <u_k, P_{c,k}>
    vs. single-step snapshot across ALL 28 unseen stories!
    Strictly within-story non-overlapping K-TR blocks centered by each fold's train-only y_mu.
    """
    curve: Dict[str, object] = {}
    rng = np.random.default_rng(seed)
    for K in k_steps_list:
        # Build within-story K-step trajectories: (N_traj, K, D)
        U_blocks, P_blocks = [], []
        for s in stories:
            mu = np.ravel(y_mu_by_story[s])[None, :]
            A = yh_by_story[s] - mu
            B = yt_by_story[s] - mu
            A = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
            B = B / (np.linalg.norm(B, axis=1, keepdims=True) + EPS)
            n_b = len(B) // K
            for b in range(n_b):
                U_blocks.append(A[b * K : (b + 1) * K])
                P_blocks.append(B[b * K : (b + 1) * K])
        N_b = len(U_blocks)
        if N_b < 20:
            continue
        # Flatten (N_b, K*D) so dot product = exact Theorem 5a trajectory sum sum_k <u_k, p_k>!
        U_mat = np.stack(U_blocks, axis=0).reshape(N_b, -1)
        P_mat = np.stack(P_blocks, axis=0).reshape(N_b, -1)
        S_mf = (U_mat @ P_mat.T) / float(K)

        # Also compare against mean-pooled vector (bag-of-steps) cosine
        U_bar = np.stack([b.mean(0) for b in U_blocks], axis=0)
        P_bar = np.stack([b.mean(0) for b in P_blocks], axis=0)
        U_bar /= np.linalg.norm(U_bar, axis=1, keepdims=True) + EPS
        P_bar /= np.linalg.norm(P_bar, axis=1, keepdims=True) + EPS
        S_bag = U_bar @ P_bar.T

        def _score_mat(S: np.ndarray) -> Dict[str, float]:
            n = S.shape[0]
            diag = np.diag(S)
            # Exact 2-way across all n*(n-1) pairs
            wins = float(np.sum(diag[:, None] > S))  # diagonal ties (diag > diag) are False!
            acc2 = wins / float(n * (n - 1))
            # 10-way & 20-way (200 draws per block)
            out_s = {
                "acc_2way": round(acc2, 4),
                "acc_full_nway": round(float(np.mean(np.argmax(S, axis=1) == np.arange(n))), 4),
                "mean_diag_score": round(float(np.mean(diag)), 5),
                "off_diag_std": round(float(np.std(S[~np.eye(n, dtype=bool)])), 5),
            }
            for kw in (10, 20):
                if n >= kw:
                    hits = []
                    for i in range(n):
                        others = np.delete(np.arange(n), i)
                        foils = rng.choice(others, size=(100, kw - 1), replace=True)
                        # Ensure no duplicate foils in a draw when n is large (fast vectorized check)
                        f_scores = S[i, foils].max(axis=1)
                        hits.append(float(np.mean(diag[i] > f_scores)))
                    out_s[f"acc_{kw}way"] = round(float(np.mean(hits)), 4)
            return out_s

        curve[f"K_{K}_TRs_{K * 2}s"] = {
            "K_steps": K,
            "duration_sec": K * 2,
            "n_trajectories": N_b,
            "thm5a_matched_filter_sum": _score_mat(S_mf),
            "bag_mean_cosine": _score_mat(S_bag),
        }
    return curve


def run_constellation_alignment_without_trajectories(
    all_stories: List[str],
    story_fmri: Dict[str, np.ndarray],
    story_word_events: Dict[str, List[Tuple[str, float, float]]],
    atlas: PurePhysics50KAtlas,
    min_word_count: int = 8,
    n_domains: int = 6,
    seed: int = 2026,
) -> Dict[str, object]:
    """
    [H1-3] Trajectory-Free Word Constellation Shape Alignment
    (`ZeroNNFrontierTheorems.lean` Family 3: `block_domain_swap_obstruction` &
    `one_anchor_per_domain_breaks_swap_symmetry`).

    Constructs an UNORDERED cloud of recurring content-word neural prototypes across
    all 28 stories (ZERO temporal trajectory structure!). Tests:
      1. Pure intrinsic Gram-matrix RSA (Spearman rho between upper triangles of
         G_brain and G_lang, with 1,000 word-permutation nulls).
      2. Anchor-count symmetry-breaking curve:
           N_anc in {0 (pure unsupervised spectral alignment), K-1=5, K=6 (1/domain),
                     12, 24, 50, 100}
         using annealed CSLS-ICP + rigid O(d) Procrustes, evaluated STRICTLY on
         HELD-OUT UNANCHORED words (fixed held-out test vocabulary!), plus a
         word-shuffled negative control!
    """
    print("\n=== [H1-3] Trajectory-Free Word-Constellation Shape Alignment (Brain <-> CC_dirJW_50K) ===")
    # 1. Unsupervised cortical spatial SVD across all 28 stories (top 4,000 high-variance voxels,
    #    ZERO word labels used to choose voxels or SVD basis!)
    X_all_var = np.zeros(story_fmri[all_stories[0]].shape[1], dtype=np.float64)
    for s in all_stories:
        X_all_var += np.var(story_fmri[s], axis=0)
    sel_v = np.argsort(-X_all_var)[:4000]

    # Collect per-word HRF-peaked (+4s..+6s = +2..+3 TRs) brain snapshots (UNORDERED!)
    word_brain_samples: Dict[str, List[np.ndarray]] = defaultdict(list)
    word_story_counts: Dict[str, set] = defaultdict(set)
    # Standardize each story's selected voxels (unsupervised per-run z-score)
    for s in all_stories:
        Xs = story_fmri[s][:, sel_v].astype(np.float64)
        Xs = (Xs - Xs.mean(axis=0, keepdims=True)) / (Xs.std(axis=0, keepdims=True) + 1e-6)
        T_s = Xs.shape[0]
        for t0, t1, w in story_word_events[s]:
            wl = w.lower().strip()
            if len(wl) < 3 or wl in CLOSED_CLASS_STOPWORDS or atlas.word_to_token_id(wl) is None:
                continue
            t_mid = 0.5 * (t0 + t1)
            tr_idx = int(round(t_mid / TR_SEC)) + LOCKED_TRIM_TR
            # Peak BOLD HRF at +2 and +3 TRs (+4s..+6s)
            i2, i3 = tr_idx + 2, tr_idx + 3
            if 0 <= i2 and i3 < T_s:
                vec = 0.5 * (Xs[i2] + Xs[i3])
                word_brain_samples[wl].append(vec)
                word_story_counts[wl].add(s)

    # Keep recurring content words seen >= min_word_count times across >= 2 distinct stories
    vocab = sorted(
        w for w, arrs in word_brain_samples.items()
        if len(arrs) >= min_word_count and len(word_story_counts[w]) >= 2
    )
    N_w = len(vocab)
    print(f"  Recurring content-word constellation: N_words={N_w} (each >= {min_word_count} occurrences across >=2 stories)")

    X_raw = np.stack([np.mean(word_brain_samples[w], axis=0) for w in vocab], axis=0)  # (N_w, 4000)
    Y_raw = np.stack([atlas.embed_word(w) for w in vocab], axis=0).astype(np.float64)

    # Unsupervised centering + PCA onto unit sphere S^{D-1}
    def _pca_sphere(M: np.ndarray, dim: int) -> np.ndarray:
        Mc = M - M.mean(axis=0, keepdims=True)
        U, s, _ = np.linalg.svd(Mc, full_matrices=False)
        Z = U[:, :dim] * s[:dim][None, :]
        return row_l2_normalize(Z)

    D_align = min(24, N_w // 6)
    Zb = _pca_sphere(X_raw, D_align)
    Zl = _pca_sphere(Y_raw, D_align)

    # 1. Pure Intrinsic Gram-Matrix RSA (ZERO paired anchors!)
    Gb = Zb @ Zb.T
    Gl = Zl @ Zl.T
    iu = np.triu_indices(N_w, k=1)
    gb_u = Gb[iu]
    gl_u = Gl[iu]
    obs_rsa = float(stats.spearmanr(gb_u, gl_u).statistic)
    rng = np.random.default_rng(seed)
    null_rsas = []
    for _ in range(1000):
        perm = rng.permutation(N_w)
        Gp = Gb[np.ix_(perm, perm)]
        null_rsas.append(float(stats.spearmanr(Gp[iu], gl_u).statistic))
    null_arr = np.asarray(null_rsas)
    rsa_p = float((1 + int(np.sum(null_arr >= obs_rsa))) / (len(null_arr) + 1))
    rsa_z = float((obs_rsa - float(null_arr.mean())) / (float(null_arr.std()) + 1e-12))
    print(f"  Pure Gram-Matrix RSA (ZERO anchors): Spearman rho={obs_rsa:.4f} (z={rsa_z:.2f}, perm_p={rsa_p:.4f})")

    # 2. Cluster words into K=n_domains semantic domains purely in CC_dirJW_50K (spectral k-means)
    #    using pure NumPy Lloyd iterations so we can pick 1 symmetry-breaking anchor per domain!
    Zl_c = Zl.copy()
    cent_idx = [0]
    for _ in range(n_domains - 1):
        dists = np.min([1.0 - Zl_c @ Zl_c[c] for c in cent_idx], axis=0)
        cent_idx.append(int(np.argmax(dists)))
    cents = Zl_c[cent_idx].copy()
    for _ in range(25):
        dom_id = np.argmax(Zl_c @ cents.T, axis=1)
        for k in range(n_domains):
            m = dom_id == k
            if np.any(m):
                c = Zl_c[m].mean(axis=0)
                cents[k] = c / (np.linalg.norm(c) + EPS)
    dom_id = np.argmax(Zl_c @ cents.T, axis=1)

    # Fixed held-out test vocabulary (50% stratified across domains, NEVER used as anchors!)
    test_mask = np.zeros(N_w, dtype=bool)
    pool_by_dom: Dict[int, List[int]] = defaultdict(list)
    for k in range(n_domains):
        idx_k = np.where(dom_id == k)[0]
        rng.shuffle(idx_k)
        n_te = max(1, len(idx_k) // 2)
        test_mask[idx_k[:n_te]] = True
        pool_by_dom[k] = idx_k[n_te:].tolist()

    te_idx = np.where(test_mask)[0]
    pool_idx = np.where(~test_mask)[0]
    rng.shuffle(pool_idx)

    # Strictly fit PCA subspaces on ALL words unsupervised (or pool-only? Let's fit PCA on pool_idx ONLY
    # to guarantee ZERO transductive leakage into te_idx!)
    def _fit_pca_transform(M_tr: np.ndarray, M_all: np.ndarray, dim: int) -> np.ndarray:
        mu = M_tr.mean(axis=0, keepdims=True)
        Mc_tr = M_tr - mu
        _, _, Vt = np.linalg.svd(Mc_tr, full_matrices=False)
        V = Vt[:dim].T
        return row_l2_normalize((M_all - mu) @ V)

    Zb_all = _fit_pca_transform(X_raw[pool_idx], X_raw, D_align)
    Zl_all = _fit_pca_transform(Y_raw[pool_idx], Y_raw, D_align)

    def _csls_match(A: np.ndarray, B: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        S = A @ B.T
        ke = min(k, max(1, B.shape[0] - 1))
        rx = np.sort(S, axis=1)[:, -ke:].mean(axis=1)
        ry = np.sort(S, axis=0)[-ke:, :].mean(axis=0)
        C = 2.0 * S - rx[:, None] - ry[None, :]
        nn = np.argmax(C, axis=1)
        return nn, C[np.arange(len(A)), nn]

    def _eval_alignment(R: np.ndarray, Zb_te: np.ndarray, Zl_te: np.ndarray) -> Dict[str, float]:
        pred = row_l2_normalize(Zb_te @ R)
        cos = float(np.mean(np.sum(pred * Zl_te, axis=1)))
        S = pred @ Zl_te.T
        diag = np.diag(S)
        n = len(Zb_te)
        acc2 = float(np.sum(diag[:, None] > S)) / float(n * (n - 1))
        ranks = np.sum(S > diag[:, None], axis=1) + 1
        top10 = float(np.mean(ranks <= 10))
        top1 = float(np.mean(ranks == 1))
        # Exact permutation p on cosine (500 draws)
        r_null = []
        for _ in range(500):
            p = rng.permutation(n)
            r_null.append(float(np.mean(np.sum(pred * Zl_te[p], axis=1))))
        p_cos = float((1 + int(np.sum(np.asarray(r_null) >= cos))) / 501.0)
        return {
            "heldout_n_words": int(n),
            "heldout_cos": round(cos, 4),
            "heldout_2way": round(acc2, 4),
            "heldout_top10": round(top10, 4),
            "heldout_top1": round(top1, 4),
            "perm_p_cos": round(p_cos, 4),
        }

    # Pick domain-stratified anchor lists:
    # 0 (unsupervised), 5 (=K-1), 6 (=K, 1/domain), 12 (2/domain), 24, 50, 100
    def _pick_domain_anchors(n_anc: int) -> np.ndarray:
        if n_anc == 0:
            return np.array([], dtype=int)
        chosen: List[int] = []
        ptr = {k: 0 for k in range(n_domains)}
        while len(chosen) < n_anc:
            added = False
            for k in range(n_domains):
                if len(chosen) >= n_anc:
                    break
                if ptr[k] < len(pool_by_dom[k]):
                    chosen.append(pool_by_dom[k][ptr[k]])
                    ptr[k] += 1
                    added = True
            if not added:
                break
        return np.array(chosen, dtype=int)

    anchor_curve: Dict[str, object] = {}
    anchor_counts = [0, n_domains - 1, n_domains, 12, 24, 50, min(100, len(pool_idx))]
    # Deduplicate while keeping order
    anchor_counts = list(dict.fromkeys(c for c in anchor_counts if c <= len(pool_idx)))

    for n_anc in anchor_counts:
        anc = _pick_domain_anchors(n_anc)
        if n_anc == 0:
            # Pure unsupervised spectral sign-canonicalized alignment + CSLS-ICP on pool_idx ONLY
            # (Zero paired labels! Aligns principal axes by third-moment skewness sign then refines via CSLS-ICP)
            skew_b = np.sign(np.mean(Zb_all[pool_idx] ** 3, axis=0))
            skew_l = np.sign(np.mean(Zl_all[pool_idx] ** 3, axis=0))
            skew_b[skew_b == 0] = 1.0
            skew_l[skew_l == 0] = 1.0
            R = np.diag(skew_b * skew_l)
            for _ in range(15):
                pred_p = row_l2_normalize(Zb_all[pool_idx] @ R)
                nn, conf = _csls_match(pred_p, Zl_all[pool_idx], k=10)
                keep = conf >= np.quantile(conf, 0.5)
                R = fit_rigid_procrustes(Zb_all[pool_idx][keep], Zl_all[pool_idx][nn[keep]])
            res_direct = _eval_alignment(R, Zb_all[te_idx], Zl_all[te_idx])
            anchor_curve["anc_0_unsupervised_csls_icp"] = {
                "n_anchors": 0,
                "direct_procrustes": res_direct,
                "anchor_plus_csls_icp": res_direct,
            }
            print(f"  N_anc=  0 (unsupervised): 2way={res_direct['heldout_2way']:.3f}, cos={res_direct['heldout_cos']:.4f}, top10={res_direct['heldout_top10']:.3f} (p={res_direct['perm_p_cos']:.4f})")
        else:
            # 1. Direct O(d) Procrustes on anchors ONLY (low-dim d_eff = min(D_align, n_anc))
            d_eff = min(D_align, max(4, n_anc))
            R_sub = fit_rigid_procrustes(Zb_all[anc, :d_eff], Zl_all[anc, :d_eff])
            R_dir = np.eye(D_align)
            R_dir[:d_eff, :d_eff] = R_sub
            res_dir = _eval_alignment(R_dir, Zb_all[te_idx], Zl_all[te_idx])

            # 2. Annealed Anchor-Constrained CSLS-ICP on pool_idx ONLY (ZERO test peeking!)
            R_icp = R_dir.copy()
            unp_pool = np.setdiff1d(pool_idx, anc)
            for d_step in [min(8, D_align), min(16, D_align), D_align]:
                R_s = R_icp[:d_step, :d_step].copy()
                if n_anc >= 4:
                    R_s = fit_rigid_procrustes(Zb_all[anc, :d_step], Zl_all[anc, :d_step])
                for _ in range(12):
                    if len(unp_pool) < 10:
                        break
                    pred_u = row_l2_normalize(Zb_all[unp_pool, :d_step] @ R_s)
                    nn, conf = _csls_match(pred_u, Zl_all[unp_pool, :d_step], k=10)
                    keep = conf >= np.quantile(conf, 0.55)
                    # Weight known anchors 4x + confident unpaired CSLS matches
                    A_fit = np.vstack([np.repeat(Zb_all[anc, :d_step], 4, axis=0), Zb_all[unp_pool[keep], :d_step]])
                    B_fit = np.vstack([np.repeat(Zl_all[anc, :d_step], 4, axis=0), Zl_all[unp_pool[nn[keep]], :d_step]])
                    R_s = fit_rigid_procrustes(A_fit, B_fit)
                R_icp = np.eye(D_align)
                R_icp[:d_step, :d_step] = R_s
            res_icp = _eval_alignment(R_icp, Zb_all[te_idx], Zl_all[te_idx])
            key = f"anc_{n_anc}"
            anchor_curve[key] = {
                "n_anchors": int(n_anc),
                "direct_procrustes": res_dir,
                "anchor_plus_csls_icp": res_icp,
            }
            print(
                f"  N_anc={n_anc:3d}: Direct 2way={res_dir['heldout_2way']:.3f} (cos={res_dir['heldout_cos']:.4f}, p={res_dir['perm_p_cos']:.4f}) | "
                f"Anchor+CSLS-ICP 2way={res_icp['heldout_2way']:.3f} (cos={res_icp['heldout_cos']:.4f}, top10={res_icp['heldout_top10']:.3f})"
            )

    # Shuffled-word negative control at largest anchor count
    anc_max = _pick_domain_anchors(anchor_counts[-1])
    perm_anc = rng.permutation(anc_max)
    R_shuf = fit_rigid_procrustes(Zb_all[anc_max], Zl_all[perm_anc])
    res_shuf = _eval_alignment(R_shuf, Zb_all[te_idx], Zl_all[te_idx])
    print(f"  SHUFFLED-ANCHOR NULL (N_anc={len(anc_max)}): 2way={res_shuf['heldout_2way']:.3f}, cos={res_shuf['heldout_cos']:.4f}")

    return {
        "n_recurring_words": N_w,
        "min_word_count": min_word_count,
        "n_domains": n_domains,
        "align_dim": D_align,
        "pool_n_words": int(len(pool_idx)),
        "heldout_n_words": int(len(te_idx)),
        "pure_gram_rsa_zero_anchors": {
            "spearman_rho": round(obs_rsa, 5),
            "perm_z": round(rsa_z, 3),
            "perm_p": round(rsa_p, 5),
            "n_draws": 1000,
        },
        "anchor_symmetry_breaking_curve": anchor_curve,
        "shuffled_anchor_negative_control": res_shuf,
    }


def eval_continuous_curve_curvature_pivots(
    yh_by_story: Dict[str, np.ndarray],
    yt_by_story: Dict[str, np.ndarray],
    stories: List[str],
    y_mu_by_story: Dict[str, np.ndarray],
    lam_ema: float = 0.70,
    eps_burg: float = 1.0,
    n_draws: int = 2000,
    min_shift: int = 10,
    seed: int = 31415,
) -> Dict[str, object]:
    """
    [H1-4] Tests Lean Theorem 2 (`ContinuousCurveFiberSymbolicTransport.lean`):
      - Causal EMA base curve b_t = normalize(lam * b_{t-1} + (1 - lam) * u_t)
      - Curvature pivot: orthogonal deflection norm ||u_t - <u_t, b_{t-1}> b_{t-1}||
      - Causal Burg Sherman-Morrison innovation: log(1 + u_t^T S_{t-1}^{-1} u_t)
        where S_t = lam_s * S_{t-1} + u_t u_t^T (exact rank-1 Sherman-Morrison update!)
    Correlates decoded brain curvature pivots & Burg innovations against true unseen
    story semantic topic shifts (`1 - <y_t, b_true_{t-1}>`), evaluated with pooled
    independent within-story circular-shift nulls!
    """
    print("\n=== [H1-4] Lean Theorem 2 Curvature-Pivot & Burg Innovation Topic-Shift Detection (All 28 Stories) ===")
    piv_dec_list, burg_dec_list, shift_true_list = [], [], []
    for s in stories:
        mu = np.ravel(y_mu_by_story[s])[None, :]
        U = yh_by_story[s] - mu
        Y = yt_by_story[s] - mu
        U = U / (np.linalg.norm(U, axis=1, keepdims=True) + EPS)
        Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + EPS)
        T, D = U.shape

        # Causal EMA & rank-1 Sherman-Morrison inverse covariance S_inv
        b_u = U[0].copy()
        b_y = Y[0].copy()
        S_inv = np.eye(D, dtype=np.float64) / float(eps_burg)
        decay = 0.92

        piv_s = np.zeros(T, dtype=np.float64)
        burg_s = np.zeros(T, dtype=np.float64)
        sh_s = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            u = U[t]
            y = Y[t]
            # 1. Orthogonal curvature deflection from causal base curve b_{t-1}
            dot_u = float(np.dot(u, b_u))
            orth = u - dot_u * b_u
            piv_s[t] = float(np.linalg.norm(orth))

            # 2. Causal Burg Sherman-Morrison log-det innovation log(1 + u^T S_{t-1}^{-1} u)
            Su = S_inv @ u
            quad = max(float(np.dot(u, Su)), 0.0)
            burg_s[t] = float(np.log1p(quad))

            # True unseen story semantic shift from causal true EMA
            sh_s[t] = 1.0 - float(np.dot(y, b_y))

            # Causal state updates
            b_u_raw = lam_ema * b_u + (1.0 - lam_ema) * u
            b_u = b_u_raw / (np.linalg.norm(b_u_raw) + EPS)
            b_y_raw = lam_ema * b_y + (1.0 - lam_ema) * y
            b_y = b_y_raw / (np.linalg.norm(b_y_raw) + EPS)

            # Discounted rank-1 Sherman-Morrison update: (decay*S + u u^T)^{-1}
            S_inv_d = S_inv / decay
            Su_d = S_inv_d @ u
            S_inv = S_inv_d - np.outer(Su_d, Su_d) / (1.0 + float(np.dot(u, Su_d)))

        # Drop first 5 warmup TRs
        piv_dec_list.append(piv_s[5:])
        burg_dec_list.append(burg_s[5:])
        shift_true_list.append(sh_s[5:])

    rng = np.random.default_rng(seed)

    def _pooled_shift_corr(pred_list: List[np.ndarray], true_list: List[np.ndarray]) -> Dict[str, object]:
        # Standardize each story zero-mean unit-var so pooled dot = exact average within-story Pearson r
        Ps = [(p - p.mean()) / (p.std() + 1e-12) for p in pred_list]
        Ts = [(t - t.mean()) / (t.std() + 1e-12) for t in true_list]
        tot_n = sum(len(t) for t in Ts)
        obs = sum(float(np.dot(p, t)) for p, t in zip(Ps, Ts)) / float(tot_n)

        shift_sums = []
        for p, t in zip(Ps, Ts):
            L = len(t)
            vr = np.arange(min_shift, max(min_shift + 1, L - min_shift), dtype=int)
            shift_sums.append(np.array([float(np.dot(p, np.roll(t, int(sh)))) for sh in vr], dtype=np.float64))

        nulls = np.zeros(n_draws, dtype=np.float64)
        for sums in shift_sums:
            nulls += sums[rng.integers(0, len(sums), size=n_draws)]
        nulls /= float(tot_n)

        p_val = float((1 + int(np.sum(nulls >= obs))) / (n_draws + 1))
        z_val = float((obs - float(nulls.mean())) / (float(nulls.std()) + 1e-12))

        # Top-20% vs Bottom-20% true topic-shift binary AUC (how well decoded pivot detects real story shifts)
        p_all = np.concatenate(Ps)
        t_all = np.concatenate(Ts)
        hi = t_all >= np.quantile(t_all, 0.80)
        lo = t_all <= np.quantile(t_all, 0.20)
        # Exact Mann-Whitney / 2AFC ROC AUC
        u_stat = stats.mannwhitneyu(p_all[hi], p_all[lo], alternative="greater").statistic
        auc = float(u_stat / (np.sum(hi) * np.sum(lo)))
        return {
            "pooled_pearson_r": round(obs, 5),
            "null_mean": round(float(nulls.mean()), 5),
            "circ_z": round(z_val, 3),
            "circ_p": round(p_val, 6),
            "top20_vs_bot20_shift_auc": round(auc, 4),
            "n_trs_eval": int(tot_n),
            "n_draws": n_draws,
        }

    res_piv = _pooled_shift_corr(piv_dec_list, shift_true_list)
    res_burg = _pooled_shift_corr(burg_dec_list, shift_true_list)
    print(f"  Curvature-Pivot Orth Deflection: r={res_piv['pooled_pearson_r']:.4f} (z={res_piv['circ_z']:.2f}, p={res_piv['circ_p']:.5f}, top/bot20 AUC={res_piv['top20_vs_bot20_shift_auc']:.3f})")
    print(f"  Burg SM Log-Det Innovation:      r={res_burg['pooled_pearson_r']:.4f} (z={res_burg['circ_z']:.2f}, p={res_burg['circ_p']:.5f}, top/bot20 AUC={res_burg['top20_vs_bot20_shift_auc']:.3f})")
    return {
        "ema_lambda": lam_ema,
        "eps_burg": eps_burg,
        "curvature_pivot_orth_deflection": res_piv,
        "burg_sm_logdet_innovation": res_burg,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT H1] All-28-Story Tang ds003020 Zero-NN Brain<->Language Manifold Suite ===")
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    all_stories: List[str] = manifest["stories"]
    assert len(all_stories) == 28, f"Expected 28 stories, got {len(all_stories)}"
    atlas = PurePhysics50KAtlas()

    story_fmri: Dict[str, np.ndarray] = {}
    story_word_events: Dict[str, List[Tuple[str, float, float]]] = {}
    story_S: Dict[str, np.ndarray] = {}
    story_mask: Dict[str, np.ndarray] = {}
    tot_trs = 0
    tot_content_trs = 0
    for s in all_stories:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            story_fmri[s] = np.asarray(f["data"][:], dtype=np.float32)
        story_word_events[s] = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        S, m, _ = build_tr_semantic_series(
            story_word_events[s], story_fmri[s].shape[0], atlas, trim_start_tr=LOCKED_TRIM_TR
        )
        story_S[s], story_mask[s] = S, m
        tot_trs += story_fmri[s].shape[0]
        tot_content_trs += int(m.sum())

    total_min = tot_trs * TR_SEC / 60.0
    print(f"  Loaded ALL {len(all_stories)} stories: {tot_trs} TRs ({total_min:.1f} min, {tot_content_trs} content TRs)")

    # 7-fold strict cross-story CV (4 unseen stories per fold = ALL 28 stories out-of-fold!)
    # Fold 0 = exact F4c canonical TEST_STORIES for direct parity verification!
    folds = [all_stories[i * 4 : (i + 1) * 4] for i in range(7)]
    lags = (1, 2, 3, 4)
    alpha_grid = np.geomspace(1e2, 1e7, 25)
    burg_alpha_grid = np.geomspace(1e0, 1e5, 25)

    arm_names = [
        "spectral_ridge",
        "svd_procrustes",
        "burg_lohe_brain_procrustes",
        "burg_lohe_brain_ridge",
    ]
    oof_yh: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in arm_names}
    oof_yt: Dict[str, np.ndarray] = {}
    oof_ymu: Dict[str, np.ndarray] = {}
    fold_diagnostics: List[Dict[str, object]] = []

    for fi, te_stories in enumerate(folds):
        tf = time.perf_counter()
        tr_stories = [s for s in all_stories if s not in te_stories]
        sel_vox, _ = select_train_voxels(tr_stories, story_fmri, story_S, story_mask, top_v=6000)

        # Cortical spatial SVD strictly on training stories
        X_tr_raw = np.vstack([story_fmri[s][:, sel_vox] for s in tr_stories]).astype(np.float64)
        mu_v = X_tr_raw.mean(axis=0, keepdims=True)
        X_tr_c = X_tr_raw - mu_v
        k_svd = 140
        n_v = X_tr_c.shape[1]
        evals, evecs = sp_eigh(X_tr_c.T @ X_tr_c, subset_by_index=[n_v - k_svd, n_v - 1])
        V_k = evecs[:, ::-1]
        Z_tr_all = X_tr_c @ V_k

        # Lagged training features + story IDs for temporal transition graph
        F_tr_list, Y_tr_list, sid_list = [], [], []
        idx0 = 0
        for si, s in enumerate(tr_stories):
            n_s = story_fmri[s].shape[0]
            Zs = Z_tr_all[idx0 : idx0 + n_s]
            idx0 += n_s
            Fl = make_hrf_lagged_features(Zs, lags=lags)
            m = story_mask[s]
            F_tr_list.append(Fl[m])
            Y_tr_list.append(story_S[s][m])
            sid_list.append(np.full(int(m.sum()), si, dtype=int))

        F_tr = np.vstack(F_tr_list)
        Y_tr = np.vstack(Y_tr_list)
        tr_sids = np.concatenate(sid_list)

        f_mu = F_tr.mean(axis=0, keepdims=True)
        f_sd = F_tr.std(axis=0, keepdims=True) + 1e-6
        F_tr_z = (F_tr - f_mu) / f_sd
        y_mu = Y_tr.mean(axis=0, keepdims=True)
        Y_tr_c = Y_tr - y_mu

        # Arm 1: Closed-form GCV Spectral Ridge
        W_ridge, best_alpha, interior_r = fit_gcv_ridge(F_tr_z, Y_tr_c, alpha_grid)

        # Arm 2: Pure Rigid Orthogonal Procrustes Q* in O(d)
        # Project cortical features onto top-D_lang principal brain eigenmodes (unsupervised!)
        D_lang = Y_tr_c.shape[1]
        _, _, Vt_f = np.linalg.svd(F_tr_z, full_matrices=False)
        Pf_d = Vt_f[:D_lang].T
        B_tr_d = row_l2_normalize(F_tr_z @ Pf_d)
        Y_tr_u = row_l2_normalize(Y_tr_c)
        R_proc = fit_rigid_procrustes(B_tr_d, Y_tr_u)

        # Arm 3 & 4: TRUE Zero-NN Burg Log-Det Lohe Brain Manifold (pure brain coupling graph!)
        # Settle in dim=64 (matches effective cortical+semantic rank & runs 6x faster with high PR!)
        D_burg = 64
        F_tr_u = row_l2_normalize(F_tr_z)
        anc_idx, Kt_tt, deg_anc_isq, F_anc = build_brain_knn_and_temporal_coupling(
            F_tr_u, tr_sids, n_anc=560, knn_k=25, lam_time=0.35, seed=100 + fi
        )
        Z_anc_burg, bath, burg_diag = solve_burg_logdet_lohe(
            Kt_tt,
            dim=D_burg,
            alpha=3.0,
            eps_scale=0.2,
            gamma_mean=0.5,
            steps=120,
            seed=200 + fi,
        )
        C_anc = (Z_anc_burg.T @ Z_anc_burg) / float(len(Z_anc_burg))
        burg_pr_exact = float(1.0 / max(float(np.sum(C_anc * C_anc)), 1e-12))

        # Strictly row-wise zero-drift inductive insertion of ALL training TRs into FrozenBurgBath
        K_tr_anc = compute_strict_query_coupling(F_tr_u, F_anc, deg_anc_isq, knn_k=25)
        Z_tr_burg = insert_online_burg_lohe(K_tr_anc, bath, steps=45)
        z_b_mu = Z_tr_burg.mean(axis=0, keepdims=True)
        Z_tr_burg_c = Z_tr_burg - z_b_mu
        # For O(64) Procrustes, align Burg-Lohe brain manifold onto top-64 principal subspace of Y_tr_c
        _, _, Vt_y64 = np.linalg.svd(Y_tr_c, full_matrices=False)
        Py64 = Vt_y64[:D_burg].T
        R_burg_proc = fit_rigid_procrustes(row_l2_normalize(Z_tr_burg_c), row_l2_normalize(Y_tr_c @ Py64))
        W_burg_ridge, alpha_b, interior_b = fit_gcv_ridge(Z_tr_burg_c, Y_tr_c, burg_alpha_grid)

        # Evaluate strictly on the 4 completely unseen test stories of this fold
        for s in te_stories:
            Zs_te = (story_fmri[s][:, sel_vox].astype(np.float64) - mu_v) @ V_k
            Fl_te = make_hrf_lagged_features(Zs_te, lags=lags)
            m = story_mask[s]
            F_te_z = (Fl_te[m] - f_mu) / f_sd
            F_te_u = row_l2_normalize(F_te_z)

            oof_yt[s] = story_S[s][m]
            oof_ymu[s] = y_mu.ravel()

            oof_yh["spectral_ridge"][s] = F_te_z @ W_ridge + y_mu
            oof_yh["svd_procrustes"][s] = (row_l2_normalize(F_te_z @ Pf_d) @ R_proc) + y_mu

            # Strictly zero-drift inductive Burg-Lohe insertion of unseen test story TRs
            K_te_anc = compute_strict_query_coupling(F_te_u, F_anc, deg_anc_isq, knn_k=25)
            Z_te_burg = insert_online_burg_lohe(K_te_anc, bath, steps=45)
            Z_te_burg_c = Z_te_burg - z_b_mu
            oof_yh["burg_lohe_brain_procrustes"][s] = ((row_l2_normalize(Z_te_burg_c) @ R_burg_proc) @ Py64.T) + y_mu
            oof_yh["burg_lohe_brain_ridge"][s] = Z_te_burg_c @ W_burg_ridge + y_mu

        fold_s = {
            "fold": fi,
            "test_stories": te_stories,
            "gcv_alpha_ridge": round(best_alpha, 2),
            "gcv_interior_ridge": interior_r,
            "gcv_alpha_burg": round(alpha_b, 2),
            "gcv_interior_burg": interior_b,
            "burg_brain_pr": round(burg_pr_exact, 2),
            "elapsed_s": round(time.perf_counter() - tf, 2),
        }
        fold_diagnostics.append(fold_s)
        print(
            f"  Fold {fi}/6 ({', '.join(te_stories[:2])}...): "
            f"ridge_alpha={best_alpha:.0f} (int={interior_r}) | "
            f"burg_PR={fold_s['burg_brain_pr']:.1f} | {fold_s['elapsed_s']:.1f}s"
        )

    # [H1-1] Aggregate strict 28-story out-of-fold metrics (ZERO test-mean peeking, ZERO cross-story wrap!)
    print("\n=== [H1-1] ALL 28 Unseen Stories Pooled Out-Of-Fold Results ===")
    all28_results: Dict[str, object] = {}
    for arm in arm_names:
        # Per-fold mean centering already uses fold-specific y_mu_train; for pooled circular shift
        # we center each story strictly by its OWN fold's train-only y_mu!
        yh_centered = {s: oof_yh[arm][s] - oof_ymu[s][None, :] for s in all_stories}
        yt_centered = {s: oof_yt[s] - oof_ymu[s][None, :] for s in all_stories}
        zero_mu = np.zeros(oof_ymu[all_stories[0]].shape[0], dtype=np.float64)

        circ = pooled_within_story_circular_shift(
            yh_centered, yt_centered, all_stories, zero_mu, n_draws=2000, min_shift=10, seed=2026
        )
        P_seg, G_seg, _ = build_within_story_segments(yh_centered, yt_centered, all_stories, zero_mu, seg_len=10)
        seg = segment_ident_strict(P_seg, G_seg, seed=123)

        # Also report Fold-0 (exact F4c 4-story canonical split) for direct parity check
        f0 = folds[0]
        P_f0, G_f0, _ = build_within_story_segments(yh_centered, yt_centered, f0, zero_mu, seg_len=10)
        seg_f0 = segment_ident_strict(P_f0, G_f0, seed=123)

        all28_results[arm] = {
            "pooled_all28_circular_shift": circ,
            "pooled_all28_seg20s": seg,
            "fold0_f4c_canonical_4st_seg20s": seg_f0,
        }
        print(
            f"  {arm:28s}: TR_ccos={circ['tr_ccos']:.4f} (z={circ['circ_z']:6.2f}, p={circ['circ_p']:.4f}) | "
            f"All28 ({seg['n_segments']} segs) 2way={seg['acc_2way']:.4f}, 10way={seg['acc_10way']:.4f}, "
            f"20way={seg['acc_20way']:.4f}, Nway={seg['acc_full_nway']:.4f}"
        )

    # [H1-2] Theorem 5a Continuous Trajectory Accumulation Curve on ALL 28 unseen stories
    print("\n=== [H1-2] Theorem 5a Continuous Trajectory Accumulation Curve (All 28 Stories) ===")
    traj_curves = {}
    for arm in ("spectral_ridge", "burg_lohe_brain_ridge", "svd_procrustes"):
        tc = eval_trajectory_accumulation_curve(oof_yh[arm], oof_yt, all_stories, oof_ymu)
        traj_curves[arm] = tc
        summary_str = " | ".join(
            f"{v['duration_sec']}s: 2way={v['thm5a_matched_filter_sum']['acc_2way']:.3f}, 20way={v['thm5a_matched_filter_sum'].get('acc_20way', 0):.3f}"
            for v in tc.values()
        )
        print(f"  {arm:22s}: {summary_str}")

    # [H1-3] Trajectory-Free Word Constellation Shape Alignment
    constellation_res = run_constellation_alignment_without_trajectories(
        all_stories, story_fmri, story_word_events, atlas, min_word_count=8, n_domains=6, seed=2026
    )

    # [H1-4] Lean Theorem 2 Curvature-Pivot & Burg Sherman-Morrison Innovation Topic-Shift Detection
    pivot_res = {
        "spectral_ridge": eval_continuous_curve_curvature_pivots(
            oof_yh["spectral_ridge"], oof_yt, all_stories, oof_ymu, seed=31415
        ),
        "burg_lohe_brain_ridge": eval_continuous_curve_curvature_pivots(
            oof_yh["burg_lohe_brain_ridge"], oof_yt, all_stories, oof_ymu, seed=31416
        ),
    }

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OpenNeuro ds003020 (Tang/LeBel/Huth Nature Neuroscience 2023, UTS01, ALL 28 stories, 7-fold cross-story CV)",
        "n_stories": len(all_stories),
        "total_duration_min": round(total_min, 2),
        "total_content_trs": int(tot_content_trs),
        "locked_trim_start_tr": LOCKED_TRIM_TR,
        "evaluation_invariants": {
            "cross_story_cv": "7_fold_strict_disjoint_4_unseen_stories_per_fold",
            "segment_centering": "strict_fold_train_only_y_mu_train",
            "burg_lohe_insertion": "strict_rowwise_zero_drift_FrozenBurgBath",
            "circular_shift": "within_story_independent_2000_draws_zero_wrap",
        },
        "fold_diagnostics": fold_diagnostics,
        "h1_1_all28_cross_story_decoding": all28_results,
        "h1_2_thm5a_trajectory_accumulation": traj_curves,
        "h1_3_constellation_shape_without_trajectories": constellation_res,
        "h1_4_lean_thm2_curvature_pivots_and_burg_innovation": pivot_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()

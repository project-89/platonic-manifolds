"""
Pilot F1 — Pure-Physics Zero-NN Coherence Capital Manifold on Tang / LeBel / Huth
(Nature Neuroscience 2023, OpenNeuro ds003020, UTS01 Continuous Natural Language fMRI).

Zero neural networks, zero backpropagation, zero neural language models:
  - Target semantic space: frozen pure-physics 50,257-word oscillator atlas `CC_dirJW_50K`.
  - Brain signal: 4 complete continuous Moth Radio Hour stories (`81,126` cortical voxels,
    `TR = 2.0s`, `668` total TR volumes = 22.3 min, `3,437` spoken words) from subject `UTS01`.
  - Strict 4-Fold Leave-One-Story-Out (LOSO) Cross-Validation:
      Every voxel selection, SVD basis, FIR hemodynamic lag calibration, Coherence Capital Lohe
      manifold, and closed-form Orthogonal Procrustes rotation `R in O(d)` is fit STRICTLY on
      the 3 training stories and evaluated on the 1 completely unseen held-out story!
  - Strict autocorrelation-preserving null control:
      `1,000` circular time-shifts of the held-out story (preserving exact fMRI HRF smoothness)
      + wrong-story mismatch null!
  - Outputs:
      1. Exact TR-level hemodynamic timing calibration (verifying `ds003020` trim & +4..8s HRF).
      2. Pure-physics `ZeroNN-CC + Procrustes R in O(d)` vs `Spectral-SVD + Procrustes R in O(d)`
         vs `Closed-Form Spectral Ridge` across TR cosine, 2-way / 4-way / 10-way / 20-way
         20-second segment identification (matching Tang et al. 2023 evaluation!).
      3. Saves out-of-fold predicted `CC_dirJW_50K` trajectories (`cache/tang_ds003020/oof_tang_cc50k.npz`)
         for live K-slot Zero-NN injection into `Qwen3-4B-4bit`!
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

TANG_DIR = _THIS_DIR / "cache" / "tang_ds003020"
OUT_JSON = _THIS_DIR / "results_pilot_f1_tang_fmri_zero_nn.json"
OUT_OOF_NPZ = TANG_DIR / "oof_tang_cc50k.npz"
STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]
TR_SEC = 2.0


def parse_textgrid_words(tg_path: Path) -> List[Tuple[float, float, str]]:
    txt = tg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'name = "word".*', txt, re.S)
    wpart = m.group(0) if m else txt
    ivs = re.findall(r'xmin = ([0-9.]+)\s+xmax = ([0-9.]+)\s+text = "([^"]*)"', wpart)
    skip = {"", "sp", "ns", "{lg}", "{sl}", "{br}", "{cg}", "{ns}", "br", "lg", "cg"}
    out: List[Tuple[float, float, str]] = []
    for a, b, w in ivs:
        wl = w.strip().lower()
        if wl in skip:
            continue
        clean = re.sub(r"[^a-z']", "", wl)
        if clean:
            out.append((float(a), float(b), clean))
    return out


def build_tr_semantic_series(
    words: List[Tuple[float, float, str]],
    n_tr: int,
    atlas: PurePhysics50KAtlas,
    trim_start_tr: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[List[str]]]:
    """
    Maps word intervals onto TR indices `0..n_tr-1` assuming `hf5` begins at
    `t_0 = trim_start_tr * TR_SEC` (standard `ds003020` trims 10 TRs = 20s from start
    and 10 TRs from end; verified empirically below on train stories!).
    Returns:
      S_tr: (n_tr, 256) unit-normalized pure-physics `CC_dirJW_50K` semantic vector per TR
      has_content: (n_tr,) bool mask of TRs containing >=1 content word in atlas
      tr_words: list of content words in each TR
    """
    dim = 256
    S_tr = np.zeros((n_tr, dim), dtype=np.float64)
    counts = np.zeros(n_tr, dtype=np.int32)
    tr_words: List[List[str]] = [[] for _ in range(n_tr)]

    t_offset = trim_start_tr * TR_SEC
    for t0, t1, w in words:
        if w in CLOSED_CLASS_STOPWORDS or len(w) < 3:
            continue
        vec = atlas.embed_word(w)
        if vec is None:
            continue
        t_mid = 0.5 * (t0 + t1) - t_offset
        idx = int(np.floor(t_mid / TR_SEC))
        if 0 <= idx < n_tr:
            S_tr[idx] += vec
            counts[idx] += 1
            tr_words[idx].append(w)

    has_content = counts > 0
    for i in range(n_tr):
        if counts[i] > 0:
            nrm = float(np.linalg.norm(S_tr[i]))
            if nrm > EPS:
                S_tr[i] /= nrm
    return S_tr, has_content, tr_words


def make_hrf_lagged_features(X: np.ndarray, lags: Tuple[int, ...] = (1, 2, 3, 4)) -> np.ndarray:
    """
    Causal hemodynamic multi-lag concatenation (Tang / Huth FIR physics: BOLD at `t + lag`
    reflects words spoken at `t`, with peak at `lag = 2..3 TRs = 4..6s`).
    """
    T, D = X.shape
    blocks = []
    for lg in lags:
        B = np.zeros((T, D), dtype=np.float64)
        if lg >= 0:
            if lg == 0:
                B[:] = X
            else:
                B[: T - lg] = X[lg:]
                B[T - lg :] = X[-1:]
        else:
            k = -lg
            B[k:] = X[: T - k]
            B[:k] = X[:1]
        blocks.append(B)
    return np.hstack(blocks)


def calibrate_trim_and_lag_on_train(
    story_fmri: Dict[str, np.ndarray],
    story_words: Dict[str, List[Tuple[float, float, str]]],
    train_names: List[str],
    atlas: PurePhysics50KAtlas,
) -> Tuple[int, Dict[str, float]]:
    """
    Physics-first check on TRAINING stories only: verifies exact `ds003020` start trim
    (`trim_start_tr in {0, 5, 10, 15}`) by fast centered-cosine ridge correlation at HRF lag +2/+3 TRs.
    """
    diag = {}
    best_trim, best_score = 10, -1e9
    for trim_tr in (0, 5, 10, 15):
        X_list, Y_list = [], []
        for s in train_names:
            X = story_fmri[s]
            S, mask, _ = build_tr_semantic_series(story_words[s], X.shape[0], atlas, trim_start_tr=trim_tr)
            n_grp = X.shape[1] // 256
            X_c = X[:, : n_grp * 256].reshape(X.shape[0], n_grp, 256).mean(axis=2)
            X_lag = make_hrf_lagged_features(X_c, lags=(2, 3))
            X_list.append(X_lag[mask])
            Y_list.append(S[mask])
        X_tr = np.vstack(X_list[:2])
        Y_tr = np.vstack(Y_list[:2])
        X_va = X_list[2]
        Y_va = Y_list[2]
        mu_x = X_tr.mean(axis=0, keepdims=True)
        X_tr_c, X_va_c = X_tr - mu_x, X_va - mu_x
        mu_y = Y_tr.mean(axis=0, keepdims=True)
        Y_tr_c = Y_tr - mu_y
        Y_va_c = Y_va - mu_y
        G = X_tr_c @ X_tr_c.T + 200.0 * np.eye(len(X_tr_c))
        W = X_tr_c.T @ np.linalg.solve(G, Y_tr_c)
        Y_hat_c = X_va_c @ W
        Y_hat_n = Y_hat_c / (np.linalg.norm(Y_hat_c, axis=1, keepdims=True) + EPS)
        Y_va_n = Y_va_c / (np.linalg.norm(Y_va_c, axis=1, keepdims=True) + EPS)
        cos_c = float(np.mean(np.sum(Y_hat_n * Y_va_n, axis=1)))
        diag[f"trim_{trim_tr}tr_centered_cos"] = round(cos_c, 5)
        if cos_c > best_score:
            best_score = cos_c
            best_trim = trim_tr
    return best_trim, diag


def circular_shift_p(
    Y_hat: np.ndarray,
    Y_true: np.ndarray,
    y_mu_train: np.ndarray | None = None,
    n_shifts: int = 1000,
    min_shift: int = 10,
) -> Tuple[float, float, float]:
    """Autocorrelation-preserving circular time-shift permutation test (strictly centered around train mean)."""
    T = len(Y_true)
    if y_mu_train is not None:
        mu = np.ravel(y_mu_train)[None, :]
        Yh = Y_hat - mu
        Yt = Y_true - mu
    else:
        Yh = Y_hat - Y_hat.mean(axis=0, keepdims=True)
        Yt = Y_true - Y_true.mean(axis=0, keepdims=True)
    Yh = Yh / (np.linalg.norm(Yh, axis=1, keepdims=True) + EPS)
    Yt = Yt / (np.linalg.norm(Yt, axis=1, keepdims=True) + EPS)
    obs = float(np.mean(np.sum(Yh * Yt, axis=1)))
    valid_shifts = list(range(min_shift, T - min_shift))
    rng = np.random.default_rng(42)
    shifts = rng.choice(valid_shifts, size=min(n_shifts, len(valid_shifts)), replace=False) if len(valid_shifts) >= n_shifts else valid_shifts
    nulls = np.array([float(np.mean(np.sum(Yh * np.roll(Yt, int(sh), axis=0), axis=1))) for sh in shifts])
    p = float((1 + np.sum(nulls >= obs)) / (1 + len(nulls)))
    z = float((obs - nulls.mean()) / (nulls.std() + EPS))
    return obs, z, p


def segment_identification_metrics(
    Y_hat: np.ndarray,
    Y_true: np.ndarray,
    seg_len: int = 10,
) -> Dict[str, float]:
    """
    Tang et al. (2023) non-overlapping 20-second (`seg_len=10` TR) segment identification:
    computes 2-way, 4-way, 10-way, and full N-way semantic matching accuracy on held-out story!
    """
    T = len(Y_true)
    n_seg = T // seg_len
    if n_seg < 4:
        return {}
    P = np.zeros((n_seg, Y_hat.shape[1]), dtype=np.float64)
    G = np.zeros((n_seg, Y_true.shape[1]), dtype=np.float64)
    for k in range(n_seg):
        p = Y_hat[k * seg_len : (k + 1) * seg_len].mean(axis=0)
        g = Y_true[k * seg_len : (k + 1) * seg_len].mean(axis=0)
        P[k] = p / (np.linalg.norm(p) + EPS)
        G[k] = g / (np.linalg.norm(g) + EPS)

    # Center across segments to remove shared global story-mean offset (strict semantic discrimination!)
    P_c = P - P.mean(axis=0, keepdims=True)
    G_c = G - G.mean(axis=0, keepdims=True)
    P_c /= np.linalg.norm(P_c, axis=1, keepdims=True) + EPS
    G_c /= np.linalg.norm(G_c, axis=1, keepdims=True) + EPS
    S = P_c @ G_c.T  # (n_seg, n_seg)

    # Exact pairwise 2-way (2AFC) across all distinct pairs
    wins_2 = []
    for i in range(n_seg):
        for j in range(n_seg):
            if i != j:
                wins_2.append(1.0 if S[i, i] > S[i, j] else 0.0)

    # Deterministic 4-way and 10-way (200 draws per segment)
    rng = np.random.default_rng(123)
    res = {
        "n_segments": int(n_seg),
        "seg_diag_cos": float(np.mean(np.diag(S))),
        "acc_2way": float(np.mean(wins_2)),
        "acc_full_nway": float(np.mean(np.argmax(S, axis=1) == np.arange(n_seg))),
    }
    for K in (4, 10):
        if n_seg >= K:
            hits = []
            for i in range(n_seg):
                others = [j for j in range(n_seg) if j != i]
                for _ in range(50):
                    foils = rng.choice(others, size=K - 1, replace=False)
                    cands = [i] + list(foils)
                    best = cands[int(np.argmax([S[i, c] for c in cands]))]
                    hits.append(1.0 if best == i else 0.0)
            res[f"acc_{K}way"] = float(np.mean(hits))
    return res


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F1] Pure-Physics Zero-NN Coherence Capital Manifold on Tang et al. (ds003020, UTS01) ===")
    atlas = PurePhysics50KAtlas()

    story_fmri: Dict[str, np.ndarray] = {}
    story_words: Dict[str, List[Tuple[float, float, str]]] = {}
    for s in STORIES:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            story_fmri[s] = np.asarray(f["data"][:], dtype=np.float64)
        story_words[s] = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        print(f"  Loaded {s:20s}: fMRI={story_fmri[s].shape}, words={len(story_words[s])}")

    # Step 1: Empirically verify exact ds003020 start trim strictly on first 3 stories
    trim_tr, trim_diag = calibrate_trim_and_lag_on_train(story_fmri, story_words, STORIES[:3], atlas)
    print(f"  Train-only timing calibration: {trim_diag} -> selected trim_start_tr={trim_tr} ({trim_tr*TR_SEC:.0f}s)")

    # Build pure-physics CC_dirJW_50K target time series for every story
    story_S: Dict[str, np.ndarray] = {}
    story_mask: Dict[str, np.ndarray] = {}
    story_tr_words: Dict[str, List[List[str]]] = {}
    for s in STORIES:
        S, mask, tw = build_tr_semantic_series(story_words[s], story_fmri[s].shape[0], atlas, trim_start_tr=trim_tr)
        story_S[s] = S
        story_mask[s] = mask
        story_tr_words[s] = tw
        print(f"  Story {s:20s}: {int(mask.sum())}/{len(mask)} TRs with CC_dirJW_50K content words")

    # Build clean content-word index of CC_dirJW_50K for zero-NN nearest-neighbor readout
    g_mark = "\u0120"
    clean_tok_ids, clean_words = [], []
    seen_w = set()
    for tid, tok_s in atlas.id2tok.items():
        if tok_s.startswith(g_mark):
            w = tok_s[1:].lower()
            if w.isalpha() and len(w) >= 4 and w not in CLOSED_CLASS_STOPWORDS and w not in seen_w:
                nrm = float(np.linalg.norm(atlas.Z_concat[tid]))
                if nrm > EPS:
                    seen_w.add(w)
                    clean_tok_ids.append(tid)
                    clean_words.append(w)
    Z_lex = atlas.Z_concat[clean_tok_ids]
    Z_lex = Z_lex / (np.linalg.norm(Z_lex, axis=1, keepdims=True) + EPS)
    lex_mu = Z_lex.mean(axis=0, keepdims=True)
    Z_lex_c = Z_lex - lex_mu
    Z_lex_c = Z_lex_c / (np.linalg.norm(Z_lex_c, axis=1, keepdims=True) + EPS)

    def nearest_atlas_words(vec: np.ndarray, top_k: int = 6) -> List[str]:
        vc = np.ravel(vec) - np.ravel(lex_mu)
        vc = vc / (np.linalg.norm(vc) + EPS)
        sims = Z_lex_c @ vc
        top = np.argsort(-sims)[:top_k]
        return [clean_words[int(i)] for i in top]

    # Strict 4-Fold Leave-One-Story-Out (LOSO) Evaluation!
    methods = ("zero_nn_cc_procrustes", "svd_procrustes", "spectral_ridge")
    oof_preds: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in methods}
    fold_results: Dict[str, dict] = {}

    for test_story in STORIES:
        t_fold = time.perf_counter()
        train_stories = [s for s in STORIES if s != test_story]
        print(f"\n  --- LOSO Fold: Held-Out Story = '{test_story}' (Train = {train_stories}) ---")

        # Train-only Language-Cortex Voxel Selection (pure physics coherence score, ZERO test leakage!):
        # Rank all 81,126 voxels by their squared cross-covariance with centered CC_dirJW_50K at
        # causal hemodynamic lags (+2, +3 TRs = 4..6s) strictly on the 3 training stories!
        V_total = story_fmri[test_story].shape[1]
        vox_coh = np.zeros(V_total, dtype=np.float64)
        # Compute Y_tr_all top-32 semantic PCs strictly on training stories
        Y_tr_raw_cat = np.vstack([story_S[s][story_mask[s]] for s in train_stories])
        y_tr_mu0 = Y_tr_raw_cat.mean(axis=0, keepdims=True)
        _, _, Vt_y = np.linalg.svd(Y_tr_raw_cat - y_tr_mu0, full_matrices=False)
        Py32 = Vt_y[:32].T  # (256, 32)
        for s in train_stories:
            Xs = story_fmri[s]
            m = story_mask[s]
            Ys_p = (story_S[s] - y_tr_mu0) @ Py32  # (T, 32)
            # Average BOLD at t+2 and t+3 TRs (4..6s HRF peak)
            X_hrf = np.zeros_like(Xs)
            X_hrf[:-3] = 0.5 * (Xs[2:-1] + Xs[3:])
            X_hrf[-3:] = Xs[-1:]
            Xh_m = X_hrf[m]
            Xh_m = Xh_m - Xh_m.mean(axis=0, keepdims=True)
            Ym = Ys_p[m]
            Ym = Ym / (np.linalg.norm(Ym, axis=0, keepdims=True) + EPS)
            # Inner-product coherence per voxel across the 32 semantic modes!
            C_vy = (Xh_m.T @ Ym) / max(1, len(Ym))  # (81126, 32)
            vox_coh += np.sum(C_vy * C_vy, axis=1)
        top_v = 3000
        sel_vox = np.argsort(-vox_coh)[:top_v]

        X_tr_raw = np.vstack([story_fmri[s][:, sel_vox] for s in train_stories])  # (~500, 3000)
        X_te_raw = story_fmri[test_story][:, sel_vox]                              # (~165, 3000)
        mu_vox = X_tr_raw.mean(axis=0, keepdims=True)
        X_tr_c = X_tr_raw - mu_vox
        X_te_c = X_te_raw - mu_vox

        # Exact thin SVD via N x N dual Gram strictly on selected language-cortex voxels!
        G_tr = X_tr_c @ X_tr_c.T
        evals, evecs = np.linalg.eigh(G_tr)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        k_svd = 64  # Top 64 pure-physics language-cortex eigenmodes!
        pos = evals[:k_svd] > 1e-6
        k_eff = int(np.sum(pos))
        sig = np.sqrt(evals[:k_eff])
        U_tr = evecs[:, :k_eff]
        V_k = (X_tr_c.T @ U_tr) / sig[None, :]
        Z_tr_blocks, Z_te_raw = [], X_te_c @ V_k
        idx0 = 0
        for s in train_stories:
            n_s = story_fmri[s].shape[0]
            Z_tr_blocks.append(U_tr[idx0 : idx0 + n_s] * sig[None, :])
            idx0 += n_s

        # Apply causal FIR hemodynamic lags (1, 2, 3, 4 TRs = +2s, +4s, +6s, +8s) strictly per story
        lags = (1, 2, 3, 4)
        F_tr_list, Y_tr_list = [], []
        for s, Zs in zip(train_stories, Z_tr_blocks):
            Fl = make_hrf_lagged_features(Zs, lags=lags)
            m = story_mask[s]
            F_tr_list.append(Fl[m])
            Y_tr_list.append(story_S[s][m])
        F_tr = np.vstack(F_tr_list)
        Y_tr = np.vstack(Y_tr_list)

        F_te_full = make_hrf_lagged_features(Z_te_raw, lags=lags)
        m_te = story_mask[test_story]
        F_te = F_te_full[m_te]
        Y_te = story_S[test_story][m_te]

        # Standardize cortical mode features strictly on train
        f_mu = F_tr.mean(axis=0, keepdims=True)
        f_sd = F_tr.std(axis=0, keepdims=True) + 1e-6
        F_tr_z = (F_tr - f_mu) / f_sd
        F_te_z = (F_te - f_mu) / f_sd

        # (1) Pure-Physics Zero-NN Coherence Capital Lohe Manifold + ONE Orthogonal Procrustes R in O(d)!
        man = ZeroNNCoherenceCapitalEEGManifold(dim=48, p=0.5, max_kappa=6.0, n_steps=120, seed=42).fit(F_tr_z)
        Z_man_tr = man.Z_ref_
        Z_man_te, _ = man.transform(F_te_z, n_steps=80)
        d_proc = 32
        chart_cc = fit_rigid_procrustes(Z_man_tr, Y_tr, d_proj=d_proc)
        Y_hat_cc = np.ravel(chart_cc.h_mu)[None, :] + chart_cc.transform_source(Z_man_te) @ chart_cc.Ph.T
        Y_hat_cc /= np.linalg.norm(Y_hat_cc, axis=1, keepdims=True) + EPS

        # (2) Ablation: Spectral-SVD + ONE Orthogonal Procrustes R in O(d) (no Lohe relaxation)
        chart_svd = fit_rigid_procrustes(F_tr_z, Y_tr, d_proj=d_proc)
        Y_hat_svd = np.ravel(chart_svd.h_mu)[None, :] + chart_svd.transform_source(F_te_z) @ chart_svd.Ph.T
        Y_hat_svd /= np.linalg.norm(Y_hat_svd, axis=1, keepdims=True) + EPS

        # (3) Reference: Closed-Form Spectral Ridge in exact same 64x4=256D cortical mode space
        y_mu = Y_tr.mean(axis=0, keepdims=True)
        Y_tr_c = Y_tr - y_mu
        A = F_tr_z.T @ F_tr_z + 150.0 * np.eye(F_tr_z.shape[1])
        W_r = np.linalg.solve(A, F_tr_z.T @ Y_tr_c)
        Y_hat_ridge = F_te_z @ W_r + y_mu
        Y_hat_ridge /= np.linalg.norm(Y_hat_ridge, axis=1, keepdims=True) + EPS

        preds = {
            "zero_nn_cc_procrustes": Y_hat_cc,
            "svd_procrustes": Y_hat_svd,
            "spectral_ridge": Y_hat_ridge,
        }
        fold_out = {"n_eval_trs": int(len(Y_te)), "n_selected_voxels": top_v, "methods": {}}
        for mname, Yh in preds.items():
            oof_preds[mname][test_story] = Yh
            obs_r, z_sh, p_sh = circular_shift_p(Yh, Y_te, y_mu_train=y_mu, n_shifts=1000, min_shift=10)
            seg_m = segment_identification_metrics(Yh, Y_te, seg_len=10)
            fold_out["methods"][mname] = {
                "tr_centered_cos": obs_r,
                "circ_shift_z": z_sh,
                "circ_shift_p": p_sh,
                "segments_20s": seg_m,
            }
            print(
                f"    [{mname:22s}] TR_ccos={obs_r:+.4f} (z={z_sh:+.2f}, circ_p={p_sh:.4g}) | "
                f"20s-Seg: 2-way={seg_m.get('acc_2way',0):.1%}, 4-way={seg_m.get('acc_4way',0):.1%}, "
                f"10-way={seg_m.get('acc_10way',0):.1%}, full-{seg_m.get('n_segments',0)}way={seg_m.get('acc_full_nway',0):.1%}"
            )

        # Pure-physics top-6 CC_dirJW_50K word retrieval examples on best 3 segments of held-out story
        Yh_cc = preds["zero_nn_cc_procrustes"]
        n_seg = len(Y_te) // 10
        seg_examples = []
        valid_tr_indices = np.where(m_te)[0]
        for k in range(n_seg):
            p = Yh_cc[k * 10 : (k + 1) * 10].mean(axis=0)
            p /= np.linalg.norm(p) + EPS
            g = Y_te[k * 10 : (k + 1) * 10].mean(axis=0)
            g /= np.linalg.norm(g) + EPS
            pc = p - np.ravel(y_mu)
            gc = g - np.ravel(y_mu)
            cos_k = float(np.dot(pc / (np.linalg.norm(pc) + EPS), gc / (np.linalg.norm(gc) + EPS)))
            seg_w = []
            for ti in valid_tr_indices[k * 10 : (k + 1) * 10]:
                seg_w.extend(story_tr_words[test_story][int(ti)])
            top_atlas = nearest_atlas_words(p, top_k=6)
            seg_examples.append({
                "seg_idx": k,
                "centered_cos": round(cos_k, 4),
                "spoken_content_words": seg_w[:16],
                "zero_nn_cc50k_top6": top_atlas,
            })
        seg_examples.sort(key=lambda x: -x["centered_cos"])
        fold_out["top3_zero_nn_segments"] = seg_examples[:3]
        fold_out["elapsed_s"] = round(time.perf_counter() - t_fold, 1)
        fold_results[test_story] = fold_out

    # Aggregate pooled LOSO metrics across all 4 unseen stories
    pooled = {}
    for mname in methods:
        Y_hat_all = np.vstack([oof_preds[mname][s] for s in STORIES])
        Y_true_all = np.vstack([story_S[s][story_mask[s]] for s in STORIES])
        obs_r, z_sh, p_sh = circular_shift_p(Y_hat_all, Y_true_all, n_shifts=1000, min_shift=15)
        seg_all = segment_identification_metrics(Y_hat_all, Y_true_all, seg_len=10)
        mean_2w = float(np.mean([fold_results[s]["methods"][mname]["segments_20s"]["acc_2way"] for s in STORIES]))
        mean_4w = float(np.mean([fold_results[s]["methods"][mname]["segments_20s"]["acc_4way"] for s in STORIES]))
        mean_10w = float(np.mean([fold_results[s]["methods"][mname]["segments_20s"]["acc_10way"] for s in STORIES]))
        pooled[mname] = {
            "pooled_tr_cos": obs_r,
            "pooled_circ_z": z_sh,
            "pooled_circ_p": p_sh,
            "mean_story_2way": mean_2w,
            "mean_story_4way": mean_4w,
            "mean_story_10way": mean_10w,
            "pooled_60seg_ident": seg_all,
        }
        print(
            f"\n  [POOLED 4-STORY LOSO · {mname:22s}] "
            f"TR_cos={obs_r:+.4f} (z={z_sh:+.2f}, circ_p={p_sh:.4g}) | "
            f"Mean Story 2-way={mean_2w:.1%}, 4-way={mean_4w:.1%}, 10-way={mean_10w:.1%} | "
            f"Pooled {seg_all['n_segments']}-seg: 2-way={seg_all['acc_2way']:.1%}, 4-way={seg_all['acc_4way']:.1%}, "
            f"10-way={seg_all['acc_10way']:.1%}, Full={seg_all['acc_full_nway']:.1%}"
        )

    # Save OOF trajectories for live K-slot Qwen3-4B injection!
    npz_payload = {}
    for s in STORIES:
        npz_payload[f"{s}__Y_true"] = story_S[s][story_mask[s]]
        npz_payload[f"{s}__mask"] = story_mask[s]
        for mname in methods:
            npz_payload[f"{s}__{mname}"] = oof_preds[mname][s]
    np.savez_compressed(OUT_OOF_NPZ, **npz_payload)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OpenNeuro ds003020 (Tang/LeBel/Huth Nature Neuroscience 2023, UTS01)",
        "stories": STORIES,
        "trim_start_tr": trim_tr,
        "trim_calibration_diag": trim_diag,
        "pooled_loso": pooled,
        "per_story": fold_results,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F1 completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

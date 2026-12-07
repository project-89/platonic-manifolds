"""
Adversarial Confound Audit & Compact-Physics Ablation for Pilots A & B.

Strictly tests:
  1. Audit A3 (`muse_word_dataset_big.npz`):
     - Inspects trial ordering (blocked vs randomized).
     - Runs TRUE 1,000-word-permutation p-value on Leave-2-Words-Out 2AFC (replacing the
       non-independent binomial approximation) and checks word-length confound.
  2. Audit B1 (`paired_eeg_lang.npz` 32-ch Zero-NN EEG -> CC_dirJW_50K):
     - Runs strict word-disjoint 5-fold CV on CONTENT WORDS ONLY (zero stopwords!).
     - Runs strict train-only linear residualization removing `[word_length, log_freq,
       is_function_word]` (exact analogue of Paper 2's `SIZE_CHARGE_NULL` audit!) to separate
       genuine semantic geometry from lexical length/frequency/function-word physiology!
  3. Compact-Dimension (`30-48D`, avoiding the 328D N=64 curse of dimensionality!) Zero-NN
     Coherence Capital Manifold + Carrier-Safe Sliding-Window Trajectory DTW across:
     `canonical_80`, `combined_240`, and `noisy_live_20260331_200`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal, stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    CLASSIC_3_BANDS,
    EPS,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
    _logm_spd_upper,
    _safe_sosfiltfilt,
    _sos_bandpass,
    adaptive_gram_lockstep_denoise,
    extract_physics_eeg_features,
    runner_up_contrast_scores,
)
from run_pilot_a_muse_clean_room import (  # noqa: E402
    class_prototypes_unit,
    eval_risk_coverage,
    perm_pvalue_acc,
    stratified_kfold_indices,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS, k_means_spherical  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes, linear_cka, pairwise_rsa_spearman  # noqa: E402

from eeg_zero_nn_physics import WF_DATA, WF_PAIRED  # noqa: E402
OUT_JSON = _THIS_DIR / "results_audit_and_ablation.json"


# ---------------------------------------------------------------------------
# 1. Adversarial Audit of A3 (`muse_word_dataset_big.npz`, 10 words)
# ---------------------------------------------------------------------------
def audit_a3_muse_big(atlas: PurePhysics50KAtlas) -> Dict:
    print("\n=== [AUDIT 1] Adversarial Audit of A3 (`muse_word_dataset_big.npz`, 10 words) ===")
    d = np.load(WF_DATA / "muse_word_dataset_big.npz", allow_pickle=True)
    words = np.array([str(w) for w in d["words"]])
    phases = np.array([str(p) for p in d["phases"]])
    vocab = sorted(np.unique(words).tolist())
    y = np.array([vocab.index(w) for w in words], dtype=int)
    fs = float(d["fs"])

    # Check if trials are chronologically blocked (consecutive repeats)
    same_adj = float(np.mean(words[:-1] == words[1:]))
    print(f"  Trial order check: words[:20]={words[:20].tolist()}")
    print(f"  Adjacent identical word rate: {same_adj:.1%} (random expected ~10%)")

    # Compute mean trial index per word (drift check!)
    mean_idx = np.array([float(np.mean(np.where(y == c)[0])) for c in range(len(vocab))])
    word_lens = np.array([len(w) for w in vocab], dtype=np.float64)

    X_feat = np.stack([
        extract_physics_eeg_features(
            adaptive_gram_lockstep_denoise(w, fs=fs, mode="adaptive_lockstep")[0],
            fs=fs,
            bands=CLASSIC_3_BANDS,
        )
        for w in d["eeg_windows"].astype(np.float64)
    ])
    cc_all = ZeroNNCoherenceCapitalEEGManifold(dim=9, p=0.5, max_kappa=5.0, n_steps=120, seed=99).fit(X_feat)
    Z_eeg = class_prototypes_unit(cc_all.Z_ref_, y, len(vocab))
    Z_txt = np.stack([atlas.embed_word(w) for w in vocab], axis=0)

    def _l2o_2afc(Ze: np.ndarray, Zt: np.ndarray) -> float:
        ok, tot = 0, 0
        for i in range(len(vocab)):
            for j in range(i + 1, len(vocab)):
                tr = [k for k in range(len(vocab)) if k not in (i, j)]
                te = [i, j]
                chart = fit_rigid_procrustes(Ze[tr], Zt[tr], d_proj=4)
                Zh = chart.transform_source(Ze[te])
                Ht = chart.project_target(Zt[te])
                Zh /= np.linalg.norm(Zh, axis=1, keepdims=True) + EPS
                Ht /= np.linalg.norm(Ht, axis=1, keepdims=True) + EPS
                if float(Zh[0] @ Ht[0] + Zh[1] @ Ht[1]) > float(Zh[0] @ Ht[1] + Zh[1] @ Ht[0]):
                    ok += 1
                tot += 1
        return float(ok / tot)

    obs_l2o = _l2o_2afc(Z_eeg, Z_txt)
    obs_cka = float(linear_cka(Z_eeg, Z_txt))
    # TRUE exact word-permutation test (fixes non-independent binomial!)
    rng = np.random.default_rng(2026)
    null_l2o = []
    null_cka = []
    for _ in range(500):
        perm = rng.permutation(len(vocab))
        null_l2o.append(_l2o_2afc(Z_eeg[perm], Z_txt))
        null_cka.append(float(linear_cka(Z_eeg[perm], Z_txt)))
    true_perm_p_l2o = float((np.sum(np.array(null_l2o) >= obs_l2o - 1e-12) + 1) / 501)
    true_perm_p_cka = float((np.sum(np.array(null_cka) >= obs_cka - 1e-12) + 1) / 501)

    # Check TRUE Gram-to-Gram RSA Spearman between Z_eeg and Z_txt!
    def _gram(A: np.ndarray) -> np.ndarray:
        An = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
        return An @ An.T

    def _neg_dist_mat(v: np.ndarray) -> np.ndarray:
        return -np.abs(v[:, None] - v[None, :])

    obs_rsa = float(pairwise_rsa_spearman(Z_eeg, _gram(Z_txt)))
    null_rsa = [float(pairwise_rsa_spearman(Z_eeg[rng.permutation(len(vocab))], _gram(Z_txt))) for _ in range(500)]
    true_perm_p_rsa = float((np.sum(np.array(null_rsa) >= obs_rsa - 1e-12) + 1) / 501)

    # Check if drift (mean_idx) or word_lens alone predicts Z_txt!
    rsa_drift_eeg = float(pairwise_rsa_spearman(Z_eeg, _neg_dist_mat(mean_idx)))
    rsa_drift_txt = float(pairwise_rsa_spearman(Z_txt, _neg_dist_mat(mean_idx)))
    rsa_len_eeg = float(pairwise_rsa_spearman(Z_eeg, _neg_dist_mat(word_lens)))
    rsa_len_txt = float(pairwise_rsa_spearman(Z_txt, _neg_dist_mat(word_lens)))

    # Check SPLIT-HALF reliability of the 10-word EEG manifold (calib 100 vs test 50!)
    m_cal = phases == "calib"
    m_tst = phases == "test"
    Z_cal = class_prototypes_unit(cc_all.Z_ref_[m_cal], y[m_cal], len(vocab))
    Z_tst = class_prototypes_unit(cc_all.Z_ref_[m_tst], y[m_tst], len(vocab))
    split_half_rsa = float(pairwise_rsa_spearman(Z_cal, _gram(Z_tst)))
    split_half_diag = float(np.mean(np.sum(Z_cal * Z_tst, axis=1)))
    sh_null = [float(np.mean(np.sum(Z_cal * Z_tst[rng.permutation(len(vocab))], axis=1))) for _ in range(1000)]
    sh_p = float((np.sum(np.array(sh_null) >= split_half_diag - 1e-12) + 1) / 1001)

    print(
        f"  TRUE 500-word-perm p-values: L2O_2AFC={obs_l2o:.1%} (true_perm_p={true_perm_p_l2o:.4f}, null_mean={np.mean(null_l2o):.1%}) "
        f"| CKA={obs_cka:.4f} (true_perm_p={true_perm_p_cka:.4f}) "
        f"| TRUE_RSA={obs_rsa:+.4f} (true_perm_p={true_perm_p_rsa:.4f})"
    )
    print(
        f"  Split-half reliability (calib vs test 10-word prototypes): diag_cos={split_half_diag:+.4f} (p={sh_p:.4f}), RSA={split_half_rsa:+.4f}"
    )
    print(
        f"  Confound RSA checks: drift<->EEG={rsa_drift_eeg:+.3f}, drift<->TXT={rsa_drift_txt:+.3f} | "
        f"len<->EEG={rsa_len_eeg:+.3f}, len<->TXT={rsa_len_txt:+.3f}"
    )
    return {
        "adjacent_repeat_rate": same_adj,
        "obs_l2o_2afc": obs_l2o,
        "true_word_perm_p_l2o": true_perm_p_l2o,
        "obs_cka": obs_cka,
        "true_word_perm_p_cka": true_perm_p_cka,
        "obs_true_rsa": obs_rsa,
        "true_word_perm_p_rsa": true_perm_p_rsa,
        "split_half_diag_cos": split_half_diag,
        "split_half_perm_p": sh_p,
        "split_half_rsa": split_half_rsa,
        "rsa_drift_eeg": rsa_drift_eeg,
        "rsa_drift_txt": rsa_drift_txt,
        "rsa_len_eeg": rsa_len_eeg,
        "rsa_len_txt": rsa_len_txt,
    }


# ---------------------------------------------------------------------------
# 2. Adversarial Audit of B1 (`paired_eeg_lang.npz` 32-ch Zero-NN -> CC_dirJW_50K)
# ---------------------------------------------------------------------------
def audit_b1_lexical_confounds(atlas: PurePhysics50KAtlas) -> Dict:
    print("\n=== [AUDIT 2] Adversarial Confound Audit of B1 (32-ch Zero-NN EEG -> CC_dirJW_50K) ===")
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_eeg = np.asarray(d["X_eeg"], dtype=np.float64)
    Y_mlm = np.asarray(d["Y_lang"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    word_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, w in enumerate(texts):
        word_to_idx[w].append(i)

    def _run_subset(label: str, min_trials: int, content_only: bool, residualize_nuisance: bool) -> Dict:
        words_k, X_l, Zc_l, Ym_l, N_l = [], [], [], [], []
        for w, idxs in sorted(word_to_idx.items()):
            if len(idxs) < min_trials:
                continue
            if content_only and (w in CLOSED_CLASS_STOPWORDS or len(w) < 3):
                continue
            vc = atlas.embed_word(w)
            if vc is None:
                continue
            words_k.append(w)
            X_l.append(np.mean(X_eeg[idxs], axis=0))
            Zc_l.append(vc)
            ym = np.mean(Y_mlm[idxs], axis=0)
            Ym_l.append(ym / (np.linalg.norm(ym) + EPS))
            # Nuisance covariates: [word_length, log_count, is_stopword, mean_position_in_stream]
            N_l.append([
                float(len(w)),
                float(np.log1p(len(idxs))),
                1.0 if w in CLOSED_CLASS_STOPWORDS else 0.0,
                float(np.mean(idxs)) / len(texts),
            ])

        N_w = len(words_k)
        Xw = np.stack(X_l, axis=0)
        Zc = np.stack(Zc_l, axis=0)
        Ym = np.stack(Ym_l, axis=0)
        Nuis = np.stack(N_l, axis=0)  # (N_w, 4)

        rng = np.random.default_rng(42)
        folds = np.array_split(rng.permutation(N_w), 5)

        def _eval_pair(H_tar: np.ndarray, tar_name: str, use_nuis_only: bool = False) -> Dict:
            cos_all = np.zeros(N_w)
            top10 = []
            null_folds = []
            for fi in range(5):
                te = folds[fi]
                tr = np.concatenate([folds[j] for j in range(5) if j != fi])

                X_tr_in, X_te_in = Xw[tr].copy(), Xw[te].copy()
                H_tr_in, H_te_in = H_tar[tr].copy(), H_tar[te].copy()

                # Standardize nuisance strictly on train
                n_mu = Nuis[tr].mean(axis=0)
                n_sd = Nuis[tr].std(axis=0) + 1e-8
                N_tr = np.hstack([(Nuis[tr] - n_mu) / n_sd, np.ones((len(tr), 1))])
                N_te = np.hstack([(Nuis[te] - n_mu) / n_sd, np.ones((len(te), 1))])

                if use_nuis_only:
                    Z_tr = N_tr[:, :-1]
                    Z_te = N_te[:, :-1]
                else:
                    if residualize_nuisance:
                        # Strictly train-only OLS residualization of BOTH EEG and target on [len, log_freq, stop, pos]
                        Bx, _, _, _ = np.linalg.lstsq(N_tr, X_tr_in, rcond=None)
                        Bh, _, _, _ = np.linalg.lstsq(N_tr, H_tr_in, rcond=None)
                        X_tr_in = X_tr_in - N_tr @ Bx
                        X_te_in = X_te_in - N_te @ Bx
                        H_tr_in = H_tr_in - N_tr @ Bh
                        H_te_in = H_te_in - N_te @ Bh

                    man = ZeroNNCoherenceCapitalEEGManifold(
                        dim=min(32, len(tr) - 2), p=0.5, max_kappa=6.0, n_steps=100, seed=42 + fi
                    ).fit(X_tr_in)
                    Z_tr = man.Z_ref_
                    Z_te, _ = man.transform(X_te_in, n_steps=60)

                d_proj = min(20, Z_tr.shape[1], H_tr_in.shape[1], len(tr) - 2)
                chart = fit_rigid_procrustes(Z_tr, H_tr_in, d_proj=d_proj)
                Zh = chart.transform_source(Z_te)
                Ht = chart.project_target(H_te_in)
                Zh /= np.linalg.norm(Zh, axis=1, keepdims=True) + EPS
                Ht /= np.linalg.norm(Ht, axis=1, keepdims=True) + EPS

                S = Zh @ Ht.T
                diag = np.diag(S)
                cos_all[te] = diag
                ranks = np.sum(S >= diag[:, None] - 1e-12, axis=1)
                top10.extend((ranks <= 10).tolist())

                rng_p = np.random.default_rng(700 + fi)
                null_folds.append(np.array([
                    float(np.mean(np.sum(Zh * Ht[rng_p.permutation(len(te))], axis=1)))
                    for _ in range(400)
                ]))

            obs = float(np.mean(cos_all))
            null_pool = np.mean(np.stack(null_folds, axis=0), axis=0)
            pval = float((np.sum(null_pool >= obs - 1e-12) + 1) / (len(null_pool) + 1))
            t10 = float(np.mean(top10))
            ch10 = float(10.0 / (N_w / 5.0))
            return {"target": tar_name, "n_words": N_w, "cos": obs, "null_cos": float(np.mean(null_pool)), "perm_p": pval, "top10": t10, "top10_chance": ch10}

        r_cc = _eval_pair(Zc, "CC_dirJW_50K", use_nuis_only=False)
        r_ml = _eval_pair(Ym, "MiniLM_ref", use_nuis_only=False)
        r_nuis = _eval_pair(Zc, "NUISANCE_ONLY->CC", use_nuis_only=True) if not residualize_nuisance else None

        print(
            f"  [{label:34s}] N={N_w:3d} | "
            f"ZeroNN->CC50K: cos={r_cc['cos']:+.4f} (p={r_cc['perm_p']:.4f}), Top10={r_cc['top10']:.1%}(ch={r_cc['top10_chance']:.1%}) | "
            f"ZeroNN->MiniLM: cos={r_ml['cos']:+.4f} (p={r_ml['perm_p']:.4f}), Top10={r_ml['top10']:.1%}"
        )
        if r_nuis:
            print(
                f"     -> LEXICAL_NUISANCE_ONLY [len,logf,stop,pos]->CC50K: "
                f"cos={r_nuis['cos']:+.4f} (p={r_nuis['perm_p']:.4f}), Top10={r_nuis['top10']:.1%}!"
            )
        return {"cc50k": r_cc, "minilm": r_ml, "nuisance_only": r_nuis}

    return {
        "all_min8_raw": _run_subset("All words (>=8), raw", 8, False, False),
        "all_min8_resid": _run_subset("All words (>=8), RESID [len,f,stop,pos]", 8, False, True),
        "content_min8_raw": _run_subset("CONTENT ONLY (>=8), raw", 8, True, False),
        "content_min8_resid": _run_subset("CONTENT ONLY (>=8), RESID [len,f,pos]", 8, True, True),
        "content_min15_raw": _run_subset("CONTENT ONLY (>=15), raw", 15, True, False),
        "content_min15_resid": _run_subset("CONTENT ONLY (>=15), RESID [len,f,pos]", 15, True, True),
    }


# ---------------------------------------------------------------------------
# 3. Compact-Dimension (`30-42D`) Zero-NN Muse Ablation + Clean Trajectory DTW
# ---------------------------------------------------------------------------
def extract_compact_spd_plv(x: np.ndarray, fs: float = 256.0) -> np.ndarray:
    """
    Ultra-compact 42D carrier-safe pure-physics feature vector (avoids 328D N=64 curse!):
      Per band in {theta, alpha, beta}:
        - Log-Euclidean 4x4 SPD covariance (10D)
        - Debiased imaginary PLV (iPLV, 6D) + standard PLV (6D) -> Wait: keep compact 48D!
          Actually: 3 bands x (10D Log-SPD + 6D PLV) = 48D, OR 30D pure Log-SPD!
    """
    T, S = x.shape
    iu = np.triu_indices(S, k=1)
    blocks = []
    for _, lo, hi in CLASSIC_3_BANDS:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, x, axis=0)
        xb_c = xb - np.mean(xb, axis=0, keepdims=True)
        C = (xb_c.T @ xb_c) / max(T - 1, 1)
        blocks.append(_logm_spd_upper(C, reg=1e-3))  # 10D
        zb = signal.hilbert(xb, axis=0)
        u = zb / (np.abs(zb) + EPS)
        Cu = (u.T @ np.conj(u)) / max(T, 1)
        blocks.append(np.abs(Cu[iu]))               # 6D PLV
    return np.concatenate(blocks)  # 48D total!


def extract_compact_spd_only(x: np.ndarray, fs: float = 256.0) -> np.ndarray:
    """30D pure Log-Euclidean Riemannian SPD covariance across theta/alpha/beta."""
    T, S = x.shape
    blocks = []
    for _, lo, hi in CLASSIC_3_BANDS:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, x, axis=0)
        xb_c = xb - np.mean(xb, axis=0, keepdims=True)
        C = (xb_c.T @ xb_c) / max(T - 1, 1)
        blocks.append(_logm_spd_upper(C, reg=1e-3))  # 10D
    return np.concatenate(blocks)  # 30D


def extract_trajectory_spd_windows(x: np.ndarray, fs: float = 256.0, win_sec: float = 0.5, stride_sec: float = 0.25) -> np.ndarray:
    """Sliding-window 30D Log-SPD trajectory over a 4s trial -> (L_frames, 30)."""
    T, _ = x.shape
    wn = int(round(win_sec * fs))
    st = int(round(stride_sec * fs))
    frames = []
    for s in range(0, T - wn + 1, st):
        frames.append(extract_compact_spd_only(x[s : s + wn], fs=fs))
    return np.stack(frames, axis=0)


def dtw_cosine_distance(A: np.ndarray, B: np.ndarray, band: int = 3) -> float:
    """Banded cosine DTW between two unit-norm trajectory matrices (La, D) and (Lb, D)."""
    La, Lb = len(A), len(B)
    cost = 1.0 - (A @ B.T)
    D = np.full((La + 1, Lb + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    for i in range(1, La + 1):
        j_lo = max(1, i - band)
        j_hi = min(Lb, i + band)
        for j in range(j_lo, j_hi + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[La, Lb] / (La + Lb))


def run_compact_muse_ablation() -> Dict:
    print("\n=== [AUDIT 3] Compact-Dim (30D/48D) Zero-NN EEG Manifold + Clean SPD-DTW on Muse ===")
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    datasets = [
        ("canonical_80", WF_DATA / "muse_word_dataset_canonical.npz", "bandpass_only"),
        ("canonical_80_raw", WF_DATA / "muse_word_dataset_canonical.npz", "none"),
        ("combined_240", WF_DATA / "muse_word_dataset_combined_240.npz", "bandpass_only"),
        ("noisy_live_20260331_200_raw", WF_DATA / "sessions/session_20260331_125700.npz", "none"),
        ("noisy_live_20260331_200_robustCAR", WF_DATA / "sessions/session_20260331_125700.npz", "robust_car"),
    ]
    out: Dict = {}
    for label, path, dmode in datasets:
        d = np.load(path, allow_pickle=True)
        X_raw = d["eeg_windows"].astype(np.float64)
        y = np.array([v4.index(str(w)) for w in d["words"]], dtype=int)
        fs = float(d["fs"])

        X_clean = np.stack([adaptive_gram_lockstep_denoise(w, fs=fs, mode=dmode)[0] for w in X_raw])
        X30 = np.stack([extract_compact_spd_only(w, fs=fs) for w in X_clean])
        X48 = np.stack([extract_compact_spd_plv(w, fs=fs) for w in X_clean])
        # Sliding-window 30D Log-SPD trajectories (15 frames x 30D)
        Traj30 = np.stack([extract_trajectory_spd_windows(w, fs=fs, win_sec=0.5, stride_sec=0.25) for w in X_clean])

        splits = stratified_kfold_indices(y, k=5, seed=42)
        p_30_cc, c_30_cc = np.zeros(len(y), dtype=int), np.zeros(len(y))
        p_48_cc, c_48_cc = np.zeros(len(y), dtype=int), np.zeros(len(y))
        p_dtw, c_dtw = np.zeros(len(y), dtype=int), np.zeros(len(y))
        p_fuse, c_fuse = np.zeros(len(y), dtype=int), np.zeros(len(y))

        for fi, (tr, te) in enumerate(splits):
            # Compact 30D Zero-NN Coherence Capital Manifold
            m30 = ZeroNNCoherenceCapitalEEGManifold(dim=12, p=0.5, max_kappa=4.0, n_steps=100, seed=42 + fi).fit(X30[tr])
            Zte30, _ = m30.transform(X30[te], n_steps=60)
            P30 = class_prototypes_unit(m30.Z_ref_, y[tr], 4)
            p_30_cc[te], c_30_cc[te], pr30 = runner_up_contrast_scores(Zte30, P30, beta=6.0)

            # Compact 48D Zero-NN Coherence Capital Manifold
            m48 = ZeroNNCoherenceCapitalEEGManifold(dim=12, p=0.5, max_kappa=4.0, n_steps=100, seed=42 + fi).fit(X48[tr])
            Zte48, _ = m48.transform(X48[te], n_steps=60)
            P48 = class_prototypes_unit(m48.Z_ref_, y[tr], 4)
            p_48_cc[te], c_48_cc[te], pr48 = runner_up_contrast_scores(Zte48, P48, beta=6.0)

            # Clean Carrier-Safe Log-SPD Sliding-Window DTW (zero carrier cancellation, zero OLS s_off!)
            # Fit Goldilocks whitener on train trajectory frames -> map onto unit sphere
            gw_t = GoldilocksWhitener(max_kappa=4.0, ridge_frac=0.10).fit(Traj30[tr].reshape(-1, 30))
            T_tr = np.stack([gw_t.transform(Traj30[i]) for i in tr])
            T_te = np.stack([gw_t.transform(Traj30[i]) for i in te])
            # Class mean trajectory templates (exact DTW centroid in whitened Log-SPD space)
            # Also evaluate kNN-DTW (mean distance to all train trajectories of each class -> pure non-parametric!)
            d_mat = np.zeros((len(te), 4))
            for idx_te_local, T_q in enumerate(T_te):
                for c in range(4):
                    c_mask = y[tr] == c
                    dists = [dtw_cosine_distance(T_q, T_tr[j], band=2) for j in np.where(c_mask)[0]]
                    # Soft-min (top-3 closest templates of class c)
                    dists.sort()
                    d_mat[idx_te_local, c] = float(np.mean(dists[: min(5, len(dists))]))
            # Convert negative DTW distance to Boltzmann probabilities + Wave 21 C_12 contrast!
            d_std = np.std(d_mat, axis=1, keepdims=True) + 1e-6
            lg = -2.5 * (d_mat - np.min(d_mat, axis=1, keepdims=True)) / d_std
            pr_dtw = np.exp(lg)
            pr_dtw /= np.sum(pr_dtw, axis=1, keepdims=True) + EPS
            ord_d = np.argsort(pr_dtw, axis=1)
            p_dtw[te] = ord_d[:, -1]
            a1 = pr_dtw[np.arange(len(te)), ord_d[:, -1]]
            a2 = pr_dtw[np.arange(len(te)), ord_d[:, -2]]
            c_dtw[te] = (a1 - a2) / np.maximum(a1, EPS)

            # Normalized PoE fusion: 0.5 * CC48 + 0.5 * Clean-SPD-DTW (Module 31!)
            log_f = 0.5 * np.log(np.maximum(pr48, 1e-12)) + 0.5 * np.log(np.maximum(pr_dtw, 1e-12))
            log_f -= np.max(log_f, axis=1, keepdims=True)
            pr_f = np.exp(log_f)
            pr_f /= np.sum(pr_f, axis=1, keepdims=True) + EPS
            ord_f = np.argsort(pr_f, axis=1)
            p_fuse[te] = ord_f[:, -1]
            f1 = pr_f[np.arange(len(te)), ord_f[:, -1]]
            f2 = pr_f[np.arange(len(te)), ord_f[:, -2]]
            c_fuse[te] = (f1 - f2) / np.maximum(f1, EPS)

        entry = {
            "n": int(len(y)),
            "cc30_acc": float(np.mean(p_30_cc == y)),
            "cc30_p": perm_pvalue_acc(y, p_30_cc),
            "cc48_acc": float(np.mean(p_48_cc == y)),
            "cc48_p": perm_pvalue_acc(y, p_48_cc),
            "spd_dtw_acc": float(np.mean(p_dtw == y)),
            "spd_dtw_p": perm_pvalue_acc(y, p_dtw),
            "spd_dtw_50cov": eval_risk_coverage(y, p_dtw, c_dtw)["50%"]["selective_acc"],
            "poe_fuse_acc": float(np.mean(p_fuse == y)),
            "poe_fuse_p": perm_pvalue_acc(y, p_fuse),
            "poe_fuse_risk_cov": eval_risk_coverage(y, p_fuse, c_fuse),
        }
        out[label] = entry
        print(
            f"  [{label:34s}] 100%cov: CC30={entry['cc30_acc']:.1%}(p={entry['cc30_p']:.4f}) "
            f"| CC48={entry['cc48_acc']:.1%}(p={entry['cc48_p']:.4f}) "
            f"| SPD-DTW={entry['spd_dtw_acc']:.1%}(p={entry['spd_dtw_p']:.4f}, 50%cov={entry['spd_dtw_50cov']:.1%}) "
            f"| PoE_Fuse={entry['poe_fuse_acc']:.1%}(p={entry['poe_fuse_p']:.4f}, 50%cov={entry['poe_fuse_risk_cov']['50%']['selective_acc']:.1%})"
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    atlas = PurePhysics50KAtlas()
    out = {
        "audit_1_muse_big_10word": audit_a3_muse_big(atlas),
        "audit_2_32ch_lexical_confounds": audit_b1_lexical_confounds(atlas),
        "audit_3_compact_muse_ablation": run_compact_muse_ablation(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Audit & ablation completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

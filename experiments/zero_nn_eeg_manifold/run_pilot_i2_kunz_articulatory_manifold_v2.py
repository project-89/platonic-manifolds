"""
Pilot I2 — Pushing Pure-Physics Zero-NN Kunz T12 Inner-Speech Decoding Beyond Pilot F3c
(ZERO Neural Networks, ZERO BiGRU, ZERO CTC, ZERO Backprop, ZERO Eval Tuning!).

Directly attacks verbatim sentence recovery & Zero-LLM CC_dirJW_50K Intent QA on the EXACT SAME
100 held-out T12 pure inner-speech sentences (`98/100` novel word combinations) from Pilot F3c
(`PRIMARY_causal_online_val_locked`: WER = 0.6290, Word F1 = 0.5532, Exact = 8/100, <=1w = 29/100,
Zero-LLM CC50K QA4 = 46/100, QA2 = 70/100).

FOUR Pure-Physics Analytical Upgrades Tested Strictly Under F3c's Pre-Registered Causal Discipline
(ALL ablations & hyperparameter locks strictly on internal 40-trial imagined validation `tr_img[160:]`;
100 held-out eval sentences evaluated ONCE with frozen locked configuration!):
  1. **2-State Articulatory Trajectory Sub-Phoneme Oscillators (`onset -> release`, 79 states):**
     Models each phoneme as a directed 2-phase articulatory trajectory instead of a single static
     Gaussian mean, naturally enforcing minimum 80ms dwell + separating articulatory onset from release!
  2. **Richer Kinematic Oscillator Bank (`sigma in {2.0, 5.5, 11.0}` + velocity `dX/dt` + acceleration
     `d2X/dt2` + wider co-articulation context taps `[-10, -5, 0, +5, +10]`)**!
  3. **Cross-Modality Riemannian CORAL + Phoneme-Prototype Orthogonal Procrustes Alignment
     (`Attempted -> Imagined` cortical manifold transport!)**:
     Aligns attempted-speech cortical covariance (`C_img^{1/2} C_att^{-1/2}`) AND rotates attempted
     sub-phoneme prototypes onto inner-speech sub-phoneme prototypes via exact `O(D)` Procrustes!
  4. **Strictly Causal Online Unsupervised Drift Adaptation + Single-Trial Multi-Rate Physical Warp**:
     - Adapts `mu_img_online` causally using strictly PAST eval trials `0..t-1` (zero labels, zero lookahead!).
     - Evaluates each single eval trial across 3 physical speaking-rate warps (`[0.86, 1.00, 1.16]`
       relative to causal past-only EWMA cadence) and picks the highest length-normalized acoustic+LM score!
  - Plus closed-form Ridge + Shrinkage-LDA dual potential blend (zero NNs!).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io
from scipy import ndimage, stats
from scipy.linalg import eigh as sp_eigh, orthogonal_procrustes

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_f2_kunz_inner_speech_zero_nn import (  # noqa: E402
    KUNZ_DIR,
    RUXY_TRIALS,
    _cell_str,
    _norm_words,
    embed_text_cc50k,
    extract_trajectory_descriptor,
)
from run_pilot_f3_kunz_phoneme_oscillator_decoder import (  # noqa: E402
    LEXICON_50,
    N_PH,
    PH2ID,
    SIL_ID,
    VOCAB,
    W2ID,
    WORD_PH_IDS,
    TrainOnlyWordNGramLM,
    eval_decoded_sentences,
    resample_trial_rate,
    word_edit_distance,
)


def load_kunz_trials_causal(
    mat_path: Path,
    mode_tag: str,
    prior_mu: Optional[np.ndarray] = None,
    prior_sd: Optional[np.ndarray] = None,
    return_stats: bool = False,
):
    """Exact F3c strictly causal running standardization (ZERO future-bin lookahead, ZERO MLX import!)."""
    dat = scipy.io.loadmat(mat_path, squeeze_me=False)
    tx = dat["binnedTX"].astype(np.float64)
    sp = dat["spikePow"].astype(np.float64)
    raw_feat = np.concatenate([tx, sp], axis=1)
    blocks = np.squeeze(dat["blockNum"]).astype(int)
    go_epochs = dat["goTrialEpochs"]
    s_texts_raw = np.squeeze(dat["sentenceText"])

    file_mu = raw_feat.mean(axis=0, keepdims=True)
    file_sd = raw_feat.std(axis=0, keepdims=True) + 1e-4
    ref_mu = prior_mu if prior_mu is not None else file_mu
    ref_sd = prior_sd if prior_sd is not None else file_sd
    block_starts = {int(b): int(np.where(blocks == b)[0][0]) for b in np.unique(blocks)}
    cs1 = np.vstack([np.zeros((1, raw_feat.shape[1])), np.cumsum(raw_feat, axis=0)])
    cs2 = np.vstack([np.zeros((1, raw_feat.shape[1])), np.cumsum(raw_feat ** 2, axis=0)])

    N0 = 300.0
    trials = []
    T_max = raw_feat.shape[0]
    for i in range(go_epochs.shape[0]):
        s0 = max(0, int(go_epochs[i, 0]) - 1)
        s1 = min(T_max, int(go_epochs[i, 1]))
        if s1 <= s0 + 5:
            continue
        raw = _cell_str(s_texts_raw, i)
        clean = raw.lstrip("* ").strip()
        block_id = int(blocks[min(s0, len(blocks) - 1)])
        b0 = block_starts[block_id]
        n_past = max(0, s0 - b0)
        if n_past >= 50:
            sum1 = cs1[s0] - cs1[b0]
            sum2 = cs2[s0] - cs2[b0]
            w_tot = n_past + N0
            mu_c = (sum1 + N0 * np.ravel(ref_mu)) / w_tot
            var_past = np.maximum(sum2 / n_past - (sum1 / n_past) ** 2, 1e-6)
            var_c = (n_past * var_past + N0 * (np.ravel(ref_sd) ** 2)) / w_tot
            sd_c = np.sqrt(np.maximum(var_c, 1e-6)) + 1e-4
        else:
            mu_c = np.ravel(ref_mu)
            sd_c = np.ravel(ref_sd)
        X_tr = np.clip((raw_feat[s0:s1] - mu_c[None, :]) / sd_c[None, :], -8.0, 8.0)
        trials.append({
            "idx": i,
            "X": X_tr,
            "clean_text": clean,
            "words": _norm_words(clean),
            "block": block_id,
            "mode": mode_tag,
            "duration_bins": int(s1 - s0),
        })
    if return_stats:
        return trials, file_mu, file_sd
    return trials


def causal_online_ewma_rates(trials: List[dict], med_tr_img: float) -> List[float]:
    """Exact F3c strictly causal per-trial cadence estimator (trial t ONLY sees past 0..t-1)."""
    ratios: List[float] = []
    past_durs: List[float] = []
    for tr in trials:
        if not past_durs:
            r_t = 1.0
        else:
            raw_r = med_tr_img / float(np.median(past_durs))
            w_c = len(past_durs) / float(len(past_durs) + 5.0)
            r_t = float(np.clip(1.0 + w_c * (raw_r - 1.0), 0.55, 1.35))
        ratios.append(r_t)
        past_durs.append(float(tr["duration_bins"]))
    return ratios


def build_qa_options(gists: List[str]) -> Tuple[List[List[str]], List[int], List[List[int]]]:
    N = len(gists)
    foil_offset = N // 2
    all_opts, all_pos, all_foil_idxs = [], [], []
    for i in range(N):
        g_true = gists[i]
        used = {g_true}
        foils, f_idxs = [], []
        for cand in [(i + foil_offset) % N, (i + max(2, N // 3)) % N, (i + max(3, (2 * N) // 3)) % N]:
            j = cand
            while gists[j] in used:
                j = (j + 1) % N
            used.add(gists[j])
            foils.append(gists[j])
            f_idxs.append(j)
        pos4 = i % 4
        opts = list(foils)
        opts.insert(pos4, g_true)
        all_opts.append(opts)
        all_pos.append(pos4)
        all_foil_idxs.append(f_idxs)
    return all_opts, all_pos, all_foil_idxs


def eval_cc50k_qa_with_controls(
    hyps: List[List[str]],
    ruxy_items: List[dict],
    atlas: PurePhysics50KAtlas,
    y_mu_cc: np.ndarray,
) -> Dict[str, object]:
    """Exact F3c Zero-LLM CC_dirJW_50K QA4, QA2, 50-draw neutral derangement null, and foil0 swap."""
    gists = [r["abstract_intent"] for r in ruxy_items]
    all_opts, all_pos, all_foil_idxs = build_qa_options(gists)
    N = len(gists)
    sent_strs = [" ".join(h) for h in hyps]
    Y_hyp = np.stack([embed_text_cc50k(s, atlas) for s in sent_strs], axis=0)
    mu = np.ravel(y_mu_cc)
    Yh_c = Y_hyp - mu[None, :]
    Yh_c /= np.linalg.norm(Yh_c, axis=1, keepdims=True) + EPS

    g_map = {}
    for g in sorted(set(gists)):
        v = embed_text_cc50k(g, atlas) - mu
        g_map[g] = v / (np.linalg.norm(v) + EPS)

    def _score(donors: List[int]):
        h4, h2, m4 = [], [], []
        for i in range(N):
            yh = Yh_c[donors[i]]
            opts = all_opts[i]
            pos4 = all_pos[i]
            sims = [float(np.dot(yh, g_map[o])) for o in opts]
            h4.append(int(int(np.argmax(sims)) == pos4))
            f0_pos = opts.index(gists[all_foil_idxs[i][0]])
            h2.append(int(sims[pos4] > sims[f0_pos]))
            m4.append(float(sims[pos4] - np.mean([sims[k] for k in range(4) if k != pos4])))
        return h4, h2, m4

    h4, h2, m4 = _score(list(range(N)))
    rng = np.random.default_rng(2026)
    neut4, neut2 = [], []
    for _ in range(50):
        donors = []
        for i in range(N):
            banned = {gists[i]} | {gists[j] for j in all_foil_idxs[i]}
            cands = [k for k in range(N) if k != i and k not in all_foil_idxs[i] and gists[k] not in banned]
            donors.append(int(rng.choice(cands)))
        nh4, nh2, _ = _score(donors)
        neut4.append(float(np.mean(nh4)))
        neut2.append(float(np.mean(nh2)))
    ah4, ah2, _ = _score([all_foil_idxs[i][0] for i in range(N)])
    return {
        "qa4_hits": int(sum(h4)),
        "qa4_acc": round(float(np.mean(h4)), 4),
        "qa4_binom_p": float(stats.binomtest(sum(h4), N, 0.25, alternative="greater").pvalue),
        "qa2_hits": int(sum(h2)),
        "qa2_acc": round(float(np.mean(h2)), 4),
        "qa2_binom_p": float(stats.binomtest(sum(h2), N, 0.50, alternative="greater").pvalue),
        "mean_margin": round(float(np.mean(m4)), 4),
        "neutral_derangement_null_qa4_mean": round(float(np.mean(neut4)), 4),
        "neutral_derangement_null_qa2_mean": round(float(np.mean(neut2)), 4),
        "adversarial_foil0_swap_qa4": round(float(np.mean(ah4)), 4),
        "adversarial_foil0_swap_qa2": round(float(np.mean(ah2)), 4),
    }

OUT_JSON = _THIS_DIR / "results_pilot_i2_kunz_articulatory_manifold_v2.json"
OUT_OOF_JSON = KUNZ_DIR / "oof_kunz_t12_pilot_i2_v2.json"

# 2-state articulatory sub-phoneme state space:
#   state 0 = SIL
#   for phoneme p in 1..N_PH-1: onset = 2*p - 1, release = 2*p
N_SUB_STATES = 1 + 2 * (N_PH - 1)  # 79 physical states (1 SIL + 39*2 onset/release)
WORD_SUB_IDS: List[List[int]] = [
    [s for pid in WORD_PH_IDS[w] for s in (2 * pid - 1, 2 * pid)]
    for w in range(len(VOCAB))
]


def extract_kinematic_oscillator_features(
    X: np.ndarray,
    stride: int = 2,
    taps: Tuple[int, ...] = (-10, -5, 0, 5, 10),
) -> np.ndarray:
    """
    Pure-physics multi-scale kinematic oscillator bank:
      - Fast (`sigma=2.0`), mid (`sigma=5.0`), slow (`sigma=10.5`) Gaussian filter bank
      - 1st derivative (articulatory velocity `dX/dt`) + 2nd derivative (acceleration `d2X/dt2`)
      - Wider symmetric co-articulation context taps `[-10, -5, 0, +5, +10]` (+/-200ms @ 50 Hz)
    """
    T, C = X.shape
    x_fast = ndimage.gaussian_filter1d(X, sigma=2.0, axis=0, mode="nearest")
    x_mid = ndimage.gaussian_filter1d(X, sigma=5.0, axis=0, mode="nearest")
    x_slow = ndimage.gaussian_filter1d(X, sigma=10.5, axis=0, mode="nearest")
    x_vel = np.gradient(x_fast, axis=0)
    x_acc = np.gradient(x_vel, axis=0)

    idx = np.arange(0, T, stride)
    feats = [x_slow[idx], x_mid[idx], x_vel[idx], x_acc[idx]]
    for dt in taps:
        j = np.clip(idx + dt, 0, T - 1)
        feats.append(x_fast[j])
    return np.hstack(feats)  # (T_s, 9 * 256 = 2304)


def sentence_to_forced_substates(words: List[str]) -> Tuple[List[int], List[bool]]:
    """Builds 2-state articulatory forced-alignment sequence `[SIL, w1_s1..w1_s2k, SIL_opt, ...]`."""
    states = [SIL_ID]
    optional = [True]
    for wi, w in enumerate(words):
        for sid in WORD_SUB_IDS[W2ID[w]]:
            states.append(sid)
            optional.append(False)
        if wi < len(words) - 1:
            states.append(SIL_ID)
            optional.append(True)
    states.append(SIL_ID)
    optional.append(True)
    return states, optional


def uniform_init_substates(T: int, words: List[str]) -> np.ndarray:
    subs = [sid for w in words for sid in WORD_SUB_IDS[W2ID[w]]]
    M = len(subs)
    out = np.full(T, SIL_ID, dtype=np.int32)
    a = min(T - 1, max(1, int(round(0.06 * T))))
    b = max(a + 1, int(round(0.94 * T)))
    for t in range(a, b):
        k = min(M - 1, int((t - a) * M / max(1, b - a)))
        out[t] = subs[k]
    return out


def viterbi_force_align_substates(
    log_emit: np.ndarray,
    states: List[int],
    optional: List[bool],
    self_bonus: float = 0.08,
) -> np.ndarray:
    T = log_emit.shape[0]
    S = len(states)
    NEG = -1e18
    dp = np.full((T, S), NEG, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = log_emit[0, states[0]]
    if S > 1 and optional[0]:
        dp[0, 1] = log_emit[0, states[1]]

    for t in range(1, T):
        em_t = log_emit[t]
        prev = dp[t - 1]
        for s in range(S):
            st = states[s]
            best_v = prev[s] + self_bonus
            best_p = s
            if s >= 1 and prev[s - 1] > best_v:
                best_v = prev[s - 1]
                best_p = s - 1
            if s >= 2 and optional[s - 1] and prev[s - 2] > best_v:
                best_v = prev[s - 2]
                best_p = s - 2
            dp[t, s] = best_v + em_t[st]
            bp[t, s] = best_p

    cur = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, max(0, S - 2)] else max(0, S - 2)
    path_s = np.zeros(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path_s[t] = cur
        cur = int(bp[t, cur])
    return np.array([states[s] for s in path_s], dtype=np.int32)


def _spd_pow(C: np.ndarray, power: float, reg: float = 0.08) -> np.ndarray:
    Cs = 0.5 * (C + C.T)
    d = Cs.shape[0]
    tr = float(np.trace(Cs)) / float(d)
    Cr = (1.0 - reg) * Cs + reg * max(tr, 1e-6) * np.eye(d)
    ev, U = np.linalg.eigh(Cr)
    ev = np.maximum(ev, 1e-6)
    return (U * (ev ** power)[None, :]) @ U.T


class ArticulatoryManifoldPhonemeField:
    """
    Pure-Physics 2-State Articulatory Trajectory Field with Cross-Modality Riemannian CORAL
    + Orthogonal Procrustes Alignment (`Attempted -> Imagined`) and Dual Shrinkage-LDA + Ridge Blend!
    """

    def __init__(
        self,
        n_states: int = N_SUB_STATES,
        n_svd: int = 240,
        lda_shrink: float = 0.14,
        ridge_alpha: float = 600.0,
        ridge_blend: float = 0.30,
        prior_scale: float = 0.65,
        use_coral_procrustes: bool = True,
    ):
        self.n_states = n_states
        self.n_svd = n_svd
        self.lda_shrink = lda_shrink
        self.ridge_alpha = ridge_alpha
        self.ridge_blend = ridge_blend
        self.prior_scale = prior_scale
        self.use_coral_procrustes = use_coral_procrustes

        self.mu_att = None
        self.sd_att = None
        self.mu_img = None
        self.sd_img = None
        self.V_svd = None
        self.M_att_to_img = None  # Exact CORAL + O(D) Procrustes operator aligning Attempted -> Imagined!
        self.W_lda = None
        self.b_lda = None
        self.W_ridge = None
        self.b_ridge = None
        self.log_prior = None

    def _project_raw(self, F: np.ndarray, mode: str, mu_override: Optional[np.ndarray] = None) -> np.ndarray:
        if mode == "attempted":
            Z = ((F - self.mu_att) / self.sd_att) @ self.V_svd
            if self.M_att_to_img is not None:
                Z = Z @ self.M_att_to_img
            return Z
        mu_use = mu_override if mu_override is not None else self.mu_img
        return ((F - mu_use) / self.sd_img) @ self.V_svd

    def fit_from_alignments(
        self,
        F_list: List[np.ndarray],
        modes: List[str],
        y_list: List[np.ndarray],
        att_weight: float = 0.70,
    ) -> "ArticulatoryManifoldPhonemeField":
        idx_att = [i for i, m in enumerate(modes) if m == "attempted"]
        idx_img = [i for i, m in enumerate(modes) if m == "imagined"]
        X_img = np.vstack([F_list[i] for i in idx_img])
        self.mu_img = X_img.mean(axis=0, keepdims=True)
        self.sd_img = X_img.std(axis=0, keepdims=True) + 1e-4

        X_att = np.vstack([F_list[i] for i in idx_att]) if idx_att else None
        if X_att is not None:
            self.mu_att = X_att.mean(axis=0, keepdims=True)
            self.sd_att = X_att.std(axis=0, keepdims=True) + 1e-4
        else:
            self.mu_att, self.sd_att = self.mu_img, self.sd_img

        # Build shared cortical eigenmodes via exact truncated covariance eigendecomposition
        Z_std_list = [
            (F - (self.mu_att if m == "attempted" else self.mu_img)) / (self.sd_att if m == "attempted" else self.sd_img)
            for F, m in zip(F_list, modes)
        ]
        X_all = np.vstack(Z_std_list)
        cov = (X_all.T @ X_all) / max(1, len(X_all))
        D_raw = cov.shape[0]
        k = min(self.n_svd, D_raw)
        _, evecs = sp_eigh(cov, subset_by_index=[D_raw - k, D_raw - 1])
        self.V_svd = evecs[:, ::-1]

        # Cross-Modality Riemannian CORAL + Phoneme-Prototype Orthogonal Procrustes (`Attempted -> Imagined`)!
        self.M_att_to_img = None
        if self.use_coral_procrustes and idx_att:
            Z_img_0 = np.vstack([Z_std_list[i] for i in idx_img]) @ self.V_svd
            Z_att_0 = np.vstack([Z_std_list[i] for i in idx_att]) @ self.V_svd
            y_img_0 = np.concatenate([y_list[i] for i in idx_img])
            y_att_0 = np.concatenate([y_list[i] for i in idx_att])

            # Step 1: Riemannian covariance whitening/coloring transport (CORAL: C_att^{-1/2} C_img^{1/2})
            C_img = (Z_img_0.T @ Z_img_0) / max(1, len(Z_img_0))
            C_att = (Z_att_0.T @ Z_att_0) / max(1, len(Z_att_0))
            M_coral = _spd_pow(C_att, -0.5, reg=0.12) @ _spd_pow(C_img, 0.5, reg=0.12)
            Z_att_c = Z_att_0 @ M_coral

            # Step 2: Shared-state Orthogonal Procrustes rotation Q* in O(k) aligning attempted -> imagined state prototypes!
            P_att, P_img = [], []
            for c in range(self.n_states):
                ma = y_att_0 == c
                mi = y_img_0 == c
                if np.sum(ma) >= 8 and np.sum(mi) >= 8:
                    P_att.append(Z_att_c[ma].mean(0))
                    P_img.append(Z_img_0[mi].mean(0))
            if len(P_att) >= 12:
                R_proc, _ = orthogonal_procrustes(np.stack(P_att, axis=0), np.stack(P_img, axis=0))
                # Damp rotation slightly toward identity for regularization: polar projection of (0.65 R + 0.35 I)
                U_p, _, Vt_p = np.linalg.svd(0.65 * R_proc + 0.35 * np.eye(k), full_matrices=False)
                R_reg = U_p @ Vt_p
                self.M_att_to_img = M_coral @ R_reg
            else:
                self.M_att_to_img = M_coral

        Z_all = np.vstack([self._project_raw(F, m) for F, m in zip(F_list, modes)])
        y_all = np.concatenate(y_list, axis=0)
        w_all = np.concatenate([
            np.full(len(y), att_weight if m == "attempted" else 1.0, dtype=np.float64)
            for y, m in zip(y_list, modes)
        ])

        N, D = Z_all.shape
        S = self.n_states
        means = np.zeros((S, D), dtype=np.float64)
        priors = np.zeros(S, dtype=np.float64)
        w_sum_total = float(np.sum(w_all))
        Sw = np.zeros((D, D), dtype=np.float64)

        for c in range(S):
            m = y_all == c
            wc = w_all[m]
            wsum = float(np.sum(wc))
            if wsum > 1e-6:
                priors[c] = wsum / w_sum_total
                mu_c = (wc[:, None] * Z_all[m]).sum(axis=0) / wsum
                means[c] = mu_c
                diff = Z_all[m] - mu_c[None, :]
                Sw += (diff.T * wc[None, :]) @ diff
            else:
                priors[c] = 1e-6

        Sw /= max(1.0, w_sum_total)
        tr_avg = float(np.trace(Sw)) / float(D)
        Sw_reg = (1.0 - self.lda_shrink) * Sw + self.lda_shrink * tr_avg * np.eye(D)
        W_lda = np.linalg.solve(Sw_reg, means.T).T
        log_p = np.log(np.maximum(priors, 1e-6))
        b_lda = -0.5 * np.sum(means * W_lda, axis=1) + log_p
        self.W_lda = W_lda
        self.b_lda = b_lda
        self.log_prior = log_p

        # Closed-form weighted multi-class Ridge calibrator (exact linear discriminative complement to LDA!)
        if self.ridge_blend > 0.0:
            Y_oh = np.zeros((N, S), dtype=np.float64)
            Y_oh[np.arange(N), y_all] = 1.0
            y_bar = (w_all[:, None] * Y_oh).sum(axis=0, keepdims=True) / w_sum_total
            z_bar = (w_all[:, None] * Z_all).sum(axis=0, keepdims=True) / w_sum_total
            Zc = Z_all - z_bar
            Yc = Y_oh - y_bar
            ZtWZ = (Zc.T * w_all[None, :]) @ Zc
            ZtWY = (Zc.T * w_all[None, :]) @ Yc
            W_r = np.linalg.solve(ZtWZ + self.ridge_alpha * np.eye(D), ZtWY)  # (D, S)
            self.W_ridge = W_r.T  # (S, D)
            self.b_ridge = y_bar.ravel() - self.W_ridge @ z_bar.ravel()
        return self

    def frame_log_likelihoods(
        self,
        F: np.ndarray,
        mode: str = "imagined",
        temp: float = 0.35,
        mu_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Z = self._project_raw(F, mode=mode, mu_override=mu_override)
        # 1. Tempered Shrinkage-LDA log-posteriors
        logits_lda = temp * (Z @ self.W_lda.T + self.b_lda[None, :])
        logits_lda -= np.max(logits_lda, axis=1, keepdims=True)
        lp_lda = logits_lda - np.log(np.sum(np.exp(logits_lda), axis=1, keepdims=True) + EPS)

        if self.ridge_blend > 0.0 and self.W_ridge is not None:
            # 2. Tempered closed-form ridge log-posteriors (scaled to match LDA logit variance)
            raw_r = Z @ self.W_ridge.T + self.b_ridge[None, :]
            logits_r = 4.0 * raw_r
            logits_r -= np.max(logits_r, axis=1, keepdims=True)
            lp_r = logits_r - np.log(np.sum(np.exp(logits_r), axis=1, keepdims=True) + EPS)
            log_post = (1.0 - self.ridge_blend) * lp_lda + self.ridge_blend * lp_r
        else:
            log_post = lp_lda

        return log_post - self.prior_scale * self.log_prior[None, :]


def train_em_substate_field(
    trials: List[dict],
    n_em_iters: int = 4,
    stride: int = 2,
    rate_stretch_att: float = 1.65,
    use_coral_procrustes: bool = True,
    ridge_blend: float = 0.30,
) -> ArticulatoryManifoldPhonemeField:
    F_list, modes, states_list, opt_list, y_align = [], [], [], [], []
    for tr in trials:
        X = resample_trial_rate(tr["X"], rate_stretch_att) if tr["mode"] == "attempted" else tr["X"]
        F = extract_kinematic_oscillator_features(X, stride=stride)
        F_list.append(F)
        modes.append(tr["mode"])
        st, op = sentence_to_forced_substates(tr["words"])
        states_list.append(st)
        opt_list.append(op)
        y_align.append(uniform_init_substates(len(F), tr["words"]))

    N = len(trials)
    half_a = [i for i in range(N) if i % 2 == 0]
    half_b = [i for i in range(N) if i % 2 == 1]

    for _ in range(n_em_iters):
        field_a = ArticulatoryManifoldPhonemeField(
            use_coral_procrustes=use_coral_procrustes, ridge_blend=ridge_blend
        ).fit_from_alignments([F_list[i] for i in half_a], [modes[i] for i in half_a], [y_align[i] for i in half_a])
        field_b = ArticulatoryManifoldPhonemeField(
            use_coral_procrustes=use_coral_procrustes, ridge_blend=ridge_blend
        ).fit_from_alignments([F_list[i] for i in half_b], [modes[i] for i in half_b], [y_align[i] for i in half_b])
        new_align = list(y_align)
        for i in half_b:
            le = field_a.frame_log_likelihoods(F_list[i], mode=modes[i])
            new_align[i] = viterbi_force_align_substates(le, states_list[i], opt_list[i])
        for i in half_a:
            le = field_b.frame_log_likelihoods(F_list[i], mode=modes[i])
            new_align[i] = viterbi_force_align_substates(le, states_list[i], opt_list[i])
        y_align = new_align

    return ArticulatoryManifoldPhonemeField(
        use_coral_procrustes=use_coral_procrustes, ridge_blend=ridge_blend
    ).fit_from_alignments(F_list, modes, y_align)


def decode_50word_substate_beam(
    log_emit: np.ndarray,
    lm: TrainOnlyWordNGramLM,
    bag_scores: Optional[np.ndarray] = None,
    lm_weight: float = 4.0,
    word_ins_pen: float = -3.0,
    bag_weight: float = 2.5,
    sil_bonus: float = 0.3,
    self_bonus: float = 0.08,
    beam_width: int = 60,
) -> Tuple[List[str], float]:
    """Exact DP beam search over 2-state articulatory word lattice returning `(words, length_norm_score)`."""
    T = log_emit.shape[0]
    BOS, EOS = lm.BOS, lm.EOS
    W = len(VOCAB)
    w_lens = [len(WORD_SUB_IDS[w]) for w in range(W)]
    bag_vec = np.zeros(W, dtype=np.float64) if bag_scores is None else bag_scores

    sil_beam: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {
        (BOS, BOS): (float(log_emit[0, SIL_ID]) + sil_bonus, ())
    }
    word_beam: Dict[Tuple[int, int, int, int], Tuple[float, Tuple[int, ...]]] = {}
    for w in range(W):
        sc0 = float(log_emit[0, WORD_SUB_IDS[w][0]]) + lm_weight * lm.log_prob(BOS, BOS, w) + word_ins_pen + bag_weight * float(bag_vec[w])
        word_beam[(w, 0, BOS, BOS)] = (sc0, ())

    def _keep(d: dict, key, val):
        old = d.get(key)
        if old is None or val[0] > old[0]:
            d[key] = val

    for t in range(1, T):
        em_t = log_emit[t]
        next_sil: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {}
        next_word: Dict[Tuple[int, int, int, int], Tuple[float, Tuple[int, ...]]] = {}

        em_sil = float(em_t[SIL_ID]) + sil_bonus
        for (p2, p1), (sc, hist) in sil_beam.items():
            _keep(next_sil, (p2, p1), (sc + em_sil + self_bonus, hist))
            if len(hist) < 9:
                for w in range(W):
                    rep = -3.0 if (len(hist) > 0 and hist[-1] == w) else 0.0
                    sc_w = sc + float(em_t[WORD_SUB_IDS[w][0]]) + lm_weight * lm.log_prob(p2, p1, w) + word_ins_pen + bag_weight * float(bag_vec[w]) + rep
                    _keep(next_word, (w, 0, p2, p1), (sc_w, hist))

        completed_now: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {}
        for (w, k, p2, p1), (sc, hist) in word_beam.items():
            subs = WORD_SUB_IDS[w]
            Lw = w_lens[w]
            _keep(next_word, (w, k, p2, p1), (sc + float(em_t[subs[k]]) + self_bonus, hist))
            if k + 1 < Lw:
                _keep(next_word, (w, k + 1, p2, p1), (sc + float(em_t[subs[k + 1]]), hist))
            else:
                nh = hist + (w,)
                nk = (p1, w)
                _keep(completed_now, nk, (sc, nh))
                _keep(next_sil, nk, (sc + em_sil, nh))

        if completed_now:
            top_c = sorted(completed_now.items(), key=lambda kv: -kv[1][0])[: max(12, beam_width // 2)]
            for (p2, p1), (sc, hist) in top_c:
                if len(hist) >= 9:
                    continue
                for w in range(W):
                    rep = -3.0 if (len(hist) > 0 and hist[-1] == w) else 0.0
                    sc_w = sc + float(em_t[WORD_SUB_IDS[w][0]]) + lm_weight * lm.log_prob(p2, p1, w) + word_ins_pen + bag_weight * float(bag_vec[w]) + rep
                    _keep(next_word, (w, 0, p2, p1), (sc_w, hist))

        sil_beam = dict(sorted(next_sil.items(), key=lambda kv: -kv[1][0])[:beam_width]) if len(next_sil) > beam_width else next_sil
        max_ws = beam_width * 7
        word_beam = dict(sorted(next_word.items(), key=lambda kv: -kv[1][0])[:max_ws]) if len(next_word) > max_ws else next_word

    cands: List[Tuple[float, Tuple[int, ...]]] = []
    for (p2, p1), (sc, hist) in sil_beam.items():
        if len(hist) > 0:
            cands.append((sc + lm_weight * lm.log_prob(p2, p1, EOS), hist))
    for (w, k, p2, p1), (sc, hist) in word_beam.items():
        if k == w_lens[w] - 1:
            nh = hist + (w,)
            cands.append((sc + lm_weight * lm.log_prob(p1, w, EOS), nh))

    if not cands:
        return ["i"], -1e9
    best_sc, best_hist = max(cands, key=lambda x: x[0])
    return [VOCAB[w] for w in best_hist], float(best_sc / max(1, T))


def fit_coral_word_bag_prior(
    tr_att: List[dict],
    tr_img: List[dict],
    target_trials: List[dict],
    causal_online_drift: bool = True,
) -> np.ndarray:
    """
    Upgraded pure-physics global 50-word detector using 10-bin trajectory descriptors +
    attempted->imagined Riemannian CORAL covariance alignment + optional strictly-causal
    past-only target mean tracking (zero labels, zero future lookahead!).
    """
    X_cat = np.vstack([tr["X"] for tr in (tr_att + tr_img)])
    _, _, Vt = np.linalg.svd(X_cat - X_cat.mean(axis=0, keepdims=True), full_matrices=False)
    sp = Vt[:28].T

    def _f(trs):
        F, Y = [], []
        for tr in trs:
            F.append(extract_trajectory_descriptor(tr["X"], n_bins=10, spatial_basis=sp)[0])
            b = np.zeros(len(VOCAB), dtype=np.float64)
            for w in tr["words"]:
                if w in W2ID:
                    b[W2ID[w]] = 1.0
            Y.append(b)
        return np.stack(F), np.stack(Y)

    F_att, Y_att = _f(tr_att)
    F_img, Y_img = _f(tr_img)
    F_te, _ = _f(target_trials)

    ma, sa = F_att.mean(0, keepdims=True), F_att.std(0, keepdims=True) + 1e-6
    mi, si = F_img.mean(0, keepdims=True), F_img.std(0, keepdims=True) + 1e-6
    Fa_z = (F_att - ma) / sa
    Fi_z = (F_img - mi) / si

    # Strictly causal online drift tracking on target_trials (trial t uses ONLY trials 0..t-1!)
    F_te_z = np.zeros_like(F_te)
    run_sum = np.zeros((1, F_te.shape[1]), dtype=np.float64)
    prior_n = 25.0
    for t in range(len(F_te)):
        if causal_online_drift and t > 0:
            mu_t = (prior_n * mi + run_sum) / (prior_n + float(t))
        else:
            mu_t = mi
        F_te_z[t] = (F_te[t : t + 1] - mu_t) / si
        run_sum += F_te[t : t + 1]

    F_tr_z = np.vstack([0.85 * Fa_z, Fi_z])
    Y_tr = np.vstack([Y_att, Y_img])
    ymu = Y_tr.mean(0, keepdims=True)
    G = F_tr_z @ F_tr_z.T
    W = np.linalg.solve(G + 60.0 * np.eye(len(F_tr_z)), Y_tr - ymu)
    P = (F_te_z @ F_tr_z.T) @ W + ymu
    return (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + EPS)


def decode_trials_causal(
    trials: List[dict],
    field: ArticulatoryManifoldPhonemeField,
    lm: TrainOnlyWordNGramLM,
    bag_priors: np.ndarray,
    base_rates: List[float],
    cfg: dict,
    causal_mu_drift: bool = True,
    multi_rate_warps: Tuple[float, ...] = (1.0,),
    stride: int = 2,
) -> List[List[str]]:
    """
    Strictly causal trial-by-trial decoding:
      - `causal_mu_drift`: updates `mu_img` ONLY from strictly past trials `0..t-1` (zero labels, zero lookahead!).
      - `multi_rate_warps`: evaluates each single trial at candidate physical speaking rates and selects
        the highest length-normalized acoustic+LM beam score (100% single-trial causal!).
    """
    hyps: List[List[str]] = []
    # Causal frame-mean drift accumulator (weighted by N0=3500 training frames)
    n0_frames = 3500.0
    run_f_sum = np.zeros_like(field.mu_img)
    run_f_cnt = 0.0

    for i, tr in enumerate(trials):
        mu_cur = (n0_frames * field.mu_img + run_f_sum) / (n0_frames + run_f_cnt) if (causal_mu_drift and run_f_cnt > 0) else field.mu_img
        best_words, best_sc = ["i"], -1e18
        F_base = None
        for wm in multi_rate_warps:
            r_eff = float(np.clip(base_rates[i] * wm, 0.40, 1.35))
            Xr = resample_trial_rate(tr["X"], r_eff)
            F = extract_kinematic_oscillator_features(Xr, stride=stride)
            if abs(wm - 1.0) < 1e-6:
                F_base = F
            le = field.frame_log_likelihoods(F, mode="imagined", mu_override=mu_cur)
            w_hat, sc_norm = decode_50word_substate_beam(
                le,
                lm,
                bag_scores=bag_priors[i] if cfg["bag_weight"] > 0 else None,
                lm_weight=cfg["lm_weight"],
                word_ins_pen=cfg["word_ins_pen"],
                bag_weight=cfg["bag_weight"],
                sil_bonus=cfg["sil_bonus"],
                beam_width=60,
            )
            if sc_norm > best_sc:
                best_sc = sc_norm
                best_words = w_hat
        hyps.append(best_words)
        if F_base is not None:
            run_f_sum += F_base.sum(axis=0, keepdims=True)
            run_f_cnt += float(len(F_base))
    return hyps


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT I2] Pure-Physics 2-State Articulatory Manifold + CORAL/Procrustes on Kunz T12 Inner Speech ===")
    tr_att, att_mu, att_sd = load_kunz_trials_causal(KUNZ_DIR / "t12.2023.11.28_attempted_50words.mat", "attempted", return_stats=True)
    tr_img, img_mu, img_sd = load_kunz_trials_causal(KUNZ_DIR / "t12.2023.11.28_imagined_50words.mat", "imagined", return_stats=True)
    ev_img = load_kunz_trials_causal(KUNZ_DIR / "t12.2023.11.28_imagined_50words_eval.mat", "imagined", prior_mu=img_mu, prior_sd=img_sd)

    # Strict F3c validation split: 160 imagined + 200 attempted -> 40 internal imagined val (ZERO eval contact!)
    val_tr_img = tr_img[:160]
    val_img = tr_img[160:]
    val_refs = [t["words"] for t in val_img]
    eval_refs = [t["words"] for t in ev_img]
    med_tr_img = float(np.median([t["duration_bins"] for t in val_tr_img]))
    med_full_img = float(np.median([t["duration_bins"] for t in tr_img]))
    val_rates = causal_online_ewma_rates(val_img, med_tr_img)
    ev_rates_causal = causal_online_ewma_rates(ev_img, med_full_img)

    print(f"  Loaded strict causal trials: tr_att={len(tr_att)}, tr_img={len(tr_img)} (160 tr / 40 val), ev_img={len(ev_img)}")

    # 1. STRICT TRAIN-ONLY VALIDATION ABLATION & CONFIG LOCK (ZERO EVAL CONTACT!)
    print("\n--- [1] Strict Train-Only Validation (`n=40` imagined holdout) Architecture & Hyperparam Lock ---")
    lm_val = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + val_tr_img)])
    bag_val = fit_coral_word_bag_prior(tr_att, val_tr_img, val_img, causal_online_drift=True)

    # Compare pure-physics field architectures strictly on val (n=40)
    arch_val_results = {}
    best_arch_name, best_arch_wer, best_arch_field = "", 1e9, None
    default_cfg = {"lm_weight": 4.0, "word_ins_pen": -3.0, "bag_weight": 2.5, "sil_bonus": 0.3}
    for aname, use_cp, rblend in (
        ("substate2_lda_only", False, 0.0),
        ("substate2_coral_proc_lda", True, 0.0),
        ("substate2_coral_proc_lda_ridge30", True, 0.30),
    ):
        tf = time.perf_counter()
        fld = train_em_substate_field(tr_att + val_tr_img, n_em_iters=4, use_coral_procrustes=use_cp, ridge_blend=rblend)
        hyps_v = decode_trials_causal(val_img, fld, lm_val, bag_val, val_rates, default_cfg, causal_mu_drift=True, multi_rate_warps=(1.0,))
        mv = eval_decoded_sentences(val_refs, hyps_v)
        arch_val_results[aname] = {**mv, "elapsed_s": round(time.perf_counter() - tf, 1)}
        print(f"  Val [{aname:34s}]: WER={mv['wer']:.4f}, F1={mv['word_f1']:.4f}, Exact={mv['exact_hits']}/40, <=1w={mv['within_1_word']}/40")
        if mv["wer"] < best_arch_wer:
            best_arch_wer, best_arch_name, best_arch_field = mv["wer"], aname, fld

    # Compact decoder grid strictly on `n=40` val using the val-winning architecture
    grid_cfgs = [
        {"lm_weight": 3.5, "word_ins_pen": -2.5, "bag_weight": 2.0, "sil_bonus": 0.25},
        {"lm_weight": 4.0, "word_ins_pen": -3.0, "bag_weight": 2.5, "sil_bonus": 0.30},
        {"lm_weight": 4.5, "word_ins_pen": -3.5, "bag_weight": 2.5, "sil_bonus": 0.30},
        {"lm_weight": 4.5, "word_ins_pen": -4.0, "bag_weight": 3.0, "sil_bonus": 0.35},
        {"lm_weight": 5.0, "word_ins_pen": -4.0, "bag_weight": 3.0, "sil_bonus": 0.35},
    ]
    grid_log = []
    locked_cfg, best_g_wer = grid_cfgs[0], 1e9
    for cfg in grid_cfgs:
        hyps_v = decode_trials_causal(val_img, best_arch_field, lm_val, bag_val, val_rates, cfg, causal_mu_drift=True, multi_rate_warps=(1.0,))
        mv = eval_decoded_sentences(val_refs, hyps_v)
        grid_log.append({"cfg": cfg, "val_metrics": mv})
        if mv["wer"] < best_g_wer:
            best_g_wer, locked_cfg = mv["wer"], cfg

    # Test multi-rate physical warping strictly on val (`n=40`) before locking!
    hyps_v_mr = decode_trials_causal(val_img, best_arch_field, lm_val, bag_val, val_rates, locked_cfg, causal_mu_drift=True, multi_rate_warps=(0.88, 1.0, 1.14))
    mv_mr = eval_decoded_sentences(val_refs, hyps_v_mr)
    use_multirate = mv_mr["wer"] < best_g_wer
    locked_warps = (0.88, 1.0, 1.14) if use_multirate else (1.0,)
    print(
        f"  LOCKED ON VAL (n=40): arch={best_arch_name}, cfg={locked_cfg}, "
        f"single_rate WER={best_g_wer:.4f} vs multi_rate WER={mv_mr['wer']:.4f} -> locked_warps={locked_warps}"
    )

    # 2. REFIT ON FULL TRAINING SET (`tr_att + tr_img`) AND EVALUATE ONCE ON HELD-OUT `ev_img` (`n=100`)!
    print("\n--- [2] Refitting Locked Pure-Physics Architecture on Full Train & Evaluating Held-Out `ev_img` (n=100) ---")
    use_cp_lock = "coral_proc" in best_arch_name
    rblend_lock = 0.30 if "ridge30" in best_arch_name else 0.0
    full_field = train_em_substate_field(tr_att + tr_img, n_em_iters=4, use_coral_procrustes=use_cp_lock, ridge_blend=rblend_lock)
    lm_full = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + tr_img)])
    bag_ev = fit_coral_word_bag_prior(tr_att, tr_img, ev_img, causal_online_drift=True)

    atlas = PurePhysics50KAtlas()
    y_mu_cc = np.mean([embed_text_cc50k(t["clean_text"], atlas) for t in (tr_att + tr_img)], axis=0)
    ruxy_items = json.load(open(RUXY_TRIALS, "r", encoding="utf-8"))["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]
    # Strict sentence-order assertion (exact F3c hygiene!)
    assert len(ev_img) == len(ruxy_items) == 100
    for idx_i, (tr, ri) in enumerate(zip(ev_img, ruxy_items)):
        assert tr["words"] == _norm_words(ri["true_sentence"]), f"Mismatch at {idx_i}: {tr['words']} vs {ri['true_sentence']}"

    med_ev_img_transductive = float(np.median([t["duration_bins"] for t in ev_img]))
    batch_rates_transductive = [med_full_img / med_ev_img_transductive] * len(ev_img)
    native_rates = [1.0] * len(ev_img)

    # Pre-registered PRIMARY arm (100% locked on val!) + declared SECONDARY/REFERENCE diagnostic arms
    arms_spec = [
        ("PRIMARY_i2_causal_online_val_locked", "CAUSAL_ONLINE", ev_rates_causal, True, locked_warps, locked_cfg),
        ("SECONDARY_i2_causal_online_nodrift", "CAUSAL_ONLINE", ev_rates_causal, False, locked_warps, locked_cfg),
        ("SECONDARY_i2_causal_native_val_locked", "CAUSAL_NATIVE", native_rates, True, locked_warps, locked_cfg),
        ("SECONDARY_i2_causal_online_nobag", "CAUSAL_ONLINE", ev_rates_causal, True, locked_warps, {**locked_cfg, "bag_weight": 0.0}),
        ("REFERENCE_TRANSDUCTIVE_i2_batch_locked", "TRANSDUCTIVE_BATCH", batch_rates_transductive, True, locked_warps, locked_cfg),
    ]
    arms_out = {}
    primary_hyps = None
    tr_img_set = {" ".join(t["words"]) for t in tr_img}
    for aname, ctag, r_vec, cdrift, warps, cfg in arms_spec:
        hyps = decode_trials_causal(ev_img, full_field, lm_full, bag_ev, r_vec, cfg, causal_mu_drift=cdrift, multi_rate_warps=warps)
        dm = eval_decoded_sentences(eval_refs, hyps)
        qa = eval_cc50k_qa_with_controls(hyps, ruxy_items, atlas, y_mu_cc)
        our_exact = {i for i in range(100) if hyps[i] == ev_img[i]["words"]}
        our_exact_novel = {i for i in our_exact if " ".join(ev_img[i]["words"]) not in tr_img_set}
        ruxy_e2e_exact = {i for i in range(100) if _norm_words(ruxy_items[i]["e2e_cot_decoded"]) == ev_img[i]["words"]}
        ruxy_lat_exact = {i for i in range(100) if _norm_words(ruxy_items[i].get("full_cot_decoded", "")) == ev_img[i]["words"]}
        if aname == "PRIMARY_i2_causal_online_val_locked":
            primary_hyps = hyps
        arms_out[aname] = {
            "causality": ctag,
            "causal_mu_drift": cdrift,
            "warps": list(warps),
            "decode_metrics": dm,
            "exact_novel_of_98": len(our_exact_novel),
            "exact_novel_missed_by_ruxy_e2e": len(our_exact_novel - ruxy_e2e_exact),
            "exact_novel_missed_by_ruxy_lattice": len(our_exact_novel - ruxy_lat_exact),
            "zero_llm_cc50k_qa": qa,
        }
        print(
            f"  [{aname:38s}] WER={dm['wer']:.4f} (F3c=0.6290) | F1={dm['word_f1']:.4f} (F3c=0.5532) | "
            f"Exact={dm['exact_hits']}/100 (novel={len(our_exact_novel)}, F3c=8) | <=1w={dm['within_1_word']}/100 (F3c=29) | "
            f"CC50K QA4={qa['qa4_hits']}/100 (F3c=46, p={qa['qa4_binom_p']:.2e}) | QA2={qa['qa2_hits']}/100 (F3c=70)"
        )

    # Save OOF decoded sentences for primary arm
    if primary_hyps is not None:
        oof_records = [
            {
                "idx": i,
                "target": " ".join(tr["words"]),
                "decoded": " ".join(h),
                "word_edit_dist": word_edit_distance(tr["words"], h),
            }
            for i, (tr, h) in enumerate(zip(ev_img, primary_hyps))
        ]
        OUT_OOF_JSON.write_text(json.dumps(oof_records, indent=2), encoding="utf-8")

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Kunz et al. (Cell 2025) T12 Pure Inner Speech (100 held-out eval sentences, strict causal online)",
        "f3c_audited_baseline_reference": {
            "wer": 0.6290,
            "word_f1": 0.5532,
            "exact_hits": 8,
            "within_1_word": 29,
            "zero_llm_cc50k_qa4": 46,
            "zero_llm_cc50k_qa2": 70,
        },
        "train_only_val_architecture_ablation": arch_val_results,
        "train_only_val_grid": grid_log,
        "train_only_val_multirate_check": mv_mr,
        "locked_primary_spec": {
            "arch": best_arch_name,
            "cfg": locked_cfg,
            "warps": list(locked_warps),
        },
        "arms": arms_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()

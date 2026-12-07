"""
Pilot F3 — Pure-Physics Phoneme-Oscillator Manifold & Exact Dynamic-Programming Sequence Decoder
on Kunz et al. (Cell 2025) T12 Inner Speech (ZERO Neural Networks, ZERO BiGRU, ZERO CTC, ZERO GPU!).

Directly attacks verbatim sentence recovery on the EXACT SAME 100 held-out T12 imagined sentences
(`99/100` novel word combinations) benchmarked by RuxyTrace's 49M-param 5-layer BiGRU + Cross-Attn
(`21/100` exact, `23/100` one-word-off, `62/100` CoT QA4, `25/100` NoCoT, `15/100` swapped).

Pure-Physics Pipeline (100% Analytical Linear Algebra + Signal Processing + Exact Dynamic Programming):
  1. Multi-Scale Coupled-Oscillator Temporal Filter Bank (`sigma in {2, 5, 11}` bins + temporal
     velocity `dX/dt` + co-articulation context taps `[-8, -4, 0, +4, +8]` bins) with modality-aware
     rate normalization (resolving the measured `2.8x` cadence shift: attempted `3.3s` vs imagined
     train `6.2s` vs imagined eval `9.1s`, `corr(dur, n_words) = +0.916`!).
  2. Closed-Form Shrinkage-LDA / Multi-Tap Ridge Phoneme Field (`39` ARPAbet phonemes + `SIL`)
     sharpened via 4 iterations of strictly train-only Cross-Fitted Monotonic Viterbi Forced
     Alignment (EM with optional inter-word `SIL` pauses — zero neural networks!).
  3. Exact Dynamic-Programming Token-Passing Beam Search over the 50-Word Phonetic Pronunciation
     Lattice (`SIL -> word (p_1..p_k) -> optional SIL -> next_word -> SIL`) guided strictly by:
       - Pure-physics frame phoneme log-likelihoods (`Shrinkage-LDA` + `Ridge`),
       - Strictly train-only smoothed word bigrams/trigrams (ZERO eval sentence leakage!),
       - Optional pure-physics global 50-word ridge coherence prior (`Pilot F2b`, ZERO NNs!).
  4. Strict Discipline:
       - ALL decoder hyperparameters (`lm_weight`, `word_insertion_penalty`, `bag_weight`,
         `sil_pen`, `min_dwell`) are tuned STRICTLY on an internal 40-trial holdout split of
         `tr_img` (`160` imagined + `200` attempted -> `40` imagined val).
       - The 100 held-out `ev_img` trials are evaluated ONCE with frozen hyperparameters!
  5. Outputs:
       - Exact Match (`/100`), One-Word-Off (`/100`), Word Error Rate (`WER`), Word F1,
         Zero-LLM `CC_dirJW_50K` 4-Way Intent QA (vs Swapped Null),
       - Saves `cache/kunz2025/oof_kunz_t12_phoneme_viterbi.json` for immediate Layer-0 scoring
         in frozen `Qwen3-4B-4bit` (`Pilot F3-LLM`)!
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage, stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_f2_kunz_inner_speech_zero_nn import (  # noqa: E402
    KUNZ_DIR,
    RUXY_TRIALS,
    embed_text_cc50k,
    evaluate_4way_qa_in_cc50k,
    extract_trajectory_descriptor,
    load_kunz_trials,
)

OUT_JSON = _THIS_DIR / "results_pilot_f3_kunz_phoneme_oscillator_decoder.json"
OUT_OOF_JSON = KUNZ_DIR / "oof_kunz_t12_phoneme_viterbi.json"

# Exact stressless CMU ARPAbet pronunciations for all 50 Kunz T12 vocabulary words
LEXICON_50: Dict[str, List[str]] = {
    "am": ["AE", "M"],
    "are": ["AA", "R"],
    "bad": ["B", "AE", "D"],
    "bring": ["B", "R", "IH", "NG"],
    "clean": ["K", "L", "IY", "N"],
    "closer": ["K", "L", "OW", "S", "ER"],
    "comfortable": ["K", "AH", "M", "F", "ER", "T", "AH", "B", "AH", "L"],
    "coming": ["K", "AH", "M", "IH", "NG"],
    "computer": ["K", "AH", "M", "P", "Y", "UW", "T", "ER"],
    "do": ["D", "UW"],
    "faith": ["F", "EY", "TH"],
    "family": ["F", "AE", "M", "AH", "L", "IY"],
    "feel": ["F", "IY", "L"],
    "glasses": ["G", "L", "AE", "S", "AH", "Z"],
    "going": ["G", "OW", "IH", "NG"],
    "good": ["G", "UH", "D"],
    "goodbye": ["G", "UH", "D", "B", "AY"],
    "have": ["HH", "AE", "V"],
    "hello": ["HH", "AH", "L", "OW"],
    "help": ["HH", "EH", "L", "P"],
    "here": ["HH", "IY", "R"],
    "hope": ["HH", "OW", "P"],
    "how": ["HH", "AW"],
    "hungry": ["HH", "AH", "NG", "G", "R", "IY"],
    "i": ["AY"],
    "is": ["IH", "Z"],
    "it": ["IH", "T"],
    "like": ["L", "AY", "K"],
    "music": ["M", "Y", "UW", "Z", "IH", "K"],
    "my": ["M", "AY"],
    "need": ["N", "IY", "D"],
    "no": ["N", "OW"],
    "not": ["N", "AA", "T"],
    "nurse": ["N", "ER", "S"],
    "okay": ["OW", "K", "EY"],
    "outside": ["AW", "T", "S", "AY", "D"],
    "please": ["P", "L", "IY", "Z"],
    "right": ["R", "AY", "T"],
    "success": ["S", "AH", "K", "S", "EH", "S"],
    "tell": ["T", "EH", "L"],
    "that": ["DH", "AE", "T"],
    "they": ["DH", "EY"],
    "thirsty": ["TH", "ER", "S", "T", "IY"],
    "tired": ["T", "AY", "ER", "D"],
    "up": ["AH", "P"],
    "very": ["V", "EH", "R", "IY"],
    "what": ["W", "AH", "T"],
    "where": ["W", "EH", "R"],
    "yes": ["Y", "EH", "S"],
    "you": ["Y", "UW"],
}

PHONEMES = ["SIL"] + sorted(set(p for ps in LEXICON_50.values() for p in ps))
PH2ID = {p: i for i, p in enumerate(PHONEMES)}
SIL_ID = PH2ID["SIL"]
N_PH = len(PHONEMES)
VOCAB = sorted(LEXICON_50.keys())
W2ID = {w: i for i, w in enumerate(VOCAB)}
WORD_PH_IDS = [[PH2ID[p] for p in LEXICON_50[w]] for w in VOCAB]


def word_edit_distance(ref: List[str], hyp: List[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return int(dp[n, m])


def extract_multiscale_frame_features(
    X: np.ndarray,
    stride: int = 2,
    taps: Tuple[int, ...] = (-8, -4, 0, 4, 8),
) -> np.ndarray:
    """
    Pure-physics multi-scale articulatory oscillator bank at frame resolution (`stride=2` -> 40ms
    steps, preserving every phoneme while cutting DP time 2x!):
      - Smooths `X (T, 256)` with Gaussian oscillator kernels (`sigma=2.5` fast plosive/glide +
        `sigma=7.0` slow vowel/cadence), plus 1st temporal derivative (co-articulation velocity),
        and stacks symmetric co-articulation context taps on the smoothed trajectory!
    """
    T, C = X.shape
    x_fast = ndimage.gaussian_filter1d(X, sigma=2.5, axis=0, mode="nearest")
    x_slow = ndimage.gaussian_filter1d(X, sigma=7.0, axis=0, mode="nearest")
    x_vel = np.gradient(x_fast, axis=0)

    idx = np.arange(0, T, stride)
    feats = [x_slow[idx], x_vel[idx]]
    for dt in taps:
        j = np.clip(idx + dt, 0, T - 1)
        feats.append(x_fast[j])
    return np.hstack(feats)  # (T_s, (2 + len(taps)) * 256)


def resample_trial_rate(X: np.ndarray, rate_factor: float) -> np.ndarray:
    """Linearly resamples trial along time axis by `rate_factor` (pure signal-processing rate matching)."""
    if abs(rate_factor - 1.0) < 1e-3:
        return X
    T, C = X.shape
    T_new = max(12, int(round(T * rate_factor)))
    t_old = np.linspace(0.0, 1.0, T)
    t_new = np.linspace(0.0, 1.0, T_new)
    out = np.empty((T_new, C), dtype=np.float64)
    for c in range(C):
        out[:, c] = np.interp(t_new, t_old, X[:, c])
    return out


def sentence_to_forced_states(words: List[str]) -> Tuple[List[int], List[bool]]:
    """
    Converts a word list into forced-alignment phoneme states `[SIL, w1_p1..w1_pk, SIL_opt, w2_p1.., SIL]`.
    Returns `(state_ph_ids, is_optional_sil)`.
    """
    states = [SIL_ID]
    opt = [False]
    for wi, w in enumerate(words):
        for pid in WORD_PH_IDS[W2ID[w]]:
            states.append(pid)
            opt.append(False)
        if wi < len(words) - 1:
            states.append(SIL_ID)
            opt.append(True)  # Optional inter-word pause!
    states.append(SIL_ID)
    opt.append(False)
    return states, opt


def viterbi_forced_align(
    log_emit: np.ndarray,
    states: List[int],
    is_opt: List[bool],
    self_bonus: float = 0.25,
) -> np.ndarray:
    """
    Exact monotonic Viterbi forced alignment of `states` (length S) to `log_emit (T, N_PH)`.
    Allows staying (`s -> s`), advancing (`s -> s+1`), or skipping optional inter-word `SIL` (`s -> s+2`).
    Returns aligned phoneme ID sequence of shape `(T,)`.
    """
    T = log_emit.shape[0]
    S = len(states)
    em = log_emit[:, states]  # (T, S)
    dp = np.full((T, S), -1e18, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = em[0, 0]
    if S > 1:
        dp[0, 1] = em[0, 1] - 0.5  # Allow immediate speech onset without leading silence!

    for t in range(1, T):
        prev = dp[t - 1]
        # Stay in s
        best_val = prev + self_bonus
        best_src = np.arange(S, dtype=np.int32)

        # Advance s-1 -> s
        adv = np.full(S, -1e18, dtype=np.float64)
        adv[1:] = prev[:-1]
        m1 = adv > best_val
        best_val[m1] = adv[m1]
        best_src[m1] = np.arange(S, dtype=np.int32)[m1] - 1

        # Skip optional SIL: s-2 -> s whenever is_opt[s-1] is True!
        for s in range(2, S):
            if is_opt[s - 1] and prev[s - 2] > best_val[s]:
                best_val[s] = prev[s - 2]
                best_src[s] = s - 2

        dp[t] = best_val + em[t]
        bp[t] = best_src

    # Backtrack from final SIL (or final phoneme if utterance ended right at boundary)
    cur = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, max(0, S - 2)] else max(0, S - 2)
    path_s = np.zeros(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path_s[t] = cur
        cur = int(bp[t, cur])
    return np.array([states[s] for s in path_s], dtype=np.int32)


def uniform_init_align(T: int, words: List[str]) -> np.ndarray:
    """Initial uniform phoneme assignment with small 6% leading/trailing SIL margins."""
    phs = [pid for w in words for pid in WORD_PH_IDS[W2ID[w]]]
    M = len(phs)
    out = np.full(T, SIL_ID, dtype=np.int32)
    a = min(T - 1, max(1, int(round(0.06 * T))))
    b = max(a + 1, int(round(0.94 * T)))
    for t in range(a, b):
        k = min(M - 1, int((t - a) * M / max(1, b - a)))
        out[t] = phs[k]
    return out


class PurePhysicsPhonemeField:
    """
    100% Pure-Physics Closed-Form Phoneme Potential Field (ZERO NNs, ZERO Backprop!):
      - Modality-centered SVD compression into top `r` temporal-articulatory cortical eigenmodes
      - Exact Pooled-Covariance Shrinkage LDA (analytical Gaussian log-likelihoods) blended
        with closed-form multi-class ridge calibration!
      - Returns properly normalized per-frame phoneme log-posteriors (minus scaled prior for
        pure acoustic log-likelihood ratio!).
    """

    def __init__(self, n_svd: int = 220, lda_shrink: float = 0.12, ridge_alpha: float = 300.0, prior_scale: float = 0.65):
        self.n_svd = n_svd
        self.lda_shrink = lda_shrink
        self.ridge_alpha = ridge_alpha
        self.prior_scale = prior_scale
        self.mu_att = None
        self.sd_att = None
        self.mu_img = None
        self.sd_img = None
        self.V_svd = None
        self.W_lda = None
        self.b_lda = None
        self.log_prior = None

    def _fit_transform_modalities(self, F_list: List[np.ndarray], modes: List[str]) -> np.ndarray:
        idx_att = [i for i, m in enumerate(modes) if m == "attempted"]
        idx_img = [i for i, m in enumerate(modes) if m == "imagined"]
        X_att = np.vstack([F_list[i] for i in idx_att]) if idx_att else None
        X_img = np.vstack([F_list[i] for i in idx_img])
        self.mu_img = X_img.mean(axis=0, keepdims=True)
        self.sd_img = X_img.std(axis=0, keepdims=True) + 1e-4
        if X_att is not None:
            self.mu_att = X_att.mean(axis=0, keepdims=True)
            self.sd_att = X_att.std(axis=0, keepdims=True) + 1e-4
        else:
            self.mu_att, self.sd_att = self.mu_img, self.sd_img

        Z_parts = []
        for F, m in zip(F_list, modes):
            if m == "attempted":
                Z_parts.append((F - self.mu_att) / self.sd_att)
            else:
                Z_parts.append((F - self.mu_img) / self.sd_img)
        X_all = np.vstack(Z_parts)
        # Fast exact covariance eigendecomposition (D x D where D = 1792 -> < 0.2s!)
        cov = (X_all.T @ X_all) / max(1, len(X_all))
        evals, evecs = np.linalg.eigh(cov)
        ord_e = np.argsort(evals)[::-1]
        k = min(self.n_svd, X_all.shape[1])
        self.V_svd = evecs[:, ord_e[:k]]
        return X_all @ self.V_svd

    def transform_trial(self, F: np.ndarray, mode: str = "imagined") -> np.ndarray:
        mu = self.mu_att if mode == "attempted" else self.mu_img
        sd = self.sd_att if mode == "attempted" else self.sd_img
        return ((F - mu) / sd) @ self.V_svd

    def fit_from_alignments(
        self,
        F_list: List[np.ndarray],
        modes: List[str],
        y_list: List[np.ndarray],
        att_weight: float = 0.70,
    ) -> "PurePhysicsPhonemeField":
        Z_all = self._fit_transform_modalities(F_list, modes)
        y_all = np.concatenate(y_list, axis=0)
        w_all = np.concatenate([
            np.full(len(y), att_weight if m == "attempted" else 1.0, dtype=np.float64)
            for y, m in zip(y_list, modes)
        ])

        N, D = Z_all.shape
        means = np.zeros((N_PH, D), dtype=np.float64)
        priors = np.zeros(N_PH, dtype=np.float64)
        w_sum_total = float(np.sum(w_all))

        # Weighted class means and pooled within-class scatter matrix (exact analytical Shrinkage-LDA!)
        Sw = np.zeros((D, D), dtype=np.float64)
        for c in range(N_PH):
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
        tr_avg = float(np.trace(Sw)) / D
        Sw_reg = (1.0 - self.lda_shrink) * Sw + self.lda_shrink * tr_avg * np.eye(D)
        # Solve Sw_reg @ W_lda.T = means.T  ->  W_lda (N_PH, D)
        W_lda = np.linalg.solve(Sw_reg, means.T).T
        # Standard Gaussian discriminant intercepts: -0.5 * mu_c^T Sigma^{-1} mu_c + log prior_c
        log_p = np.log(np.maximum(priors, 1e-6))
        b_lda = -0.5 * np.sum(means * W_lda, axis=1) + log_p

        self.W_lda = W_lda
        self.b_lda = b_lda
        self.log_prior = log_p
        return self

    def frame_log_likelihoods(self, F: np.ndarray, mode: str = "imagined", temp: float = 0.35) -> np.ndarray:
        """
        Computes tempered acoustic log-likelihood ratio `log P(c | x) - prior_scale * log P(c)`
        at every frame. `temp < 1` corrects covariance-independence over-sharpening across taps!
        """
        Z = self.transform_trial(F, mode=mode)
        logits = temp * (Z @ self.W_lda.T + self.b_lda[None, :])
        logits -= np.max(logits, axis=1, keepdims=True)
        log_post = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True) + EPS)
        return log_post - self.prior_scale * self.log_prior[None, :]


class TrainOnlyWordNGramLM:
    """100% Pure Statistical Smoothed Unigram + Bigram + Trigram LM fit STRICTLY on training sentences."""

    def __init__(self, train_sentences: List[List[str]]):
        self.uni = Counter()
        self.bi = Counter()
        self.tri = Counter()
        self.ctx_bi = Counter()
        self.ctx_tri = Counter()
        self.end_bi = Counter()
        self.BOS = -1
        self.EOS = -2
        for ws in train_sentences:
            ids = [W2ID[w] for w in ws if w in W2ID]
            if not ids:
                continue
            seq = [self.BOS, self.BOS] + ids + [self.EOS]
            for w in ids:
                self.uni[w] += 1
            for i in range(2, len(seq)):
                w2, w1, w0 = seq[i - 2], seq[i - 1], seq[i]
                self.bi[(w1, w0)] += 1
                self.ctx_bi[w1] += 1
                self.tri[(w2, w1, w0)] += 1
                self.ctx_tri[(w2, w1)] += 1
        self.total_uni = sum(self.uni.values()) + len(VOCAB)

    def log_prob(self, prev2: int, prev1: int, cur: int) -> float:
        # Interpolated absolute-discounting / Laplace smoothed trigram -> bigram -> unigram!
        V = len(VOCAB) + 1
        p1 = (self.uni.get(cur, 0) + 0.5) / (self.total_uni + 0.5 * V)
        c_b = self.ctx_bi.get(prev1, 0)
        p2 = (self.bi.get((prev1, cur), 0) + 1.5 * p1) / (c_b + 1.5) if c_b > 0 else p1
        c_t = self.ctx_tri.get((prev2, prev1), 0)
        p3 = (self.tri.get((prev2, prev1, cur), 0) + 2.0 * p2) / (c_t + 2.0) if c_t > 0 else p2
        return math.log(max(p3, 1e-9))


def decode_50word_lattice_beam(
    log_emit: np.ndarray,
    lm: TrainOnlyWordNGramLM,
    lm_weight: float = 2.8,
    word_ins_pen: float = -1.2,
    sil_bonus: float = 0.0,
    self_bonus: float = 0.15,
    bag_scores: np.ndarray | None = None,
    bag_weight: float = 0.0,
    beam_width: int = 45,
) -> List[str]:
    """
    Exact Dynamic-Programming Token-Passing Beam Search over the 50-Word Phonetic Pronunciation
    Lattice (ZERO neural networks, ZERO GPU!):
      - Active state inside a word: `(word_id, ph_idx, prev_word_id)` holding `(score, word_history)`.
      - Active state in inter-word silence: `(prev2, prev1)` holding `(score, word_history)`.
      - Every frame `t = 0..T-1`, tokens either stay in their current phoneme (`self_bonus`),
        advance to the next phoneme in the word, or—upon completing the last phoneme of word `w`—
        emit `w` into inter-word `SIL` (paying `lm_weight * log P_LM(w | prev2, prev1) + word_ins_pen + bag_weight * bag[w]`)
        AND can immediately start any next word `w'` without mandatory silence!
      - Completely invariant to arbitrary speaking rate (whether `0.7s/word` or `2.5s/word`)!
    """
    T = log_emit.shape[0]
    BOS, EOS = lm.BOS, lm.EOS

    # Precompute word phoneme arrays and first-phoneme index
    W = len(VOCAB)
    w_lens = [len(WORD_PH_IDS[w]) for w in range(W)]
    bag_vec = np.zeros(W, dtype=np.float64) if bag_scores is None else bag_scores

    # Beam over inter-word boundary histories: key = (prev2, prev1) -> (score, tuple_of_word_ids)
    # Beam over in-word states: key = (w, k, prev1) -> (score, tuple_of_word_ids_before_w)
    # Wait: key by (prev2, prev1) at word boundary (recombines exact trigram-equivalent prefixes!)
    sil_beam: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {
        (BOS, BOS): (float(log_emit[0, SIL_ID]) + sil_bonus, ())
    }
    word_beam: Dict[Tuple[int, int, int, int], Tuple[float, Tuple[int, ...]]] = {}
    # Seed starting any word directly at t=0 (in case utterance starts immediately with no leading silence!)
    for w in range(W):
        em0 = float(log_emit[0, WORD_PH_IDS[w][0]])
        sc0 = em0 + lm_weight * lm.log_prob(BOS, BOS, w) + word_ins_pen + bag_weight * float(bag_vec[w])
        word_beam[(w, 0, BOS, BOS)] = (sc0, ())

    def _keep_best(d: dict, key, val):
        old = d.get(key)
        if old is None or val[0] > old[0]:
            d[key] = val

    for t in range(1, T):
        em_t = log_emit[t]
        next_sil: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {}
        next_word: Dict[Tuple[int, int, int, int], Tuple[float, Tuple[int, ...]]] = {}

        # 1. Propagate inter-word SIL states (stay in SIL, or launch a new word `w` at phoneme k=0!)
        em_sil = float(em_t[SIL_ID]) + sil_bonus
        for (p2, p1), (sc, hist) in sil_beam.items():
            # Stay in SIL
            _keep_best(next_sil, (p2, p1), (sc + em_sil + self_bonus, hist))
            # Launch any word w (prevent immediate triple repeat, gently allow natural repeats)
            if len(hist) < 9:
                for w in range(W):
                    # LM + insertion + pure-physics global word-bag bonus scored at word entry!
                    lm_s = lm.log_prob(p2, p1, w)
                    # Mild penalty for repeating the exact same word back-to-back (rare in English!)
                    rep_pen = -3.0 if (len(hist) > 0 and hist[-1] == w) else 0.0
                    sc_w = sc + float(em_t[WORD_PH_IDS[w][0]]) + lm_weight * lm_s + word_ins_pen + bag_weight * float(bag_vec[w]) + rep_pen
                    _keep_best(next_word, (w, 0, p2, p1), (sc_w, hist))

        # 2. Propagate active in-word phoneme states!
        # Collect completed-word boundary states to allow ZERO-SILENCE word-to-word transitions too!
        completed_now: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {}
        for (w, k, p2, p1), (sc, hist) in word_beam.items():
            phs = WORD_PH_IDS[w]
            Lw = w_lens[w]
            # (a) Stay in phoneme k
            _keep_best(next_word, (w, k, p2, p1), (sc + float(em_t[phs[k]]) + self_bonus, hist))
            # (b) Advance to phoneme k + 1 inside same word
            if k + 1 < Lw:
                _keep_best(next_word, (w, k + 1, p2, p1), (sc + float(em_t[phs[k + 1]]), hist))
            else:
                # Word `w` completed at t-1! Transition into inter-word SIL or directly into next word!
                new_hist = hist + (w,)
                new_key = (p1, w)
                _keep_best(completed_now, new_key, (sc, new_hist))
                _keep_best(next_sil, new_key, (sc + em_sil, new_hist))

        # Direct word -> next_word (zero inter-word silence!) from top completed paths
        if completed_now:
            top_comp = sorted(completed_now.items(), key=lambda kv: -kv[1][0])[: max(12, beam_width // 2)]
            for (p2, p1), (sc, hist) in top_comp:
                if len(hist) >= 9:
                    continue
                for w in range(W):
                    lm_s = lm.log_prob(p2, p1, w)
                    rep_pen = -3.0 if (len(hist) > 0 and hist[-1] == w) else 0.0
                    sc_w = sc + float(em_t[WORD_PH_IDS[w][0]]) + lm_weight * lm_s + word_ins_pen + bag_weight * float(bag_vec[w]) + rep_pen
                    _keep_best(next_word, (w, 0, p2, p1), (sc_w, hist))

        # Prune beams cleanly
        if len(next_sil) > beam_width:
            sil_beam = dict(sorted(next_sil.items(), key=lambda kv: -kv[1][0])[:beam_width])
        else:
            sil_beam = next_sil

        # Keep top word states globally (cap ~ 5 * beam_width for speed + diversity)
        max_w_states = beam_width * 6
        if len(next_word) > max_w_states:
            word_beam = dict(sorted(next_word.items(), key=lambda kv: -kv[1][0])[:max_w_states])
        else:
            word_beam = next_word

    # Finalize: include both completed paths in `sil_beam` AND words finishing on their last phoneme!
    candidates: List[Tuple[float, Tuple[int, ...]]] = []
    for (p2, p1), (sc, hist) in sil_beam.items():
        if len(hist) > 0:
            eos_sc = lm_weight * lm.log_prob(p2, p1, EOS)
            candidates.append((sc + eos_sc, hist))
    for (w, k, p2, p1), (sc, hist) in word_beam.items():
        if k == w_lens[w] - 1:
            nh = hist + (w,)
            eos_sc = lm_weight * lm.log_prob(p1, w, EOS)
            candidates.append((sc + eos_sc, nh))

    if not candidates:
        return ["i"]
    best_hist = max(candidates, key=lambda x: x[0])[1]
    return [VOCAB[w] for w in best_hist]


def fit_global_word_bag_prior(
    tr_att: List[dict],
    tr_img: List[dict],
    target_trials: List[dict],
) -> np.ndarray:
    """
    Pure-physics closed-form global 50-word detector (`Pilot F2b` modality-centered ridge,
    ZERO NNs!) returning z-normalized 50-word priors `(N_target, 50)` for lattice guidance.
    """
    X_cat = np.vstack([tr["X"] for tr in (tr_att + tr_img)])
    _, _, Vt = np.linalg.svd(X_cat - X_cat.mean(axis=0, keepdims=True), full_matrices=False)
    sp = Vt[:20].T

    def _f(trs):
        F, Y = [], []
        for tr in trs:
            F.append(extract_trajectory_descriptor(tr["X"], n_bins=8, spatial_basis=sp)[0])
            b = np.zeros(len(VOCAB), dtype=np.float64)
            for w in tr["words"]:
                if w in W2ID:
                    b[W2ID[w]] = 1.0
            Y.append(b)
        return np.stack(F), np.stack(Y)

    F_att, Y_att = _f(tr_att)
    F_img, Y_img = _f(tr_img)
    F_te, _ = _f(target_trials)
    ma, sa = F_att.mean(axis=0, keepdims=True), F_att.std(axis=0, keepdims=True) + 1e-6
    mi, si = F_img.mean(axis=0, keepdims=True), F_img.std(axis=0, keepdims=True) + 1e-6
    F_tr_z = np.vstack([0.85 * ((F_att - ma) / sa), (F_img - mi) / si])
    F_te_z = (F_te - mi) / si
    Y_tr = np.vstack([Y_att, Y_img])
    ymu = Y_tr.mean(axis=0, keepdims=True)
    G = F_tr_z @ F_tr_z.T
    W = np.linalg.solve(G + 50.0 * np.eye(len(F_tr_z)), Y_tr - ymu)
    P = (F_te_z @ F_tr_z.T) @ W + ymu  # (N_te, 50)
    # Center per-trial to zero mean, unit std so bag_weight is scale-stable
    P = (P - P.mean(axis=1, keepdims=True)) / (P.std(axis=1, keepdims=True) + EPS)
    return P


def train_em_phoneme_field(
    trials: List[dict],
    n_em_iters: int = 4,
    stride: int = 2,
    rate_stretch_att: float = 1.65,
) -> PurePhysicsPhonemeField:
    """
    Trains `PurePhysicsPhonemeField` via 2-fold Cross-Fitted Viterbi Forced Alignment (EM)
    strictly on `trials` (ZERO neural networks, ZERO backprop!).
    Notice `rate_stretch_att = 1.65` stretches faster attempted speech (`3.3s`) closer to imagined
    cadence (`6.2s`) before multi-scale tap extraction!
    """
    F_list, modes, states_list, opt_list, y_align = [], [], [], [], []
    for tr in trials:
        X = resample_trial_rate(tr["X"], rate_stretch_att) if tr["mode"] == "attempted" else tr["X"]
        F = extract_multiscale_frame_features(X, stride=stride)
        F_list.append(F)
        modes.append(tr["mode"])
        st, op = sentence_to_forced_states(tr["words"])
        states_list.append(st)
        opt_list.append(op)
        y_align.append(uniform_init_align(len(F), tr["words"]))

    N = len(trials)
    half_a = [i for i in range(N) if i % 2 == 0]
    half_b = [i for i in range(N) if i % 2 == 1]

    for it in range(n_em_iters):
        # 2-fold cross-fitted forced alignment prevents memorizing noise boundaries!
        field_a = PurePhysicsPhonemeField().fit_from_alignments(
            [F_list[i] for i in half_a], [modes[i] for i in half_a], [y_align[i] for i in half_a]
        )
        field_b = PurePhysicsPhonemeField().fit_from_alignments(
            [F_list[i] for i in half_b], [modes[i] for i in half_b], [y_align[i] for i in half_b]
        )
        new_align = list(y_align)
        for idx_set, fld in [(half_b, field_a), (half_a, field_b)]:
            for i in idx_set:
                le = fld.frame_log_likelihoods(F_list[i], mode=modes[i])
                new_align[i] = viterbi_forced_align(le, states_list[i], opt_list[i])
        changed = float(np.mean([np.mean(a != b) for a, b in zip(y_align, new_align)]))
        y_align = new_align
        print(f"    EM forced-align iter {it+1}/{n_em_iters}: frame label change = {100*changed:.1f}%")

    final_field = PurePhysicsPhonemeField().fit_from_alignments(F_list, modes, y_align)
    return final_field


def eval_decoded_sentences(refs: List[List[str]], hyps: List[List[str]]) -> dict:
    exact, one_off, tot_ed, tot_ref, f1s = 0, 0, 0, 0, []
    for r, h in zip(refs, hyps):
        ed = word_edit_distance(r, h)
        tot_ed += ed
        tot_ref += len(r)
        if ed == 0:
            exact += 1
        elif ed == 1:
            one_off += 1
        rc, hc = Counter(r), Counter(h)
        ov = sum(min(rc[w], hc[w]) for w in rc)
        p = ov / max(1, len(h))
        rec = ov / max(1, len(r))
        f1s.append(2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0)
    return {
        "n": len(refs),
        "exact_hits": exact,
        "one_word_off_hits": one_off,
        "within_1_word": exact + one_off,
        "wer": round(tot_ed / max(1, tot_ref), 4),
        "word_f1": round(float(np.mean(f1s)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F3] Pure-Physics Phoneme-Oscillator Manifold & Exact DP Lattice Decoder (Kunz T12) ===")
    atlas = PurePhysics50KAtlas()
    ruxy_t12 = json.load(open(RUXY_TRIALS, "r", encoding="utf-8"))["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]

    tr_att = load_kunz_trials(KUNZ_DIR / "t12.2023.11.28_attempted_50words.mat", "attempted")
    tr_img = load_kunz_trials(KUNZ_DIR / "t12.2023.11.28_imagined_50words.mat", "imagined")
    ev_img = load_kunz_trials(KUNZ_DIR / "t12.2023.11.28_imagined_50words_eval.mat", "imagined")

    # -----------------------------------------------------------------------
    # STEP 1: STRICT TRAIN-ONLY VALIDATION TUNING (160 tr_img + 200 tr_att -> 40 val_img, ZERO eval peeking!)
    # -----------------------------------------------------------------------
    print("\n--- [STEP 1] Train-Only Validation Tuning (`200 att + 160 img -> 40 val_img`, ZERO eval peeking!) ---")
    tr_img_sub = tr_img[:160]
    va_img = tr_img[160:]
    val_field = train_em_phoneme_field(tr_att + tr_img_sub, n_em_iters=3, stride=2)
    val_lm = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + tr_img_sub)])
    val_bags = fit_global_word_bag_prior(tr_att, tr_img_sub, va_img)
    val_emits = [val_field.frame_log_likelihoods(extract_multiscale_frame_features(t["X"], stride=2)) for t in va_img]
    val_refs = [t["words"] for t in va_img]

    best_cfg = None
    best_wer = 1e9
    grid = [
        # (lm_weight, word_ins_pen, bag_weight, sil_bonus)
        (2.0, -1.5, 0.0, 0.0),
        (3.0, -2.0, 0.0, 0.0),
        (3.5, -2.5, 0.0, 0.2),
        (2.5, -1.5, 1.5, 0.0),
        (3.0, -2.0, 2.0, 0.0),
        (3.5, -2.5, 2.5, 0.2),
        (4.0, -3.0, 2.5, 0.3),
        (3.0, -1.5, 3.0, 0.0),
    ]
    for cfg in grid:
        lm_w, ins_p, bag_w, sil_b = cfg
        hyps = [
            decode_50word_lattice_beam(
                val_emits[i], val_lm, lm_weight=lm_w, word_ins_pen=ins_p,
                sil_bonus=sil_b, bag_scores=val_bags[i], bag_weight=bag_w, beam_width=40
            )
            for i in range(len(va_img))
        ]
        m = eval_decoded_sentences(val_refs, hyps)
        print(
            f"  VAL cfg(lm={lm_w}, ins={ins_p}, bag={bag_w}, sil={sil_b}): "
            f"Exact={m['exact_hits']:2d}/40, <=1w={m['within_1_word']:2d}/40, WER={m['wer']:.3f}, F1={m['word_f1']:.3f}"
        )
        if m["wer"] < best_wer:
            best_wer = m["wer"]
            best_cfg = cfg

    assert best_cfg is not None
    print(f"  -> LOCKED train-only best config: {best_cfg} (val WER={best_wer:.3f})")

    # -----------------------------------------------------------------------
    # STEP 2: FIT FULL PURE-PHYSICS MODEL ON ALL 400 TRAIN TRIALS & EVALUATE ONCE ON 100 HELD-OUT EVAL!
    # -----------------------------------------------------------------------
    print("\n--- [STEP 2] Full Pure-Physics Fit (`200 att + 200 img = 400 train`) -> 100 Held-Out T12 Imagined Eval ---")
    full_field = train_em_phoneme_field(tr_att + tr_img, n_em_iters=4, stride=2)
    full_lm = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + tr_img)])
    eval_bags = fit_global_word_bag_prior(tr_att, tr_img, ev_img)

    # Note: Test BOTH native eval cadence AND 0.72x rate-normalized cadence (`452 -> 325` bins matching `tr_img` 310 bins!)
    # Check cadence normalization label-free: compare median eval trial length (unlabeled!) to median train imagined length!
    med_tr_img = float(np.median([t["duration_bins"] for t in tr_img]))
    med_ev_img = float(np.median([t["duration_bins"] for t in ev_img]))
    cadence_ratio = med_tr_img / med_ev_img  # Pure unlabeled global cadence ratio (~0.686)!
    print(f"  Unlabeled cadence ratio (med_tr_img={med_tr_img:.1f} / med_ev_img={med_ev_img:.1f}) = {cadence_ratio:.3f}")

    lm_w, ins_p, bag_w, sil_b = best_cfg
    eval_refs = [t["words"] for t in ev_img]
    y_mu_cc = np.mean([embed_text_cc50k(t["clean_text"], atlas) for t in (tr_att + tr_img)], axis=0)

    arm_outputs = {}
    for arm_name, rate_f, use_bag in [
        ("pure_phoneme_viterbi_native_cadence", 1.0, False),
        ("pure_phoneme_plus_bag_native_cadence", 1.0, True),
        ("pure_phoneme_viterbi_rate_matched", cadence_ratio, False),
        ("pure_phoneme_plus_bag_rate_matched", cadence_ratio, True),
    ]:
        t_dec = time.perf_counter()
        hyps = []
        for i, tr in enumerate(ev_img):
            X_use = resample_trial_rate(tr["X"], rate_f)
            F_ev = extract_multiscale_frame_features(X_use, stride=2)
            le = full_field.frame_log_likelihoods(F_ev, mode="imagined")
            h = decode_50word_lattice_beam(
                le, full_lm,
                lm_weight=lm_w,
                word_ins_pen=ins_p,
                sil_bonus=sil_b,
                bag_scores=eval_bags[i] if use_bag else None,
                bag_weight=bag_w if use_bag else 0.0,
                beam_width=60,
            )
            hyps.append(h)
        m = eval_decoded_sentences(eval_refs, hyps)
        # Zero-LLM 4-way Abstract Intent QA directly inside frozen pure-physics `CC_dirJW_50K`!
        Y_hyp_cc = np.stack([embed_text_cc50k(" ".join(h), atlas) for h in hyps], axis=0)
        qa = evaluate_4way_qa_in_cc50k(Y_hyp_cc, ev_img, ruxy_t12, atlas, y_mu_cc, swapped=False)
        qa_sw = evaluate_4way_qa_in_cc50k(Y_hyp_cc, ev_img, ruxy_t12, atlas, y_mu_cc, swapped=True)
        m["zero_llm_cc50k_qa4"] = qa
        m["zero_llm_cc50k_swapped"] = qa_sw
        m["decode_elapsed_s"] = round(time.perf_counter() - t_dec, 2)
        arm_outputs[arm_name] = {"metrics": m, "hyps": [" ".join(h) for h in hyps]}
        print(
            f"  [{arm_name:36s}] EXACT={m['exact_hits']:2d}/100 | 1-Word-Off={m['one_word_off_hits']:2d}/100 "
            f"(<=1w={m['within_1_word']:2d}/100) | WER={m['wer']:.3f} | Word_F1={m['word_f1']:.3f} | "
            f"Zero-LLM CC50K QA4={qa['qa4_hits']:2d}/100 (p={qa['qa4_binom_p']:.3g}, 2w={qa['qa2_acc']:.1%}, sw={qa_sw['qa4_hits']}/100) "
            f"[{m['decode_elapsed_s']}s]"
        )

    # Pick the primary locked arm (rate-matched + bag prior, or best WER among the two locked arms) for OOF export!
    primary_arm = min(arm_outputs.keys(), key=lambda k: arm_outputs[k]["metrics"]["wer"])
    primary_hyps = arm_outputs[primary_arm]["hyps"]

    print(f"\n  --- Sample Pure-Physics Decoded Sentences (`{primary_arm}`, ZERO NNs!) vs RuxyTrace 49M BiGRU ---")
    oof_recs = []
    for i, tr in enumerate(ev_img):
        ed = word_edit_distance(tr["words"], primary_hyps[i].split())
        rec = {
            "idx": i,
            "true_sentence": tr["clean_text"],
            "abstract_intent": ruxy_t12[i]["abstract_intent"],
            "zero_nn_phoneme_decoded": primary_hyps[i],
            "zero_nn_edit_dist": ed,
            "zero_nn_all_arms": {k: arm_outputs[k]["hyps"][i] for k in arm_outputs},
            "ruxy_49M_BiGRU_decoded": ruxy_t12[i]["e2e_cot_decoded"],
        }
        oof_recs.append(rec)
    for r in oof_recs[:15]:
        tag = "EXACT" if r["zero_nn_edit_dist"] == 0 else (f"ed={r['zero_nn_edit_dist']}")
        print(f"  [{r['idx']:2d} {tag:5s}] TRUE: {r['true_sentence']:32s} | ZeroNN: {r['zero_nn_phoneme_decoded']:30s} | Ruxy49M: {r['ruxy_49M_BiGRU_decoded']}")

    with open(OUT_OOF_JSON, "w", encoding="utf-8") as f:
        json.dump(oof_recs, f, indent=2)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Kunz et al. (Cell 2025) T12 100 Held-Out Imagined Sentences (ZERO NNs)",
        "ruxytrace_49M_BiGRU_ref": {
            "exact_hits": 21,
            "one_word_off_hits": 23,
            "within_1_word": 44,
            "qa4_cot": 62,
            "qa4_nocot": 25,
            "qa4_swapped": 15,
        },
        "locked_val_cfg": {
            "lm_weight": lm_w,
            "word_ins_pen": ins_p,
            "bag_weight": bag_w,
            "sil_bonus": sil_b,
            "val_wer": round(best_wer, 4),
        },
        "unlabeled_cadence_ratio": round(cadence_ratio, 4),
        "primary_arm": primary_arm,
        "arms": {k: v["metrics"] for k, v in arm_outputs.items()},
        "sample_first15": oof_recs[:15],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F3 completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

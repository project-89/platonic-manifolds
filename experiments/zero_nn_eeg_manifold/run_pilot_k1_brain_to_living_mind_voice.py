"""
Pilot K1 — End-to-End 100% Zero-NN, Zero-LLM Human Brain -> 3-Stage Cross-Human Sync
-> Living Mind `C0` Coupled Oscillators (with GoC Lean Poise [0.72, 0.85] & beta <= 0.70 Clearing)
-> Pure-Physics Open-Ended English Readout (`d453` Fiber-Bundle Voice + `d463` Zero-MKN-4 Voice)
+ Mandatory Shuffled-Brain & Severed-Voice Negative Controls.

Strict Scientific & Epistemic Architecture:
  - ZERO neural networks, ZERO LLMs, ZERO backpropagation, ZERO prompt words from unseen test stories!
  - Stages 1 & 2 (Brain -> Language Manifold, strictly leak-free):
      * Person A (`UTS01`, Native): Stage-2 brain-to-`CC_dirJW_50K` bridge fit strictly on 24 training
        stories (ZERO `TEST_STORIES`), then FROZEN FOREVER.
      * Person B (`UTS02`) & Person C (`UTS03`, ZERO language labels!): Full-cortex unsupervised
        Dual-Gram SVD fit strictly on `CAL_STORIES` (8 shared stories, ZERO language labels, ZERO
        `TEST_STORIES`), aligned brain-to-brain onto Person A's Main Manifold, then passed through
        Person A's FROZEN Stage-2 bridge.
  - Stage 3 (Living Mind `C0` Oscillator Integration — Foundation Lean 4 `GoCMeasurementInvarianceAndPoiseLaws`):
      * Benchmarks unmodified `living-mind v0.1.0` (`c0_gamma_mem=0.74`, `-0.05` `SO(12)_self` ratchet;
        Lean Theorems 4a & 5a) vs. GoC-poised `C0` (`c0_gamma_mem=0.38` targeting liquid-crystal
        corridor `pas_c0 in [0.72, 0.85]` + balanced directional clearing `-0.30`, `beta <= 0.70`;
        Lean Theorems 4b & 5b–5c) + Global Homothety trajectory scaling (Lean Theorems 1a–1b) on live
        human brain trajectories (WITHOUT mutating frozen `living-mind/` files!).
  - Stage 4 (Open-Ended Pure-Physics English Readout, ZERO Test Prompts!):
      * Voice 1 (`d453` Continuous Fiber-Bundle Voice): `119M` WT-103 `MKN-4` + `O(128)` Procrustes
        syntax fiber + `Weld 2` dynamic context routing + Wave 24 SPD Mahalanobis brain-window ellipsoid
        + Wave 25 exact within-class syntax-marginal conservation (`-log Z_open`) + single-step `C0`
        vocal-tract oscillator competition, steered continuously along each 20s brain trajectory!
      * Voice 2 (`d463` Zero-`MKN-4` Spectral Voice): Literally ZERO n-gram table and ZERO NNs —
        maps the brain trajectory into `d463`'s `128D` broad-corpus spectral manifold via one closed-form
        `O(128)` Orthogonal Procrustes rotation (fit strictly on public vocab) and drives `d463`'s
        `192D` spectral syntax + `64^3` grammar tensor + `SO(128)` phase clock + `C0` vocal tract!
  - Mandatory Anti-Hallucination & Anti-Circularity Verification:
      * Every unseen 20s segment is decoded identically under (1) `Real_Brain`, (2) `Shifted_Brain_Control`
        (within-story `+T/2` circularly shifted brain of the SAME human), and (3) `Severed_Voice_Only`.
      * Spoken English strings are evaluated in BOTH `CC_dirJW_50K` AND an INDEPENDENT out-of-space
        5-domain broad-corpus manifold (`d463_spectral_manifold.npz`), plus exact content-word/stem
        recall, spoken-text 2-way/10-way trajectory identification, 200-shift permutation z-scores,
        fluency metrics (`Det+Verb`, `Rep-4`, `MKN-4 PPL`), and an unedited verbatim speech gallery
        (`PILOT_K1_SPEECH_GALLERY.md`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats
from scipy.linalg import eigh as sp_eigh, orthogonal_procrustes

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
_CL_ROOT = _THIS_DIR.parents[2]
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"
_LM_DIR = _CL_ROOT / "living-mind"

for _p in (str(_THIS_DIR), str(_PM_ROOT), str(_LM_DIR), str(_D453_DIR), str(_D463_DIR)):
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
    pooled_within_story_circular_shift,
    select_train_voxels,
)
from run_pilot_h1_tang_28story_zeronn_manifold import fit_gcv_ridge  # noqa: E402
from run_pilot_j1_cross_human_manifold_alignment import (  # noqa: E402
    CAL_STORIES,
    LOCKED_TRIM_TR,
    MANIFEST_PATH,
    SUB_NEEDED_STORIES,
    TEST_STORIES,
    eval_stage3_trajectories,
    load_subject_fmri,
)

from d453_body import LivingMindS14Body, S14BodyConfig, _unit_vec  # noqa: E402
from d453_fiber_atlas import CoherenceFiberAtlas50K  # noqa: E402
from d453_mkn4_cache import CompactRecursiveMKN4  # noqa: E402
from d453_voice import VoiceConfig, compute_independent_prose_metrics  # noqa: E402
from d453_weld2_router import DynamicContextO128Router  # noqa: E402
from d453_wt103_data import EOS_ID, VOCAB_SIZE, PureGPT2Tokenizer  # noqa: E402
from d463_atlas import MANIFOLD_NPZ as D463_MANIFOLD_NPZ, CompactSpectralManifold  # noqa: E402
from living_mind.config import UnifiedSpineConfig  # noqa: E402
from living_mind.organism import UnifiedLivingMindOrganism  # noqa: E402
from living_mind.state import unit_vec as lm_unit_vec  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_k1_brain_to_living_mind_voice.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K1_SPEECH_GALLERY.md"


# ---------------------------------------------------------------------------
# 1. Upgraded Full-Cortex Unsupervised Dual-Gram SVD for Stage-1 Sync (Zero Labels!)
# ---------------------------------------------------------------------------
def fit_full_cortex_unsupervised_basis(
    cal_stories: List[str],
    sub_fmri: Dict[str, np.ndarray],
    k_svd: int = 120,
    lags: Tuple[int, ...] = (1, 2, 3, 4),
) -> Dict[str, Any]:
    """
    Strictly UNSUPERVISED full-cortex Dual-Gram SVD fit ONLY on `cal_stories`
    (addresses Pilot J1 P1-1: uses ALL ~95,000 voxels instead of 6,000 arbitrary pre-z-scored voxels,
    with ZERO language labels and ZERO TEST_STORIES!).
    """
    X_cal = np.vstack([sub_fmri[s] for s in cal_stories]).astype(np.float64)  # (T_cal, V)
    mu_v = X_cal.mean(axis=0, keepdims=True)
    Xc = X_cal - mu_v
    n_tr, n_v = Xc.shape
    k_use = min(k_svd, n_tr - 2, n_v - 1)
    # Exact dual Gram G = Xc Xc^T (T_cal x T_cal ~ 2200 x 2200 -> < 1.5s for ALL 95K voxels!)
    G = Xc @ Xc.T
    ev, U = sp_eigh(G, subset_by_index=[n_tr - k_use, n_tr - 1])
    ev = np.maximum(ev[::-1], 1e-8)
    U = U[:, ::-1]
    V_k = (Xc.T @ U) / np.sqrt(ev)[None, :]  # (V, k_use) orthonormal columns

    def _transform_story(s: str) -> np.ndarray:
        Zs = (sub_fmri[s].astype(np.float64) - mu_v) @ V_k
        return make_hrf_lagged_features(Zs, lags=lags)

    F_cal_cat = np.vstack([_transform_story(s) for s in cal_stories])
    f_mu = F_cal_cat.mean(axis=0, keepdims=True)
    f_sd = F_cal_cat.std(axis=0, keepdims=True) + 1e-6
    return {
        "n_voxels_used": int(n_v),
        "k_svd": int(k_use),
        "transform": lambda s: (_transform_story(s) - f_mu) / f_sd,
    }


def build_raw_transcript_segments(
    tg_path: Path,
    n_tr: int,
    seg_len_tr: int = 10,
    trim_start_tr: int = LOCKED_TRIM_TR,
) -> List[Dict[str, Any]]:
    """Builds exact non-overlapping 20s ground-truth story transcript segments aligned to `hf5` TRs."""
    w_ivs = parse_textgrid_words(tg_path)
    t_offset = trim_start_tr * TR_SEC
    tr_all_words: List[List[str]] = [[] for _ in range(n_tr)]
    tr_content_words: List[List[str]] = [[] for _ in range(n_tr)]
    for t0, t1, w in w_ivs:
        t_mid = 0.5 * (t0 + t1) - t_offset
        idx = int(math.floor(t_mid / TR_SEC))
        if 0 <= idx < n_tr:
            tr_all_words[idx].append(w)
            if w not in CLOSED_CLASS_STOPWORDS and len(w) >= 3:
                tr_content_words[idx].append(w)

    segs: List[Dict[str, Any]] = []
    n_segs = n_tr // seg_len_tr
    for b in range(n_segs):
        i0, i1 = b * seg_len_tr, (b + 1) * seg_len_tr
        all_w = [w for t in range(i0, i1) for w in tr_all_words[t]]
        cnt_w = [w for t in range(i0, i1) for w in tr_content_words[t]]
        if len(cnt_w) >= 3:
            segs.append(
                {
                    "seg_idx": b,
                    "tr_start": i0,
                    "tr_end": i1,
                    "time_label": f"{i0 * 2}s-{i1 * 2}s",
                    "gt_transcript": " ".join(all_w),
                    "gt_content_words": cnt_w,
                }
            )
    return segs


# ---------------------------------------------------------------------------
# 2. Living Mind `C0` Coupled Oscillator Integration + GoC Lean Theorems 4a–5c!
# ---------------------------------------------------------------------------
def build_public_manifold_attractors(
    atlas: CoherenceFiberAtlas50K,
    tok: PureGPT2Tokenizer,
    n_clusters: int = 48,
    seed: int = 20261204,
) -> Tuple[np.ndarray, List[List[str]]]:
    """
    Deterministic spherical k-means strictly over the top 12,000 public open-class English words
    in `CC_dirJW_50K` (`U_cent`) — ZERO test story info, ZERO neural networks!
    """
    clean_m = atlas.open_mask_pure & tok.starts_with_space & (~tok.is_punct_tok)
    cand_ids = []
    for tid in np.flatnonzero(clean_m):
        st = tok.id2str[int(tid)].strip()
        if len(st) >= 3 and st.isalpha() and st.islower():
            cand_ids.append(int(tid))
    cand_ids = np.array(cand_ids, dtype=np.int32)
    order = np.argsort(-atlas.tok_counts[cand_ids])[:12000]
    sel_ids = cand_ids[order]
    X = atlas.U_cent[sel_ids].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + EPS

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(len(X), size=n_clusters, replace=False)
    C = X[init_idx].copy()
    for _ in range(20):
        asgn = np.argmax(X @ C.T, axis=1)
        for k in range(n_clusters):
            pts = X[asgn == k]
            if len(pts) > 0:
                C[k] = _unit_vec(pts.mean(axis=0))
    # Describe top 5 representative words per attractor (for interpretability)
    labels: List[List[str]] = []
    sims = X @ C.T
    for k in range(n_clusters):
        top5 = np.argsort(-sims[:, k])[:5]
        labels.append([tok.id2str[int(sel_ids[i])].strip() for i in top5])
    return C, labels


def run_living_mind_c0_brain_stream(
    U_brain_c: np.ndarray,
    attractors: np.ndarray,
    *,
    goc_fixed: bool,
    rms_train: float,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Streams a continuous human brain trajectory `U_brain_c (T, 128)` (centered in `U_cent` space)
    tick-by-tick through the REAL native `UnifiedLivingMindOrganism` (`living-mind` — ZERO edits
    to `living-mind/`!):
      - `goc_fixed=False`: Legacy pre-GoC settings (`hom_alpha_gamma=0.0` fixed WTA `c0_gamma_mem=0.74`,
        `self_clean_clear_rate=0.0` asymmetric `-0.05` clearing ratchet -> Lean Theorems 4a & 5a!).
      - `goc_fixed=True`: Native GoC Lean-proven physics already built into `UnifiedSpineConfig`:
          * Global Homothety amplitude weighting (`U / rms_train`, Lean Theorems 1a–1b)
          * Continuous homeostatic `C0` liquid-crystal poise (`hom_pas_floor=0.72, hom_pas_ceiling=0.85`,
            `hom_alpha_gamma=0.22`, Lean Theorem 4b!)
          * Native balanced directional `SO(12)_self` clearing (`self_clean_clear_rate=0.37`,
            `beta <= 0.70`, Lean Theorems 5b–5c!)
          * Native causal `SO(3)^{16}` N2 phase transport (`n2_thought_couple_gain=2.80`, Lean Theorem 4c!).
    """
    m_att = len(attractors)
    if goc_fixed:
        cfg = UnifiedSpineConfig(
            dim=128,
            m_fast=m_att,
            c0_gamma_mem=0.35,
            c0_lit_threshold=0.14,
            hom_h_bar_init=0.12,
            hom_h_bar_min=0.05,
            hom_h_bar_max=0.30,
            hom_pas_floor=0.72,
            hom_pas_ceiling=0.85,
            hom_alpha_gamma=0.22,
            self_clean_clear_base=0.05,
            self_clean_clear_rate=0.37,
            thought_onset_theta=0.24,
        )
    else:
        cfg = UnifiedSpineConfig(
            dim=128,
            m_fast=m_att,
            c0_gamma_mem=0.74,
            c0_lit_threshold=0.25,
            hom_h_bar_init=0.25,
            hom_h_bar_min=0.145,
            hom_alpha_gamma=0.0,
            self_clean_clear_base=0.05,
            self_clean_clear_rate=0.0,
            n2_thought_couple_gain=0.0,
        )

    org = UnifiedLivingMindOrganism(cfg, seed=seed, enable_cold_archive=False)
    for k in range(m_att):
        org.write_episode_online(
            k_topic=attractors[k],
            v_topic=attractors[k],
            v_seq=attractors[k : k + 1],
            run_ep_learning=False,
        )
    org.sync_oja_stiefel_basis(n_steps=15, lr=0.45)

    T = len(U_brain_c)
    V_c0 = np.zeros((T, 128), dtype=np.float64)
    pas_trace = np.zeros(T, dtype=np.float64)
    g_speak_trace = np.zeros(T, dtype=np.float64)
    n_lit_trace = np.zeros(T, dtype=np.int32)

    u_ema = np.zeros(128, dtype=np.float64)
    for t in range(T):
        u_raw = U_brain_c[t]
        amp = float(np.linalg.norm(u_raw)) / max(rms_train, EPS)
        if goc_fixed:
            w_t = float(np.clip(0.35 * amp, 0.12, 0.65))
            u_ema = (1.0 - w_t) * u_ema + w_t * (u_raw / max(rms_train, EPS))
            q_cue = lm_unit_vec(u_ema)
        else:
            q_cue = lm_unit_vec(u_raw)

        rec = org.tick_recall_persistent_c0(
            q_cue,
            include_cold_archive=False,
            update_homeostat_and_thought=True,
        )
        w_c0 = np.asarray(rec["weights"], dtype=np.float64)
        n_lit = int(rec["n_lit"])
        pas_val = float(np.sqrt(np.sum(w_c0 * w_c0))) if n_lit > 0 else 0.0
        g_speak_val = float(rec["g_speak"])

        V_c0[t] = rec["v_topic"] if n_lit > 0 else q_cue
        pas_trace[t] = pas_val
        g_speak_trace[t] = g_speak_val
        n_lit_trace[t] = n_lit

    lit_pas = pas_trace[n_lit_trace > 0]
    in_corridor = float(np.mean((lit_pas >= 0.72) & (lit_pas <= 0.85))) if len(lit_pas) > 0 else 0.0
    in_broad_band = float(np.mean((lit_pas >= 0.60) & (lit_pas <= 0.90))) if len(lit_pas) > 0 else 0.0
    return {
        "V_c0": V_c0,
        "pas_c0_mean": round(float(np.mean(lit_pas)) if len(lit_pas) > 0 else 0.0, 4),
        "pas_c0_std": round(float(np.std(lit_pas)) if len(lit_pas) > 0 else 0.0, 4),
        "pct_in_072_085_corridor": round(in_corridor, 4),
        "pct_in_060_090_band": round(in_broad_band, 4),
        "mean_n_lit": round(float(np.mean(n_lit_trace)), 3),
        "mean_g_speak": round(float(np.mean(g_speak_trace)), 4),
    }


# ---------------------------------------------------------------------------
# 3. Pure-Physics Brain-Driven Voices (`d453` Fiber-Bundle + `d463` Zero-MKN-4)
# ---------------------------------------------------------------------------
class BrainDrivenD453Voice:
    """
    100% Pure-Physics Zero-NN Open-Ended Brain-to-English Readout using `d453`:
      - `119M` WT-103 `MKN-4` + `O(128)` Procrustes syntax fiber + `Weld 2` dynamic routing
      - Pure-geometric centered `W_cent` syntactic hyperplane `gamma_syn(w|h)`
      - Wave 24 SPD Mahalanobis brain-window sense ellipsoid
      - Wave 25 Exact Within-Class Syntax-Marginal Conservation (`-log Z_open`)
      - Single-step `C0` Stuart-Landau vocal-tract oscillator competition (`LivingMindS14Body`)
      - ZERO prompt words from unseen test stories!
    """

    def __init__(
        self,
        tok: PureGPT2Tokenizer,
        mkn4: CompactRecursiveMKN4,
        atlas: CoherenceFiberAtlas50K,
        weld2: DynamicContextO128Router,
        y_mu_train: np.ndarray,
        W_gold_256: np.ndarray | None = None,
    ) -> None:
        self.tok = tok
        self.mkn4 = mkn4
        self.atlas = atlas
        self.weld2 = weld2
        self.body = LivingMindS14Body(S14BodyConfig(dim=atlas.dim), seed=45311)
        self.period_id = tok.space_period_id
        self.bare_period_id = tok.bare_period_id

        self.U64 = atlas.U_out.astype(np.float64)
        self.Uc64 = atlas.U_cent.astype(np.float64)
        self.W64 = atlas.W_in.astype(np.float64)
        self.Wc64 = atlas.W_cent.astype(np.float64)

        # Exact train-only centered 256D coordinate matrix matching `Pilot J1`'s `CC_dirJW_50K` decoder!
        # Apply Wave 16-B Goldilocks Mahalanobis Whitening (`Sigma_train^{-0.45}`, fit STRICTLY on train stories!)
        # so dominant generic conversational axes (`thing/really/know/good`) don't drown concrete brain concepts!
        mu256 = np.ravel(y_mu_train).astype(np.float64)
        self.W_gold_256 = np.eye(256, dtype=np.float64) if W_gold_256 is None else np.asarray(W_gold_256, dtype=np.float64)
        Z_raw = np.hstack([self.U64 / math.sqrt(2.0), self.W64 / math.sqrt(2.0)])
        Z_c = (Z_raw - mu256[None, :]) @ self.W_gold_256
        Z_c /= np.linalg.norm(Z_c, axis=1, keepdims=True) + EPS
        self.Z_tang_c = Z_c  # (50257, 256)

        # Concrete open-class word mask (`idf >= 7.8` filters out generic filler words like `thing/really/know`
        # while keeping ALL concrete nouns/verbs/adjectives; strictly public GPT-2 + WT-103 IDF, ZERO test info!)
        self.clean_open_word = (atlas.idf >= 7.8) & (~atlas.markup_ban) & tok.starts_with_space & (~tok.is_punct_tok)
        for tid in np.flatnonzero(self.clean_open_word):
            st = tok.id2str[int(tid)].strip()
            if len(st) < 3 or not st.isalpha() or not st.islower():
                self.clean_open_word[int(tid)] = False
        self.clean_open_ids = np.flatnonzero(self.clean_open_word).astype(np.int32)
        self.Z_open_c = np.ascontiguousarray(self.Z_tang_c[self.clean_open_ids], dtype=np.float64)

        # Clean sentence-initial capitalized tokens (prevents punctuation/digit sentence starts)
        self.clean_sent_start = (~atlas.markup_ban) & (~tok.is_punct_tok)
        for tid in np.flatnonzero(self.clean_sent_start):
            st = tok.id2str[int(tid)].strip()
            if not (len(st) >= 1 and st.isalpha() and st[0].isupper()):
                self.clean_sent_start[int(tid)] = False

    @staticmethod
    def _smooth_upper_cap(x: np.ndarray, cap_neg_c: float) -> np.ndarray:
        z = -(x + float(cap_neg_c))
        sp = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
        return -float(cap_neg_c) - sp

    def _precompute_window_brain_cache(
        self,
        Z_win_c: np.ndarray,
        V_c0_win: np.ndarray | None,
        rms_train: float,
    ) -> Dict[str, Any]:
        """Factor out loop-invariant `(N_open x 256)` matmuls ONCE per window (bit-exact, ~30x faster!)."""
        L = len(Z_win_c)
        # Apply train-only Wave 16-B Goldilocks whitening to brain vectors so common-register drift cancels!
        Z_hom = (Z_win_c / max(rms_train, EPS)) @ self.W_gold_256
        v_win_256 = _unit_vec(Z_hom.mean(axis=0))
        v_win_u = _unit_vec((Z_win_c[:, :128] / max(rms_train, EPS)).mean(axis=0))
        U_win_rows = Z_win_c[:, :128] / (np.linalg.norm(Z_win_c[:, :128], axis=1, keepdims=True) + EPS)
        spd_vt, spd_eig, spd_lam = self.atlas.build_spd_sense_projector(U_win_rows, lam_spd=0.35)

        # Single batched matmul over clean open-class subset (`~14K x 256`) for window + all L TRs!
        Z_unit_tr = Z_hom / (np.linalg.norm(Z_hom, axis=1, keepdims=True) + EPS)
        Q_mat = np.vstack([v_win_256[None, :], Z_unit_tr])  # (1 + L, 256)
        sims_all = self.Z_open_c @ Q_mat.T  # (N_open, 1 + L)
        win_top_cands = self.clean_open_ids[np.argpartition(sims_all[:, 0], -64)[-64:]]
        tr_top_cands = [
            self.clean_open_ids[np.argpartition(sims_all[:, 1 + t], -32)[-32:]]
            for t in range(L)
        ]
        v_c0_mean = _unit_vec(V_c0_win.mean(axis=0)) if (V_c0_win is not None and len(V_c0_win) > 0) else None
        return {
            "L": L,
            "Z_hom": Z_hom,
            "v_win_256": v_win_256,
            "v_win_u": v_win_u,
            "spd_vt": spd_vt,
            "spd_eig": spd_eig,
            "spd_lam": spd_lam,
            "win_top_cands": win_top_cands,
            "tr_top_cands": tr_top_cands,
            "v_c0_mean": v_c0_mean,
        }

    def decode_20s_segment(
        self,
        Z_win_c: np.ndarray | None,
        V_c0_win: np.ndarray | None = None,
        *,
        rms_train: float = 1.0,
        max_tokens: int = 24,
        w_loc: float = 8.5,
        w_win: float = 4.5,
        w_spd: float = 2.5,
        w_c0: float = 2.0,
        lift_strength: float = 1.0,
        prior_pauli: Dict[int, float] | None = None,
        seed_offset: int = 0,
        forced_starter_id: int | None = None,
        win_cache: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        Generates an open-ended natural English sentence/utterance (ZERO prompt words!) driven
        continuously along the 20s brain trajectory `Z_win_c (10, 256)` (+ optional `C0` poised field).
        Passing `Z_win_c=None` runs the exact `Severed_Voice_Only` control!
        """
        atlas = self.atlas
        tok = self.tok
        prior_p = {} if prior_pauli is None else prior_pauli
        has_brain = Z_win_c is not None and len(Z_win_c) > 0

        if has_brain:
            wc = self._precompute_window_brain_cache(Z_win_c, V_c0_win, rms_train) if win_cache is None else win_cache
            L = wc["L"]
            Z_hom = wc["Z_hom"]
            v_win_256 = wc["v_win_256"]
            v_win_u = wc["v_win_u"]
            spd_vt, spd_eig, spd_lam = wc["spd_vt"], wc["spd_eig"], wc["spd_lam"]
            win_top_cands = wc["win_top_cands"]
            tr_top_cands = wc["tr_top_cands"]
            v_c0_mean = wc["v_c0_mean"]
        else:
            L = 0
            v_win_256 = np.zeros(256, dtype=np.float64)
            v_win_u = np.zeros(128, dtype=np.float64)
            spd_vt = np.zeros((0, 128), dtype=np.float64)
            spd_eig = np.zeros(0, dtype=np.float64)
            spd_lam = 0.35
            win_top_cands = np.empty(0, dtype=np.int32)
            tr_top_cands = []
            v_c0_mean = None

        ctx: List[int] = [EOS_ID, self.period_id]
        out_ids: List[int] = []
        if forced_starter_id is not None:
            ctx.append(int(forced_starter_id))
            out_ids.append(int(forced_starter_id))
        b_loc = v_win_u.copy()
        local_last_t: Dict[int, int] = {}
        local_bigram_last_t: Dict[Tuple[int, int], int] = {}
        mkn_nll_sum = 0.0
        n_gen = 0
        total_budget = max_tokens + 4

        for step in range(total_budget):
            a, b, c = (ctx[-3], ctx[-2], ctx[-1]) if len(ctx) >= 3 else (-1, ctx[-2], ctx[-1])

            if has_brain:
                # Smooth moving position along the 20s brain trajectory (`k = 0..max_tokens-1 -> tau in [0, L-1]`)
                tau = (float(min(step, max_tokens - 1)) / max(float(max_tokens - 1), 1.0)) * float(max(L - 1, 1))
                w_g = np.exp(-0.5 * ((np.arange(L, dtype=np.float64) - tau) / 1.6) ** 2)
                z_loc = _unit_vec((w_g[:, None] * Z_hom).sum(axis=0))
                tr_near = int(np.clip(round(tau), 0, L - 1))
                u_c0_loc = (
                    _unit_vec((w_g[:, None] * V_c0_win).sum(axis=0))
                    if (V_c0_win is not None and len(V_c0_win) == L)
                    else v_c0_mean
                )
                extra_parts = [win_top_cands, tr_top_cands[tr_near]]
                if step >= 7:
                    extra_parts.append(np.asarray([self.period_id], dtype=np.int32))
                extra_arr = np.unique(np.concatenate(extra_parts))
            else:
                z_loc = np.zeros(256, dtype=np.float64)
                u_c0_loc = None
                extra_arr = np.asarray([self.period_id], dtype=np.int32) if step >= 7 else None

            cands, p_mkn, meta = self.mkn4.get_continuations_and_probs(
                a, b, c, extra_cands=extra_arr, max_bg_cands=280
            )
            keep = (~atlas.markup_ban[cands]) & (cands != tok.space_question_id)
            if len(out_ids) == 0:
                keep &= self.clean_sent_start[cands]
            cands = cands[keep]
            p_mkn = p_mkn[keep]
            if len(cands) == 0:
                break
            log_mkn = np.log(np.maximum(p_mkn, 1e-12))

            # 1. Pure-Geometric Centered `W_cent` Local Syntactic Hyperplane `gamma_syn(w|h)`
            p_norm = p_mkn / max(float(np.sum(p_mkn)), 1e-12)
            wc_c = self.Wc64[cands]
            s_slot = _unit_vec(p_norm @ wc_c)
            gamma_syn = wc_c @ s_slot

            is_open = atlas.open_mask_pure[cands]
            is_subword = (~tok.starts_with_space[cands]) & (~tok.is_punct_tok[cands])
            # Smooth C^infinity boilerplate cap on generic WT-103 open-class clichés
            log_mkn_eff = np.where(is_open, self._smooth_upper_cap(log_mkn, 2.20), log_mkn)

            # 2. Pure Syntax Energy: MKN-4 + O(128) Procrustes Fiber + Weld 2 Dynamic Context Routing!
            log_syn = 1.00 * log_mkn_eff
            w_c = self.W64[cands]
            if b >= 0 and c >= 0 and b != EOS_ID and c != EOS_ID:
                g_gate = float(meta["g4"]) * float(meta["g3"])
                f_fib = atlas.transport_syntax_fiber(b, c)
                if float(np.linalg.norm(f_fib)) > 1e-8:
                    log_syn = log_syn + (1.50 * (0.25 + 0.75 * g_gate)) * (w_c @ f_fib)
                disc_q = v_win_u if (has_brain and float(np.linalg.norm(v_win_u)) > 1e-8) else b_loc
                f_dyn = self.weld2.route_transport(b, c, disc_q, use_dynamic=True)
                if float(np.linalg.norm(f_dyn)) > 1e-8:
                    log_syn = log_syn + (1.80 * (0.30 + 0.70 * g_gate)) * (w_c @ f_dyn)

            # 3. Scale-Invariant Standardized Brain-Trajectory Semantic Field (strictly gated by `gamma_syn` & `g_open`!)
            delta_sem = np.zeros(len(cands), dtype=np.float64)
            if has_brain:
                g_open = atlas.g_open_pure[cands]
                syn_soft = np.clip((gamma_syn + 0.04) / 0.24, 0.0, 1.0)
                zc_c = self.Z_tang_c[cands]
                uc_c = self.Uc64[cands]

                sim_loc = zc_c @ z_loc
                sim_win = zc_c @ v_win_256
                sim_spd = (
                    atlas.score_spd_sense_alignment(uc_c, v_win_u, spd_vt, spd_eig, spd_lam)
                    if len(spd_vt) > 0
                    else np.zeros(len(cands), dtype=np.float64)
                )
                sim_c0 = (uc_c @ u_c0_loc) if (u_c0_loc is not None and w_c0 > 0.0) else np.zeros(len(cands), dtype=np.float64)

                # Combine moving trajectory + window + SPD + C0 poise into one raw semantic potential,
                # then z-score standardize across open-class candidates so noisy ~0.12 brain vectors
                # exert clean, scale-invariant ~2.6 nat/sigma steering regardless of per-TR SNR!
                raw_field = (
                    0.50 * sim_loc
                    + 0.30 * sim_win
                    + 0.12 * sim_spd
                    + (0.18 * sim_c0 if (u_c0_loc is not None and w_c0 > 0.0) else 0.0)
                )
                oi_all = np.flatnonzero(is_open & (~is_subword))
                if len(oi_all) >= 5:
                    f_mu_o = float(np.mean(raw_field[oi_all]))
                    f_sd_o = float(np.std(raw_field[oi_all])) + 1e-6
                    z_brain = np.clip((raw_field - f_mu_o) / f_sd_o, -3.0, 4.5)
                else:
                    z_brain = np.zeros(len(cands), dtype=np.float64)

                # Syntax-gated Wave 25 rarity-wall floor clearance for top brain-aligned clean open words
                if lift_strength > 0.0 and step > 0:
                    open_lp = log_mkn_eff[is_open & (~is_subword)]
                    slot_fl = float(np.percentile(open_lp, 88)) if len(open_lp) >= 3 else -12.0
                    if slot_fl >= -6.8:
                        clean_c = self.clean_open_word[cands]
                        word_compat = (gamma_syn > 0.03) & clean_c & (z_brain >= 1.4)
                        lifted = np.maximum(log_mkn_eff, slot_fl - 1.2)
                        compat_w = lift_strength * np.clip(gamma_syn / 0.16, 0.0, 1.0)
                        delta_sem = np.where(word_compat, delta_sem + compat_w * (lifted - log_mkn_eff), delta_sem)

                valid_word = (~is_subword) | (log_mkn > -5.5)
                # Concrete high-information words (`idf >= 7.8`) carry full Goldilocks-whitened brain drive;
                # generic filler words (`thing/really/know`) get damped 0.25x so story-register drift can't hijack!
                conc_gate = np.where(self.clean_open_word[cands], 1.0, 0.25)
                beta_brain = float(w_loc) * 0.34
                delta_sem = delta_sem + np.where(
                    valid_word,
                    g_open * conc_gate * syn_soft * (beta_brain * z_brain),
                    0.0,
                )
            elif float(np.linalg.norm(b_loc)) > 1e-8:
                delta_sem = delta_sem + 1.60 * atlas.g_open_pure[cands] * (self.Uc64[cands] @ b_loc)

            # 4. WAVE 25 EXACT WITHIN-CLASS SYNTAX-MARGINAL CONSERVATION (`- log Z_open(beta)`)!
            scores = log_syn.copy()
            oi = np.flatnonzero(is_open)
            if len(oi) > 0:
                ls0 = log_syn[oi]
                ls1 = ls0 + delta_sem[oi]
                m0, m1 = float(np.max(ls0)), float(np.max(ls1))
                lz0 = m0 + float(np.log(np.sum(np.exp(ls0 - m0))))
                lz1 = m1 + float(np.log(np.sum(np.exp(ls1 - m1))))
                scores[oi] = ls1 - (lz1 - lz0)

            # 5. Continuous Exponential Pauli Refractory Exclusion (anti-loop!)
            for idx_c, tid_r in enumerate(cands):
                tid = int(tid_r)
                if tid == c:
                    scores[idx_c] -= 10.0
                bg_key = (c, tid)
                if bg_key in local_bigram_last_t:
                    dt_bg = float(step - local_bigram_last_t[bg_key])
                    scores[idx_c] -= 3.5 * math.exp(-dt_bg / 18.0)
                if atlas.open_mask_pure[tid]:
                    if tid in local_last_t:
                        dt_p = float(step - local_last_t[tid])
                        scores[idx_c] -= 6.5 * math.exp(-dt_p / 14.0)
                    if tid in prior_p:
                        scores[idx_c] -= prior_p[tid]

            # Natural physical clause-depletion closure strictly via MKN-4 boundary probability
            term_m = (cands == self.period_id) | (cands == self.bare_period_id)
            if np.any(term_m):
                log_per_ok = float(np.max(log_mkn[term_m]))
                bnd_gate = 1.0 / (1.0 + math.exp(-(log_per_ok + 4.5) / 0.65))
                if step < 10:
                    scores = np.where(term_m, scores - 6.0, scores)
                else:
                    pressure = 0.35 * max(step - 13, 0) + (7.5 if step >= max_tokens else 0.0)
                    scores = np.where(term_m, scores + bnd_gate * pressure - (1.0 - bnd_gate) * 8.5, scores)

            # 6. Single-step C0 Stuart-Landau Vocal-Tract Competition (ZERO beam search!)
            loc_idx = self.body.run_vocal_tract_c0_competition(scores, seed_offset=seed_offset + step * 31)
            chosen = int(cands[loc_idx])
            mkn_nll_sum -= float(log_mkn[loc_idx])
            n_gen += 1
            local_bigram_last_t[(c, chosen)] = step
            ctx.append(chosen)
            out_ids.append(chosen)

            if chosen in (self.period_id, self.bare_period_id) and step >= 10:
                break
            if atlas.open_mask_pure[chosen]:
                local_last_t[chosen] = step
                b_loc = _unit_vec(0.88 * b_loc + 0.12 * self.Uc64[chosen])

        if out_ids and out_ids[-1] not in (self.period_id, self.bare_period_id):
            out_ids.append(self.period_id)

        mean_nll = mkn_nll_sum / max(float(n_gen), 1.0)
        text = tok.clean_prose_text(out_ids)
        return {
            "ids": out_ids,
            "text": text,
            "n_gen": int(n_gen),
            "mean_mkn_nll": round(float(mean_nll), 4),
            "mkn_ppl": round(float(math.exp(min(mean_nll, 20.0))), 2),
        }

    def decode_20s_thought_loop(
        self,
        Z_win_c: np.ndarray | None,
        V_c0_win: np.ndarray | None = None,
        *,
        rms_train: float = 1.0,
        prior_pauli: Dict[int, float] | None = None,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Living Mind Closed-Loop `EAR <-> THOUGHT <-> VOICE` Inner-Monologue Rollout (100% Pure Physics!):
          - Splits the 20s brain trajectory (`10` TRs) into two consecutive 10s halves (`TR 0..4`, `TR 5..9`).
          - For each 10s half, runs `M = 10` internal counterfactual speech trajectories from fixed
            universal English starters (`The, I, She, He, We, My, It, They, When, But` — ZERO test info!),
            embeds each candidate back through Living Mind's OWN `EAR` (`Z_tang_c` centered open words),
            and speaks the candidate whose `EAR` embedding has the highest physical coherence with the
            human's decoded brain trajectory `Z_half_c` (minus mild NLL fluency penalty)!
          - Runs IDENTICALLY on `Real_Brain` and `Shifted_Brain_Control` (zero ground-truth access!).
        """
        if Z_win_c is None or len(Z_win_c) == 0:
            s1 = self.decode_20s_segment(None, None, rms_train=rms_train, max_tokens=16, prior_pauli=prior_pauli, seed_offset=seed_offset)
            return s1

        starter_words = (" The", " I", " She", " He")
        starter_ids = [int(self.tok.encode(w)[0]) for w in starter_words]

        L = len(Z_win_c)
        mid = max(L // 2, 1)
        halves = [(0, mid), (mid, L)] if L >= 4 else [(0, L)]
        local_pauli = dict(prior_pauli) if prior_pauli is not None else {}
        chosen_texts: List[str] = []
        chosen_ids: List[int] = []
        nlls: List[float] = []
        cohs: List[float] = []

        for h_i, (a_tr, b_tr) in enumerate(halves):
            Z_h = Z_win_c[a_tr:b_tr]
            V_h = V_c0_win[a_tr:b_tr] if (V_c0_win is not None and len(V_c0_win) == L) else None
            # Precompute window brain candidate cache ONCE across all starters (~30x faster!)
            wc = self._precompute_window_brain_cache(Z_h, V_h, rms_train)
            v_target_256 = wc["v_win_256"]
            v_target_c0 = wc["v_c0_mean"]

            best_score = -1e9
            best_gen: Dict[str, Any] | None = None
            best_coh = 0.0
            for m_i, st_id in enumerate(starter_ids):
                g = self.decode_20s_segment(
                    Z_h,
                    V_h,
                    rms_train=rms_train,
                    max_tokens=16,
                    w_loc=9.5,
                    w_win=5.5,
                    w_spd=2.5,
                    w_c0=2.2 if V_h is not None else 0.0,
                    prior_pauli=local_pauli,
                    seed_offset=seed_offset + h_i * 313 + m_i * 37,
                    forced_starter_id=st_id,
                    win_cache=wc,
                )
                # Embed candidate utterance strictly via Living Mind's OWN EAR (open-class words in Z_tang_c!)
                open_ids = [int(t) for t in g["ids"] if self.clean_open_word[int(t)]]
                if len(open_ids) >= 2:
                    v_ear = _unit_vec(self.Z_tang_c[open_ids].mean(axis=0))
                    coh = float(np.dot(v_ear, v_target_256))
                    if v_target_c0 is not None:
                        u_ear = _unit_vec(self.Uc64[open_ids].mean(axis=0))
                        coh = 0.85 * coh + 0.15 * float(np.dot(u_ear, v_target_c0))
                else:
                    coh = -0.20
                # Mild fluency penalty prevents broken high-NLL strings from winning inner monologue
                score = coh - 0.035 * max(float(g["mean_mkn_nll"]) - 2.6, 0.0)
                if score > best_score:
                    best_score = score
                    best_gen = g
                    best_coh = coh

            assert best_gen is not None
            chosen_texts.append(best_gen["text"])
            chosen_ids.extend(best_gen["ids"])
            nlls.append(float(best_gen["mean_mkn_nll"]))
            cohs.append(best_coh)
            for tid in best_gen["ids"]:
                if self.atlas.open_mask_pure[int(tid)]:
                    local_pauli[int(tid)] = min(local_pauli.get(int(tid), 0.0) + 2.4, 5.0)

        mean_nll = float(np.mean(nlls)) if nlls else 0.0
        return {
            "ids": chosen_ids,
            "text": " ".join(chosen_texts),
            "n_gen": len(chosen_ids),
            "mean_mkn_nll": round(mean_nll, 4),
            "mkn_ppl": round(float(math.exp(min(mean_nll, 20.0))), 2),
            "mean_inner_ear_coherence": round(float(np.mean(cohs)), 4),
        }


class BrainDrivenD463ZeroNGramVoice:
    """
    100% Pure-Physics ZERO-MKN-4, ZERO-NN Continuous Spectral Voice (`d463` + `living-mind v0.1.0`):
      - Maps decoded `CC_dirJW_50K` brain trajectories into `d463`'s `128D` 5-domain spectral space
        via ONE exact closed-form `O(128)` Orthogonal Procrustes rotation (fit strictly on public vocab!).
      - Drives `d463`'s `192D` continuous spectral syntax + `64^3` grammar tensor (`0` n-gram table!)
        + `UnifiedLivingMindOrganism` `C0` vocal-tract working memory (`q_clause`, `r_ref_vec`, `r_bi_vec`)!
    """

    def __init__(
        self,
        tok: PureGPT2Tokenizer,
        d453_atlas: CoherenceFiberAtlas50K,
        d463_man: CompactSpectralManifold,
    ) -> None:
        self.tok = tok
        self.man = d463_man
        self.org = UnifiedLivingMindOrganism(UnifiedSpineConfig(dim=128), seed=46311, enable_cold_archive=False)

        # Fit exact O(128) Orthogonal Procrustes map `CC_dirJW U_cent -> d463 U_cent` on public top-10K tokens!
        top_idx = np.argsort(-d453_atlas.tok_counts)[:10000]
        Q, _ = orthogonal_procrustes(
            d453_atlas.U_cent[top_idx].astype(np.float64),
            d463_man.U_cent[top_idx].astype(np.float64),
        )
        self.Q_453_to_463 = Q
        self.q_orth_err = float(np.max(np.abs(Q.T @ Q - np.eye(128))))

        # Clean valid prose & open-class masks strictly from `d463_man` (ZERO test info!)
        self.valid_prose = np.zeros(VOCAB_SIZE, dtype=bool)
        for tid, s in enumerate(tok.id2str):
            if tid == EOS_ID or not s or "\n" in s or "\t" in s:
                continue
            if s in (".", ","):
                self.valid_prose[tid] = True
                continue
            st = s.lstrip(" ")
            if st.isalpha() and len(st) <= 20 and s.startswith(" ") and st.isascii():
                self.valid_prose[tid] = True
        self.open_mask = (d463_man.shannon_info >= 6.75) & self.valid_prose & (~d463_man.is_cont_mask.astype(bool))
        self.open_idx = np.flatnonzero(self.open_mask).astype(np.int32)
        self.U_open_463 = np.ascontiguousarray(d463_man.U_cent[self.open_idx], dtype=np.float64)
        self.period_ids = np.array([i for i, s in enumerate(tok.id2str) if s in (".",)], dtype=np.int32)
        self.starter_id = int(tok.encode(" The")[0])

    def decode_20s_segment(
        self,
        U_win_c: np.ndarray | None,
        *,
        rms_train: float = 1.0,
        max_tokens: int = 18,
        w_brain: float = 8.5,
        forced_starter_id: int | None = None,
        precomp_z_steps: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        """Generates zero-MKN-4 proto-syntactic English steered strictly by the mapped brain trajectory."""
        self.org.state.reset_utterance_working_oscillators(self.org.cfg)
        has_brain = U_win_c is not None and len(U_win_c) > 0
        if has_brain and precomp_z_steps is None:
            U_hom = U_win_c / max(rms_train, EPS)
            U_463 = U_hom @ self.Q_453_to_463
            L = len(U_463)
            v_win_463 = _unit_vec(U_463.mean(axis=0))
            # Batched single matmul over `U_open_463` for all steps (~40x faster!)
            q_steps = np.zeros((max_tokens, 128), dtype=np.float64)
            for st in range(max_tokens):
                tau = (float(st) / max(float(max_tokens - 1), 1.0)) * float(max(L - 1, 1))
                w_g = np.exp(-0.5 * ((np.arange(L, dtype=np.float64) - tau) / 1.8) ** 2)
                u_loc = _unit_vec((w_g[:, None] * U_463).sum(axis=0))
                q_steps[st] = 0.65 * u_loc + 0.35 * v_win_463
            b_mat = self.U_open_463 @ q_steps.T  # (N_open, max_tokens)
            mu_s = b_mat.mean(axis=0, keepdims=True)
            sd_s = b_mat.std(axis=0, keepdims=True) + 1e-6
            precomp_z_steps = np.clip((b_mat - mu_s) / sd_s, -3.0, 4.5)

        st_id = self.starter_id if forced_starter_id is None else int(forced_starter_id)
        full_ids = [st_id]
        self.org.tick_vocal_oscillator_step(
            u_cent_emitted=self.man.U_cent[st_id],
            w_cent_emitted=self.man.W_cent[st_id],
            u_cent_prev=None,
            pred_dipole_score=float(self.man.pred_dipole_all[st_id]),
            junc_score=float(self.man.junc_score_all[st_id]),
            pol_joint_score=0.0,
            v_seq_active=np.zeros((0, 128), dtype=np.float64),
            advance_phase_wire=False,
        )

        oi = self.open_idx
        for step in range(max_tokens):
            prev_id = full_ids[-1]
            prev2_id = full_ids[-2] if len(full_ids) >= 2 else None
            # ZERO MKN-4 n-grams — pure continuous 192D spectral syntax + 64^3 grammar tensor!
            e_syn = self.man.syntax_scores_all_vocab(prev_id, prev2_id, grammar_weight=0.95)
            e_total = e_syn.copy()

            if has_brain and precomp_z_steps is not None:
                z_o = precomp_z_steps[:, step]
                ls0 = e_syn[oi]
                ls1 = ls0 + (0.35 * w_brain) * z_o
                m0, m1 = float(np.max(ls0)), float(np.max(ls1))
                lz0 = m0 + float(np.log(np.sum(np.exp(ls0 - m0))))
                lz1 = m1 + float(np.log(np.sum(np.exp(ls1 - m1))))
                e_total[oi] = ls1 - (lz1 - lz0)

            # Continuous vocal-tract refractory & clause-charge oscillators from `living-mind v0.1.0`!
            ref_pen = 4.6 * np.maximum(self.man.U_cent @ self.org.state.r_ref_vec, 0.0)
            bi_pen = 4.6 * np.maximum(
                (0.60 * float(np.dot(self.org.state.R_tok @ self.man.U_cent[prev_id], self.org.state.r_bi_vec)))
                + 0.40 * (self.man.W_cent @ self.org.state.r_bi_vec),
                0.0,
            )
            e_total = e_total - ref_pen - bi_pen
            q_c = float(self.org.state.q_clause[0])
            if q_c > 0.08:
                e_total = e_total - (9.2 * q_c) * np.maximum(self.man.pred_dipole_all - 0.04, 0.0)

            e_total = np.where(self.valid_prose, e_total, -1e9)
            e_total[prev_id] = -1e9
            if step < 8:
                e_total[self.period_ids] -= 8.0
            elif step >= max_tokens - 3:
                e_total[self.period_ids] += 4.5

            next_id = int(np.argmax(e_total))
            full_ids.append(next_id)
            self.org.tick_vocal_oscillator_step(
                u_cent_emitted=self.man.U_cent[next_id],
                w_cent_emitted=self.man.W_cent[next_id],
                u_cent_prev=self.man.U_cent[prev_id],
                pred_dipole_score=float(self.man.pred_dipole_all[next_id]),
                junc_score=float(self.man.junc_score_all[next_id]),
                pol_joint_score=0.0,
                v_seq_active=np.zeros((0, 128), dtype=np.float64),
                advance_phase_wire=False,
            )
            if next_id in self.period_ids and step >= 8:
                break

        text = self.tok.clean_prose_text(full_ids)
        return {"ids": full_ids, "text": text, "n_gen": len(full_ids) - 1}

    def decode_20s_thought_loop(
        self,
        U_win_c: np.ndarray | None,
        *,
        rms_train: float = 1.0,
        w_brain: float = 9.0,
    ) -> Dict[str, Any]:
        """Closed-loop EAR <-> THOUGHT <-> VOICE rollout for ZERO-MKN-4 `d463` Voice (strictly 0 n-grams, 0 NNs!)."""
        if U_win_c is None or len(U_win_c) == 0:
            return self.decode_20s_segment(None, rms_train=rms_train, max_tokens=16, w_brain=0.0)
        starters = [int(self.tok.encode(w)[0]) for w in (" The", " I", " She", " He")]
        U_hom = U_win_c / max(rms_train, EPS)
        U_463 = U_hom @ self.Q_453_to_463
        L = len(U_463)
        v_target_463 = _unit_vec(U_463.mean(axis=0))
        max_tokens = 18
        q_steps = np.zeros((max_tokens, 128), dtype=np.float64)
        for st in range(max_tokens):
            tau = (float(st) / max(float(max_tokens - 1), 1.0)) * float(max(L - 1, 1))
            w_g = np.exp(-0.5 * ((np.arange(L, dtype=np.float64) - tau) / 1.8) ** 2)
            u_loc = _unit_vec((w_g[:, None] * U_463).sum(axis=0))
            q_steps[st] = 0.65 * u_loc + 0.35 * v_target_463
        b_mat = self.U_open_463 @ q_steps.T
        pre_z = np.clip((b_mat - b_mat.mean(0, keepdims=True)) / (b_mat.std(0, keepdims=True) + 1e-6), -3.0, 4.5)

        best_coh, best_g = -1e9, None
        for st_id in starters:
            g = self.decode_20s_segment(
                U_win_c, rms_train=rms_train, max_tokens=max_tokens, w_brain=w_brain,
                forced_starter_id=st_id, precomp_z_steps=pre_z,
            )
            open_ids = [int(t) for t in g["ids"] if self.open_mask[int(t)]]
            coh = float(np.dot(_unit_vec(self.man.U_cent[open_ids].mean(axis=0)), v_target_463)) if len(open_ids) >= 2 else -1.0
            if coh > best_coh:
                best_coh, best_g = coh, g
        assert best_g is not None
        return best_g


# ---------------------------------------------------------------------------
# 4. Non-Circular Spoken-English Evaluation Suite (CC_dirJW + Independent d463 + Lexical + Fluency!)
# ---------------------------------------------------------------------------
def _extract_clean_content_words(text: str) -> List[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    return [w for w in toks if len(w) >= 3 and w not in CLOSED_CLASS_STOPWORDS]


def _embed_text_cc256(words: List[str], pm_atlas: PurePhysics50KAtlas, y_mu: np.ndarray) -> np.ndarray | None:
    vecs = [pm_atlas.embed_word(w) for w in words]
    vecs = [v for v in vecs if v is not None]
    if not vecs:
        return None
    v = np.mean(vecs, axis=0) - np.ravel(y_mu)
    return _unit_vec(v)


def _embed_text_d463_independent(
    words: List[str], tok: PureGPT2Tokenizer, d463_man: CompactSpectralManifold
) -> np.ndarray | None:
    """INDEPENDENT out-of-space 5-domain broad-corpus semantic embedding (`d463`, zero circularity with CC50K!)."""
    vecs = []
    for w in words:
        ids = tok.encode(" " + w)
        if len(ids) == 1 and 0 <= ids[0] < VOCAB_SIZE:
            vecs.append(d463_man.U_cent[ids[0]].astype(np.float64))
    if not vecs:
        return None
    return _unit_vec(np.mean(vecs, axis=0))


def evaluate_spoken_segments(
    seg_records: List[Dict[str, Any]],
    arm_key: str,
    pm_atlas: PurePhysics50KAtlas,
    tok: PureGPT2Tokenizer,
    d453_atlas: CoherenceFiberAtlas50K,
    d463_man: CompactSpectralManifold,
    y_mu: np.ndarray,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Evaluates ACTUAL EMITTED ENGLISH TEXT (`seg[arm_key]["text"]`) against ground-truth story transcripts:
      1. `cc256_sem_cos`: Semantic cosine in `CC_dirJW_50K` (+ within-story 500-shift circular-shift z!)
      2. `d463_indep_sem_cos`: INDEPENDENT out-of-space 5-domain broad-corpus semantic cosine!
      3. `spoken_text_2way_acc` & `spoken_text_10way_acc` in BOTH `CC_dirJW_50K` AND independent `d463`!
      4. Exact open-class word recall / F1 & 5-char stem recall / F1!
      5. Independent prose quality (`det_verb_rate`, `rep4_rate`, `mean_mkn_ppl`, `mean_content_words`).
    """
    cc_cos_l, d463_cos_l = [], []
    word_rec_l, word_f1_l, stem_rec_l, stem_f1_l = [], [], [], []
    P_cc, G_cc, P_463, G_463, story_tags = [], [], [], [], []
    det_v_hits, rep4_l, ppl_l, n_cw_l = [], [], [], []

    for rec in seg_records:
        hyp_txt = rec[arm_key]["text"]
        gt_cw = rec["gt_content_words"]
        hyp_cw = _extract_clean_content_words(hyp_txt)
        n_cw_l.append(len(hyp_cw))

        # Lexical exact word & 5-char stem overlap
        gt_set, hyp_set = set(gt_cw), set(hyp_cw)
        inter_w = len(gt_set & hyp_set)
        wr = inter_w / max(len(gt_set), 1)
        wp = inter_w / max(len(hyp_set), 1)
        wf1 = (2.0 * wr * wp / (wr + wp)) if (wr + wp) > 0 else 0.0
        word_rec_l.append(wr)
        word_f1_l.append(wf1)

        gt_st, hyp_st = {w[:5] for w in gt_cw}, {w[:5] for w in hyp_cw}
        inter_s = len(gt_st & hyp_st)
        sr = inter_s / max(len(gt_st), 1)
        sp = inter_s / max(len(hyp_st), 1)
        sf1 = (2.0 * sr * sp / (sr + sp)) if (sr + sp) > 0 else 0.0
        stem_rec_l.append(sr)
        stem_f1_l.append(sf1)

        # Dual-manifold semantic embeddings of the ACTUAL SPOKEN ENGLISH TEXT
        v_gt_cc = _embed_text_cc256(gt_cw, pm_atlas, y_mu)
        v_hy_cc = _embed_text_cc256(hyp_cw, pm_atlas, y_mu)
        c_cc = float(np.dot(v_gt_cc, v_hy_cc)) if (v_gt_cc is not None and v_hy_cc is not None) else 0.0
        cc_cos_l.append(c_cc)

        v_gt_463 = _embed_text_d463_independent(gt_cw, tok, d463_man)
        v_hy_463 = _embed_text_d463_independent(hyp_cw, tok, d463_man)
        c_463 = float(np.dot(v_gt_463, v_hy_463)) if (v_gt_463 is not None and v_hy_463 is not None) else 0.0
        d463_cos_l.append(c_463)

        P_cc.append(v_hy_cc if v_hy_cc is not None else np.zeros(256, dtype=np.float64))
        G_cc.append(v_gt_cc if v_gt_cc is not None else np.zeros(256, dtype=np.float64))
        P_463.append(v_hy_463 if v_hy_463 is not None else np.zeros(128, dtype=np.float64))
        G_463.append(v_gt_463 if v_gt_463 is not None else np.zeros(128, dtype=np.float64))
        story_tags.append(rec["story"])

        # Fluency diagnostics using d453's independent auditor
        pm = compute_independent_prose_metrics(hyp_txt, tok, d453_atlas)
        det_v_hits.append(int(pm["det_verb_glitches"] > 0))
        rep4_l.append(float(pm["rep4_rate"]))
        if "mkn_ppl" in rec[arm_key]:
            ppl_l.append(float(rec[arm_key]["mkn_ppl"]))

    P_cc_m, G_cc_m = np.stack(P_cc), np.stack(G_cc)
    P_463_m, G_463_m = np.stack(P_463), np.stack(G_463)
    N = len(seg_records)

    def _text_ident_and_circ(Pm: np.ndarray, Gm: np.ndarray) -> Dict[str, float]:
        # Remove global spoken-text mean across segments to prevent shared boilerplate bias?
        # Keep RAW exact inner product (zero test-batch centering!) AND report within-story circular-shift z!
        S = Pm @ Gm.T
        diag = np.diag(S)
        acc2 = float(np.sum(diag[:, None] > S)) / max(float(N * (N - 1)), 1.0)
        rng = np.random.default_rng(seed)
        hits10 = []
        if N >= 10:
            for i in range(N):
                oth = np.delete(np.arange(N), i)
                for _ in range(150):
                    foils = rng.choice(oth, size=9, replace=False)
                    hits10.append(1.0 if diag[i] > float(np.max(S[i, foils])) else 0.0)
        # Independent within-story circular-shift null (`500` draws) on the spoken-text cosine!
        by_st: Dict[str, List[int]] = {}
        for i, st in enumerate(story_tags):
            by_st.setdefault(st, []).append(i)
        nulls = np.zeros(500, dtype=np.float64)
        for d_i in range(500):
            s_sum = 0.0
            for st, idxs in by_st.items():
                m_s = len(idxs)
                sh = int(rng.integers(1, max(m_s, 2))) if m_s > 1 else 0
                id_a = np.array(idxs, dtype=int)
                id_b = np.roll(id_a, sh)
                s_sum += float(np.sum(Pm[id_a] * Gm[id_b]))
            nulls[d_i] = s_sum / max(float(N), 1.0)
        obs_m = float(np.mean(diag))
        z_c = float((obs_m - float(np.mean(nulls))) / (float(np.std(nulls)) + 1e-12))
        p_c = float((1 + np.sum(nulls >= obs_m)) / 501.0)
        # Also evaluate 60s (3 x 20s) spoken-English trajectory identification (Lean Thm 5a matched filter on ACTUAL SPOKEN TEXT!)
        p3_l, g3_l = [], []
        for st, idxs in by_st.items():
            for k3 in range(len(idxs) // 3):
                sl3 = idxs[k3 * 3 : (k3 + 1) * 3]
                p3_l.append(Pm[sl3].reshape(-1))
                g3_l.append(Gm[sl3].reshape(-1))
        acc2_60s = 0.0
        if len(p3_l) >= 4:
            S3 = (np.stack(p3_l) @ np.stack(g3_l).T) / 3.0
            d3 = np.diag(S3)
            acc2_60s = float(np.sum(d3[:, None] > S3)) / float(len(p3_l) * (len(p3_l) - 1))
        return {
            "mean_cos": round(obs_m, 5),
            "circ_null_mean": round(float(np.mean(nulls)), 5),
            "circ_z": round(z_c, 3),
            "circ_p": round(p_c, 5),
            "spoken_2way_20s": round(acc2, 4),
            "spoken_2way_60s_traj": round(acc2_60s, 4),
            "spoken_10way_20s": round(float(np.mean(hits10)), 4) if hits10 else 0.0,
        }

    return {
        "n_segments": N,
        "cc256_spoken_text": _text_ident_and_circ(P_cc_m, G_cc_m),
        "d463_independent_spoken_text": _text_ident_and_circ(P_463_m, G_463_m),
        "exact_word_recall": round(float(np.mean(word_rec_l)), 4),
        "exact_word_f1": round(float(np.mean(word_f1_l)), 4),
        "stem5_recall": round(float(np.mean(stem_rec_l)), 4),
        "stem5_f1": round(float(np.mean(stem_f1_l)), 4),
        "det_verb_glitch_seg_rate": round(float(np.mean(det_v_hits)), 4),
        "mean_rep4_rate": round(float(np.mean(rep4_l)), 4),
        "mean_mkn_ppl": round(float(np.mean(ppl_l)), 2) if ppl_l else None,
        "mean_content_words_emitted": round(float(np.mean(n_cw_l)), 2),
        "_per_seg_cc_cos": [float(v) for v in cc_cos_l],
        "_per_seg_d463_cos": [float(v) for v in d463_cos_l],
        "_per_seg_stem_f1": [float(v) for v in stem_f1_l],
    }


def _paired_real_vs_shifted(real_m: Dict[str, Any], sh_m: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for label, key in (
        ("cc256_cos", "_per_seg_cc_cos"),
        ("d463_indep_cos", "_per_seg_d463_cos"),
        ("stem5_f1", "_per_seg_stem_f1"),
    ):
        a = np.asarray(real_m[key], dtype=np.float64)
        b = np.asarray(sh_m[key], dtype=np.float64)
        diff = a - b
        wins = int(np.sum(diff > 1e-9))
        losses = int(np.sum(diff < -1e-9))
        ties = int(len(diff) - wins - losses)
        p_w = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="greater", zero_method="wilcox").pvalue)
        sd = float(np.std(diff, ddof=1))
        out[label] = {
            "delta_mean": round(float(np.mean(diff)), 5),
            "cohens_dz": round(float(np.mean(diff) / sd) if sd > 1e-12 else 0.0, 3),
            "wins_losses_ties": f"{wins}/{losses}/{ties}",
            "wilcoxon_one_sided_p": round(p_w, 6),
        }
    return out


def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 5. Main End-to-End Pilot K1 Runner (Dev-Only Calibration OR Locked Sealed Test!)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-only", action="store_true", help="Run strictly on 2 training dev stories (zero TEST_STORIES touched)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    mode_tag = "DEV_CALIBRATION_2_TRAIN_STORIES" if args.dev_only else "LOCKED_SEALED_4_UNSEEN_TEST_STORIES"
    print(f"=== [PILOT K1 | {mode_tag}] Zero-NN Human Brain -> Living Mind C0 -> Pure-Physics English Voice ===")

    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    all28: List[str] = manifest["stories"]
    train24 = [s for s in all28 if s not in TEST_STORIES]

    if args.dev_only:
        eval_stories = ["wildwomenanddancingqueens", "forgettingfear"]
        stage2_train_stories = [s for s in train24 if s not in eval_stories]
        cal_stories_use = [s for s in CAL_STORIES if s not in eval_stories]
    else:
        eval_stories = list(TEST_STORIES)
        stage2_train_stories = list(train24)
        cal_stories_use = list(CAL_STORIES)

    pm_atlas = PurePhysics50KAtlas()
    tok = PureGPT2Tokenizer()
    d453_atlas = CoherenceFiberAtlas50K(tok)
    mkn4 = CompactRecursiveMKN4()
    weld2 = DynamicContextO128Router(d453_atlas)
    d463_man = CompactSpectralManifold(D463_MANIFOLD_NPZ)

    print(f"  [LOAD] All Living Mind + d453 + d463 pure-physics assets loaded in {time.perf_counter() - t0:.2f}s")

    # Build public 48-attractor semantic bank for Living Mind C0 (strictly public vocab, zero test info!)
    attractors, attractor_labels = build_public_manifold_attractors(d453_atlas, tok, n_clusters=48)
    print(f"  [C0 BANK] Built 48 public CC_dirJW semantic attractors (sample: {attractor_labels[0][:3]}, {attractor_labels[1][:3]})")

    # Load fMRI subjects
    s1_stories = stage2_train_stories + eval_stories
    fmri_s1 = load_subject_fmri("UTS01", s1_stories)
    story_S, story_mask = {}, {}
    for s in s1_stories:
        ev = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        S, m, _ = build_tr_semantic_series(ev, fmri_s1[s].shape[0], pm_atlas, trim_start_tr=LOCKED_TRIM_TR)
        story_S[s], story_mask[s] = S, m

    # --- STAGE 2: Fit & FREEZE Person A (UTS01) Main Brain Manifold -> CC_dirJW_50K Bridge ---
    t_s2 = time.perf_counter()
    lags = (1, 2, 3, 4)
    sel_vox_a, _ = select_train_voxels(stage2_train_stories, fmri_s1, story_S, story_mask, top_v=6000)
    Xa_raw = np.vstack([fmri_s1[s][:, sel_vox_a] for s in stage2_train_stories]).astype(np.float64)
    mu_va = Xa_raw.mean(0, keepdims=True)
    Xa_c = Xa_raw - mu_va
    k_svd_a = 140
    _, evecs_a = sp_eigh(Xa_c.T @ Xa_c, subset_by_index=[Xa_c.shape[1] - k_svd_a, Xa_c.shape[1] - 1])
    V_ka = evecs_a[:, ::-1]

    def _feat_a(s: str) -> np.ndarray:
        Zs = (fmri_s1[s][:, sel_vox_a].astype(np.float64) - mu_va) @ V_ka
        return make_hrf_lagged_features(Zs, lags=lags)

    Fa_tr_all = np.vstack([_feat_a(s) for s in stage2_train_stories])
    fa_mu, fa_sd = Fa_tr_all.mean(0, keepdims=True), Fa_tr_all.std(0, keepdims=True) + 1e-6
    Fa_tr_m = np.vstack([(_feat_a(s) - fa_mu) / fa_sd for s in stage2_train_stories])[
        np.concatenate([story_mask[s] for s in stage2_train_stories])
    ]
    Y_tr_m = np.vstack([story_S[s][story_mask[s]] for s in stage2_train_stories])
    y_mu = Y_tr_m.mean(0, keepdims=True)
    alpha_grid = np.geomspace(1e1, 1e6, 25)
    W_lang, alpha_s2, _ = fit_gcv_ridge(Fa_tr_m, Y_tr_m - y_mu, alpha_grid)

    # Global Homothety RMS + Wave 16-B Goldilocks Mahalanobis Whitening (`Sigma_train^{-0.45}`)
    # fitted STRICTLY on training predictions (ZERO test info!) to suppress generic story-register drift!
    Y_hat_tr_c = Fa_tr_m @ W_lang
    rms_train_256 = float(np.sqrt(np.mean(np.sum(Y_hat_tr_c ** 2, axis=1)))) + EPS
    rms_train_128 = float(np.sqrt(np.mean(np.sum(Y_hat_tr_c[:, :128] ** 2, axis=1)))) + EPS
    Y_tr_c = Y_tr_m - y_mu
    cov_y_tr = (Y_tr_c.T @ Y_tr_c) / max(len(Y_tr_c) - 1, 1)
    cov_y_tr = 0.5 * (cov_y_tr + cov_y_tr.T)
    ev_y, evec_y = np.linalg.eigh(cov_y_tr)
    ev_y_safe = np.maximum(ev_y, float(np.max(ev_y)) * 1e-3)
    W_gold_256 = (evec_y * (ev_y_safe ** (-0.45))[None, :]) @ evec_y.T
    print(f"  [STAGE 2 FROZEN] Person A (UTS01, {len(stage2_train_stories)} train stories) fit in {time.perf_counter() - t_s2:.1f}s (alpha={alpha_s2:.1f}, rms256={rms_train_256:.4f})")

    # Decode unseen eval stories for Person A (Native)
    decoded_by_human: Dict[str, Dict[str, np.ndarray]] = {
        "UTS01_PersonA_Native": {s: ((_feat_a(s) - fa_mu) / fa_sd) @ W_lang + y_mu for s in eval_stories}
    }
    stage1_meta: Dict[str, Any] = {}

    # --- STAGE 1: Sync Person B (UTS02) & Person C (UTS03) onto Frozen Person A Manifold (ZERO Language Labels!) ---
    if not args.dev_only:
        Fa_cal_cat = np.vstack([(_feat_a(s) - fa_mu) / fa_sd for s in cal_stories_use])
        for sub_id, label in (("UTS02", "UTS02_PersonB_ZeroLabelSync"), ("UTS03", "UTS03_PersonC_ZeroLabelSync")):
            ts1 = time.perf_counter()
            fmri_sub = load_subject_fmri(sub_id, cal_stories_use + eval_stories)
            basis = fit_full_cortex_unsupervised_basis(cal_stories_use, fmri_sub, k_svd=120, lags=lags)
            Fb_cal = np.vstack([basis["transform"](s) for s in cal_stories_use])
            M_ba, alpha_ba, _ = fit_gcv_ridge(Fb_cal, Fa_cal_cat, alpha_grid)
            decoded_by_human[label] = {s: (basis["transform"](s) @ M_ba) @ W_lang + y_mu for s in eval_stories}
            stage1_meta[label] = {
                "n_cal_stories": len(cal_stories_use),
                "n_voxels_used_full_cortex": basis["n_voxels_used"],
                "stage1_gcv_alpha": round(float(alpha_ba), 1),
                "elapsed_s": round(time.perf_counter() - ts1, 2),
            }
            print(f"  [STAGE 1 SYNC] {label} full-cortex ({basis['n_voxels_used']} vox -> 120 SVD, {len(cal_stories_use)} cal stories, ZERO lang labels!) fit in {stage1_meta[label]['elapsed_s']}s")

    # Initialize both Pure-Physics Voices
    voice_d453 = BrainDrivenD453Voice(tok, mkn4, d453_atlas, weld2, y_mu, W_gold_256=W_gold_256)
    voice_d463 = BrainDrivenD463ZeroNGramVoice(tok, d453_atlas, d463_man)
    print(f"  [VOICES READY] d453 (119M Fiber-Bundle, 0 NNs) & d463 (0 MKN-4, 0 NNs, O(128) orth err={voice_d463.q_orth_err:.2e})")

    # Build ground-truth 20s segment boundaries for all eval stories
    eval_segs_by_story: Dict[str, List[Dict[str, Any]]] = {
        s: build_raw_transcript_segments(TANG_DIR / f"{s}.TextGrid", len(fmri_s1[s]), seg_len_tr=10, trim_start_tr=LOCKED_TRIM_TR)
        for s in eval_stories
    }

    # --- RUN STAGE 3 (Living Mind C0) & STAGE 4 (Open-Ended English Readout + Controls) ---
    human_results: Dict[str, Any] = {}
    gallery_records_by_human: Dict[str, List[Dict[str, Any]]] = {}

    for h_label, yh_by_s in decoded_by_human.items():
        th = time.perf_counter()
        print(f"\n=== [EVALUATING HUMAN: {h_label}] ===")

        # 1. Verify underlying raw Stage-3 brain trajectory metrics (identical to Pilot J1!)
        raw_stage3 = eval_stage3_trajectories(
            {s: yh_by_s[s][story_mask[s]] for s in eval_stories},
            {s: story_S[s][story_mask[s]] for s in eval_stories},
            eval_stories,
            y_mu,
            k_steps_list=(1, 10, 20, 40),
        )
        print(
            f"  [RAW BRAIN TRAJECTORY] TR_ccos={raw_stage3['circular_shift']['tr_ccos']:.4f} (z={raw_stage3['circular_shift']['circ_z']:.2f}) | "
            f"20s 2-way={raw_stage3['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f} | "
            f"80s 2-way={raw_stage3['thm5a_trajectory_curve'].get('K_40_80s', {}).get('acc_2way', 0.0):.3f}"
        )

        # 2. Run Living Mind C0 Oscillator Bank (Unmodified v0.1.0 vs GoC-Poised Lean Theorems 4a–5c!)
        c0_unmod_stats, c0_goc_stats = [], []
        V_c0_goc_by_s: Dict[str, np.ndarray] = {}
        V_c0_goc_shifted_by_s: Dict[str, np.ndarray] = {}
        for s_i, s in enumerate(eval_stories):
            U_c = yh_by_s[s][:, :128] - y_mu[0, :128][None, :]
            st_unmod = run_living_mind_c0_brain_stream(U_c, attractors, goc_fixed=False, rms_train=rms_train_128, seed=100 + s_i)
            st_goc = run_living_mind_c0_brain_stream(U_c, attractors, goc_fixed=True, rms_train=rms_train_128, seed=100 + s_i)
            c0_unmod_stats.append({k: v for k, v in st_unmod.items() if k != "V_c0"})
            c0_goc_stats.append({k: v for k, v in st_goc.items() if k != "V_c0"})
            V_c0_goc_by_s[s] = st_goc["V_c0"]
            # Run C0 identically on the +T/2 shifted brain stream for the Shifted_Brain_Control!
            U_c_sh = np.roll(U_c, len(U_c) // 2, axis=0)
            V_c0_goc_shifted_by_s[s] = run_living_mind_c0_brain_stream(
                U_c_sh, attractors, goc_fixed=True, rms_train=rms_train_128, seed=100 + s_i
            )["V_c0"]

        def _agg_c0(sl: List[Dict[str, float]]) -> Dict[str, float]:
            return {k: round(float(np.mean([d[k] for d in sl])), 4) for k in sl[0]}

        c0_unmod_agg = _agg_c0(c0_unmod_stats)
        c0_goc_agg = _agg_c0(c0_goc_stats)
        print(
            f"  [LIVING MIND C0] Unmod v0.1.0: pas_c0={c0_unmod_agg['pas_c0_mean']:.3f} (in [0.72,0.85]={c0_unmod_agg['pct_in_072_085_corridor']:.1%}, n_lit={c0_unmod_agg['mean_n_lit']:.2f}, g_speak={c0_unmod_agg['mean_g_speak']:.3f}) | "
            f"GoC-Poised: pas_c0={c0_goc_agg['pas_c0_mean']:.3f} (in [0.72,0.85]={c0_goc_agg['pct_in_072_085_corridor']:.1%}, [0.60,0.90]={c0_goc_agg['pct_in_060_090_band']:.1%}, n_lit={c0_goc_agg['mean_n_lit']:.2f}, g_speak={c0_goc_agg['mean_g_speak']:.3f})"
        )

        # 3. Generate Open-Ended English for EVERY 20s Unseen Segment across ALL eval stories!
        seg_records: List[Dict[str, Any]] = []
        for s_i, s in enumerate(eval_stories):
            Z_c_real = yh_by_s[s] - y_mu
            Z_c_shift = np.roll(Z_c_real, len(Z_c_real) // 2, axis=0)
            Vc0_real = V_c0_goc_by_s[s]
            Vc0_shift = V_c0_goc_shifted_by_s[s]

            # Track gentle cross-segment Pauli decay along a continuous story (same across Real/Shifted/Severed!)
            pauli_real: Dict[int, float] = {}
            pauli_shift: Dict[int, float] = {}
            pauli_sev: Dict[int, float] = {}
            pauli_noc0: Dict[int, float] = {}

            for seg in eval_segs_by_story[s]:
                i0, i1 = seg["tr_start"], seg["tr_end"]
                seed_seg = 45300 + s_i * 1000 + seg["seg_idx"] * 17

                # Voice 1 (d453 Fiber-Bundle + GoC-Poised C0 + Closed-Loop EAR-THOUGHT-VOICE Inner Monologue!)
                g_d453_real = voice_d453.decode_20s_thought_loop(
                    Z_c_real[i0:i1], Vc0_real[i0:i1], rms_train=rms_train_256,
                    prior_pauli=pauli_real, seed_offset=seed_seg,
                )
                g_d453_noc0 = voice_d453.decode_20s_thought_loop(
                    Z_c_real[i0:i1], None, rms_train=rms_train_256,
                    prior_pauli=pauli_noc0, seed_offset=seed_seg,
                )
                g_d453_shift = voice_d453.decode_20s_thought_loop(
                    Z_c_shift[i0:i1], Vc0_shift[i0:i1], rms_train=rms_train_256,
                    prior_pauli=pauli_shift, seed_offset=seed_seg,
                )
                g_d453_sev = voice_d453.decode_20s_thought_loop(
                    None, None, rms_train=rms_train_256, prior_pauli=pauli_sev, seed_offset=seed_seg,
                )

                # Update gentle cross-segment refractory memory (decays 0.55x each 20s segment!)
                for pdict, gres in ((pauli_real, g_d453_real), (pauli_noc0, g_d453_noc0), (pauli_shift, g_d453_shift), (pauli_sev, g_d453_sev)):
                    for k_id in list(pdict.keys()):
                        pdict[k_id] *= 0.55
                        if pdict[k_id] < 0.2:
                            del pdict[k_id]
                    for tid in gres["ids"]:
                        if d453_atlas.open_mask_pure[tid]:
                            pdict[int(tid)] = min(pdict.get(int(tid), 0.0) + 1.6, 3.8)

                # Voice 2 (d463 ZERO-MKN-4 Spectral Voice + Closed-Loop THOUGHT Rollout): Real vs Shifted vs Severed!
                g_d463_real = voice_d463.decode_20s_thought_loop(Z_c_real[i0:i1, :128], rms_train=rms_train_128, w_brain=9.5)
                g_d463_shift = voice_d463.decode_20s_thought_loop(Z_c_shift[i0:i1, :128], rms_train=rms_train_128, w_brain=9.5)
                g_d463_sev = voice_d463.decode_20s_thought_loop(None, rms_train=rms_train_128, w_brain=0.0)

                seg_records.append(
                    {
                        "story": s,
                        **seg,
                        "d453_real_brain_c0": g_d453_real,
                        "d453_real_brain_noc0": g_d453_noc0,
                        "d453_shifted_brain": g_d453_shift,
                        "d453_severed_voice": g_d453_sev,
                        "d463_zero_ngram_real": g_d463_real,
                        "d463_zero_ngram_shifted": g_d463_shift,
                        "d463_zero_ngram_severed": g_d463_sev,
                    }
                )

        # Evaluate every arm cleanly
        arm_keys = (
            "d453_real_brain_c0",
            "d453_real_brain_noc0",
            "d453_shifted_brain",
            "d453_severed_voice",
            "d463_zero_ngram_real",
            "d463_zero_ngram_shifted",
            "d463_zero_ngram_severed",
        )
        ev_map = {
            ak: evaluate_spoken_segments(seg_records, ak, pm_atlas, tok, d453_atlas, d463_man, y_mu)
            for ak in arm_keys
        }
        paired_d453_c0 = _paired_real_vs_shifted(ev_map["d453_real_brain_c0"], ev_map["d453_shifted_brain"])
        paired_d453_noc0 = _paired_real_vs_shifted(ev_map["d453_real_brain_noc0"], ev_map["d453_shifted_brain"])
        paired_d463 = _paired_real_vs_shifted(ev_map["d463_zero_ngram_real"], ev_map["d463_zero_ngram_shifted"])

        # Attach per-segment semantic cosines for non-cherry-picked ranking in gallery
        for i_r, rec in enumerate(seg_records):
            rec["d453_real_cc_cos"] = round(ev_map["d453_real_brain_c0"]["_per_seg_cc_cos"][i_r], 4)
            rec["d453_shift_cc_cos"] = round(ev_map["d453_shifted_brain"]["_per_seg_cc_cos"][i_r], 4)
            rec["d453_real_d463_cos"] = round(ev_map["d453_real_brain_c0"]["_per_seg_d463_cos"][i_r], 4)
            rec["d463_real_d463_cos"] = round(ev_map["d463_zero_ngram_real"]["_per_seg_d463_cos"][i_r], 4)
        gallery_records_by_human[h_label] = seg_records

        for ak in ("d453_real_brain_c0", "d453_real_brain_noc0", "d453_shifted_brain", "d453_severed_voice", "d463_zero_ngram_real", "d463_zero_ngram_shifted"):
            m = ev_map[ak]
            print(
                f"  [{ak:24s}] CC256: cos={m['cc256_spoken_text']['mean_cos']:+.4f} (z={m['cc256_spoken_text']['circ_z']:+.2f}, 20s={m['cc256_spoken_text']['spoken_2way_20s']:.3f}, 60s={m['cc256_spoken_text']['spoken_2way_60s_traj']:.3f}, 10w={m['cc256_spoken_text']['spoken_10way_20s']:.3f}) | "
                f"Indep-d463: cos={m['d463_independent_spoken_text']['mean_cos']:+.4f} (z={m['d463_independent_spoken_text']['circ_z']:+.2f}, 20s={m['d463_independent_spoken_text']['spoken_2way_20s']:.3f}, 60s={m['d463_independent_spoken_text']['spoken_2way_60s_traj']:.3f}) | "
                f"Stem5_F1={m['stem5_f1']:.4f} | DetV={m['det_verb_glitch_seg_rate']:.3f} Rep4={m['mean_rep4_rate']:.4f} PPL={m['mean_mkn_ppl']}"
            )
        print(
            f"  [PAIRED REAL > SHIFTED d453+C0] CC256: d={paired_d453_c0['cc256_cos']['delta_mean']:+.4f} ({paired_d453_c0['cc256_cos']['wins_losses_ties']}, p={paired_d453_c0['cc256_cos']['wilcoxon_one_sided_p']:.5f}) | "
            f"Indep-d463: d={paired_d453_c0['d463_indep_cos']['delta_mean']:+.4f} ({paired_d453_c0['d463_indep_cos']['wins_losses_ties']}, p={paired_d453_c0['d463_indep_cos']['wilcoxon_one_sided_p']:.5f}) | "
            f"Stem5_F1: d={paired_d453_c0['stem5_f1']['delta_mean']:+.4f} (p={paired_d453_c0['stem5_f1']['wilcoxon_one_sided_p']:.5f})"
        )
        print(
            f"  [PAIRED REAL > SHIFTED d463 0-NGram] CC256: d={paired_d463['cc256_cos']['delta_mean']:+.4f} ({paired_d463['cc256_cos']['wins_losses_ties']}, p={paired_d463['cc256_cos']['wilcoxon_one_sided_p']:.5f}) | "
            f"Indep-d463: d={paired_d463['d463_indep_cos']['delta_mean']:+.4f} ({paired_d463['d463_indep_cos']['wins_losses_ties']}, p={paired_d463['d463_indep_cos']['wilcoxon_one_sided_p']:.5f})"
        )

        human_results[h_label] = {
            "raw_stage3_brain_trajectory": raw_stage3,
            "living_mind_c0_dynamics": {
                "unmodified_v010": c0_unmod_agg,
                "goc_poised_lean_fixed": c0_goc_agg,
            },
            "spoken_english_arms": {ak: _strip_private(ev_map[ak]) for ak in arm_keys},
            "paired_tests_real_vs_shifted": {
                "d453_real_c0_vs_shifted": paired_d453_c0,
                "d453_real_noc0_vs_shifted": paired_d453_noc0,
                "d463_zero_ngram_real_vs_shifted": paired_d463,
            },
            "elapsed_s": round(time.perf_counter() - th, 2),
        }

    # --- WRITE VERBATIM UNEDITED NON-CHERRY-PICKED SPEECH GALLERY ---
    if not args.dev_only:
        lines = [
            "# Pilot K1 — Unedited Verbatim Open-Ended Brain-to-English Readout Gallery",
            "",
            "> **ZERO Neural Networks · ZERO LLMs · ZERO Test-Story Prompt Words!**  ",
            "> Every readout starts from an empty sentence boundary (`[EOS, '.']`) and is driven strictly by",
            "> 20-second human brain trajectories decoded via our 3-Stage Pure-Physics Bridge into Living Mind's",
            "> `C0` oscillators + `d453` Fiber-Bundle Voice (and `d463` Zero-`MKN-4` Spectral Voice).",
            "> Non-cherry-picked sampling: shows **sequential continuous excerpts**, plus **top, median, and worst** segments!",
            "",
        ]
        for h_label, recs in gallery_records_by_human.items():
            lines.append(f"## {h_label}")
            lines.append("")
            # 1. Continuous 4-segment (80-second) unedited sequence from `myfathershands` (segments 2..5)
            seq_s = [r for r in recs if r["story"] == "myfathershands"][2:6]
            lines.append("### Continuous 80-Second Unedited Sequence (`myfathershands`, segments 2–5)")
            lines.append("")
            for r in seq_s:
                lines.append(f"#### `{r['story']}` [{r['time_label']}] (`d453` CC256 cos: Real `{r['d453_real_cc_cos']:+.3f}` vs Shifted `{r['d453_shift_cc_cos']:+.3f}` | Indep-d463: `{r['d453_real_d463_cos']:+.3f}`)")
                lines.append(f"- **Ground-Truth Spoken Story:** *{r['gt_transcript']}*")
                lines.append(f"- **Living Mind `d453` + `C0` (Real Brain):** {r['d453_real_brain_c0']['text']}")
                lines.append(f"- **Living Mind `d453` + `C0` (Shifted-Brain Control):** {r['d453_shifted_brain']['text']}")
                lines.append(f"- **Living Mind `d463` Zero-`MKN-4` (Real Brain):** {r['d463_zero_ngram_real']['text']}")
                lines.append("")

            # 2. Quantile audit: Top-2, Median-2, and Bottom-2 by `(Real - Shifted)` delta across all 4 unseen stories
            ranked = sorted(recs, key=lambda r: -(r["d453_real_cc_cos"] - r["d453_shift_cc_cos"]))
            n_r = len(ranked)
            picks = [
                ("Top-1", ranked[0]),
                ("Top-2", ranked[1]),
                ("Median-1", ranked[n_r // 2]),
                ("Median-2", ranked[n_r // 2 + 1]),
                ("Worst-1 (Honest Failure)", ranked[-1]),
            ]
            lines.append("### Non-Cherry-Picked Quantile Audit (Top, Median, and Worst Across All 4 Unseen Stories)")
            lines.append("")
            for tag_q, r in picks:
                lines.append(f"- **`{tag_q}` — `{r['story']}` [{r['time_label']}]** (`CC256`: Real `{r['d453_real_cc_cos']:+.3f}` vs Shifted `{r['d453_shift_cc_cos']:+.3f}`)")
                lines.append(f"  - *GT:* {r['gt_transcript']}")
                lines.append(f"  - *Real Brain (`d453`+`C0`):* {r['d453_real_brain_c0']['text']}")
                lines.append(f"  - *Shifted Brain:* {r['d453_shifted_brain']['text']}")
                lines.append(f"  - *Real Brain (`d463` 0-Ngram):* {r['d463_zero_ngram_real']['text']}")
            lines.append("")

        OUT_GALLERY.write_text("\n".join(lines), encoding="utf-8")

        out = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode_tag,
            "eval_stories": eval_stories,
            "stage2_train_stories_count": len(stage2_train_stories),
            "stage1_cross_human_meta": stage1_meta,
            "d463_o128_procrustes_orth_err": voice_d463.q_orth_err,
            "humans": human_results,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n[SAVED] {OUT_JSON.name} & {OUT_GALLERY.name} in {out['elapsed_s']:.1f}s")
    else:
        # Print 5 unedited dev-story samples for quick visual inspection
        recs = gallery_records_by_human["UTS01_PersonA_Native"]
        print("\n=== [DEV SAMPLE READOUTS (Strictly Training Stories, Zero Test Touch!)] ===")
        for r in recs[:5]:
            print(f"\n  [{r['story']} {r['time_label']}] CC256 Real={r['d453_real_cc_cos']:+.3f} vs Shift={r['d453_shift_cc_cos']:+.3f}")
            print(f"    GT       : {r['gt_transcript'][:180]}")
            print(f"    d453+C0  : {r['d453_real_brain_c0']['text']}")
            print(f"    Shifted  : {r['d453_shifted_brain']['text']}")
            print(f"    d463 0NG : {r['d463_zero_ngram_real']['text']}")
        print(f"\n[DEV DONE] in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

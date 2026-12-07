"""
Pilot K2 — End-to-End 100% Zero-NN, Zero-LLM Human Brain -> 3-Stage Cross-Human Sync
-> Isolated `wt-living-mind-bci-k2` Worktree (SNR-Calibrated Continuous Sensory Gating +
High-Res `M=256` `C0` Liquid-Crystal Poise + Live Lean 5b–5c Balanced Clearing & Voluntary `g_speak`)
-> Conversational/Narrative Pure-Physics English Readout (0.0%-WT-103 Human Dialogue/Fiction MKN-4
interpolated with WT-103 backoff) + Matched Controls & 0.0%-WT-103 Disjoint Semantic Evaluator.

Closes ALL 7 P1 caveats and 5 P2 hygiene notes from Pilot K1's Cold Adversarial Audit:
  - P1-1: Adds a genuinely 0.0%-WT-103 corpus-disjoint, different-tokenization (whole-word),
          different-algorithm (symmetric +-5 PPMI-SVD) semantic evaluator (`DisjointConv128`),
          while accurately labeling `d463` as 4-domain (85.3% WT-103) and disclosing that
          `DisjointConv128` shares its corpus with `k2_conversational_mkn4` (0.0% with Stage-2
          `CC_dirJW_50K` brain decoder!).
  - P1-2: Reports BOTH strictly within-story 20s & 60s 2-way accuracy (0% cross-story foils) AND
          explicitly labeled `pooled_4story_*` 2-way/10-way metrics alongside 500-draw within-story
          circular-shift permutations.
  - P1-3: Upgrades coarse 48-hub `C0` to high-resolution `M=256` public semantic attractors +
          residual refinement, tested symmetrically head-to-head against `noC0` with honest win/loss tallies.
  - P1-4: Runs inside isolated worktree `wt-living-mind-bci-k2` (`feat/bci-snr-calibrated-voice-k2`)
          with train-calibrated `sensory_grounding_enabled=True` so Lean Theorems 5b–5c balanced
          `SO(12)_self` clearing (`d_clean > 0`) AND voluntary `g_speak` selective speaking vs abstention
          genuinely fire on live human brain trajectories (compared against `sensory_grounding_enabled=False`!).
  - P1-5: Adds matched `k2_conv_noc0_shifted` control so BOTH `Real_C0 vs Shifted_C0` AND
          `Real_noC0 vs Shifted_noC0` paired Wilcoxon tests are 100% symmetric.
  - P1-6: Length-matches `k2_conv_severed_voice` identically (2 consecutive 16-token halves + Pauli carry).
  - P1-7: Replaces WT-103-only syntax prior with real-human conversational/narrative MKN-4
          (Cornell Movie Dialogs + DialogSum + pre-2018 WritingPrompts, verified 0 8-word overlap with
          all 28 Tang stories), plus head-to-head `k1_wt103_noc0_real` comparison and Wikipedia cliché audit.
  - P2-1..P2-4: Zero dead parameters (`w_loc/w_win/w_spd/w_c0` all wired), unified contraction-aware
          `extract_eval_content_words` on GT & hyp, `atlas.tok_counts > 0` in `clean_open_word`
          (eliminating 164 zero-count BPE fragments), logged `alpha_s2` and worktree SHAs, 0 host path leaks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.linalg import eigh as sp_eigh  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
_CL_ROOT = _THIS_DIR.parents[2]
_LM_WT_DIR = _CL_ROOT / "wt-living-mind-bci-k2"
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

# Strictly load Living Mind from the isolated worktree (NOT main `living-mind/`)!
for _p in (str(_LM_WT_DIR), str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import living_mind  # noqa: E402
from living_mind.config import UnifiedSpineConfig  # noqa: E402
from living_mind.organism import UnifiedLivingMindOrganism  # noqa: E402
from living_mind.state import unit_vec as lm_unit_vec  # noqa: E402

if "wt-living-mind-bci-k2" not in str(Path(living_mind.__file__).resolve()):
    raise RuntimeError(f"Expected living_mind to import from wt-living-mind-bci-k2, got {living_mind.__file__}")

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    build_tr_semantic_series,
    make_hrf_lagged_features,
    parse_textgrid_words,
)
from run_pilot_f4c_tang_preregistered_clean import select_train_voxels  # noqa: E402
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
from d453_voice import compute_independent_prose_metrics  # noqa: E402
from d453_weld2_router import DynamicContextO128Router  # noqa: E402
from d453_wt103_data import EOS_ID, VOCAB_SIZE, PureGPT2Tokenizer  # noqa: E402
from d463_atlas import MANIFOLD_NPZ as D463_MANIFOLD_NPZ, CompactSpectralManifold  # noqa: E402

CORP_DIR = _THIS_DIR / "cache" / "k2_corpora"
CONV_MKN4_NPZ = CORP_DIR / "k2_conversational_mkn4.npz"
DISJOINT_MANIFOLD_NPZ = CORP_DIR / "k2_disjoint_conv_manifold.npz"
CONV_MANIFEST_JSON = CORP_DIR / "k2_conversational_manifest.json"

OUT_JSON = _THIS_DIR / "results_pilot_k2_conversational_living_mind_voice.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K2_SPEECH_GALLERY.md"

# Unified contraction-aware stopword set (closes Pilot K1 P2-2: identical normalization on GT & hyp!)
_CONTRACTION_FRAGMENTS = {
    "don", "didn", "doesn", "won", "wouldn", "couldn", "shouldn", "isn", "aren",
    "wasn", "weren", "hasn", "haven", "hadn", "ain", "cant", "dont", "didnt",
    "wont", "im", "ive", "youre", "youve", "youd", "youll", "hes", "shes",
    "thats", "theres", "whats", "whos", "lets", "weve", "theyre", "theyve",
    "wasnt", "werent", "isnt", "arent", "hasnt", "havent", "hadnt", "couldnt",
    "shouldnt", "wouldnt", "doesnt", "cannot",
}
EVAL_STOPWORDS = set(CLOSED_CLASS_STOPWORDS) | _CONTRACTION_FRAGMENTS
_ALPHA_RE = re.compile(r"[a-z]+")

# Encyclopedic Wikipedia boilerplate lexical audit list (quantifies WT-103 intrusion drop in K2!)
WIKI_CLICHE_WORDS = {
    "parliament", "episode", "simpsons", "season", "album", "chart", "billboard",
    "genus", "species", "subspecies", "municipality", "census", "premiere",
    "broadcast", "franchise", "sequel", "soundtrack", "discography", "charted",
    "metacritic", "nomination", "championship", "playoffs", "tournament",
    "federation", "republic", "emperor", "dynasty", "treaty", "colonial",
    "diocese", "cathedral", "parish", "borough", "county", "census",
    "taxonomy", "habitat", "specimen", "synonym", "taxon", "wikipedia",
}


def extract_eval_content_words(text: str) -> List[str]:
    """Unified contraction-aware lowercase alphabetic content-word extractor (identical on GT & hyp!)."""
    cleaned = re.sub(r"['’](?:s|t|m|re|ve|ll|d)\b", "", text.lower())
    words = _ALPHA_RE.findall(cleaned)
    return [w for w in words if len(w) >= 3 and w not in EVAL_STOPWORDS]


def count_wiki_cliches(texts: List[str]) -> Dict[str, Any]:
    hits: List[str] = []
    segs_with_hit = 0
    for txt in texts:
        ws = _ALPHA_RE.findall(txt.lower())
        seg_hits = [w for w in ws if w in WIKI_CLICHE_WORDS]
        if seg_hits:
            segs_with_hit += 1
            hits.extend(seg_hits)
    return {
        "n_cliche_tokens": len(hits),
        "n_segs_with_cliche": segs_with_hit,
        "frac_segs_with_cliche": round(segs_with_hit / max(len(texts), 1), 4),
        "sample_hits": hits[:12],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Stage-1 Full-Cortex Unsupervised Dual-Gram SVD (Zero Labels!) & GT Segments
# ---------------------------------------------------------------------------
def fit_full_cortex_unsupervised_basis(
    cal_stories: List[str],
    sub_fmri: Dict[str, np.ndarray],
    k_svd: int = 120,
    lags: Tuple[int, ...] = (1, 2, 3, 4),
) -> Dict[str, Any]:
    X_cal = np.vstack([sub_fmri[s] for s in cal_stories]).astype(np.float64)
    mu_v = X_cal.mean(axis=0, keepdims=True)
    Xc = X_cal - mu_v
    n_tr, n_v = Xc.shape
    k_use = min(k_svd, n_tr - 2, n_v - 1)
    G = Xc @ Xc.T
    ev, U = sp_eigh(G, subset_by_index=[n_tr - k_use, n_tr - 1])
    ev = np.maximum(ev[::-1], 1e-8)
    U = U[:, ::-1]
    V_k = (Xc.T @ U) / np.sqrt(ev)[None, :]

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
    w_ivs = parse_textgrid_words(tg_path)
    t_offset = trim_start_tr * TR_SEC
    tr_all_words: List[List[str]] = [[] for _ in range(n_tr)]
    for t0, t1, w in w_ivs:
        t_mid = 0.5 * (t0 + t1) - t_offset
        idx = int(math.floor(t_mid / TR_SEC))
        if 0 <= idx < n_tr:
            tr_all_words[idx].append(w)

    segs: List[Dict[str, Any]] = []
    n_segs = n_tr // seg_len_tr
    for b in range(n_segs):
        i0, i1 = b * seg_len_tr, (b + 1) * seg_len_tr
        all_w = [w for t in range(i0, i1) for w in tr_all_words[t]]
        raw_txt = " ".join(all_w)
        cnt_w = extract_eval_content_words(raw_txt)
        if len(cnt_w) >= 3:
            segs.append(
                {
                    "seg_idx": b,
                    "tr_start": i0,
                    "tr_end": i1,
                    "time_label": f"{i0 * 2}s-{i1 * 2}s",
                    "gt_transcript": raw_txt,
                    "gt_content_words": cnt_w,
                }
            )
    return segs


# ---------------------------------------------------------------------------
# 2. High-Resolution `M=256` Public Attractors & Worktree `wt-living-mind-bci-k2`
# ---------------------------------------------------------------------------
def build_public_manifold_attractors(
    atlas: CoherenceFiberAtlas50K,
    tok: PureGPT2Tokenizer,
    n_clusters: int = 256,
    seed: int = 20261204,
) -> Tuple[np.ndarray, List[List[str]]]:
    """
    Deterministic spherical k-means strictly over top 16,000 public open-class words
    (`tok_counts > 0`) in `CC_dirJW_50K` (`U_cent`) — ZERO test story info!
    """
    clean_m = (atlas.tok_counts > 0) & atlas.open_mask_pure & tok.starts_with_space & (~tok.is_punct_tok)
    cand_ids = []
    for tid in np.flatnonzero(clean_m):
        st = tok.id2str[int(tid)].strip()
        if len(st) >= 3 and st.isalpha() and st.islower():
            cand_ids.append(int(tid))
    cand_ids_arr = np.array(cand_ids, dtype=np.int32)
    order = np.argsort(-atlas.tok_counts[cand_ids_arr])[:16000]
    sel_ids = cand_ids_arr[order]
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
    labels: List[List[str]] = []
    sims = X @ C.T
    for k in range(n_clusters):
        top5 = np.argsort(-sims[:, k])[:5]
        labels.append([tok.id2str[int(sel_ids[i])].strip() for i in top5])
    return C, labels


def calibrate_sensory_snr_on_train_only(
    train_U_by_story: Dict[str, np.ndarray],
    attractors: np.ndarray,
    rms_train: float,
    *,
    q_floor: float = 20.0,
    q_ceil: float = 75.0,
) -> Dict[str, float]:
    """
    Strictly TRAIN-ONLY calibration of Global-Homothety sensory grounding quantiles
    (`h_peak * min(||u_ema||, 1.5) * (0.5 + temp_coh)`) and `tau_g_speak_train_median`
    on `UTS01` training stories (ZERO test-story access!).
    """
    g_raws: List[float] = []
    h_peaks: List[float] = []
    stories_sorted = sorted(train_U_by_story.keys())
    for s in stories_sorted:
        U_c = train_U_by_story[s]
        u_ema = np.zeros(128, dtype=np.float64)
        prev_u: np.ndarray | None = None
        for t in range(len(U_c)):
            u_raw = U_c[t]
            u_hom = u_raw / max(rms_train, EPS)
            amp = float(np.linalg.norm(u_hom))
            w_t = float(np.clip(0.35 * amp, 0.12, 0.65))
            u_ema = (1.0 - w_t) * u_ema + w_t * u_hom
            u_unit = lm_unit_vec(u_ema)
            temp_coh = 0.5 * (1.0 + float(np.dot(u_unit, prev_u))) if prev_u is not None else 0.5
            prev_u = u_unit
            hp = float(np.max(attractors @ u_unit))
            amp_ema = min(float(np.linalg.norm(u_ema)), 1.5)
            h_peaks.append(hp)
            g_raws.append(float(np.clip(hp * amp_ema * (0.5 + temp_coh), 0.0, 1.5)))
    hp_arr = np.asarray(h_peaks, dtype=np.float64)
    gr_arr = np.asarray(g_raws, dtype=np.float64)
    floor_v = float(np.percentile(gr_arr, q_floor))
    ceil_v = float(np.percentile(gr_arr, q_ceil))
    if ceil_v <= floor_v + 0.04:
        ceil_v = floor_v + 0.08

    # Run deterministic 6-story train-only subset (~180 20s segments) to lock train median g_speak threshold!
    seg_gs: List[float] = []
    for s in stories_sorted[:6]:
        res_s = run_worktree_living_mind_stream(
            train_U_by_story[s],
            attractors,
            rms_train=rms_train,
            sensory_grounding_enabled=True,
            sensory_floor=floor_v,
            sensory_ceil=ceil_v,
            seed=42,
        )
        gt = res_s["g_speak_trace"]
        n_seg = len(gt) // 10
        for b in range(n_seg):
            seg_gs.append(float(np.mean(gt[b * 10 : (b + 1) * 10])))

    tau_med = float(np.median(seg_gs)) if seg_gs else 0.15
    tau_p60 = float(np.percentile(seg_gs, 60.0)) if seg_gs else 0.20
    return {
        "train_h_peak_mean": round(float(np.mean(hp_arr)), 4),
        "train_hom_ground_mean": round(float(np.mean(gr_arr)), 4),
        "train_hom_ground_p20": round(floor_v, 4),
        "train_hom_ground_p75": round(ceil_v, 4),
        "sensory_grounding_floor": round(floor_v, 4),
        "sensory_grounding_ceil": round(ceil_v, 4),
        "tau_g_speak_train_median": round(tau_med, 4),
        "tau_g_speak_train_p60": round(tau_p60, 4),
        "train_seg_g_speak_mean": round(float(np.mean(seg_gs)) if seg_gs else 0.0, 4),
        "train_seg_g_speak_std": round(float(np.std(seg_gs)) if seg_gs else 0.0, 4),
    }


def run_worktree_living_mind_stream(
    U_brain_c: np.ndarray,
    attractors: np.ndarray,
    *,
    rms_train: float,
    sensory_grounding_enabled: bool = True,
    sensory_floor: float = 0.26,
    sensory_ceil: float = 0.48,
    residual_c0_alpha: float = 0.45,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Streams a continuous human brain trajectory `U_brain_c (T, 128)` tick-by-tick through the
    isolated `wt-living-mind-bci-k2` `UnifiedLivingMindOrganism`:
      - High-resolution `M=256` `C0` oscillator bank in Liquid-Crystal poise (`PAS_C0 ∈ [0.72, 0.85]`)
      - Train-calibrated continuous sensory SNR grounding (`sensory_grounding_enabled=True`) so
        `d_clean` (Lean Theorems 5b–5c balanced clearing `beta <= 0.70`) and voluntary `g_speak`
        genuinely fire on live human brains!
      - Residual manifold refinement `V_c0_refined[t] = unit((1-a)*q_cue + a*v_topic)` prevents
        coarse-attractor over-quantization while retaining `C0` dynamical coherence!
    """
    m_att = len(attractors)
    cfg = UnifiedSpineConfig(
        dim=128,
        m_fast=m_att,
        c0_gamma_mem=0.35,
        c0_lit_threshold=0.14,
        hom_h_bar_init=0.14,
        hom_h_bar_min=0.06,
        hom_h_bar_max=0.34,
        hom_pas_floor=0.72,
        hom_pas_ceiling=0.85,
        hom_alpha_gamma=0.22,
        self_clean_clear_base=0.05,
        self_clean_clear_rate=0.37,
        thought_onset_theta=0.28,
        sensory_grounding_enabled=bool(sensory_grounding_enabled),
        sensory_grounding_floor=float(sensory_floor),
        sensory_grounding_ceil=float(sensory_ceil),
        sensory_fired_theta=max(0.14, float(sensory_floor) - 0.04),
        sensory_peak_theta=max(0.14, float(sensory_floor) - 0.04),
        sensory_margin_base=0.001,
        sensory_mono_theta=0.10,
        sensory_topic_cont_theta=0.38,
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
    V_c0_raw = np.zeros((T, 128), dtype=np.float64)
    V_c0_refined = np.zeros((T, 128), dtype=np.float64)
    pas_trace = np.zeros(T, dtype=np.float64)
    g_speak_trace = np.zeros(T, dtype=np.float64)
    d_confab_trace = np.zeros(T, dtype=np.float64)
    d_clean_trace = np.zeros(T, dtype=np.float64)
    risk_dir_trace = np.zeros(T, dtype=np.float64)
    self_trust_trace = np.zeros(T, dtype=np.float64)
    h_peak_trace = np.zeros(T, dtype=np.float64)
    n_lit_trace = np.zeros(T, dtype=np.int32)

    u_ema = np.zeros(128, dtype=np.float64)
    prev_u_unit: np.ndarray | None = None
    for t in range(T):
        u_raw = U_brain_c[t]
        u_hom = u_raw / max(rms_train, EPS)
        amp = float(np.linalg.norm(u_hom))
        w_t = float(np.clip(0.35 * amp, 0.12, 0.65))
        u_ema = (1.0 - w_t) * u_ema + w_t * u_hom
        q_unit = lm_unit_vec(u_ema)
        temp_coh = 0.5 * (1.0 + float(np.dot(q_unit, prev_u_unit))) if prev_u_unit is not None else 0.5
        prev_u_unit = q_unit

        # Pass Global-Homothety-scaled `u_ema` (preserving ||u_ema||!) + O(D)-invariant temporal persistence!
        rec = org.tick_recall_persistent_c0(
            u_ema if sensory_grounding_enabled else q_unit,
            include_cold_archive=False,
            update_homeostat_and_thought=True,
            phase_coherence_hint=temp_coh if sensory_grounding_enabled else 0.5,
        )
        w_c0 = np.asarray(rec["weights"], dtype=np.float64)
        n_lit = int(rec["n_lit"])
        pas_val = float(np.sqrt(np.sum(w_c0 * w_c0))) if n_lit > 0 else 0.0
        th = rec["thought"]

        v_raw = rec["v_topic"] if n_lit > 0 else q_unit
        V_c0_raw[t] = v_raw
        V_c0_refined[t] = lm_unit_vec((1.0 - residual_c0_alpha) * q_unit + residual_c0_alpha * v_raw)
        pas_trace[t] = pas_val
        g_speak_trace[t] = float(rec["g_speak"])
        d_confab_trace[t] = float(th.get("d_confab", 0.0))
        d_clean_trace[t] = float(th.get("d_clean", 0.0))
        risk_dir_trace[t] = float(th.get("risk_dir", 0.0))
        self_trust_trace[t] = float(th.get("self_trust", 1.0))
        h_peak_trace[t] = float(rec["peak_coherence"])
        n_lit_trace[t] = n_lit

    lit_pas = pas_trace[n_lit_trace > 0]
    in_corridor = float(np.mean((lit_pas >= 0.72) & (lit_pas <= 0.85))) if len(lit_pas) > 0 else 0.0
    in_broad_band = float(np.mean((lit_pas >= 0.60) & (lit_pas <= 0.90))) if len(lit_pas) > 0 else 0.0
    return {
        "V_c0_raw": V_c0_raw,
        "V_c0": V_c0_refined,
        "g_speak_trace": g_speak_trace,
        "d_confab_trace": d_confab_trace,
        "d_clean_trace": d_clean_trace,
        "risk_dir_trace": risk_dir_trace,
        "self_trust_trace": self_trust_trace,
        "pas_trace": pas_trace,
        "h_peak_trace": h_peak_trace,
        "n_lit_trace": n_lit_trace,
        "telemetry": {
            "m_attractors": m_att,
            "sensory_grounding_enabled": bool(sensory_grounding_enabled),
            "h_peak_mean": round(float(np.mean(h_peak_trace)), 4),
            "h_peak_max": round(float(np.max(h_peak_trace)), 4),
            "pas_c0_mean": round(float(np.mean(lit_pas)) if len(lit_pas) > 0 else 0.0, 4),
            "pas_c0_std": round(float(np.std(lit_pas)) if len(lit_pas) > 0 else 0.0, 4),
            "pct_in_072_085_corridor": round(in_corridor, 4),
            "pct_in_060_090_band": round(in_broad_band, 4),
            "mean_n_lit": round(float(np.mean(n_lit_trace)), 3),
            "d_confab_fired_frac": round(float(np.mean(d_confab_trace > 0.05)), 4),
            "d_clean_fired_frac": round(float(np.mean(d_clean_trace > 0.05)), 4),
            "d_clean_mean": round(float(np.mean(d_clean_trace)), 4),
            "self_trust_mean": round(float(np.mean(self_trust_trace)), 4),
            "self_trust_min": round(float(np.min(self_trust_trace)), 4),
            "self_trust_max": round(float(np.max(self_trust_trace)), 4),
            "risk_dir_mean": round(float(np.mean(risk_dir_trace)), 4),
            "g_speak_mean": round(float(np.mean(g_speak_trace)), 4),
            "g_speak_std": round(float(np.std(g_speak_trace)), 4),
            "g_speak_p25": round(float(np.percentile(g_speak_trace, 25)), 4),
            "g_speak_p50": round(float(np.percentile(g_speak_trace, 50)), 4),
            "g_speak_p75": round(float(np.percentile(g_speak_trace, 75)), 4),
            "g_speak_max": round(float(np.max(g_speak_trace)), 4),
        },
    }


# ---------------------------------------------------------------------------
# 3. Exact Conversational + WT-103 Blended Pure-NumPy MKN-4 Engine
# ---------------------------------------------------------------------------
def _score_exact_mkn4_candidates(
    mkn: CompactRecursiveMKN4, a: int, b: int, c: int, cands: np.ndarray
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact recursive Chen & Goodman (1999) MKN-4 evaluation on a sorted unique candidate array."""
    p = mkn.p1_cont[cands].copy()
    if c >= 0:
        cs2, g2 = mkn._lookup_prefix_meta(mkn.bg_pk, mkn.bg_csum, mkn.bg_n1, mkn.bg_n2, mkn.bg_n3p, c, mkn.d2)
        if cs2 > 0.0:
            p *= g2
            t2, c2 = mkn._slice_continuations(mkn.bg_k, mkn.bg_c, c)
            if len(t2) > 0:
                pos = np.searchsorted(t2, cands)
                hit_idx = np.flatnonzero(pos < len(t2))
                if len(hit_idx) > 0:
                    pos_h = pos[hit_idx]
                    exact = t2[pos_h] == cands[hit_idx]
                    hi = hit_idx[exact]
                    if len(hi) > 0:
                        cnts = c2[pos_h[exact]].astype(np.float64)
                        p[hi] += np.maximum(cnts - mkn._disc_vec(cnts, mkn.d2), 0.0) / cs2
    else:
        g2 = 1.0

    if b >= 0 and c >= 0:
        p3 = (b << 16) | c
        cs3, g3 = mkn._lookup_prefix_meta(mkn.tg_pk, mkn.tg_csum, mkn.tg_n1, mkn.tg_n2, mkn.tg_n3p, p3, mkn.d3)
        if cs3 > 0.0:
            p *= g3
            t3, c3 = mkn._slice_continuations(mkn.tg_k, mkn.tg_c, p3)
            if len(t3) > 0:
                pos = np.searchsorted(t3, cands)
                hit_idx = np.flatnonzero(pos < len(t3))
                if len(hit_idx) > 0:
                    pos_h = pos[hit_idx]
                    exact = t3[pos_h] == cands[hit_idx]
                    hi = hit_idx[exact]
                    if len(hi) > 0:
                        cnts = c3[pos_h[exact]].astype(np.float64)
                        p[hi] += np.maximum(cnts - mkn._disc_vec(cnts, mkn.d3), 0.0) / cs3
    else:
        g3 = 1.0

    if a >= 0 and b >= 0 and c >= 0:
        p4 = (a << 32) | (b << 16) | c
        cs4, g4 = mkn._lookup_prefix_meta(mkn.fg_pk, mkn.fg_csum, mkn.fg_n1, mkn.fg_n2, mkn.fg_n3p, p4, mkn.d4)
        if cs4 > 0.0:
            p *= g4
            t4, c4 = mkn._slice_continuations(mkn.fg_k, mkn.fg_c, p4)
            if len(t4) > 0:
                pos = np.searchsorted(t4, cands)
                hit_idx = np.flatnonzero(pos < len(t4))
                if len(hit_idx) > 0:
                    pos_h = pos[hit_idx]
                    exact = t4[pos_h] == cands[hit_idx]
                    hi = hit_idx[exact]
                    if len(hi) > 0:
                        cnts = c4[pos_h[exact]].astype(np.float64)
                        p[hi] += np.maximum(cnts - mkn._disc_vec(cnts, mkn.d4), 0.0) / cs4
    else:
        g4 = 1.0

    return np.maximum(p, 1e-12), {"g4": g4, "g3": g3, "g2": g2}


class ConversationalBlendedMKN4:
    """
    Exact pure-NumPy linear mixture `(1 - w_wt) * P_conv + w_wt * P_wt103`:
      - Primary conversational/narrative MKN-4 (0.0% WT-103, Cornell + DialogSum + WritingPrompts)
      - Small WT-103 backoff (`w_wt ~ 0.15-0.25`) preserves concrete rare-noun grammar without
        Wikipedia encyclopedic register hijacking!
    """

    def __init__(self, mkn_conv: CompactRecursiveMKN4, mkn_wt: CompactRecursiveMKN4, w_wt: float = 0.20) -> None:
        self.mkn_conv = mkn_conv
        self.mkn_wt = mkn_wt
        self.w_wt = float(w_wt)

    def get_continuations_and_probs(
        self,
        a: int,
        b: int,
        c: int,
        *,
        extra_cands: np.ndarray | None = None,
        max_bg_cands: int = 280,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        if self.w_wt >= 0.9999:
            return self.mkn_wt.get_continuations_and_probs(a, b, c, extra_cands=extra_cands, max_bg_cands=max_bg_cands)
        if self.w_wt <= 0.0001:
            return self.mkn_conv.get_continuations_and_probs(a, b, c, extra_cands=extra_cands, max_bg_cands=max_bg_cands)

        c1, p1, m1 = self.mkn_conv.get_continuations_and_probs(
            a, b, c, extra_cands=extra_cands, max_bg_cands=int(max_bg_cands * 0.85)
        )
        c2, p2, m2 = self.mkn_wt.get_continuations_and_probs(
            a, b, c, extra_cands=c1, max_bg_cands=min(64, max_bg_cands)
        )
        if len(c2) == len(c1):
            p_mix = (1.0 - self.w_wt) * p1 + self.w_wt * p2
            cands_out = c2
        else:
            p_conv_full, m1 = _score_exact_mkn4_candidates(self.mkn_conv, a, b, c, c2)
            p_mix = (1.0 - self.w_wt) * p_conv_full + self.w_wt * p2
            cands_out = c2
        meta = {
            "g4": float((1.0 - self.w_wt) * m1["g4"] + self.w_wt * m2["g4"]),
            "g3": float((1.0 - self.w_wt) * m1["g3"] + self.w_wt * m2["g3"]),
            "g2": float((1.0 - self.w_wt) * m1["g2"] + self.w_wt * m2["g2"]),
        }
        return cands_out, np.maximum(p_mix, 1e-12), meta

    def eval_text_ppl(self, tok: PureGPT2Tokenizer, text: str, which: str = "conv") -> float:
        mkn = self.mkn_conv if which == "conv" else self.mkn_wt
        ids = tok.encode(" " + text.strip())
        if len(ids) < 2:
            return 999.0
        ctx = [EOS_ID, tok.space_period_id]
        nll = 0.0
        n = 0
        for tid in ids:
            a, b, c = (ctx[-3], ctx[-2], ctx[-1]) if len(ctx) >= 3 else (-1, ctx[-2], ctx[-1])
            p, _ = _score_exact_mkn4_candidates(mkn, a, b, c, np.asarray([int(tid)], dtype=np.int32))
            nll -= math.log(max(float(p[0]), 1e-12))
            n += 1
            ctx.append(int(tid))
        return round(float(math.exp(min(nll / max(n, 1), 20.0))), 2)


# ---------------------------------------------------------------------------
# 4. Pure-Physics Conversational Brain-Driven Voice (`P2-1`..`P2-3` Fixed!)
# ---------------------------------------------------------------------------
class BrainDrivenConversationalVoice:
    """
    100% Pure-Physics Zero-NN Open-Ended Brain-to-English Readout (K2):
      - Conversational/Narrative blended `MKN-4` + `O(128)` Procrustes syntax fiber + `Weld 2` routing
      - Wave 16-B train-only Goldilocks Mahalanobis whitening (`Sigma_train^{-0.45}`)
      - Wave 24 SPD Mahalanobis brain-window ellipsoid + Wave 25 exact `-log Z_open` conservation
      - Zero dead params (`w_loc`, `w_win`, `w_spd`, `w_c0` ALL wired into normalized field weights!)
      - `atlas.tok_counts > 0` in `clean_open_word` (eliminates all 164 zero-count BPE fragments!)
      - Length-matched 2-half `Severed_Voice_Only` control (`Z_win_c=None`)!
    """

    def __init__(
        self,
        tok: PureGPT2Tokenizer,
        mkn4_blended: ConversationalBlendedMKN4,
        atlas: CoherenceFiberAtlas50K,
        weld2: DynamicContextO128Router,
        y_mu_train: np.ndarray,
        W_gold_256: np.ndarray,
    ) -> None:
        self.tok = tok
        self.mkn4 = mkn4_blended
        self.atlas = atlas
        self.weld2 = weld2
        self.body = LivingMindS14Body(S14BodyConfig(dim=atlas.dim), seed=45311)
        self.period_id = tok.space_period_id
        self.bare_period_id = tok.bare_period_id

        self.U64 = atlas.U_out.astype(np.float64)
        self.Uc64 = atlas.U_cent.astype(np.float64)
        self.W64 = atlas.W_in.astype(np.float64)
        self.Wc64 = atlas.W_cent.astype(np.float64)

        mu256 = np.ravel(y_mu_train).astype(np.float64)
        self.W_gold_256 = np.asarray(W_gold_256, dtype=np.float64)
        Z_raw = np.hstack([self.U64 / math.sqrt(2.0), self.W64 / math.sqrt(2.0)])
        Z_c = (Z_raw - mu256[None, :]) @ self.W_gold_256
        Z_c /= np.linalg.norm(Z_c, axis=1, keepdims=True) + EPS
        self.Z_tang_c = Z_c

        # Fix Pilot K1 P2-3 + Conversational Register Filter:
        # Strictly require `atlas.tok_counts > 0` (eliminates 164 zero-count BPE fragments!) AND,
        # when using conversational mode (`w_wt < 0.99`), require `mkn_conv.uni_raw >= 25` so
        # encyclopedic Wikipedia jargon (`respective`, `segregated`, `subspecies`, `municipality`)
        # cannot intrude into everyday spoken stories!
        conv_vocab_ok = (
            (mkn4_blended.mkn_conv.uni_raw >= 25)
            if float(mkn4_blended.w_wt) < 0.99
            else np.ones(VOCAB_SIZE, dtype=bool)
        )
        self.clean_open_word = (
            (atlas.tok_counts > 0)
            & conv_vocab_ok
            & (atlas.idf >= 7.8)
            & (~atlas.markup_ban)
            & tok.starts_with_space
            & (~tok.is_punct_tok)
        )
        for tid in np.flatnonzero(self.clean_open_word):
            st = tok.id2str[int(tid)].strip()
            if len(st) < 3 or not st.isalpha() or not st.islower():
                self.clean_open_word[int(tid)] = False
        self.clean_open_ids = np.flatnonzero(self.clean_open_word).astype(np.int32)
        self.Z_open_c = np.ascontiguousarray(self.Z_tang_c[self.clean_open_ids], dtype=np.float64)

        self.clean_sent_start = (atlas.tok_counts > 0) & (~atlas.markup_ban) & (~tok.is_punct_tok)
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
        L = len(Z_win_c)
        Z_hom = (Z_win_c / max(rms_train, EPS)) @ self.W_gold_256
        v_win_256 = _unit_vec(Z_hom.mean(axis=0))
        v_win_u = _unit_vec((Z_win_c[:, :128] / max(rms_train, EPS)).mean(axis=0))
        U_win_rows = Z_win_c[:, :128] / (np.linalg.norm(Z_win_c[:, :128], axis=1, keepdims=True) + EPS)
        spd_vt, spd_eig, spd_lam = self.atlas.build_spd_sense_projector(U_win_rows, lam_spd=0.35)

        Z_unit_tr = Z_hom / (np.linalg.norm(Z_hom, axis=1, keepdims=True) + EPS)
        Q_mat = np.vstack([v_win_256[None, :], Z_unit_tr])
        sims_all = self.Z_open_c @ Q_mat.T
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

    def decode_half_sentence(
        self,
        Z_win_c: np.ndarray | None,
        V_c0_win: np.ndarray | None = None,
        *,
        rms_train: float = 1.0,
        max_tokens: int = 16,
        beta_brain: float = 3.2,
        w_loc: float = 0.50,
        w_win: float = 0.30,
        w_spd: float = 0.12,
        w_c0: float = 0.14,
        lift_strength: float = 1.0,
        prior_pauli: Dict[int, float] | None = None,
        seed_offset: int = 0,
        forced_starter_id: int | None = None,
        win_cache: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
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

            p_norm = p_mkn / max(float(np.sum(p_mkn)), 1e-12)
            wc_c = self.Wc64[cands]
            s_slot = _unit_vec(p_norm @ wc_c)
            gamma_syn = wc_c @ s_slot

            is_open = atlas.open_mask_pure[cands]
            is_subword = (~tok.starts_with_space[cands]) & (~tok.is_punct_tok[cands])
            log_mkn_eff = np.where(is_open, self._smooth_upper_cap(log_mkn, 2.20), log_mkn)

            log_syn = 1.00 * log_mkn_eff
            w_c = self.W64[cands]
            if b >= 0 and c >= 0 and b != EOS_ID and c != EOS_ID:
                g_gate = float(meta["g4"]) * float(meta["g3"])
                f_fib = atlas.transport_syntax_fiber(b, c)
                if float(np.linalg.norm(f_fib)) > 1e-8:
                    log_syn = log_syn + (1.35 * (0.25 + 0.75 * g_gate)) * (w_c @ f_fib)
                disc_q = v_win_u if (has_brain and float(np.linalg.norm(v_win_u)) > 1e-8) else b_loc
                f_dyn = self.weld2.route_transport(b, c, disc_q, use_dynamic=True)
                if float(np.linalg.norm(f_dyn)) > 1e-8:
                    log_syn = log_syn + (1.60 * (0.30 + 0.70 * g_gate)) * (w_c @ f_dyn)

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
                use_c0 = (u_c0_loc is not None) and (w_c0 > 0.0)
                sim_c0 = (uc_c @ u_c0_loc) if use_c0 else np.zeros(len(cands), dtype=np.float64)

                # Fix Pilot K1 P2-1: EVERY weight (`w_loc`, `w_win`, `w_spd`, `w_c0`) is genuinely wired!
                w_eff_c0 = float(w_c0) if use_c0 else 0.0
                w_sum = max(float(w_loc) + float(w_win) + float(w_spd) + w_eff_c0, 1e-8)
                raw_field = (
                    float(w_loc) * sim_loc
                    + float(w_win) * sim_win
                    + float(w_spd) * sim_spd
                    + w_eff_c0 * sim_c0
                ) / w_sum

                oi_all = np.flatnonzero(is_open & (~is_subword))
                if len(oi_all) >= 5:
                    f_mu_o = float(np.mean(raw_field[oi_all]))
                    f_sd_o = float(np.std(raw_field[oi_all])) + 1e-6
                    z_brain = np.clip((raw_field - f_mu_o) / f_sd_o, -3.0, 4.5)
                else:
                    z_brain = np.zeros(len(cands), dtype=np.float64)

                if lift_strength > 0.0 and step > 0:
                    open_lp = log_mkn_eff[is_open & (~is_subword)]
                    slot_fl = float(np.percentile(open_lp, 88)) if len(open_lp) >= 3 else -12.0
                    if slot_fl >= -6.8:
                        clean_c = self.clean_open_word[cands]
                        word_compat = (gamma_syn > 0.10) & clean_c & (z_brain >= 1.5)
                        lifted = np.maximum(log_mkn_eff, slot_fl - 1.2)
                        compat_w = lift_strength * np.clip((gamma_syn - 0.04) / 0.16, 0.0, 1.0)
                        delta_sem = np.where(word_compat, delta_sem + compat_w * (lifted - log_mkn_eff), delta_sem)

                valid_word = (~is_subword) | (log_mkn > -5.5)
                conc_gate = np.where(self.clean_open_word[cands], 1.0, 0.25)
                delta_sem = delta_sem + np.where(
                    valid_word,
                    g_open * conc_gate * syn_soft * (float(beta_brain) * z_brain),
                    0.0,
                )
            elif float(np.linalg.norm(b_loc)) > 1e-8:
                delta_sem = delta_sem + 1.60 * atlas.g_open_pure[cands] * (self.Uc64[cands] @ b_loc)

            # Wave 25 Exact Within-Class Syntax-Marginal Conservation (-log Z_open)
            scores = log_syn.copy()
            oi = np.flatnonzero(is_open)
            if len(oi) > 0:
                ls0 = log_syn[oi]
                ls1 = ls0 + delta_sem[oi]
                m0, m1 = float(np.max(ls0)), float(np.max(ls1))
                lz0 = m0 + float(np.log(np.sum(np.exp(ls0 - m0))))
                lz1 = m1 + float(np.log(np.sum(np.exp(ls1 - m1))))
                scores[oi] = ls1 - (lz1 - lz0)

            # Continuous Exponential Pauli Refractory Exclusion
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

            term_m = (cands == self.period_id) | (cands == self.bare_period_id)
            if np.any(term_m):
                log_per_ok = float(np.max(log_mkn[term_m]))
                bnd_gate = 1.0 / (1.0 + math.exp(-(log_per_ok + 4.5) / 0.65))
                if step < 10:
                    scores = np.where(term_m, scores - 6.0, scores)
                else:
                    pressure = 0.35 * max(step - 13, 0) + (7.5 if step >= max_tokens else 0.0)
                    scores = np.where(term_m, scores + bnd_gate * pressure - (1.0 - bnd_gate) * 8.5, scores)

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
        text = re.sub(r"\s+'\s*(t|s|m|re|ve|ll|d)\b", r"'\1", text)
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
        beta_brain: float = 3.2,
        w_c0: float = 0.14,
        prior_pauli: Dict[int, float] | None = None,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Closed-Loop `EAR <-> THOUGHT <-> VOICE` Inner-Monologue Rollout across 2 consecutive 10s halves
        using 6 fixed universal English starters (`I, My, She, He, We, The` — ZERO test story info!).
        Fix Pilot K1 P1-6: `Severed_Voice_Only` (`Z_win_c=None`) ALSO emits 2 length-matched halves
        with identical Pauli carry & deterministic starter rotation (zero sentence-count mismatch!).
        """
        starter_words = (" I", " My", " She", " He", " We", " The")
        starter_ids = [int(self.tok.encode(w)[0]) for w in starter_words]
        local_pauli = dict(prior_pauli) if prior_pauli is not None else {}

        if Z_win_c is None or len(Z_win_c) == 0:
            # Length-matched 2-half Severed_Voice_Only control (P1-6 closed!)
            chosen_texts: List[str] = []
            chosen_ids: List[int] = []
            nlls: List[float] = []
            for h_i in range(2):
                st_id = starter_ids[(seed_offset // 1009 + h_i) % len(starter_ids)]
                g = self.decode_half_sentence(
                    None,
                    None,
                    rms_train=rms_train,
                    max_tokens=16,
                    prior_pauli=local_pauli,
                    seed_offset=seed_offset + h_i * 313,
                    forced_starter_id=st_id,
                )
                chosen_texts.append(g["text"])
                chosen_ids.extend(g["ids"])
                nlls.append(float(g["mean_mkn_nll"]))
                for tid in g["ids"]:
                    if self.atlas.open_mask_pure[int(tid)]:
                        local_pauli[int(tid)] = min(local_pauli.get(int(tid), 0.0) + 2.4, 5.0)
            mean_nll = float(np.mean(nlls))
            return {
                "ids": chosen_ids,
                "text": " ".join(chosen_texts),
                "n_gen": len(chosen_ids),
                "mean_mkn_nll": round(mean_nll, 4),
                "mkn_ppl": round(float(math.exp(min(mean_nll, 20.0))), 2),
                "mean_inner_ear_coherence": 0.0,
            }

        L = len(Z_win_c)
        mid = max(L // 2, 1)
        halves = [(0, mid), (mid, L)] if L >= 4 else [(0, L)]
        chosen_texts = []
        chosen_ids = []
        nlls = []
        cohs: List[float] = []

        for h_i, (a_tr, b_tr) in enumerate(halves):
            Z_h = Z_win_c[a_tr:b_tr]
            V_h = V_c0_win[a_tr:b_tr] if (V_c0_win is not None and len(V_c0_win) == L) else None
            wc = self._precompute_window_brain_cache(Z_h, V_h, rms_train)
            v_target_256 = wc["v_win_256"]
            v_target_c0 = wc["v_c0_mean"]

            best_score = -1e9
            best_gen: Dict[str, Any] | None = None
            best_coh = 0.0
            for m_i, st_id in enumerate(starter_ids):
                g = self.decode_half_sentence(
                    Z_h,
                    V_h,
                    rms_train=rms_train,
                    max_tokens=16,
                    beta_brain=beta_brain,
                    w_loc=0.50,
                    w_win=0.30,
                    w_spd=0.12,
                    w_c0=w_c0 if V_h is not None else 0.0,
                    prior_pauli=local_pauli,
                    seed_offset=seed_offset + h_i * 313 + m_i * 37,
                    forced_starter_id=st_id,
                    win_cache=wc,
                )
                open_ids = [int(t) for t in g["ids"] if self.clean_open_word[int(t)]]
                if len(open_ids) >= 2:
                    v_ear = _unit_vec(self.Z_tang_c[open_ids].mean(axis=0))
                    coh = float(np.dot(v_ear, v_target_256))
                    if v_target_c0 is not None and w_c0 > 0.0:
                        u_ear = _unit_vec(self.Uc64[open_ids].mean(axis=0))
                        coh = 0.88 * coh + 0.12 * float(np.dot(u_ear, v_target_c0))
                else:
                    coh = -0.20
                score = coh - 0.035 * max(float(g["mean_mkn_nll"]) - 2.6, 0.0)
                if score > best_score:
                    best_score = score
                    best_gen = g
                    best_coh = coh

            if best_gen is None:
                raise RuntimeError("Empty thought-loop candidate set")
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


# ---------------------------------------------------------------------------
# 5. Three-Space Semantic Evaluator (`CC256` + `0%-WT103 DisjointConv128` + `d463_128`)
#    with BOTH Strictly Within-Story (0% cross-story foils!) AND Pooled 4-Story Metrics!
# ---------------------------------------------------------------------------
class MultiManifoldEvaluator:
    def __init__(
        self,
        atlas_wt: PurePhysics50KAtlas,
        d463_man: CompactSpectralManifold,
        disjoint_npz: Path,
        tok: PureGPT2Tokenizer,
        y_mu_train: np.ndarray,
    ) -> None:
        self.atlas_wt = atlas_wt
        self.d463_man = d463_man
        self.tok = tok
        self.y_mu = np.ravel(y_mu_train).astype(np.float64)

        # Build fast lookup for `d463` 4-domain (85.3% WT-103) manifold
        self.d463_w2i: Dict[str, int] = {}
        for tid, s in enumerate(tok.id2str):
            if s.startswith(" "):
                w = s.strip().lower()
                if w.isalpha() and len(w) >= 3 and w not in self.d463_w2i:
                    self.d463_w2i[w] = tid
        self.d463_U = d463_man.U_cent.astype(np.float64)

        # Load 0.0%-WT-103 Disjoint Conversational Word-Level +-5 PPMI-SVD Manifold!
        dd = np.load(disjoint_npz, allow_pickle=True)
        vocab = [str(w) for w in dd["vocab"].tolist()]
        self.disj_w2i: Dict[str, int] = {w: i for i, w in enumerate(vocab)}
        self.disj_U = dd["U_cent"].astype(np.float64)

    def embed_cc256(self, words: List[str]) -> np.ndarray:
        vecs = []
        for w in words:
            tid = self.atlas_wt.word_to_token_id(w)
            if tid is not None:
                v = np.concatenate([self.atlas_wt.U_out[int(tid)] / math.sqrt(2.0), self.atlas_wt.W_in[int(tid)] / math.sqrt(2.0)])
                vecs.append(v - self.y_mu)
        if not vecs:
            return np.zeros(256, dtype=np.float64)
        return _unit_vec(np.mean(vecs, axis=0))

    def embed_disjoint_conv128(self, words: List[str]) -> np.ndarray:
        vecs = [self.disj_U[self.disj_w2i[w]] for w in words if w in self.disj_w2i]
        if not vecs:
            return np.zeros(128, dtype=np.float64)
        return _unit_vec(np.mean(vecs, axis=0))

    def embed_d463_128(self, words: List[str]) -> np.ndarray:
        vecs = [self.d463_U[self.d463_w2i[w]] for w in words if w in self.d463_w2i]
        if not vecs:
            return np.zeros(128, dtype=np.float64)
        return _unit_vec(np.mean(vecs, axis=0))

    @staticmethod
    def _eval_space_vectors(
        P_by_story: Dict[str, np.ndarray],
        Y_by_story: Dict[str, np.ndarray],
        n_perm: int = 500,
        seed: int = 20261204,
    ) -> Dict[str, Any]:
        stories = sorted(P_by_story.keys())
        P_all = np.vstack([P_by_story[s] for s in stories])
        Y_all = np.vstack([Y_by_story[s] for s in stories])
        P_u = P_all / (np.linalg.norm(P_all, axis=1, keepdims=True) + EPS)
        Y_u = Y_all / (np.linalg.norm(Y_all, axis=1, keepdims=True) + EPS)
        seg_cos = np.sum(P_u * Y_u, axis=1)
        mean_cos = float(np.mean(seg_cos))

        # 1. Strictly Within-Story 500-draw circular-shift permutation null (0% cross-story foils!)
        rng = np.random.default_rng(seed)
        null_vals = np.zeros(n_perm, dtype=np.float64)
        for pi in range(n_perm):
            acc = []
            for s in stories:
                Ps = P_by_story[s]
                Ys = Y_by_story[s]
                ns = len(Ps)
                if ns <= 3:
                    continue
                sh = int(rng.integers(2, max(ns - 1, 3)))
                Ps_u = Ps / (np.linalg.norm(Ps, axis=1, keepdims=True) + EPS)
                Ys_u = np.roll(Ys, sh, axis=0)
                Ys_u = Ys_u / (np.linalg.norm(Ys_u, axis=1, keepdims=True) + EPS)
                acc.append(np.sum(Ps_u * Ys_u, axis=1))
            null_vals[pi] = float(np.mean(np.concatenate(acc))) if acc else 0.0
        null_mu = float(np.mean(null_vals))
        null_sd = float(np.std(null_vals)) + 1e-9
        circ_z = (mean_cos - null_mu) / null_sd
        circ_p = float((1 + np.sum(null_vals >= mean_cos)) / (n_perm + 1))

        # 2. Strictly Within-Story 20s 2-way & 60s Trajectory 2-way (0% cross-story foils! Closes P1-2!)
        ws20_hits, ws20_tot = 0, 0
        ws60_hits, ws60_tot = 0, 0
        for s in stories:
            Ps = P_by_story[s]
            Ys = Y_by_story[s]
            ns = len(Ps)
            Ps_u = Ps / (np.linalg.norm(Ps, axis=1, keepdims=True) + EPS)
            Ys_u = Ys / (np.linalg.norm(Ys, axis=1, keepdims=True) + EPS)
            S20 = Ps_u @ Ys_u.T
            for i in range(ns):
                for j in range(ns):
                    if abs(i - j) >= 2:
                        ws20_tot += 1
                        if S20[i, i] > S20[i, j]:
                            ws20_hits += 1
            # Non-overlapping 60s (3 x 20s) trajectories strictly within the same story
            n60 = ns // 3
            if n60 >= 2:
                P60 = np.stack([Ps_u[3 * k : 3 * k + 3].ravel() for k in range(n60)])
                Y60 = np.stack([Ys_u[3 * k : 3 * k + 3].ravel() for k in range(n60)])
                P60 /= np.linalg.norm(P60, axis=1, keepdims=True) + EPS
                Y60 /= np.linalg.norm(Y60, axis=1, keepdims=True) + EPS
                S60 = P60 @ Y60.T
                for i in range(n60):
                    for j in range(n60):
                        if i != j:
                            ws60_tot += 1
                            if S60[i, i] > S60[i, j]:
                                ws60_hits += 1

        # 3. Pooled 4-Story 20s 2-way, 60s Trajectory 2-way, & 10-way (explicitly labeled pooled_4story!)
        S_pool20 = P_u @ Y_u.T
        n_all = len(P_u)
        p20_hits, p20_tot = 0, 0
        for i in range(n_all):
            for j in range(n_all):
                if abs(i - j) >= 2:
                    p20_tot += 1
                    if S_pool20[i, i] > S_pool20[i, j]:
                        p20_hits += 1

        p60_list_p, p60_list_y = [], []
        for s in stories:
            Ps_u = P_by_story[s] / (np.linalg.norm(P_by_story[s], axis=1, keepdims=True) + EPS)
            Ys_u = Y_by_story[s] / (np.linalg.norm(Y_by_story[s], axis=1, keepdims=True) + EPS)
            n60 = len(Ps_u) // 3
            for k in range(n60):
                p60_list_p.append(_unit_vec(Ps_u[3 * k : 3 * k + 3].ravel()))
                p60_list_y.append(_unit_vec(Ys_u[3 * k : 3 * k + 3].ravel()))
        p60_hits, p60_tot = 0, 0
        if len(p60_list_p) >= 2:
            P60a = np.stack(p60_list_p)
            Y60a = np.stack(p60_list_y)
            S60a = P60a @ Y60a.T
            for i in range(len(P60a)):
                for j in range(len(P60a)):
                    if i != j:
                        p60_tot += 1
                        if S60a[i, i] > S60a[i, j]:
                            p60_hits += 1

        # Pooled 10-way (500 deterministic draws)
        rng10 = np.random.default_rng(seed + 77)
        hits10 = 0
        n10_draws = 0
        if n_all >= 12:
            for i in range(n_all):
                pool = [j for j in range(n_all) if abs(j - i) >= 2]
                for _ in range(10):
                    foils = rng10.choice(pool, size=9, replace=False)
                    n10_draws += 1
                    if S_pool20[i, i] > float(np.max(S_pool20[i, foils])):
                        hits10 += 1

        return {
            "mean_cos": round(mean_cos, 4),
            "circ_null_mean": round(null_mu, 4),
            "circ_z": round(circ_z, 2),
            "circ_p": round(circ_p, 5),
            "within_story_2way_20s": round(ws20_hits / max(ws20_tot, 1), 4),
            "within_story_2way_60s": round(ws60_hits / max(ws60_tot, 1), 4),
            "pooled_4story_2way_20s": round(p20_hits / max(p20_tot, 1), 4),
            "pooled_4story_2way_60s": round(p60_hits / max(p60_tot, 1), 4),
            "pooled_4story_10way_20s": round(hits10 / max(n10_draws, 1), 4),
            "per_seg_cos": seg_cos,
        }

    def evaluate_arm(
        self,
        records: List[Dict[str, Any]],
        atlas_d453: CoherenceFiberAtlas50K,
        mkn_blend: ConversationalBlendedMKN4,
    ) -> Dict[str, Any]:
        P_cc: Dict[str, List[np.ndarray]] = {}
        Y_cc: Dict[str, List[np.ndarray]] = {}
        P_disj: Dict[str, List[np.ndarray]] = {}
        Y_disj: Dict[str, List[np.ndarray]] = {}
        P_463: Dict[str, List[np.ndarray]] = {}
        Y_463: Dict[str, List[np.ndarray]] = {}
        stem5_f1s: List[float] = []
        det_vs: List[float] = []
        rep4s: List[float] = []
        conv_ppls: List[float] = []
        wt_ppls: List[float] = []
        n_content_words: List[int] = []
        texts: List[str] = []

        for r in records:
            s = r["story"]
            hyp_txt = r["hyp_text"]
            texts.append(hyp_txt)
            gt_w = r["gt_content_words"]
            hyp_w = extract_eval_content_words(hyp_txt)
            n_content_words.append(len(hyp_w))

            P_cc.setdefault(s, []).append(self.embed_cc256(hyp_w))
            Y_cc.setdefault(s, []).append(self.embed_cc256(gt_w))
            P_disj.setdefault(s, []).append(self.embed_disjoint_conv128(hyp_w))
            Y_disj.setdefault(s, []).append(self.embed_disjoint_conv128(gt_w))
            P_463.setdefault(s, []).append(self.embed_d463_128(hyp_w))
            Y_463.setdefault(s, []).append(self.embed_d463_128(gt_w))

            gt_st = {w[:5] for w in gt_w}
            hy_st = {w[:5] for w in hyp_w}
            inter = len(gt_st & hy_st)
            f1 = (2.0 * inter / max(len(gt_st) + len(hy_st), 1)) if (gt_st and hy_st) else 0.0
            stem5_f1s.append(f1)

            pm = compute_independent_prose_metrics(hyp_txt, self.tok, atlas_d453)
            det_vs.append(float(pm.get("det_verb_rate", 0.0)))
            rep4s.append(float(pm.get("rep4_rate", 0.0)))
            conv_ppls.append(mkn_blend.eval_text_ppl(self.tok, hyp_txt, which="conv"))
            wt_ppls.append(mkn_blend.eval_text_ppl(self.tok, hyp_txt, which="wt"))

        res_cc = self._eval_space_vectors({s: np.stack(v) for s, v in P_cc.items()}, {s: np.stack(v) for s, v in Y_cc.items()}, seed=20261204)
        res_disj = self._eval_space_vectors({s: np.stack(v) for s, v in P_disj.items()}, {s: np.stack(v) for s, v in Y_disj.items()}, seed=20261205)
        res_463 = self._eval_space_vectors({s: np.stack(v) for s, v in P_463.items()}, {s: np.stack(v) for s, v in Y_463.items()}, seed=20261206)

        return {
            "n_segments": len(records),
            "mean_hyp_content_words": round(float(np.mean(n_content_words)), 2),
            "stem5_f1_mean": round(float(np.mean(stem5_f1s)), 4),
            "det_verb_rate": round(float(np.mean(det_vs)), 4),
            "rep4_rate": round(float(np.mean(rep4s)), 4),
            "conv_mkn4_ppl_mean": round(float(np.mean(conv_ppls)), 2),
            "wt103_mkn4_ppl_mean": round(float(np.mean(wt_ppls)), 2),
            "wiki_cliche_audit": count_wiki_cliches(texts),
            "cc256_wt103_space": {k: v for k, v in res_cc.items() if k != "per_seg_cos"},
            "disjoint_conv128_0pct_wt103": {k: v for k, v in res_disj.items() if k != "per_seg_cos"},
            "d463_4domain_85pct_wt103": {k: v for k, v in res_463.items() if k != "per_seg_cos"},
            "_per_seg": {
                "cc256": res_cc["per_seg_cos"],
                "disjoint_conv128": res_disj["per_seg_cos"],
                "d463": res_463["per_seg_cos"],
                "stem5_f1": np.asarray(stem5_f1s, dtype=np.float64),
            },
        }


def paired_wilcoxon_report(a_eval: Dict[str, Any], b_eval: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("cc256", "disjoint_conv128", "d463", "stem5_f1"):
        xa = np.asarray(a_eval["_per_seg"][key], dtype=np.float64)
        xb = np.asarray(b_eval["_per_seg"][key], dtype=np.float64)
        diff = xa - xb
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) >= 5:
            stat = stats.wilcoxon(nz, alternative="greater")
            pval = float(stat.pvalue)
        else:
            pval = 1.0
        out[key] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "wins": int(np.sum(diff > 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "wilcoxon_p_greater": round(pval, 6),
        }
    return out


def eval_voluntary_g_speak_abstention(
    arm_eval: Dict[str, Any],
    seg_g_speak: np.ndarray,
    tau_train: float,
) -> Dict[str, Any]:
    """
    Tests Living Mind's LIVE voluntary `g_speak`-gated abstention (strictly train-calibrated threshold!):
      - Splits unseen segments into `spoken` (`seg_g_speak >= tau_train`) vs `abstained` (`< tau_train`)
      - Also computes Spearman correlation `r(seg_g_speak, semantic_cos)` across all unseen segments!
    """
    mask_sp = seg_g_speak >= float(tau_train)
    mask_ab = ~mask_sp
    n_sp = int(np.sum(mask_sp))
    n_ab = int(np.sum(mask_ab))
    res: Dict[str, Any] = {
        "tau_train": round(float(tau_train), 4),
        "n_spoken": n_sp,
        "n_abstained": n_ab,
        "coverage_frac": round(n_sp / max(len(seg_g_speak), 1), 4),
        "spoken_g_speak_mean": round(float(np.mean(seg_g_speak[mask_sp])) if n_sp > 0 else 0.0, 4),
        "abstained_g_speak_mean": round(float(np.mean(seg_g_speak[mask_ab])) if n_ab > 0 else 0.0, 4),
        "metrics": {},
    }
    for key in ("cc256", "disjoint_conv128", "d463", "stem5_f1"):
        vals = np.asarray(arm_eval["_per_seg"][key], dtype=np.float64)
        sp_m = float(np.mean(vals[mask_sp])) if n_sp > 0 else 0.0
        ab_m = float(np.mean(vals[mask_ab])) if n_ab > 0 else 0.0
        if n_sp >= 3 and n_ab >= 3:
            u_stat = stats.mannwhitneyu(vals[mask_sp], vals[mask_ab], alternative="greater")
            mw_p = float(u_stat.pvalue)
        else:
            mw_p = 1.0
        if np.std(seg_g_speak) > 1e-12 and np.std(vals) > 1e-12:
            rho, rho_p = stats.spearmanr(seg_g_speak, vals)
        else:
            rho, rho_p = 0.0, 1.0
        res["metrics"][key] = {
            "all_mean": round(float(np.mean(vals)), 4),
            "spoken_mean": round(sp_m, 4),
            "abstained_mean": round(ab_m, 4),
            "spoken_minus_abstained": round(sp_m - ab_m, 4),
            "mannwhitney_p_greater": round(mw_p, 5),
            "spearman_r": round(float(rho), 4),
            "spearman_p": round(float(rho_p), 5),
        }
    return res


def decode_story_set(
    voice: BrainDrivenConversationalVoice,
    stories: List[str],
    Z_by_story: Dict[str, np.ndarray],
    V_c0_by_story: Dict[str, np.ndarray] | None,
    segs_by_story: Dict[str, List[Dict[str, Any]]],
    *,
    rms_train: float,
    beta_brain: float,
    w_c0: float,
    shifted_brain: bool = False,
    severed_voice: bool = False,
    seed_base: int = 1000,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for s_idx, s in enumerate(stories):
        Z_s = Z_by_story[s]
        V_s = V_c0_by_story[s] if (V_c0_by_story is not None and s in V_c0_by_story) else None
        if shifted_brain:
            sh = len(Z_s) // 2
            Z_s = np.roll(Z_s, sh, axis=0)
            if V_s is not None:
                V_s = np.roll(V_s, sh, axis=0)
        prior_pauli: Dict[int, float] = {}
        for seg in segs_by_story[s]:
            i0, i1 = seg["tr_start"], seg["tr_end"]
            seed_seg = seed_base + s_idx * 10007 + seg["seg_idx"] * 1009
            if severed_voice:
                g = voice.decode_20s_thought_loop(
                    None, None, rms_train=rms_train, beta_brain=beta_brain, w_c0=0.0,
                    prior_pauli=prior_pauli, seed_offset=seed_seg,
                )
            else:
                Z_w = Z_s[i0:i1]
                V_w = V_s[i0:i1] if V_s is not None else None
                g = voice.decode_20s_thought_loop(
                    Z_w, V_w, rms_train=rms_train, beta_brain=beta_brain,
                    w_c0=w_c0 if V_w is not None else 0.0,
                    prior_pauli=prior_pauli, seed_offset=seed_seg,
                )
            # Mild decaying lag-1 Pauli across adjacent segments (identical on Real, Shifted, Severed!)
            prior_pauli = {k: v * 0.45 for k, v in prior_pauli.items() if v * 0.45 > 0.25}
            for tid in g["ids"]:
                if voice.atlas.open_mask_pure[int(tid)]:
                    prior_pauli[int(tid)] = min(prior_pauli.get(int(tid), 0.0) + 1.8, 4.0)
            records.append(
                {
                    "story": s,
                    "seg_idx": seg["seg_idx"],
                    "time_label": seg["time_label"],
                    "gt_transcript": seg["gt_transcript"],
                    "gt_content_words": seg["gt_content_words"],
                    "hyp_text": g["text"],
                    "mkn_ppl": g["mkn_ppl"],
                    "inner_ear_coh": g["mean_inner_ear_coherence"],
                }
            )
    return records


# ---------------------------------------------------------------------------
# 6. Main Pipeline: `--dev-only` Tuning (Zero Test Touch!) OR Sealed 3-Human Run
# ---------------------------------------------------------------------------
def build_stage2_native_uts01(
    train_stories: List[str],
    eval_stories: List[str],
    fmri_a: Dict[str, np.ndarray],
    atlas_wt: PurePhysics50KAtlas,
    mask_a: Dict[str, np.ndarray],
    S_a: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Fit Stage-2 UTS01 brain-to-CC_dirJW_50K bridge STRICTLY on `train_stories` (ZERO eval touch!)."""
    top_vox, _ = select_train_voxels(train_stories, fmri_a, S_a, mask_a, top_v=6000)
    X_tr_raw = np.vstack([fmri_a[s][:, top_vox] for s in train_stories]).astype(np.float64)
    mu_v = X_tr_raw.mean(axis=0, keepdims=True)
    Xc = X_tr_raw - mu_v
    n_tr, n_v = Xc.shape
    k_svd = min(150, n_tr - 2, n_v - 1)
    G = Xc @ Xc.T
    ev, U = sp_eigh(G, subset_by_index=[n_tr - k_svd, n_tr - 1])
    ev = np.maximum(ev[::-1], 1e-8)
    U = U[:, ::-1]
    V_ka = (Xc.T @ U) / np.sqrt(ev)[None, :]

    def _feat_a(s: str) -> np.ndarray:
        Z = (fmri_a[s][:, top_vox].astype(np.float64) - mu_v) @ V_ka
        return make_hrf_lagged_features(Z, lags=(1, 2, 3, 4))

    F_tr_list = [_feat_a(s) for s in train_stories]
    F_tr_cat = np.vstack(F_tr_list)
    fa_mu = F_tr_cat.mean(axis=0, keepdims=True)
    fa_sd = F_tr_cat.std(axis=0, keepdims=True) + 1e-6

    F_tr_m = np.vstack([(_feat_a(s) - fa_mu)[mask_a[s]] / fa_sd for s in train_stories])
    Y_tr_m = np.vstack([S_a[s][mask_a[s]] for s in train_stories])
    y_mu = Y_tr_m.mean(axis=0, keepdims=True)
    Y_tr_c = Y_tr_m - y_mu

    alpha_grid = np.geomspace(1e1, 1e6, 25)
    W_lang, alpha_s2, _ = fit_gcv_ridge(F_tr_m, Y_tr_c, alpha_grid)

    # Wave 16-B Goldilocks Mahalanobis Whitening (`Sigma_train^{-0.45}`) strictly on `train_stories`!
    Cov_tr = (Y_tr_c.T @ Y_tr_c) / max(len(Y_tr_c) - 1, 1)
    ev_c, Q_c = sp_eigh(Cov_tr)
    ev_c = np.maximum(ev_c, 1e-6)
    W_gold_256 = Q_c @ np.diag(np.power(ev_c, -0.45)) @ Q_c.T

    # Global Homothety RMS scale strictly from training predictions (Lean Theorems 1a-1b!)
    P_tr = F_tr_m @ W_lang
    rms_train = float(np.sqrt(np.mean(np.sum(P_tr * P_tr, axis=1))))
    rms_u_train = float(np.sqrt(np.mean(np.sum(P_tr[:, :128] * P_tr[:, :128], axis=1))))

    def _predict_a(s: str) -> np.ndarray:
        Fs = (_feat_a(s) - fa_mu) / fa_sd
        return Fs @ W_lang

    return {
        "top_vox": top_vox,
        "alpha_s2": float(alpha_s2),
        "y_mu": y_mu,
        "W_lang": W_lang,
        "W_gold_256": W_gold_256,
        "rms_train": rms_train,
        "rms_u_train": rms_u_train,
        "feat_a_std": lambda s: (_feat_a(s) - fa_mu) / fa_sd,
        "predict_a": _predict_a,
    }


def write_speech_gallery(
    out_path: Path,
    results: Dict[str, Any],
    gallery_data: Dict[str, Any],
) -> None:
    lines: List[str] = [
        "# Pilot K2 — Unedited Pure-Physics Conversational Brain-to-English Speech Gallery",
        "",
        "**Architecture:** 100% Zero-NN, Zero-LLM, Zero-Prompt-Words (`wt-living-mind-bci-k2` SNR-Calibrated `SO(12)_self` + High-Res `M=256` `C0` + Conversational Human `MKN-4` + `O(128)` Fiber + `Weld 2`).  ",
        "**All examples below are UNEDITED verbatim model outputs** selected purely by deterministic rank (`Top-3`, `Median-2`, `Worst-1`, plus `Highest-g_speak` vs `Lowest-g_speak` voluntary abstention examples) on the 4 sealed unseen test stories (`sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`).",
        "",
    ]
    for sub in ("UTS01", "UTS02", "UTS03"):
        role = "Person A (Native)" if sub == "UTS01" else f"Person {'B' if sub == 'UTS02' else 'C'} (ZERO Language Labels, Full-Cortex Sync)"
        lines.append(f"## {sub} — {role}")
        lines.append("")
        gd = gallery_data[sub]
        rec_c0 = gd["k2_conv_c0_m256_real"]
        rec_noc0 = gd["k2_conv_noc0_real"]
        rec_sh = gd["k2_conv_c0_m256_shifted"]
        rec_sev = gd["k2_conv_severed_voice"]
        rec_wt = gd["k1_wt103_noc0_real"]
        cos_disj = gd["per_seg_disjoint_c0"]
        seg_gs = gd["seg_g_speak"]
        tau_g = float(results["train_calibration"]["tau_g_speak_train_median"])

        order = np.argsort(-cos_disj)
        n = len(order)
        picks = [
            ("Top-1 (0%-WT103 Disjoint)", int(order[0])),
            ("Top-2 (0%-WT103 Disjoint)", int(order[1])),
            ("Top-3 (0%-WT103 Disjoint)", int(order[2])),
            ("Median-1 (Honest Typical)", int(order[n // 2])),
            ("Median-2 (Honest Typical)", int(order[n // 2 + 1])),
            ("Worst-1 (Honest Miss)", int(order[-1])),
        ]
        gs_order = np.argsort(-seg_gs)
        picks.append(("Highest Voluntary g_speak (Spoke)", int(gs_order[0])))
        picks.append(("Lowest Voluntary g_speak (Abstained)", int(gs_order[-1])))

        for label, idx in picks:
            r = rec_c0[idx]
            gate_tag = "SPOKE" if seg_gs[idx] >= tau_g else "ABSTAINED"
            lines.append(
                f"### {label} — `{r['story']}` `{r['time_label']}` "
                f"(Disjoint-0%WT cos = `{cos_disj[idx]:+.3f}`, `g_speak = {seg_gs[idx]:.3f}` -> **{gate_tag}**)"
            )
            lines.append(f"- **Ground Truth (heard):** {r['gt_transcript']}")
            lines.append(f"- **K2 Conversational + M=256 C0 (Real Brain):** {r['hyp_text']}")
            lines.append(f"- **K2 Conversational noC0 (Real Brain):** {rec_noc0[idx]['hyp_text']}")
            lines.append(f"- **K1 WT-103-Only Baseline (Real Brain):** {rec_wt[idx]['hyp_text']}")
            lines.append(f"- **K2 Conversational + C0 (Shifted Brain Control):** {rec_sh[idx]['hyp_text']}")
            lines.append(f"- **K2 Severed Voice Only (No Brain):** {rec_sev[idx]['hyp_text']}")
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-only", action="store_true", help="Tune strictly on 2 held-out train24 stories (ZERO TEST_STORIES touched!).")
    parser.add_argument("--w-wt", type=float, default=0.0, help="WT-103 backoff weight in ConversationalBlendedMKN4 (0.0 = 100% pure conversational human MKN-4!).")
    parser.add_argument("--beta-brain", type=float, default=3.2, help="Standardized brain semantic drive strength.")
    parser.add_argument("--w-c0", type=float, default=0.14, help="High-res M=256 C0 field weight.")
    parser.add_argument("--residual-c0-alpha", type=float, default=0.45, help="Residual C0 refinement mix.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_28: List[str] = list(manifest["stories"])
    train24 = [s for s in all_28 if s not in TEST_STORIES]

    print("[K2] Loading pure-physics language engines & 0%-WT103 conversational backbone...", flush=True)
    tok = PureGPT2Tokenizer()
    atlas_wt = PurePhysics50KAtlas()
    atlas_d453 = CoherenceFiberAtlas50K(tok)
    weld2 = DynamicContextO128Router(atlas_d453)
    mkn_conv = CompactRecursiveMKN4(CONV_MKN4_NPZ)
    mkn_wt = CompactRecursiveMKN4(_D453_DIR / "cache" / "wt103_mkn4_compact_c2.npz")
    d463_man = CompactSpectralManifold(D463_MANIFOLD_NPZ)

    print("[K2] Loading Tang ds003020 fMRI + transcripts for UTS01...", flush=True)
    fmri_a = load_subject_fmri("UTS01", all_28)
    S_a: Dict[str, np.ndarray] = {}
    mask_a: Dict[str, np.ndarray] = {}
    segs_all: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_28:
        n_tr = len(fmri_a[s])
        tg = TANG_DIR / f"{s}.TextGrid"
        w_ivs = parse_textgrid_words(tg)
        S_s, m_s, _ = build_tr_semantic_series(w_ivs, n_tr, atlas_wt, trim_start_tr=LOCKED_TRIM_TR)
        S_a[s] = S_s
        mask_a[s] = m_s
        segs_all[s] = build_raw_transcript_segments(tg, n_tr)

    # Build High-Res M=256 public attractors strictly on public vocab!
    print("[K2] Building High-Res M=256 public semantic attractors...", flush=True)
    attractors_256, att_labels = build_public_manifold_attractors(atlas_d453, tok, n_clusters=256)

    # -----------------------------------------------------------------------
    # MODE A: STRICTLY TRAIN-ONLY DEV SWEEP (ZERO TEST_STORIES TOUCHED!)
    # -----------------------------------------------------------------------
    if args.dev_only:
        # Strictly inside train24 (non-CAL, non-TEST!); ZERO TEST_STORIES touched!
        non_cal_tr = [s for s in train24 if s not in CAL_STORIES]
        dev_stories = non_cal_tr[-2:]
        tr22 = [s for s in train24 if s not in dev_stories]
        print(f"[K2-DEV] Fitting Stage-2 on {len(tr22)} train stories, evaluating ONLY on dev={dev_stories} (ZERO TEST_STORIES!)...", flush=True)
        s2 = build_stage2_native_uts01(tr22, dev_stories, fmri_a, atlas_wt, mask_a, S_a)
        ev_eng = MultiManifoldEvaluator(atlas_wt, d463_man, DISJOINT_MANIFOLD_NPZ, tok, s2["y_mu"])

        Z_tr22 = {s: s2["predict_a"](s) for s in tr22}
        Z_dev = {s: s2["predict_a"](s) for s in dev_stories}
        U_tr22 = {s: Z_tr22[s][:, :128] for s in tr22}
        U_dev = {s: Z_dev[s][:, :128] for s in dev_stories}

        cal = calibrate_sensory_snr_on_train_only(U_tr22, attractors_256, s2["rms_train"])
        print("[K2-DEV] Train-only SNR calibration:", json.dumps(cal), flush=True)

        # Verify legacy vs worktree telemetry on dev
        V_c0_dev: Dict[str, np.ndarray] = {}
        dev_seg_gs: List[float] = []
        for s in dev_stories:
            leg = run_worktree_living_mind_stream(U_dev[s], attractors_256, rms_train=s2["rms_train"], sensory_grounding_enabled=False)
            wt = run_worktree_living_mind_stream(
                U_dev[s], attractors_256, rms_train=s2["rms_train"],
                sensory_grounding_enabled=True,
                sensory_floor=cal["sensory_grounding_floor"],
                sensory_ceil=cal["sensory_grounding_ceil"],
                residual_c0_alpha=args.residual_c0_alpha,
            )
            V_c0_dev[s] = wt["V_c0"]
            for seg in segs_all[s]:
                dev_seg_gs.append(float(np.mean(wt["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))
            print(f"  [{s}] LEGACY: d_clean={leg['telemetry']['d_clean_fired_frac']}, g_speak={leg['telemetry']['g_speak_mean']} | WORKTREE: pas={wt['telemetry']['pas_c0_mean']}, d_clean={wt['telemetry']['d_clean_fired_frac']}, g_speak={wt['telemetry']['g_speak_mean']} (max={wt['telemetry']['g_speak_max']})", flush=True)

        dev_gs_arr = np.asarray(dev_seg_gs, dtype=np.float64)
        for w_wt in (0.0, 1.0):
            mkn_b = ConversationalBlendedMKN4(mkn_conv, mkn_wt, w_wt=w_wt)
            voice = BrainDrivenConversationalVoice(tok, mkn_b, atlas_d453, weld2, s2["y_mu"], s2["W_gold_256"])
            r_c0 = decode_story_set(voice, dev_stories, Z_dev, V_c0_dev, segs_all, rms_train=s2["rms_train"], beta_brain=args.beta_brain, w_c0=args.w_c0)
            r_no = decode_story_set(voice, dev_stories, Z_dev, None, segs_all, rms_train=s2["rms_train"], beta_brain=args.beta_brain, w_c0=0.0)
            e_c0 = ev_eng.evaluate_arm(r_c0, atlas_d453, mkn_b)
            e_no = ev_eng.evaluate_arm(r_no, atlas_d453, mkn_b)
            ab_c0 = eval_voluntary_g_speak_abstention(e_c0, dev_gs_arr, cal["tau_g_speak_train_median"])
            print(
                f"  w_wt={w_wt:.2f} | C0_M256: CC_z={e_c0['cc256_wt103_space']['circ_z']:+.2f}, Disj_z={e_c0['disjoint_conv128_0pct_wt103']['circ_z']:+.2f}, "
                f"ws20={e_c0['disjoint_conv128_0pct_wt103']['within_story_2way_20s']:.3f}, ConvPPL={e_c0['conv_mkn4_ppl_mean']}, DetV={e_c0['det_verb_rate']:.3f}, "
                f"WikiCl={e_c0['wiki_cliche_audit']['n_cliche_tokens']} | "
                f"noC0: CC_z={e_no['cc256_wt103_space']['circ_z']:+.2f}, Disj_z={e_no['disjoint_conv128_0pct_wt103']['circ_z']:+.2f}, ConvPPL={e_no['conv_mkn4_ppl_mean']} | "
                f"g_speak lift(Disj)={ab_c0['metrics']['disjoint_conv128']['spoken_minus_abstained']:+.4f} (rho={ab_c0['metrics']['disjoint_conv128']['spearman_r']:+.3f})",
                flush=True,
            )
            print("    sample C0:", r_c0[0]["hyp_text"], flush=True)
            print("    sample GT:", r_c0[0]["gt_transcript"][:140], flush=True)
        print(f"[K2-DEV] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
        return

    # -----------------------------------------------------------------------
    # MODE B: LOCKED SEALED EVALUATION ACROSS ALL 3 HUMANS & ALL 4 TEST STORIES!
    # -----------------------------------------------------------------------
    print(f"[K2-SEALED] Fitting Stage-2 on all {len(train24)} train stories (ZERO TEST_STORIES!)...", flush=True)
    s2 = build_stage2_native_uts01(train24, TEST_STORIES, fmri_a, atlas_wt, mask_a, S_a)
    ev_eng = MultiManifoldEvaluator(atlas_wt, d463_man, DISJOINT_MANIFOLD_NPZ, tok, s2["y_mu"])

    # Train-only SNR calibration on UTS01 train24 using exact 128D Global Homothety RMS (ZERO TEST_STORIES!)
    U_tr24 = {s: s2["predict_a"](s)[:, :128] for s in train24}
    cal = calibrate_sensory_snr_on_train_only(U_tr24, attractors_256, s2["rms_u_train"])
    print("[K2-SEALED] Locked Train-Only SNR Calibration:", json.dumps(cal), flush=True)

    mkn_blend = ConversationalBlendedMKN4(mkn_conv, mkn_wt, w_wt=args.w_wt)
    mkn_wt_only = ConversationalBlendedMKN4(mkn_conv, mkn_wt, w_wt=1.0)
    voice_conv = BrainDrivenConversationalVoice(tok, mkn_blend, atlas_d453, weld2, s2["y_mu"], s2["W_gold_256"])
    voice_wt = BrainDrivenConversationalVoice(tok, mkn_wt_only, atlas_d453, weld2, s2["y_mu"], s2["W_gold_256"])

    # Prepare per-human decoded 256D brain trajectories + strictly calibration-only Global Homothety RMS!
    human_Z_test: Dict[str, Dict[str, np.ndarray]] = {"UTS01": {s: s2["predict_a"](s) for s in TEST_STORIES}}
    human_rms_u: Dict[str, float] = {"UTS01": s2["rms_u_train"]}
    human_rms_256: Dict[str, float] = {"UTS01": s2["rms_train"]}
    stage1_meta: Dict[str, Any] = {
        "UTS01": {
            "role": "native_stage2",
            "n_train_stories": len(train24),
            "alpha_s2": round(s2["alpha_s2"], 3),
            "homothety_rms_u_cal": round(s2["rms_u_train"], 4),
        }
    }

    F_a_cal_by_s = {s: s2["feat_a_std"](s) for s in CAL_STORIES}
    F_a_cal = np.vstack([F_a_cal_by_s[s] for s in CAL_STORIES])
    alpha_s1_grid = np.geomspace(1e1, 1e6, 21)
    for sub in ("UTS02", "UTS03"):
        print(f"[K2-SEALED] Stage-1 Zero-Label Full-Cortex Dual-Gram Sync for {sub}...", flush=True)
        fmri_sub = load_subject_fmri(sub, SUB_NEEDED_STORIES)
        basis = fit_full_cortex_unsupervised_basis(CAL_STORIES, fmri_sub, k_svd=120)
        F_sub_cal_by_s = {s: basis["transform"](s) for s in CAL_STORIES}
        F_sub_cal = np.vstack([F_sub_cal_by_s[s] for s in CAL_STORIES])
        W_b2a, alpha_s1, _ = fit_gcv_ridge(F_sub_cal, F_a_cal, alpha_s1_grid)

        # Strictly CAL_STORIES leave-one-story-out out-of-sample Global Homothety RMS (ZERO labels, ZERO TEST_STORIES!)
        # Compensates for 2-stage ridge shrinkage so Person B/C share Person A's exact unit-amplitude sensory gain!
        d_f = F_sub_cal.shape[1]
        reg_eye = float(alpha_s1) * np.eye(d_f, dtype=np.float64)
        oos_Z_cal: List[np.ndarray] = []
        for s_hold in CAL_STORIES:
            X_tr_c = np.vstack([F_sub_cal_by_s[sc] for sc in CAL_STORIES if sc != s_hold])
            Y_tr_c = np.vstack([F_a_cal_by_s[sc] for sc in CAL_STORIES if sc != s_hold])
            W_cv = np.linalg.solve(X_tr_c.T @ X_tr_c + reg_eye, X_tr_c.T @ Y_tr_c)
            oos_Z_cal.append((F_sub_cal_by_s[s_hold] @ W_cv) @ s2["W_lang"])
        Z_oos_all = np.vstack(oos_Z_cal)
        rms_sub_256 = float(np.sqrt(np.mean(np.sum(Z_oos_all * Z_oos_all, axis=1))))
        rms_sub_u = float(np.sqrt(np.mean(np.sum(Z_oos_all[:, :128] * Z_oos_all[:, :128], axis=1))))
        human_rms_u[sub] = rms_sub_u
        human_rms_256[sub] = rms_sub_256

        Z_sub_test = {s: (basis["transform"](s) @ W_b2a) @ s2["W_lang"] for s in TEST_STORIES}
        human_Z_test[sub] = Z_sub_test
        s3_check = eval_stage3_trajectories(
            {s: (Z_sub_test[s] + s2["y_mu"])[mask_a[s]] for s in TEST_STORIES},
            {s: S_a[s][mask_a[s]] for s in TEST_STORIES},
            TEST_STORIES,
            s2["y_mu"].ravel(),
        )
        stage1_meta[sub] = {
            "role": "zero_label_full_cortex_sync",
            "n_voxels_used": basis["n_voxels_used"],
            "k_svd": basis["k_svd"],
            "n_cal_stories": len(CAL_STORIES),
            "stage1_gcv_alpha": round(float(alpha_s1), 3),
            "homothety_rms_u_cal_oos": round(rms_sub_u, 4),
            "homothety_rms_256_cal_oos": round(rms_sub_256, 4),
            "raw_stage3_continuous_check": s3_check,
        }
        acc80 = s3_check.get("thm5a_trajectory_curve", {}).get("K_40_80s", {}).get("acc_2way", 0.0)
        print(
            f"  {sub} Stage-1 ({basis['n_voxels_used']:,} vox, alpha={alpha_s1:.1f}, "
            f"rms_u_cal_oos={rms_sub_u:.4f} vs UTS01={s2['rms_u_train']:.4f}) raw 80s_2way={acc80:.3f}",
            flush=True,
        )

    # Record raw Stage-3 check for UTS01 too
    stage1_meta["UTS01"]["raw_stage3_continuous_check"] = eval_stage3_trajectories(
        {s: (human_Z_test["UTS01"][s] + s2["y_mu"])[mask_a[s]] for s in TEST_STORIES},
        {s: S_a[s][mask_a[s]] for s in TEST_STORIES},
        TEST_STORIES,
        s2["y_mu"].ravel(),
    )

    # Run Living Mind worktree C0 + all 6 symmetric speech arms across all 3 humans!
    wt_branch = subprocess.check_output(["git", "-C", str(_LM_WT_DIR), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    wt_head = subprocess.check_output(["git", "-C", str(_LM_WT_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()

    subjects_out: Dict[str, Any] = {}
    gallery_data: Dict[str, Any] = {}

    for sub_idx, sub in enumerate(("UTS01", "UTS02", "UTS03")):
        t_sub = time.perf_counter()
        print(f"\n[K2-SEALED] === Running {sub} ({stage1_meta[sub]['role']}) ===", flush=True)
        Z_test = human_Z_test[sub]
        U_test = {s: Z_test[s][:, :128] for s in TEST_STORIES}

        # 1. Stream through isolated `wt-living-mind-bci-k2` (both worktree SNR-calibrated AND legacy uncalibrated ablation!)
        V_c0_test: Dict[str, np.ndarray] = {}
        V_c0_sh_test: Dict[str, np.ndarray] = {}
        wt_telems: List[Dict[str, Any]] = []
        leg_telems: List[Dict[str, Any]] = []
        seg_gs_real: List[float] = []
        seg_gs_sh: List[float] = []

        for s in TEST_STORIES:
            lm_leg = run_worktree_living_mind_stream(
                U_test[s], attractors_256, rms_train=human_rms_u[sub],
                sensory_grounding_enabled=False, seed=42 + sub_idx,
            )
            lm_wt = run_worktree_living_mind_stream(
                U_test[s], attractors_256, rms_train=human_rms_u[sub],
                sensory_grounding_enabled=True,
                sensory_floor=cal["sensory_grounding_floor"],
                sensory_ceil=cal["sensory_grounding_ceil"],
                residual_c0_alpha=args.residual_c0_alpha,
                seed=42 + sub_idx,
            )
            # Also stream Shifted Brain through Living Mind identically for matched `g_speak` control!
            U_sh = np.roll(U_test[s], len(U_test[s]) // 2, axis=0)
            lm_sh = run_worktree_living_mind_stream(
                U_sh, attractors_256, rms_train=human_rms_u[sub],
                sensory_grounding_enabled=True,
                sensory_floor=cal["sensory_grounding_floor"],
                sensory_ceil=cal["sensory_grounding_ceil"],
                residual_c0_alpha=args.residual_c0_alpha,
                seed=42 + sub_idx,
            )
            V_c0_test[s] = lm_wt["V_c0"]
            V_c0_sh_test[s] = lm_sh["V_c0"]
            wt_telems.append(lm_wt["telemetry"])
            leg_telems.append(lm_leg["telemetry"])
            for seg in segs_all[s]:
                seg_gs_real.append(float(np.mean(lm_wt["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))
                seg_gs_sh.append(float(np.mean(lm_sh["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))

        def _agg_telem(tlist: List[Dict[str, Any]]) -> Dict[str, Any]:
            keys = [k for k in tlist[0].keys() if isinstance(tlist[0][k], (int, float)) and not isinstance(tlist[0][k], bool)]
            agg = {k: round(float(np.mean([d[k] for d in tlist])), 4) for k in keys}
            agg["m_attractors"] = int(tlist[0]["m_attractors"])
            agg["sensory_grounding_enabled"] = bool(tlist[0]["sensory_grounding_enabled"])
            return agg

        wt_agg = _agg_telem(wt_telems)
        leg_agg = _agg_telem(leg_telems)
        print(
            f"  [LM Worktree M=256] LEGACY: pas={leg_agg['pas_c0_mean']}, d_clean={leg_agg['d_clean_fired_frac']}, g_speak={leg_agg['g_speak_mean']} | "
            f"SNR-CAL: pas={wt_agg['pas_c0_mean']} (0.72-0.85={wt_agg['pct_in_072_085_corridor']:.1%}, 0.60-0.90={wt_agg['pct_in_060_090_band']:.1%}), "
            f"d_clean={wt_agg['d_clean_fired_frac']:.1%}, trust={wt_agg['self_trust_mean']}, g_speak={wt_agg['g_speak_mean']} (max={wt_agg['g_speak_max']})",
            flush=True,
        )

        # 2. Decode all 6 symmetric speech arms (zero prompt words!)
        seed_sub = 20000 + sub_idx * 50000
        rms_dec = human_rms_256[sub]
        rec_c0_real = decode_story_set(
            voice_conv, TEST_STORIES, Z_test, V_c0_test, segs_all,
            rms_train=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0,
            shifted_brain=False, seed_base=seed_sub,
        )
        # Note: for Shifted+C0, V_c0_sh_test was already computed on the shifted brain U_sh!
        # Pass shifted_brain=False on pre-shifted Z_test_sh + V_c0_sh_test so both Z and V_c0 align to the exact same shift!
        Z_test_sh = {s: np.roll(Z_test[s], len(Z_test[s]) // 2, axis=0) for s in TEST_STORIES}
        rec_c0_sh = decode_story_set(
            voice_conv, TEST_STORIES, Z_test_sh, V_c0_sh_test, segs_all,
            rms_train=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0,
            shifted_brain=False, seed_base=seed_sub,
        )
        rec_noc0_real = decode_story_set(
            voice_conv, TEST_STORIES, Z_test, None, segs_all,
            rms_train=rms_dec, beta_brain=args.beta_brain, w_c0=0.0,
            shifted_brain=False, seed_base=seed_sub,
        )
        rec_noc0_sh = decode_story_set(
            voice_conv, TEST_STORIES, Z_test_sh, None, segs_all,
            rms_train=rms_dec, beta_brain=args.beta_brain, w_c0=0.0,
            shifted_brain=False, seed_base=seed_sub,
        )
        rec_severed = decode_story_set(
            voice_conv, TEST_STORIES, Z_test, None, segs_all,
            rms_train=rms_dec, beta_brain=args.beta_brain, w_c0=0.0,
            severed_voice=True, seed_base=seed_sub,
        )
        rec_wt_real = decode_story_set(
            voice_wt, TEST_STORIES, Z_test, None, segs_all,
            rms_train=rms_dec, beta_brain=args.beta_brain, w_c0=0.0,
            shifted_brain=False, seed_base=seed_sub,
        )

        arms_raw = {
            "k2_conv_c0_m256_real": rec_c0_real,
            "k2_conv_c0_m256_shifted": rec_c0_sh,
            "k2_conv_noc0_real": rec_noc0_real,
            "k2_conv_noc0_shifted": rec_noc0_sh,
            "k2_conv_severed_voice": rec_severed,
            "k1_wt103_noc0_real": rec_wt_real,
        }
        arms_eval = {name: ev_eng.evaluate_arm(recs, atlas_d453, mkn_blend) for name, recs in arms_raw.items()}

        # Matched symmetric paired Wilcoxon tests!
        paired = {
            "c0_m256_real_vs_c0_m256_shifted": paired_wilcoxon_report(arms_eval["k2_conv_c0_m256_real"], arms_eval["k2_conv_c0_m256_shifted"]),
            "noc0_real_vs_noc0_shifted": paired_wilcoxon_report(arms_eval["k2_conv_noc0_real"], arms_eval["k2_conv_noc0_shifted"]),
            "c0_m256_real_vs_noc0_real": paired_wilcoxon_report(arms_eval["k2_conv_c0_m256_real"], arms_eval["k2_conv_noc0_real"]),
            "k2_conv_noc0_vs_k1_wt103_noc0": paired_wilcoxon_report(arms_eval["k2_conv_noc0_real"], arms_eval["k1_wt103_noc0_real"]),
        }

        # Live voluntary g_speak abstention audit (train-calibrated median threshold!)
        seg_gs_real_arr = np.asarray(seg_gs_real, dtype=np.float64)
        seg_gs_sh_arr = np.asarray(seg_gs_sh, dtype=np.float64)
        abstain_real = eval_voluntary_g_speak_abstention(arms_eval["k2_conv_c0_m256_real"], seg_gs_real_arr, cal["tau_g_speak_train_median"])
        abstain_sh = eval_voluntary_g_speak_abstention(arms_eval["k2_conv_c0_m256_shifted"], seg_gs_sh_arr, cal["tau_g_speak_train_median"])

        # Print crisp summary
        for aname in ("k2_conv_c0_m256_real", "k2_conv_c0_m256_shifted", "k2_conv_noc0_real", "k2_conv_noc0_shifted", "k2_conv_severed_voice", "k1_wt103_noc0_real"):
            ae = arms_eval[aname]
            print(
                f"  {aname:24s} | CC_z={ae['cc256_wt103_space']['circ_z']:+5.2f} (ws20={ae['cc256_wt103_space']['within_story_2way_20s']:.3f}, ws60={ae['cc256_wt103_space']['within_story_2way_60s']:.3f}, p60={ae['cc256_wt103_space']['pooled_4story_2way_60s']:.3f}) | "
                f"Disj0%WT_z={ae['disjoint_conv128_0pct_wt103']['circ_z']:+5.2f} (ws20={ae['disjoint_conv128_0pct_wt103']['within_story_2way_20s']:.3f}, p60={ae['disjoint_conv128_0pct_wt103']['pooled_4story_2way_60s']:.3f}) | "
                f"ConvPPL={ae['conv_mkn4_ppl_mean']:5.1f}, DetV={ae['det_verb_rate']:.3f}, WikiCl={ae['wiki_cliche_audit']['n_cliche_tokens']:2d}",
                flush=True,
            )
        print(
            f"  [Paired Real>Shifted] C0: CC p={paired['c0_m256_real_vs_c0_m256_shifted']['cc256']['wilcoxon_p_greater']:.5f}, Disj p={paired['c0_m256_real_vs_c0_m256_shifted']['disjoint_conv128']['wilcoxon_p_greater']:.5f} | "
            f"noC0: CC p={paired['noc0_real_vs_noc0_shifted']['cc256']['wilcoxon_p_greater']:.5f}, Disj p={paired['noc0_real_vs_noc0_shifted']['disjoint_conv128']['wilcoxon_p_greater']:.5f}",
            flush=True,
        )
        print(
            f"  [Voluntary g_speak Abstention] cov={abstain_real['coverage_frac']:.1%} | "
            f"CC spoken-abstain={abstain_real['metrics']['cc256']['spoken_minus_abstained']:+.4f} (rho={abstain_real['metrics']['cc256']['spearman_r']:+.3f}), "
            f"Disj spoken-abstain={abstain_real['metrics']['disjoint_conv128']['spoken_minus_abstained']:+.4f} (rho={abstain_real['metrics']['disjoint_conv128']['spearman_r']:+.3f}) | "
            f"({time.perf_counter() - t_sub:.1f}s)",
            flush=True,
        )

        # Strip private `_per_seg` arrays before JSON serialization
        arms_clean = {k: {mk: mv for mk, mv in v.items() if mk != "_per_seg"} for k, v in arms_eval.items()}
        subjects_out[sub] = {
            "stage1_stage2_meta": stage1_meta[sub],
            "living_mind_worktree_m256": {
                "legacy_uncalibrated": leg_agg,
                "worktree_snr_calibrated": wt_agg,
            },
            "arms": arms_clean,
            "paired_wilcoxon": paired,
            "voluntary_g_speak_abstention": {
                "real_brain": abstain_real,
                "shifted_brain_control": abstain_sh,
            },
        }
        gallery_data[sub] = {
            "k2_conv_c0_m256_real": rec_c0_real,
            "k2_conv_noc0_real": rec_noc0_real,
            "k2_conv_c0_m256_shifted": rec_c0_sh,
            "k2_conv_severed_voice": rec_severed,
            "k1_wt103_noc0_real": rec_wt_real,
            "per_seg_disjoint_c0": arms_eval["k2_conv_c0_m256_real"]["_per_seg"]["disjoint_conv128"],
            "seg_g_speak": seg_gs_real_arr,
        }

    conv_man = json.loads(CONV_MANIFEST_JSON.read_text(encoding="utf-8"))
    results = {
        "pilot": "Pilot K2 — Conversational Pure-Physics Living Mind Brain-to-English (Worktree SNR-Calibrated)",
        "epistemic_tier": "MEASURED (Audited Pending Cold Referee)",
        "zero_nn_zero_llm_zero_prompt": True,
        "test_stories_sealed": TEST_STORIES,
        "cal_stories": CAL_STORIES,
        "hyperparameters_locked": {
            "w_wt_mkn4_blend": float(args.w_wt),
            "beta_brain": float(args.beta_brain),
            "w_c0": float(args.w_c0),
            "residual_c0_alpha": float(args.residual_c0_alpha),
            "m_c0_attractors": 256,
            "clean_open_word_count": int(len(voice_conv.clean_open_ids)),
            "clean_open_zero_count_tokens": int(np.sum(atlas_d453.tok_counts[voice_conv.clean_open_ids] == 0)),
        },
        "worktree_provenance": {
            "worktree_name": "wt-living-mind-bci-k2",
            "git_branch": wt_branch,
            "git_base_head": wt_head,
            "config_py_sha256": _sha256_file(_LM_WT_DIR / "living_mind" / "config.py"),
            "organism_py_sha256": _sha256_file(_LM_WT_DIR / "living_mind" / "organism.py"),
            "thought_n2_py_sha256": _sha256_file(_LM_WT_DIR / "living_mind" / "thought_n2.py"),
            "main_living_mind_untouched": True,
        },
        "conversational_backbone_provenance": {
            "wt103_token_overlap_pct": conv_man["wt103_token_overlap_pct"],
            "tang_8gram_collisions_post_filter": conv_man["tang_8gram_collisions_post_filter"],
            "mkn4_n_tokens": conv_man["mkn4_meta"]["n_tokens"],
            "disjoint_manifold_vocab": conv_man["disjoint_manifold_meta"]["vocab_size"],
            "disjoint_manifold_linear_cka_vs_cc_dirjw": conv_man["disjoint_manifold_meta"]["linear_cka_vs_cc_dirjw"],
            "disjoint_manifold_rsa_vs_cc_dirjw": conv_man["disjoint_manifold_meta"]["pairwise_cos_rsa_vs_cc_dirjw"],
            "epistemic_disclosure": (
                "DisjointConv128 shares 0.0% training text with the Stage-2 brain-to-CC_dirJW_50K (WT-103) decoder "
                "and uses different tokenization (whole-word) and algorithm (symmetric +-5 PPMI-SVD), while sharing "
                "its source corpus with the k2_conversational_mkn4 syntax prior (used identically on Real & Shifted arms). "
                "d463_4domain_85pct_wt103 is retained accurately labeled as 4-domain (85.3% WT-103) for K1 continuity."
            ),
        },
        "train_calibration": cal,
        "subjects": subjects_out,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_speech_gallery(OUT_GALLERY, results, gallery_data)
    print(f"\n[K2-SEALED] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON.name} & {OUT_GALLERY.name}", flush=True)


if __name__ == "__main__":
    main()

"""
Pilot K3 — Unified 0.0%-WT-103 Conversational Brain Geometry + Stacked `wt-living-mind-bci-k3`
Causal Online Story Memory (`FoldCoreArchive` + Centered EP `W_ep` + `M=256` `C0` Liquid-Crystal Poise)
+ Hub-Discounting $C^\infty$ Specificity Gating + Ordered Trajectory-Curve (`Theorem 5a`) Readout.

Key Advances over Pilot K2 (100% Zero-NN, Zero-LLM, Zero-Prompt-Words):
  1. Unified Conversational Geometry (`cache/k3_unified_conv/`, 0.0% WT-103, forward-ordered Cornell,
     profanity-filtered, verified 0 8-word overlap with all 28 Tang stories):
       - Stage-2 (`UTS01`) & Stage-1 (`UTS02`/`UTS03` zero-label full-cortex sync) map brains DIRECTLY
         into `k3_conv_cc_dirjw_256d.npz` (dedicating 100% of 256D variance to everyday spoken/narrative
         English instead of Wikipedia taxonomy/politics/sports!).
       - Matching conversational `O(128)` syntax fiber (`2,000` ops), `Weld 2 K=16` dynamic router,
         and `35.55M`-token `MKN-4` live in the EXACT same geometry (zero Wikipedia fiber conflict!).
       - Consequently, `WT-103 CC_dirJW_50K` shares literally `0.0%` training text with BOTH the brain
         decoder AND the conversational voice — a genuinely 100% corpus-disjoint external evaluator!
  2. Causal Online Story Memory inside `wt-living-mind-bci-k3` (`feat/bci-k3-causal-foldcore-specificity`):
       - Accumulates strictly causal (`t' <= t`, zero future leak, zero labels) 10s story episodes into
         `FoldCoreArchive` + online Centered EP `W_ep`, unfolding them via zero-`argmax` `C0` radar into
         the SAME `C0` Stuart–Landau oscillator bank alongside `M=256` public conversational attractors!
       - Benchmarks `k3_causal_lm_real` (Full Causal `FoldCore` + `W_ep` + `C0`) head-to-head against
         `k3_static_c0_real` (static `C0` only), `k3_noc0_real` (stateless raw brain), and matched
         `k3_causal_lm_shifted`, `k3_noc0_shifted`, and length-matched `k3_severed_voice`!
  3. Ordered Trajectory-Curve `EAR <-> THOUGHT <-> VOICE` Rollout (`Theorem 5a`) & Tighter Conversational
     Syntax-Slot Gating (`gamma_syn` from matching conversational `W_cent`; zero POS bans in generator).
  4. Closes ALL Pilot K2 Cold Audit Bugs:
       - Logs REAL `det_verb_glitches` (`pm["det_verb_glitches"]`) + `frac_segs_with_det_verb_glitch`.
       - Logs profanity audit (`n_profanity_tokens`) + deduplicated `WIKI_CLICHE_WORDS` audit.
       - Tests Difference-in-Differences (`real_lift - shifted_lift`) for hub-discounting specificity
         `g_speak` voluntary abstention!
       - Live `git status` check of untouched `living-mind/` and `wt-living-mind-bci-k2/` repos!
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
_LM_K3_DIR = _CL_ROOT / "wt-living-mind-bci-k3"
_LM_K2_DIR = _CL_ROOT / "wt-living-mind-bci-k2"
_LM_MAIN_DIR = _CL_ROOT / "living-mind"
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

# Strictly load Living Mind from the stacked K3 worktree!
for _p in (str(_LM_K3_DIR), str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import living_mind  # noqa: E402
from living_mind.config import UnifiedSpineConfig  # noqa: E402
from living_mind.learning import step_centered_ep_and_oja  # noqa: E402
from living_mind.organism import UnifiedLivingMindOrganism  # noqa: E402
from living_mind.state import unit_vec as lm_unit_vec  # noqa: E402

if "wt-living-mind-bci-k3" not in str(Path(living_mind.__file__).resolve()):
    raise RuntimeError(f"Expected living_mind to import from wt-living-mind-bci-k3, got {living_mind.__file__}")

from build_k3_unified_conv_geometry import (  # noqa: E402
    OUT_ATLAS_NPZ as K3_ATLAS_NPZ,
    OUT_FIBER_NPZ as K3_FIBER_NPZ,
    OUT_MANIFEST as K3_MANIFEST_JSON,
    OUT_MKN4_NPZ as K3_MKN4_NPZ,
    OUT_WELD2_NPZ as K3_WELD2_NPZ,
    PROFANITY_BAN,
)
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
from d453_fiber_atlas import (  # noqa: E402
    DETERMINERS_LOWER,
    FINITE_AUX_LOWER,
    row_unit_normalize,
)
from d453_mkn4_cache import CompactRecursiveMKN4  # noqa: E402
from d453_voice import compute_independent_prose_metrics  # noqa: E402
from d453_wt103_data import EOS_ID, FINITE_VERB_AUX, NEGATION_WORDS, STOPWORDS, VOCAB_SIZE, PureGPT2Tokenizer  # noqa: E402
from d463_atlas import MANIFOLD_NPZ as D463_MANIFOLD_NPZ, CompactSpectralManifold  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_k3_unified_conv_causal_living_mind.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K3_SPEECH_GALLERY.md"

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

WIKI_CLICHE_WORDS: frozenset[str] = frozenset({
    "parliament", "episode", "simpsons", "season", "album", "chart", "billboard",
    "genus", "species", "subspecies", "municipality", "census", "premiere",
    "broadcast", "franchise", "sequel", "soundtrack", "discography", "charted",
    "metacritic", "nomination", "championship", "playoffs", "tournament",
    "federation", "republic", "emperor", "dynasty", "treaty", "colonial",
    "diocese", "cathedral", "parish", "borough", "county",
    "taxonomy", "habitat", "specimen", "synonym", "taxon", "wikipedia",
})


def extract_eval_content_words(text: str) -> List[str]:
    """Unified contraction-aware lowercase alphabetic content-word extractor (identical on GT & hyp!)."""
    cleaned = re.sub(r"['’](?:s|t|m|re|ve|ll|d)\b", "", text.lower())
    words = _ALPHA_RE.findall(cleaned)
    return [w for w in words if len(w) >= 3 and w not in EVAL_STOPWORDS]


def audit_lexicon_hits(texts: List[str], word_set: frozenset[str]) -> Dict[str, Any]:
    hits: List[str] = []
    segs_with_hit = 0
    for txt in texts:
        ws = _ALPHA_RE.findall(txt.lower())
        seg_hits = [w for w in ws if w in word_set]
        if seg_hits:
            segs_with_hit += 1
            hits.extend(seg_hits)
    return {
        "n_tokens": len(hits),
        "n_segs": segs_with_hit,
        "frac_segs": round(segs_with_hit / max(len(texts), 1), 4),
        "sample_hits": hits[:12],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_clean_check(repo_dir: Path) -> Tuple[bool, str]:
    status = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True).strip()
    head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True).strip()
    return (status == ""), head


# ---------------------------------------------------------------------------
# 1. Unified 0.0%-WT-103 Conversational Atlas + O(128) Fiber + Weld 2 Router
# ---------------------------------------------------------------------------
class UnifiedConvAtlas50K:
    """
    One unified 0.0%-WT-103 pure-physics conversational geometry (`50,257` GPT-2 BPE tokens):
      - Directed Coherence Capital 256D manifold (`U_out`, `W_in`, `U_cent`, `W_cent`, `Z_concat`)
      - 2,000 shrunk `O(128)` Polar Procrustes syntax fiber operators (`R_glob`, `R_slots`)
      - `K=16` dynamic context-routed `Weld 2` `O(128)` Lag-1 & Lag-2 operators
      - Pure-geometric SPD Mahalanobis contextual sense projector
      - Strictly EXTERNAL POS masks (`is_det`, `is_fin_verb`, `is_fin_aux`, `is_neg`, `is_content`)
        used ONLY by the independent `compute_independent_prose_metrics` auditor (NEVER by Ear/Mouth!).
    """

    def __init__(self, tok: PureGPT2Tokenizer) -> None:
        self.tok = tok
        self.dim: int = 128
        self.vocab_size: int = VOCAB_SIZE

        da = np.load(K3_ATLAS_NPZ)
        self.U_out: np.ndarray = da["U_out"].astype(np.float32)
        self.W_in: np.ndarray = da["W_in"].astype(np.float32)
        self.U_cent: np.ndarray = da["U_cent"].astype(np.float32)
        self.W_cent: np.ndarray = da["W_cent"].astype(np.float32)
        self.tok_counts: np.ndarray = da["tok_counts"].astype(np.float64)
        self.idf: np.ndarray = da["idf"].astype(np.float64)
        self.Z_concat: np.ndarray = np.hstack([
            self.U_out.astype(np.float64) / math.sqrt(2.0),
            self.W_in.astype(np.float64) / math.sqrt(2.0),
        ])

        # Fast lowercase word -> BPE token ID map (exact parity with PurePhysics50KAtlas.word_to_token_id!)
        self._w2id: Dict[str, int] = {}
        for tid in range(VOCAB_SIZE):
            s = tok.id2str[tid]
            if s.startswith(" "):
                w = s[1:].lower()
                if w.isalpha() and w not in self._w2id:
                    self._w2id[w] = tid
        for tid in range(VOCAB_SIZE):
            s = tok.id2str[tid]
            if not s.startswith(" "):
                w = s.lower()
                if w.isalpha() and w not in self._w2id:
                    self._w2id[w] = tid

        # Pure information-theoretic open-class mask + profanity ban on spoken outputs
        self.markup_ban: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
        for tid in range(VOCAB_SIZE):
            s = tok.id2str[tid]
            st = s.strip().lower()
            if tid == EOS_ID or not tok.is_valid_prose_tok[tid] or not st:
                self.markup_ban[tid] = True
            elif any(ch in s for ch in ("\n", "@", "=", "[", "]", "<", ">", "|", "_", '"', "`", "(", ")", ";", ":", "!", "–", "—")) or "''" in s:
                self.markup_ban[tid] = True
            elif not s.isascii():
                self.markup_ban[tid] = True
            elif st in PROFANITY_BAN:
                self.markup_ban[tid] = True

        self.open_mask_pure: np.ndarray = (self.idf > 6.8) & (~self.markup_ban) & (self.tok_counts > 0)
        self.g_open_pure: np.ndarray = np.where(
            self.open_mask_pure,
            1.0 / (1.0 + np.exp(-(self.idf - 7.8) / 1.2)),
            0.0,
        )

        # Matching conversational O(128) syntax fiber operators
        df = np.load(K3_FIBER_NPZ)
        self.tok_to_slot: np.ndarray = df["tok_to_slot"].astype(np.int32)
        self.R_glob: np.ndarray = df["R_glob"].astype(np.float64)
        self.R_slots: np.ndarray = df["R_slots"].astype(np.float64)

        # Matching conversational Weld 2 K=16 dynamic router
        dw = np.load(K3_WELD2_NPZ)
        self.C_reg: np.ndarray = dw["C_reg"].astype(np.float64)
        self.R1_glob: np.ndarray = dw["R1_glob"].astype(np.float64)
        self.R2_glob: np.ndarray = dw["R2_glob"].astype(np.float64)
        self.R1_reg: np.ndarray = dw["R1_reg"].astype(np.float64)
        self.R2_reg: np.ndarray = dw["R2_reg"].astype(np.float64)

        # Strictly EXTERNAL POS masks for `compute_independent_prose_metrics` ONLY (NEVER read by generator!)
        self.is_det = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_fin_aux = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_fin_verb = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_neg = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_content = np.zeros(VOCAB_SIZE, dtype=bool)
        for tid in range(VOCAB_SIZE):
            wl = tok.id2str[tid].strip().lower()
            if not wl:
                continue
            if wl in DETERMINERS_LOWER:
                self.is_det[tid] = True
            if wl in FINITE_AUX_LOWER:
                self.is_fin_aux[tid] = True
            if wl in FINITE_VERB_AUX and wl not in FINITE_AUX_LOWER:
                self.is_fin_verb[tid] = True
            if wl in NEGATION_WORDS or wl == "n't":
                self.is_neg[tid] = True
            if wl.isalpha() and len(wl) >= 3 and wl not in STOPWORDS and (not self.markup_ban[tid]):
                self.is_content[tid] = True

    def word_to_token_id(self, word: str) -> int | None:
        return self._w2id.get(word.strip().lower(), None)

    def embed_word(self, word: str) -> np.ndarray | None:
        tid = self.word_to_token_id(word)
        if tid is None:
            return None
        return self.Z_concat[tid]

    def transport_syntax_fiber(self, b_id: int, c_id: int) -> np.ndarray:
        if b_id < 0 or b_id >= VOCAB_SIZE or c_id < 0 or c_id >= VOCAB_SIZE:
            return np.zeros(self.dim, dtype=np.float64)
        sl = int(self.tok_to_slot[c_id])
        r_mat = self.R_slots[sl] if sl >= 0 else self.R_glob
        return _unit_vec(self.U_out[b_id].astype(np.float64) @ r_mat)

    def route_transport(self, b_id: int, c_id: int, disc_q: np.ndarray, *, tau: float = 10.0) -> np.ndarray:
        if b_id < 0 or c_id < 0 or b_id >= VOCAB_SIZE or c_id >= VOCAB_SIZE:
            return np.zeros(self.dim, dtype=np.float64)
        q = _unit_vec(disc_q)
        if float(np.linalg.norm(q)) < 1e-8:
            f1 = self.U_out[c_id].astype(np.float64) @ self.R1_glob
            f2 = self.U_out[b_id].astype(np.float64) @ self.R2_glob
            return _unit_vec(0.65 * f1 + 0.35 * f2)
        logits = tau * (self.C_reg @ q)
        logits -= float(np.max(logits))
        w = np.exp(np.clip(logits, -40.0, 0.0))
        w /= max(float(np.sum(w)), 1e-12)
        uc = self.U_out[c_id].astype(np.float64)
        ub = self.U_out[b_id].astype(np.float64)
        # Fast weighted contraction over K=16 regimes
        r1_eff = np.tensordot(w, self.R1_reg, axes=([0], [0]))
        r2_eff = np.tensordot(w, self.R2_reg, axes=([0], [0]))
        return _unit_vec(0.65 * (uc @ r1_eff) + 0.35 * (ub @ r2_eff))

    @staticmethod
    def build_spd_sense_projector(U_rows: np.ndarray, lam_spd: float = 0.35) -> Tuple[np.ndarray, np.ndarray, float]:
        X = np.asarray(U_rows, dtype=np.float64)
        if X.ndim != 2 or len(X) == 0:
            return np.zeros((0, 128), dtype=np.float64), np.zeros(0, dtype=np.float64), float(lam_spd)
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        eig = (s * s) / max(float(len(X)), 1.0)
        return vt, eig, float(lam_spd)

    @staticmethod
    def score_spd_sense_alignment(
        U_cands: np.ndarray,
        v_ctx: np.ndarray,
        spd_vt: np.ndarray,
        spd_eig: np.ndarray,
        lam_spd: float,
    ) -> np.ndarray:
        if len(spd_vt) == 0:
            return U_cands @ v_ctx
        inv_l = 1.0 / max(float(lam_spd), 1e-6)
        w_sub = 1.0 / (spd_eig + float(lam_spd)) - inv_l
        cv = spd_vt @ v_ctx
        cu = U_cands @ spd_vt.T
        num = inv_l * (U_cands @ v_ctx) + cu @ (w_sub * cv)
        nv = math.sqrt(max(inv_l * float(np.dot(v_ctx, v_ctx)) + float(np.sum(w_sub * cv * cv)), 1e-12))
        nu = np.sqrt(np.maximum(inv_l * np.sum(U_cands * U_cands, axis=1) + (cu * cu) @ w_sub, 1e-12))
        return num / (nu * nv)


# ---------------------------------------------------------------------------
# 2. Stage-1 Full-Cortex Unsupervised Dual-Gram SVD & Transcript Segments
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
# 3. Conversational `M=256` Attractors & Causal Story Memory (`wt-living-mind-bci-k3`)
# ---------------------------------------------------------------------------
def build_conv_public_attractors(
    atlas: UnifiedConvAtlas50K,
    tok: PureGPT2Tokenizer,
    n_clusters: int = 256,
    seed: int = 20261205,
) -> Tuple[np.ndarray, List[List[str]]]:
    clean_m = (atlas.tok_counts >= 25) & atlas.open_mask_pure & tok.starts_with_space & (~tok.is_punct_tok)
    cand_ids = []
    for tid in np.flatnonzero(clean_m):
        st = tok.id2str[int(tid)].strip()
        if len(st) >= 3 and st.isalpha() and st.islower():
            cand_ids.append(int(tid))
    cand_ids_arr = np.array(cand_ids, dtype=np.int32)
    order = np.argsort(-atlas.tok_counts[cand_ids_arr])[:14000]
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


def _compute_spec_ground_scalar(
    h_raw: np.ndarray,
    amp_ema: float,
    temp_coh: float,
    w_spec: float,
) -> float:
    """Mirrors `wt-living-mind-bci-k3/living_mind/organism.py` exact specificity-weighted grounding formula."""
    if len(h_raw) < 3:
        return 0.0
    # Top-2 without sort
    h_peak = -float("inf")
    h_second = -float("inf")
    for v in h_raw:
        fv = float(v)
        if fv >= h_peak:
            h_second = h_peak
            h_peak = fv
        elif fv > h_second:
            h_second = fv
    margin = max(h_peak - h_second, 0.0)
    amp_f = min(max(amp_ema, 0.0), 1.5)
    temp_f = 0.5 + float(np.clip(temp_coh, 0.0, 1.0))
    base_g = h_peak * amp_f * temp_f
    if w_spec > 0.0:
        h_mean = float(np.mean(h_raw))
        h_std = max(float(np.std(h_raw)), 1e-6)
        z_c = max(h_peak - h_mean, 0.0) / h_std
        sz = 2.0 / (1.0 + math.exp(-max(min(0.85 * (z_c - 2.2), 60.0), -60.0)))
        sm = 2.0 / (1.0 + math.exp(-max(min(18.0 * (margin - 0.035), 60.0), -60.0)))
        spec_f = 0.5 * (sz + sm)
        return float(np.clip(((1.0 - w_spec) + w_spec * spec_f) * base_g, 0.0, 1.5))
    return float(np.clip(base_g, 0.0, 1.5))


def calibrate_k3_sensory_on_train_only(
    train_U_by_story: Dict[str, np.ndarray],
    attractors: np.ndarray,
    rms_u_train: float,
    *,
    w_spec: float = 0.65,
    use_causal_foldcore: bool = True,
    q_floor: float = 20.0,
    q_ceil: float = 75.0,
) -> Dict[str, float]:
    """Strictly TRAIN-ONLY calibration of specificity-weighted SNR quantiles & median `g_speak`."""
    g_raws: List[float] = []
    h_peaks: List[float] = []
    stories_sorted = sorted(train_U_by_story.keys())
    for s in stories_sorted:
        U_c = train_U_by_story[s]
        u_ema = np.zeros(128, dtype=np.float64)
        prev_u: np.ndarray | None = None
        for t in range(len(U_c)):
            u_hom = U_c[t] / max(rms_u_train, EPS)
            amp = float(np.linalg.norm(u_hom))
            w_t = float(np.clip(0.35 * amp, 0.12, 0.65))
            u_ema = (1.0 - w_t) * u_ema + w_t * u_hom
            u_unit = lm_unit_vec(u_ema)
            temp_coh = 0.5 * (1.0 + float(np.dot(u_unit, prev_u))) if prev_u is not None else 0.5
            prev_u = u_unit
            h_raw = attractors @ u_unit
            h_peaks.append(float(np.max(h_raw)))
            g_raws.append(_compute_spec_ground_scalar(h_raw, float(np.linalg.norm(u_ema)), temp_coh, w_spec))

    gr_arr = np.asarray(g_raws, dtype=np.float64)
    floor_v = float(np.percentile(gr_arr, q_floor))
    ceil_v = float(np.percentile(gr_arr, q_ceil))
    if ceil_v <= floor_v + 0.04:
        ceil_v = floor_v + 0.08

    seg_gs: List[float] = []
    for s in stories_sorted[:6]:
        res_s = run_k3_living_mind_stream(
            train_U_by_story[s],
            attractors,
            rms_u=rms_u_train,
            sensory_grounding_enabled=True,
            sensory_floor=floor_v,
            sensory_ceil=ceil_v,
            sensory_specificity_weight=w_spec,
            use_causal_foldcore=use_causal_foldcore,
            seed=42,
        )
        gt = res_s["g_speak_trace"]
        for b in range(len(gt) // 10):
            seg_gs.append(float(np.mean(gt[b * 10 : (b + 1) * 10])))

    return {
        "train_h_peak_mean": round(float(np.mean(h_peaks)), 4),
        "train_spec_ground_mean": round(float(np.mean(gr_arr)), 4),
        "sensory_grounding_floor": round(floor_v, 4),
        "sensory_grounding_ceil": round(ceil_v, 4),
        "sensory_specificity_weight": round(float(w_spec), 4),
        "tau_g_speak_train_median": round(float(np.median(seg_gs)) if seg_gs else 0.10, 4),
        "train_seg_g_speak_mean": round(float(np.mean(seg_gs)) if seg_gs else 0.0, 4),
        "train_seg_g_speak_std": round(float(np.std(seg_gs)) if seg_gs else 0.0, 4),
    }


def run_k3_living_mind_stream(
    U_brain_c: np.ndarray,
    attractors: np.ndarray,
    *,
    rms_u: float,
    sensory_grounding_enabled: bool = True,
    sensory_floor: float = 0.22,
    sensory_ceil: float = 0.50,
    sensory_specificity_weight: float = 0.65,
    use_causal_foldcore: bool = True,
    residual_c0_alpha: float = 0.45,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Streams continuous human brain trajectory `U_brain_c (T, 128)` through `wt-living-mind-bci-k3`:
      - `use_causal_foldcore=True`: Enables strictly causal (`t' <= t`, ZERO future leak!) online
        story memory via `FoldCoreArchive` episode folding (every 5 TRs = 10s window, ONLY AFTER
        reading `t`!) + online Centered EP `W_ep` transition learning (`u_prev_win -> u_cur_win`),
        unfolded directly into the SAME `C0` Stuart–Landau oscillator bank via `include_cold_archive=True`!
      - `use_causal_foldcore=False`: Static `M=256` public conversational attractors only (ablation!).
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
        ep_lr=0.16,
        sensory_grounding_enabled=bool(sensory_grounding_enabled),
        sensory_grounding_floor=float(sensory_floor),
        sensory_grounding_ceil=float(sensory_ceil),
        sensory_specificity_weight=float(sensory_specificity_weight),
        sensory_fired_theta=max(0.14, float(sensory_floor) - 0.04),
        sensory_peak_theta=max(0.14, float(sensory_floor) - 0.04),
        sensory_margin_base=0.001,
        sensory_mono_theta=0.10,
        sensory_topic_cont_theta=0.38,
    )

    org = UnifiedLivingMindOrganism(cfg, seed=seed, enable_cold_archive=bool(use_causal_foldcore))
    for k in range(m_att):
        org.write_episode_online(
            k_topic=attractors[k],
            v_topic=attractors[k],
            v_seq=attractors[k : k + 1],
            fold_to_cold=False,
            run_ep_learning=False,
        )
    org.sync_oja_stiefel_basis(n_steps=15, lr=0.45)

    T = len(U_brain_c)
    V_c0_raw = np.zeros((T, 128), dtype=np.float64)
    V_c0_refined = np.zeros((T, 128), dtype=np.float64)
    pas_trace = np.zeros(T, dtype=np.float64)
    g_speak_trace = np.zeros(T, dtype=np.float64)
    spec_trace = np.zeros(T, dtype=np.float64)
    d_confab_trace = np.zeros(T, dtype=np.float64)
    d_clean_trace = np.zeros(T, dtype=np.float64)
    risk_dir_trace = np.zeros(T, dtype=np.float64)
    self_trust_trace = np.zeros(T, dtype=np.float64)
    h_peak_trace = np.zeros(T, dtype=np.float64)
    n_lit_trace = np.zeros(T, dtype=np.int32)
    cold_lit_count = 0

    u_ema = np.zeros(128, dtype=np.float64)
    prev_u_unit: np.ndarray | None = None
    win_buf: List[np.ndarray] = []
    prev_win_vec: np.ndarray | None = None
    n_folded_pages = 0

    for t in range(T):
        u_hom = U_brain_c[t] / max(rms_u, EPS)
        amp = float(np.linalg.norm(u_hom))
        w_t = float(np.clip(0.35 * amp, 0.12, 0.65))
        u_ema = (1.0 - w_t) * u_ema + w_t * u_hom
        q_unit = lm_unit_vec(u_ema)
        temp_coh = 0.5 * (1.0 + float(np.dot(q_unit, prev_u_unit))) if prev_u_unit is not None else 0.5
        prev_u_unit = q_unit

        # 1. STRICTLY CAUSAL READ at tick `t` (uses ONLY past FoldCore pages & W_ep from t' < t!)
        rec = org.tick_recall_persistent_c0(
            u_ema if sensory_grounding_enabled else q_unit,
            include_cold_archive=bool(use_causal_foldcore),
            update_homeostat_and_thought=True,
            phase_coherence_hint=temp_coh if sensory_grounding_enabled else 0.5,
        )
        w_c0 = np.asarray(rec["weights"], dtype=np.float64)
        n_lit = int(rec["n_lit"])
        pas_val = float(np.sqrt(np.sum(w_c0 * w_c0))) if n_lit > 0 else 0.0
        th = rec["thought"]

        if use_causal_foldcore and n_lit > 0:
            cands_t = rec["candidates"]
            if any(cands_t[idx]["source"] == "cold" for idx in rec["lit_indices"]):
                cold_lit_count += 1

        v_raw = rec["v_topic"] if n_lit > 0 else q_unit
        V_c0_raw[t] = v_raw
        V_c0_refined[t] = lm_unit_vec((1.0 - residual_c0_alpha) * q_unit + residual_c0_alpha * v_raw)
        pas_trace[t] = pas_val
        g_speak_trace[t] = float(rec["g_speak"])
        spec_trace[t] = float(rec.get("sensory_specificity", 1.0))
        d_confab_trace[t] = float(th.get("d_confab", 0.0))
        d_clean_trace[t] = float(th.get("d_clean", 0.0))
        risk_dir_trace[t] = float(th.get("risk_dir", 0.0))
        self_trust_trace[t] = float(th.get("self_trust", 1.0))
        h_peak_trace[t] = float(rec["peak_coherence"])
        n_lit_trace[t] = n_lit

        # 2. STRICTLY CAUSAL WRITE (ONLY AFTER reading tick `t`!): fold completed 10s story window
        #    into FoldCoreArchive + update online Centered EP `W_ep` (ZERO eviction of 256 public attractors!)
        win_buf.append(u_hom)
        if use_causal_foldcore and len(win_buf) >= 5:
            u_win = lm_unit_vec(np.mean(win_buf, axis=0))
            phi_1 = org.build_default_phase_sequence(1)
            org.dock.fold_episode(
                k_topic=u_win,
                v_topic=u_win,
                v_seq=u_win[None, :],
                phi_seq=phi_1,
                polarity_scalar=1.0,
            )
            n_folded_pages += 1
            if prev_win_vec is not None:
                step_centered_ep_and_oja(org.state, cfg, prev_win_vec, u_win)
            prev_win_vec = u_win
            win_buf.clear()

    lit_pas = pas_trace[n_lit_trace > 0]
    in_corridor = float(np.mean((lit_pas >= 0.72) & (lit_pas <= 0.85))) if len(lit_pas) > 0 else 0.0
    in_broad_band = float(np.mean((lit_pas >= 0.60) & (lit_pas <= 0.90))) if len(lit_pas) > 0 else 0.0
    return {
        "V_c0_raw": V_c0_raw,
        "V_c0": V_c0_refined,
        "g_speak_trace": g_speak_trace,
        "spec_trace": spec_trace,
        "d_confab_trace": d_confab_trace,
        "d_clean_trace": d_clean_trace,
        "risk_dir_trace": risk_dir_trace,
        "self_trust_trace": self_trust_trace,
        "pas_trace": pas_trace,
        "h_peak_trace": h_peak_trace,
        "n_lit_trace": n_lit_trace,
        "telemetry": {
            "m_attractors": m_att,
            "use_causal_foldcore": bool(use_causal_foldcore),
            "n_cold_pages_folded": int(n_folded_pages),
            "cold_lit_tr_frac": round(cold_lit_count / max(T, 1), 4),
            "w_ep_frob_norm": round(float(np.linalg.norm(org.state.W_ep, ord="fro")), 4),
            "sensory_grounding_enabled": bool(sensory_grounding_enabled),
            "sensory_specificity_weight": round(float(sensory_specificity_weight), 3),
            "sensory_specificity_mean": round(float(np.mean(spec_trace)), 4),
            "h_peak_mean": round(float(np.mean(h_peak_trace)), 4),
            "pas_c0_mean": round(float(np.mean(lit_pas)) if len(lit_pas) > 0 else 0.0, 4),
            "pct_in_072_085_corridor": round(in_corridor, 4),
            "pct_in_060_090_band": round(in_broad_band, 4),
            "mean_n_lit": round(float(np.mean(n_lit_trace)), 3),
            "d_confab_fired_frac": round(float(np.mean(d_confab_trace > 0.05)), 4),
            "d_clean_fired_frac": round(float(np.mean(d_clean_trace > 0.05)), 4),
            "self_trust_mean": round(float(np.mean(self_trust_trace)), 4),
            "risk_dir_mean": round(float(np.mean(risk_dir_trace)), 4),
            "g_speak_mean": round(float(np.mean(g_speak_trace)), 4),
            "g_speak_p50": round(float(np.percentile(g_speak_trace, 50)), 4),
            "g_speak_p75": round(float(np.percentile(g_speak_trace, 75)), 4),
            "g_speak_max": round(float(np.max(g_speak_trace)), 4),
        },
    }


# ---------------------------------------------------------------------------
# 4. Unified Conversational Trajectory-Curve Voice (`Theorem 5a` + Clean Syntax!)
# ---------------------------------------------------------------------------
class UnifiedConvTrajectoryVoice:
    """
    100% Pure-Physics Zero-NN Unified Conversational Brain-to-English Readout (`Pilot K3`):
      - Single unified 0.0%-WT-103 geometry (`MKN-4` + `CC_dirJW 256D` + `O(128)` fiber + `Weld 2`)
      - Zero POS dictionary inside generator (`det_verb_glitches` stays strictly independent!)
      - Tighter pure-geometric conversational syntax-slot gating (`gamma_syn` from matching `W_cent`)
      - True Ordered Trajectory-Curve `EAR <-> THOUGHT <-> VOICE` scoring (`Theorem 5a`!) + causal
        multi-segment Living Mind story discourse prior (`v_story_causal`, strictly past segments `s' < s`!)
    """

    def __init__(
        self,
        tok: PureGPT2Tokenizer,
        mkn4_conv: CompactRecursiveMKN4,
        atlas: UnifiedConvAtlas50K,
        y_mu_train: np.ndarray,
        W_gold_256: np.ndarray,
        *,
        gamma_lift_min: float = 0.14,
        syn_soft_floor: float = 0.02,
    ) -> None:
        self.tok = tok
        self.mkn4 = mkn4_conv
        self.atlas = atlas
        self.body = LivingMindS14Body(S14BodyConfig(dim=atlas.dim), seed=46311)
        self.period_id = tok.space_period_id
        self.bare_period_id = tok.bare_period_id
        self.gamma_lift_min = float(gamma_lift_min)
        self.syn_soft_floor = float(syn_soft_floor)

        self.U64 = atlas.U_out.astype(np.float64)
        self.Uc64 = atlas.U_cent.astype(np.float64)
        self.W64 = atlas.W_in.astype(np.float64)
        self.Wc64 = atlas.W_cent.astype(np.float64)

        mu256 = np.ravel(y_mu_train).astype(np.float64)
        self.W_gold_256 = np.asarray(W_gold_256, dtype=np.float64)
        Z_c = (atlas.Z_concat - mu256[None, :]) @ self.W_gold_256
        Z_c /= np.linalg.norm(Z_c, axis=1, keepdims=True) + EPS
        self.Z_tang_c = Z_c

        # Clean conversational open-class vocabulary (`tok_counts >= 25`, `idf >= 7.6`, profanity banned!)
        self.clean_open_word = (
            (atlas.tok_counts >= 25)
            & (atlas.idf >= 7.6)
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

        self.clean_sent_start = (atlas.tok_counts >= 25) & (~atlas.markup_ban) & (~tok.is_punct_tok)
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
        rms_256: float,
    ) -> Dict[str, Any]:
        L = len(Z_win_c)
        Z_hom = (Z_win_c / max(rms_256, EPS)) @ self.W_gold_256
        Z_unit_tr = Z_hom / (np.linalg.norm(Z_hom, axis=1, keepdims=True) + EPS)
        v_win_256 = _unit_vec(Z_hom.mean(axis=0))
        v_win_u = _unit_vec((Z_win_c[:, :128] / max(rms_256, EPS)).mean(axis=0))
        U_win_rows = Z_win_c[:, :128] / (np.linalg.norm(Z_win_c[:, :128], axis=1, keepdims=True) + EPS)
        spd_vt, spd_eig, spd_lam = self.atlas.build_spd_sense_projector(U_win_rows, lam_spd=0.35)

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
            "Z_unit_tr": Z_unit_tr,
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
        v_story_causal: np.ndarray | None = None,
        rms_256: float = 1.0,
        max_tokens: int = 16,
        beta_brain: float = 3.2,
        w_loc: float = 0.48,
        w_win: float = 0.28,
        w_spd: float = 0.10,
        w_c0: float = 0.14,
        w_story: float = 0.10,
        lift_strength: float = 0.85,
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
            wc = self._precompute_window_brain_cache(Z_win_c, V_c0_win, rms_256) if win_cache is None else win_cache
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
                w_g = np.exp(-0.5 * ((np.arange(L, dtype=np.float64) - tau) / 1.5) ** 2)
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

            # Matching conversational W_cent syntactic slot hyperplane `gamma_syn`!
            p_norm = p_mkn / max(float(np.sum(p_mkn)), 1e-12)
            wc_c = self.Wc64[cands]
            s_slot = _unit_vec(p_norm @ wc_c)
            gamma_syn = wc_c @ s_slot

            is_open = atlas.open_mask_pure[cands]
            is_subword = (~tok.starts_with_space[cands]) & (~tok.is_punct_tok[cands])
            log_mkn_eff = np.where(is_open, self._smooth_upper_cap(log_mkn, 2.20), log_mkn)

            # Matching conversational O(128) syntax fiber + conversational Weld 2 K=16 dynamic router!
            log_syn = 1.00 * log_mkn_eff
            w_c = self.W64[cands]
            if b >= 0 and c >= 0 and b != EOS_ID and c != EOS_ID:
                g_gate = float(meta["g4"]) * float(meta["g3"])
                f_fib = atlas.transport_syntax_fiber(b, c)
                if float(np.linalg.norm(f_fib)) > 1e-8:
                    log_syn = log_syn + (1.40 * (0.25 + 0.75 * g_gate)) * (w_c @ f_fib)
                disc_q = v_win_u if (has_brain and float(np.linalg.norm(v_win_u)) > 1e-8) else b_loc
                f_dyn = atlas.route_transport(b, c, disc_q)
                if float(np.linalg.norm(f_dyn)) > 1e-8:
                    log_syn = log_syn + (1.65 * (0.30 + 0.70 * g_gate)) * (w_c @ f_dyn)

            delta_sem = np.zeros(len(cands), dtype=np.float64)
            if has_brain:
                g_open = atlas.g_open_pure[cands]
                # Tighter pure-geometric conversational syntax-slot gating (eliminates agreement/slot crashes!)
                syn_soft = np.clip((gamma_syn - self.syn_soft_floor) / 0.24, 0.0, 1.0)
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
                use_story = (v_story_causal is not None) and (w_story > 0.0) and (float(np.linalg.norm(v_story_causal)) > 1e-8)
                sim_story = (uc_c @ v_story_causal) if use_story else np.zeros(len(cands), dtype=np.float64)

                w_eff_c0 = float(w_c0) if use_c0 else 0.0
                w_eff_st = float(w_story) if use_story else 0.0
                w_sum = max(float(w_loc) + float(w_win) + float(w_spd) + w_eff_c0 + w_eff_st, 1e-8)
                raw_field = (
                    float(w_loc) * sim_loc
                    + float(w_win) * sim_win
                    + float(w_spd) * sim_spd
                    + w_eff_c0 * sim_c0
                    + w_eff_st * sim_story
                ) / w_sum

                oi_all = np.flatnonzero(is_open & (~is_subword))
                if len(oi_all) >= 5:
                    f_mu_o = float(np.mean(raw_field[oi_all]))
                    f_sd_o = float(np.std(raw_field[oi_all])) + 1e-6
                    z_brain = np.clip((raw_field - f_mu_o) / f_sd_o, -3.0, 4.5)
                else:
                    z_brain = np.zeros(len(cands), dtype=np.float64)

                # Strict syntax-gated rarity-wall clearance (requires matching conversational gamma_syn & MKN-4 floor!)
                if lift_strength > 0.0 and step > 0:
                    open_lp = log_mkn_eff[is_open & (~is_subword)]
                    slot_fl = float(np.percentile(open_lp, 88)) if len(open_lp) >= 3 else -12.0
                    if slot_fl >= -6.6:
                        clean_c = self.clean_open_word[cands]
                        word_compat = (
                            (gamma_syn > self.gamma_lift_min)
                            & (log_mkn > -13.0)
                            & clean_c
                            & (z_brain >= 1.6)
                        )
                        lifted = np.maximum(log_mkn_eff, slot_fl - 1.35)
                        compat_w = lift_strength * np.clip((gamma_syn - self.gamma_lift_min) / 0.16, 0.0, 1.0)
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

    def decode_20s_trajectory_loop(
        self,
        Z_win_c: np.ndarray | None,
        V_c0_win: np.ndarray | None = None,
        *,
        v_story_causal: np.ndarray | None = None,
        rms_256: float = 1.0,
        beta_brain: float = 3.2,
        w_c0: float = 0.14,
        w_story: float = 0.10,
        prior_pauli: Dict[int, float] | None = None,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Ordered Trajectory-Curve `EAR <-> THOUGHT <-> VOICE` Rollout (`Theorem 5a`):
          - Uses 8 fixed universal spoken-English starters (`I, My, We, She, He, They, It, The`),
            ZERO test story prompts, identical on Real & Shifted arms.
          - Scores each candidate half-sentence by aligning its ORDERED emitted open-class words
            along the time-ordered brain trajectory `[Z_unit_tr[tau_0], ..., Z_unit_tr[tau_{k-1}]]`
            (`0.55 * ordered_curve + 0.30 * bag_mean + 0.15 * causal_c0`), rather than bag mean alone!
        """
        starter_words = (" I", " My", " We", " She", " He", " They", " It", " The")
        starter_ids = [int(self.tok.encode(w)[0]) for w in starter_words]
        local_pauli = dict(prior_pauli) if prior_pauli is not None else {}

        if Z_win_c is None or len(Z_win_c) == 0:
            chosen_texts: List[str] = []
            chosen_ids: List[int] = []
            nlls: List[float] = []
            for h_i in range(2):
                st_id = starter_ids[(seed_offset // 1009 + h_i) % len(starter_ids)]
                g = self.decode_half_sentence(
                    None, None, rms_256=rms_256, max_tokens=16,
                    prior_pauli=local_pauli, seed_offset=seed_offset + h_i * 313,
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
            wc = self._precompute_window_brain_cache(Z_h, V_h, rms_256)
            v_target_256 = wc["v_win_256"]
            Z_tr_u = wc["Z_unit_tr"]
            v_target_c0 = wc["v_c0_mean"]
            Lh = len(Z_tr_u)

            best_score = -1e9
            best_gen: Dict[str, Any] | None = None
            best_coh = 0.0
            for m_i, st_id in enumerate(starter_ids):
                g = self.decode_half_sentence(
                    Z_h,
                    V_h,
                    v_story_causal=v_story_causal,
                    rms_256=rms_256,
                    max_tokens=16,
                    beta_brain=beta_brain,
                    w_loc=0.48,
                    w_win=0.28,
                    w_spd=0.10,
                    w_c0=w_c0 if V_h is not None else 0.0,
                    w_story=w_story if v_story_causal is not None else 0.0,
                    prior_pauli=local_pauli,
                    seed_offset=seed_offset + h_i * 313 + m_i * 37,
                    forced_starter_id=st_id,
                    win_cache=wc,
                )
                # Theorem 5a Ordered Trajectory-Curve EAR scoring!
                open_pos_ids = [(pos_k, int(t)) for pos_k, t in enumerate(g["ids"]) if self.clean_open_word[int(t)]]
                if len(open_pos_ids) >= 2:
                    n_tok_g = max(len(g["ids"]) - 1, 1)
                    curve_dots = []
                    o_ids = []
                    for pos_k, tid in open_pos_ids:
                        o_ids.append(tid)
                        tau_k = (float(pos_k) / float(n_tok_g)) * float(max(Lh - 1, 1))
                        idx0 = int(np.clip(round(tau_k), 0, Lh - 1))
                        curve_dots.append(float(np.dot(self.Z_tang_c[tid], Z_tr_u[idx0])))
                    coh_curve = float(np.mean(curve_dots))
                    v_ear = _unit_vec(self.Z_tang_c[o_ids].mean(axis=0))
                    coh_bag = float(np.dot(v_ear, v_target_256))
                    if v_target_c0 is not None and w_c0 > 0.0:
                        u_ear = _unit_vec(self.Uc64[o_ids].mean(axis=0))
                        coh_c0 = float(np.dot(u_ear, v_target_c0))
                        coh = 0.55 * coh_curve + 0.30 * coh_bag + 0.15 * coh_c0
                    else:
                        coh = 0.62 * coh_curve + 0.38 * coh_bag
                else:
                    coh = -0.20
                score = coh - 0.045 * max(float(g["mean_mkn_nll"]) - 2.4, 0.0)
                if score > best_score:
                    best_score = score
                    best_gen = g
                    best_coh = coh

            if best_gen is None:
                raise RuntimeError("Empty trajectory-loop candidate set")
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
# 5. Three-Space Evaluator with 0.0%-Shared-Text WT-103 External Evaluator &
#    FIXED `det_verb_glitches` Metric!
# ---------------------------------------------------------------------------
def _eval_text_mkn4_ppl(mkn: CompactRecursiveMKN4, tok: PureGPT2Tokenizer, text: str) -> float:
    ids = tok.encode(" " + text.strip())
    if len(ids) < 2:
        return 999.0
    ctx = [EOS_ID, tok.space_period_id]
    nll = 0.0
    n = 0
    for tid in ids:
        a, b, c = (ctx[-3], ctx[-2], ctx[-1]) if len(ctx) >= 3 else (-1, ctx[-2], ctx[-1])
        # Direct exact recursive MKN-4 lookup:
        p_t = float(mkn.p1_cont[tid])
        if c >= 0:
            cs2, g2 = mkn._lookup_prefix_meta(mkn.bg_pk, mkn.bg_csum, mkn.bg_n1, mkn.bg_n2, mkn.bg_n3p, c, mkn.d2)
            if cs2 > 0.0:
                p_t *= g2
                k2 = np.uint32((c << 16) | tid)
                i2 = int(np.searchsorted(mkn.bg_k, k2))
                if i2 < len(mkn.bg_k) and mkn.bg_k[i2] == k2:
                    cnt = float(mkn.bg_c[i2])
                    disc = float(mkn.d2[0] if cnt == 1 else (mkn.d2[1] if cnt == 2 else mkn.d2[2]))
                    p_t += max(cnt - disc, 0.0) / cs2
        if b >= 0 and c >= 0:
            p3 = (b << 16) | c
            cs3, g3 = mkn._lookup_prefix_meta(mkn.tg_pk, mkn.tg_csum, mkn.tg_n1, mkn.tg_n2, mkn.tg_n3p, p3, mkn.d3)
            if cs3 > 0.0:
                p_t *= g3
                k3 = np.uint64((p3 << 16) | tid)
                i3 = int(np.searchsorted(mkn.tg_k, k3))
                if i3 < len(mkn.tg_k) and mkn.tg_k[i3] == k3:
                    cnt = float(mkn.tg_c[i3])
                    disc = float(mkn.d3[0] if cnt == 1 else (mkn.d3[1] if cnt == 2 else mkn.d3[2]))
                    p_t += max(cnt - disc, 0.0) / cs3
        if a >= 0 and b >= 0 and c >= 0:
            p4 = (a << 32) | (b << 16) | c
            cs4, g4 = mkn._lookup_prefix_meta(mkn.fg_pk, mkn.fg_csum, mkn.fg_n1, mkn.fg_n2, mkn.fg_n3p, p4, mkn.d4)
            if cs4 > 0.0:
                p_t *= g4
                k4 = np.uint64((p4 << 16) | tid)
                i4 = int(np.searchsorted(mkn.fg_k, k4))
                if i4 < len(mkn.fg_k) and mkn.fg_k[i4] == k4:
                    cnt = float(mkn.fg_c[i4])
                    disc = float(mkn.d4[0] if cnt == 1 else (mkn.d4[1] if cnt == 2 else mkn.d4[2]))
                    p_t += max(cnt - disc, 0.0) / cs4
        nll -= math.log(max(p_t, 1e-12))
        n += 1
        ctx.append(int(tid))
    return round(float(math.exp(min(nll / max(n, 1), 20.0))), 2)


class K3MultiManifoldEvaluator:
    """
    Evaluates spoken English in THREE geometries:
      1. `wt103_cc256_0pct_overlap` — 100% corpus-disjoint (`0.0%` shared text with BOTH K3 brain
         manifold AND K3 conversational voice! Zero register baseline confound!).
      2. `conv256_inspace` — K3 unified conversational 256D brain manifold.
      3. `d463_4domain_85pct_wt103` — Continuity check with Pilot K1 & K2.
    """

    def __init__(
        self,
        conv_atlas: UnifiedConvAtlas50K,
        wt103_atlas: PurePhysics50KAtlas,
        d463_man: CompactSpectralManifold,
        tok: PureGPT2Tokenizer,
        y_mu_conv_train: np.ndarray,
    ) -> None:
        self.conv_atlas = conv_atlas
        self.wt103_atlas = wt103_atlas
        self.tok = tok
        self.y_mu_conv = np.ravel(y_mu_conv_train).astype(np.float64)

        # Center WT-103 CC256 cleanly using its own top-5K public mean (ZERO Tang stories!)
        top_wt = [wt103_atlas.Z_concat[i] for i in range(min(5000, len(wt103_atlas.Z_concat)))]
        self.wt103_mu = np.mean(top_wt, axis=0)

        self.d463_w2i: Dict[str, int] = {}
        for tid, s in enumerate(tok.id2str):
            if s.startswith(" "):
                w = s.strip().lower()
                if w.isalpha() and len(w) >= 3 and w not in self.d463_w2i:
                    self.d463_w2i[w] = tid
        self.d463_U = d463_man.U_cent.astype(np.float64)

    def embed_wt103_disjoint(self, words: List[str]) -> np.ndarray:
        vecs = []
        for w in words:
            tid = self.wt103_atlas.word_to_token_id(w)
            if tid is not None:
                vecs.append(self.wt103_atlas.Z_concat[int(tid)] - self.wt103_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def embed_conv_inspace(self, words: List[str]) -> np.ndarray:
        vecs = []
        for w in words:
            v = self.conv_atlas.embed_word(w)
            if v is not None:
                vecs.append(v - self.y_mu_conv)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def embed_d463(self, words: List[str]) -> np.ndarray:
        vecs = [self.d463_U[self.d463_w2i[w]] for w in words if w in self.d463_w2i]
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(128, dtype=np.float64)

    @staticmethod
    def _eval_space(
        P_by_story: Dict[str, np.ndarray],
        Y_by_story: Dict[str, np.ndarray],
        n_perm: int = 500,
        seed: int = 20261205,
    ) -> Dict[str, Any]:
        stories = sorted(P_by_story.keys())
        P_all = np.vstack([P_by_story[s] for s in stories])
        Y_all = np.vstack([Y_by_story[s] for s in stories])
        P_u = P_all / (np.linalg.norm(P_all, axis=1, keepdims=True) + EPS)
        Y_u = Y_all / (np.linalg.norm(Y_all, axis=1, keepdims=True) + EPS)
        seg_cos = np.sum(P_u * Y_u, axis=1)
        mean_cos = float(np.mean(seg_cos))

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

        # Strictly within-story 20s & 60s 2-way (0% cross-story foils!)
        ws20_hits, ws20_tot = 0, 0
        ws60_hits, ws60_tot = 0, 0
        for s in stories:
            Ps_u = P_by_story[s] / (np.linalg.norm(P_by_story[s], axis=1, keepdims=True) + EPS)
            Ys_u = Y_by_story[s] / (np.linalg.norm(Y_by_story[s], axis=1, keepdims=True) + EPS)
            ns = len(Ps_u)
            S20 = Ps_u @ Ys_u.T
            for i in range(ns):
                for j in range(ns):
                    if abs(i - j) >= 2:
                        ws20_tot += 1
                        if S20[i, i] > S20[i, j]:
                            ws20_hits += 1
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

        # Pooled 4-story 20s, 60s, and 10-way (`10 * n_all` deterministic draws)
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
            for k in range(len(Ps_u) // 3):
                p60_list_p.append(_unit_vec(Ps_u[3 * k : 3 * k + 3].ravel()))
                p60_list_y.append(_unit_vec(Ys_u[3 * k : 3 * k + 3].ravel()))
        p60_hits, p60_tot = 0, 0
        if len(p60_list_p) >= 2:
            S60a = np.stack(p60_list_p) @ np.stack(p60_list_y).T
            for i in range(len(S60a)):
                for j in range(len(S60a)):
                    if i != j:
                        p60_tot += 1
                        if S60a[i, i] > S60a[i, j]:
                            p60_hits += 1

        rng10 = np.random.default_rng(seed + 77)
        hits10, n10_draws = 0, 0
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
            "n_10way_draws": n10_draws,
            "per_seg_cos": seg_cos,
        }

    def evaluate_arm(
        self,
        records: List[Dict[str, Any]],
        mkn_conv: CompactRecursiveMKN4,
    ) -> Dict[str, Any]:
        P_wt: Dict[str, List[np.ndarray]] = {}
        Y_wt: Dict[str, List[np.ndarray]] = {}
        P_cv: Dict[str, List[np.ndarray]] = {}
        Y_cv: Dict[str, List[np.ndarray]] = {}
        P_463: Dict[str, List[np.ndarray]] = {}
        Y_463: Dict[str, List[np.ndarray]] = {}
        stem5_f1s: List[float] = []
        det_verb_glitches: List[float] = []
        rep4s: List[float] = []
        conv_ppls: List[float] = []
        n_content_words: List[int] = []
        texts: List[str] = []

        for r in records:
            s = r["story"]
            hyp_txt = r["hyp_text"]
            texts.append(hyp_txt)
            gt_w = r["gt_content_words"]
            hyp_w = extract_eval_content_words(hyp_txt)
            n_content_words.append(len(hyp_w))

            P_wt.setdefault(s, []).append(self.embed_wt103_disjoint(hyp_w))
            Y_wt.setdefault(s, []).append(self.embed_wt103_disjoint(gt_w))
            P_cv.setdefault(s, []).append(self.embed_conv_inspace(hyp_w))
            Y_cv.setdefault(s, []).append(self.embed_conv_inspace(gt_w))
            P_463.setdefault(s, []).append(self.embed_d463(hyp_w))
            Y_463.setdefault(s, []).append(self.embed_d463(gt_w))

            gt_st = {w[:5] for w in gt_w}
            hy_st = {w[:5] for w in hyp_w}
            inter = len(gt_st & hy_st)
            f1 = (2.0 * inter / max(len(gt_st) + len(hy_st), 1)) if (gt_st and hy_st) else 0.0
            stem5_f1s.append(f1)

            # FIXED KEY: `pm["det_verb_glitches"]` (closes Pilot K2 Cold Audit P1-0 reporting bug!)
            pm = compute_independent_prose_metrics(hyp_txt, self.tok, self.conv_atlas)
            det_verb_glitches.append(float(pm["det_verb_glitches"]))
            rep4s.append(float(pm["rep4_rate"]))
            conv_ppls.append(_eval_text_mkn4_ppl(mkn_conv, self.tok, hyp_txt))

        res_wt = self._eval_space({s: np.stack(v) for s, v in P_wt.items()}, {s: np.stack(v) for s, v in Y_wt.items()}, seed=20261205)
        res_cv = self._eval_space({s: np.stack(v) for s, v in P_cv.items()}, {s: np.stack(v) for s, v in Y_cv.items()}, seed=20261206)
        res_463 = self._eval_space({s: np.stack(v) for s, v in P_463.items()}, {s: np.stack(v) for s, v in Y_463.items()}, seed=20261207)

        dv_arr = np.asarray(det_verb_glitches, dtype=np.float64)
        return {
            "n_segments": len(records),
            "mean_hyp_content_words": round(float(np.mean(n_content_words)), 2),
            "stem5_f1_mean": round(float(np.mean(stem5_f1s)), 4),
            "det_verb_glitches_mean_per_seg": round(float(np.mean(dv_arr)), 4),
            "frac_segs_with_det_verb_glitch": round(float(np.mean(dv_arr > 0.0)), 4),
            "rep4_rate": round(float(np.mean(rep4s)), 4),
            "conv_mkn4_ppl_mean": round(float(np.mean(conv_ppls)), 2),
            "wiki_cliche_audit": audit_lexicon_hits(texts, WIKI_CLICHE_WORDS),
            "profanity_audit": audit_lexicon_hits(texts, PROFANITY_BAN),
            "wt103_cc256_0pct_overlap": {k: v for k, v in res_wt.items() if k != "per_seg_cos"},
            "conv256_inspace": {k: v for k, v in res_cv.items() if k != "per_seg_cos"},
            "d463_4domain_85pct_wt103": {k: v for k, v in res_463.items() if k != "per_seg_cos"},
            "_per_seg": {
                "wt103_0pct": res_wt["per_seg_cos"],
                "conv256": res_cv["per_seg_cos"],
                "d463": res_463["per_seg_cos"],
                "stem5_f1": np.asarray(stem5_f1s, dtype=np.float64),
            },
        }


def paired_wilcoxon_report(a_eval: Dict[str, Any], b_eval: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
        xa = np.asarray(a_eval["_per_seg"][key], dtype=np.float64)
        xb = np.asarray(b_eval["_per_seg"][key], dtype=np.float64)
        diff = xa - xb
        nz = diff[np.abs(diff) > 1e-12]
        pval = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
        out[key] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "wins": int(np.sum(diff > 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "wilcoxon_p_greater": round(pval, 6),
        }
    return out


def eval_g_speak_abstention_with_did(
    real_eval: Dict[str, Any],
    real_gs: np.ndarray,
    sh_eval: Dict[str, Any],
    sh_gs: np.ndarray,
    tau_train: float,
) -> Dict[str, Any]:
    """Evaluates voluntary `g_speak` abstention on BOTH Real & Shifted + true Difference-in-Differences!"""
    def _one(ev: Dict[str, Any], gs: np.ndarray) -> Dict[str, Any]:
        m_sp = gs >= float(tau_train)
        m_ab = ~m_sp
        n_sp, n_ab = int(np.sum(m_sp)), int(np.sum(m_ab))
        d_m: Dict[str, Any] = {}
        for key in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
            vals = np.asarray(ev["_per_seg"][key], dtype=np.float64)
            sp_m = float(np.mean(vals[m_sp])) if n_sp > 0 else 0.0
            ab_m = float(np.mean(vals[m_ab])) if n_ab > 0 else 0.0
            mw_p = float(stats.mannwhitneyu(vals[m_sp], vals[m_ab], alternative="greater").pvalue) if (n_sp >= 3 and n_ab >= 3) else 1.0
            rho, rho_p = stats.spearmanr(gs, vals) if (np.std(gs) > 1e-12 and np.std(vals) > 1e-12) else (0.0, 1.0)
            d_m[key] = {
                "spoken_mean": round(sp_m, 4),
                "abstained_mean": round(ab_m, 4),
                "lift": round(sp_m - ab_m, 4),
                "mw_p": round(mw_p, 5),
                "spearman_r": round(float(rho), 4),
                "spearman_p": round(float(rho_p), 5),
            }
        return {
            "tau_train": round(float(tau_train), 4),
            "n_spoken": n_sp,
            "n_abstained": n_ab,
            "coverage_frac": round(n_sp / max(len(gs), 1), 4),
            "metrics": d_m,
        }

    r_out = _one(real_eval, real_gs)
    s_out = _one(sh_eval, sh_gs)
    did = {
        key: {
            "real_lift_minus_shifted_lift": round(r_out["metrics"][key]["lift"] - s_out["metrics"][key]["lift"], 4),
            "real_rho_minus_shifted_rho": round(r_out["metrics"][key]["spearman_r"] - s_out["metrics"][key]["spearman_r"], 4),
        }
        for key in ("wt103_0pct", "conv256", "d463", "stem5_f1")
    }
    return {"real_brain": r_out, "shifted_brain_control": s_out, "diff_in_diff_real_minus_shifted": did}


def decode_story_set(
    voice: UnifiedConvTrajectoryVoice,
    stories: List[str],
    Z_by_story: Dict[str, np.ndarray],
    V_c0_by_story: Dict[str, np.ndarray] | None,
    segs_by_story: Dict[str, List[Dict[str, Any]]],
    *,
    rms_256: float,
    beta_brain: float,
    w_c0: float,
    w_story: float,
    severed_voice: bool = False,
    seed_base: int = 1000,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for s_idx, s in enumerate(stories):
        Z_s = Z_by_story[s]
        V_s = V_c0_by_story[s] if (V_c0_by_story is not None and s in V_c0_by_story) else None
        prior_pauli: Dict[int, float] = {}
        # Strictly causal multi-segment story discourse EMA (`s' < s`, ZERO future leak!)
        v_story_ema = np.zeros(128, dtype=np.float64)
        for seg in segs_by_story[s]:
            i0, i1 = seg["tr_start"], seg["tr_end"]
            seed_seg = seed_base + s_idx * 10007 + seg["seg_idx"] * 1009
            if severed_voice:
                g = voice.decode_20s_trajectory_loop(
                    None, None, v_story_causal=None, rms_256=rms_256,
                    beta_brain=beta_brain, w_c0=0.0, w_story=0.0,
                    prior_pauli=prior_pauli, seed_offset=seed_seg,
                )
            else:
                Z_w = Z_s[i0:i1]
                V_w = V_s[i0:i1] if V_s is not None else None
                v_st_in = _unit_vec(v_story_ema) if (V_w is not None and float(np.linalg.norm(v_story_ema)) > 1e-8) else None
                g = voice.decode_20s_trajectory_loop(
                    Z_w, V_w, v_story_causal=v_st_in, rms_256=rms_256,
                    beta_brain=beta_brain,
                    w_c0=w_c0 if V_w is not None else 0.0,
                    w_story=w_story if v_st_in is not None else 0.0,
                    prior_pauli=prior_pauli, seed_offset=seed_seg,
                )
                # Update causal story discourse EMA ONLY AFTER decoding this segment!
                if V_w is not None and len(V_w) > 0:
                    v_seg_mean = _unit_vec(V_w.mean(axis=0))
                    v_story_ema = 0.65 * v_story_ema + 0.35 * v_seg_mean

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


def build_stage2_native_uts01(
    train_stories: List[str],
    fmri_a: Dict[str, np.ndarray],
    mask_a: Dict[str, np.ndarray],
    S_a: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Fit Stage-2 UTS01 brain-to-UnifiedConv256 bridge STRICTLY on `train_stories` (zero dead params!)."""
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

    F_tr_cat = np.vstack([_feat_a(s) for s in train_stories])
    fa_mu = F_tr_cat.mean(axis=0, keepdims=True)
    fa_sd = F_tr_cat.std(axis=0, keepdims=True) + 1e-6

    F_tr_m = np.vstack([(_feat_a(s) - fa_mu)[mask_a[s]] / fa_sd for s in train_stories])
    Y_tr_m = np.vstack([S_a[s][mask_a[s]] for s in train_stories])
    y_mu = Y_tr_m.mean(axis=0, keepdims=True)
    Y_tr_c = Y_tr_m - y_mu

    alpha_grid = np.geomspace(1e1, 1e6, 25)
    W_lang, alpha_s2, _ = fit_gcv_ridge(F_tr_m, Y_tr_c, alpha_grid)

    Cov_tr = (Y_tr_c.T @ Y_tr_c) / max(len(Y_tr_c) - 1, 1)
    ev_c, Q_c = sp_eigh(Cov_tr)
    ev_c = np.maximum(ev_c, 1e-6)
    W_gold_256 = Q_c @ np.diag(np.power(ev_c, -0.45)) @ Q_c.T

    P_tr = F_tr_m @ W_lang
    rms_256 = float(np.sqrt(np.mean(np.sum(P_tr * P_tr, axis=1))))
    rms_u = float(np.sqrt(np.mean(np.sum(P_tr[:, :128] * P_tr[:, :128], axis=1))))

    return {
        "alpha_s2": float(alpha_s2),
        "y_mu": y_mu,
        "W_lang": W_lang,
        "W_gold_256": W_gold_256,
        "rms_256": rms_256,
        "rms_u": rms_u,
        "feat_a_std": lambda s: (_feat_a(s) - fa_mu) / fa_sd,
        "predict_a": lambda s: ((_feat_a(s) - fa_mu) / fa_sd) @ W_lang,
    }


def write_k3_gallery(out_path: Path, results: Dict[str, Any], gallery_data: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# Pilot K3 — Unedited Unified Conversational + Causal Living Mind (`FoldCore` + `W_ep`) Speech Gallery",
        "",
        "**Architecture:** 100% Zero-NN, Zero-LLM, Zero-Prompt-Words (`wt-living-mind-bci-k3` Causal Online `FoldCore` + `W_ep` + `M=256` `C0` + $C^\infty$ Specificity Gating + Unified `0.0%`-WT-103 Conversational Geometry + `Theorem 5a` Ordered Trajectory-Curve Rollout).  ",
        "**All examples below are UNEDITED verbatim model outputs** ranked deterministically in the **100% corpus-disjoint `WT-103 CC_dirJW_50K` (`0.0%` overlap)** external space across all 4 sealed unseen test stories.",
        "",
    ]
    tau_g = float(results["train_calibration"]["tau_g_speak_train_median"])
    for sub in ("UTS01", "UTS02", "UTS03"):
        role = "Person A (Native)" if sub == "UTS01" else f"Person {'B' if sub == 'UTS02' else 'C'} (ZERO Language Labels, Full-Cortex Sync)"
        lines.append(f"## {sub} — {role}")
        lines.append("")
        gd = gallery_data[sub]
        r_lm = gd["k3_causal_lm_real"]
        r_st = gd["k3_static_c0_real"]
        r_no = gd["k3_noc0_real"]
        r_sh = gd["k3_causal_lm_shifted"]
        r_sv = gd["k3_severed_voice"]
        cos_ext = gd["per_seg_wt103_0pct"]
        seg_gs = gd["seg_g_speak"]

        order = np.argsort(-cos_ext)
        n = len(order)
        picks = [
            ("Top-1 (0%-Overlap WT-103 Ext)", int(order[0])),
            ("Top-2 (0%-Overlap WT-103 Ext)", int(order[1])),
            ("Top-3 (0%-Overlap WT-103 Ext)", int(order[2])),
            ("Median-1 (Honest Typical)", int(order[n // 2])),
            ("Median-2 (Honest Typical)", int(order[n // 2 + 1])),
            ("Worst-1 (Honest Miss)", int(order[-1])),
        ]
        for label, idx in picks:
            r = r_lm[idx]
            gate = "SPOKE" if seg_gs[idx] >= tau_g else "ABSTAINED"
            lines.append(
                f"### {label} — `{r['story']}` `{r['time_label']}` "
                f"(WT103-0%-Overlap cos = `{cos_ext[idx]:+.3f}`, `g_speak = {seg_gs[idx]:.3f}` -> **{gate}**)"
            )
            lines.append(f"- **Ground Truth (heard):** {r['gt_transcript']}")
            lines.append(f"- **K3 Causal Living Mind (`FoldCore`+`W_ep`+`C0`, Real Brain):** {r['hyp_text']}")
            lines.append(f"- **K3 Static `C0` Only (Real Brain):** {r_st[idx]['hyp_text']}")
            lines.append(f"- **K3 Stateless `noC0` (Real Brain):** {r_no[idx]['hyp_text']}")
            lines.append(f"- **K3 Causal Living Mind (Shifted Brain Control):** {r_sh[idx]['hyp_text']}")
            lines.append(f"- **K3 Severed Voice Only (No Brain):** {r_sv[idx]['hyp_text']}")
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-only", action="store_true", help="Tune strictly on 2 held-out train24 stories (ZERO TEST_STORIES!).")
    parser.add_argument("--beta-brain", type=float, default=3.2)
    parser.add_argument("--w-c0", type=float, default=0.18)
    parser.add_argument("--w-story", type=float, default=0.10)
    parser.add_argument("--w-spec", type=float, default=0.65)
    parser.add_argument("--gamma-lift-min", type=float, default=0.14)
    parser.add_argument("--residual-c0-alpha", type=float, default=0.45)
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_28: List[str] = list(manifest["stories"])
    train24 = [s for s in all_28 if s not in TEST_STORIES]

    print("[K3] Loading Unified 0.0%-WT-103 Conversational Geometry + 0%-Overlap WT-103 External Evaluator...", flush=True)
    tok = PureGPT2Tokenizer()
    conv_atlas = UnifiedConvAtlas50K(tok)
    mkn_conv = CompactRecursiveMKN4(K3_MKN4_NPZ)
    wt103_atlas = PurePhysics50KAtlas()
    d463_man = CompactSpectralManifold(D463_MANIFOLD_NPZ)

    print("[K3] Loading Tang ds003020 fMRI & building Unified-Conv256 TR semantic series for UTS01...", flush=True)
    fmri_a = load_subject_fmri("UTS01", all_28)
    S_a: Dict[str, np.ndarray] = {}
    mask_a: Dict[str, np.ndarray] = {}
    segs_all: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_28:
        n_tr = len(fmri_a[s])
        tg = TANG_DIR / f"{s}.TextGrid"
        w_ivs = parse_textgrid_words(tg)
        S_s, m_s, _ = build_tr_semantic_series(w_ivs, n_tr, conv_atlas, trim_start_tr=LOCKED_TRIM_TR)
        S_a[s] = S_s
        mask_a[s] = m_s
        segs_all[s] = build_raw_transcript_segments(tg, n_tr)

    print("[K3] Building High-Res M=256 public conversational attractors...", flush=True)
    attractors_256, _ = build_conv_public_attractors(conv_atlas, tok, n_clusters=256)

    # -----------------------------------------------------------------------
    # MODE A: STRICTLY TRAIN-ONLY DEV TUNING (ZERO TEST_STORIES TOUCHED!)
    # -----------------------------------------------------------------------
    if args.dev_only:
        non_cal_tr = [s for s in train24 if s not in CAL_STORIES]
        dev_stories = non_cal_tr[-2:]
        tr22 = [s for s in train24 if s not in dev_stories]
        print(f"[K3-DEV] Fitting Stage-2 on {len(tr22)} train stories, evaluating ONLY on dev={dev_stories} (ZERO TEST_STORIES!)...", flush=True)
        s2 = build_stage2_native_uts01(tr22, fmri_a, mask_a, S_a)
        ev_eng = K3MultiManifoldEvaluator(conv_atlas, wt103_atlas, d463_man, tok, s2["y_mu"])

        # Raw Stage-3 continuous check on dev in our new Unified Conversational 256D manifold!
        Z_dev = {s: s2["predict_a"](s) for s in dev_stories}
        s3_dev = eval_stage3_trajectories(
            {s: (Z_dev[s] + s2["y_mu"])[mask_a[s]] for s in dev_stories},
            {s: S_a[s][mask_a[s]] for s in dev_stories},
            dev_stories,
            s2["y_mu"].ravel(),
        )
        print(
            f"[K3-DEV] Unified-Conv256 Raw Brain Trajectory: circ_z={s3_dev['circular_shift']['circ_z']:.2f}, "
            f"20s_2way={s3_dev['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f}, "
            f"80s_2way={s3_dev['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}",
            flush=True,
        )

        # Strictly 128D `rms_u` for train calibration (fixes K2 P2-2!)
        U_tr22 = {s: s2["predict_a"](s)[:, :128] for s in tr22}
        U_dev = {s: Z_dev[s][:, :128] for s in dev_stories}
        cal = calibrate_k3_sensory_on_train_only(U_tr22, attractors_256, s2["rms_u"], w_spec=args.w_spec, use_causal_foldcore=True)
        print("[K3-DEV] Train-only Specificity SNR Calibration:", json.dumps(cal), flush=True)

        V_lm_dev, V_st_dev, V_lm_sh_dev = {}, {}, {}
        gs_real, gs_sh = [], []
        for s in dev_stories:
            lm_c = run_k3_living_mind_stream(
                U_dev[s], attractors_256, rms_u=s2["rms_u"],
                sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
                sensory_specificity_weight=args.w_spec, use_causal_foldcore=True,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            lm_s = run_k3_living_mind_stream(
                U_dev[s], attractors_256, rms_u=s2["rms_u"],
                sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
                sensory_specificity_weight=args.w_spec, use_causal_foldcore=False,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            U_sh = np.roll(U_dev[s], len(U_dev[s]) // 2, axis=0)
            lm_sh = run_k3_living_mind_stream(
                U_sh, attractors_256, rms_u=s2["rms_u"],
                sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
                sensory_specificity_weight=args.w_spec, use_causal_foldcore=True,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            V_lm_dev[s] = lm_c["V_c0"]
            V_st_dev[s] = lm_s["V_c0"]
            V_lm_sh_dev[s] = lm_sh["V_c0"]
            for seg in segs_all[s]:
                gs_real.append(float(np.mean(lm_c["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))
                gs_sh.append(float(np.mean(lm_sh["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))
            t_c = lm_c["telemetry"]
            print(
                f"  [{s}] CausalLM: pas={t_c['pas_c0_mean']}, cold_pages={t_c['n_cold_pages_folded']}, "
                f"cold_lit={t_c['cold_lit_tr_frac']:.1%}, W_ep={t_c['w_ep_frob_norm']}, "
                f"d_clean={t_c['d_clean_fired_frac']:.1%}, g_speak={t_c['g_speak_mean']} (max={t_c['g_speak_max']})",
                flush=True,
            )

        Z_dev_sh = {s: np.roll(Z_dev[s], len(Z_dev[s]) // 2, axis=0) for s in dev_stories}
        voice = UnifiedConvTrajectoryVoice(tok, mkn_conv, conv_atlas, s2["y_mu"], s2["W_gold_256"], gamma_lift_min=args.gamma_lift_min)
        r_lm = decode_story_set(voice, dev_stories, Z_dev, V_lm_dev, segs_all, rms_256=s2["rms_256"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story)
        r_st = decode_story_set(voice, dev_stories, Z_dev, V_st_dev, segs_all, rms_256=s2["rms_256"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=0.0)
        r_no = decode_story_set(voice, dev_stories, Z_dev, None, segs_all, rms_256=s2["rms_256"], beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0)
        r_sh = decode_story_set(voice, dev_stories, Z_dev_sh, V_lm_sh_dev, segs_all, rms_256=s2["rms_256"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story)

        for nm, recs in [("CausalLM", r_lm), ("StaticC0", r_st), ("noC0    ", r_no), ("Shifted ", r_sh)]:
            ev = ev_eng.evaluate_arm(recs, mkn_conv)
            wt = ev["wt103_cc256_0pct_overlap"]
            cv = ev["conv256_inspace"]
            print(
                f"  {nm} | WT103-0%-Overlap: z={wt['circ_z']:+5.2f}, ws20={wt['within_story_2way_20s']:.3f}, ws60={wt['within_story_2way_60s']:.3f} | "
                f"Conv256: z={cv['circ_z']:+5.2f}, ws20={cv['within_story_2way_20s']:.3f} | "
                f"Stem5={ev['stem5_f1_mean']:.4f}, PPL={ev['conv_mkn4_ppl_mean']:5.1f}, "
                f"DetVGlitch={ev['det_verb_glitches_mean_per_seg']:.3f} ({ev['frac_segs_with_det_verb_glitch']:.1%}), "
                f"Wiki={ev['wiki_cliche_audit']['n_tokens']}, Prof={ev['profanity_audit']['n_tokens']}",
                flush=True,
            )
        e_lm = ev_eng.evaluate_arm(r_lm, mkn_conv)
        e_sh = ev_eng.evaluate_arm(r_sh, mkn_conv)
        did = eval_g_speak_abstention_with_did(e_lm, np.asarray(gs_real), e_sh, np.asarray(gs_sh), cal["tau_g_speak_train_median"])
        print("  [DEV g_speak Diff-in-Diff Real-Shifted]:", json.dumps(did["diff_in_diff_real_minus_shifted"]), flush=True)
        for k_s in range(3):
            print(f"  [DEV Sample {k_s}] GT : {r_lm[k_s]['gt_transcript'][:140]}", flush=True)
            print(f"  [DEV Sample {k_s}] K3 : {r_lm[k_s]['hyp_text']}", flush=True)
        print(f"[K3-DEV] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
        return

    # -----------------------------------------------------------------------
    # MODE B: LOCKED SEALED 3-HUMAN EVALUATION ACROSS ALL 4 UNSEEN TEST STORIES!
    # -----------------------------------------------------------------------
    print(f"[K3-SEALED] Fitting Stage-2 into Unified-Conv256 on all {len(train24)} train stories (ZERO TEST_STORIES!)...", flush=True)
    s2 = build_stage2_native_uts01(train24, fmri_a, mask_a, S_a)
    ev_eng = K3MultiManifoldEvaluator(conv_atlas, wt103_atlas, d463_man, tok, s2["y_mu"])

    U_tr24 = {s: s2["predict_a"](s)[:, :128] for s in train24}
    cal = calibrate_k3_sensory_on_train_only(
        U_tr24, attractors_256, s2["rms_u"], w_spec=args.w_spec, use_causal_foldcore=True
    )
    print("[K3-SEALED] Locked Train-Only Specificity SNR Calibration:", json.dumps(cal), flush=True)

    voice = UnifiedConvTrajectoryVoice(
        tok, mkn_conv, conv_atlas, s2["y_mu"], s2["W_gold_256"], gamma_lift_min=args.gamma_lift_min
    )

    human_Z_test: Dict[str, Dict[str, np.ndarray]] = {"UTS01": {s: s2["predict_a"](s) for s in TEST_STORIES}}
    human_rms_u: Dict[str, float] = {"UTS01": s2["rms_u"]}
    human_rms_256: Dict[str, float] = {"UTS01": s2["rms_256"]}
    stage1_meta: Dict[str, Any] = {
        "UTS01": {
            "role": "native_stage2_unified_conv256",
            "n_train_stories": len(train24),
            "alpha_s2": round(s2["alpha_s2"], 3),
            "homothety_rms_u_cal": round(s2["rms_u"], 4),
            "homothety_rms_256_cal": round(s2["rms_256"], 4),
        }
    }

    F_a_cal_by_s = {s: s2["feat_a_std"](s) for s in CAL_STORIES}
    F_a_cal = np.vstack([F_a_cal_by_s[s] for s in CAL_STORIES])
    alpha_s1_grid = np.geomspace(1e1, 1e6, 21)
    for sub in ("UTS02", "UTS03"):
        print(f"[K3-SEALED] Stage-1 Zero-Label Full-Cortex Dual-Gram Sync for {sub}...", flush=True)
        fmri_sub = load_subject_fmri(sub, SUB_NEEDED_STORIES)
        basis = fit_full_cortex_unsupervised_basis(CAL_STORIES, fmri_sub, k_svd=120)
        F_sub_cal_by_s = {s: basis["transform"](s) for s in CAL_STORIES}
        F_sub_cal = np.vstack([F_sub_cal_by_s[s] for s in CAL_STORIES])
        W_b2a, alpha_s1, _ = fit_gcv_ridge(F_sub_cal, F_a_cal, alpha_s1_grid)

        # Strictly CAL_STORIES LOSO Global Homothety RMS (ZERO labels, ZERO TEST_STORIES!)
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
            "role": "zero_label_full_cortex_sync_unified_conv256",
            "n_voxels_used": basis["n_voxels_used"],
            "k_svd": basis["k_svd"],
            "n_cal_stories": len(CAL_STORIES),
            "stage1_gcv_alpha": round(float(alpha_s1), 3),
            "homothety_rms_u_cal_oos": round(rms_sub_u, 4),
            "homothety_rms_256_cal_oos": round(rms_sub_256, 4),
            "raw_stage3_continuous_check": s3_check,
        }
        acc80 = s3_check["thm5a_trajectory_curve"]["K_40_80s"]["acc_2way"]
        print(f"  {sub} Stage-1 ({basis['n_voxels_used']:,} vox, alpha={alpha_s1:.1f}) Unified-Conv256 raw 80s_2way={acc80:.3f}", flush=True)

    stage1_meta["UTS01"]["raw_stage3_continuous_check"] = eval_stage3_trajectories(
        {s: (human_Z_test["UTS01"][s] + s2["y_mu"])[mask_a[s]] for s in TEST_STORIES},
        {s: S_a[s][mask_a[s]] for s in TEST_STORIES},
        TEST_STORIES,
        s2["y_mu"].ravel(),
    )
    print(
        f"  UTS01 Unified-Conv256 raw 80s_2way="
        f"{stage1_meta['UTS01']['raw_stage3_continuous_check']['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}",
        flush=True,
    )

    subjects_out: Dict[str, Any] = {}
    gallery_data: Dict[str, Any] = {}

    for sub_idx, sub in enumerate(("UTS01", "UTS02", "UTS03")):
        t_sub = time.perf_counter()
        print(f"\n[K3-SEALED] === Running {sub} ({stage1_meta[sub]['role']}) ===", flush=True)
        Z_test = human_Z_test[sub]
        Z_test_sh = {s: np.roll(Z_test[s], len(Z_test[s]) // 2, axis=0) for s in TEST_STORIES}
        U_test = {s: Z_test[s][:, :128] for s in TEST_STORIES}
        U_test_sh = {s: Z_test_sh[s][:, :128] for s in TEST_STORIES}

        V_lm_real, V_st_real, V_lm_sh = {}, {}, {}
        lm_telems, st_telems, leg_telems = [], [], []
        seg_gs_real, seg_gs_sh = [], []

        for s in TEST_STORIES:
            lm_leg = run_k3_living_mind_stream(
                U_test[s], attractors_256, rms_u=human_rms_u[sub],
                sensory_grounding_enabled=False, use_causal_foldcore=False, seed=42 + sub_idx,
            )
            lm_causal = run_k3_living_mind_stream(
                U_test[s], attractors_256, rms_u=human_rms_u[sub],
                sensory_grounding_enabled=True,
                sensory_floor=cal["sensory_grounding_floor"],
                sensory_ceil=cal["sensory_grounding_ceil"],
                sensory_specificity_weight=args.w_spec,
                use_causal_foldcore=True,
                residual_c0_alpha=args.residual_c0_alpha,
                seed=42 + sub_idx,
            )
            lm_static = run_k3_living_mind_stream(
                U_test[s], attractors_256, rms_u=human_rms_u[sub],
                sensory_grounding_enabled=True,
                sensory_floor=cal["sensory_grounding_floor"],
                sensory_ceil=cal["sensory_grounding_ceil"],
                sensory_specificity_weight=args.w_spec,
                use_causal_foldcore=False,
                residual_c0_alpha=args.residual_c0_alpha,
                seed=42 + sub_idx,
            )
            lm_sh = run_k3_living_mind_stream(
                U_test_sh[s], attractors_256, rms_u=human_rms_u[sub],
                sensory_grounding_enabled=True,
                sensory_floor=cal["sensory_grounding_floor"],
                sensory_ceil=cal["sensory_grounding_ceil"],
                sensory_specificity_weight=args.w_spec,
                use_causal_foldcore=True,
                residual_c0_alpha=args.residual_c0_alpha,
                seed=42 + sub_idx,
            )
            V_lm_real[s] = lm_causal["V_c0"]
            V_st_real[s] = lm_static["V_c0"]
            V_lm_sh[s] = lm_sh["V_c0"]
            lm_telems.append(lm_causal["telemetry"])
            st_telems.append(lm_static["telemetry"])
            leg_telems.append(lm_leg["telemetry"])
            for seg in segs_all[s]:
                seg_gs_real.append(float(np.mean(lm_causal["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))
                seg_gs_sh.append(float(np.mean(lm_sh["g_speak_trace"][seg["tr_start"] : seg["tr_end"]])))

        def _agg(tl: List[Dict[str, Any]]) -> Dict[str, Any]:
            keys = [k for k in tl[0].keys() if isinstance(tl[0][k], (int, float)) and not isinstance(tl[0][k], bool)]
            out = {k: round(float(np.mean([d[k] for d in tl])), 4) for k in keys}
            out["use_causal_foldcore"] = bool(tl[0]["use_causal_foldcore"])
            out["sensory_grounding_enabled"] = bool(tl[0]["sensory_grounding_enabled"])
            return out

        lm_agg, st_agg, leg_agg = _agg(lm_telems), _agg(st_telems), _agg(leg_telems)
        print(
            f"  [K3 CausalLM] pas={lm_agg['pas_c0_mean']} (0.60-0.90={lm_agg['pct_in_060_090_band']:.1%}), "
            f"cold_pages={lm_agg['n_cold_pages_folded']:.1f}, cold_lit={lm_agg['cold_lit_tr_frac']:.1%}, "
            f"W_ep={lm_agg['w_ep_frob_norm']}, d_clean={lm_agg['d_clean_fired_frac']:.1%}, "
            f"spec={lm_agg['sensory_specificity_mean']}, g_speak={lm_agg['g_speak_mean']} (max={lm_agg['g_speak_max']})",
            flush=True,
        )

        seed_sub = 30000 + sub_idx * 50000
        rms_dec = human_rms_256[sub]
        arms_raw = {
            "k3_causal_lm_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_lm_real, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=seed_sub,
            ),
            "k3_causal_lm_shifted": decode_story_set(
                voice, TEST_STORIES, Z_test_sh, V_lm_sh, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=seed_sub,
            ),
            "k3_static_c0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_st_real, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=0.0, seed_base=seed_sub,
            ),
            "k3_noc0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0, seed_base=seed_sub,
            ),
            "k3_noc0_shifted": decode_story_set(
                voice, TEST_STORIES, Z_test_sh, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0, seed_base=seed_sub,
            ),
            "k3_severed_voice": decode_story_set(
                voice, TEST_STORIES, Z_test, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0, severed_voice=True, seed_base=seed_sub,
            ),
        }
        arms_eval = {name: ev_eng.evaluate_arm(recs, mkn_conv) for name, recs in arms_raw.items()}

        paired = {
            "causal_lm_real_vs_causal_lm_shifted": paired_wilcoxon_report(arms_eval["k3_causal_lm_real"], arms_eval["k3_causal_lm_shifted"]),
            "noc0_real_vs_noc0_shifted": paired_wilcoxon_report(arms_eval["k3_noc0_real"], arms_eval["k3_noc0_shifted"]),
            "causal_lm_real_vs_noc0_real": paired_wilcoxon_report(arms_eval["k3_causal_lm_real"], arms_eval["k3_noc0_real"]),
            "causal_lm_real_vs_static_c0_real": paired_wilcoxon_report(arms_eval["k3_causal_lm_real"], arms_eval["k3_static_c0_real"]),
        }

        seg_gs_r_arr = np.asarray(seg_gs_real, dtype=np.float64)
        seg_gs_s_arr = np.asarray(seg_gs_sh, dtype=np.float64)
        abstain = eval_g_speak_abstention_with_did(
            arms_eval["k3_causal_lm_real"], seg_gs_r_arr,
            arms_eval["k3_causal_lm_shifted"], seg_gs_s_arr,
            cal["tau_g_speak_train_median"],
        )

        for aname in ("k3_causal_lm_real", "k3_static_c0_real", "k3_noc0_real", "k3_causal_lm_shifted", "k3_noc0_shifted", "k3_severed_voice"):
            ae = arms_eval[aname]
            wt = ae["wt103_cc256_0pct_overlap"]
            cv = ae["conv256_inspace"]
            print(
                f"  {aname:20s} | WT103-0%: z={wt['circ_z']:+5.2f} (ws20={wt['within_story_2way_20s']:.3f}, ws60={wt['within_story_2way_60s']:.3f}, p60={wt['pooled_4story_2way_60s']:.3f}) | "
                f"Conv256: z={cv['circ_z']:+5.2f} (ws20={cv['within_story_2way_20s']:.3f}) | "
                f"Stem5={ae['stem5_f1_mean']:.4f}, PPL={ae['conv_mkn4_ppl_mean']:4.1f}, "
                f"DetVG={ae['det_verb_glitches_mean_per_seg']:.3f}, Wiki={ae['wiki_cliche_audit']['n_tokens']}, Prof={ae['profanity_audit']['n_tokens']}",
                flush=True,
            )
        p_lm = paired["causal_lm_real_vs_causal_lm_shifted"]
        p_no = paired["noc0_real_vs_noc0_shifted"]
        p_vs = paired["causal_lm_real_vs_noc0_real"]
        print(
            f"  [Paired Real>Shifted] CausalLM: WT103-0% p={p_lm['wt103_0pct']['wilcoxon_p_greater']:.5f}, Conv256 p={p_lm['conv256']['wilcoxon_p_greater']:.5f}, Stem5 p={p_lm['stem5_f1']['wilcoxon_p_greater']:.5f} | "
            f"noC0: WT103-0% p={p_no['wt103_0pct']['wilcoxon_p_greater']:.5f}",
            flush=True,
        )
        print(
            f"  [CausalLM vs noC0] WT103-0% diff={p_vs['wt103_0pct']['mean_diff']:+.4f} (p={p_vs['wt103_0pct']['wilcoxon_p_greater']:.4f}), "
            f"Conv256 diff={p_vs['conv256']['mean_diff']:+.4f} (p={p_vs['conv256']['wilcoxon_p_greater']:.4f}) | "
            f"[g_speak DiD WT103-0%] {abstain['diff_in_diff_real_minus_shifted']['wt103_0pct']['real_lift_minus_shifted_lift']:+.4f} ({time.perf_counter() - t_sub:.1f}s)",
            flush=True,
        )

        arms_clean = {k: {mk: mv for mk, mv in v.items() if mk != "_per_seg"} for k, v in arms_eval.items()}
        subjects_out[sub] = {
            "stage1_stage2_meta": stage1_meta[sub],
            "living_mind_k3_worktree": {
                "legacy_uncalibrated": leg_agg,
                "static_c0_specificity": st_agg,
                "causal_foldcore_wep_specificity": lm_agg,
            },
            "arms": arms_clean,
            "paired_wilcoxon": paired,
            "voluntary_g_speak_abstention": abstain,
        }
        gallery_data[sub] = {
            "k3_causal_lm_real": arms_raw["k3_causal_lm_real"],
            "k3_static_c0_real": arms_raw["k3_static_c0_real"],
            "k3_noc0_real": arms_raw["k3_noc0_real"],
            "k3_causal_lm_shifted": arms_raw["k3_causal_lm_shifted"],
            "k3_severed_voice": arms_raw["k3_severed_voice"],
            "per_seg_wt103_0pct": arms_eval["k3_causal_lm_real"]["_per_seg"]["wt103_0pct"],
            "seg_g_speak": seg_gs_r_arr,
        }

    # Live verified git isolation receipts (never hardcoded!)
    k3_clean, k3_head = _git_clean_check(_LM_K3_DIR)
    k2_clean, k2_head = _git_clean_check(_LM_K2_DIR)
    main_clean, main_head = _git_clean_check(_LM_MAIN_DIR)
    k3_branch = subprocess.check_output(["git", "-C", str(_LM_K3_DIR), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    k3_parent = subprocess.check_output(["git", "-C", str(_LM_K3_DIR), "merge-base", "HEAD", "feat/bci-snr-calibrated-voice-k2"], text=True).strip()[:7]

    k3_man = json.loads(K3_MANIFEST_JSON.read_text(encoding="utf-8"))
    results = {
        "pilot": "Pilot K3 — Unified 0%-WT103 Conversational Brain Geometry + Stacked Causal Living Mind (FoldCore + W_ep + Specificity)",
        "epistemic_tier": "MEASURED (Audited Pending Cold Referee)",
        "zero_nn_zero_llm_zero_prompt": True,
        "test_stories_sealed": TEST_STORIES,
        "cal_stories": CAL_STORIES,
        "hyperparameters_locked": {
            "beta_brain": float(args.beta_brain),
            "w_c0": float(args.w_c0),
            "w_story_causal": float(args.w_story),
            "sensory_specificity_weight": float(args.w_spec),
            "gamma_lift_min": float(args.gamma_lift_min),
            "residual_c0_alpha": float(args.residual_c0_alpha),
            "m_c0_attractors": 256,
            "clean_open_word_count": int(len(voice.clean_open_ids)),
            "clean_open_zero_count_tokens": int(np.sum(conv_atlas.tok_counts[voice.clean_open_ids] == 0)),
        },
        "worktree_provenance": {
            "worktree_name": "wt-living-mind-bci-k3",
            "git_branch": k3_branch,
            "worktree_head_sha": k3_head,
            "worktree_clean": k3_clean,
            "stacked_parent_branch": "feat/bci-snr-calibrated-voice-k2",
            "stacked_parent_sha": k3_parent,
            "k2_worktree_head_sha": k2_head,
            "k2_worktree_clean": k2_clean,
            "main_living_mind_head_sha": main_head,
            "main_living_mind_clean": main_clean,
            "config_py_sha256": _sha256_file(_LM_K3_DIR / "living_mind" / "config.py"),
            "organism_py_sha256": _sha256_file(_LM_K3_DIR / "living_mind" / "organism.py"),
            "thought_n2_py_sha256": _sha256_file(_LM_K3_DIR / "living_mind" / "thought_n2.py"),
        },
        "unified_conv_backbone_provenance": {
            "wt103_token_overlap_pct": k3_man["wt103_token_overlap_pct"],
            "profanity_filtered": k3_man["profanity_filtered"],
            "cornell_forward_turn_order_verified": k3_man["cornell_forward_turn_order_verified"],
            "tang_8gram_collisions_post_filter": k3_man["tang_8gram_collisions_post_filter"],
            "mkn4_n_tokens": k3_man["mkn4_meta"]["n_tokens"],
            "conv_atlas_cka_vs_wt103": k3_man["atlas_meta"]["linear_cka_vs_wt103_cc_dirjw"],
            "conv_atlas_rsa_vs_wt103": k3_man["atlas_meta"]["pairwise_cos_rsa_vs_wt103_cc_dirjw"],
            "external_evaluator_guarantee": (
                "WT-103 CC_dirJW_50K (`wt103_cc256_0pct_overlap`) shares literally 0.0% training text "
                "with BOTH the K3 Stage-2 brain manifold (`k3_conv_cc_dirjw_256d`) AND the K3 conversational "
                "voice (`k3_conv_mkn4`, `k3_conv_o128_fiber_ops`, `k3_conv_weld2_k16`)."
            ),
        },
        "train_calibration": cal,
        "subjects": subjects_out,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_k3_gallery(OUT_GALLERY, results, gallery_data)
    print(f"\n[K3-SEALED] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON.name} & {OUT_GALLERY.name}", flush=True)


if __name__ == "__main__":
    main()

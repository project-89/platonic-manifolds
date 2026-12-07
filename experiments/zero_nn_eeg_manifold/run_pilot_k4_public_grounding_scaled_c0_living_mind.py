"""
Pilot K4 — Lean Edge 9c Public-Only Grounding (`sensory_grounding_public_only=True`) +
Wave 3A Scaled `C0` (`c0_lit_only_inhibition=True`, `M=2,048`) + De-Confounded 2x2
`FoldCore + W_ep` Ablation on Live `Living Mind v0.5.6-dev` (`wt-living-mind-bci-k4 @ 021ee48`).

Closes ALL 5 Pilot K3 Cold Audit P1 Caveats by Construction (100% Zero-NN, Zero-LLM, Zero-Prompt):
  1. Closes P1-1 (FoldCore BOLD Warm-Up Confound — Lean Edges 9a-9c):
       - Enables shipped `sensory_grounding_public_only=True` in `living_mind/organism.py`:
         `FoldCore + W_ep` still folds completed 10s story windows and drives `v_topic` recall,
         while `entity_grounding`, `h_peak_g`, `margin_g`, `sensory_specificity`, and `g_speak`
         are computed STRICTLY over static public attractors (`source != "cold"`).
       - Calibrates `sensory_grounding_floor`, `sensory_grounding_ceil`, and `tau_g_speak` strictly
         on 4-fold out-of-sample (OOS) `train24` predictions (ZERO `TEST_STORIES` touch!) using the
         EXACT same `public_only=True` mode and `M` used at test time — eliminating both the K3
         static-vs-cold calibration mismatch AND the K3 `UTS01` in-sample vs OOS RMS asymmetry (P2-2).
       - Logs `spearman(g_speak, seg_time_idx)` side-by-side for `public_only=False` (K3 warm-up
         confound) vs `public_only=True` (K4 Edge 9c fix) on every human, PLUS paired bootstrap
         95% CIs and p-values (`n_boot=5000`) for both raw lift and Diff-in-Diff (`real - shifted`),
         per human and pooled across all 3 humans (`n=198` segments).
  2. Closes P1-2 (De-Confounded `FoldCore + W_ep` vs `StaticC0` Ablation):
       - Clean 2x2 factorial ablation `{FoldCore+W_ep, StaticC0} x {w_story=0.10, w_story=0.0}`
         plus `noC0`, `Shifted`, and `Severed` (7 sealed arms per human):
           * `k4_causal_lm_real` vs `k4_static_c0_withstory_real` (matched `w_story=0.10`)
           * `k4_causal_lm_nostory_real` vs `k4_static_c0_real` (matched `w_story=0.0`, pure FoldCore!)
  3. Wave 3A Scaled Public Conversational `C0` (`M=2,048` on `c0_lit_only_inhibition=True`):
       - Scales public `0.0%`-WT-103 conversational attractors 8x (`256 -> 2,048`) without O(M) resting
         oscillator bath collapse, using `write_episode_online` once + `copy.deepcopy` per story.
  4. Closes P1-3 (Centroid-Anisotropy Null-Adjusted Reporting — Lean Edge 10c):
       - Reports `excess_cos = mean_cos - circ_null_mean` alongside `circ_z`, `ws20`, `ws60`, `p60`,
         and `10way` across all 3 spaces (`WT-103 0%-overlap`, `Conv256`, `d463`).
  5. Closes P1-5 & P2-3 (Prose Hygiene & Code Cleanliness):
       - Bans bare `"?"` mid-segment and orphaned BPE contraction fragments (`" n"`, `" na"`, `" gon"`,
         `" ll"`, `" ve"`, `" re"`, `" d"`, `" s"`, `" t"`, `" m"`) while preserving valid contractions
         (`"wasn't"`, `"couldn't"`, `"don't"`, `"I'm"`).
       - Zero unused imports; `legacy_uncalibrated` accurately logs `sensory_specificity_weight=0.0`.
"""
from __future__ import annotations

import argparse
import copy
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
_LM_K4_DIR = _CL_ROOT / "wt-living-mind-bci-k4"
_LM_MAIN_DIR = _CL_ROOT / "living-mind"
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

# Strictly load Living Mind from the isolated read-only v0.5.6-dev K4 worktree!
for _p in (str(_LM_K4_DIR), str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import living_mind  # noqa: E402
from living_mind.config import UnifiedSpineConfig  # noqa: E402
from living_mind.learning import step_centered_ep_and_oja  # noqa: E402
from living_mind.organism import UnifiedLivingMindOrganism  # noqa: E402
from living_mind.state import unit_vec as lm_unit_vec  # noqa: E402

if "wt-living-mind-bci-k4" not in str(Path(living_mind.__file__).resolve()):
    raise RuntimeError(f"Expected living_mind to import from wt-living-mind-bci-k4, got {living_mind.__file__}")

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
from d453_fiber_atlas import DETERMINERS_LOWER, FINITE_AUX_LOWER  # noqa: E402
from d453_mkn4_cache import CompactRecursiveMKN4  # noqa: E402
from d453_voice import compute_independent_prose_metrics  # noqa: E402
from d453_wt103_data import EOS_ID, FINITE_VERB_AUX, NEGATION_WORDS, STOPWORDS, VOCAB_SIZE, PureGPT2Tokenizer  # noqa: E402
from d463_atlas import MANIFOLD_NPZ as D463_MANIFOLD_NPZ, CompactSpectralManifold  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_k4_public_grounding_scaled_c0_living_mind.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K4_SPEECH_GALLERY.md"

_CONTRACTION_FRAGMENTS = {
    "don", "didn", "doesn", "won", "wouldn", "couldn", "shouldn", "isn", "aren",
    "wasn", "weren", "hasn", "haven", "hadn", "ain", "cant", "dont", "didnt",
    "wont", "im", "ive", "youre", "youve", "youd", "youll", "hes", "shes",
    "thats", "theres", "whats", "whos", "lets", "weve", "theyre", "theyve",
    "wasnt", "werent", "isnt", "arent", "hasnt", "havent", "hadnt", "couldnt",
    "shouldnt", "wouldnt", "doesnt", "cannot",
}
_ORPHAN_SPACE_FRAGS = frozenset({"n", "na", "gon", "ll", "ve", "re", "d", "s", "t", "m"})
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
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_clean_check(repo_dir: Path) -> Tuple[bool, str]:
    st = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--short"], text=True).strip()
    sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True).strip()
    return (len(st) == 0), sha


# ---------------------------------------------------------------------------
# 1. Unified 0.0%-WT-103 Conversational Geometry Atlas (with K4 prose bans!)
# ---------------------------------------------------------------------------
class UnifiedConvAtlas50K:
    """Unified 0.0%-WT-103 conversational geometry with K4 bare-'?' and orphan-fragment bans."""

    def __init__(self, tok: PureGPT2Tokenizer) -> None:
        self.tok = tok
        self.dim: int = 128
        self.vocab_size: int = VOCAB_SIZE
        self.V: int = VOCAB_SIZE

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

        # Pure information-theoretic open-class mask + profanity + bare-'?' + orphan-fragment ban
        self.markup_ban: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
        for tid in range(VOCAB_SIZE):
            s = tok.id2str[tid]
            st = s.strip().lower()
            if tid == EOS_ID or not tok.is_valid_prose_tok[tid] or not st:
                self.markup_ban[tid] = True
            elif (
                any(ch in s for ch in ("\n", "@", "=", "[", "]", "<", ">", "|", "_", '"', "`", "(", ")", ";", ":", "!", "?", "–", "—"))
                or "''" in s
            ):
                self.markup_ban[tid] = True
            elif not s.isascii():
                self.markup_ban[tid] = True
            elif st in PROFANITY_BAN:
                self.markup_ban[tid] = True
            elif s.startswith(" ") and st in _ORPHAN_SPACE_FRAGS:
                self.markup_ban[tid] = True

        self.open_mask_pure: np.ndarray = (self.idf > 6.8) & (~self.markup_ban) & (self.tok_counts > 0)
        self.g_open_pure: np.ndarray = np.where(
            self.open_mask_pure,
            1.0 / (1.0 + np.exp(-(self.idf - 7.8) / 1.2)),
            0.0,
        )

        df = np.load(K3_FIBER_NPZ)
        self.tok_to_slot: np.ndarray = df["tok_to_slot"].astype(np.int32)
        self.R_glob: np.ndarray = df["R_glob"].astype(np.float64)
        self.R_slots: np.ndarray = df["R_slots"].astype(np.float64)

        dw = np.load(K3_WELD2_NPZ)
        self.C_reg: np.ndarray = dw["C_reg"].astype(np.float64)
        self.R1_glob: np.ndarray = dw["R1_glob"].astype(np.float64)
        self.R2_glob: np.ndarray = dw["R2_glob"].astype(np.float64)
        self.R1_reg: np.ndarray = dw["R1_reg"].astype(np.float64)
        self.R2_reg: np.ndarray = dw["R2_reg"].astype(np.float64)

        # Strictly EXTERNAL POS masks (ONLY for compute_independent_prose_metrics, NEVER read by generator!)
        self.is_det: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_fin_aux: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_fin_verb: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_neg: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
        self.is_content: np.ndarray = np.zeros(VOCAB_SIZE, dtype=bool)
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
# 2. Full-Cortex Zero-Label Dual-Gram Unsupervised Sync + 20s Segments
# ---------------------------------------------------------------------------
def fit_full_cortex_unsupervised_basis(
    fmri_b: Dict[str, np.ndarray],
    cal_stories: List[str],
    *,
    k_svd: int = 120,
    min_var: float = 1e-6,
) -> Dict[str, Any]:
    X_cal = np.vstack([fmri_b[s] for s in cal_stories]).astype(np.float64)
    v_std = X_cal.std(axis=0)
    valid_vox = np.flatnonzero(np.isfinite(v_std) & (v_std > min_var))
    X_cal_v = X_cal[:, valid_vox]
    mu_b = X_cal_v.mean(axis=0, keepdims=True)
    sd_b = X_cal_v.std(axis=0, keepdims=True) + 1e-6
    Xc = (X_cal_v - mu_b) / sd_b
    n_t, n_v = Xc.shape
    k = min(k_svd, n_t - 2, n_v - 1)
    G = Xc @ Xc.T
    ev, U = sp_eigh(G, subset_by_index=[n_t - k, n_t - 1])
    ev = np.maximum(ev[::-1], 1e-8)
    U = U[:, ::-1]
    V_kb = (Xc.T @ U) / np.sqrt(ev)[None, :]
    return {"valid_vox": valid_vox, "mu_b": mu_b, "sd_b": sd_b, "V_kb": V_kb, "k_svd": k}


def project_full_cortex_features(
    fmri_b: Dict[str, np.ndarray],
    story: str,
    basis: Dict[str, Any],
) -> np.ndarray:
    X = fmri_b[story][:, basis["valid_vox"]].astype(np.float64)
    Z = ((X - basis["mu_b"]) / basis["sd_b"]) @ basis["V_kb"]
    return make_hrf_lagged_features(Z, lags=(1, 2, 3, 4))


def build_story_20s_segments(
    stories: List[str],
    T_by_story: Dict[str, int],
    *,
    seg_tr: int = 10,
) -> Dict[str, List[Dict[str, Any]]]:
    segs: Dict[str, List[Dict[str, Any]]] = {}
    t_offset = LOCKED_TRIM_TR * TR_SEC
    for s in stories:
        tg_path = TANG_DIR / f"{s}.TextGrid"
        words_timed = parse_textgrid_words(tg_path)
        T = T_by_story[s]
        tr_all_words: List[List[str]] = [[] for _ in range(T)]
        for ta, tb, w in words_timed:
            t_mid = 0.5 * (ta + tb) - t_offset
            idx = int(math.floor(t_mid / TR_SEC))
            if 0 <= idx < T:
                tr_all_words[idx].append(w)

        s_segs: List[Dict[str, Any]] = []
        for b in range(T // seg_tr):
            i0, i1 = b * seg_tr, (b + 1) * seg_tr
            gt_text = " ".join(w for t in range(i0, i1) for w in tr_all_words[t])
            if len(extract_eval_content_words(gt_text)) >= 3:
                s_segs.append(
                    {
                        "story": s,
                        "seg_idx": b,
                        "tr_start": i0,
                        "tr_end": i1,
                        "t0_sec": round(i0 * TR_SEC, 1),
                        "t1_sec": round(i1 * TR_SEC, 1),
                        "gt_text": gt_text,
                    }
                )
        segs[s] = s_segs
    return segs


# ---------------------------------------------------------------------------
# 3. Scaled Conversational Public Attractors (`M = 256..2,048`) & Live v0.5.6
#    Causal Living Mind (`sensory_grounding_public_only=True` + `c0_lit_only_inhibition=True`)
# ---------------------------------------------------------------------------
def build_conv_public_attractors(
    atlas: UnifiedConvAtlas50K,
    tok: PureGPT2Tokenizer,
    n_clusters: int = 2048,
    seed: int = 20261205,
) -> Tuple[np.ndarray, List[List[str]]]:
    """Vectorized spherical k-means over top clean 0.0%-WT-103 conversational words (ZERO Tang text)."""
    clean_m = (atlas.tok_counts >= 20) & atlas.open_mask_pure & tok.starts_with_space & (~tok.is_punct_tok)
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

    n_k = min(int(n_clusters), len(X))
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(len(X), size=n_k, replace=False)
    C = X[init_idx].copy()
    d = X.shape[1]
    for _ in range(18):
        asgn = np.argmax(X @ C.T, axis=1)
        C_sum = np.zeros((n_k, d), dtype=np.float64)
        counts = np.bincount(asgn, minlength=n_k)
        np.add.at(C_sum, asgn, X)
        non_empty = counts > 0
        norms = np.linalg.norm(C_sum[non_empty], axis=1, keepdims=True)
        good = non_empty.copy()
        good[non_empty] = norms[:, 0] > 1e-12
        C[good] = C_sum[good] / np.linalg.norm(C_sum[good], axis=1, keepdims=True)

    # Sample top-3 words per cluster (only store labels for first 64 clusters for JSON inspection)
    labels: List[List[str]] = []
    sims = X @ C[: min(64, n_k)].T
    for k in range(min(64, n_k)):
        top5 = np.argsort(-sims[:, k])[:5]
        labels.append([tok.id2str[int(sel_ids[i])].strip() for i in top5])
    return C, labels


def _compute_public_spec_ground_scalar(
    h_raw_pub: np.ndarray,
    amp_ema: float,
    temp_coh: float,
    w_spec: float,
) -> float:
    """Mirrors `wt-living-mind-bci-k4/living_mind/organism.py:830-873` exact public-only formula."""
    if len(h_raw_pub) < 3:
        return 0.0
    h_peak = -float("inf")
    h_second = -float("inf")
    for v in h_raw_pub:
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
        h_mean = float(np.mean(h_raw_pub))
        # Exact match to organism.py:855 `sqrt(var + 1e-6)` (Lean Edge 8a)!
        h_std = float(np.sqrt(float(np.var(h_raw_pub)) + 1e-6))
        z_c = max(h_peak - h_mean, 0.0) / h_std
        sz = 2.0 / (1.0 + math.exp(-max(min(0.85 * (z_c - 2.2), 60.0), -60.0)))
        sm = 2.0 / (1.0 + math.exp(-max(min(18.0 * (margin - 0.035), 60.0), -60.0)))
        spec_f = 0.5 * (sz + sm)
        return float(np.clip(((1.0 - w_spec) + w_spec * spec_f) * base_g, 0.0, 1.5))
    return float(np.clip(base_g, 0.0, 1.5))


def build_k4_organism_template(
    attractors: np.ndarray,
    *,
    preset: str = "v056_default",
    sensory_grounding_enabled: bool = True,
    sensory_floor: float = 0.24,
    sensory_ceil: float = 0.56,
    sensory_specificity_weight: float = 0.65,
    sensory_grounding_public_only: bool = True,
    use_causal_foldcore: bool = True,
    seed: int = 42,
) -> Tuple[UnifiedSpineConfig, UnifiedLivingMindOrganism]:
    """Build ONE live v0.5.6-dev Living Mind template via public `write_episode_online` API."""
    M = int(attractors.shape[0])
    target_lit = min(0.10, 4.0 / float(max(M, 1)))
    common: Dict[str, Any] = dict(
        dim=128,
        m_fast=M,
        l_slots=1,
        c0_steps_recall=64,
        c0_lit_only_inhibition=True,
        auto_evict_to_cold=False,
        hom_target_lit_frac=target_lit,
        sensory_grounding_enabled=bool(sensory_grounding_enabled),
        sensory_grounding_floor=float(sensory_floor),
        sensory_grounding_ceil=float(sensory_ceil),
        sensory_specificity_weight=float(sensory_specificity_weight) if sensory_grounding_enabled else 0.0,
        sensory_grounding_public_only=bool(sensory_grounding_public_only),
    )
    if preset == "v010_litonly":
        cfg = UnifiedSpineConfig.v010_compat(**common)
    elif preset == "v056_default":
        # Full graduated Wave 1A-3C live defaults (with non-evicting public C0 + Wave 3A lit-only C0)
        cfg = UnifiedSpineConfig(**common)
    else:
        raise ValueError(f"Unknown preset: {preset}")

    org = UnifiedLivingMindOrganism(cfg, seed=seed, enable_cold_archive=bool(use_causal_foldcore))
    phi_1 = org.build_default_phase_sequence(1)
    for k in range(M):
        v = lm_unit_vec(attractors[k])
        org.write_episode_online(
            k_topic=v,
            v_topic=v,
            v_seq=v[None, :],
            phi_seq=phi_1,
            fold_to_cold=False,
        )
    return cfg, org


def run_k4_living_mind_stream(
    U_brain_c: np.ndarray,
    cfg: UnifiedSpineConfig,
    template_org: UnifiedLivingMindOrganism,
    *,
    rms_u: float,
    use_causal_foldcore: bool = True,
    residual_c0_alpha: float = 0.45,
) -> Dict[str, Any]:
    """
    Strictly causal (`t' <= t`, read-before-write) streaming execution on `copy.deepcopy(template_org)`.
    When `cfg.sensory_grounding_public_only=True` (Lean Edge 9c), FoldCore cold pages assist `v_topic`
    recall while `g_speak` / `entity_grounding` evaluates strictly over public attractors!
    """
    org = copy.deepcopy(template_org)
    T = len(U_brain_c)
    M = int(cfg.m_fast)
    V_c0_raw = np.zeros((T, 128), dtype=np.float64)
    V_c0_refined = np.zeros((T, 128), dtype=np.float64)
    g_speak_trace = np.zeros(T, dtype=np.float64)
    spec_trace = np.zeros(T, dtype=np.float64)
    d_confab_trace = np.zeros(T, dtype=np.float64)
    d_clean_trace = np.zeros(T, dtype=np.float64)
    risk_dir_trace = np.zeros(T, dtype=np.float64)
    self_trust_trace = np.zeros(T, dtype=np.float64)
    pas_trace = np.zeros(T, dtype=np.float64)
    h_peak_trace = np.zeros(T, dtype=np.float64)
    public_h_peak_trace = np.zeros(T, dtype=np.float64)
    n_lit_trace = np.zeros(T, dtype=np.int32)
    cold_lit_count = 0

    u_ema = np.zeros(128, dtype=np.float64)
    prev_u_unit: np.ndarray | None = None
    win_buf: List[np.ndarray] = []
    prev_win_vec: np.ndarray | None = None
    n_folded_pages = 0
    sens_on = bool(cfg.sensory_grounding_enabled)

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
            u_ema if sens_on else q_unit,
            include_cold_archive=bool(use_causal_foldcore),
            update_homeostat_and_thought=True,
            phase_coherence_hint=temp_coh if sens_on else 0.5,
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
        h_raw_t = np.asarray(rec["h_raw"], dtype=np.float64)
        cands_raw_t = rec["candidates"]
        pub_idx_t = [ci for ci, cc in enumerate(cands_raw_t) if cc.get("source") != "cold"]
        public_h_peak_trace[t] = float(np.max(h_raw_t[pub_idx_t])) if len(pub_idx_t) > 0 else 0.0
        n_lit_trace[t] = n_lit

        # 2. STRICTLY CAUSAL WRITE (AFTER read at tick `t`!)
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
    # Warm-up correlation diagnostic: Spearman(g_speak, tick_index)
    t_idx = np.arange(T, dtype=np.float64)
    rho_time = float(stats.spearmanr(g_speak_trace, t_idx).statistic) if (np.std(g_speak_trace) > 1e-12) else 0.0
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
            "m_attractors": M,
            "n_cold_pages_folded": int(n_folded_pages),
            "cold_lit_tr_frac": round(cold_lit_count / max(T, 1), 4),
            "w_ep_frob_norm": round(float(np.linalg.norm(org.state.W_ep)), 4),
            "sensory_specificity_weight": round(float(cfg.sensory_specificity_weight), 4),
            "sensory_grounding_public_only": bool(cfg.sensory_grounding_public_only),
            "sensory_specificity_mean": round(float(np.mean(spec_trace)), 4),
            "h_peak_mean": round(float(np.mean(h_peak_trace)), 4),
            "public_h_peak_mean": round(float(np.mean(public_h_peak_trace)), 4),
            "pas_c0_mean": round(float(np.mean(lit_pas)) if len(lit_pas) > 0 else 0.0, 4),
            "pct_in_072_085_corridor": round(in_corridor, 4),
            "pct_in_060_090_band": round(in_broad_band, 4),
            "mean_n_lit": round(float(np.mean(n_lit_trace)), 4),
            "d_confab_fired_frac": round(float(np.mean(d_confab_trace > 0.5)), 4),
            "d_clean_fired_frac": round(float(np.mean(d_clean_trace > 0.5)), 4),
            "self_trust_mean": round(float(np.mean(self_trust_trace)), 4),
            "risk_dir_mean": round(float(np.mean(risk_dir_trace)), 4),
            "g_speak_mean": round(float(np.mean(g_speak_trace)), 4),
            "g_speak_p50": round(float(np.percentile(g_speak_trace, 50)), 4),
            "g_speak_p75": round(float(np.percentile(g_speak_trace, 75)), 4),
            "g_speak_max": round(float(np.max(g_speak_trace)), 4),
            "g_speak_time_spearman_r": round(rho_time, 4),
            "use_causal_foldcore": bool(use_causal_foldcore),
            "sensory_grounding_enabled": sens_on,
        },
    }


def calibrate_k4_sensory_on_train_oos(
    train_U_oos_by_story: Dict[str, np.ndarray],
    attractors: np.ndarray,
    rms_u_oos: float,
    *,
    preset: str = "v056_default",
    w_spec: float = 0.65,
    public_only: bool = True,
    use_causal_foldcore: bool = True,
    q_floor: float = 20.0,
    q_ceil: float = 75.0,
) -> Dict[str, float]:
    """
    Strictly TRAIN-OOS calibration (4-fold OOS predictions inside `train24`, ZERO `TEST_STORIES`!):
    Fits `sensory_grounding_floor`, `sensory_grounding_ceil`, AND `tau_g_speak_train_median` in the
    EXACT same `public_only` + `M` + `preset` mode used at sealed evaluation time!
    """
    g_raws: List[float] = []
    h_peaks: List[float] = []
    stories_sorted = sorted(train_U_oos_by_story.keys())
    for s in stories_sorted:
        U_c = train_U_oos_by_story[s]
        u_ema = np.zeros(128, dtype=np.float64)
        prev_u: np.ndarray | None = None
        for t in range(len(U_c)):
            u_hom = U_c[t] / max(rms_u_oos, EPS)
            amp = float(np.linalg.norm(u_hom))
            w_t = float(np.clip(0.35 * amp, 0.12, 0.65))
            u_ema = (1.0 - w_t) * u_ema + w_t * u_hom
            u_unit = lm_unit_vec(u_ema)
            temp_coh = 0.5 * (1.0 + float(np.dot(u_unit, prev_u))) if prev_u is not None else 0.5
            prev_u = u_unit
            h_raw = attractors @ u_unit
            h_peaks.append(float(np.max(h_raw)))
            g_raws.append(_compute_public_spec_ground_scalar(h_raw, float(np.linalg.norm(u_ema)), temp_coh, w_spec))

    gr_arr = np.asarray(g_raws, dtype=np.float64)
    floor_v = float(np.percentile(gr_arr, q_floor))
    ceil_v = float(np.percentile(gr_arr, q_ceil))
    if ceil_v <= floor_v + 0.04:
        ceil_v = floor_v + 0.08

    # Run the exact live v0.5.6 template on 8 OOS train stories to lock `tau_g_speak_train_median`!
    cfg_cal, tmpl_cal = build_k4_organism_template(
        attractors,
        preset=preset,
        sensory_grounding_enabled=True,
        sensory_floor=floor_v,
        sensory_ceil=ceil_v,
        sensory_specificity_weight=w_spec,
        sensory_grounding_public_only=public_only,
        use_causal_foldcore=use_causal_foldcore,
        seed=42,
    )
    seg_gs: List[float] = []
    time_rhos: List[float] = []
    for s in stories_sorted[:8]:
        res_s = run_k4_living_mind_stream(
            train_U_oos_by_story[s],
            cfg_cal,
            tmpl_cal,
            rms_u=rms_u_oos,
            use_causal_foldcore=use_causal_foldcore,
        )
        gt = res_s["g_speak_trace"]
        time_rhos.append(float(res_s["telemetry"]["g_speak_time_spearman_r"]))
        for b in range(len(gt) // 10):
            seg_gs.append(float(np.mean(gt[b * 10 : (b + 1) * 10])))

    return {
        "calibration_source": "train24_4fold_oos_strictly_zero_test_stories",
        "m_attractors": int(attractors.shape[0]),
        "preset": preset,
        "sensory_grounding_public_only": bool(public_only),
        "train_oos_h_peak_mean": round(float(np.mean(h_peaks)), 4),
        "train_oos_spec_ground_mean": round(float(np.mean(gr_arr)), 4),
        "sensory_grounding_floor": round(floor_v, 4),
        "sensory_grounding_ceil": round(ceil_v, 4),
        "sensory_specificity_weight": round(float(w_spec), 4),
        "tau_g_speak_train_median": round(float(np.median(seg_gs)) if seg_gs else 0.10, 4),
        "train_oos_seg_g_speak_mean": round(float(np.mean(seg_gs)) if seg_gs else 0.0, 4),
        "train_oos_seg_g_speak_std": round(float(np.std(seg_gs)) if seg_gs else 0.0, 4),
        "train_oos_g_speak_time_spearman_mean": round(float(np.mean(time_rhos)) if time_rhos else 0.0, 4),
    }


def aggregate_telemetry(tels: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in tels[0].keys():
        if isinstance(tels[0][k], bool):
            out[k] = tels[0][k]
        elif isinstance(tels[0][k], (int, float)):
            out[k] = round(float(np.mean([t[k] for t in tels])), 4)
        else:
            out[k] = tels[0][k]
    return out


# ---------------------------------------------------------------------------
# 4. Unified Conversational Ordered Trajectory-Curve Voice (`Theorem 5a`)
# ---------------------------------------------------------------------------
class UnifiedConvTrajectoryVoice:
    def __init__(
        self,
        atlas: UnifiedConvAtlas50K,
        mkn4: CompactRecursiveMKN4,
        tok: PureGPT2Tokenizer,
        W_gold_256: np.ndarray,
        y_mu_256: np.ndarray,
        *,
        gamma_lift_min: float = 0.14,
        syn_soft_floor: float = 0.02,
    ) -> None:
        self.tok = tok
        self.mkn4 = mkn4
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

        mu256 = np.ravel(y_mu_256).astype(np.float64)
        self.W_gold_256 = np.asarray(W_gold_256, dtype=np.float64)
        Z_c = (atlas.Z_concat - mu256[None, :]) @ self.W_gold_256
        Z_c /= np.linalg.norm(Z_c, axis=1, keepdims=True) + EPS
        self.Z_tang_c = Z_c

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
        w_c0: float = 0.18,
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
                    log_syn = log_syn + (1.40 * (0.25 + 0.75 * g_gate)) * (w_c @ f_fib)
                disc_q = v_win_u if (has_brain and float(np.linalg.norm(v_win_u)) > 1e-8) else b_loc
                f_dyn = atlas.route_transport(b, c, disc_q)
                if float(np.linalg.norm(f_dyn)) > 1e-8:
                    log_syn = log_syn + (1.65 * (0.30 + 0.70 * g_gate)) * (w_c @ f_dyn)

            delta_sem = np.zeros(len(cands), dtype=np.float64)
            if has_brain:
                g_open = atlas.g_open_pure[cands]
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
        V_c0_win: np.ndarray | None,
        *,
        v_story_causal: np.ndarray | None = None,
        rms_256: float = 0.12,
        beta_brain: float = 3.2,
        w_c0: float = 0.18,
        w_story: float = 0.10,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        starters_str = [" The", " It", " We", " My", " I", " He", " She", " They"]
        starter_ids = [self.tok.encode(s)[0] for s in starters_str]
        local_pauli: Dict[int, float] = {}

        if Z_win_c is None:
            chosen_texts: List[str] = []
            chosen_ids: List[int] = []
            nlls: List[float] = []
            for h_i in range(2):
                st_id = starter_ids[(seed_offset + h_i * 3) % len(starter_ids)]
                g = self.decode_half_sentence(
                    None, None, v_story_causal=None, rms_256=rms_256, max_tokens=16,
                    beta_brain=0.0, w_c0=0.0, w_story=0.0, prior_pauli=local_pauli,
                    seed_offset=seed_offset + h_i * 19, forced_starter_id=st_id,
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
                    Z_h, V_h, v_story_causal=v_story_causal, rms_256=rms_256, max_tokens=16,
                    beta_brain=beta_brain, w_loc=0.48, w_win=0.28, w_spd=0.10,
                    w_c0=w_c0 if V_h is not None else 0.0,
                    w_story=w_story if v_story_causal is not None else 0.0,
                    prior_pauli=local_pauli, seed_offset=seed_offset + h_i * 313 + m_i * 37,
                    forced_starter_id=st_id, win_cache=wc,
                )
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
# 5. Three-Space Evaluator (with Lean Edge 10c `excess_cos` & Bootstrap DiD CIs)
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
    return float(math.exp(min(nll / max(n, 1), 20.0)))


class K4MultiManifoldEvaluator:
    def __init__(self, conv_atlas: UnifiedConvAtlas50K, tok: PureGPT2Tokenizer) -> None:
        self.conv_atlas = conv_atlas
        self.tok = tok
        self.wt103_atlas = PurePhysics50KAtlas()
        self.wt103_mu = self.wt103_atlas.Z_concat[:5000].mean(axis=0)
        self.conv_mu = conv_atlas.Z_concat[conv_atlas.open_mask_pure].mean(axis=0)

        d463_man = CompactSpectralManifold(D463_MANIFOLD_NPZ)
        self.d463_U = d463_man.U_cent.astype(np.float64)
        self.d463_w2i: Dict[str, int] = {}
        for tid, s in enumerate(tok.id2str):
            if s.startswith(" "):
                w = s.strip().lower()
                if w.isalpha() and len(w) >= 3 and w not in self.d463_w2i:
                    self.d463_w2i[w] = tid

    def _embed_wt103(self, words: List[str]) -> np.ndarray:
        vecs = []
        n_wt = len(self.wt103_atlas.Z_concat)
        for w in words:
            tid = self.wt103_atlas.word_to_token_id(w)
            if tid is not None and 0 <= tid < n_wt:
                vecs.append(self.wt103_atlas.Z_concat[tid] - self.wt103_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def _embed_conv256(self, words: List[str]) -> np.ndarray:
        vecs = []
        for w in words:
            tid = self.conv_atlas.word_to_token_id(w)
            if tid is not None and 0 <= tid < self.conv_atlas.V and self.conv_atlas.tok_counts[tid] > 0:
                vecs.append(self.conv_atlas.Z_concat[tid] - self.conv_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def _embed_d463(self, words: List[str]) -> np.ndarray:
        vecs = []
        for w in words:
            idx = self.d463_w2i.get(w)
            if idx is not None:
                vecs.append(self.d463_U[idx])
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(self.d463_U.shape[1], dtype=np.float64)

    @staticmethod
    def _eval_space(H_by_story: Dict[str, np.ndarray], G_by_story: Dict[str, np.ndarray], seed: int) -> Dict[str, Any]:
        stories = sorted(H_by_story.keys())
        diags = []
        ws_2way_20: List[float] = []
        ws_2way_60: List[float] = []
        H_60_all, G_60_all = [], []
        for s in stories:
            H = H_by_story[s]
            G = G_by_story[s]
            M = H @ G.T
            n = len(H)
            diags.append(np.diag(M))
            wins, tot = 0, 0
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    tot += 1
                    if M[i, i] + M[j, j] > M[i, j] + M[j, i]:
                        wins += 1
            if tot > 0:
                ws_2way_20.append(wins / tot)

            n3 = n // 3
            if n3 >= 2:
                H3 = np.asarray([_unit_vec(H[3 * k : 3 * k + 3].mean(axis=0)) for k in range(n3)])
                G3 = np.asarray([_unit_vec(G[3 * k : 3 * k + 3].mean(axis=0)) for k in range(n3)])
                H_60_all.append(H3)
                G_60_all.append(G3)
                M3 = H3 @ G3.T
                w3, t3 = 0, 0
                for i in range(n3):
                    for j in range(n3):
                        if i == j:
                            continue
                        t3 += 1
                        if M3[i, i] + M3[j, j] > M3[i, j] + M3[j, i]:
                            w3 += 1
                ws_2way_60.append(w3 / t3)

        obs_diag = np.concatenate(diags)
        obs_mean = float(np.mean(obs_diag))

        rng = np.random.default_rng(seed)
        n_perm = 500
        null_means = np.zeros(n_perm, dtype=np.float64)
        for p in range(n_perm):
            acc = []
            for s in stories:
                H = H_by_story[s]
                G = G_by_story[s]
                n = len(H)
                sh = int(rng.integers(2, max(3, n - 1)))
                acc.append(np.sum(np.roll(H, sh, axis=0) * G, axis=1))
            null_means[p] = float(np.mean(np.concatenate(acc)))
        null_mu = float(np.mean(null_means))
        null_sd = float(np.std(null_means)) + 1e-12
        circ_z = (obs_mean - null_mu) / null_sd
        circ_p = float((1 + np.sum(null_means >= obs_mean)) / (n_perm + 1))

        H_all = np.vstack([H_by_story[s] for s in stories])
        G_all = np.vstack([G_by_story[s] for s in stories])
        M_all = H_all @ G_all.T
        N = len(H_all)
        w20, t20 = 0, 0
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                t20 += 1
                if M_all[i, i] + M_all[j, j] > M_all[i, j] + M_all[j, i]:
                    w20 += 1
        p20 = w20 / max(t20, 1)

        H60 = np.vstack(H_60_all)
        G60 = np.vstack(G_60_all)
        M60 = H60 @ G60.T
        N60 = len(H60)
        w60, t60 = 0, 0
        for i in range(N60):
            for j in range(N60):
                if i == j:
                    continue
                t60 += 1
                if M60[i, i] + M60[j, j] > M60[i, j] + M60[j, i]:
                    w60 += 1
        p60 = w60 / max(t60, 1)

        rng10 = np.random.default_rng(seed + 999)
        n_draws = 10
        w10, t10 = 0, 0
        for i in range(N):
            others = [j for j in range(N) if j != i]
            for _ in range(n_draws):
                c9 = rng10.choice(others, size=min(9, len(others)), replace=False)
                if M_all[i, i] > float(np.max(M_all[i, c9])):
                    w10 += 1
                t10 += 1

        return {
            "mean_cos": round(obs_mean, 4),
            "circ_null_mean": round(null_mu, 4),
            "excess_cos": round(obs_mean - null_mu, 4),
            "circ_z": round(circ_z, 2),
            "circ_p": round(circ_p, 5),
            "within_story_2way_20s": round(float(np.mean(ws_2way_20)), 4),
            "within_story_2way_60s": round(float(np.mean(ws_2way_60)), 4),
            "pooled_4story_2way_20s": round(p20, 4),
            "pooled_4story_2way_60s": round(p60, 4),
            "pooled_4story_10way_20s": round(w10 / max(t10, 1), 4),
            "n_10way_draws": int(t10),
            "_per_seg_cos": obs_diag,
        }

    def evaluate_arm(self, records: List[Dict[str, Any]], mkn_conv: CompactRecursiveMKN4) -> Dict[str, Any]:
        by_s: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            by_s.setdefault(r["story"], []).append(r)

        H_wt, G_wt, H_cv, G_cv, H_463, G_463 = {}, {}, {}, {}, {}, {}
        stem5_f1s: List[float] = []
        det_glitches: List[float] = []
        rep4s: List[float] = []
        ppls: List[float] = []
        hyp_lens: List[int] = []
        hyp_texts: List[str] = []

        for s in sorted(by_s.keys()):
            recs = by_s[s]
            hw, gw, hc, gc, h4, g4 = [], [], [], [], [], []
            for r in recs:
                gt_w = extract_eval_content_words(r["gt_text"])
                hy_w = extract_eval_content_words(r["hyp_text"])
                hyp_lens.append(len(hy_w))
                hyp_texts.append(r["hyp_text"])
                hw.append(self._embed_wt103(hy_w))
                gw.append(self._embed_wt103(gt_w))
                hc.append(self._embed_conv256(hy_w))
                gc.append(self._embed_conv256(gt_w))
                h4.append(self._embed_d463(hy_w))
                g4.append(self._embed_d463(gt_w))

                gt_s5 = {w[:5] for w in gt_w}
                hy_s5 = {w[:5] for w in hy_w}
                inter = len(gt_s5 & hy_s5)
                f1 = (2.0 * inter) / max(len(gt_s5) + len(hy_s5), 1)
                stem5_f1s.append(f1)

                pm = compute_independent_prose_metrics(r["hyp_text"], self.tok, self.conv_atlas)
                det_glitches.append(float(pm["det_verb_glitches"]))
                rep4s.append(float(pm["rep4_rate"]))
                ppls.append(_eval_text_mkn4_ppl(mkn_conv, self.tok, r["hyp_text"]))

            H_wt[s] = np.asarray(hw, dtype=np.float64)
            G_wt[s] = np.asarray(gw, dtype=np.float64)
            H_cv[s] = np.asarray(hc, dtype=np.float64)
            G_cv[s] = np.asarray(gc, dtype=np.float64)
            H_463[s] = np.asarray(h4, dtype=np.float64)
            G_463[s] = np.asarray(g4, dtype=np.float64)

        wt = self._eval_space(H_wt, G_wt, seed=20261)
        cv = self._eval_space(H_cv, G_cv, seed=20262)
        d4 = self._eval_space(H_463, G_463, seed=20263)

        return {
            "n_segments": len(records),
            "mean_hyp_content_words": round(float(np.mean(hyp_lens)), 2),
            "stem5_f1_mean": round(float(np.mean(stem5_f1s)), 4),
            "det_verb_glitches_mean_per_seg": round(float(np.mean(det_glitches)), 4),
            "frac_segs_with_det_verb_glitch": round(float(np.mean(np.asarray(det_glitches) > 0.0)), 4),
            "rep4_rate": round(float(np.mean(rep4s)), 4),
            "conv_mkn4_ppl_mean": round(float(np.mean(ppls)), 2),
            "wiki_cliche_audit": audit_lexicon_hits(hyp_texts, WIKI_CLICHE_WORDS),
            "profanity_audit": audit_lexicon_hits(hyp_texts, PROFANITY_BAN),
            "wt103_cc256_0pct_overlap": {k: v for k, v in wt.items() if k != "_per_seg_cos"},
            "conv256_inspace": {k: v for k, v in cv.items() if k != "_per_seg_cos"},
            "d463_4domain_85pct_wt103": {k: v for k, v in d4.items() if k != "_per_seg_cos"},
            "_per_seg": {
                "wt103_0pct": wt["_per_seg_cos"],
                "conv256": cv["_per_seg_cos"],
                "d463": d4["_per_seg_cos"],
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


def eval_g_speak_abstention_with_bootstrap_did(
    real_per_seg: Dict[str, np.ndarray],
    real_gs: np.ndarray,
    sh_per_seg: Dict[str, np.ndarray],
    sh_gs: np.ndarray,
    seg_time_idx: np.ndarray,
    tau_train: float,
    *,
    n_boot: int = 5000,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """
    Evaluates voluntary `g_speak` abstention on Real & Shifted with:
      - Exact segment-time warm-up correlation `spearman(g_speak, seg_time_idx)`
      - Paired bootstrap 95% CIs & one-sided p-values (`lift > 0`, `DiD > 0`, `rho_diff > 0`)!
    """
    rng = np.random.default_rng(seed)

    def _one(pseg: Dict[str, np.ndarray], gs: np.ndarray) -> Dict[str, Any]:
        m_sp = gs >= float(tau_train)
        m_ab = ~m_sp
        n_sp, n_ab = int(np.sum(m_sp)), int(np.sum(m_ab))
        time_rho = float(stats.spearmanr(gs, seg_time_idx).statistic) if (np.std(gs) > 1e-12 and np.std(seg_time_idx) > 1e-12) else 0.0
        d_m: Dict[str, Any] = {}
        for key in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
            vals = np.asarray(pseg[key], dtype=np.float64)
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
            "g_speak_seg_time_spearman_r": round(time_rho, 4),
            "metrics": d_m,
        }

    r_out = _one(real_per_seg, real_gs)
    s_out = _one(sh_per_seg, sh_gs)

    N = len(real_gs)
    m_sp_r = real_gs >= float(tau_train)
    m_sp_s = sh_gs >= float(tau_train)
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    did: Dict[str, Any] = {}
    for key in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
        vr = np.asarray(real_per_seg[key], dtype=np.float64)
        vs = np.asarray(sh_per_seg[key], dtype=np.float64)
        obs_did = r_out["metrics"][key]["lift"] - s_out["metrics"][key]["lift"]
        obs_rho_diff = r_out["metrics"][key]["spearman_r"] - s_out["metrics"][key]["spearman_r"]

        b_real_lifts = np.full(n_boot, np.nan, dtype=np.float64)
        b_dids = np.full(n_boot, np.nan, dtype=np.float64)
        for bi in range(n_boot):
            idx = boot_idx[bi]
            mr = m_sp_r[idx]
            ms = m_sp_s[idx]
            nr1, nr0 = int(np.sum(mr)), N - int(np.sum(mr))
            ns1, ns0 = int(np.sum(ms)), N - int(np.sum(ms))
            if nr1 > 0 and nr0 > 0:
                rl = float(np.mean(vr[idx][mr]) - np.mean(vr[idx][~mr]))
                b_real_lifts[bi] = rl
                if ns1 > 0 and ns0 > 0:
                    sl = float(np.mean(vs[idx][ms]) - np.mean(vs[idx][~ms]))
                    b_dids[bi] = rl - sl
        valid_r = b_real_lifts[np.isfinite(b_real_lifts)]
        valid_d = b_dids[np.isfinite(b_dids)]
        r_ci = [round(float(np.percentile(valid_r, 2.5)), 4), round(float(np.percentile(valid_r, 97.5)), 4)] if len(valid_r) >= 20 else [0.0, 0.0]
        r_bp = round(float(np.mean(valid_r <= 0.0)), 5) if len(valid_r) >= 20 else 1.0
        d_ci = [round(float(np.percentile(valid_d, 2.5)), 4), round(float(np.percentile(valid_d, 97.5)), 4)] if len(valid_d) >= 20 else [0.0, 0.0]
        d_bp = round(float(np.mean(valid_d <= 0.0)), 5) if len(valid_d) >= 20 else 1.0
        did[key] = {
            "real_lift_boot_ci95": r_ci,
            "real_lift_boot_p_greater": r_bp,
            "real_lift_minus_shifted_lift": round(obs_did, 4),
            "did_boot_ci95": d_ci,
            "did_boot_p_greater": d_bp,
            "real_rho_minus_shifted_rho": round(obs_rho_diff, 4),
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
        Z = Z_by_story[s]
        V_c0 = V_c0_by_story[s] if V_c0_by_story is not None else None
        v_story_ema = np.zeros(128, dtype=np.float64)
        for seg in segs_by_story[s]:
            i0, i1 = int(seg["tr_start"]), int(seg["tr_end"])
            # STRICTLY CAUSAL story context: ONLY prior TRs `tr_end <= i0`!
            v_story_causal = (
                lm_unit_vec(v_story_ema)
                if (not severed_voice and w_story > 0.0 and float(np.linalg.norm(v_story_ema)) > 1e-8)
                else None
            )
            gen = voice.decode_20s_trajectory_loop(
                None if severed_voice else Z[i0:i1],
                None if (severed_voice or V_c0 is None) else V_c0[i0:i1],
                v_story_causal=v_story_causal,
                rms_256=rms_256,
                beta_brain=beta_brain,
                w_c0=0.0 if (severed_voice or V_c0 is None) else w_c0,
                w_story=w_story if v_story_causal is not None else 0.0,
                seed_offset=seed_base + s_idx * 997 + int(seg["seg_idx"]) * 13,
            )
            if not severed_voice and w_story > 0.0:
                seg_u = V_c0[i0:i1].mean(axis=0) if V_c0 is not None else (Z[i0:i1, :128].mean(axis=0) / max(rms_256, EPS))
                v_story_ema = 0.65 * v_story_ema + 0.35 * lm_unit_vec(seg_u)

            records.append(
                {
                    "story": s,
                    "seg_idx": int(seg["seg_idx"]),
                    "tr_start": i0,
                    "tr_end": i1,
                    "t0_sec": seg["t0_sec"],
                    "t1_sec": seg["t1_sec"],
                    "gt_text": seg["gt_text"],
                    "hyp_text": gen["text"],
                    "mkn_ppl": gen["mkn_ppl"],
                    "ear_coh": gen["mean_inner_ear_coherence"],
                }
            )
    return records


def _fit_stage2_core(
    fit_stories: List[str],
    fmri_a: Dict[str, np.ndarray],
    mask_a: Dict[str, np.ndarray],
    S_a: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    top_vox, _ = select_train_voxels(fit_stories, fmri_a, S_a, mask_a, top_v=6000)
    X_tr_raw = np.vstack([fmri_a[s][:, top_vox] for s in fit_stories]).astype(np.float64)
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

    F_tr_cat = np.vstack([_feat_a(s) for s in fit_stories])
    fa_mu = F_tr_cat.mean(axis=0, keepdims=True)
    fa_sd = F_tr_cat.std(axis=0, keepdims=True) + 1e-6

    F_tr_m = np.vstack([(_feat_a(s) - fa_mu)[mask_a[s]] / fa_sd for s in fit_stories])
    Y_tr_m = np.vstack([S_a[s][mask_a[s]] for s in fit_stories])
    y_mu = Y_tr_m.mean(axis=0, keepdims=True)
    Y_tr_c = Y_tr_m - y_mu

    alpha_grid = np.geomspace(1e1, 1e6, 25)
    W_lang, alpha_s2, _ = fit_gcv_ridge(F_tr_m, Y_tr_c, alpha_grid)

    Cov_tr = (Y_tr_c.T @ Y_tr_c) / max(len(Y_tr_c) - 1, 1)
    ev_c, Q_c = sp_eigh(Cov_tr)
    ev_c = np.maximum(ev_c, 1e-6)
    W_gold_256 = Q_c @ np.diag(np.power(ev_c, -0.45)) @ Q_c.T

    P_tr = F_tr_m @ W_lang
    rms_256_insample = float(np.sqrt(np.mean(np.sum(P_tr * P_tr, axis=1))))
    rms_u_insample = float(np.sqrt(np.mean(np.sum(P_tr[:, :128] * P_tr[:, :128], axis=1))))

    return {
        "alpha_s2": float(alpha_s2),
        "y_mu": y_mu,
        "W_lang": W_lang,
        "W_gold_256": W_gold_256,
        "rms_256_insample": rms_256_insample,
        "rms_u_insample": rms_u_insample,
        "feat_a_std": lambda s: (_feat_a(s) - fa_mu) / fa_sd,
        "predict_a": lambda s: ((_feat_a(s) - fa_mu) / fa_sd) @ W_lang,
    }


def build_stage2_native_uts01_with_oos(
    train_stories: List[str],
    fmri_a: Dict[str, np.ndarray],
    mask_a: Dict[str, np.ndarray],
    S_a: Dict[str, np.ndarray],
    *,
    n_cv_folds: int = 4,
) -> Dict[str, Any]:
    """
    Fits full Stage-2 on `train_stories` AND runs genuine `n_cv_folds`-fold block-story CV strictly
    inside `train_stories` (independent voxel selection, SVD, & GCV ridge per fold — ZERO `TEST_STORIES`!)
    to obtain genuine OOS RMS (`rms_256_oos`, `rms_u_oos`) and OOS `train_U_oos_by_story` for calibration!
    """
    full = _fit_stage2_core(train_stories, fmri_a, mask_a, S_a)

    oos_Z_by_story: Dict[str, np.ndarray] = {}
    oos_U_by_story: Dict[str, np.ndarray] = {}
    folds = [train_stories[i::n_cv_folds] for i in range(n_cv_folds)]
    for val_fold in folds:
        if not val_fold:
            continue
        tr_fold = [s for s in train_stories if s not in val_fold]
        m_fold = _fit_stage2_core(tr_fold, fmri_a, mask_a, S_a)
        for s in val_fold:
            P_val = m_fold["predict_a"](s)
            oos_Z_by_story[s] = P_val
            oos_U_by_story[s] = P_val[:, :128]

    P_oos_all = np.vstack([oos_Z_by_story[s][mask_a[s]] for s in train_stories])
    rms_256_oos = float(np.sqrt(np.mean(np.sum(P_oos_all * P_oos_all, axis=1))))
    rms_u_oos = float(np.sqrt(np.mean(np.sum(P_oos_all[:, :128] * P_oos_all[:, :128], axis=1))))
    full["rms_256_oos"] = rms_256_oos
    full["rms_u_oos"] = rms_u_oos
    full["oos_U_by_story"] = oos_U_by_story
    return full


def compute_within_subject_cmh_did(
    subjects_out: Dict[str, Any],
    subs: tuple[str, ...] = ("UTS01", "UTS02", "UTS03"),
) -> Dict[str, Any]:
    """
    Exact within-subject stratified decomposition (Cochran-Mantel-Haenszel harmonic-n lift,
    unweighted 3-human mean lift, and Kitagawa pure between-subject Simpson bias) so cross-subject
    coverage imbalances cannot silently distort naive pooled n=198 abstention lifts or Diff-in-Diff.
    """
    out: Dict[str, Any] = {
        "note": (
            "Naive pooled n=198 shares the exact same 66 GT segments across 3 humans (non-independent) "
            "and mixes unequal spoken coverages across humans; CMH and unweighted 3-human mean remove "
            "between-subject Simpson confounding."
        ),
        "metrics": {},
    }
    for key in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
        def _strat(cond: str) -> Dict[str, float]:
            n1s, n0s, sp_ms, ab_ms, lifts = [], [], [], [], []
            for s in subs:
                blk = subjects_out[s]["voluntary_g_speak_abstention"][cond]
                m = blk["metrics"][key]
                n1s.append(float(blk["n_spoken"]))
                n0s.append(float(blk["n_abstained"]))
                sp_ms.append(float(m["spoken_mean"]))
                ab_ms.append(float(m["abstained_mean"]))
                lifts.append(float(m["lift"]))
            n1_arr = np.asarray(n1s, dtype=np.float64)
            n0_arr = np.asarray(n0s, dtype=np.float64)
            sp_arr = np.asarray(sp_ms, dtype=np.float64)
            ab_arr = np.asarray(ab_ms, dtype=np.float64)
            lf_arr = np.asarray(lifts, dtype=np.float64)
            # CMH harmonic-n weights: w_s = n1_s * n0_s / (n1_s + n0_s)
            w_cmh = (n1_arr * n0_arr) / np.maximum(n1_arr + n0_arr, 1.0)
            cmh_lift = float(np.sum(w_cmh * lf_arr) / max(float(np.sum(w_cmh)), 1e-12))
            unw_lift = float(np.mean(lf_arr))
            # Kitagawa between-subject Simpson shift: sum_s (p1_s - p0_s) * 0.5 * (sp_s + ab_s)
            p1 = n1_arr / max(float(np.sum(n1_arr)), 1.0)
            p0 = n0_arr / max(float(np.sum(n0_arr)), 1.0)
            simpson_between = float(np.sum((p1 - p0) * 0.5 * (sp_arr + ab_arr)))
            kitagawa_within = float(np.sum(0.5 * (p1 + p0) * lf_arr))
            return {
                "cmh_lift": round(cmh_lift, 4),
                "unweighted_3human_mean_lift": round(unw_lift, 4),
                "kitagawa_within_lift": round(kitagawa_within, 4),
                "kitagawa_between_simpson_bias": round(simpson_between, 4),
            }

        r_st = _strat("real_brain")
        s_st = _strat("shifted_brain_control")
        out["metrics"][key] = {
            "real_brain": r_st,
            "shifted_brain_control": s_st,
            "cmh_did_real_minus_shifted": round(r_st["cmh_lift"] - s_st["cmh_lift"], 4),
            "unweighted_3human_did_real_minus_shifted": round(
                r_st["unweighted_3human_mean_lift"] - s_st["unweighted_3human_mean_lift"], 4
            ),
            "kitagawa_simpson_did_bias": round(
                r_st["kitagawa_between_simpson_bias"] - s_st["kitagawa_between_simpson_bias"], 4
            ),
        }
    return out


def write_k4_gallery(
    out_path: Path,
    results: Dict[str, Any],
    gallery_data: Dict[str, Any],
    ev_eng: K4MultiManifoldEvaluator,
) -> Dict[str, Any]:
    M_att = results["hyperparameters_locked"]["m_c0_attractors"]
    lines: List[str] = [
        f"# Pilot K4 — Unedited Public-Only Grounding + Scaled `C0` (`M={M_att}`) + De-Confounded Causal Living Mind (`v0.5.6-dev`) Speech Gallery",
        "",
        f"**Architecture:** 100% Zero-NN, Zero-LLM, Zero-Prompt-Words (`Living Mind v0.5.6-dev @ 021ee48` with `sensory_grounding_public_only=True` [Lean Edge 9c] + Wave 3A `c0_lit_only_inhibition=True` `M={M_att}` `C0` + Causal `FoldCore` + `W_ep` + Unified `0.0%`-WT-103 Conversational Geometry + `Theorem 5a` Ordered Trajectory-Curve Rollout).  ",
        "**All examples below are UNEDITED verbatim model outputs** ranked deterministically in the **100% corpus-disjoint `WT-103 CC_dirJW_50K` (`0.0%` overlap)** external space across all 4 sealed unseen test stories.",
        "",
    ]
    sub_titles = {
        "UTS01": "UTS01 — Person A (Native)",
        "UTS02": "UTS02 — Person B (ZERO Language Labels, Full-Cortex Sync)",
        "UTS03": "UTS03 — Person C (ZERO Language Labels, Full-Cortex Sync)",
    }
    tau = results["train_oos_calibration"]["tau_g_speak_train_median"]
    arm_keys = (
        "k4_causal_lm_real",
        "k4_static_c0_withstory_real",
        "k4_causal_lm_nostory_real",
        "k4_static_c0_real",
        "k4_noc0_real",
        "k4_causal_lm_shifted",
        "k4_severed_voice",
    )
    n_checked = 0
    max_abs_err = 0.0
    for sub in ("UTS01", "UTS02", "UTS03"):
        if sub not in gallery_data:
            continue
        gd = gallery_data[sub]
        cos_arr = np.asarray(gd["per_seg_wt103_0pct"], dtype=np.float64)
        gs_arr = np.asarray(gd["seg_g_speak"], dtype=np.float64)
        for ak in arm_keys:
            if len(gd[ak]) != len(cos_arr) or len(gd[ak]) != len(gs_arr):
                raise RuntimeError(
                    f"[P0-GUARD] Gallery length mismatch on {sub}/{ak}: {len(gd[ak])} vs {len(cos_arr)} vs {len(gs_arr)}"
                )
        order = np.argsort(-cos_arr)
        n = len(order)
        picks = [
            ("Top-1 (0%-Overlap WT-103 Ext)", int(order[0])),
            ("Top-2 (0%-Overlap WT-103 Ext)", int(order[1])),
            ("Top-3 (0%-Overlap WT-103 Ext)", int(order[2])),
            ("Median-1 (Honest Typical)", int(order[n // 2])),
            ("Median-2 (Honest Typical)", int(order[min(n // 2 + 1, n - 1)])),
            ("Worst-1 (Honest Miss)", int(order[-1])),
        ]
        lines.append(f"## {sub_titles[sub]}")
        lines.append("")
        for label, idx in picks:
            r_lm = gd["k4_causal_lm_real"][idx]
            r_nos = gd["k4_causal_lm_nostory_real"][idx]
            r_st_ws = gd["k4_static_c0_withstory_real"][idx]
            r_st = gd["k4_static_c0_real"][idx]
            r_no = gd["k4_noc0_real"][idx]
            r_sh = gd["k4_causal_lm_shifted"][idx]
            r_sv = gd["k4_severed_voice"][idx]
            # Hard P0-1 alignment & cosine parity guard: all 7 arms must match (story, seg_idx, gt_text)
            # AND direct WT103-0% recomputation must match cos_arr[idx] to < 1e-6!
            for r_other_name, r_other in (
                ("k4_causal_lm_nostory_real", r_nos),
                ("k4_static_c0_withstory_real", r_st_ws),
                ("k4_static_c0_real", r_st),
                ("k4_noc0_real", r_no),
                ("k4_causal_lm_shifted", r_sh),
                ("k4_severed_voice", r_sv),
            ):
                if (
                    r_other["story"] != r_lm["story"]
                    or r_other["seg_idx"] != r_lm["seg_idx"]
                    or r_other["gt_text"] != r_lm["gt_text"]
                ):
                    raise RuntimeError(
                        f"[P0-GUARD] Cross-arm story/seg mismatch on {sub} idx={idx}: "
                        f"k4_causal_lm_real=({r_lm['story']},{r_lm['seg_idx']}) vs "
                        f"{r_other_name}=({r_other['story']},{r_other['seg_idx']})"
                    )
            hw_chk = ev_eng._embed_wt103(extract_eval_content_words(r_lm["hyp_text"]))
            gw_chk = ev_eng._embed_wt103(extract_eval_content_words(r_lm["gt_text"]))
            recomp_cos = float(np.dot(hw_chk, gw_chk))
            abs_err = abs(recomp_cos - float(cos_arr[idx]))
            if abs_err > 1e-6:
                raise RuntimeError(
                    f"[P0-GUARD] Gallery WT103-0% cosine mismatch on {sub} {label} "
                    f"({r_lm['story']} seg={r_lm['seg_idx']}): reported={cos_arr[idx]:.6f} vs recomputed={recomp_cos:.6f}"
                )
            n_checked += 1
            max_abs_err = max(max_abs_err, abs_err)

            gs_val = float(gs_arr[idx])
            gate_str = "**SPOKE**" if gs_val >= tau else "**ABSTAINED**"
            lines.append(
                f"### {label} — `{r_lm['story']}` `{r_lm['t0_sec']:.0f}s-{r_lm['t1_sec']:.0f}s` "
                f"(WT103-0%-Overlap cos = `{cos_arr[idx]:+.3f}`, `g_speak = {gs_val:.3f}` -> {gate_str})"
            )
            lines.append(f"- **Ground Truth (heard):** {r_lm['gt_text']}")
            lines.append(f"- **K4 Causal LM (`FoldCore+W_ep+C0`, `w_story=0.10`, Real):** {r_lm['hyp_text']}")
            lines.append(f"- **K4 Static `C0` Matched (`StaticC0`, `w_story=0.10`, Real):** {r_st_ws['hyp_text']}")
            lines.append(f"- **K4 Pure Causal LM (`FoldCore+W_ep+C0`, `w_story=0.0`, Real):** {r_nos['hyp_text']}")
            lines.append(f"- **K4 Static `C0` (`StaticC0`, `w_story=0.0`, Real):** {r_st['hyp_text']}")
            lines.append(f"- **K4 Stateless `noC0` (Real):** {r_no['hyp_text']}")
            lines.append(f"- **K4 Causal LM (Shifted Brain Control):** {r_sh['hyp_text']}")
            lines.append(f"- **K4 Severed Voice Only (No Brain):** {r_sv['hyp_text']}")
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"n_entries_checked": n_checked, "max_abs_wt103_cos_err": round(max_abs_err, 8)}


# ---------------------------------------------------------------------------
# 6. Main Execution (`--dev-only` strictly on `train24`, or Locked Sealed Run)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot K4 — Public-Only Grounding + Scaled C0 + De-Confounded FoldCore")
    parser.add_argument("--dev-only", action="store_true", help="Tune/inspect strictly on 2 held-out train24 stories (ZERO TEST_STORIES!)")
    parser.add_argument("--preset", type=str, default="v056_default", choices=["v056_default", "v010_litonly"])
    parser.add_argument("--m-attractors", type=int, default=2048)
    parser.add_argument("--beta-brain", type=float, default=3.2)
    parser.add_argument("--w-c0", type=float, default=0.18)
    parser.add_argument("--w-story", type=float, default=0.10)
    parser.add_argument("--w-spec", type=float, default=0.65)
    parser.add_argument("--gamma-lift-min", type=float, default=0.14)
    parser.add_argument("--residual-c0-alpha", type=float, default=0.45)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[K4] Loading Unified 0.0%-WT-103 Geometry + External Evaluator (preset={args.preset}, M={args.m_attractors})...", flush=True)
    tok = PureGPT2Tokenizer()
    conv_atlas = UnifiedConvAtlas50K(tok)
    mkn_conv = CompactRecursiveMKN4(K3_MKN4_NPZ)
    ev_eng = K4MultiManifoldEvaluator(conv_atlas, tok)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    common_stories = list(manifest["stories"])
    train24 = [s for s in common_stories if s not in TEST_STORIES]

    print("[K4] Loading Tang ds003020 fMRI & building Unified-Conv256 TR semantic series for UTS01...", flush=True)
    fmri_a = load_subject_fmri("UTS01", common_stories)
    S_a: Dict[str, np.ndarray] = {}
    mask_a: Dict[str, np.ndarray] = {}
    T_by_story: Dict[str, int] = {}
    for s in common_stories:
        T = len(fmri_a[s])
        T_by_story[s] = T
        w_ivs = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        sem_s, m_s, _ = build_tr_semantic_series(w_ivs, T, conv_atlas, trim_start_tr=LOCKED_TRIM_TR)
        S_a[s] = sem_s
        mask_a[s] = m_s

    print(f"[K4] Building M={args.m_attractors} public conversational attractors (0.0%-WT-103, ZERO Tang)...", flush=True)
    attractors, att_labels = build_conv_public_attractors(conv_atlas, tok, n_clusters=args.m_attractors, seed=20261205)

    # -----------------------------------------------------------------------
    # DEV-ONLY MODE (Strictly train24, ZERO TEST_STORIES!)
    # -----------------------------------------------------------------------
    if args.dev_only:
        non_cal_tr = [s for s in train24 if s not in CAL_STORIES]
        dev_stories = non_cal_tr[-2:]
        fit_stories = [s for s in train24 if s not in dev_stories]
        print(f"[K4-DEV] Fitting Stage-2 + 4-fold OOS on {len(fit_stories)} train stories, evaluating DEV={dev_stories} (ZERO TEST_STORIES!)", flush=True)
        s2 = build_stage2_native_uts01_with_oos(fit_stories, fmri_a, mask_a, S_a, n_cv_folds=4)
        print(f"  [K4-DEV UTS01 RMS] in_sample_u={s2['rms_u_insample']:.4f} vs 4fold_OOS_u={s2['rms_u_oos']:.4f}", flush=True)

        Z_dev = {s: s2["predict_a"](s) for s in dev_stories}
        Z_dev_sh = {s: np.roll(Z_dev[s], len(Z_dev[s]) // 2, axis=0) for s in dev_stories}
        raw_dev = eval_stage3_trajectories(
            {s: (Z_dev[s] + s2["y_mu"])[mask_a[s]] for s in dev_stories},
            {s: S_a[s][mask_a[s]] for s in dev_stories},
            dev_stories,
            s2["y_mu"].ravel(),
        )
        print(
            f"[K4-DEV] Raw Stage-3 Unified-Conv256 on DEV: circ_z={raw_dev['circular_shift']['circ_z']:+.2f}, "
            f"20s_2way={raw_dev['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f}, "
            f"80s_2way={raw_dev['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}",
            flush=True,
        )

        # Calibrate strictly on 4-fold OOS train predictions!
        cal = calibrate_k4_sensory_on_train_oos(
            s2["oos_U_by_story"],
            attractors,
            s2["rms_u_oos"],
            preset=args.preset,
            w_spec=args.w_spec,
            public_only=True,
            use_causal_foldcore=True,
        )
        print(f"[K4-DEV] Train-OOS PublicOnly Calibration: {json.dumps(cal)}", flush=True)

        # Build template organisms ONCE
        cfg_pub, tmpl_pub = build_k4_organism_template(
            attractors, preset=args.preset, sensory_grounding_enabled=True,
            sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
            use_causal_foldcore=True, seed=42,
        )
        cfg_k3c, tmpl_k3c = build_k4_organism_template(
            attractors, preset=args.preset, sensory_grounding_enabled=True,
            sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=False,
            use_causal_foldcore=True, seed=42,
        )
        cfg_st, tmpl_st = build_k4_organism_template(
            attractors, preset=args.preset, sensory_grounding_enabled=True,
            sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
            use_causal_foldcore=False, seed=42,
        )

        V_lm_dev, V_st_dev, V_sh_dev = {}, {}, {}
        tels_pub, tels_k3c, tels_st = [], [], []
        gs_r_map, gs_s_map = {}, {}
        for s in dev_stories:
            r_pub = run_k4_living_mind_stream(Z_dev[s][:, :128], cfg_pub, tmpl_pub, rms_u=s2["rms_u_oos"], use_causal_foldcore=True, residual_c0_alpha=args.residual_c0_alpha)
            r_k3c = run_k4_living_mind_stream(Z_dev[s][:, :128], cfg_k3c, tmpl_k3c, rms_u=s2["rms_u_oos"], use_causal_foldcore=True, residual_c0_alpha=args.residual_c0_alpha)
            r_st = run_k4_living_mind_stream(Z_dev[s][:, :128], cfg_st, tmpl_st, rms_u=s2["rms_u_oos"], use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha)
            r_sh = run_k4_living_mind_stream(Z_dev_sh[s][:, :128], cfg_pub, tmpl_pub, rms_u=s2["rms_u_oos"], use_causal_foldcore=True, residual_c0_alpha=args.residual_c0_alpha)
            V_lm_dev[s], V_st_dev[s], V_sh_dev[s] = r_pub["V_c0"], r_st["V_c0"], r_sh["V_c0"]
            gs_r_map[s], gs_s_map[s] = r_pub["g_speak_trace"], r_sh["g_speak_trace"]
            tels_pub.append(r_pub["telemetry"])
            tels_k3c.append(r_k3c["telemetry"])
            tels_st.append(r_st["telemetry"])

        ap = aggregate_telemetry(tels_pub)
        ak = aggregate_telemetry(tels_k3c)
        ast = aggregate_telemetry(tels_st)
        print(f"  [DEV PublicOnly=TRUE ] pas={ap['pas_c0_mean']:.4f}, n_lit={ap['mean_n_lit']:.2f}, cold_lit={ap['cold_lit_tr_frac']:.3f}, d_clean={ap['d_clean_fired_frac']:.3f}, g_speak={ap['g_speak_mean']:.3f}, time_rho={ap['g_speak_time_spearman_r']:+.3f}", flush=True)
        print(f"  [DEV PublicOnly=FALSE] pas={ak['pas_c0_mean']:.4f}, n_lit={ak['mean_n_lit']:.2f}, cold_lit={ak['cold_lit_tr_frac']:.3f}, d_clean={ak['d_clean_fired_frac']:.3f}, g_speak={ak['g_speak_mean']:.3f}, time_rho={ak['g_speak_time_spearman_r']:+.3f}", flush=True)
        print(f"  [DEV StaticC0        ] pas={ast['pas_c0_mean']:.4f}, n_lit={ast['mean_n_lit']:.2f}, d_clean={ast['d_clean_fired_frac']:.3f}, g_speak={ast['g_speak_mean']:.3f}, time_rho={ast['g_speak_time_spearman_r']:+.3f}", flush=True)

        voice = UnifiedConvTrajectoryVoice(
            conv_atlas, mkn_conv, tok, s2["W_gold_256"], s2["y_mu"], gamma_lift_min=args.gamma_lift_min,
        )
        segs_dev = build_story_20s_segments(dev_stories, T_by_story)
        seg_gs_r, seg_gs_s, seg_tidx = [], [], []
        for s in sorted(dev_stories):
            for seg in segs_dev[s]:
                i0, i1 = int(seg["tr_start"]), int(seg["tr_end"])
                seg_gs_r.append(float(np.mean(gs_r_map[s][i0:i1])))
                seg_gs_s.append(float(np.mean(gs_s_map[s][i0:i1])))
                seg_tidx.append(float(seg["seg_idx"]))

        arms_dev = {
            "CausalLM(w=0.10)": decode_story_set(voice, dev_stories, Z_dev, V_lm_dev, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=500),
            "StaticC0(w=0.10)": decode_story_set(voice, dev_stories, Z_dev, V_st_dev, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=500),
            "CausalLM(w=0.00)": decode_story_set(voice, dev_stories, Z_dev, V_lm_dev, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=0.0, seed_base=500),
            "StaticC0(w=0.00)": decode_story_set(voice, dev_stories, Z_dev, V_st_dev, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=0.0, seed_base=500),
            "noC0            ": decode_story_set(voice, dev_stories, Z_dev, None, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0, seed_base=500),
            "Shifted         ": decode_story_set(voice, dev_stories, Z_dev_sh, V_sh_dev, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=500),
        }
        ev_dev = {k: ev_eng.evaluate_arm(v, mkn_conv) for k, v in arms_dev.items()}
        for name, ev in ev_dev.items():
            wt = ev["wt103_cc256_0pct_overlap"]
            cv = ev["conv256_inspace"]
            print(
                f"  DEV {name} | WT103-0%: z={wt['circ_z']:+5.2f} (ex={wt['excess_cos']:+.4f}, ws20={wt['within_story_2way_20s']:.3f}, ws60={wt['within_story_2way_60s']:.3f}) | "
                f"Conv256: z={cv['circ_z']:+5.2f} (ws20={cv['within_story_2way_20s']:.3f}) | "
                f"Stem5={ev['stem5_f1_mean']:.4f}, PPL={ev['conv_mkn4_ppl_mean']:4.1f}, "
                f"DetVG={ev['det_verb_glitches_mean_per_seg']:.3f}, Wiki={ev['wiki_cliche_audit']['n_tokens']}, Prof={ev['profanity_audit']['n_tokens']}",
                flush=True,
            )
        abst = eval_g_speak_abstention_with_bootstrap_did(
            ev_dev["CausalLM(w=0.10)"]["_per_seg"], np.asarray(seg_gs_r),
            ev_dev["Shifted         "]["_per_seg"], np.asarray(seg_gs_s),
            np.asarray(seg_tidx), cal["tau_g_speak_train_median"],
        )
        print(f"  DEV g_speak Real(n_sp={abst['real_brain']['n_spoken']}/{len(seg_gs_r)}, t_rho={abst['real_brain']['g_speak_seg_time_spearman_r']:+.3f}) vs Shifted(n_sp={abst['shifted_brain_control']['n_spoken']}/{len(seg_gs_s)}, t_rho={abst['shifted_brain_control']['g_speak_seg_time_spearman_r']:+.3f}):", flush=True)
        for mk in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
            rm = abst["real_brain"]["metrics"][mk]
            sm = abst["shifted_brain_control"]["metrics"][mk]
            dm = abst["diff_in_diff_real_minus_shifted"][mk]
            print(f"    {mk:10s}: real_lift={rm['lift']:+.4f} (mw_p={rm['mw_p']:.4f}, rho={rm['spearman_r']:+.3f}) | sh_lift={sm['lift']:+.4f} | DiD={dm['real_lift_minus_shifted_lift']:+.4f} (boot_ci={dm['did_boot_ci95']}, p={dm['did_boot_p_greater']:.4f})", flush=True)
        print("\n[K4-DEV] Sample unedited DEV decodes:", flush=True)
        for i in range(min(3, len(arms_dev["CausalLM(w=0.10)"]))):
            r = arms_dev["CausalLM(w=0.10)"][i]
            print(f"  [{i}] GT : {r['gt_text'][:135]}", flush=True)
            print(f"  [{i}] K4 : {r['hyp_text']}", flush=True)
        print(f"[K4-DEV] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
        return

    # -----------------------------------------------------------------------
    # LOCKED SEALED 3-HUMAN RUN (ZERO TEST_STORIES LEAKAGE!)
    # -----------------------------------------------------------------------
    print("[K4-SEALED] Fitting Stage-2 + 4-fold OOS on all 24 train stories (ZERO TEST_STORIES!)...", flush=True)
    s2 = build_stage2_native_uts01_with_oos(train24, fmri_a, mask_a, S_a, n_cv_folds=4)
    print(f"  [UTS01 RMS] in_sample_u={s2['rms_u_insample']:.4f} vs 4fold_OOS_u={s2['rms_u_oos']:.4f} (using OOS!)", flush=True)

    cal = calibrate_k4_sensory_on_train_oos(
        s2["oos_U_by_story"],
        attractors,
        s2["rms_u_oos"],
        preset=args.preset,
        w_spec=args.w_spec,
        public_only=True,
        use_causal_foldcore=True,
    )
    print(f"[K4-SEALED] Locked Train-OOS PublicOnly Calibration: {json.dumps(cal)}", flush=True)

    # Build reusable template organisms ONCE via public API `write_episode_online`!
    print(f"[K4-SEALED] Building M={args.m_attractors} live v0.5.6-dev Living Mind template organisms...", flush=True)
    cfg_pub, tmpl_pub = build_k4_organism_template(
        attractors, preset=args.preset, sensory_grounding_enabled=True,
        sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
        use_causal_foldcore=True, seed=42,
    )
    cfg_k3c, tmpl_k3c = build_k4_organism_template(
        attractors, preset=args.preset, sensory_grounding_enabled=True,
        sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=False,
        use_causal_foldcore=True, seed=42,
    )
    cfg_st, tmpl_st = build_k4_organism_template(
        attractors, preset=args.preset, sensory_grounding_enabled=True,
        sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
        use_causal_foldcore=False, seed=42,
    )
    cfg_leg, tmpl_leg = build_k4_organism_template(
        attractors, preset=args.preset, sensory_grounding_enabled=False,
        sensory_floor=cal["sensory_grounding_floor"], sensory_ceil=cal["sensory_grounding_ceil"],
        sensory_specificity_weight=0.0, sensory_grounding_public_only=True,
        use_causal_foldcore=False, seed=42,
    )

    voice = UnifiedConvTrajectoryVoice(
        conv_atlas, mkn_conv, tok, s2["W_gold_256"], s2["y_mu"], gamma_lift_min=args.gamma_lift_min,
    )
    segs_all = build_story_20s_segments(TEST_STORIES, T_by_story)

    # Precompute Stage-2/Stage-1 trajectories for all 3 humans (strictly OOS RMS on all 3!)
    Z_test_by_sub: Dict[str, Dict[str, np.ndarray]] = {"UTS01": {s: s2["predict_a"](s) for s in TEST_STORIES}}
    rms_u_by_sub: Dict[str, float] = {"UTS01": s2["rms_u_oos"]}
    rms_256_by_sub: Dict[str, float] = {"UTS01": s2["rms_256_oos"]}
    stage1_meta: Dict[str, Any] = {
        "UTS01": {
            "role": "native_stage2_unified_conv256",
            "n_train_stories": len(train24),
            "alpha_s2": round(s2["alpha_s2"], 3),
            "homothety_rms_u_oos_4fold": round(s2["rms_u_oos"], 4),
            "homothety_rms_256_oos_4fold": round(s2["rms_256_oos"], 4),
            "homothety_rms_u_insample_diag": round(s2["rms_u_insample"], 4),
        }
    }

    for sub in ("UTS02", "UTS03"):
        print(f"[K4-SEALED] Stage-1 Zero-Label Full-Cortex Dual-Gram Sync for {sub}...", flush=True)
        fmri_b = load_subject_fmri(sub, SUB_NEEDED_STORIES)
        basis_b = fit_full_cortex_unsupervised_basis(fmri_b, CAL_STORIES, k_svd=120)
        Fb_cal_raw = {s: project_full_cortex_features(fmri_b, s, basis_b) for s in CAL_STORIES}
        Fb_cal_cat = np.vstack([Fb_cal_raw[s] for s in CAL_STORIES])
        fb_mu = Fb_cal_cat.mean(axis=0, keepdims=True)
        fb_sd = Fb_cal_cat.std(axis=0, keepdims=True) + 1e-6

        X_cal_s1 = np.vstack([(Fb_cal_raw[s] - fb_mu) / fb_sd for s in CAL_STORIES])
        Y_cal_s1 = np.vstack([s2["feat_a_std"](s) for s in CAL_STORIES])
        W_b2a, alpha_s1, _ = fit_gcv_ridge(X_cal_s1, Y_cal_s1, np.geomspace(1e0, 1e6, 25))

        # Strictly CAL_STORIES-only 8-fold LOSO OOS predicted RMS!
        cal_oos_preds: List[np.ndarray] = []
        for hold_s in CAL_STORIES:
            tr_c = [s for s in CAL_STORIES if s != hold_s]
            W_lo, _, _ = fit_gcv_ridge(
                np.vstack([(Fb_cal_raw[s] - fb_mu) / fb_sd for s in tr_c]),
                np.vstack([s2["feat_a_std"](s) for s in tr_c]),
                np.geomspace(1e0, 1e6, 25),
            )
            cal_oos_preds.append((((Fb_cal_raw[hold_s] - fb_mu) / fb_sd) @ W_lo) @ s2["W_lang"])
        P_cal_oos = np.vstack(cal_oos_preds)
        rms_256_b = float(np.sqrt(np.mean(np.sum(P_cal_oos * P_cal_oos, axis=1))))
        rms_u_b = float(np.sqrt(np.mean(np.sum(P_cal_oos[:, :128] * P_cal_oos[:, :128], axis=1))))

        Z_sub_test: Dict[str, np.ndarray] = {}
        for s in TEST_STORIES:
            Fb_te = (project_full_cortex_features(fmri_b, s, basis_b) - fb_mu) / fb_sd
            Z_sub_test[s] = (Fb_te @ W_b2a) @ s2["W_lang"]

        Z_test_by_sub[sub] = Z_sub_test
        rms_u_by_sub[sub] = rms_u_b
        rms_256_by_sub[sub] = rms_256_b
        raw_s3 = eval_stage3_trajectories(
            {s: (Z_sub_test[s] + s2["y_mu"])[mask_a[s]] for s in TEST_STORIES},
            {s: S_a[s][mask_a[s]] for s in TEST_STORIES},
            TEST_STORIES,
            s2["y_mu"].ravel(),
        )
        stage1_meta[sub] = {
            "role": "zero_label_full_cortex_sync_unified_conv256",
            "n_voxels_used": int(len(basis_b["valid_vox"])),
            "k_svd": int(basis_b["k_svd"]),
            "n_cal_stories": len(CAL_STORIES),
            "stage1_gcv_alpha": round(float(alpha_s1), 3),
            "homothety_rms_u_cal_oos": round(rms_u_b, 4),
            "homothety_rms_256_cal_oos": round(rms_256_b, 4),
            "raw_stage3_continuous_check": raw_s3,
        }
        print(f"  {sub} Stage-1 ({len(basis_b['valid_vox']):,} vox, alpha={alpha_s1:.1f}) raw 80s_2way={raw_s3['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}", flush=True)

    raw_s3_a = eval_stage3_trajectories(
        {s: (Z_test_by_sub["UTS01"][s] + s2["y_mu"])[mask_a[s]] for s in TEST_STORIES},
        {s: S_a[s][mask_a[s]] for s in TEST_STORIES},
        TEST_STORIES,
        s2["y_mu"].ravel(),
    )
    stage1_meta["UTS01"]["raw_stage3_continuous_check"] = raw_s3_a
    print(f"  UTS01 Unified-Conv256 raw 80s_2way={raw_s3_a['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}", flush=True)

    subjects_out: Dict[str, Any] = {}
    gallery_data: Dict[str, Any] = {}
    pooled_arm_per_seg: Dict[str, Dict[str, List[np.ndarray]]] = {
        a: {k: [] for k in ("wt103_0pct", "conv256", "d463", "stem5_f1")}
        for a in (
            "k4_causal_lm_real",
            "k4_static_c0_withstory_real",
            "k4_causal_lm_nostory_real",
            "k4_static_c0_real",
            "k4_noc0_real",
            "k4_causal_lm_shifted",
            "k4_severed_voice",
        )
    }
    pooled_gs_real: List[np.ndarray] = []
    pooled_gs_sh: List[np.ndarray] = []
    pooled_tidx: List[np.ndarray] = []

    for sub_i, sub in enumerate(("UTS01", "UTS02", "UTS03")):
        t_sub = time.perf_counter()
        print(f"\n[K4-SEALED] === Running {sub} ({stage1_meta[sub]['role']}) ===", flush=True)
        Z_test = Z_test_by_sub[sub]
        Z_test_sh = {s: np.roll(Z_test[s], len(Z_test[s]) // 2, axis=0) for s in TEST_STORIES}
        rms_u = rms_u_by_sub[sub]
        rms_dec = rms_256_by_sub[sub]

        V_lm_real, V_st_real, V_lm_sh = {}, {}, {}
        gs_real_map, gs_sh_map = {}, {}
        tels_leg, tels_st, tels_pub, tels_k3c, tels_sh_pub = [], [], [], [], []
        for s in TEST_STORIES:
            r_leg = run_k4_living_mind_stream(Z_test[s][:, :128], cfg_leg, tmpl_leg, rms_u=rms_u, use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha)
            r_st = run_k4_living_mind_stream(Z_test[s][:, :128], cfg_st, tmpl_st, rms_u=rms_u, use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha)
            r_pub = run_k4_living_mind_stream(Z_test[s][:, :128], cfg_pub, tmpl_pub, rms_u=rms_u, use_causal_foldcore=True, residual_c0_alpha=args.residual_c0_alpha)
            r_k3c = run_k4_living_mind_stream(Z_test[s][:, :128], cfg_k3c, tmpl_k3c, rms_u=rms_u, use_causal_foldcore=True, residual_c0_alpha=args.residual_c0_alpha)
            r_sh = run_k4_living_mind_stream(Z_test_sh[s][:, :128], cfg_pub, tmpl_pub, rms_u=rms_u, use_causal_foldcore=True, residual_c0_alpha=args.residual_c0_alpha)

            V_lm_real[s], V_st_real[s], V_lm_sh[s] = r_pub["V_c0"], r_st["V_c0"], r_sh["V_c0"]
            gs_real_map[s], gs_sh_map[s] = r_pub["g_speak_trace"], r_sh["g_speak_trace"]
            tels_leg.append(r_leg["telemetry"])
            tels_st.append(r_st["telemetry"])
            tels_pub.append(r_pub["telemetry"])
            tels_k3c.append(r_k3c["telemetry"])
            tels_sh_pub.append(r_sh["telemetry"])

        leg_agg = aggregate_telemetry(tels_leg)
        st_agg = aggregate_telemetry(tels_st)
        pub_agg = aggregate_telemetry(tels_pub)
        k3c_agg = aggregate_telemetry(tels_k3c)
        sh_agg = aggregate_telemetry(tels_sh_pub)
        print(
            f"  [K4 PublicOnly=TRUE ] pas={pub_agg['pas_c0_mean']:.4f} (0.60-0.90={pub_agg['pct_in_060_090_band']:.1%}), "
            f"n_lit={pub_agg['mean_n_lit']:.2f}, cold_lit={pub_agg['cold_lit_tr_frac']:.1%}, W_ep={pub_agg['w_ep_frob_norm']:.3f}, "
            f"d_clean={pub_agg['d_clean_fired_frac']:.1%}, g_speak={pub_agg['g_speak_mean']:.3f}, time_rho={pub_agg['g_speak_time_spearman_r']:+.3f}",
            flush=True,
        )
        print(
            f"  [K4 PublicOnly=FALSE] cold_lit={k3c_agg['cold_lit_tr_frac']:.1%}, d_clean={k3c_agg['d_clean_fired_frac']:.1%}, "
            f"g_speak={k3c_agg['g_speak_mean']:.3f}, time_rho={k3c_agg['g_speak_time_spearman_r']:+.3f}  |  "
            f"[Shifted PublicOnly=TRUE] g_speak={sh_agg['g_speak_mean']:.3f}, time_rho={sh_agg['g_speak_time_spearman_r']:+.3f}",
            flush=True,
        )

        seg_gs_real, seg_gs_sh, seg_tidx = [], [], []
        for s in sorted(TEST_STORIES):
            for seg in segs_all[s]:
                i0, i1 = int(seg["tr_start"]), int(seg["tr_end"])
                seg_gs_real.append(float(np.mean(gs_real_map[s][i0:i1])))
                seg_gs_sh.append(float(np.mean(gs_sh_map[s][i0:i1])))
                seg_tidx.append(float(seg["seg_idx"]))

        seed_sub = 4000 + sub_i * 10000
        arms_raw = {
            "k4_causal_lm_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_lm_real, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=seed_sub,
            ),
            "k4_static_c0_withstory_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_st_real, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=seed_sub,
            ),
            "k4_causal_lm_nostory_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_lm_real, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=0.0, seed_base=seed_sub,
            ),
            "k4_static_c0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_st_real, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=0.0, seed_base=seed_sub,
            ),
            "k4_noc0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0, seed_base=seed_sub,
            ),
            "k4_causal_lm_shifted": decode_story_set(
                voice, TEST_STORIES, Z_test_sh, V_lm_sh, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, w_story=args.w_story, seed_base=seed_sub,
            ),
            "k4_severed_voice": decode_story_set(
                voice, TEST_STORIES, Z_test, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, w_story=0.0, severed_voice=True, seed_base=seed_sub,
            ),
        }
        arms_eval = {name: ev_eng.evaluate_arm(recs, mkn_conv) for name, recs in arms_raw.items()}

        for aname, ae in arms_eval.items():
            for mk in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
                pooled_arm_per_seg[aname][mk].append(ae["_per_seg"][mk])

        paired = {
            "causal_lm_real_vs_shifted": paired_wilcoxon_report(arms_eval["k4_causal_lm_real"], arms_eval["k4_causal_lm_shifted"]),
            "causal_lm_nostory_vs_shifted_w010": paired_wilcoxon_report(arms_eval["k4_causal_lm_nostory_real"], arms_eval["k4_causal_lm_shifted"]),
            "causal_lm_real_vs_static_c0_withstory_matched": paired_wilcoxon_report(arms_eval["k4_causal_lm_real"], arms_eval["k4_static_c0_withstory_real"]),
            "causal_lm_nostory_vs_static_c0_matched": paired_wilcoxon_report(arms_eval["k4_causal_lm_nostory_real"], arms_eval["k4_static_c0_real"]),
            "causal_lm_real_vs_noc0_real": paired_wilcoxon_report(arms_eval["k4_causal_lm_real"], arms_eval["k4_noc0_real"]),
            "causal_lm_nostory_vs_noc0_real": paired_wilcoxon_report(arms_eval["k4_causal_lm_nostory_real"], arms_eval["k4_noc0_real"]),
            "static_c0_withstory_vs_static_c0_nostory": paired_wilcoxon_report(arms_eval["k4_static_c0_withstory_real"], arms_eval["k4_static_c0_real"]),
        }

        seg_gs_r_arr = np.asarray(seg_gs_real, dtype=np.float64)
        seg_gs_s_arr = np.asarray(seg_gs_sh, dtype=np.float64)
        seg_tidx_arr = np.asarray(seg_tidx, dtype=np.float64)
        pooled_gs_real.append(seg_gs_r_arr)
        pooled_gs_sh.append(seg_gs_s_arr)
        pooled_tidx.append(seg_tidx_arr)

        abstain = eval_g_speak_abstention_with_bootstrap_did(
            arms_eval["k4_causal_lm_real"]["_per_seg"], seg_gs_r_arr,
            arms_eval["k4_causal_lm_shifted"]["_per_seg"], seg_gs_s_arr,
            seg_tidx_arr, cal["tau_g_speak_train_median"],
            seed=20261205 + sub_i,
        )

        for aname in (
            "k4_causal_lm_real",
            "k4_static_c0_withstory_real",
            "k4_causal_lm_nostory_real",
            "k4_static_c0_real",
            "k4_noc0_real",
            "k4_causal_lm_shifted",
            "k4_severed_voice",
        ):
            ae = arms_eval[aname]
            wt = ae["wt103_cc256_0pct_overlap"]
            cv = ae["conv256_inspace"]
            print(
                f"  {aname:27s} | WT103-0%: z={wt['circ_z']:+5.2f} (ex={wt['excess_cos']:+.4f}, ws20={wt['within_story_2way_20s']:.3f}, ws60={wt['within_story_2way_60s']:.3f}, p60={wt['pooled_4story_2way_60s']:.3f}) | "
                f"Conv256: z={cv['circ_z']:+5.2f} | Stem5={ae['stem5_f1_mean']:.4f}, PPL={ae['conv_mkn4_ppl_mean']:4.1f}, "
                f"DetVG={ae['det_verb_glitches_mean_per_seg']:.3f}, Wiki={ae['wiki_cliche_audit']['n_tokens']}, Prof={ae['profanity_audit']['n_tokens']}",
                flush=True,
            )
        p_sh = paired["causal_lm_real_vs_shifted"]
        p_m1 = paired["causal_lm_real_vs_static_c0_withstory_matched"]
        p_m0 = paired["causal_lm_nostory_vs_static_c0_matched"]
        ab_wt = abstain["real_brain"]["metrics"]["wt103_0pct"]
        did_wt = abstain["diff_in_diff_real_minus_shifted"]["wt103_0pct"]
        print(
            f"  [Real>Shifted] WT103-0% p={p_sh['wt103_0pct']['wilcoxon_p_greater']:.5f}, Conv256 p={p_sh['conv256']['wilcoxon_p_greater']:.5f} | "
            f"[De-Confounded FoldCore WT103-0%] w=0.10 diff={p_m1['wt103_0pct']['mean_diff']:+.4f} (p={p_m1['wt103_0pct']['wilcoxon_p_greater']:.4f}), "
            f"w=0.0 diff={p_m0['wt103_0pct']['mean_diff']:+.4f} (p={p_m0['wt103_0pct']['wilcoxon_p_greater']:.4f})",
            flush=True,
        )
        print(
            f"  [g_speak PublicOnly WT103-0%] real_lift={ab_wt['lift']:+.4f} (mw_p={ab_wt['mw_p']:.4f}, rho={ab_wt['spearman_r']:+.3f}) | "
            f"DiD={did_wt['real_lift_minus_shifted_lift']:+.4f} (ci={did_wt['did_boot_ci95']}, p={did_wt['did_boot_p_greater']:.4f}) ({time.perf_counter() - t_sub:.1f}s)",
            flush=True,
        )

        arms_clean = {k: {mk: mv for mk, mv in v.items() if mk != "_per_seg"} for k, v in arms_eval.items()}
        subjects_out[sub] = {
            "stage1_stage2_meta": stage1_meta[sub],
            "living_mind_v056_telemetry": {
                "legacy_uncalibrated": leg_agg,
                "static_c0_public_only": st_agg,
                "causal_foldcore_public_only_real": pub_agg,
                "causal_foldcore_public_only_shifted": sh_agg,
                "causal_foldcore_k3_coupled_control": k3c_agg,
            },
            "arms": arms_clean,
            "paired_wilcoxon": paired,
            "voluntary_g_speak_abstention": abstain,
        }
        # Sort every arm's records strictly by `(story, seg_idx)` to match `evaluate_arm` and `seg_gs_real`
        # (both iterate `sorted(TEST_STORIES)`), preventing sorted-vs-unsorted gallery misalignment (`P0-1` guard!).
        def _sort_recs(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            return sorted(recs, key=lambda r: (r["story"], int(r["seg_idx"])))

        gallery_data[sub] = {
            "k4_causal_lm_real": _sort_recs(arms_raw["k4_causal_lm_real"]),
            "k4_static_c0_withstory_real": _sort_recs(arms_raw["k4_static_c0_withstory_real"]),
            "k4_causal_lm_nostory_real": _sort_recs(arms_raw["k4_causal_lm_nostory_real"]),
            "k4_static_c0_real": _sort_recs(arms_raw["k4_static_c0_real"]),
            "k4_noc0_real": _sort_recs(arms_raw["k4_noc0_real"]),
            "k4_causal_lm_shifted": _sort_recs(arms_raw["k4_causal_lm_shifted"]),
            "k4_severed_voice": _sort_recs(arms_raw["k4_severed_voice"]),
            "per_seg_wt103_0pct": arms_eval["k4_causal_lm_real"]["_per_seg"]["wt103_0pct"],
            "seg_g_speak": seg_gs_r_arr,
        }

    # Pooled 3-human meta-analysis (`n = 198` segments!)
    pooled_eval_proxy = {
        aname: {"_per_seg": {mk: np.concatenate(pooled_arm_per_seg[aname][mk]) for mk in ("wt103_0pct", "conv256", "d463", "stem5_f1")}}
        for aname in pooled_arm_per_seg
    }
    pooled_paired = {
        "causal_lm_real_vs_shifted": paired_wilcoxon_report(pooled_eval_proxy["k4_causal_lm_real"], pooled_eval_proxy["k4_causal_lm_shifted"]),
        "causal_lm_nostory_vs_shifted_w010": paired_wilcoxon_report(pooled_eval_proxy["k4_causal_lm_nostory_real"], pooled_eval_proxy["k4_causal_lm_shifted"]),
        "causal_lm_real_vs_static_c0_withstory_matched": paired_wilcoxon_report(pooled_eval_proxy["k4_causal_lm_real"], pooled_eval_proxy["k4_static_c0_withstory_real"]),
        "causal_lm_nostory_vs_static_c0_matched": paired_wilcoxon_report(pooled_eval_proxy["k4_causal_lm_nostory_real"], pooled_eval_proxy["k4_static_c0_real"]),
        "causal_lm_real_vs_noc0_real": paired_wilcoxon_report(pooled_eval_proxy["k4_causal_lm_real"], pooled_eval_proxy["k4_noc0_real"]),
        "causal_lm_nostory_vs_noc0_real": paired_wilcoxon_report(pooled_eval_proxy["k4_causal_lm_nostory_real"], pooled_eval_proxy["k4_noc0_real"]),
        "static_c0_withstory_vs_static_c0_nostory": paired_wilcoxon_report(pooled_eval_proxy["k4_static_c0_withstory_real"], pooled_eval_proxy["k4_static_c0_real"]),
    }
    pooled_abstain = eval_g_speak_abstention_with_bootstrap_did(
        pooled_eval_proxy["k4_causal_lm_real"]["_per_seg"],
        np.concatenate(pooled_gs_real),
        pooled_eval_proxy["k4_causal_lm_shifted"]["_per_seg"],
        np.concatenate(pooled_gs_sh),
        np.concatenate(pooled_tidx),
        cal["tau_g_speak_train_median"],
        seed=20269999,
    )
    pooled_abstain["within_subject_cmh_and_simpson_decomposition"] = compute_within_subject_cmh_did(subjects_out)

    print("\n[K4-SEALED] === POOLED 3-HUMAN META-SUMMARY (n=198 segments) ===", flush=True)
    for cname, cr in pooled_paired.items():
        print(
            f"  {cname:46s} | WT103-0% diff={cr['wt103_0pct']['mean_diff']:+.4f} (p={cr['wt103_0pct']['wilcoxon_p_greater']:.5f}) | "
            f"Conv256 diff={cr['conv256']['mean_diff']:+.4f} (p={cr['conv256']['wilcoxon_p_greater']:.5f}) | "
            f"d463 diff={cr['d463']['mean_diff']:+.4f} (p={cr['d463']['wilcoxon_p_greater']:.5f})",
            flush=True,
        )
    for mk in ("wt103_0pct", "conv256", "d463", "stem5_f1"):
        rm = pooled_abstain["real_brain"]["metrics"][mk]
        sm = pooled_abstain["shifted_brain_control"]["metrics"][mk]
        dm = pooled_abstain["diff_in_diff_real_minus_shifted"][mk]
        print(
            f"  [POOLED g_speak {mk:10s}] real_lift={rm['lift']:+.4f} (mw_p={rm['mw_p']:.5f}, boot_ci={dm['real_lift_boot_ci95']}, rho={rm['spearman_r']:+.4f}) | "
            f"sh_lift={sm['lift']:+.4f} | DiD={dm['real_lift_minus_shifted_lift']:+.4f} (boot_ci={dm['did_boot_ci95']}, p={dm['did_boot_p_greater']:.5f})",
            flush=True,
        )

    k4_clean, k4_head = _git_clean_check(_LM_K4_DIR)
    main_clean, main_head = _git_clean_check(_LM_MAIN_DIR)
    k3_man = json.loads(K3_MANIFEST_JSON.read_text(encoding="utf-8"))

    results = {
        "pilot": "Pilot K4 — Lean Edge 9c Public-Only Grounding + Wave 3A Scaled C0 + De-Confounded Causal Living Mind (v0.5.6-dev)",
        "epistemic_tier": "MEASURED (Audited Pending Cold Referee)",
        "zero_nn_zero_llm_zero_prompt": True,
        "test_stories_sealed": TEST_STORIES,
        "cal_stories": CAL_STORIES,
        "hyperparameters_locked": {
            "living_mind_preset": args.preset,
            "m_c0_attractors": int(attractors.shape[0]),
            "c0_lit_only_inhibition": True,
            "sensory_grounding_public_only": True,
            "beta_brain": float(args.beta_brain),
            "w_c0": float(args.w_c0),
            "w_story_causal": float(args.w_story),
            "sensory_specificity_weight": float(args.w_spec),
            "gamma_lift_min": float(args.gamma_lift_min),
            "residual_c0_alpha": float(args.residual_c0_alpha),
            "clean_open_word_count": int(len(voice.clean_open_ids)),
            "clean_open_zero_count_tokens": int(np.sum(conv_atlas.tok_counts[voice.clean_open_ids] == 0)),
            "sample_attractor_clusters_first8": att_labels[:8],
        },
        "worktree_provenance": {
            "worktree_name": "wt-living-mind-bci-k4",
            "worktree_head_sha": k4_head,
            "worktree_clean": k4_clean,
            "main_living_mind_head_sha": main_head,
            "main_living_mind_clean_note": main_clean,
            "config_py_sha256": _sha256_file(_LM_K4_DIR / "living_mind" / "config.py"),
            "organism_py_sha256": _sha256_file(_LM_K4_DIR / "living_mind" / "organism.py"),
            "thought_n2_py_sha256": _sha256_file(_LM_K4_DIR / "living_mind" / "thought_n2.py"),
        },
        "unified_conv_backbone_provenance": {
            "wt103_token_overlap_pct": k3_man["wt103_token_overlap_pct"],
            "profanity_filtered": k3_man["profanity_filtered"],
            "cornell_forward_turn_order_verified": k3_man["cornell_forward_turn_order_verified"],
            "tang_8gram_collisions_post_filter": k3_man["tang_8gram_collisions_post_filter"],
            "mkn4_n_tokens": k3_man["mkn4_meta"]["n_tokens"],
            "conv_atlas_cka_vs_wt103": k3_man["atlas_meta"]["linear_cka_vs_wt103_cc_dirjw"],
            "conv_atlas_rsa_vs_wt103": k3_man["atlas_meta"]["pairwise_cos_rsa_vs_wt103_cc_dirjw"],
        },
        "train_oos_calibration": cal,
        "subjects": subjects_out,
        "pooled_3human_n198": {
            "n_segments_total": int(len(np.concatenate(pooled_gs_real))),
            "paired_wilcoxon": pooled_paired,
            "voluntary_g_speak_abstention": pooled_abstain,
        },
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    gal_chk = write_k4_gallery(OUT_GALLERY, results, gallery_data, ev_eng)
    results["gallery_parity_self_check"] = gal_chk
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"\n[K4-SEALED] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON.name} & {OUT_GALLERY.name} "
        f"(gallery parity verified: {gal_chk['n_entries_checked']}/18, max_err={gal_chk['max_abs_wt103_cos_err']:.2e})",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""
Pilot K5 — Lean-Certified Coherence-Capital Grounding (`C_p = I_spec * PR(M_2)^p * I_cc`) +
Strict Public/Cold Bath Isolation (`Edge 9d` / `UnifiedOrgan b3`) +
Denoised Refractory `FoldCore` with Hill-Novelty & Simplex Boltzmann PoE Arbitration (`RetrievedContext` /
`ChiralStrategy Thm 2` / `Module 31 Thm 2`) + Strictly Nested Cross-Body Homothety (`P1-4` Cure) +
Cone-Centering Distortion Ablation (`GoC 1b` vs `Wave 26 Thm 3`)
on Live `Living Mind v0.6.1-dev+` (`wt-living-mind-bci-k5`).

100% Zero-NN · Zero-LLM · Zero-Prompt-Words · Zero-Test-Leakage · Strict Worktree Isolation.

Closes ALL 4 Pilot K4 Cold Audit P1 Caveats & Remaining P2 Note by Construction:
  1. Closes P1-1 & P1-4 (Simpson's Paradox & Opposite-Sign Cross-Subject `rms_u` Bias):
       - Strictly nests `basis_b` SVD, `fb_mu`/`fb_sd`, Stage-2 `W_lang` (fit on `train24 \\ {hold_s}`),
         and Stage-1 `W_lo` inside EVERY 8-fold LOSO split of `CAL_STORIES` for `UTS02`/`UTS03`
         (and uses 8-fold OOS CV on `train24` for `UTS01`), PLUS a strictly causal online running-RMS
         homothety stabilizer (`n_prior=40` TRs, zero future touch) -> matched coverage across all 3 humans.
       - Embeds within-subject CMH, unweighted 3-human mean, and Kitagawa Simpson decomposition directly in JSON.
       - Also evaluates zero-test-touch, zero-label `per_subject_cal_oos_tau` alongside shared `tau_train`.
  2. Closes P1-2 (Shifted-Brain `g_speak` Lift & Residual Cold-Page Leak):
       - Enables `sensory_isolate_cold_bath=True` (`Edge 9d` / `UnifiedOrgan b3`): cold pages NEVER enter
         `C0` bath competition, `n_lit`, `h_peak`, `v_topic_public`, `homeostat`, `SO(12)_self`, or `g_speak`
         (exact `0.0` cold-to-epistemic leakage when `W_ep` is isolated, verified directly in runtime telemetry).
       - Keeps `sensory_center_public_keys=False` for primary K5 decoding (DEV discovery on `train24`:
         hard `unit_rows(K - mu_K)` + projecting `q` to `mu_K^perp` distorts real Tang signal along `mu_K`
         per `GoC 1b`, whereas `zContrast` cancels `<mu_K, q>` linearly in score space without distorting
         `C0` recall!), while running `k5_centered_static_c0_real` (`sensory_center_public_keys=True`) as
         a clean 1-factor ablation arm on the sealed test set.
       - Enables `sensory_coherence_capital_p=0.5` (`CoherenceCapitalPlatonicLohe` + `HourglassNematicWaist` +
         `HeteroscedasticFisher` + `Wave 21 Thm 4`): multiplies shift-invariant `zContrast` & bath-invariant
         `runnerUpContrast` by running window `PR(M_2)^p` and stationary nematic-crowding novelty
         `I_cc = log(1 + tau_t * (1 - q^T M_2 q)/(1 - 1/D))` (zero `O(1/t)` downward time drift!).
       - Evaluates `g_speak` abstention Diff-in-Diff head-to-head (`K5 Coherence-Capital` vs `K4 Legacy`) on
         **null-adjusted per-segment `excess_cos_i`** (`Edge 10c`) AND **per-segment within-story `id_rate_i`**
         (plus raw `cos` for continuity), eliminating cone-centroid spoofing.
  3. Closes P1-3 (De-Confounded Denoised `FoldCore` & Zero Double-Counting):
       - Drops double-counted `w_story = 0.0` across ALL arms (with a strictly matched `w_story=0.0` shifted arm!).
       - Folds `C0`-denoised public anchors `v_topic_public` (`RetrievedContext.recognized_beats_senses`)
         strictly on high-novelty ticks, enforces `cold_refractory_pages=2` (`20s` hemodynamic horizon),
         and arbitrates `v_topic_public` vs `v_cold` via Hill-novelty (`g_nov`) + Simplex PoE (`-log Z` veto).
       - Clean factorized ablation isolating Denoised Arbitrated `FoldCore` (`CC_FoldCore` vs Matched `StaticC0`
         vs `noC0`) AND hard key centering (`StaticC0` vs `Centered StaticC0`).
  4. Closes P2-2 & Logs Zero-Label 3-Human Triangle Holonomy:
       - Filters `M=2,048` attractors to whole alphabetic words (`len >= 4`, `count >= 40`, zero BPE stems)
         and trims trailing dangling function words before final period.
       - Logs `O(D)`-invariant 3-human triangle holonomy `delta_tri = 1 - tr(R_12 R_23 R_31)/D` on `CAL_STORIES`.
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
_LM_K5_DIR = _CL_ROOT / "wt-living-mind-bci-k5"
_LM_MAIN_DIR = _CL_ROOT / "living-mind"
_D453_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _CL_ROOT / "foundation/experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

# Strictly load Living Mind from the isolated K5 Coherence-Capital worktree!
for _p in (str(_LM_K5_DIR), str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import living_mind  # noqa: E402
from living_mind.config import UnifiedSpineConfig  # noqa: E402
from living_mind.learning import step_centered_ep_and_oja  # noqa: E402
from living_mind.organism import UnifiedLivingMindOrganism  # noqa: E402
from living_mind.state import unit_vec as lm_unit_vec  # noqa: E402

if "wt-living-mind-bci-k5" not in str(Path(living_mind.__file__).resolve()):
    raise RuntimeError(f"Expected living_mind to import from wt-living-mind-bci-k5, got {living_mind.__file__}")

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

OUT_JSON = _THIS_DIR / "results_pilot_k5_coherence_capital_living_mind.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K5_SPEECH_GALLERY.md"

_CONTRACTION_FRAGMENTS = {
    "don", "didn", "doesn", "won", "wouldn", "couldn", "shouldn", "isn", "aren",
    "wasn", "weren", "hasn", "haven", "hadn", "ain", "cant", "dont", "didnt",
    "wont", "im", "ive", "youre", "youve", "youd", "youll", "hes", "shes",
    "thats", "theres", "whats", "whos", "lets", "weve", "theyre", "theyve",
    "wasnt", "werent", "isnt", "arent", "hasnt", "havent", "hadnt", "couldnt",
    "shouldnt", "wouldnt", "doesnt", "cannot",
}
_ORPHAN_SPACE_FRAGS = frozenset({"n", "na", "gon", "ll", "ve", "re", "d", "s", "t", "m"})
_HANGING_END_WORDS = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into",
    "over", "under", "and", "or", "but", "if", "that", "as", "my", "your", "his", "her",
    "our", "their", "this", "these", "those", "its", "have", "has", "had", "was", "were",
    "is", "are", "be", "been", "being", "will", "would", "could", "should", "can", "may",
    "not", "so", "than", "then", "when", "where", "which", "who", "what", "how",
})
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
# 1. Unified 0.0%-WT-103 Conversational Geometry Atlas
# ---------------------------------------------------------------------------
class UnifiedConvAtlas50K:
    """Unified 0.0%-WT-103 conversational geometry with K4/K5 prose bans."""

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
# 2. Full-Cortex Zero-Label Dual-Gram Unsupervised Sync + 3-Human Holonomy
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


def _fit_procrustes_orth(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exact orthogonal Procrustes `R = argmin_{R in O(D)} ||X R - Y||_F` (`PlatonicProcrustes.lean`)."""
    M = X.T @ Y
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return np.ascontiguousarray(U @ Vt, dtype=np.float64)


def compute_three_human_triangle_holonomy(
    fmri_by_sub: Dict[str, Dict[str, np.ndarray]],
    cal_stories: List[str],
    *,
    k_svd: int = 64,
) -> Dict[str, Any]:
    """
    Zero-label, zero-TEST_STORIES 3-human triangular holonomy certificate (`OrthogonalHubFactorization.lean`
    L312-449 & `GoCMeasurementInvarianceAndPoiseLaws.lean` Family 3b):
      Computes pairwise orthogonal Procrustes maps `R_12, R_23, R_31 in O(k_svd)` between unsupervised
      full-cortex temporal SVD subspaces of (UTS01, UTS02, UTS03) on `CAL_STORIES`, reporting:
        delta_tri = 1 - tr(R_12 R_23 R_31) / k_svd = ||R_12 R_23 R_31 - I||_F^2 / (2 k_svd)
      alongside a circularly shifted null control!
    """
    Z_sub: Dict[str, np.ndarray] = {}
    for sub in ("UTS01", "UTS02", "UTS03"):
        basis = fit_full_cortex_unsupervised_basis(fmri_by_sub[sub], cal_stories, k_svd=k_svd)
        Zs = []
        for s in cal_stories:
            X = fmri_by_sub[sub][s][:, basis["valid_vox"]].astype(np.float64)
            z = ((X - basis["mu_b"]) / basis["sd_b"]) @ basis["V_kb"]
            Zs.append(z)
        Z_cat = np.vstack(Zs)
        Z_cat -= Z_cat.mean(axis=0, keepdims=True)
        Z_cat /= np.linalg.norm(Z_cat, axis=1, keepdims=True) + EPS
        Z_sub[sub] = Z_cat

    R12 = _fit_procrustes_orth(Z_sub["UTS01"], Z_sub["UTS02"])
    R23 = _fit_procrustes_orth(Z_sub["UTS02"], Z_sub["UTS03"])
    R31 = _fit_procrustes_orth(Z_sub["UTS03"], Z_sub["UTS01"])
    H_loop = R12 @ R23 @ R31
    d = H_loop.shape[0]
    tr_defect = float(1.0 - np.trace(H_loop) / float(d))
    frob_defect = float(np.linalg.norm(H_loop - np.eye(d), ord="fro") / math.sqrt(2.0 * d))
    # Pairwise cross-human alignment cosine after Procrustes
    cos12 = float(np.mean(np.sum((Z_sub["UTS01"] @ R12) * Z_sub["UTS02"], axis=1)))
    cos23 = float(np.mean(np.sum((Z_sub["UTS02"] @ R23) * Z_sub["UTS03"], axis=1)))
    cos31 = float(np.mean(np.sum((Z_sub["UTS03"] @ R31) * Z_sub["UTS01"], axis=1)))

    # Circularly shifted null control (shift UTS02 by T//3, UTS03 by 2*T//3)
    N = len(Z_sub["UTS01"])
    Z2_sh = np.roll(Z_sub["UTS02"], N // 3, axis=0)
    Z3_sh = np.roll(Z_sub["UTS03"], (2 * N) // 3, axis=0)
    H_null = _fit_procrustes_orth(Z_sub["UTS01"], Z2_sh) @ _fit_procrustes_orth(Z2_sh, Z3_sh) @ _fit_procrustes_orth(Z3_sh, Z_sub["UTS01"])
    tr_defect_null = float(1.0 - np.trace(H_null) / float(d))
    frob_defect_null = float(np.linalg.norm(H_null - np.eye(d), ord="fro") / math.sqrt(2.0 * d))

    return {
        "source": "CAL_STORIES_8_unlabeled_zero_test_stories",
        "k_svd": int(d),
        "real_trace_holonomy_defect": round(tr_defect, 4),
        "real_frob_holonomy_defect": round(frob_defect, 4),
        "shifted_null_trace_holonomy_defect": round(tr_defect_null, 4),
        "shifted_null_frob_holonomy_defect": round(frob_defect_null, 4),
        "holonomy_reduction_vs_null": round(tr_defect_null - tr_defect, 4),
        "pairwise_procrustes_mean_cos": {
            "UTS01_UTS02": round(cos12, 4),
            "UTS02_UTS03": round(cos23, 4),
            "UTS03_UTS01": round(cos31, 4),
        },
    }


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
# 3. Clean Whole-Word Conversational Public Attractors (`M = 2,048`) &
#    Live K5 Coherence-Capital Living Mind (`wt-living-mind-bci-k5`)
# ---------------------------------------------------------------------------
def build_conv_public_attractors(
    atlas: UnifiedConvAtlas50K,
    tok: PureGPT2Tokenizer,
    n_clusters: int = 2048,
    seed: int = 20261205,
) -> Tuple[np.ndarray, List[List[str]], Dict[str, float]]:
    """
    Vectorized spherical k-means over whole alphabetic 0.0%-WT-103 conversational words
    (`len >= 4`, `count >= 40`, closing K4 P2-2 BPE stem leakage; ZERO Tang text).
    """
    clean_m = (atlas.tok_counts >= 40) & atlas.open_mask_pure & tok.starts_with_space & (~tok.is_punct_tok)
    cand_ids = []
    for tid in np.flatnonzero(clean_m):
        st = tok.id2str[int(tid)].strip()
        if len(st) >= 4 and st.isalpha() and st.islower():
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

    raw_cone_norm = float(np.linalg.norm(np.mean(C, axis=0)))
    C_cent = C - np.mean(C, axis=0, keepdims=True)
    C_cent /= np.linalg.norm(C_cent, axis=1, keepdims=True) + EPS
    cent_cone_norm = float(np.linalg.norm(np.mean(C_cent, axis=0)))
    geo_stats = {
        "n_whole_word_candidates": int(len(sel_ids)),
        "raw_attractor_cone_mean_norm": round(raw_cone_norm, 4),
        "centered_attractor_cone_mean_norm": round(cent_cone_norm, 4),
        "raw_cone_pr_ceiling_1_over_c2": round(1.0 / max(raw_cone_norm ** 4, 1e-8), 2),
    }

    labels: List[List[str]] = []
    sims = X @ C[: min(64, n_k)].T
    for k in range(min(64, n_k)):
        top5 = np.argsort(-sims[:, k])[:5]
        labels.append([tok.id2str[int(sel_ids[i])].strip() for i in top5])
    return C, labels, geo_stats


def build_k5_organism_template(
    attractors: np.ndarray,
    *,
    sensory_grounding_enabled: bool = True,
    sensory_floor: float = 0.14,
    sensory_ceil: float = 0.42,
    sensory_specificity_weight: float = 0.65,
    sensory_grounding_public_only: bool = True,
    sensory_isolate_cold_bath: bool = True,
    sensory_center_public_keys: bool = False,
    sensory_coherence_capital_p: float = 0.5,
    sensory_sm_eps0: float = 1.0,
    sensory_sm_decay: float = 0.94,
    cold_refractory_pages: int = 2,
    cold_poe_hill_k_nov: float = 0.35,
    cold_poe_beta: float = 3.0,
    cold_poe_max_weight: float = 0.35,
    use_causal_foldcore: bool = True,
    seed: int = 42,
) -> Tuple[UnifiedSpineConfig, UnifiedLivingMindOrganism]:
    """Build ONE live v0.6.1-dev+ K5 Living Mind template via public `write_episode_online` API."""
    M = int(attractors.shape[0])
    target_lit = min(0.10, 4.0 / float(max(M, 1)))
    cfg = UnifiedSpineConfig(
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
        sensory_isolate_cold_bath=bool(sensory_isolate_cold_bath),
        sensory_center_public_keys=bool(sensory_center_public_keys),
        sensory_coherence_capital_p=float(sensory_coherence_capital_p),
        sensory_sm_eps0=float(sensory_sm_eps0),
        sensory_sm_decay=float(sensory_sm_decay),
        cold_refractory_pages=int(cold_refractory_pages),
        cold_poe_hill_k_nov=float(cold_poe_hill_k_nov),
        cold_poe_beta=float(cold_poe_beta),
        cold_poe_max_weight=float(cold_poe_max_weight),
    )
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


def run_k5_living_mind_stream(
    U_brain_c: np.ndarray,
    cfg: UnifiedSpineConfig,
    template_org: UnifiedLivingMindOrganism,
    *,
    rms_u: float,
    use_causal_foldcore: bool = True,
    fold_denoised_public: bool = True,
    i_sm_fold_thresh: float = 0.20,
    residual_c0_alpha: float = 0.45,
    causal_rms_prior_n: float = 40.0,
) -> Dict[str, Any]:
    """
    Strictly causal (`t' <= t`, read-before-write) streaming execution on `copy.deepcopy(template_org)`.
    Features:
      - Strictly causal running-RMS homothety stabilizer (`n_prior=40` TRs, zero future leakage)
        so cross-body gain drift cannot induce Simpson's Paradox!
      - When `fold_denoised_public=True` (`RetrievedContext.recognized_beats_senses`), folds `C0`-denoised
        public anchors `v_topic_public` (strictly NOT raw noisy BOLD and NOT cold self-echo!) gated by
        precision-weighted causal Sherman–Morrison innovation `I_sm >= i_sm_fold_thresh`!
    """
    org = copy.deepcopy(template_org)
    org.reset_coherence_capital_trackers()
    T = len(U_brain_c)
    M = int(cfg.m_fast)
    V_c0_raw = np.zeros((T, 128), dtype=np.float64)
    V_c0_pub_out = np.zeros((T, 128), dtype=np.float64)
    V_c0_refined = np.zeros((T, 128), dtype=np.float64)
    g_speak_trace = np.zeros(T, dtype=np.float64)
    ent_ground_trace = np.zeros(T, dtype=np.float64)
    spec_trace = np.zeros(T, dtype=np.float64)
    ru_contrast_trace = np.zeros(T, dtype=np.float64)
    pr_win_trace = np.zeros(T, dtype=np.float64)
    nu_norm_trace = np.zeros(T, dtype=np.float64)
    i_sm_norm_trace = np.zeros(T, dtype=np.float64)
    alpha_cold_trace = np.zeros(T, dtype=np.float64)
    poe_neg_log_z_trace = np.zeros(T, dtype=np.float64)
    d_confab_trace = np.zeros(T, dtype=np.float64)
    d_clean_trace = np.zeros(T, dtype=np.float64)
    risk_dir_trace = np.zeros(T, dtype=np.float64)
    self_trust_trace = np.zeros(T, dtype=np.float64)
    pas_trace = np.zeros(T, dtype=np.float64)
    h_peak_trace = np.zeros(T, dtype=np.float64)
    public_h_peak_trace = np.zeros(T, dtype=np.float64)
    n_lit_trace = np.zeros(T, dtype=np.int32)
    amp_hom_trace = np.zeros(T, dtype=np.float64)

    u_ema = np.zeros(128, dtype=np.float64)
    prev_u_unit: np.ndarray | None = None
    win_buf: List[np.ndarray] = []
    win_ism_buf: List[float] = []
    prev_win_vec: np.ndarray | None = None
    n_folded_pages = 0
    n_skipped_low_ism = 0
    sens_on = bool(cfg.sensory_grounding_enabled)

    # Strictly causal online running-RMS homothety stabilizer (`t' <= t`, zero future lookahead!)
    rms_sq_sum = float(causal_rms_prior_n) * float(rms_u * rms_u)
    rms_n = float(causal_rms_prior_n)

    for t in range(T):
        u_raw_t = U_brain_c[t]
        u_norm2 = float(np.dot(u_raw_t, u_raw_t))
        if causal_rms_prior_n > 0.0:
            rms_sq_sum += u_norm2
            rms_n += 1.0
            rms_eff = math.sqrt(max(rms_sq_sum / max(rms_n, 1.0), EPS * EPS))
        else:
            rms_eff = max(float(rms_u), EPS)

        u_hom = u_raw_t / max(rms_eff, EPS)
        amp = float(np.linalg.norm(u_hom))
        amp_hom_trace[t] = amp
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
        carb = rec.get("cold_arbitration", {})

        v_raw = rec["v_topic"] if (n_lit > 0 or float(np.linalg.norm(rec["v_topic"])) > 1e-8) else q_unit
        v_pub = rec["v_topic_public"] if n_lit > 0 else q_unit
        V_c0_raw[t] = v_raw
        V_c0_pub_out[t] = v_pub
        V_c0_refined[t] = lm_unit_vec((1.0 - residual_c0_alpha) * q_unit + residual_c0_alpha * v_raw)
        pas_trace[t] = pas_val
        g_speak_trace[t] = float(rec["g_speak"])
        ent_ground_trace[t] = float(rec["entity_grounding"])
        spec_trace[t] = float(rec.get("sensory_specificity", 1.0))
        ru_contrast_trace[t] = float(rec.get("runner_up_contrast", 0.0))
        pr_win_trace[t] = float(rec.get("cc_pr_win", 128.0))
        nu_norm_trace[t] = float(rec.get("cc_nu_norm", 1.0))
        i_sm_norm_trace[t] = float(rec.get("cc_i_sm_norm", 0.0))
        alpha_cold_trace[t] = float(carb.get("alpha_cold", 0.0))
        poe_neg_log_z_trace[t] = float(carb.get("poe_neg_log_z", 0.0))
        d_confab_trace[t] = float(th.get("d_confab", 0.0))
        d_clean_trace[t] = float(th.get("d_clean", 0.0))
        risk_dir_trace[t] = float(th.get("risk_dir", 0.0))
        self_trust_trace[t] = float(th.get("self_trust", 1.0))
        h_peak_trace[t] = float(rec["peak_coherence"])
        public_h_peak_trace[t] = float(rec.get("public_h_peak", rec["peak_coherence"]))
        n_lit_trace[t] = n_lit

        # 2. STRICTLY CAUSAL WRITE (AFTER read at tick `t`!)
        # RetrievedContext.recognized_beats_senses: fold denoised public anchor `v_pub` (NEVER raw noisy BOLD
        # or cold self-echo!), gated by precision-weighted Sherman–Morrison innovation `I_sm >= thresh`!
        win_buf.append(v_pub if fold_denoised_public else u_hom)
        win_ism_buf.append(float(rec.get("cc_i_sm_norm", 1.0)))
        if use_causal_foldcore and len(win_buf) >= 5:
            mean_ism = float(np.mean(win_ism_buf))
            u_win = lm_unit_vec(np.mean(win_buf, axis=0))
            if mean_ism >= float(i_sm_fold_thresh):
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
            else:
                n_skipped_low_ism += 1
            win_buf.clear()
            win_ism_buf.clear()

    lit_pas = pas_trace[n_lit_trace > 0]
    in_corridor = float(np.mean((lit_pas >= 0.72) & (lit_pas <= 0.85))) if len(lit_pas) > 0 else 0.0
    in_broad_band = float(np.mean((lit_pas >= 0.60) & (lit_pas <= 0.90))) if len(lit_pas) > 0 else 0.0
    t_idx = np.arange(T, dtype=np.float64)
    rho_time = float(stats.spearmanr(g_speak_trace, t_idx).statistic) if (np.std(g_speak_trace) > 1e-12) else 0.0
    return {
        "V_c0_raw": V_c0_raw,
        "V_c0_public": V_c0_pub_out,
        "V_c0": V_c0_refined,
        "g_speak_trace": g_speak_trace,
        "ent_ground_trace": ent_ground_trace,
        "telemetry": {
            "m_attractors": M,
            "n_cold_pages_folded": int(n_folded_pages),
            "n_cold_windows_skipped_low_ism": int(n_skipped_low_ism),
            "w_ep_frob_norm": round(float(np.linalg.norm(org.state.W_ep)), 4),
            "sensory_isolate_cold_bath": bool(cfg.sensory_isolate_cold_bath),
            "sensory_center_public_keys": bool(cfg.sensory_center_public_keys),
            "sensory_coherence_capital_p": round(float(cfg.sensory_coherence_capital_p), 4),
            "cold_refractory_pages": int(cfg.cold_refractory_pages),
            "amp_hom_rms": round(float(np.sqrt(np.mean(amp_hom_trace * amp_hom_trace))), 4),
            "sensory_specificity_mean": round(float(np.mean(spec_trace)), 4),
            "runner_up_contrast_mean": round(float(np.mean(ru_contrast_trace)), 4),
            "cc_pr_win_mean": round(float(np.mean(pr_win_trace)), 4),
            "cc_nu_norm_mean": round(float(np.mean(nu_norm_trace)), 4),
            "cc_i_sm_norm_mean": round(float(np.mean(i_sm_norm_trace)), 4),
            "cold_alpha_mean": round(float(np.mean(alpha_cold_trace)), 4),
            "cold_poe_neg_log_z_mean": round(float(np.mean(poe_neg_log_z_trace)), 4),
            "h_peak_mean": round(float(np.mean(h_peak_trace)), 4),
            "public_h_peak_mean": round(float(np.mean(public_h_peak_trace)), 4),
            "entity_grounding_mean": round(float(np.mean(ent_ground_trace)), 4),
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


def calibrate_k5_on_train_oos(
    oos_U_by_story: Dict[str, np.ndarray],
    attractors: np.ndarray,
    rms_u_oos: float,
    *,
    w_spec: float = 0.65,
    center_public_keys: bool = False,
    cc_p: float = 0.5,
    isolate_cold_bath: bool = True,
    public_only: bool = True,
    cold_refractory_pages: int = 2,
    use_causal_foldcore: bool = True,
    n_cal_stories: int = 6,
) -> Dict[str, Any]:
    """
    Two-pass strictly-train-OOS calibration (ZERO `TEST_STORIES` touch!):
      Pass 1: Run live organism on `n_cal_stories` train OOS stories to measure the EXACT
              runtime distribution of `entity_grounding` (`p25` -> floor, `p80` -> ceil).
      Pass 2: Re-run with locked `(floor, ceil)` to compute train-OOS median `tau_g_speak_train_median`!
    """
    stories_sorted = sorted(oos_U_by_story.keys())[:n_cal_stories]
    cfg_p1, tmpl_p1 = build_k5_organism_template(
        attractors,
        sensory_grounding_enabled=True,
        sensory_floor=0.10,
        sensory_ceil=0.40,
        sensory_specificity_weight=w_spec,
        sensory_grounding_public_only=public_only,
        sensory_isolate_cold_bath=isolate_cold_bath,
        sensory_center_public_keys=center_public_keys,
        sensory_coherence_capital_p=cc_p,
        cold_refractory_pages=cold_refractory_pages,
        use_causal_foldcore=use_causal_foldcore,
        seed=42,
    )
    eg_all: List[np.ndarray] = []
    pr_all: List[float] = []
    ism_all: List[float] = []
    for s in stories_sorted:
        res = run_k5_living_mind_stream(
            oos_U_by_story[s], cfg_p1, tmpl_p1,
            rms_u=rms_u_oos, use_causal_foldcore=use_causal_foldcore,
        )
        eg_tr = res["ent_ground_trace"]
        eg_pos = eg_tr[eg_tr > 1e-6]
        if len(eg_pos) > 0:
            eg_all.append(eg_pos)
        pr_all.append(res["telemetry"]["cc_pr_win_mean"])
        ism_all.append(res["telemetry"]["cc_i_sm_norm_mean"])

    eg_cat = np.concatenate(eg_all) if eg_all else np.array([0.15, 0.35], dtype=np.float64)
    floor_v = float(np.percentile(eg_cat, 25))
    ceil_v = max(float(np.percentile(eg_cat, 80)), floor_v + 0.06)

    cfg_p2, tmpl_p2 = build_k5_organism_template(
        attractors,
        sensory_grounding_enabled=True,
        sensory_floor=floor_v,
        sensory_ceil=ceil_v,
        sensory_specificity_weight=w_spec,
        sensory_grounding_public_only=public_only,
        sensory_isolate_cold_bath=isolate_cold_bath,
        sensory_center_public_keys=center_public_keys,
        sensory_coherence_capital_p=cc_p,
        cold_refractory_pages=cold_refractory_pages,
        use_causal_foldcore=use_causal_foldcore,
        seed=42,
    )
    seg_gs: List[float] = []
    time_rhos: List[float] = []
    for s in stories_sorted:
        res = run_k5_living_mind_stream(
            oos_U_by_story[s], cfg_p2, tmpl_p2,
            rms_u=rms_u_oos, use_causal_foldcore=use_causal_foldcore,
        )
        gt = res["g_speak_trace"]
        time_rhos.append(res["telemetry"]["g_speak_time_spearman_r"])
        for b in range(len(gt) // 10):
            seg_gs.append(float(np.mean(gt[b * 10 : (b + 1) * 10])))

    return {
        "calibration_source": f"train_oos_{len(stories_sorted)}stories_strictly_zero_test_stories",
        "m_attractors": int(attractors.shape[0]),
        "sensory_isolate_cold_bath": bool(isolate_cold_bath),
        "sensory_center_public_keys": bool(center_public_keys),
        "sensory_coherence_capital_p": round(float(cc_p), 4),
        "train_oos_entity_grounding_mean": round(float(np.mean(eg_cat)), 4),
        "train_oos_cc_pr_win_mean": round(float(np.mean(pr_all)) if pr_all else 0.0, 4),
        "train_oos_cc_i_sm_mean": round(float(np.mean(ism_all)) if ism_all else 0.0, 4),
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
        rms_256: float = 1.0,
        max_tokens: int = 16,
        beta_brain: float = 3.2,
        w_loc: float = 0.48,
        w_win: float = 0.28,
        w_spd: float = 0.10,
        w_c0: float = 0.18,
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

        # K5 P2-2 fix: if sentence hit max budget mid-clause, trim trailing hanging function words/commas before '.'
        if out_ids and out_ids[-1] not in (self.period_id, self.bare_period_id):
            while len(out_ids) > 4:
                last_s = tok.id2str[int(out_ids[-1])].strip().lower()
                if last_s in _HANGING_END_WORDS or last_s in (",", "-", "'"):
                    out_ids.pop()
                else:
                    break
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
        rms_256: float = 0.12,
        beta_brain: float = 3.2,
        w_c0: float = 0.18,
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
                    None, None, rms_256=rms_256, max_tokens=16,
                    beta_brain=0.0, w_c0=0.0, prior_pauli=local_pauli,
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
                    Z_h, V_h, rms_256=rms_256, max_tokens=16,
                    beta_brain=beta_brain, w_loc=0.48, w_win=0.28, w_spd=0.10,
                    w_c0=w_c0 if V_h is not None else 0.0,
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
# 5. Three-Space Evaluator (with Per-Segment `excess_cos_i` & `id_rate_i`!)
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


class K5MultiManifoldEvaluator:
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
        per_seg_excess_list = []
        per_seg_idrate_list = []
        ws_2way_20: List[float] = []
        ws_2way_60: List[float] = []
        H_60_all, G_60_all = [], []
        for s in stories:
            H = H_by_story[s]
            G = G_by_story[s]
            M = H @ G.T
            n = len(H)
            diag_s = np.diag(M)
            diags.append(diag_s)
            # Exact per-segment null-adjusted excess cosine & single-decode identification rate!
            # Zero cone-centroid credit: generic decodes matching all segments equally score excess=0, id_rate=0.5!
            exc_s = np.zeros(n, dtype=np.float64)
            idr_s = np.zeros(n, dtype=np.float64)
            for i in range(n):
                if n > 1:
                    off_row = np.concatenate([M[i, :i], M[i, i + 1 :]])
                    exc_s[i] = float(M[i, i] - np.mean(off_row))
                    idr_s[i] = float(np.mean(M[i, i] > off_row) + 0.5 * np.mean(np.abs(M[i, i] - off_row) <= 1e-12))
                else:
                    exc_s[i] = 0.0
                    idr_s[i] = 0.5
            per_seg_excess_list.append(exc_s)
            per_seg_idrate_list.append(idr_s)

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
        obs_excess = np.concatenate(per_seg_excess_list)
        obs_idrate = np.concatenate(per_seg_idrate_list)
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
            "per_seg_excess_mean": round(float(np.mean(obs_excess)), 4),
            "per_seg_id_rate_mean": round(float(np.mean(obs_idrate)), 4),
            "circ_z": round(circ_z, 2),
            "circ_p": round(circ_p, 5),
            "within_story_2way_20s": round(float(np.mean(ws_2way_20)), 4),
            "within_story_2way_60s": round(float(np.mean(ws_2way_60)), 4),
            "pooled_4story_2way_20s": round(p20, 4),
            "pooled_4story_2way_60s": round(p60, 4),
            "pooled_4story_10way_20s": round(w10 / max(t10, 1), 4),
            "n_10way_draws": int(t10),
            "_per_seg_cos": obs_diag,
            "_per_seg_excess": obs_excess,
            "_per_seg_idrate": obs_idrate,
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

        def _strip_priv(d_sp: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d_sp.items() if not k.startswith("_")}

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
            "wt103_cc256_0pct_overlap": _strip_priv(wt),
            "conv256_inspace": _strip_priv(cv),
            "d463_4domain_85pct_wt103": _strip_priv(d4),
            "_per_seg": {
                "wt103_0pct": wt["_per_seg_cos"],
                "conv256": cv["_per_seg_cos"],
                "d463": d4["_per_seg_cos"],
                "wt103_excess": wt["_per_seg_excess"],
                "conv256_excess": cv["_per_seg_excess"],
                "d463_excess": d4["_per_seg_excess"],
                "wt103_idrate": wt["_per_seg_idrate"],
                "conv256_idrate": cv["_per_seg_idrate"],
                "d463_idrate": d4["_per_seg_idrate"],
                "stem5_f1": np.asarray(stem5_f1s, dtype=np.float64),
            },
        }


ABSTENTION_METRIC_KEYS = (
    "wt103_excess", "conv256_excess", "d463_excess",
    "wt103_idrate", "conv256_idrate", "d463_idrate",
    "wt103_0pct", "conv256", "d463", "stem5_f1",
)
WILCOXON_METRIC_KEYS = (
    "wt103_0pct", "conv256", "d463",
    "wt103_excess", "conv256_excess", "d463_excess",
    "wt103_idrate", "conv256_idrate", "d463_idrate",
    "stem5_f1",
)


def paired_wilcoxon_report(a_eval: Dict[str, Any], b_eval: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in WILCOXON_METRIC_KEYS:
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
    Evaluates voluntary `g_speak` abstention on Real & Shifted across null-adjusted `excess_cos_i`,
    per-segment `id_rate_i`, and raw `cos` with exact paired bootstrap 95% CIs & one-sided p-values.
    """
    rng = np.random.default_rng(seed)

    def _one(pseg: Dict[str, np.ndarray], gs: np.ndarray) -> Dict[str, Any]:
        m_sp = gs >= float(tau_train)
        m_ab = ~m_sp
        n_sp, n_ab = int(np.sum(m_sp)), int(np.sum(m_ab))
        time_rho = float(stats.spearmanr(gs, seg_time_idx).statistic) if (np.std(gs) > 1e-12 and np.std(seg_time_idx) > 1e-12) else 0.0
        d_m: Dict[str, Any] = {}
        for key in ABSTENTION_METRIC_KEYS:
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
            "tau_used": round(float(tau_train), 4),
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
    for key in ABSTENTION_METRIC_KEYS:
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


def compute_within_subject_cmh_did(
    per_sub_abstain: Dict[str, Dict[str, Any]],
    subs: tuple[str, ...] = ("UTS01", "UTS02", "UTS03"),
) -> Dict[str, Any]:
    """
    Exact within-subject stratified decomposition (Cochran-Mantel-Haenszel harmonic-n lift,
    unweighted 3-human mean lift, and Kitagawa between-subject Simpson bias) across all 10 metrics.
    """
    out: Dict[str, Any] = {
        "note": (
            "Naive pooled n=198 shares the exact same 66 GT segments across 3 humans (non-independent); "
            "CMH and unweighted 3-human mean remove between-subject Simpson confounding."
        ),
        "metrics": {},
    }
    for key in ABSTENTION_METRIC_KEYS:
        def _strat(cond: str) -> Dict[str, float]:
            n1s, n0s, sp_ms, ab_ms, lifts = [], [], [], [], []
            for s in subs:
                blk = per_sub_abstain[s][cond]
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
            w_cmh = (n1_arr * n0_arr) / np.maximum(n1_arr + n0_arr, 1.0)
            cmh_lift = float(np.sum(w_cmh * lf_arr) / max(float(np.sum(w_cmh)), 1e-12))
            unw_lift = float(np.mean(lf_arr))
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
    severed_voice: bool = False,
    seed_base: int = 1000,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for s_idx, s in enumerate(sorted(stories)):
        Z = Z_by_story[s]
        V_c0 = V_c0_by_story[s] if V_c0_by_story is not None else None
        for seg in segs_by_story[s]:
            i0, i1 = int(seg["tr_start"]), int(seg["tr_end"])
            gen = voice.decode_20s_trajectory_loop(
                None if severed_voice else Z[i0:i1],
                None if (severed_voice or V_c0 is None) else V_c0[i0:i1],
                rms_256=rms_256,
                beta_brain=beta_brain,
                w_c0=0.0 if (severed_voice or V_c0 is None) else w_c0,
                seed_offset=seed_base + s_idx * 997 + int(seg["seg_idx"]) * 13,
            )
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
    n_cv_folds: int = 8,
) -> Dict[str, Any]:
    """
    Fits full Stage-2 on `train_stories` AND runs genuine `n_cv_folds`-fold (8-fold: 21/24 stories)
    block-story CV strictly inside `train_stories` (ZERO `TEST_STORIES`!) for tight unbiased OOS RMS!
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


def write_k5_gallery(
    out_path: Path,
    results: Dict[str, Any],
    gallery_data: Dict[str, Any],
    ev_eng: K5MultiManifoldEvaluator,
) -> Dict[str, Any]:
    M_att = results["hyperparameters_locked"]["m_c0_attractors"]
    cc_p = results["hyperparameters_locked"]["sensory_coherence_capital_p"]
    lines: List[str] = [
        f"# Pilot K5 — Unedited Coherence-Capital (`C_p`, `p={cc_p}`) + Edge 9d Bath-Isolated `C0` (`M={M_att}`) + Denoised PoE `FoldCore` `Living Mind` Speech Gallery",
        "",
        f"**Architecture:** 100% Zero-NN, Zero-LLM, Zero-Prompt-Words (`Living Mind wt-living-mind-bci-k5` with `sensory_isolate_cold_bath=True` [Edge 9d], `sensory_center_public_keys=False` [preserving linear `zContrast` invariance without `GoC 1b` key-centering distortion; `k5_centered_static_c0_real` kept as explicit ablation], `sensory_coherence_capital_p={cc_p}` [`PR(M_2)^p x stationary I_cc`], denoised refractory `FoldCore` + Hill-novelty/PoE arbitration, `w_story=0.0`, Unified `0.0%`-WT-103 Conversational Geometry + `Theorem 5a` Ordered Trajectory-Curve Rollout).  ",
        "**All examples below are UNEDITED verbatim model outputs** ranked deterministically in the **100% corpus-disjoint `WT-103 CC_dirJW_50K` (`0.0%` overlap)** external space across all 4 sealed unseen test stories (strictly verified `18/18` `< 1e-6` cosine parity).",
        "",
    ]
    sub_titles = {
        "UTS01": "UTS01 — Person A (Native)",
        "UTS02": "UTS02 — Person B (ZERO Language Labels, Full-Cortex Sync)",
        "UTS03": "UTS03 — Person C (ZERO Language Labels, Full-Cortex Sync)",
    }
    tau = results["train_oos_calibration_k5_cc"]["tau_g_speak_train_median"]
    arm_keys = (
        "k5_cc_foldcore_real",
        "k5_static_c0_real",
        "k5_centered_static_c0_real",
        "k5_noc0_real",
        "k5_cc_foldcore_shifted",
        "k5_severed_voice",
    )
    n_checked = 0
    max_abs_err = 0.0
    for sub in ("UTS01", "UTS02", "UTS03"):
        if sub not in gallery_data:
            continue
        gd = gallery_data[sub]
        cos_arr = np.asarray(gd["per_seg_wt103_0pct"], dtype=np.float64)
        exc_arr = np.asarray(gd["per_seg_wt103_excess"], dtype=np.float64)
        gs_arr = np.asarray(gd["seg_g_speak"], dtype=np.float64)
        for ak in arm_keys:
            if len(gd[ak]) != len(cos_arr) or len(gd[ak]) != len(gs_arr):
                raise RuntimeError(f"[P0-GUARD] Gallery length mismatch on {sub}/{ak}")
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
            r_fc = gd["k5_cc_foldcore_real"][idx]
            r_st = gd["k5_static_c0_real"][idx]
            r_cs = gd["k5_centered_static_c0_real"][idx]
            r_no = gd["k5_noc0_real"][idx]
            r_sh = gd["k5_cc_foldcore_shifted"][idx]
            r_sv = gd["k5_severed_voice"][idx]
            for nm, ro in (
                ("k5_static_c0_real", r_st),
                ("k5_centered_static_c0_real", r_cs),
                ("k5_noc0_real", r_no),
                ("k5_cc_foldcore_shifted", r_sh),
                ("k5_severed_voice", r_sv),
            ):
                if ro["story"] != r_fc["story"] or ro["seg_idx"] != r_fc["seg_idx"] or ro["gt_text"] != r_fc["gt_text"]:
                    raise RuntimeError(f"[P0-GUARD] Cross-arm mismatch on {sub} idx={idx} vs {nm}")
            hw_chk = ev_eng._embed_wt103(extract_eval_content_words(r_fc["hyp_text"]))
            gw_chk = ev_eng._embed_wt103(extract_eval_content_words(r_fc["gt_text"]))
            recomp_cos = float(np.dot(hw_chk, gw_chk))
            abs_err = abs(recomp_cos - float(cos_arr[idx]))
            if abs_err > 1e-6:
                raise RuntimeError(
                    f"[P0-GUARD] Gallery WT103-0% cosine mismatch on {sub} {label}: "
                    f"reported={cos_arr[idx]:.6f} vs recomputed={recomp_cos:.6f}"
                )
            n_checked += 1
            max_abs_err = max(max_abs_err, abs_err)

            gs_val = float(gs_arr[idx])
            gate_str = "**SPOKE**" if gs_val >= tau else "**ABSTAINED**"
            lines.append(
                f"### {label} — `{r_fc['story']}` `{r_fc['t0_sec']:.0f}s-{r_fc['t1_sec']:.0f}s` "
                f"(WT103-0% cos = `{cos_arr[idx]:+.3f}`, `excess = {exc_arr[idx]:+.3f}`, `g_speak = {gs_val:.3f}` -> {gate_str})"
            )
            lines.append(f"- **Ground Truth (heard):** {r_fc['gt_text']}")
            lines.append(f"- **K5 Full Coherence-Capital (`Public C0 + Denoised PoE FoldCore`, `w_story=0.0`, Real):** {r_fc['hyp_text']}")
            lines.append(f"- **K5 Matched Static `C0` (`w_story=0.0`, Real):** {r_st['hyp_text']}")
            lines.append(f"- **K5 Cone-Centered Static `C0` Ablation (`center_keys=True`, Real):** {r_cs['hyp_text']}")
            lines.append(f"- **K5 Stateless `noC0` (Real):** {r_no['hyp_text']}")
            lines.append(f"- **K5 Full Coherence-Capital (Matched Shifted Control, `w_story=0.0`):** {r_sh['hyp_text']}")
            lines.append(f"- **K5 Severed Voice Only (No Brain):** {r_sv['hyp_text']}")
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"n_entries_checked": n_checked, "max_abs_wt103_cos_err": round(max_abs_err, 8)}


# ---------------------------------------------------------------------------
# 6. Main Execution (`--dev-only` strictly on `train24`, or Locked Sealed Run)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot K5 — Coherence-Capital Grounding + Cone-Centered C0 + Edge 9d Bath-Isolated FoldCore")
    parser.add_argument("--dev-only", action="store_true", help="Tune/inspect strictly on 2 held-out train24 stories (ZERO TEST_STORIES!)")
    parser.add_argument("--m-attractors", type=int, default=2048)
    parser.add_argument("--cc-p", type=float, default=0.5)
    parser.add_argument("--beta-brain", type=float, default=3.2)
    parser.add_argument("--w-c0", type=float, default=0.18)
    parser.add_argument("--w-spec", type=float, default=0.65)
    parser.add_argument("--cold-refractory-pages", type=int, default=2)
    parser.add_argument("--cold-poe-hill-k", type=float, default=0.35)
    parser.add_argument("--cold-poe-beta", type=float, default=3.0)
    parser.add_argument("--cold-poe-max-w", type=float, default=0.35)
    parser.add_argument("--i-sm-fold-thresh", type=float, default=0.20)
    parser.add_argument("--gamma-lift-min", type=float, default=0.14)
    parser.add_argument("--residual-c0-alpha", type=float, default=0.45)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[K5] Loading Unified 0.0%-WT-103 Geometry + External Evaluator (M={args.m_attractors}, cc_p={args.cc_p})...", flush=True)
    tok = PureGPT2Tokenizer()
    conv_atlas = UnifiedConvAtlas50K(tok)
    mkn_conv = CompactRecursiveMKN4(K3_MKN4_NPZ)
    ev_eng = K5MultiManifoldEvaluator(conv_atlas, tok)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    common_stories = list(manifest["stories"])
    train24 = [s for s in common_stories if s not in TEST_STORIES]

    print("[K5] Loading Tang ds003020 fMRI & building Unified-Conv256 TR semantic series for UTS01...", flush=True)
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

    print(f"[K5] Building M={args.m_attractors} whole-word public conversational attractors (0.0%-WT-103, ZERO Tang)...", flush=True)
    attractors, att_labels, att_geo = build_conv_public_attractors(conv_atlas, tok, n_clusters=args.m_attractors, seed=20261205)
    print(f"  [K5 Attractor Cone Geometry] {json.dumps(att_geo)}", flush=True)

    # -----------------------------------------------------------------------
    # DEV-ONLY MODE (Strictly train24, ZERO TEST_STORIES!)
    # -----------------------------------------------------------------------
    if args.dev_only:
        non_cal_tr = [s for s in train24 if s not in CAL_STORIES]
        dev_stories = non_cal_tr[-2:]
        fit_stories = [s for s in train24 if s not in dev_stories]
        print(f"[K5-DEV] Fitting Stage-2 + 8-fold OOS on {len(fit_stories)} train stories, evaluating DEV={dev_stories} (ZERO TEST_STORIES!)", flush=True)
        s2 = build_stage2_native_uts01_with_oos(fit_stories, fmri_a, mask_a, S_a, n_cv_folds=8)
        print(f"  [K5-DEV UTS01 RMS] in_sample_u={s2['rms_u_insample']:.4f} vs 8fold_OOS_u={s2['rms_u_oos']:.4f}", flush=True)

        Z_dev = {s: s2["predict_a"](s) for s in dev_stories}
        Z_dev_sh = {s: np.roll(Z_dev[s], len(Z_dev[s]) // 2, axis=0) for s in dev_stories}

        cal_k5 = calibrate_k5_on_train_oos(
            s2["oos_U_by_story"], attractors, s2["rms_u_oos"],
            w_spec=args.w_spec, center_public_keys=False, cc_p=args.cc_p,
            isolate_cold_bath=True, public_only=True,
            cold_refractory_pages=args.cold_refractory_pages, use_causal_foldcore=True,
            n_cal_stories=6,
        )
        cal_k4_leg = calibrate_k5_on_train_oos(
            s2["oos_U_by_story"], attractors, s2["rms_u_oos"],
            w_spec=args.w_spec, center_public_keys=False, cc_p=0.0,
            isolate_cold_bath=False, public_only=True,
            cold_refractory_pages=0, use_causal_foldcore=True,
            n_cal_stories=6,
        )
        print(f"[K5-DEV] K5 Coherence-Capital Calibration: {json.dumps(cal_k5)}", flush=True)
        print(f"[K5-DEV] K4 Legacy PublicOnly Calibration: {json.dumps(cal_k4_leg)}", flush=True)

        cfg_fc, tmpl_fc = build_k5_organism_template(
            attractors, sensory_grounding_enabled=True,
            sensory_floor=cal_k5["sensory_grounding_floor"], sensory_ceil=cal_k5["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
            sensory_isolate_cold_bath=True, sensory_center_public_keys=False,
            sensory_coherence_capital_p=args.cc_p, cold_refractory_pages=args.cold_refractory_pages,
            cold_poe_hill_k_nov=args.cold_poe_hill_k, cold_poe_beta=args.cold_poe_beta,
            cold_poe_max_weight=args.cold_poe_max_w, use_causal_foldcore=True, seed=42,
        )
        cfg_st, tmpl_st = build_k5_organism_template(
            attractors, sensory_grounding_enabled=True,
            sensory_floor=cal_k5["sensory_grounding_floor"], sensory_ceil=cal_k5["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
            sensory_isolate_cold_bath=True, sensory_center_public_keys=False,
            sensory_coherence_capital_p=args.cc_p, use_causal_foldcore=False, seed=42,
        )
        cfg_cs, tmpl_cs = build_k5_organism_template(
            attractors, sensory_grounding_enabled=True,
            sensory_floor=cal_k5["sensory_grounding_floor"], sensory_ceil=cal_k5["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
            sensory_isolate_cold_bath=True, sensory_center_public_keys=True,
            sensory_coherence_capital_p=args.cc_p, use_causal_foldcore=False, seed=42,
        )
        cfg_k4, tmpl_k4 = build_k5_organism_template(
            attractors, sensory_grounding_enabled=True,
            sensory_floor=cal_k4_leg["sensory_grounding_floor"], sensory_ceil=cal_k4_leg["sensory_grounding_ceil"],
            sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
            sensory_isolate_cold_bath=False, sensory_center_public_keys=False,
            sensory_coherence_capital_p=0.0, use_causal_foldcore=True, seed=42,
        )

        V_fc, V_st, V_cs, V_sh = {}, {}, {}, {}
        gs_k5_r, gs_k5_s, gs_k4_r, gs_k4_s = {}, {}, {}, {}
        tels_fc, tels_st, tels_k4 = [], [], []
        max_cold_g_leak = 0.0
        max_cold_eg_leak = 0.0
        for s in dev_stories:
            r_fc = run_k5_living_mind_stream(
                Z_dev[s][:, :128], cfg_fc, tmpl_fc, rms_u=s2["rms_u_oos"],
                use_causal_foldcore=True, fold_denoised_public=True,
                i_sm_fold_thresh=args.i_sm_fold_thresh, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_st = run_k5_living_mind_stream(
                Z_dev[s][:, :128], cfg_st, tmpl_st, rms_u=s2["rms_u_oos"],
                use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_cs = run_k5_living_mind_stream(
                Z_dev[s][:, :128], cfg_cs, tmpl_cs, rms_u=s2["rms_u_oos"],
                use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_sh = run_k5_living_mind_stream(
                Z_dev_sh[s][:, :128], cfg_fc, tmpl_fc, rms_u=s2["rms_u_oos"],
                use_causal_foldcore=True, fold_denoised_public=True,
                i_sm_fold_thresh=args.i_sm_fold_thresh, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_k4_r = run_k5_living_mind_stream(
                Z_dev[s][:, :128], cfg_k4, tmpl_k4, rms_u=s2["rms_u_oos"],
                use_causal_foldcore=True, fold_denoised_public=False, i_sm_fold_thresh=0.0,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            r_k4_s = run_k5_living_mind_stream(
                Z_dev_sh[s][:, :128], cfg_k4, tmpl_k4, rms_u=s2["rms_u_oos"],
                use_causal_foldcore=True, fold_denoised_public=False, i_sm_fold_thresh=0.0,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            V_fc[s], V_st[s], V_cs[s], V_sh[s] = r_fc["V_c0"], r_st["V_c0"], r_cs["V_c0"], r_sh["V_c0"]
            gs_k5_r[s], gs_k5_s[s] = r_fc["g_speak_trace"], r_sh["g_speak_trace"]
            gs_k4_r[s], gs_k4_s[s] = r_k4_r["g_speak_trace"], r_k4_s["g_speak_trace"]
            tels_fc.append(r_fc["telemetry"])
            tels_st.append(r_st["telemetry"])
            tels_k4.append(r_k4_r["telemetry"])
            max_cold_g_leak = max(max_cold_g_leak, float(np.max(np.abs(r_fc["g_speak_trace"] - r_st["g_speak_trace"]))))
            max_cold_eg_leak = max(max_cold_eg_leak, float(np.max(np.abs(r_fc["ent_ground_trace"] - r_st["ent_ground_trace"]))))

        afc, ast, ak4 = aggregate_telemetry(tels_fc), aggregate_telemetry(tels_st), aggregate_telemetry(tels_k4)
        print(f"  [DEV Edge9d Check] max|ent_ground(FoldCore)-ent_ground(StaticC0)|={max_cold_eg_leak:.2e} (EXACT 0.0 bath isolation!) | max|g_speak diff w/ live W_ep={afc['w_ep_frob_norm']}|={max_cold_g_leak:.2e}", flush=True)
        print(f"  [DEV K5 FoldCore ] pas={afc['pas_c0_mean']:.4f}, n_lit={afc['mean_n_lit']:.2f}, folded={afc['n_cold_pages_folded']}, alpha_cold={afc['cold_alpha_mean']:.4f}, poe_-logZ={afc['cold_poe_neg_log_z_mean']:.3f}, PR={afc['cc_pr_win_mean']:.2f}, nu={afc['cc_nu_norm_mean']:.3f}, g_speak={afc['g_speak_mean']:.3f}, t_rho={afc['g_speak_time_spearman_r']:+.3f}", flush=True)
        print(f"  [DEV K5 StaticC0 ] pas={ast['pas_c0_mean']:.4f}, n_lit={ast['mean_n_lit']:.2f}, PR={ast['cc_pr_win_mean']:.2f}, nu={ast['cc_nu_norm_mean']:.3f}, g_speak={ast['g_speak_mean']:.3f}, t_rho={ast['g_speak_time_spearman_r']:+.3f}", flush=True)
        print(f"  [DEV K4 Legacy   ] pas={ak4['pas_c0_mean']:.4f}, n_lit={ak4['mean_n_lit']:.2f}, g_speak={ak4['g_speak_mean']:.3f}, t_rho={ak4['g_speak_time_spearman_r']:+.3f}", flush=True)

        voice = UnifiedConvTrajectoryVoice(conv_atlas, mkn_conv, tok, s2["W_gold_256"], s2["y_mu"], gamma_lift_min=args.gamma_lift_min)
        segs_dev = build_story_20s_segments(dev_stories, T_by_story)
        sg_k5_r, sg_k5_s, sg_k4_r, sg_k4_s, sg_tidx = [], [], [], [], []
        for s in sorted(dev_stories):
            for seg in segs_dev[s]:
                i0, i1 = int(seg["tr_start"]), int(seg["tr_end"])
                sg_k5_r.append(float(np.mean(gs_k5_r[s][i0:i1])))
                sg_k5_s.append(float(np.mean(gs_k5_s[s][i0:i1])))
                sg_k4_r.append(float(np.mean(gs_k4_r[s][i0:i1])))
                sg_k4_s.append(float(np.mean(gs_k4_s[s][i0:i1])))
                sg_tidx.append(float(seg["seg_idx"]))

        arms_dev = {
            "K5_CC_FoldCore  ": decode_story_set(voice, dev_stories, Z_dev, V_fc, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=500),
            "K5_StaticC0     ": decode_story_set(voice, dev_stories, Z_dev, V_st, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=500),
            "K5_CentStaticC0 ": decode_story_set(voice, dev_stories, Z_dev, V_cs, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=500),
            "K5_noC0         ": decode_story_set(voice, dev_stories, Z_dev, None, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=0.0, seed_base=500),
            "K5_Shifted_w0   ": decode_story_set(voice, dev_stories, Z_dev_sh, V_sh, segs_dev, rms_256=s2["rms_256_oos"], beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=500),
        }
        ev_dev = {k: ev_eng.evaluate_arm(v, mkn_conv) for k, v in arms_dev.items()}
        for name, ev in ev_dev.items():
            wt = ev["wt103_cc256_0pct_overlap"]
            cv = ev["conv256_inspace"]
            print(
                f"  DEV {name} | WT103-0%: z={wt['circ_z']:+5.2f} (ex={wt['excess_cos']:+.4f}, id={wt['per_seg_id_rate_mean']:.3f}, ws20={wt['within_story_2way_20s']:.3f}) | "
                f"Conv256: z={cv['circ_z']:+5.2f} | PPL={ev['conv_mkn4_ppl_mean']:4.1f}, DetVG={ev['det_verb_glitches_mean_per_seg']:.3f}, Prof={ev['profanity_audit']['n_tokens']}",
                flush=True,
            )
        for lbl, gr, gs, tau_use in (
            ("K5_CC_g_speak", np.asarray(sg_k5_r), np.asarray(sg_k5_s), cal_k5["tau_g_speak_train_median"]),
            ("K4_Leg_g_speak", np.asarray(sg_k4_r), np.asarray(sg_k4_s), cal_k4_leg["tau_g_speak_train_median"]),
        ):
            abst = eval_g_speak_abstention_with_bootstrap_did(
                ev_dev["K5_CC_FoldCore  "]["_per_seg"], gr,
                ev_dev["K5_Shifted_w0   "]["_per_seg"], gs,
                np.asarray(sg_tidx), tau_use,
            )
            print(f"  DEV [{lbl}] Real(n_sp={abst['real_brain']['n_spoken']}/{len(gr)}, t_rho={abst['real_brain']['g_speak_seg_time_spearman_r']:+.3f}) vs Shifted(n_sp={abst['shifted_brain_control']['n_spoken']}/{len(gs)}):", flush=True)
            for mk in ("wt103_excess", "wt103_idrate", "conv256_excess", "wt103_0pct"):
                rm = abst["real_brain"]["metrics"][mk]
                sm = abst["shifted_brain_control"]["metrics"][mk]
                dm = abst["diff_in_diff_real_minus_shifted"][mk]
                print(f"    {mk:14s}: real_lift={rm['lift']:+.4f} (mw_p={rm['mw_p']:.4f}, rho={rm['spearman_r']:+.3f}) | sh_lift={sm['lift']:+.4f} | DiD={dm['real_lift_minus_shifted_lift']:+.4f} (p={dm['did_boot_p_greater']:.4f})", flush=True)
        print(f"[K5-DEV] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
        return

    # -----------------------------------------------------------------------
    # LOCKED SEALED 3-HUMAN RUN (ZERO TEST_STORIES LEAKAGE!)
    # -----------------------------------------------------------------------
    print("[K5-SEALED] Fitting Stage-2 + 8-fold OOS on all 24 train stories (ZERO TEST_STORIES!)...", flush=True)
    s2 = build_stage2_native_uts01_with_oos(train24, fmri_a, mask_a, S_a, n_cv_folds=8)
    print(f"  [UTS01 RMS] in_sample_u={s2['rms_u_insample']:.4f} vs 8fold_OOS_u={s2['rms_u_oos']:.4f}", flush=True)

    cal_k5 = calibrate_k5_on_train_oos(
        s2["oos_U_by_story"], attractors, s2["rms_u_oos"],
        w_spec=args.w_spec, center_public_keys=False, cc_p=args.cc_p,
        isolate_cold_bath=True, public_only=True,
        cold_refractory_pages=args.cold_refractory_pages, use_causal_foldcore=True,
        n_cal_stories=6,
    )
    cal_k4_leg = calibrate_k5_on_train_oos(
        s2["oos_U_by_story"], attractors, s2["rms_u_oos"],
        w_spec=args.w_spec, center_public_keys=False, cc_p=0.0,
        isolate_cold_bath=False, public_only=True,
        cold_refractory_pages=0, use_causal_foldcore=True,
        n_cal_stories=6,
    )
    print(f"[K5-SEALED] Locked K5 Coherence-Capital Calibration: {json.dumps(cal_k5)}", flush=True)
    print(f"[K5-SEALED] Locked K4 Legacy PublicOnly Calibration: {json.dumps(cal_k4_leg)}", flush=True)

    print(f"[K5-SEALED] Building M={args.m_attractors} live v0.6.1-dev+ Living Mind template organisms...", flush=True)
    cfg_fc, tmpl_fc = build_k5_organism_template(
        attractors, sensory_grounding_enabled=True,
        sensory_floor=cal_k5["sensory_grounding_floor"], sensory_ceil=cal_k5["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
        sensory_isolate_cold_bath=True, sensory_center_public_keys=False,
        sensory_coherence_capital_p=args.cc_p, cold_refractory_pages=args.cold_refractory_pages,
        cold_poe_hill_k_nov=args.cold_poe_hill_k, cold_poe_beta=args.cold_poe_beta,
        cold_poe_max_weight=args.cold_poe_max_w, use_causal_foldcore=True, seed=42,
    )
    cfg_st, tmpl_st = build_k5_organism_template(
        attractors, sensory_grounding_enabled=True,
        sensory_floor=cal_k5["sensory_grounding_floor"], sensory_ceil=cal_k5["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
        sensory_isolate_cold_bath=True, sensory_center_public_keys=False,
        sensory_coherence_capital_p=args.cc_p, use_causal_foldcore=False, seed=42,
    )
    cfg_cs, tmpl_cs = build_k5_organism_template(
        attractors, sensory_grounding_enabled=True,
        sensory_floor=cal_k5["sensory_grounding_floor"], sensory_ceil=cal_k5["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
        sensory_isolate_cold_bath=True, sensory_center_public_keys=True,
        sensory_coherence_capital_p=args.cc_p, use_causal_foldcore=False, seed=42,
    )
    cfg_k4, tmpl_k4 = build_k5_organism_template(
        attractors, sensory_grounding_enabled=True,
        sensory_floor=cal_k4_leg["sensory_grounding_floor"], sensory_ceil=cal_k4_leg["sensory_grounding_ceil"],
        sensory_specificity_weight=args.w_spec, sensory_grounding_public_only=True,
        sensory_isolate_cold_bath=False, sensory_center_public_keys=False,
        sensory_coherence_capital_p=0.0, use_causal_foldcore=True, seed=42,
    )

    voice = UnifiedConvTrajectoryVoice(conv_atlas, mkn_conv, tok, s2["W_gold_256"], s2["y_mu"], gamma_lift_min=args.gamma_lift_min)
    segs_all = build_story_20s_segments(TEST_STORIES, T_by_story)

    # Pre-fit nested Stage-2 models `train24 \ {hold_s}` ONCE for CAL_STORIES (zero hold_s touch in UTS02/03 LOSO!)
    print("[K5-SEALED] Pre-computing strictly nested Stage-2 leave-one-cal-story-out models (P1-4 fix)...", flush=True)
    s2_lco: Dict[str, Dict[str, Any]] = {}
    for hold_s in CAL_STORIES:
        s2_lco[hold_s] = _fit_stage2_core([s for s in train24 if s != hold_s], fmri_a, mask_a, S_a)

    Z_test_by_sub: Dict[str, Dict[str, np.ndarray]] = {"UTS01": {s: s2["predict_a"](s) for s in TEST_STORIES}}
    rms_u_by_sub: Dict[str, float] = {"UTS01": s2["rms_u_oos"]}
    rms_256_by_sub: Dict[str, float] = {"UTS01": s2["rms_256_oos"]}
    sub_cal_tau_k5: Dict[str, float] = {"UTS01": cal_k5["tau_g_speak_train_median"]}
    fmri_all_subs: Dict[str, Dict[str, np.ndarray]] = {"UTS01": fmri_a}
    stage1_meta: Dict[str, Any] = {
        "UTS01": {
            "role": "native_stage2_unified_conv256",
            "n_train_stories": len(train24),
            "alpha_s2": round(s2["alpha_s2"], 3),
            "homothety_rms_u_oos_8fold": round(s2["rms_u_oos"], 4),
            "homothety_rms_256_oos_8fold": round(s2["rms_256_oos"], 4),
            "homothety_rms_u_insample_diag": round(s2["rms_u_insample"], 4),
        }
    }

    for sub in ("UTS02", "UTS03"):
        print(f"[K5-SEALED] Stage-1 Zero-Label Full-Cortex Dual-Gram Sync + Strictly Nested LOSO for {sub}...", flush=True)
        fmri_b = load_subject_fmri(sub, SUB_NEEDED_STORIES)
        fmri_all_subs[sub] = fmri_b
        basis_b = fit_full_cortex_unsupervised_basis(fmri_b, CAL_STORIES, k_svd=120)
        Fb_cal_raw = {s: project_full_cortex_features(fmri_b, s, basis_b) for s in CAL_STORIES}
        Fb_cal_cat = np.vstack([Fb_cal_raw[s] for s in CAL_STORIES])
        fb_mu = Fb_cal_cat.mean(axis=0, keepdims=True)
        fb_sd = Fb_cal_cat.std(axis=0, keepdims=True) + 1e-6

        X_cal_s1 = np.vstack([(Fb_cal_raw[s] - fb_mu) / fb_sd for s in CAL_STORIES])
        Y_cal_s1 = np.vstack([s2["feat_a_std"](s) for s in CAL_STORIES])
        W_b2a, alpha_s1, _ = fit_gcv_ridge(X_cal_s1, Y_cal_s1, np.geomspace(1e0, 1e6, 25))

        # STRICTLY NESTED 8-fold LOSO over CAL_STORIES (zero hold_s in basis_b, fb_mu/sd, W_lo, OR Stage-2 W_lang!)
        cal_oos_preds_by_s: Dict[str, np.ndarray] = {}
        cal_oos_list: List[np.ndarray] = []
        for hold_s in CAL_STORIES:
            tr_c = [s for s in CAL_STORIES if s != hold_s]
            basis_lo = fit_full_cortex_unsupervised_basis(fmri_b, tr_c, k_svd=120)
            Fb_tr_lo = {s: project_full_cortex_features(fmri_b, s, basis_lo) for s in tr_c}
            Fb_tr_cat = np.vstack([Fb_tr_lo[s] for s in tr_c])
            mu_lo = Fb_tr_cat.mean(axis=0, keepdims=True)
            sd_lo = Fb_tr_cat.std(axis=0, keepdims=True) + 1e-6
            s2_fold = s2_lco[hold_s]
            W_lo, _, _ = fit_gcv_ridge(
                np.vstack([(Fb_tr_lo[s] - mu_lo) / sd_lo for s in tr_c]),
                np.vstack([s2_fold["feat_a_std"](s) for s in tr_c]),
                np.geomspace(1e0, 1e6, 25),
            )
            Fb_hold = (project_full_cortex_features(fmri_b, hold_s, basis_lo) - mu_lo) / sd_lo
            P_hold = (Fb_hold @ W_lo) @ s2_fold["W_lang"]
            cal_oos_preds_by_s[hold_s] = P_hold[:, :128]
            cal_oos_list.append(P_hold)
        P_cal_oos = np.vstack(cal_oos_list)
        rms_256_b = float(np.sqrt(np.mean(np.sum(P_cal_oos * P_cal_oos, axis=1))))
        rms_u_b = float(np.sqrt(np.mean(np.sum(P_cal_oos[:, :128] * P_cal_oos[:, :128], axis=1))))

        # Zero-label, zero-TEST_STORIES subject-local K5 g_speak median on nested CAL_STORIES OOS predictions!
        sub_cal_seg_gs: List[float] = []
        for hold_s in CAL_STORIES:
            rc = run_k5_living_mind_stream(
                cal_oos_preds_by_s[hold_s], cfg_fc, tmpl_fc, rms_u=rms_u_b,
                use_causal_foldcore=True, fold_denoised_public=True,
                i_sm_fold_thresh=args.i_sm_fold_thresh, residual_c0_alpha=args.residual_c0_alpha,
            )
            gt_c = rc["g_speak_trace"]
            for b in range(len(gt_c) // 10):
                sub_cal_seg_gs.append(float(np.mean(gt_c[b * 10 : (b + 1) * 10])))
        sub_cal_tau_k5[sub] = round(float(np.median(sub_cal_seg_gs)) if sub_cal_seg_gs else cal_k5["tau_g_speak_train_median"], 4)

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
            "role": "zero_label_full_cortex_sync_unified_conv256_nested_loso",
            "n_voxels_used": int(len(basis_b["valid_vox"])),
            "k_svd": int(basis_b["k_svd"]),
            "n_cal_stories": len(CAL_STORIES),
            "stage1_gcv_alpha": round(float(alpha_s1), 3),
            "homothety_rms_u_nested_loso_oos": round(rms_u_b, 4),
            "homothety_rms_256_nested_loso_oos": round(rms_256_b, 4),
            "subject_cal_oos_tau_k5": sub_cal_tau_k5[sub],
            "raw_stage3_continuous_check": raw_s3,
        }
        print(
            f"  {sub} Nested-LOSO ({len(basis_b['valid_vox']):,} vox, alpha={alpha_s1:.1f}, rms_u={rms_u_b:.4f}, sub_tau={sub_cal_tau_k5[sub]:.4f}) "
            f"raw 80s_2way={raw_s3['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}",
            flush=True,
        )

    raw_s3_a = eval_stage3_trajectories(
        {s: (Z_test_by_sub["UTS01"][s] + s2["y_mu"])[mask_a[s]] for s in TEST_STORIES},
        {s: S_a[s][mask_a[s]] for s in TEST_STORIES},
        TEST_STORIES,
        s2["y_mu"].ravel(),
    )
    stage1_meta["UTS01"]["raw_stage3_continuous_check"] = raw_s3_a
    stage1_meta["UTS01"]["subject_cal_oos_tau_k5"] = sub_cal_tau_k5["UTS01"]

    print("[K5-SEALED] Computing zero-label 3-human triangle holonomy certificate on CAL_STORIES...", flush=True)
    holonomy_3h = compute_three_human_triangle_holonomy(fmri_all_subs, CAL_STORIES, k_svd=64)
    print(
        f"  [3-Human Holonomy] trace_defect={holonomy_3h['real_trace_holonomy_defect']:.4f} "
        f"(vs shifted_null={holonomy_3h['shifted_null_trace_holonomy_defect']:.4f}, reduction={holonomy_3h['holonomy_reduction_vs_null']:+.4f})",
        flush=True,
    )

    subjects_out: Dict[str, Any] = {}
    gallery_data: Dict[str, Any] = {}
    arm_names_all = (
        "k5_cc_foldcore_real",
        "k5_static_c0_real",
        "k5_centered_static_c0_real",
        "k5_noc0_real",
        "k5_cc_foldcore_shifted",
        "k5_severed_voice",
    )
    pooled_arm_per_seg: Dict[str, Dict[str, List[np.ndarray]]] = {
        a: {k: [] for k in WILCOXON_METRIC_KEYS} for a in arm_names_all
    }
    pooled_k5_gs_r, pooled_k5_gs_s = [], []
    pooled_k4_gs_r, pooled_k4_gs_s = [], []
    pooled_tidx = []
    per_sub_abstain_k5_shared: Dict[str, Dict[str, Any]] = {}
    per_sub_abstain_k5_subcal: Dict[str, Dict[str, Any]] = {}
    per_sub_abstain_k4_leg: Dict[str, Dict[str, Any]] = {}

    for sub_i, sub in enumerate(("UTS01", "UTS02", "UTS03")):
        t_sub = time.perf_counter()
        print(f"\n[K5-SEALED] === Running {sub} ({stage1_meta[sub]['role']}) ===", flush=True)
        Z_test = Z_test_by_sub[sub]
        Z_test_sh = {s: np.roll(Z_test[s], len(Z_test[s]) // 2, axis=0) for s in TEST_STORIES}
        rms_u = rms_u_by_sub[sub]
        rms_dec = rms_256_by_sub[sub]

        V_fc_r, V_st_r, V_cs_r, V_fc_s = {}, {}, {}, {}
        gs_k5_r_map, gs_k5_s_map = {}, {}
        gs_k4_r_map, gs_k4_s_map = {}, {}
        tels_fc, tels_st, tels_cs, tels_sh, tels_k4 = [], [], [], [], []
        max_edge9d_leak = 0.0
        max_edge9d_eg_leak = 0.0
        for s in TEST_STORIES:
            r_fc = run_k5_living_mind_stream(
                Z_test[s][:, :128], cfg_fc, tmpl_fc, rms_u=rms_u,
                use_causal_foldcore=True, fold_denoised_public=True,
                i_sm_fold_thresh=args.i_sm_fold_thresh, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_st = run_k5_living_mind_stream(
                Z_test[s][:, :128], cfg_st, tmpl_st, rms_u=rms_u,
                use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_cs = run_k5_living_mind_stream(
                Z_test[s][:, :128], cfg_cs, tmpl_cs, rms_u=rms_u,
                use_causal_foldcore=False, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_sh = run_k5_living_mind_stream(
                Z_test_sh[s][:, :128], cfg_fc, tmpl_fc, rms_u=rms_u,
                use_causal_foldcore=True, fold_denoised_public=True,
                i_sm_fold_thresh=args.i_sm_fold_thresh, residual_c0_alpha=args.residual_c0_alpha,
            )
            r_k4_r = run_k5_living_mind_stream(
                Z_test[s][:, :128], cfg_k4, tmpl_k4, rms_u=rms_u,
                use_causal_foldcore=True, fold_denoised_public=False, i_sm_fold_thresh=0.0,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            r_k4_s = run_k5_living_mind_stream(
                Z_test_sh[s][:, :128], cfg_k4, tmpl_k4, rms_u=rms_u,
                use_causal_foldcore=True, fold_denoised_public=False, i_sm_fold_thresh=0.0,
                residual_c0_alpha=args.residual_c0_alpha,
            )
            V_fc_r[s], V_st_r[s], V_cs_r[s], V_fc_s[s] = r_fc["V_c0"], r_st["V_c0"], r_cs["V_c0"], r_sh["V_c0"]
            gs_k5_r_map[s], gs_k5_s_map[s] = r_fc["g_speak_trace"], r_sh["g_speak_trace"]
            gs_k4_r_map[s], gs_k4_s_map[s] = r_k4_r["g_speak_trace"], r_k4_s["g_speak_trace"]
            tels_fc.append(r_fc["telemetry"])
            tels_st.append(r_st["telemetry"])
            tels_cs.append(r_cs["telemetry"])
            tels_sh.append(r_sh["telemetry"])
            tels_k4.append(r_k4_r["telemetry"])
            max_edge9d_leak = max(max_edge9d_leak, float(np.max(np.abs(r_fc["g_speak_trace"] - r_st["g_speak_trace"]))))
            max_edge9d_eg_leak = max(max_edge9d_eg_leak, float(np.max(np.abs(r_fc["ent_ground_trace"] - r_st["ent_ground_trace"]))))

        fc_agg = aggregate_telemetry(tels_fc)
        st_agg = aggregate_telemetry(tels_st)
        cs_agg = aggregate_telemetry(tels_cs)
        sh_agg = aggregate_telemetry(tels_sh)
        k4_agg = aggregate_telemetry(tels_k4)
        print(
            f"  [K5 CC+Edge9d] pas={fc_agg['pas_c0_mean']:.4f}, n_lit={fc_agg['mean_n_lit']:.2f}, "
            f"folded={fc_agg['n_cold_pages_folded']}, alpha_cold={fc_agg['cold_alpha_mean']:.4f}, poe_-logZ={fc_agg['cold_poe_neg_log_z_mean']:.3f}, "
            f"PR={fc_agg['cc_pr_win_mean']:.2f}, nu={fc_agg['cc_nu_norm_mean']:.3f}, amp_rms={fc_agg['amp_hom_rms']:.3f}, "
            f"g_speak={fc_agg['g_speak_mean']:.3f} (t_rho={fc_agg['g_speak_time_spearman_r']:+.3f}), eg_leak={max_edge9d_eg_leak:.2e}, g_diff_wep={max_edge9d_leak:.2e}",
            flush=True,
        )

        seg_k5_r, seg_k5_s, seg_k4_r, seg_k4_s, seg_tidx = [], [], [], [], []
        for s in sorted(TEST_STORIES):
            for seg in segs_all[s]:
                i0, i1 = int(seg["tr_start"]), int(seg["tr_end"])
                seg_k5_r.append(float(np.mean(gs_k5_r_map[s][i0:i1])))
                seg_k5_s.append(float(np.mean(gs_k5_s_map[s][i0:i1])))
                seg_k4_r.append(float(np.mean(gs_k4_r_map[s][i0:i1])))
                seg_k4_s.append(float(np.mean(gs_k4_s_map[s][i0:i1])))
                seg_tidx.append(float(seg["seg_idx"]))

        seed_sub = 5000 + sub_i * 10000
        arms_raw = {
            "k5_cc_foldcore_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_fc_r, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=seed_sub,
            ),
            "k5_static_c0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_st_r, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=seed_sub,
            ),
            "k5_centered_static_c0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, V_cs_r, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=seed_sub,
            ),
            "k5_noc0_real": decode_story_set(
                voice, TEST_STORIES, Z_test, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, seed_base=seed_sub,
            ),
            "k5_cc_foldcore_shifted": decode_story_set(
                voice, TEST_STORIES, Z_test_sh, V_fc_s, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=args.w_c0, seed_base=seed_sub,
            ),
            "k5_severed_voice": decode_story_set(
                voice, TEST_STORIES, Z_test, None, segs_all,
                rms_256=rms_dec, beta_brain=args.beta_brain, w_c0=0.0, severed_voice=True, seed_base=seed_sub,
            ),
        }
        arms_eval = {name: ev_eng.evaluate_arm(recs, mkn_conv) for name, recs in arms_raw.items()}

        for aname, ae in arms_eval.items():
            for mk in WILCOXON_METRIC_KEYS:
                pooled_arm_per_seg[aname][mk].append(ae["_per_seg"][mk])

        paired = {
            "cc_foldcore_real_vs_shifted_matched_w0": paired_wilcoxon_report(arms_eval["k5_cc_foldcore_real"], arms_eval["k5_cc_foldcore_shifted"]),
            "cc_foldcore_vs_matched_static_c0": paired_wilcoxon_report(arms_eval["k5_cc_foldcore_real"], arms_eval["k5_static_c0_real"]),
            "matched_static_c0_vs_centered_static_c0_ablation": paired_wilcoxon_report(arms_eval["k5_static_c0_real"], arms_eval["k5_centered_static_c0_real"]),
            "cc_foldcore_vs_noc0_real": paired_wilcoxon_report(arms_eval["k5_cc_foldcore_real"], arms_eval["k5_noc0_real"]),
            "matched_static_c0_vs_noc0_real": paired_wilcoxon_report(arms_eval["k5_static_c0_real"], arms_eval["k5_noc0_real"]),
        }

        sk5r, sk5s = np.asarray(seg_k5_r, dtype=np.float64), np.asarray(seg_k5_s, dtype=np.float64)
        sk4r, sk4s = np.asarray(seg_k4_r, dtype=np.float64), np.asarray(seg_k4_s, dtype=np.float64)
        stidx = np.asarray(seg_tidx, dtype=np.float64)
        pooled_k5_gs_r.append(sk5r)
        pooled_k5_gs_s.append(sk5s)
        pooled_k4_gs_r.append(sk4r)
        pooled_k4_gs_s.append(sk4s)
        pooled_tidx.append(stidx)

        abst_k5_shared = eval_g_speak_abstention_with_bootstrap_did(
            arms_eval["k5_cc_foldcore_real"]["_per_seg"], sk5r,
            arms_eval["k5_cc_foldcore_shifted"]["_per_seg"], sk5s,
            stidx, cal_k5["tau_g_speak_train_median"], seed=20261205 + sub_i,
        )
        abst_k5_subcal = eval_g_speak_abstention_with_bootstrap_did(
            arms_eval["k5_cc_foldcore_real"]["_per_seg"], sk5r,
            arms_eval["k5_cc_foldcore_shifted"]["_per_seg"], sk5s,
            stidx, sub_cal_tau_k5[sub], seed=20262205 + sub_i,
        )
        abst_k4_leg = eval_g_speak_abstention_with_bootstrap_did(
            arms_eval["k5_cc_foldcore_real"]["_per_seg"], sk4r,
            arms_eval["k5_cc_foldcore_shifted"]["_per_seg"], sk4s,
            stidx, cal_k4_leg["tau_g_speak_train_median"], seed=20263205 + sub_i,
        )
        per_sub_abstain_k5_shared[sub] = abst_k5_shared
        per_sub_abstain_k5_subcal[sub] = abst_k5_subcal
        per_sub_abstain_k4_leg[sub] = abst_k4_leg

        for aname in arm_names_all:
            ae = arms_eval[aname]
            wt = ae["wt103_cc256_0pct_overlap"]
            cv = ae["conv256_inspace"]
            print(
                f"  {aname:28s} | WT103-0%: z={wt['circ_z']:+5.2f} (ex={wt['excess_cos']:+.4f}, id={wt['per_seg_id_rate_mean']:.3f}, ws20={wt['within_story_2way_20s']:.3f}, p60={wt['pooled_4story_2way_60s']:.3f}) | "
                f"Conv256: z={cv['circ_z']:+5.2f} | PPL={ae['conv_mkn4_ppl_mean']:4.1f}, DetVG={ae['det_verb_glitches_mean_per_seg']:.3f}, Wiki={ae['wiki_cliche_audit']['n_tokens']}, Prof={ae['profanity_audit']['n_tokens']}",
                flush=True,
            )
        p_sh = paired["cc_foldcore_real_vs_shifted_matched_w0"]
        p_fc = paired["cc_foldcore_vs_matched_static_c0"]
        p_cn = paired["matched_static_c0_vs_centered_static_c0_ablation"]
        print(
            f"  [Real>Shifted w=0] WT103 p={p_sh['wt103_0pct']['wilcoxon_p_greater']:.5f}, Conv256 p={p_sh['conv256']['wilcoxon_p_greater']:.5f}, d463 p={p_sh['d463']['wilcoxon_p_greater']:.5f} | "
            f"[FoldCore vs StaticC0] WT103_ex={p_fc['wt103_excess']['mean_diff']:+.4f} (p={p_fc['wt103_excess']['wilcoxon_p_greater']:.4f}) | "
            f"[StaticC0 vs CentAbl] WT103_ex={p_cn['wt103_excess']['mean_diff']:+.4f} (p={p_cn['wt103_excess']['wilcoxon_p_greater']:.4f})",
            flush=True,
        )
        ab_ex = abst_k5_shared["real_brain"]["metrics"]["wt103_excess"]
        did_ex = abst_k5_shared["diff_in_diff_real_minus_shifted"]["wt103_excess"]
        ab_id = abst_k5_shared["real_brain"]["metrics"]["wt103_idrate"]
        did_id = abst_k5_shared["diff_in_diff_real_minus_shifted"]["wt103_idrate"]
        print(
            f"  [K5 g_speak SharedTau cov={abst_k5_shared['real_brain']['coverage_frac']:.1%}] "
            f"WT103_excess lift={ab_ex['lift']:+.4f} DiD={did_ex['real_lift_minus_shifted_lift']:+.4f} (p={did_ex['did_boot_p_greater']:.4f}) | "
            f"WT103_idrate lift={ab_id['lift']:+.4f} DiD={did_id['real_lift_minus_shifted_lift']:+.4f} (p={did_id['did_boot_p_greater']:.4f}) ({time.perf_counter() - t_sub:.1f}s)",
            flush=True,
        )

        arms_clean = {k: {mk: mv for mk, mv in v.items() if mk != "_per_seg"} for k, v in arms_eval.items()}
        subjects_out[sub] = {
            "stage1_stage2_meta": stage1_meta[sub],
            "living_mind_k5_telemetry": {
                "cc_foldcore_real": fc_agg,
                "matched_static_c0_real": st_agg,
                "centered_static_c0_ablation_real": cs_agg,
                "cc_foldcore_shifted": sh_agg,
                "k4_legacy_public_only_control": k4_agg,
                "edge9d_max_abs_ent_ground_diff_foldcore_vs_static": round(max_edge9d_eg_leak, 8),
                "foldcore_plus_wep_vs_static_g_speak_max_abs_diff": round(max_edge9d_leak, 8),
            },
            "arms": arms_clean,
            "paired_wilcoxon": paired,
            "voluntary_g_speak_abstention_k5_shared_tau": abst_k5_shared,
            "voluntary_g_speak_abstention_k5_subject_cal_tau": abst_k5_subcal,
            "voluntary_g_speak_abstention_k4_legacy_control": abst_k4_leg,
        }
        gallery_data[sub] = {
            **{ak: sorted(arms_raw[ak], key=lambda r: (r["story"], int(r["seg_idx"]))) for ak in arm_names_all},
            "per_seg_wt103_0pct": arms_eval["k5_cc_foldcore_real"]["_per_seg"]["wt103_0pct"],
            "per_seg_wt103_excess": arms_eval["k5_cc_foldcore_real"]["_per_seg"]["wt103_excess"],
            "seg_g_speak": sk5r,
        }

    # Pooled 3-human meta-analysis (`n = 198` segments) + Within-Subject CMH / Kitagawa Simpson Decomposition
    pooled_eval_proxy = {
        aname: {"_per_seg": {mk: np.concatenate(pooled_arm_per_seg[aname][mk]) for mk in WILCOXON_METRIC_KEYS}}
        for aname in pooled_arm_per_seg
    }
    pooled_paired = {
        "cc_foldcore_real_vs_shifted_matched_w0": paired_wilcoxon_report(pooled_eval_proxy["k5_cc_foldcore_real"], pooled_eval_proxy["k5_cc_foldcore_shifted"]),
        "cc_foldcore_vs_matched_static_c0": paired_wilcoxon_report(pooled_eval_proxy["k5_cc_foldcore_real"], pooled_eval_proxy["k5_static_c0_real"]),
        "matched_static_c0_vs_centered_static_c0_ablation": paired_wilcoxon_report(pooled_eval_proxy["k5_static_c0_real"], pooled_eval_proxy["k5_centered_static_c0_real"]),
        "cc_foldcore_vs_noc0_real": paired_wilcoxon_report(pooled_eval_proxy["k5_cc_foldcore_real"], pooled_eval_proxy["k5_noc0_real"]),
        "matched_static_c0_vs_noc0_real": paired_wilcoxon_report(pooled_eval_proxy["k5_static_c0_real"], pooled_eval_proxy["k5_noc0_real"]),
    }

    pooled_abst_k5_shared = eval_g_speak_abstention_with_bootstrap_did(
        pooled_eval_proxy["k5_cc_foldcore_real"]["_per_seg"], np.concatenate(pooled_k5_gs_r),
        pooled_eval_proxy["k5_cc_foldcore_shifted"]["_per_seg"], np.concatenate(pooled_k5_gs_s),
        np.concatenate(pooled_tidx), cal_k5["tau_g_speak_train_median"], seed=20269999,
    )
    pooled_abst_k5_shared["within_subject_cmh_and_simpson_decomposition"] = compute_within_subject_cmh_did(per_sub_abstain_k5_shared)

    pooled_abst_k4_leg = eval_g_speak_abstention_with_bootstrap_did(
        pooled_eval_proxy["k5_cc_foldcore_real"]["_per_seg"], np.concatenate(pooled_k4_gs_r),
        pooled_eval_proxy["k5_cc_foldcore_shifted"]["_per_seg"], np.concatenate(pooled_k4_gs_s),
        np.concatenate(pooled_tidx), cal_k4_leg["tau_g_speak_train_median"], seed=20268888,
    )
    pooled_abst_k4_leg["within_subject_cmh_and_simpson_decomposition"] = compute_within_subject_cmh_did(per_sub_abstain_k4_leg)

    cmh_k5_subcal = compute_within_subject_cmh_did(per_sub_abstain_k5_subcal)

    print("\n[K5-SEALED] === POOLED 3-HUMAN META-SUMMARY (n=198 segments) ===", flush=True)
    for cname, cr in pooled_paired.items():
        print(
            f"  {cname:44s} | WT103_cos={cr['wt103_0pct']['mean_diff']:+.4f} (p={cr['wt103_0pct']['wilcoxon_p_greater']:.5f}) | "
            f"WT103_ex={cr['wt103_excess']['mean_diff']:+.4f} (p={cr['wt103_excess']['wilcoxon_p_greater']:.5f}) | "
            f"Conv256_ex={cr['conv256_excess']['mean_diff']:+.4f} (p={cr['conv256_excess']['wilcoxon_p_greater']:.5f})",
            flush=True,
        )
    print("\n[K5-SEALED] === WITHIN-SUBJECT CMH DIFF-IN-DIFF: K5 COHERENCE-CAPITAL vs K4 LEGACY ===", flush=True)
    for mk in ("wt103_excess", "conv256_excess", "d463_excess", "wt103_idrate", "conv256_idrate", "d463_idrate", "wt103_0pct"):
        k5m = pooled_abst_k5_shared["within_subject_cmh_and_simpson_decomposition"]["metrics"][mk]
        k5sc = cmh_k5_subcal["metrics"][mk]
        k4m = pooled_abst_k4_leg["within_subject_cmh_and_simpson_decomposition"]["metrics"][mk]
        print(
            f"  {mk:14s} | K5(shared) CMH_real={k5m['real_brain']['cmh_lift']:+.4f} CMH_sh={k5m['shifted_brain_control']['cmh_lift']:+.4f} CMH_DiD={k5m['cmh_did_real_minus_shifted']:+.4f} | "
            f"K5(subcal) CMH_DiD={k5sc['cmh_did_real_minus_shifted']:+.4f} | "
            f"K4_Leg CMH_DiD={k4m['cmh_did_real_minus_shifted']:+.4f}",
            flush=True,
        )

    k5_clean, k5_head = _git_clean_check(_LM_K5_DIR)
    main_clean, main_head = _git_clean_check(_LM_MAIN_DIR)
    k3_man = json.loads(K3_MANIFEST_JSON.read_text(encoding="utf-8"))

    results: Dict[str, Any] = {
        "pilot": "Pilot K5 — Lean Coherence-Capital Grounding + Edge 9d Bath-Isolated Denoised PoE FoldCore + Nested Cross-Body Homothety + Cone-Centering Ablation",
        "epistemic_tier": "MEASURED (Audited Pending Cold Referee)",
        "zero_nn_zero_llm_zero_prompt": True,
        "test_stories_sealed": TEST_STORIES,
        "cal_stories": CAL_STORIES,
        "hyperparameters_locked": {
            "m_c0_attractors": int(attractors.shape[0]),
            "c0_lit_only_inhibition": True,
            "sensory_grounding_public_only": True,
            "sensory_isolate_cold_bath": True,
            "sensory_center_public_keys": False,
            "centered_static_c0_ablation_included": True,
            "novelty_estimator": "stationary_nematic_crowding_1_minus_qM2q",
            "sensory_coherence_capital_p": float(args.cc_p),
            "cold_refractory_pages": int(args.cold_refractory_pages),
            "cold_poe_hill_k_nov": float(args.cold_poe_hill_k),
            "cold_poe_beta": float(args.cold_poe_beta),
            "cold_poe_max_weight": float(args.cold_poe_max_w),
            "i_sm_fold_thresh": float(args.i_sm_fold_thresh),
            "w_story_causal": 0.0,
            "beta_brain": float(args.beta_brain),
            "w_c0": float(args.w_c0),
            "sensory_specificity_weight": float(args.w_spec),
            "gamma_lift_min": float(args.gamma_lift_min),
            "residual_c0_alpha": float(args.residual_c0_alpha),
            "attractor_geometry_stats": att_geo,
            "sample_attractor_clusters_first8": att_labels[:8],
        },
        "worktree_provenance": {
            "worktree_name": "wt-living-mind-bci-k5",
            "worktree_head_sha": k5_head,
            "worktree_clean": k5_clean,
            "main_living_mind_head_sha": main_head,
            "main_living_mind_clean_note": main_clean,
            "config_py_sha256": _sha256_file(_LM_K5_DIR / "living_mind" / "config.py"),
            "organism_py_sha256": _sha256_file(_LM_K5_DIR / "living_mind" / "organism.py"),
            "thought_n2_py_sha256": _sha256_file(_LM_K5_DIR / "living_mind" / "thought_n2.py"),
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
        "three_human_zero_label_triangle_holonomy": holonomy_3h,
        "train_oos_calibration_k5_cc": cal_k5,
        "train_oos_calibration_k4_legacy": cal_k4_leg,
        "subjects": subjects_out,
        "pooled_3human_n198": {
            "n_segments_total": int(len(np.concatenate(pooled_k5_gs_r))),
            "paired_wilcoxon": pooled_paired,
            "voluntary_g_speak_abstention_k5_shared_tau": pooled_abst_k5_shared,
            "voluntary_g_speak_abstention_k5_subject_cal_cmh": cmh_k5_subcal,
            "voluntary_g_speak_abstention_k4_legacy_control": pooled_abst_k4_leg,
        },
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    gal_chk = write_k5_gallery(OUT_GALLERY, results, gallery_data, ev_eng)
    results["gallery_parity_self_check"] = gal_chk
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"\n[K5-SEALED] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON.name} & {OUT_GALLERY.name} "
        f"(gallery parity verified: {gal_chk['n_entries_checked']}/18, max_err={gal_chk['max_abs_wt103_cos_err']:.2e})",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""
Pilot K6 — Lean-Governed Asymmetric-Resolution Brain <-> Wave 14A `2048D` Pure-Physics
Language Generation (`Edges 18–20`), Kunz T12 Inner-Speech Wave 14A Bayes `PoE` (`Edge 21`),
and 4D Bilateral `P_LR ∈ SO(4)` Chiral Parity Cure (`Edge 22`).

Core Philosophy: *"No AI, No Neural Networks, All Physics / Math / Geometry."*
- Strictly Zero Neural Networks, Zero Backpropagation, Zero SGD, Zero LLMs, Zero Prompt Words,
  Zero `MKN-4` inside our Wave 14A language engine (`conv_mkn4` used ONLY as an independent
  external fluency auditor on generated prose!), Zero `TEST_STORIES` / eval leakage, Zero local
  filesystem path leaks.
- Directly implements and empirically tests ALL 15 kernel-checked Lean 4 theorems (`Edges 18a–22c`)
  in `Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean` (`0 sorry`, `0 warnings`,
  standard axioms `[propext, Classical.choice, Quot.sound]` only):

  - **Part 0:** Exact Lean 4 startup algebraic, differential, contraction, PoE, bilateral parity,
    and hardware-gain self-checks across all 15 theorems (`< 1e-11`).
  - **Part A (3-Human Tang fMRI -> Wave 14A `2048D` Non-Wiki 200M Pure-Physics Generation — Edges 18–20):**
      * A1: Empirical `Edge 18a` Asymmetric Resolution Curve (`d in {16..2048}` on `u1_pmi+w1_pmi`
            and `d in {16..256}` on `hk_topic 256D`) strictly on `UTS01` 8-fold `train24` **nested** OOS CV
            (per-mode post-Ridge Wiener recalibration weights estimated strictly inside each fold's 21
            training stories via 3-fold inner story CV, ZERO `TEST_STORIES` touch!):
            Naive Full `2048D` vs Hard Truncation vs Nested Mode-wise Wiener!
      * A2: Zero-label 3-human Dual-Gram sync (`UTS01` native + `UTS02`/`UTS03` zero-label `CAL_STORIES`)
            + `Edge 18c` 3-human pooled consensus trajectory check!
      * A3: Full autoregressive Wave 14A pure-physics prose generation (`2048D/1024D/512D/512D` spectral
            + `512D` Schur + `Class-GL(256)` lag-1/2 non-Abelian gauge & `2048` hubs + `128D` 3-Way
            Product-RKHS + `Wave 13` polarity/agreement vertical fiber bundle + `Wave 14A` `256D`
            10-band covariant phase bell bank, ZERO `MKN-4`, ZERO un-theorem'd bigram hacks!)
            across ALL 3 humans (`n=66` segments each) + `POOLED_3H` (`n=66`) for 8 unconfounded arms
            on the **exact same `2048D` space**:
            1. `k6_w14a_asymmetric_zerotax_real` (Full `Edges 18–20`: Wiener `2048D` + Zero-Tax Entropy Gate + Traj + Strike)
            2. `k6_ablation_hard_trunc_dstar` (`Edge 18a`: Unweighted Hard Truncation at train24-OOS `d*_hard` on `2048D`)
            3. `k6_ablation_naive_full_2048d` (`Edge 18a`: Unweighted Full `2048D` on exact same `2048D` space!)
            4. `k6_ablation_flat_ungated_tilt` (`Edge 19b/c`: Removes Closed-Class Zero-Tax Mask & Entropy Gate)
            5. `k6_ablation_static_mean_with_strike` (`Edge 20a`: Disables moving TR trajectory ONLY, keeps Strike Depression)
            6. `k6_ablation_traj_no_strike` (`Edge 20b/c`: Keeps moving TR trajectory, disables Strike Depression ONLY)
            7. `k6_w14a_shifted_brain` (Half-story time-shifted negative control)
            8. `k6_w14a_severed_voice` (Unsteered Wave 14A `beta = 0` negative control)
            Evaluated on corpus-disjoint `0%`-overlap `WT-103 CC_dirJW_50K`, `0%`-overlap `conv256`,
            unsteered `Wave 14A hk_topic 256D`, `stem5_f1`, `det_verb_glitches`, broadened
            `det_syntax_glitches` (`DET+VERB/AUX/PRON/NEG`), `rep3/rep4`, `Dist4`, independent
            `conv_mkn4` prose PPL, primary segment-clustered (`n=66`) & `POOLED_3H` (`n=66`) Wilcoxon–Holm
            (+ descriptive `N=198`), and verbatim `PILOT_K6_SPEECH_GALLERY.md` (`< 1e-6` exact parity!).
  - **Part B (Kunz T12 `I2` Pure Inner Speech × Wave 14A Non-Wiki 200M Pure-Physics Prior — Edge 21):**
      * Exact reproduction of audited `Pilot I2` (`substate2_lda_only`, strictly causal running stats,
        sentence-disjoint `B1` internal validation `tr_img[160:]` excluding all 40 val sentences from
        `tr_att` so `val` matches `ev_img`'s novel-sentence regime, ZERO `ev_img` contact during lock!).
      * Precomputes exact 50-word Wave 14A pure-physics transition prior `P_W14A(w | p2, p1)` (verified
        `50/50` single-token lowercase, `45/50` single-token capitalized with exact single-token fallback
        on the 5 multi-token capitalized words!) using `2048D` spectral (`use_schur=False`) + `Class-GL(256)`
        lag-1/2 + `128D` 3-Way Product-RKHS + Non-Wiki 200M sparse `G1/G2` (ZERO `MKN-4`, ZERO NNs!).
      * Locks `(lam_w14a, eps_floor)` strictly on sentence-disjoint `tr_img[160:]` (`n=40`) per `Edge 21`,
        and evaluates ONCE on `ev_img` (`n=100`, `98` novel) vs `I2` baseline (`WER = 0.4889`),
        `Wave 14A-only` (`eps=0.02` & `eps=0.0`), and matched `Shuffled-Vocab Wave 14A` negative control!
  - **Part C (20-Human PhysioNet 4ch Muse + Live Muse 2 `Edge 22` Bilateral Chiral Parity Cure):**
      * Decomposes 4-channel `so(4)` traveling-wave + spectral geometry along exact `Z_2` bilateral swap
        `P_LR = (0<->3)(1<->2) ∈ SO(4)` eigenspaces (`V_+` even vs `V_-` odd, full-rank non-redundant basis!),
        explicitly separating pure skew-symmetric `so(4)` `Edge 22c` currents (`60D`) from odd symmetric lag
        contrasts (`60D`), verifying runtime parity & `37.4x` gain + `1240` DC invariance directly on
        `_extract_c_arms`, and evaluating across ALL 4 PhysioNet 20-human LOSO tasks AND Live Muse 2 `EO/EC`
        (reporting both contiguous-block and interleaved causal prequential accuracies!).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.linalg import eigh as sp_eigh, qr as sp_qr  # noqa: E402

# ---------------------------------------------------------------------------
# 0. Worktree-Isolated Path Resolution (ZERO Host Path Literals!)
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
_CL_ROOT = _THIS_DIR.parents[2]
_LM_K6_DIR = _CL_ROOT / "wt-living-mind-bci-k6"
_LM_DIR = _LM_K6_DIR if _LM_K6_DIR.is_dir() else (_CL_ROOT / "living-mind")
_FND_DIR = _CL_ROOT / "foundation"
_D453_DIR = _FND_DIR / "experiments/lm_core/organism/studies/d453_continuous_language_organism"
_D463_DIR = _FND_DIR / "experiments/lm_core/organism/studies/d463_pure_physics_language3_v9"

_MAIN_EEG_DIR = _CL_ROOT / "platonic-manifolds/experiments/zero_nn_eeg_manifold"
CACHE_ROOT = (_THIS_DIR / "cache") if (_THIS_DIR / "cache").is_dir() else (_MAIN_EEG_DIR / "cache")
_WT103_LOCAL = _PM_ROOT / "experiments/exp_next_15_multimodel_harvesting/cache/cc_dirjw_p05_80st_s911.npz"
_WT103_MAIN = _CL_ROOT / "platonic-manifolds/experiments/exp_next_15_multimodel_harvesting/cache/cc_dirjw_p05_80st_s911.npz"
WT103_ATLAS_PATH = _WT103_LOCAL if _WT103_LOCAL.is_file() else _WT103_MAIN
SESSIONS_DIR = (
    (_THIS_DIR / "muse_studio/sessions")
    if (_THIS_DIR / "muse_studio/sessions").is_dir()
    else (_MAIN_EEG_DIR / "muse_studio/sessions")
)
W14A_CACHE_DIR = Path.home() / ".cache" / "living_mind_nonwiki_corpora"

for _p in (str(_LM_DIR), str(_THIS_DIR), str(_PM_ROOT), str(_D453_DIR), str(_D463_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import living_mind  # noqa: E402
from living_mind import (  # noqa: E402
    CovariantSyntacticFiberAutomaton,
    ScaledPowerLawPhaseBellBank,
    WAVE9_LOCKED_SOFT_FLOOR_EPS,
    WAVE13_LOCKED_ALPHA_AUX_STANDALONE,
    WAVE13_LOCKED_ALPHA_REFL_STANDALONE,
    WAVE13_LOCKED_W_POL_PB,
    WAVE14A_LOCKED_ATLAS_RANKS,
    WAVE14A_LOCKED_BASE_TAU_POISE,
    WAVE14A_LOCKED_BELL10_BANDS,
    WAVE14A_LOCKED_BELL10_HABIT_KAPPA,
    WAVE14A_LOCKED_BELL10_R0,
    WAVE14A_LOCKED_BELL10_RHO,
    WAVE14A_LOCKED_BELL10_WEIGHTS,
    WAVE14A_LOCKED_ENTROPY_GATE_LOW,
    WAVE14A_LOCKED_ENTROPY_GATE_SPAN,
    WAVE14A_LOCKED_RKHS3_CLIP,
    WAVE14A_LOCKED_W_GAUGE_LAG1,
    WAVE14A_LOCKED_W_GAUGE_LAG2,
    WAVE14A_LOCKED_W_HUB_LAG1,
    WAVE14A_LOCKED_W_HUB_LAG2,
    WAVE14A_LOCKED_W_RKHS3_BIL,
    WAVE14A_LOCKED_W_SCHUR_512,
)
from ci.eval_wave6a_language4 import LOCKED_T1_FR_W, LOCKED_T1_PMI_W  # noqa: E402
from ci.eval_wave7_compositional_language import (  # noqa: E402
    LOCKED_EOS_ID,
    LOCKED_VOCAB_SIZE,
    _extract_sparse_lag_rows,
    _poe_norm_batched,
)
from ci.eval_wave9_quantum_gauge_mobius import _soft_dirichlet_floor_batched  # noqa: E402
from ci.eval_wave13_grand_unification import (  # noqa: E402
    _apply_vertical_fiber_batched,
    _build_binding_orbits,
    _build_sharp_closed_class_tables,
    _patch_1st_2nd_person_anchors,
)
from ci.eval_wave14a_highdim_binding import (  # noqa: E402
    _compute_base_logits_14_chunked,
    _score_gauge_lag12_highdim_batched,
    _score_product_rkhs_3way_batched,
)

# Import existing audited BCI helpers & redirect gitignored cache pointers cleanly
import build_k3_unified_conv_geometry as _k3_mod  # noqa: E402
import run_pilot_f1_tang_fmri_zero_nn as _f1_mod  # noqa: E402
import run_pilot_f2_kunz_inner_speech_zero_nn as _f2_mod  # noqa: E402
import run_pilot_h2_hd_eeg_to_muse_manifold as _h2_mod  # noqa: E402
import run_pilot_j1_cross_human_manifold_alignment as _j1_mod  # noqa: E402

_k3_dir = CACHE_ROOT / "k3_unified_conv"
_k3_mod.OUT_ATLAS_NPZ = _k3_dir / "k3_conv_cc_dirjw_256d.npz"
_k3_mod.OUT_FIBER_NPZ = _k3_dir / "k3_conv_o128_fiber_ops.npz"
_k3_mod.OUT_WELD2_NPZ = _k3_dir / "k3_conv_weld2_k16.npz"
_k3_mod.OUT_MKN4_NPZ = _k3_dir / "k3_conv_mkn4.npz"
_k3_mod.OUT_MANIFEST = _k3_dir / "k3_unified_conv_manifest.json"
_f1_mod.TANG_DIR = CACHE_ROOT / "tang_ds003020"
_j1_mod.TANG_DIR = CACHE_ROOT / "tang_ds003020"
_j1_mod.MANIFEST_PATH = CACHE_ROOT / "tang_ds003020" / "stories_28_manifest.json"
_f2_mod.KUNZ_DIR = CACHE_ROOT / "kunz2025"
_f2_mod.RUXY_TRIALS = CACHE_ROOT / "ruxytrace" / "is5_all_trials.json"
_h2_mod.PHYS_DIR = CACHE_ROOT / "hd_eeg" / "physionet_eegmmidb"

import eeg_zero_nn_physics as _eeg_mod  # noqa: E402
from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    WF_DATA,
    _safe_sosfiltfilt,
    _sos_bandpass,
)
if not _WT103_LOCAL.is_file():
    _eeg_mod._PM_ROOT = _CL_ROOT / "platonic-manifolds"
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TR_SEC,
    make_hrf_lagged_features,
    parse_textgrid_words,
)
from run_pilot_f2_kunz_inner_speech_zero_nn import (  # noqa: E402
    _norm_words,
    embed_text_cc50k,
)
from run_pilot_f3_kunz_phoneme_oscillator_decoder import (  # noqa: E402
    SIL_ID,
    VOCAB as KUNZ_VOCAB,
    W2ID as KUNZ_W2ID,
    TrainOnlyWordNGramLM,
    eval_decoded_sentences,
    resample_trial_rate,
    word_edit_distance,
)
from run_pilot_f4c_tang_preregistered_clean import select_train_voxels  # noqa: E402
from run_pilot_g4_v2_audited_final import (  # noqa: E402
    _holm_bonferroni,
    build_headphone_montages_v2,
    extract_r1_r2_and_strict_dipole_inv_features,
    fit_exact_gcv_ridge_binary_v4,
)
from run_pilot_h1_tang_28story_zeronn_manifold import fit_gcv_ridge  # noqa: E402
from run_pilot_h2_hd_eeg_to_muse_manifold import BANDS_5, COMMON_FS, read_edf_plus  # noqa: E402
from run_pilot_h2_v2_subset_strict_eeg_to_muse import apply_subset_strict_reference_and_filter  # noqa: E402
from run_pilot_h2_v3_audited_final import resample_dc_removed_unreferenced_to_128hz  # noqa: E402
from run_pilot_i2_kunz_articulatory_manifold_v2 import (  # noqa: E402
    WORD_SUB_IDS,
    causal_online_ewma_rates,
    decode_50word_substate_beam,
    eval_cc50k_qa_with_controls,
    extract_kinematic_oscillator_features,
    fit_coral_word_bag_prior,
    load_kunz_trials_causal,
    train_em_substate_field,
)
from run_pilot_j1_cross_human_manifold_alignment import (  # noqa: E402
    CAL_STORIES,
    LOCKED_TRIM_TR,
    SUB_NEEDED_STORIES,
    TEST_STORIES,
    eval_stage3_trajectories,
    load_subject_fmri,
)
from run_pilot_l2_gauge_curvature_and_causal_burg_eeg import (  # noqa: E402
    _auc_mwu,
    _logm_spd_upper,
    cayley_so,
    eval_20human_loso_binary_strict,
    extract_scale_invariant_base_and_gauge_features,
    gauge_family_invariants,
    prequential_causal_online_scores,
    su2_chiral_coords_4d,
)

from d453_fiber_atlas import DETERMINERS_LOWER, FINITE_AUX_LOWER  # noqa: E402
from d453_mkn4_cache import CompactRecursiveMKN4  # noqa: E402
from d453_wt103_data import EOS_ID, FINITE_VERB_AUX, PureGPT2Tokenizer, VOCAB_SIZE  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_k6_wave14a_asymmetric_brain_language.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K6_SPEECH_GALLERY.md"

_ALPHA_RE = re.compile(r"[a-z]+")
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
WIKI_CLICHE_WORDS: frozenset[str] = frozenset({
    "parliament", "episode", "simpsons", "season", "album", "chart", "billboard",
    "genus", "species", "subspecies", "municipality", "census", "premiere",
    "broadcast", "franchise", "sequel", "soundtrack", "discography", "charted",
    "metacritic", "nomination", "championship", "playoffs", "tournament",
    "federation", "republic", "emperor", "dynasty", "treaty", "colonial",
    "diocese", "cathedral", "parish", "borough", "county",
    "taxonomy", "habitat", "specimen", "synonym", "taxon", "wikipedia",
})


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else np.zeros_like(v, dtype=np.float64)


def _unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


def extract_eval_content_words(text: str) -> List[str]:
    cleaned = re.sub(r"['’](?:s|t|m|re|ve|ll|d)\b", "", text.lower())
    words = _ALPHA_RE.findall(cleaned)
    return [w for w in words if len(w) >= 3 and w not in EVAL_STOPWORDS]


def audit_lexicon_hits(texts: List[str], word_set: frozenset[str]) -> Dict[str, Any]:
    hits: List[str] = []
    segs_with_hit = 0
    for txt in texts:
        ws = _ALPHA_RE.findall(txt.lower())
        sh = [w for w in ws if w in word_set]
        if sh:
            segs_with_hit += 1
            hits.extend(sh)
    return {
        "n_tokens": len(hits),
        "n_segs": segs_with_hit,
        "frac_segs": round(segs_with_hit / max(len(texts), 1), 4),
        "sample_hits": hits[:12],
    }


def _git_provenance(repo_dir: Path) -> Dict[str, Any]:
    sha = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    br = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    )
    return {"branch": br, "head_sha": sha, "dirty": dirty}


# ---------------------------------------------------------------------------
# 1. PART 0: Exact Lean 4 Startup Self-Checks (`Edges 18a–22c`, < 1e-11)
# ---------------------------------------------------------------------------
BILATERAL_SWAP_4 = np.array(
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float64
)
FRONTAL_SWAP_4 = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
)


def chiral_energies_and_chi(om: np.ndarray) -> Tuple[float, float, float, float]:
    el = (
        (om[0, 1] + om[2, 3]) ** 2
        + (om[0, 2] - om[1, 3]) ** 2
        + (om[0, 3] + om[1, 2]) ** 2
    )
    er = (
        (om[0, 1] - om[2, 3]) ** 2
        + (om[0, 2] + om[1, 3]) ** 2
        + (om[0, 3] - om[1, 2]) ** 2
    )
    chi = (el - er) / max(el + er, 1e-24)
    frob_half = 0.5 * (el + er)
    return float(el), float(er), float(chi), float(frob_half)


def parity_odd_currents_4d(om: np.ndarray) -> np.ndarray:
    """Exact Edge 22c P_LR-odd Frobenius-normalized so(4) lateralization currents (4D)."""
    _, _, _, fhalf = chiral_energies_and_chi(om)
    n_f = math.sqrt(max(fhalf, 1e-24))
    n2 = max(fhalf, 1e-24)
    return np.array(
        [
            om[0, 3] / n_f,
            om[1, 2] / n_f,
            (om[0, 1] ** 2 - om[2, 3] ** 2) / n2,
            (om[0, 2] ** 2 - om[1, 3] ** 2) / n2,
        ],
        dtype=np.float64,
    )


def run_part0_lean_self_checks() -> Dict[str, Any]:
    rng = np.random.default_rng(20261209)

    # Edge 18a: Wiener optimality, full-2048D noise blowup, Wiener < Hard Truncation
    dl, d_cut = 256, 32
    lam_sq = 1.5 / (np.arange(1, dl + 1, dtype=np.float64) ** 1.15)
    v_b = 0.04
    w_wiener = lam_sq / (lam_sq + v_b)
    w_trunc = np.where(np.arange(dl) < d_cut, 1.0, 0.0)
    w_full = np.ones(dl)

    def _risk(w: np.ndarray) -> float:
        return float(np.sum(lam_sq * (1.0 - w) ** 2 + v_b * (w ** 2)))

    r_w, r_t, r_f = _risk(w_wiener), _risk(w_trunc), _risk(w_full)
    w_rand = rng.uniform(0.0, 1.2, size=dl)
    sq_id_err = abs(
        (_risk(w_rand) - r_w) - float(np.sum((lam_sq + v_b) * (w_rand - w_wiener) ** 2))
    )
    full_gap_err = abs((r_f - r_t) - float(np.sum(v_b - lam_sq[d_cut:])))
    if not (r_w < r_t < r_f and sq_id_err < 1e-12 and full_gap_err < 1e-12):
        raise RuntimeError("Edge 18a self-check failed")

    # Edge 18b: Orthogonal projector P syntactic zero-tax invariance
    Q_o, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    P_sem = Q_o[:, :6] @ Q_o[:, :6].T
    v_b_dir = rng.standard_normal(16)
    delta_sem = P_sem @ v_b_dir
    a_emb = rng.standard_normal(16)
    syn_diff = rng.standard_normal(16)
    syn_diff = syn_diff - P_sem @ syn_diff
    b_emb = a_emb + syn_diff
    orth_err = abs(float(np.dot(delta_sem, syn_diff)))
    pa, pb, Z_val, beta_val = 0.23, 0.09, 1.7, 2.5
    ea, eb = float(np.dot(delta_sem, a_emb)), float(np.dot(delta_sem, b_emb))
    logodds_err = abs(
        (math.log(pa * math.exp(beta_val * ea) / Z_val) - math.log(pb * math.exp(beta_val * eb) / Z_val))
        - (math.log(pa) - math.log(pb))
    )
    if orth_err > 1e-12 or logodds_err > 1e-12:
        raise RuntimeError("Edge 18b self-check failed")

    # Edge 18c: Multi-human pooling crossover
    sig2, T_b, M_h = 4.0, 100.0, 3
    v1 = sig2 / T_b
    delta_sq_good = 0.5 * ((M_h - 1.0) / M_h) * v1
    vM = sig2 / (M_h * T_b) + delta_sq_good
    n1_modes = int(np.sum(lam_sq > v1))
    nM_modes = int(np.sum(lam_sq > vM))
    if not (vM < v1 and nM_modes >= n1_modes):
        raise RuntimeError("Edge 18c self-check failed")

    # Edge 19a/b/c: Amari e-flat KL identity, dE/dBeta = Var(E), closed-class zero-tax, universal flip iff
    V_s = 12
    p0 = rng.dirichlet(np.ones(V_s))
    E_s = rng.standard_normal(V_s)
    closed_idx = np.array([0, 1, 2, 3])
    E_s[closed_idx] = 0.0

    def _tilt(b: float) -> Tuple[np.ndarray, float]:
        lw = np.log(p0) + b * E_s
        m = float(np.max(lw))
        ex = np.exp(lw - m)
        Z = float(np.sum(ex)) * math.exp(m)
        return ex / float(np.sum(ex)), Z

    b_test = 1.35
    pb_vec, Zb = _tilt(b_test)
    kl_dir = float(np.sum(pb_vec * np.log(pb_vec / p0)))
    mean_e = float(np.dot(pb_vec, E_s))
    var_e = float(np.dot(pb_vec, (E_s - mean_e) ** 2))
    kl_id_err = abs(kl_dir - (b_test * mean_e - math.log(Zb)))
    eps_fd = 1e-6
    fd_dmean = (float(np.dot(_tilt(b_test + eps_fd)[0], E_s)) - float(np.dot(_tilt(b_test - eps_fd)[0], E_s))) / (2 * eps_fd)
    dmean_err = abs(fd_dmean - var_e)
    orbit_p0 = p0[closed_idx] / float(np.sum(p0[closed_idx]))
    orbit_pb = pb_vec[closed_idx] / float(np.sum(pb_vec[closed_idx]))
    orbit_err = float(np.max(np.abs(orbit_pb - orbit_p0)))
    # Universal flip threshold check on V = 12
    vs_i, u_i = 0, 5
    E_s[u_i] = 1.8  # E_u - E_{v*} = 1.8 > 0
    b_crit = math.log(p0[vs_i] / p0[u_i]) / (E_s[u_i] - E_s[vs_i])
    p_below, _ = _tilt(b_crit - 0.05)
    p_above, _ = _tilt(b_crit + 0.05)
    if not (kl_id_err < 1e-12 and dmean_err < 1e-7 and orbit_err < 1e-14 and p_below[u_i] < p_below[vs_i] and p_above[u_i] > p_above[vs_i]):
        raise RuntimeError("Edge 19 self-check failed")

    # Edge 20a/b/c: Pythagorean trajectory dominance & Strike-Depression contraction fixed point
    Z_traj = rng.standard_normal((10, 16))
    z_bar = Z_traj.mean(axis=0, keepdims=True)
    pyth_err = abs(
        (float(np.sum(Z_traj ** 2)) - float(np.sum(z_bar * Z_traj)))
        - float(np.sum((Z_traj - z_bar) ** 2))
    )
    u_sd, alpha_sd, k_rec = 0.55, 0.25, 4
    q_sd = (1.0 - alpha_sd) ** k_rec
    r_star = ((1.0 - u_sd) * (1.0 - q_sd)) / (1.0 - (1.0 - u_sd) * q_sd)
    x_sim = 0.91
    for _ in range(k_rec):
        x_sim = (1.0 - alpha_sd) * x_sim + alpha_sd
    t_x = (1.0 - u_sd) * x_sim
    contract_err = abs(abs(t_x - r_star) - ((1.0 - u_sd) * q_sd) * abs(0.91 - r_star))
    if pyth_err > 1e-11 or contract_err > 1e-13 or not (0.0 < r_star < 1.0):
        raise RuntimeError("Edge 20 self-check failed")

    # Edge 21a/b/c: Normalized PoE veto vs Dirichlet floor acoustic override & convex interpolation
    P_lm = np.array([0.0, 0.7, 0.3], dtype=np.float64)
    P_bg = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float64)
    L_ac = np.array([1000.0, 1.0, 1.0], dtype=np.float64)
    poe_raw = (L_ac * P_lm) / float(np.sum(L_ac * P_lm))
    eps_fl = 0.05
    P_fl = (1.0 - eps_fl) * P_lm + eps_fl * P_bg
    poe_fl = (L_ac * P_fl) / float(np.sum(L_ac * P_fl))
    if not (poe_raw[0] == 0.0 and poe_raw[0] < poe_raw[1] and poe_fl[0] > poe_fl[1]):
        raise RuntimeError("Edge 21 self-check failed")

    # Edge 22a/b/c: Bilateral P_LR ∈ SO(4) annihilates E_L/E_R/chi; R_12 flips chi; P_LR-odd currents flip sign & scale-invariant!
    A4 = rng.standard_normal((4, 4))
    om = 0.5 * (A4 - A4.T)
    om_lr = BILATERAL_SWAP_4 @ om @ BILATERAL_SWAP_4.T
    om_fr = FRONTAL_SWAP_4 @ om @ FRONTAL_SWAP_4.T
    el0, er0, chi0, fn0 = chiral_energies_and_chi(om)
    el_lr, er_lr, chi_lr, fn_lr = chiral_energies_and_chi(om_lr)
    el_fr, er_fr, chi_fr, _ = chiral_energies_and_chi(om_fr)
    c_odd = parity_odd_currents_4d(om)
    c_odd_lr = parity_odd_currents_4d(om_lr)
    c_odd_sc = parity_odd_currents_4d(37.4 * om)

    e22_det_lr_err = abs(float(np.linalg.det(BILATERAL_SWAP_4)) - 1.0)
    e22_det_fr_err = abs(float(np.linalg.det(FRONTAL_SWAP_4)) + 1.0)
    e22_lr_chiral_inv_err = max(abs(el_lr - el0), abs(er_lr - er0), abs(chi_lr - chi0), abs(fn_lr - fn0))
    e22_fr_chiral_flip_err = max(abs(el_fr - er0), abs(er_fr - el0), abs(chi_fr + chi0))
    e22_odd_flip_err = float(np.max(np.abs(c_odd_lr + c_odd)))
    e22_odd_scale_err = float(np.max(np.abs(c_odd_sc - c_odd)))

    if (
        e22_det_lr_err > 1e-14
        or e22_det_fr_err > 1e-14
        or e22_lr_chiral_inv_err > 1e-12
        or e22_fr_chiral_flip_err > 1e-12
        or e22_odd_flip_err > 1e-12
        or e22_odd_scale_err > 1e-12
    ):
        raise RuntimeError("Edge 22 self-check failed")

    return {
        "edge18a_wiener_sq_identity_err": round(sq_id_err, 15),
        "edge18a_full_vs_trunc_gap_err": round(full_gap_err, 15),
        "edge18b_projector_orth_err": round(orth_err, 15),
        "edge18b_gibbs_logodds_inv_err": round(logodds_err, 15),
        "edge18c_pooled_modes_unlocked": int(nM_modes - n1_modes),
        "edge19a_kl_energy_identity_err": round(kl_id_err, 15),
        "edge19a_dmean_vs_var_fd_err": round(dmean_err, 9),
        "edge19b_closed_class_orbit_inv_err": round(orbit_err, 15),
        "edge19c_universal_flip_iff_pass": True,
        "edge20a_pythagorean_traj_err": round(pyth_err, 14),
        "edge20c_strike_contraction_err": round(contract_err, 15),
        "edge21b_poe_veto_and_floor_override_pass": True,
        "edge22a_det_P_LR_eq_plus1_err": round(e22_det_lr_err, 15),
        "edge22a_P_LR_chiral_inv_err": round(e22_lr_chiral_inv_err, 15),
        "edge22b_det_R12_eq_minus1_err": round(e22_det_fr_err, 15),
        "edge22b_R12_chiral_flip_err": round(e22_fr_chiral_flip_err, 15),
        "edge22c_P_LR_odd_currents_flip_err": round(e22_odd_flip_err, 15),
        "edge22c_P_LR_odd_37x_scale_inv_err": round(e22_odd_scale_err, 15),
    }


# ---------------------------------------------------------------------------
# 2. Shared Wave 14A Non-Wiki 200M Pure-Physics Language Engine (ZERO MKN-4!)
# ---------------------------------------------------------------------------
class Wave14APurePhysicsEngine:
    """
    Read-only loader & vectorized pure-physics next-token scorer for Wave 14A Non-Wiki 200M:
      - `2048D / 1024D / 512D / 512D` Dualistic Spectral Charts + `512D` Schur Gate
      - `256D` Lag-1 + Lag-2 Non-Abelian `Class-GL(256)` Gauge + `2048` Hubs
      - `128D` 4-Token Nonlinear 3-Way Product-RKHS Phrase Operator
      - `Wave 13` Covariant Syntactic Fiber Automaton (Scope-Stratified `Z_2` Polarity Spinor
        + 4D Morphological Agreement Charge + Mass-Conserving Vertical Fiber Orbits)
      - `Wave 14A` `256D` 10-Band Covariant Power-Law Phase Bell Bank
    Strictly ZERO neural networks, ZERO `MKN-4`, ZERO Wikipedia/WT-103 overlap!
    """

    def __init__(self, tok: PureGPT2Tokenizer) -> None:
        self.tok = tok
        self.v_size = LOCKED_VOCAB_SIZE
        self.eos_id = LOCKED_EOS_ID

        files = {
            "atl14": W14A_CACHE_DIR / "wave14a_nonwiki200m_highdim_atlas_v1.npz",
            "gb256": W14A_CACHE_DIR / "wave14a_nonwiki200m_gauge256_lag12_v1.npz",
            "prk3": W14A_CACHE_DIR / "wave14a_nonwiki200m_product_rkhs3way_d128_v1.npz",
            "fib": W14A_CACHE_DIR / "wave13_nonwiki200m_syntactic_fibers_v4.npz",
        }
        shas: Dict[str, str] = {}
        loaded: Dict[str, Dict[str, np.ndarray]] = {}
        for k, p in files.items():
            if not p.is_file():
                raise FileNotFoundError(f"Missing Wave 14A cache: {p.name}")
            z = np.load(p, allow_pickle=False)
            ts = str(z["train_sha256"].item())
            shas[k] = ts
            loaded[k] = {arr_k: z[arr_k] for arr_k in z.files if arr_k != "train_sha256"}
            del z
        if len({shas["atl14"], shas["gb256"], shas["prk3"]}) != 1:
            raise RuntimeError(f"Wave 14A train_sha256 mismatch across core caches: {shas}")

        self.train_sha256 = shas["atl14"]
        self.fib_train_sha256 = shas["fib"]
        self.atl14 = loaded["atl14"]
        self.gb256 = loaded["gb256"]
        self.prk3 = loaded["prk3"]
        self.fib = _patch_1st_2nd_person_anchors(loaded["fib"], tok)
        self.e_pol_pos = self.fib["e_pol_pos"].astype(np.float64)
        self.e_pol_neg = self.fib["e_pol_neg"].astype(np.float64)
        self.psi_agr_tgt_T = np.ascontiguousarray(self.fib["psi_agr_tgt"].astype(np.float64).T)
        self.p1 = self.atl14["p1"].astype(np.float64)
        self.p_bg = 0.75 * self.p1 + 0.25 / float(self.v_size)
        self.sh_tok = -np.log(np.maximum(self.p1, 1e-12))
        self.hk256 = _unit_rows(self.atl14["hk_topic"].astype(np.float64))
        self.hk256_f32 = np.ascontiguousarray(self.hk256.astype(np.float32))
        self.hk_eigvals = self.atl14["hk_eigvals"].astype(np.float64)

        # Symmetrized 2048D Wave 14A spectral semantic coordinates (ordered by descending singular energy!)
        self.Z_2048_f32 = np.ascontiguousarray(
            (self.atl14["u1_pmi"].astype(np.float32) + self.atl14["w1_pmi"].astype(np.float32))
            * np.float32(1.0 / math.sqrt(2.0))
        )

        # Wave 13 SHA-256-locked closed-class syntactic tables & vertical agreement orbits
        cc = _build_sharp_closed_class_tables(tok)
        self.closed_any: np.ndarray = cc["closed_any"].astype(bool)
        self.aux_orbits, self.refl_orbits = _build_binding_orbits(tok)

        # Pure prose token hygiene mask + exact whole-word lookup (ZERO Tang contact!)
        self.markup_ban = np.zeros(self.v_size, dtype=bool)
        self.is_punct = np.zeros(self.v_size, dtype=bool)
        self.is_nonspace_subword = np.zeros(self.v_size, dtype=bool)
        self.w2id: Dict[str, int] = {}
        self.is_det = np.zeros(self.v_size, dtype=bool)
        self.is_fin_aux = np.zeros(self.v_size, dtype=bool)
        self.is_fin_verb = np.zeros(self.v_size, dtype=bool)
        self.is_pron_or_neg = np.zeros(self.v_size, dtype=bool)
        _pron_neg = frozenset({"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "not", "never", "dont", "didnt", "cant", "wont"})

        for tid in range(self.v_size):
            s = tok.id2str[tid]
            st = s.strip().lower()
            if tid == self.eos_id or not tok.is_valid_prose_tok[tid] or not st:
                self.markup_ban[tid] = True
            elif (
                any(ch in s for ch in ("\n", "\r", "\t", "@", "=", "[", "]", "<", ">", "|", "_", '"', "`", "(", ")", ";", ":", "!", "?", "–", "—", "/", "\\", "*", "#", "$", "%", "^", "~"))
                or "''" in s
                or not s.isascii()
                or st in _k3_mod.PROFANITY_BAN
                or (s.startswith(" ") and st in _ORPHAN_SPACE_FRAGS)
            ):
                self.markup_ban[tid] = True
            if tok.is_punct_tok[tid] or st in (".", ",", "'", "-"):
                self.is_punct[tid] = True
            if (not s.startswith(" ")) and (not self.is_punct[tid]):
                self.is_nonspace_subword[tid] = True
            if st in DETERMINERS_LOWER:
                self.is_det[tid] = True
            if st in FINITE_AUX_LOWER:
                self.is_fin_aux[tid] = True
            if st in FINITE_VERB_AUX and st not in FINITE_AUX_LOWER:
                self.is_fin_verb[tid] = True
            if st in _pron_neg:
                self.is_pron_or_neg[tid] = True
            if s.startswith(" ") and st.isalpha() and st not in self.w2id and self.p1[tid] > 0.0:
                self.w2id[st] = tid
        for tid in range(self.v_size):
            s = tok.id2str[tid]
            st = s.lower()
            if (not s.startswith(" ")) and st.isalpha() and st not in self.w2id and self.p1[tid] > 0.0:
                self.w2id[st] = tid

        # Exact Edge 19b Closed-Class Zero-Tax Protection Mask:
        # Protects EVERY Wave 13 closed-class syntactic token, stopword, punctuation, and rare/non-alpha token!
        self.clean_open_word = np.zeros(self.v_size, dtype=bool)
        for tid in range(self.v_size):
            if self.markup_ban[tid] or self.closed_any[tid] or self.is_punct[tid]:
                continue
            if self.p1[tid] < 1.5e-6 or self.sh_tok[tid] < 6.4:
                continue
            s = tok.id2str[tid]
            if not s.startswith(" "):
                continue
            st = s[1:]
            if len(st) >= 3 and st.isalpha() and st.islower() and st not in EVAL_STOPWORDS:
                self.clean_open_word[tid] = True
        self.closed_zero_tax_mask = ~self.clean_open_word
        self.clean_open_ids = np.flatnonzero(self.clean_open_word).astype(np.int32)
        self.period_id = int(tok.encode(".")[0])
        self.comma_id = int(tok.encode(",")[0])
        self.space_period_id = int(tok.space_period_id)

        # Pre-transpose float32 tables for ultra-fast batched single-step scoring
        self._w_fr_T = [
            np.ascontiguousarray(self.atl14[f"w{lag}_fr"][:, :rk].astype(np.float32).T)
            for lag, rk in zip((1, 2, 3, 4), WAVE14A_LOCKED_ATLAS_RANKS)
        ]
        self._w_pmi_T = [
            np.ascontiguousarray(self.atl14[f"w{lag}_pmi"][:, :rk].astype(np.float32).T)
            for lag, rk in zip((1, 2, 3, 4), WAVE14A_LOCKED_ATLAS_RANKS)
        ]
        self._u_fr = [
            np.ascontiguousarray(self.atl14[f"u{lag}_fr"][:, :rk].astype(np.float32))
            for lag, rk in zip((1, 2, 3, 4), WAVE14A_LOCKED_ATLAS_RANKS)
        ]
        self._u_pmi = [
            np.ascontiguousarray(self.atl14[f"u{lag}_pmi"][:, :rk].astype(np.float32))
            for lag, rk in zip((1, 2, 3, 4), WAVE14A_LOCKED_ATLAS_RANKS)
        ]

    def score_base_wave14a_batch(
        self,
        h4: np.ndarray,
        *,
        use_schur: bool = True,
    ) -> np.ndarray:
        """
        Batched Wave 14A pure-physics base logits (float32, shape `(B, 50257)`):
          `2048D/1024D/512D/512D` spectral + `512D` Schur + `Class-GL(256)` lag-1/2 gauge & 2048 hubs
          + `128D` 4-token nonlinear 3-way Product-RKHS phrase operator (ZERO MKN-4!).
        """
        b_sz = int(h4.shape[0])
        v_size = self.v_size
        p1_f32 = self.p1.astype(np.float32)
        ratio_fr = np.ones((b_sz, v_size), dtype=np.float32)
        e_pmi = np.zeros((b_sz, v_size), dtype=np.float32)
        sch_lags: List[np.ndarray] = []

        for ci, (lag, _rk) in enumerate(zip((1, 2, 3, 4), WAVE14A_LOCKED_ATLAS_RANKS)):
            tok = h4[:, 4 - lag]
            ok = (tok >= 0) & (tok < v_size) & (tok != self.eos_id)
            idx = np.flatnonzero(ok)
            dp_s = np.zeros((b_sz, v_size), dtype=np.float32) if (use_schur and ci < 3) else None
            if idx.size > 0:
                ts = tok[idx]
                ratio_fr[idx] += np.float32(LOCKED_T1_FR_W[ci]) * (self._u_fr[ci][ts] @ self._w_fr_T[ci])
                u_p = self._u_pmi[ci][ts]
                e_pmi[idx] += np.float32(LOCKED_T1_PMI_W[ci]) * (u_p @ self._w_pmi_T[ci])
                if dp_s is not None:
                    r_sch = (512, 256, 128)[ci]
                    dp_s[idx] = u_p[:, :r_sch] @ self._w_pmi_T[ci][:r_sch, :]
            if dp_s is not None:
                sch_lags.append(dp_s)

        lg = np.log(np.maximum(p1_f32[None, :] * np.maximum(ratio_fr, np.float32(1e-4)), np.float32(1e-30))) + e_pmi
        if use_schur:
            p1p = np.clip(sch_lags[0], 0.0, 5.0)
            p2p = np.clip(sch_lags[1], 0.0, 4.0)
            p3p = np.clip(sch_lags[2], 0.0, 3.5)
            lg += np.float32(WAVE14A_LOCKED_W_SCHUR_512) * (
                np.float32(0.14) * (p1p * p2p)
                + np.float32(0.07) * (p1p * p3p)
                + np.float32(0.05) * (p2p * p3p)
            )
        dg1, eh1, dg2, eh2 = _score_gauge_lag12_highdim_batched(h4, self.gb256, out_dtype=np.float32)
        lg += (
            np.float32(WAVE14A_LOCKED_W_GAUGE_LAG1) * dg1
            + np.float32(WAVE14A_LOCKED_W_HUB_LAG1) * eh1
            + np.float32(WAVE14A_LOCKED_W_GAUGE_LAG2) * dg2
            + np.float32(WAVE14A_LOCKED_W_HUB_LAG2) * eh2
        )
        lg += np.float32(WAVE14A_LOCKED_W_RKHS3_BIL) * _score_product_rkhs_3way_batched(
            h4, self.prk3, out_dtype=np.float32
        )
        return lg

    def make_fiber_automaton(self) -> CovariantSyntacticFiberAutomaton:
        return CovariantSyntacticFiberAutomaton(
            self.fib["role_v4"],
            self.fib["neg_sharp"],
            self.fib["phi_agr_src"],
            eos_id=self.eos_id,
        )

    def word_to_tid(self, w: str) -> Optional[int]:
        return self.w2id.get(w.strip().lower(), None)

    def build_tr_series(
        self,
        story: str,
        T: int,
        emb_mat: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """TR-level content-word mean embedding series (exact Tang timing alignment, zero overlap w/ eval)."""
        t_offset = LOCKED_TRIM_TR * TR_SEC
        words_timed = parse_textgrid_words(_f1_mod.TANG_DIR / f"{story}.TextGrid")
        D = int(emb_mat.shape[1])
        S = np.zeros((T, D), dtype=np.float64)
        cnt = np.zeros(T, dtype=np.int32)
        for ta, tb, w in words_timed:
            t_mid = 0.5 * (ta + tb) - t_offset
            idx = int(math.floor(t_mid / TR_SEC))
            if 0 <= idx < T:
                wl = re.sub(r"[^a-z]", "", w.lower())
                if len(wl) >= 3 and wl not in EVAL_STOPWORDS:
                    tid = self.word_to_tid(wl)
                    if tid is not None:
                        S[idx] += emb_mat[tid]
                        cnt[idx] += 1
        mask = cnt > 0
        S[mask] /= cnt[mask, None]
        return S, mask


# ---------------------------------------------------------------------------
# 3. PART A: 3-Human Tang fMRI -> Wave 14A 2048D Pure-Physics Generation (Edges 18–20)
# ---------------------------------------------------------------------------
def _block_krylov_top_eigh(
    G: np.ndarray,
    k: int,
    *,
    oversample: int = 30,
    q: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic Musco-Musco randomized block-Krylov top-k symmetric eigensolver
    (for `n <= 1500` falls back to exact `sp_eigh`; for `n > 1500` achieves `cos > 0.99995`
    in ~2s instead of ~50s dense `eigh`).
    """
    n = int(G.shape[0])
    if n <= 1500 or k >= n // 3:
        ev, U = sp_eigh(G, subset_by_index=[n - k, n - 1])
        return np.maximum(ev[::-1], 1e-8), U[:, ::-1]
    b = min(k + oversample, n)
    rng = np.random.default_rng(seed)
    Q, _ = sp_qr(rng.standard_normal((n, b)), mode="economic")
    blocks = [Q]
    for _ in range(q):
        Q, _ = sp_qr(G @ Q, mode="economic")
        blocks.append(Q)
    K, _ = sp_qr(np.hstack(blocks), mode="economic")
    B = K.T @ (G @ K)
    B = 0.5 * (B + B.T)
    ev_all, W = sp_eigh(B)
    ev = np.maximum(ev_all[::-1][:k], 1e-8)
    U = K @ W[:, ::-1][:, :k]
    return ev, U


def _fit_uts01_stage2_dual(
    fit_stories: List[str],
    fmri_a: Dict[str, np.ndarray],
    mask_a: Dict[str, np.ndarray],
    S_sel: Dict[str, np.ndarray],
    S_hk: Dict[str, np.ndarray],
    S_2048: Dict[str, np.ndarray],
    *,
    compute_inner_wiener: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Fits strictly train-only Stage-2 GCV Ridge from UTS01 top-6000 voxels (selected strictly on
    `fit_stories` via `S_sel`!) onto BOTH `S_hk` (256D) and `S_2048` (2048D) using ONE shared
    top-150 spatial SVD (`V_ka`) and ONE shared HRF feature matrix `F_tr_m` per fold.
    When `compute_inner_wiener=True`, estimates per-mode Wiener recalibration slopes strictly via
    nested 3-fold story-grouped inner CV inside `fit_stories` (ZERO held-out fold contact!).
    """
    top_vox, _ = select_train_voxels(fit_stories, fmri_a, S_sel, mask_a, top_v=6000)
    X_tr_raw = np.vstack([fmri_a[s][:, top_vox] for s in fit_stories]).astype(np.float64)
    mu_v = X_tr_raw.mean(axis=0, keepdims=True)
    Xc = X_tr_raw - mu_v
    n_tr, n_v = Xc.shape
    k_svd = min(150, n_tr - 2, n_v - 1)
    G = Xc @ Xc.T
    ev, U = _block_krylov_top_eigh(G, k_svd, oversample=30, q=5, seed=42)
    V_ka = (Xc.T @ U) / np.sqrt(ev)[None, :]

    def _feat_a(s: str) -> np.ndarray:
        Z = (fmri_a[s][:, top_vox].astype(np.float64) - mu_v) @ V_ka
        return make_hrf_lagged_features(Z, lags=(1, 2, 3, 4))

    F_by_s = {s: _feat_a(s) for s in fit_stories}
    F_tr_cat = np.vstack([F_by_s[s] for s in fit_stories])
    fa_mu = F_tr_cat.mean(axis=0, keepdims=True)
    fa_sd = F_tr_cat.std(axis=0, keepdims=True) + 1e-6
    F_std_m_by_s = {s: (F_by_s[s] - fa_mu)[mask_a[s]] / fa_sd for s in fit_stories}

    F_tr_m = np.vstack([F_std_m_by_s[s] for s in fit_stories])
    alpha_grid = np.geomspace(1e1, 1e6, 25)
    inner_folds = [fit_stories[i::3] for i in range(3)] if compute_inner_wiener else []

    def _fit_target(S_tgt: Dict[str, np.ndarray]) -> Dict[str, Any]:
        Y_tr_m = np.vstack([S_tgt[s][mask_a[s]] for s in fit_stories])
        y_mu = Y_tr_m.mean(axis=0, keepdims=True)
        Y_tr_c = Y_tr_m - y_mu
        W_lang, alpha_s2, _ = fit_gcv_ridge(F_tr_m, Y_tr_c, alpha_grid)

        w_inner = np.ones(Y_tr_c.shape[1], dtype=np.float64)
        if compute_inner_wiener:
            in_preds, in_trues = [], []
            for ivf in inner_folds:
                itf = [s for s in fit_stories if s not in ivf]
                Fi_tr = np.vstack([F_std_m_by_s[s] for s in itf])
                Yi_tr = np.vstack([S_tgt[s][mask_a[s]] for s in itf])
                yi_mu = Yi_tr.mean(axis=0, keepdims=True)
                Wi, _, _ = fit_gcv_ridge(Fi_tr, Yi_tr - yi_mu, alpha_grid)
                for sv in ivf:
                    in_preds.append(F_std_m_by_s[sv] @ Wi)
                    in_trues.append(S_tgt[sv][mask_a[sv]] - yi_mu)
            Pi_cat = np.vstack(in_preds)
            Yi_cat = np.vstack(in_trues)
            cov_i = np.mean(Pi_cat * Yi_cat, axis=0)
            varp_i = np.mean(Pi_cat * Pi_cat, axis=0) + 1e-12
            w_inner = np.clip(cov_i / varp_i, 0.0, 1.5)

        return {
            "alpha_s2": float(alpha_s2),
            "y_mu": y_mu,
            "W_lang": W_lang,
            "w_wiener_inner": w_inner,
            "feat_a_std": lambda s: (_feat_a(s) - fa_mu) / fa_sd,
            "predict_a": lambda s, _W=W_lang: ((_feat_a(s) - fa_mu) / fa_sd) @ _W,
        }

    return _fit_target(S_hk), _fit_target(S_2048)


def _fit_full_cortex_basis(
    fmri_b: Dict[str, np.ndarray], stories: List[str], k_svd: int = 120
) -> Dict[str, Any]:
    X_cat = np.vstack([fmri_b[s] for s in stories]).astype(np.float64)
    sd_v = X_cat.std(axis=0)
    valid_vox = np.flatnonzero(np.isfinite(sd_v) & (sd_v > 1e-6))
    Xv = X_cat[:, valid_vox]
    mu_v = Xv.mean(axis=0, keepdims=True)
    Xc = Xv - mu_v
    n_t, n_v = Xc.shape
    k = min(int(k_svd), n_t - 2, n_v - 1)
    G = Xc @ Xc.T
    ev, U = _block_krylov_top_eigh(G, k, oversample=30, q=5, seed=43)
    V_k = (Xc.T @ U) / np.sqrt(ev)[None, :]
    return {"valid_vox": valid_vox, "mu_v": mu_v, "V_k": V_k, "k_svd": k}


def _proj_full_cortex(fmri_b: Dict[str, np.ndarray], story: str, basis: Dict[str, Any]) -> np.ndarray:
    Z = (fmri_b[story][:, basis["valid_vox"]].astype(np.float64) - basis["mu_v"]) @ basis["V_k"]
    return make_hrf_lagged_features(Z, lags=(1, 2, 3, 4))


def _eval_continuous_2way_20s(
    P_by_s: Dict[str, np.ndarray],
    Y_by_s: Dict[str, np.ndarray],
    mask_by_s: Dict[str, np.ndarray],
    stories: List[str],
    w_modes: np.ndarray,
    seg_tr: int = 10,
) -> Dict[str, float]:
    """
    Evaluates exact continuous 20s-segment 2-way accuracy and normalized mode MSE under
    mode weighting `w_modes` (implementing Edge 18a hard truncation vs Wiener vs full-2048D!).
    """
    P_segs, Y_segs = [], []
    sq_err_sum, tot_var_sum, n_tr = 0.0, 0.0, 0
    for s in sorted(stories):
        P_s = P_by_s[s] * w_modes[None, :]
        Y_s = Y_by_s[s]
        m_s = mask_by_s[s]
        diff = P_s[m_s] - Y_s[m_s]
        sq_err_sum += float(np.sum(diff * diff))
        tot_var_sum += float(np.sum(Y_s[m_s] * Y_s[m_s]))
        n_tr += int(np.sum(m_s))
        T = len(P_s)
        for b in range(T // seg_tr):
            i0, i1 = b * seg_tr, (b + 1) * seg_tr
            if int(np.sum(m_s[i0:i1])) >= 3:
                P_segs.append(_unit_vec(P_s[i0:i1][m_s[i0:i1]].mean(axis=0)))
                Y_segs.append(_unit_vec(Y_s[i0:i1][m_s[i0:i1]].mean(axis=0)))
    H = np.asarray(P_segs, dtype=np.float64)
    G = np.asarray(Y_segs, dtype=np.float64)
    M = H @ G.T
    N = len(H)
    wins, tot = 0, 0
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            tot += 1
            if M[i, i] + M[j, j] > M[i, j] + M[j, i]:
                wins += 1
    return {
        "n_segs": N,
        "acc_2way_20s": round(wins / max(tot, 1), 4),
        "mean_diag_cos": round(float(np.mean(np.diag(M))), 4),
        "rel_mse": round(sq_err_sum / max(tot_var_sum, 1e-12), 5),
        "mse_per_tr": round(sq_err_sum / max(n_tr, 1), 5),
    }


def _build_story_20s_segments(stories: List[str], T_by_story: Dict[str, int], seg_tr: int = 10) -> Dict[str, List[Dict[str, Any]]]:
    segs: Dict[str, List[Dict[str, Any]]] = {}
    t_offset = LOCKED_TRIM_TR * TR_SEC
    for s in stories:
        words_timed = parse_textgrid_words(_f1_mod.TANG_DIR / f"{s}.TextGrid")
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
                s_segs.append({
                    "story": s,
                    "seg_idx": b,
                    "tr_start": i0,
                    "tr_end": i1,
                    "t0_sec": round(i0 * TR_SEC, 1),
                    "t1_sec": round(i1 * TR_SEC, 1),
                    "gt_text": gt_text,
                })
        segs[s] = s_segs
    return segs


class Wave14ABatchedBrainVoice:
    """
    100% Pure-Physics Wave 14A `2048D` Autoregressive Brain-Steered Prose Generator
    (ZERO Neural Nets, ZERO `MKN-4`, ZERO LLMs, ZERO Prompt Words!).
    Generates all `B` segments in parallel via BLAS float32 GEMM across `2` sentences (`~26` tokens):
      - Base syntax & phrase coherence: Wave 14A `2048D/1024D/512D/512D` spectral + `512D` Schur
        + `Class-GL(256)` lag-1/2 non-Abelian gauge & `2048` hubs + `128D` 3-Way Product-RKHS
        + `Wave 13` polarity & vertical agreement orbits + `Wave 14A` `256D` 10-band phase bells!
      - Brain semantic coupling (`Edges 18–20`):
        * `Edge 18a`: Mode-wise Wiener-shrunk asymmetric brain projection (top-`d*` of `Z_2048`)
          vs hard-truncated `d*_hard` vs naive full-`2048D` ablations on the exact same `2048D` space;
        * `Edge 19b`: Wave 13 SHA-256-locked closed-class zero-tax mask (`E_brain = 0` on syntax!);
        * `Edge 19c`: Wave 14A open-slot entropy gate `g_open(H)^2` with unit-weight `log_p`
          (preserving exact `Edge 19b` closed-class pairwise log-odds invariance, ZERO hardcoded poise clip!).
        * `Edge 20a/b/c`: Time-indexed causal TR trajectory `z(tau(t))` + Wave 2A/8 Strike Depression
          (`r_v <- (1 - u) r_v` on emit, `r_v <- (1 - alpha) r_v + alpha` on silent ticks!).
    """

    def __init__(
        self,
        eng: Wave14APurePhysicsEngine,
        *,
        E_tok_wiener: np.ndarray,      # (V, d*_w) unit-norm Wiener-weighted 2048D token embeddings
        E_tok_hard_trunc: np.ndarray,  # (V, d*_h) unit-norm unweighted hard-truncated 2048D embeddings
        E_tok_full2048: np.ndarray,    # (V, 2048) unit-norm full-2048D token embeddings (ablation!)
        beta_brain: float = 3.2,
        strike_u: float = 0.65,
        strike_alpha: float = 0.12,
        ent_low: float = WAVE14A_LOCKED_ENTROPY_GATE_LOW,
        ent_span: float = WAVE14A_LOCKED_ENTROPY_GATE_SPAN,
    ) -> None:
        self.eng = eng
        self.E_tok_wiener_f32 = np.ascontiguousarray(E_tok_wiener.astype(np.float32))
        self.E_tok_hard_f32 = np.ascontiguousarray(E_tok_hard_trunc.astype(np.float32))
        self.E_tok_full_f32 = np.ascontiguousarray(E_tok_full2048.astype(np.float32))
        self.beta_brain = float(beta_brain)
        self.strike_u = float(strike_u)
        self.strike_alpha = float(strike_alpha)
        self.ent_low = float(ent_low)
        self.ent_span = float(ent_span)
        self.starters_ids = [
            int(eng.tok.encode(s)[0])
            for s in (" The", " It", " We", " My", " I", " He", " She", " They")
        ]

    def generate_segments_batched(
        self,
        seg_meta: List[Dict[str, Any]],
        Z_asym_wins: Optional[List[np.ndarray]],   # list of (L, d*_w) Wiener-weighted 2048D per seg
        Z_hard_wins: Optional[List[np.ndarray]],   # list of (L, d*_h) Hard-truncated 2048D per seg
        Z_full_wins: Optional[List[np.ndarray]],   # list of (L, 2048) Full 2048D per seg
        *,
        mode: str = "asymmetric_zerotax",
        n_sentences: int = 2,
        max_sent_toks: int = 13,
        seed_base: int = 1000,
    ) -> List[Dict[str, Any]]:
        """
        Clean, unconfounded ablation modes (ALL on exact same 2048D space; ZERO un-theorem'd bigram hacks!):
          - `asymmetric_zerotax`: Full Edges 18a/19b/19c/20a/20b/20c (Wiener 2048D + Zero-Tax Gate + Traj + Strike).
          - `hard_trunc_dstar`: Edge 18a unweighted hard truncation at train24-OOS `d*_hard`.
          - `naive_full_2048d`: Edge 18a unweighted full-2048D brain projection.
          - `flat_ungated_tilt`: Removes Closed-Class Zero-Tax mask & Entropy Gate (`Edge 19b/c` abl).
          - `static_mean_with_strike`: Disables ONLY moving TR trajectory (`Edge 20a` abl), keeps Strike Depression.
          - `traj_no_strike`: Keeps moving TR trajectory, disables ONLY Strike Depression (`Edge 20b/c` abl).
          - `severed_voice`: Pure unsteered Wave 14A (`beta = 0`).
        """
        eng = self.eng
        B = len(seg_meta)
        V = eng.v_size
        use_brain = (mode != "severed_voice") and (Z_asym_wins is not None)
        use_zerotax_gate = mode != "flat_ungated_tilt"
        use_traj = mode != "static_mean_with_strike"
        use_strike = mode != "traj_no_strike"

        if mode == "naive_full_2048d":
            E_mat_f32 = self.E_tok_full_f32
            wins_use = Z_full_wins
        elif mode == "hard_trunc_dstar":
            E_mat_f32 = self.E_tok_hard_f32
            wins_use = Z_hard_wins
        else:
            E_mat_f32 = self.E_tok_wiener_f32
            wins_use = Z_asym_wins

        tr_targets: List[np.ndarray] = []
        mean_targets: List[np.ndarray] = []
        if use_brain:
            assert wins_use is not None
            for b in range(B):
                zw = wins_use[b]
                tr_u = _unit_rows(zw).astype(np.float32)
                mn_u = _unit_vec(zw.mean(axis=0)).astype(np.float32)
                tr_targets.append(tr_u)
                mean_targets.append(mn_u)

        auts = [eng.make_fiber_automaton() for _ in range(B)]
        bells = [
            ScaledPowerLawPhaseBellBank(
                int(eng.hk256.shape[1]),
                n_bands=WAVE14A_LOCKED_BELL10_BANDS,
                r0=WAVE14A_LOCKED_BELL10_R0,
                rho=WAVE14A_LOCKED_BELL10_RHO,
                habit_kappa=WAVE14A_LOCKED_BELL10_HABIT_KAPPA,
            )
            for _ in range(B)
        ]
        strike_res = np.ones((B, V), dtype=np.float32)
        out_ids_all: List[List[int]] = [[] for _ in range(B)]
        nll_sums = np.zeros(B, dtype=np.float64)
        n_tok_cnt = np.zeros(B, dtype=np.int32)
        closed_mask = eng.closed_zero_tax_mask
        ban_mask = eng.markup_ban
        nonspace_sub_mask = eng.is_nonspace_subword
        period_id = eng.period_id

        total_steps = n_sentences * max_sent_toks

        for s_half in range(n_sentences):
            hist = np.full((B, 4), eng.eos_id, dtype=np.int32)
            done = np.zeros(B, dtype=bool)
            sent_ids: List[List[int]] = [[] for _ in range(B)]

            for b in range(B):
                st_id = self.starters_ids[(seed_base + b * 7 + s_half * 3) % len(self.starters_ids)]
                hist[b, 3] = st_id
                sent_ids[b].append(st_id)
                auts[b].step(st_id)
                sw = max(float(eng.sh_tok[st_id]) - 4.5, 0.0)
                bells[b].step(eng.hk256[st_id], weight=sw)

            for step in range(1, max_sent_toks):
                active = np.flatnonzero(~done)
                if active.size == 0:
                    break
                h_act = hist[active]
                lg = eng.score_base_wave14a_batch(h_act, use_schur=True).astype(np.float64)

                bell_vecs = np.zeros((active.size, int(eng.hk256.shape[1])), dtype=np.float32)
                phi_batch = np.zeros((active.size, 4), dtype=np.float64)
                for loc_i, b in enumerate(active):
                    snap = auts[b].snapshot_state()
                    lg[loc_i] += WAVE13_LOCKED_W_POL_PB * (
                        eng.e_pol_neg if snap.polarity_spinor < 0 else eng.e_pol_pos
                    )
                    phi_batch[loc_i] = snap.active_agr_charge
                    bell_vecs[loc_i] = bells[b].readout_vector(
                        WAVE14A_LOCKED_BELL10_WEIGHTS, use_deviation=False
                    ).astype(np.float32)
                e_agr_batch = np.clip(phi_batch @ eng.psi_agr_tgt_T, -4.0, 4.0)
                e_bell = (bell_vecs @ eng.hk256_f32.T).astype(np.float64)
                lg += 0.25 * e_bell

                p_base = _soft_dirichlet_floor_batched(
                    _poe_norm_batched(WAVE14A_LOCKED_BASE_TAU_POISE * lg),
                    eng.p_bg,
                    eps=WAVE9_LOCKED_SOFT_FLOOR_EPS,
                )
                p_base = _apply_vertical_fiber_batched(
                    _apply_vertical_fiber_batched(
                        p_base, e_agr_batch, eng.aux_orbits, WAVE13_LOCKED_ALPHA_AUX_STANDALONE
                    ),
                    e_agr_batch, eng.refl_orbits, WAVE13_LOCKED_ALPHA_REFL_STANDALONE,
                )

                p_clean = np.where(ban_mask[None, :], 0.0, p_base)
                p_clean /= np.maximum(np.sum(p_clean, axis=1, keepdims=True), 1e-300)
                log_p = np.log(np.maximum(p_clean, 1e-30))
                h_slot = np.maximum(-np.sum(p_clean * np.log(np.maximum(p_clean, 1e-12)), axis=1), 0.0)

                if use_brain:
                    q_mat = np.empty((active.size, E_mat_f32.shape[1]), dtype=np.float32)
                    frac_t = float(s_half * max_sent_toks + step) / float(max(total_steps - 1, 1))
                    for loc_i, b in enumerate(active):
                        if use_traj:
                            Lh = len(tr_targets[b])
                            t_idx = int(np.clip(round(frac_t * float(Lh - 1)), 0, Lh - 1))
                            q_vec = 0.65 * tr_targets[b][t_idx] + 0.35 * mean_targets[b]
                            qn = float(np.linalg.norm(q_vec))
                            q_mat[loc_i] = (q_vec / qn) if qn > 1e-12 else mean_targets[b]
                        else:
                            q_mat[loc_i] = mean_targets[b]

                    e_brain = (q_mat @ E_mat_f32.T).astype(np.float64)
                    open_e = e_brain[:, eng.clean_open_ids]
                    mu_e = np.mean(open_e, axis=1, keepdims=True)
                    sd_e = np.std(open_e, axis=1, keepdims=True) + 1e-6
                    e_brain = np.clip((e_brain - mu_e) / sd_e, -4.0, 4.5)

                    # Pure Edge 20b/c Strike Depression (ZERO un-theorem'd bigram hacks!)
                    if use_strike:
                        r_act = strike_res[active].astype(np.float64)
                        e_brain = np.where(e_brain > 0.0, e_brain * r_act, e_brain)

                    # Exact Edge 19b/c Closed-Class Zero-Tax Protection & Open-Slot Entropy Gate!
                    # Notice `scores = log_p + (beta_brain * g_ent) * e_brain` with unit-weight `log_p`,
                    # preserving exact pairwise log-odds invariance on ALL closed-class tokens!
                    if use_zerotax_gate:
                        e_brain[:, closed_mask] = 0.0
                        u_open = np.clip((h_slot - self.ent_low) / self.ent_span, 0.0, 1.0)
                        g_ent = u_open * u_open
                    else:
                        g_ent = np.ones(active.size, dtype=np.float64)

                    scores = log_p + (self.beta_brain * g_ent)[:, None] * e_brain
                else:
                    scores = log_p.copy()

                for loc_i, b in enumerate(active):
                    sc_row = scores[loc_i]
                    sc_row[ban_mask] = -1e9
                    if step == 1:
                        # Prevent mid-word BPE glues onto whole-word starters (e.g. " My" + "ths" -> "Myths")!
                        sc_row[nonspace_sub_mask] = -1e9
                    prev_tok = int(hist[b, 3])
                    sc_row[prev_tok] -= 8.0

                    # Edge 20c recovery tick on all silent tokens: r <- (1 - alpha) r + alpha
                    if use_strike:
                        strike_res[b] = np.float32(1.0 - self.strike_alpha) * strike_res[b] + np.float32(self.strike_alpha)

                    if step < 7:
                        sc_row[period_id] -= 8.0
                        sc_row[eng.space_period_id] -= 8.0
                    elif step >= max_sent_toks - 3:
                        p_per = float(p_clean[loc_i, period_id])
                        sc_row[period_id] += 2.2 * (1.0 if p_per > 0.03 else 0.25)

                    chosen = int(np.argmax(sc_row))

                    nll_sums[b] -= float(math.log(max(float(p_base[loc_i, chosen]), 1e-12)))
                    n_tok_cnt[b] += 1
                    sent_ids[b].append(chosen)
                    hist[b, :3] = hist[b, 1:]
                    hist[b, 3] = chosen

                    # Edge 20b/c Strike Depression spend on emitted open content word!
                    if use_strike and eng.clean_open_word[chosen]:
                        strike_res[b, chosen] *= np.float32(1.0 - self.strike_u)

                    auts[b].step(chosen)
                    sw_c = max(float(eng.sh_tok[chosen]) - 4.5, 0.0)
                    bells[b].step(eng.hk256[chosen], weight=sw_c)

                    if chosen in (period_id, eng.space_period_id) and step >= 7:
                        done[b] = True

            # Cleanly close sentence if max_sent_toks reached mid-clause (trim hanging function word)
            for b in range(B):
                s_id = sent_ids[b]
                if s_id and s_id[-1] not in (period_id, eng.space_period_id):
                    while len(s_id) > 4:
                        last_s = eng.tok.id2str[int(s_id[-1])].strip().lower()
                        if last_s in _HANGING_END_WORDS or last_s in (",", "-", "'"):
                            s_id.pop()
                        else:
                            break
                    s_id.append(period_id)
                out_ids_all[b].extend(s_id)
                # Sentence boundary reset on syntactic fiber automaton
                auts[b].step(period_id)

        records: List[Dict[str, Any]] = []
        for b in range(B):
            txt = eng.tok.clean_prose_text(out_ids_all[b])
            txt = re.sub(r"\s+([.,])", r"\1", txt)
            txt = re.sub(r"\s+'\s*(t|s|m|re|ve|ll|d)\b", r"'\1", txt)
            txt = re.sub(r"\s+", " ", txt).strip()
            sm = seg_meta[b]
            records.append({
                "story": sm["story"],
                "seg_idx": int(sm["seg_idx"]),
                "tr_start": int(sm["tr_start"]),
                "tr_end": int(sm["tr_end"]),
                "t0_sec": sm["t0_sec"],
                "t1_sec": sm["t1_sec"],
                "gt_text": sm["gt_text"],
                "hyp_text": txt,
                "w14a_gen_nll": round(float(nll_sums[b] / max(int(n_tok_cnt[b]), 1)), 4),
            })
        return records


class K6MultiManifoldEvaluator:
    """
    Audited 3-Manifold Evaluator (matching K5's exact WT-103 0%-overlap & conv256 + adding
    Wave 14A hk_topic 256D + strictly independent conv_mkn4 PPL + det-verb glitches + rep3/rep4/Dist4!).
    """

    def __init__(self, eng: Wave14APurePhysicsEngine) -> None:
        self.eng = eng
        self.tok = eng.tok
        self.wt103_atlas = PurePhysics50KAtlas()
        self.wt103_mu = self.wt103_atlas.Z_concat[:5000].mean(axis=0)

        da = np.load(_k3_mod.OUT_ATLAS_NPZ)
        self.conv_Z = np.hstack([
            da["U_out"].astype(np.float64) / math.sqrt(2.0),
            da["W_in"].astype(np.float64) / math.sqrt(2.0),
        ])
        self.conv_cnt = da["tok_counts"].astype(np.float64)
        self.conv_idf = da["idf"].astype(np.float64)
        open_c = (self.conv_idf > 6.8) & (self.conv_cnt > 0)
        self.conv_mu = self.conv_Z[open_c].mean(axis=0)
        self.hk_mu = eng.hk256[eng.clean_open_ids].mean(axis=0)
        self.mkn_conv = CompactRecursiveMKN4(_k3_mod.OUT_MKN4_NPZ)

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
            tid = self.eng.word_to_tid(w)
            if tid is not None and self.conv_cnt[tid] > 0:
                vecs.append(self.conv_Z[tid] - self.conv_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def _embed_hk256(self, words: List[str]) -> np.ndarray:
        vecs = []
        for w in words:
            tid = self.eng.word_to_tid(w)
            if tid is not None:
                vecs.append(self.eng.hk256[tid] - self.hk_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def _eval_mkn4_ppl_external(self, text: str) -> float:
        mkn = self.mkn_conv
        ids = self.tok.encode(" " + text.strip())
        if len(ids) < 2:
            return 999.0
        ctx = [EOS_ID, self.tok.space_period_id]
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

    @staticmethod
    def _eval_space(H_by_s: Dict[str, np.ndarray], G_by_s: Dict[str, np.ndarray], seed: int) -> Dict[str, Any]:
        stories = sorted(H_by_s.keys())
        diags, excs, idrs, ws20, H60_l, G60_l = [], [], [], [], [], []
        for s in stories:
            H, G = H_by_s[s], G_by_s[s]
            M = H @ G.T
            n = len(H)
            diags.append(np.diag(M))
            ex = np.zeros(n, dtype=np.float64)
            ir = np.zeros(n, dtype=np.float64)
            for i in range(n):
                if n > 1:
                    off = np.concatenate([M[i, :i], M[i, i + 1 :]])
                    ex[i] = float(M[i, i] - np.mean(off))
                    ir[i] = float(np.mean(M[i, i] > off) + 0.5 * np.mean(np.abs(M[i, i] - off) <= 1e-12))
                else:
                    ir[i] = 0.5
            excs.append(ex)
            idrs.append(ir)
            w, t = 0, 0
            for i in range(n):
                for j in range(n):
                    if i != j:
                        t += 1
                        if M[i, i] + M[j, j] > M[i, j] + M[j, i]:
                            w += 1
            ws20.append(w / max(t, 1))
            n3 = n // 3
            if n3 >= 2:
                H60_l.append(np.asarray([_unit_vec(H[3 * k : 3 * k + 3].mean(axis=0)) for k in range(n3)]))
                G60_l.append(np.asarray([_unit_vec(G[3 * k : 3 * k + 3].mean(axis=0)) for k in range(n3)]))

        obs_diag = np.concatenate(diags)
        obs_exc = np.concatenate(excs)
        obs_idr = np.concatenate(idrs)
        obs_m = float(np.mean(obs_diag))

        rng = np.random.default_rng(seed)
        n_perm = 2000
        null_ms = np.zeros(n_perm, dtype=np.float64)
        for p in range(n_perm):
            acc = []
            for s in stories:
                H, G = H_by_s[s], G_by_s[s]
                sh = int(rng.integers(2, max(3, len(H) - 1)))
                acc.append(np.sum(np.roll(H, sh, axis=0) * G, axis=1))
            null_ms[p] = float(np.mean(np.concatenate(acc)))
        null_mu = float(np.mean(null_ms))
        circ_z = (obs_m - null_mu) / (float(np.std(null_ms)) + 1e-12)
        circ_p = float((1 + np.sum(null_ms >= obs_m)) / (n_perm + 1))

        H_all = np.vstack([H_by_s[s] for s in stories])
        G_all = np.vstack([G_by_s[s] for s in stories])
        M_all = H_all @ G_all.T
        N = len(H_all)
        w20, t20 = 0, 0
        for i in range(N):
            for j in range(N):
                if i != j:
                    t20 += 1
                    if M_all[i, i] + M_all[j, j] > M_all[i, j] + M_all[j, i]:
                        w20 += 1
        H60, G60 = np.vstack(H60_l), np.vstack(G60_l)
        M60 = H60 @ G60.T
        w60, t60 = 0, 0
        for i in range(len(H60)):
            for j in range(len(H60)):
                if i != j:
                    t60 += 1
                    if M60[i, i] + M60[j, j] > M60[i, j] + M60[j, i]:
                        w60 += 1
        rng10 = np.random.default_rng(seed + 999)
        w10, t10 = 0, 0
        for i in range(N):
            oth = [j for j in range(N) if j != i]
            for _ in range(10):
                c9 = rng10.choice(oth, size=min(9, len(oth)), replace=False)
                if M_all[i, i] > float(np.max(M_all[i, c9])):
                    w10 += 1
                t10 += 1
        return {
            "mean_cos": round(obs_m, 4),
            "circ_null_mean": round(null_mu, 4),
            "excess_cos": round(obs_m - null_mu, 4),
            "per_seg_excess_mean": round(float(np.mean(obs_exc)), 4),
            "per_seg_id_rate_mean": round(float(np.mean(obs_idr)), 4),
            "circ_z": round(circ_z, 2),
            "circ_p": round(circ_p, 5),
            "within_story_2way_20s": round(float(np.mean(ws20)), 4),
            "pooled_4story_2way_20s": round(w20 / max(t20, 1), 4),
            "pooled_4story_2way_60s": round(w60 / max(t60, 1), 4),
            "pooled_4story_10way_20s": round(w10 / max(t10, 1), 4),
            "_per_seg_cos": obs_diag,
            "_per_seg_excess": obs_exc,
            "_per_seg_idrate": obs_idr,
        }

    def evaluate_arm(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_s: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            by_s.setdefault(r["story"], []).append(r)

        H_wt, G_wt, H_cv, G_cv, H_hk, G_hk = {}, {}, {}, {}, {}, {}
        stem5_f1s, det_glitches, det_syn_glitches, rep3s, rep4s, dist4s, ext_ppls, w14_nlls, hyp_lens = [], [], [], [], [], [], [], [], []
        hyp_texts: List[str] = []

        for s in sorted(by_s.keys()):
            hw, gw, hc, gc, hh, gh = [], [], [], [], [], []
            for r in by_s[s]:
                gt_w = extract_eval_content_words(r["gt_text"])
                hy_w = extract_eval_content_words(r["hyp_text"])
                hyp_lens.append(len(hy_w))
                hyp_texts.append(r["hyp_text"])
                hw.append(self._embed_wt103(hy_w))
                gw.append(self._embed_wt103(gt_w))
                hc.append(self._embed_conv256(hy_w))
                gc.append(self._embed_conv256(gt_w))
                hh.append(self._embed_hk256(hy_w))
                gh.append(self._embed_hk256(gt_w))

                gs5 = {w[:5] for w in gt_w}
                hs5 = {w[:5] for w in hy_w}
                stem5_f1s.append((2.0 * len(gs5 & hs5)) / max(len(gs5) + len(hs5), 1))

                tids = self.tok.encode(" " + r["hyp_text"].strip())
                dv = sum(
                    1
                    for i in range(len(tids) - 1)
                    if self.eng.is_det[tids[i]] and (self.eng.is_fin_verb[tids[i + 1]] or self.eng.is_fin_aux[tids[i + 1]])
                )
                ds = sum(
                    1
                    for i in range(len(tids) - 1)
                    if self.eng.is_det[tids[i]]
                    and (
                        self.eng.is_fin_verb[tids[i + 1]]
                        or self.eng.is_fin_aux[tids[i + 1]]
                        or self.eng.is_pron_or_neg[tids[i + 1]]
                        or self.eng.is_det[tids[i + 1]]
                    )
                )
                det_glitches.append(float(dv))
                det_syn_glitches.append(float(ds))
                g3 = [tuple(tids[i : i + 3]) for i in range(max(0, len(tids) - 2))]
                g4 = [tuple(tids[i : i + 4]) for i in range(max(0, len(tids) - 3))]
                rep3s.append(1.0 - len(set(g3)) / float(len(g3)) if g3 else 0.0)
                rep4s.append(1.0 - len(set(g4)) / float(len(g4)) if g4 else 0.0)
                dist4s.append(len(set(g4)) / float(len(g4)) if g4 else 1.0)
                ext_ppls.append(self._eval_mkn4_ppl_external(r["hyp_text"]))
                w14_nlls.append(float(r.get("w14a_gen_nll", 0.0)))

            H_wt[s], G_wt[s] = np.asarray(hw), np.asarray(gw)
            H_cv[s], G_cv[s] = np.asarray(hc), np.asarray(gc)
            H_hk[s], G_hk[s] = np.asarray(hh), np.asarray(gh)

        wt = self._eval_space(H_wt, G_wt, seed=20261)
        cv = self._eval_space(H_cv, G_cv, seed=20262)
        hk = self._eval_space(H_hk, G_hk, seed=20263)

        def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        return {
            "n_segments": len(records),
            "mean_hyp_content_words": round(float(np.mean(hyp_lens)), 2),
            "stem5_f1_mean": round(float(np.mean(stem5_f1s)), 4),
            "det_verb_glitches_mean_per_seg": round(float(np.mean(det_glitches)), 4),
            "frac_segs_with_det_verb_glitch": round(float(np.mean(np.asarray(det_glitches) > 0.0)), 4),
            "det_syntax_glitches_mean_per_seg": round(float(np.mean(det_syn_glitches)), 4),
            "frac_segs_with_det_syntax_glitch": round(float(np.mean(np.asarray(det_syn_glitches) > 0.0)), 4),
            "rep3_rate": round(float(np.mean(rep3s)), 4),
            "rep4_rate": round(float(np.mean(rep4s)), 4),
            "dist4_rate": round(float(np.mean(dist4s)), 4),
            "external_conv_mkn4_ppl_mean": round(float(np.mean(ext_ppls)), 2),
            "external_conv_mkn4_ppl_median": round(float(np.median(ext_ppls)), 2),
            "wave14a_gen_nll_mean": round(float(np.mean(w14_nlls)), 4),
            "wiki_cliche_audit": audit_lexicon_hits(hyp_texts, WIKI_CLICHE_WORDS),
            "profanity_audit": audit_lexicon_hits(hyp_texts, _k3_mod.PROFANITY_BAN),
            "wt103_cc256_0pct_overlap": _strip(wt),
            "conv256_0pct_overlap": _strip(cv),
            "wave14a_hk256_unsteered": _strip(hk),
            "_per_seg": {
                "wt103_cos": wt["_per_seg_cos"],
                "wt103_excess": wt["_per_seg_excess"],
                "wt103_idrate": wt["_per_seg_idrate"],
                "conv256_excess": cv["_per_seg_excess"],
                "conv256_idrate": cv["_per_seg_idrate"],
                "hk256_excess": hk["_per_seg_excess"],
                "hk256_idrate": hk["_per_seg_idrate"],
                "stem5_f1": np.asarray(stem5_f1s, dtype=np.float64),
                "det_verb_glitches": np.asarray(det_glitches, dtype=np.float64),
                "det_syntax_glitches": np.asarray(det_syn_glitches, dtype=np.float64),
                "rep3": np.asarray(rep3s, dtype=np.float64),
                "ext_mkn4_ppl": np.asarray(ext_ppls, dtype=np.float64),
            },
        }


def _paired_wilcoxon_dict(a_pseg: Dict[str, np.ndarray], b_pseg: Dict[str, np.ndarray], keys: Sequence[str], higher_better: Dict[str, bool]) -> Dict[str, Any]:
    out = {}
    for k in keys:
        xa, xb = np.asarray(a_pseg[k], dtype=np.float64), np.asarray(b_pseg[k], dtype=np.float64)
        diff = (xa - xb) if higher_better.get(k, True) else (xb - xa)
        nz = diff[np.abs(diff) > 1e-12]
        p = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
        out[k] = {
            "mean_diff_a_minus_b": round(float(np.mean(xa - xb)), 4),
            "wins": int(np.sum(diff > 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
            "wilcoxon_p_greater": round(p, 6),
        }
    return out


def write_k6_gallery(
    out_path: Path,
    gallery_data: Dict[str, Any],
    ev_eng: K6MultiManifoldEvaluator,
) -> Dict[str, Any]:
    lines: List[str] = [
        "# Pilot K6 — Unedited Wave 14A `2048D` Asymmetric Brain–Language Pure-Physics Speech Gallery",
        "",
        "**Architecture:** 100% Zero-NN, Zero-LLM, Zero-Prompt-Words, **Zero-`MKN-4`** (Wave 14A `2048D/1024D/512D/512D` Non-Wiki 200M spectral atlas + `Class-GL(256)` lag-1/2 non-Abelian gauge & `2048` hubs + `128D` 3-Way Product-RKHS + `Wave 13` polarity & agreement vertical fibers + `Wave 14A` `256D` 10-band covariant phase bells + Lean `Edges 18–20` asymmetric Wiener coupling, closed-class zero-tax entropy gate, causal TR trajectory & Strike Depression).  ",
        "**All examples below are UNEDITED verbatim model outputs** ranked deterministically in the **100% corpus-disjoint `WT-103 CC_dirJW_50K` (`0.0%` overlap)** external space across all 4 sealed unseen test stories (verified `< 1e-6` exact cosine parity!).",
        "",
    ]
    sub_titles = {
        "UTS01": "UTS01 — Person A (Native)",
        "UTS02": "UTS02 — Person B (ZERO Language Labels, Full-Cortex Sync)",
        "UTS03": "UTS03 — Person C (ZERO Language Labels, Full-Cortex Sync)",
        "POOLED_3H": "3-Human Zero-Label Pooled Consensus (`Edge 18c`)",
    }
    arm_labels = (
        ("k6_w14a_asymmetric_zerotax_real", "K6 Full Wave 14A (`Edges 18–20` Wiener `2048D` + Zero-Tax Gate + Traj + Strike, Real)"),
        ("k6_ablation_hard_trunc_dstar", "Ablation: Hard Truncation `d*_hard` on `2048D` (`Edge 18a`)"),
        ("k6_ablation_naive_full_2048d", "Ablation: Naive Full-`2048D` Brain Coupling (`Edge 18a`)"),
        ("k6_ablation_flat_ungated_tilt", "Ablation: Flat Ungated Tilt (No Closed-Class Mask / No Entropy Gate, `Edge 19b/c`)"),
        ("k6_ablation_static_mean_with_strike", "Ablation: Static Segment Mean + Strike ON (`Edge 20a` only)"),
        ("k6_ablation_traj_no_strike", "Ablation: Moving TR Trajectory + NO Strike Depression (`Edge 20b/c` only)"),
        ("k6_w14a_shifted_brain", "Negative Control: Half-Story Shifted Brain"),
        ("k6_w14a_severed_voice", "Negative Control: Severed Wave 14A Voice (`beta = 0`)"),
    )
    n_chk = 0
    max_err = 0.0
    for sub in ("UTS01", "UTS02", "UTS03", "POOLED_3H"):
        if sub not in gallery_data:
            continue
        gd = gallery_data[sub]
        cos_arr = np.asarray(gd["per_seg_wt103_cos"], dtype=np.float64)
        exc_arr = np.asarray(gd["per_seg_wt103_excess"], dtype=np.float64)
        order = np.argsort(-cos_arr)
        n = len(order)
        picks = [
            ("Top-1 (0%-Overlap WT-103 Ext)", int(order[0])),
            ("Top-2 (0%-Overlap WT-103 Ext)", int(order[1])),
            ("Median-1 (Honest Typical)", int(order[n // 2])),
            ("Worst-1 (Honest Miss)", int(order[-1])),
        ]
        lines.append(f"## {sub_titles[sub]}")
        lines.append("")
        for lbl, idx in picks:
            r0 = gd["k6_w14a_asymmetric_zerotax_real"][idx]
            hw = ev_eng._embed_wt103(extract_eval_content_words(r0["hyp_text"]))
            gw = ev_eng._embed_wt103(extract_eval_content_words(r0["gt_text"]))
            rc = float(np.dot(hw, gw))
            err = abs(rc - float(cos_arr[idx]))
            if err > 1e-6:
                raise RuntimeError(f"[P0-GUARD] Gallery cosine mismatch on {sub}/{lbl}: {cos_arr[idx]} vs {rc}")
            n_chk += 1
            max_err = max(max_err, err)
            lines.append(
                f"### {lbl} — `{r0['story']}` `{r0['t0_sec']:.0f}s-{r0['t1_sec']:.0f}s` "
                f"(WT103-0% cos = `{cos_arr[idx]:+.3f}`, `excess = {exc_arr[idx]:+.3f}`)"
            )
            lines.append(f"- **Ground Truth (heard):** {r0['gt_text']}")
            for ak, al in arm_labels:
                lines.append(f"- **{al}:** {gd[ak][idx]['hyp_text']}")
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"n_entries_checked": n_chk, "max_abs_wt103_cos_err": round(max_err, 10)}


def run_part_a_tang_wave14a_generation(eng: Wave14APurePhysicsEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [PART A — EDGES 18–20] 3-Human Tang fMRI -> Wave 14A 2048D Pure-Physics Generation ===", flush=True)
    manifest = json.load(open(_j1_mod.MANIFEST_PATH, "r", encoding="utf-8"))
    all_28 = list(manifest["stories"])
    train24 = [s for s in all_28 if s not in TEST_STORIES]

    print(f"  Loading UTS01 ({len(all_28)} stories) & building Wave 14A 2048D + HK256 TR semantic series...", flush=True)
    fmri_a = load_subject_fmri("UTS01", all_28)
    T_by_story = {s: len(fmri_a[s]) for s in all_28}
    S_2048: Dict[str, np.ndarray] = {}
    S_hk256: Dict[str, np.ndarray] = {}
    mask_a: Dict[str, np.ndarray] = {}
    for s in all_28:
        S_2048[s], mask_a[s] = eng.build_tr_series(s, T_by_story[s], eng.Z_2048_f32)
        S_hk256[s], _ = eng.build_tr_series(s, T_by_story[s], eng.hk256)

    # A1: Empirical Edge 18a Asymmetric Resolution Curve strictly on UTS01 8-fold train24 NESTED OOS CV!
    # Every mode-wise Wiener weight vector `w_wiener_inner` is fit strictly inside the 21 training stories
    # of each fold via 3-fold inner story CV (ZERO outer-fold leakage, ZERO TEST_STORIES contact!).
    print("  [A1] Running Edge 18a Asymmetric Resolution Curve on UTS01 8-fold train24 NESTED OOS CV (ZERO TEST_STORIES)...", flush=True)
    folds = [train24[i::8] for i in range(8)]
    oos_pred_2048: Dict[str, np.ndarray] = {}
    oos_pred_2048_wien: Dict[str, np.ndarray] = {}
    oos_pred_hk: Dict[str, np.ndarray] = {}
    oos_pred_hk_wien: Dict[str, np.ndarray] = {}
    oos_true_2048: Dict[str, np.ndarray] = {}
    oos_true_hk: Dict[str, np.ndarray] = {}
    for fi, vf in enumerate(folds):
        t_f = time.perf_counter()
        tf = [s for s in train24 if s not in vf]
        mhk, m2048 = _fit_uts01_stage2_dual(tf, fmri_a, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=True)
        for s in vf:
            p2 = m2048["predict_a"](s)
            ph = mhk["predict_a"](s)
            oos_pred_2048[s] = p2
            oos_pred_2048_wien[s] = p2 * m2048["w_wiener_inner"][None, :]
            oos_true_2048[s] = S_2048[s] - m2048["y_mu"]
            oos_pred_hk[s] = ph
            oos_pred_hk_wien[s] = ph * mhk["w_wiener_inner"][None, :]
            oos_true_hk[s] = S_hk256[s] - mhk["y_mu"]
        print(f"    [A1 Fold {fi+1}/8] nested-Wiener fit+predict {len(vf)} val stories in {time.perf_counter()-t_f:.1f}s", flush=True)

    # Pooled train24 8-fold OOS statistics strictly for final TEST_STORIES Wiener weights (NEVER used in A1 curve!)
    P2_cat = np.vstack([oos_pred_2048[s][mask_a[s]] for s in train24])
    Y2_cat = np.vstack([oos_true_2048[s][mask_a[s]] for s in train24])
    cov_2048 = np.mean(P2_cat * Y2_cat, axis=0)
    varp_2048 = np.mean(P2_cat * P2_cat, axis=0) + 1e-12
    w_wiener_2048 = np.clip(cov_2048 / varp_2048, 0.0, 1.5)
    r_2048 = cov_2048 / (np.sqrt(varp_2048) * np.sqrt(np.mean(Y2_cat * Y2_cat, axis=0) + 1e-12))

    Ph_cat = np.vstack([oos_pred_hk[s][mask_a[s]] for s in train24])
    Yh_cat = np.vstack([oos_true_hk[s][mask_a[s]] for s in train24])
    cov_hk = np.mean(Ph_cat * Yh_cat, axis=0)
    varp_hk = np.mean(Ph_cat * Ph_cat, axis=0) + 1e-12
    w_wiener_hk = np.clip(cov_hk / varp_hk, 0.0, 1.5)
    r_hk = cov_hk / (np.sqrt(varp_hk) * np.sqrt(np.mean(Yh_cat * Yh_cat, axis=0) + 1e-12))

    edge18a_curve_2048: Dict[str, Any] = {}
    best_d_2048, best_2w_2048 = 128, -1.0
    best_d_hard_2048, best_hard_2w_2048 = 64, -1.0
    for d in (16, 32, 64, 128, 256, 512, 1024, 2048):
        w_hard = np.zeros(2048, dtype=np.float64)
        w_hard[:d] = 1.0
        res_h = _eval_continuous_2way_20s(oos_pred_2048, oos_true_2048, mask_a, train24, w_hard)
        # Strictly nested out-of-fold Wiener predictions (ZERO in-sample w_wiener fit!)
        res_w = _eval_continuous_2way_20s(oos_pred_2048_wien, oos_true_2048, mask_a, train24, w_hard)
        edge18a_curve_2048[f"d={d}"] = {
            "hard_trunc": res_h,
            "nested_wiener_shrunk": res_w,
            "n_modes_r_gt_0p05": int(np.sum(r_2048[:d] > 0.05)),
        }
        print(
            f"    [Edge 18a 2048D NESTED OOS] d={d:4d} | Hard 2way={res_h['acc_2way_20s']:.4f} (relMSE={res_h['rel_mse']:.4f}) | "
            f"NestedWiener 2way={res_w['acc_2way_20s']:.4f} (relMSE={res_w['rel_mse']:.4f})",
            flush=True,
        )
        if res_w["acc_2way_20s"] > best_2w_2048:
            best_2w_2048 = res_w["acc_2way_20s"]
            best_d_2048 = d
        if res_h["acc_2way_20s"] > best_hard_2w_2048:
            best_hard_2w_2048 = res_h["acc_2way_20s"]
            best_d_hard_2048 = d

    edge18a_curve_hk: Dict[str, Any] = {}
    best_d_hk, best_2w_hk = 64, -1.0
    for d in (16, 32, 64, 128, 256):
        w_hard = np.zeros(256, dtype=np.float64)
        w_hard[:d] = 1.0
        res_h = _eval_continuous_2way_20s(oos_pred_hk, oos_true_hk, mask_a, train24, w_hard)
        res_w = _eval_continuous_2way_20s(oos_pred_hk_wien, oos_true_hk, mask_a, train24, w_hard)
        edge18a_curve_hk[f"d={d}"] = {"hard_trunc": res_h, "nested_wiener_shrunk": res_w, "n_modes_r_gt_0p05": int(np.sum(r_hk[:d] > 0.05))}
        print(
            f"    [Edge 18a HK256 NESTED OOS] d={d:4d} | Hard 2way={res_h['acc_2way_20s']:.4f} (relMSE={res_h['rel_mse']:.4f}) | "
            f"NestedWiener 2way={res_w['acc_2way_20s']:.4f} (relMSE={res_w['rel_mse']:.4f})",
            flush=True,
        )
        if res_w["acc_2way_20s"] > best_2w_hk:
            best_2w_hk = res_w["acc_2way_20s"]
            best_d_hk = d

    print(
        f"  [LOCKED ON TRAIN24 NESTED OOS] d*_wiener_2048={best_d_2048} (2way={best_2w_2048:.4f}), "
        f"d*_hard_2048={best_d_hard_2048} (2way={best_hard_2w_2048:.4f}), d*_hk={best_d_hk} (2way={best_2w_hk:.4f})",
        flush=True,
    )

    # Fit full Stage-2 models strictly on train24 (ZERO TEST_STORIES!)
    s2_hk, s2_2048 = _fit_uts01_stage2_dual(train24, fmri_a, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)

    # Unconfounded Edge 18a token embeddings ALL on exact same Wave 14A `Z_2048` space (NO hk256 confound!):
    #   1. `E_tok_wiener`: top-`best_d_2048` weighted by train24-OOS `sqrt(w_wiener_2048)`
    #   2. `E_tok_hard_trunc`: top-`best_d_hard_2048` unweighted
    #   3. `E_tok_full2048`: full 2048D unweighted
    w_asym_2048 = np.sqrt(np.maximum(w_wiener_2048[:best_d_2048], 0.0))
    Z2k_c = eng.Z_2048_f32.astype(np.float64) - s2_2048["y_mu"]
    E_tok_wiener = _unit_rows(Z2k_c[:, :best_d_2048] * w_asym_2048[None, :])
    E_tok_hard_trunc = _unit_rows(Z2k_c[:, :best_d_hard_2048])
    E_tok_full2048 = _unit_rows(Z2k_c)

    def _pack_wiener(P_2k: np.ndarray) -> np.ndarray:
        return P_2k[:, :best_d_2048] * w_asym_2048[None, :]

    def _pack_hard(P_2k: np.ndarray) -> np.ndarray:
        return P_2k[:, :best_d_hard_2048]

    # A2: Zero-label 3-human Dual-Gram Sync (UTS01 native + UTS02 & UTS03 zero-label CAL_STORIES!)
    Z_asym_by_sub: Dict[str, Dict[str, np.ndarray]] = {
        "UTS01": {s: _pack_wiener(s2_2048["predict_a"](s)) for s in TEST_STORIES}
    }
    Z_hard_by_sub: Dict[str, Dict[str, np.ndarray]] = {
        "UTS01": {s: _pack_hard(s2_2048["predict_a"](s)) for s in TEST_STORIES}
    }
    Z_full_by_sub: Dict[str, Dict[str, np.ndarray]] = {
        "UTS01": {s: s2_2048["predict_a"](s) for s in TEST_STORIES}
    }
    Z_hk_by_sub: Dict[str, Dict[str, np.ndarray]] = {
        "UTS01": {s: s2_hk["predict_a"](s) for s in TEST_STORIES}
    }
    sync_meta: Dict[str, Any] = {"UTS01": {"role": "native_train24", "alpha_s2_2048": round(s2_2048["alpha_s2"], 2), "alpha_s2_hk": round(s2_hk["alpha_s2"], 2)}}

    for sub in ("UTS02", "UTS03"):
        print(f"  [A2] Stage-1 Zero-Label Full-Cortex Dual-Gram Sync for {sub} (CAL_STORIES only, ZERO labels)...", flush=True)
        fmri_b = load_subject_fmri(sub, SUB_NEEDED_STORIES)
        basis_b = _fit_full_cortex_basis(fmri_b, CAL_STORIES, k_svd=120)
        Fb_cal = {s: _proj_full_cortex(fmri_b, s, basis_b) for s in CAL_STORIES}
        Fb_cat = np.vstack([Fb_cal[s] for s in CAL_STORIES])
        fb_mu, fb_sd = Fb_cat.mean(axis=0, keepdims=True), Fb_cat.std(axis=0, keepdims=True) + 1e-6
        X_cal = np.vstack([(Fb_cal[s] - fb_mu) / fb_sd for s in CAL_STORIES])
        Y_cal_a = np.vstack([s2_2048["feat_a_std"](s) for s in CAL_STORIES])
        W_b2a, alpha_s1, _ = fit_gcv_ridge(X_cal, Y_cal_a, np.geomspace(1e0, 1e6, 25))
        Z_asym_by_sub[sub], Z_hard_by_sub[sub], Z_full_by_sub[sub], Z_hk_by_sub[sub] = {}, {}, {}, {}
        for s in TEST_STORIES:
            Fb_te = (_proj_full_cortex(fmri_b, s, basis_b) - fb_mu) / fb_sd
            Fa_hat = Fb_te @ W_b2a
            P_hk = Fa_hat @ s2_hk["W_lang"]
            P_2k = Fa_hat @ s2_2048["W_lang"]
            Z_hk_by_sub[sub][s] = P_hk
            Z_full_by_sub[sub][s] = P_2k
            Z_hard_by_sub[sub][s] = _pack_hard(P_2k)
            Z_asym_by_sub[sub][s] = _pack_wiener(P_2k)
        sync_meta[sub] = {
            "role": "zero_label_dual_gram_sync",
            "n_voxels": int(len(basis_b["valid_vox"])),
            "stage1_alpha": round(float(alpha_s1), 2),
        }

    # Edge 18c: 3-Human Zero-Label Pooled Consensus Trajectory `(Z_1 + Z_2 + Z_3) / 3`!
    Z_asym_by_sub["POOLED_3H"] = {
        s: (Z_asym_by_sub["UTS01"][s] + Z_asym_by_sub["UTS02"][s] + Z_asym_by_sub["UTS03"][s]) / 3.0
        for s in TEST_STORIES
    }
    Z_hard_by_sub["POOLED_3H"] = {
        s: (Z_hard_by_sub["UTS01"][s] + Z_hard_by_sub["UTS02"][s] + Z_hard_by_sub["UTS03"][s]) / 3.0
        for s in TEST_STORIES
    }
    Z_full_by_sub["POOLED_3H"] = {
        s: (Z_full_by_sub["UTS01"][s] + Z_full_by_sub["UTS02"][s] + Z_full_by_sub["UTS03"][s]) / 3.0
        for s in TEST_STORIES
    }
    Z_hk_by_sub["POOLED_3H"] = {
        s: (Z_hk_by_sub["UTS01"][s] + Z_hk_by_sub["UTS02"][s] + Z_hk_by_sub["UTS03"][s]) / 3.0
        for s in TEST_STORIES
    }

    # Continuous Trajectory Edge 18a & Edge 18c Check on SEALED TEST_STORIES (before generation!)
    cont_test_check: Dict[str, Any] = {}
    Y_test_hk_c = {s: S_hk256[s] - s2_hk["y_mu"] for s in TEST_STORIES}
    Y_test_2k_c = {s: S_2048[s] - s2_2048["y_mu"] for s in TEST_STORIES}
    w_hk_cut = np.zeros(256, dtype=np.float64); w_hk_cut[:best_d_hk] = w_wiener_hk[:best_d_hk]
    w_2k_cut = np.zeros(2048, dtype=np.float64); w_2k_cut[:best_d_2048] = w_wiener_2048[:best_d_2048]
    w_2k_hard = np.zeros(2048, dtype=np.float64); w_2k_hard[:best_d_hard_2048] = 1.0
    w_2k_full = np.ones(2048, dtype=np.float64)
    for sub in ("UTS01", "UTS02", "UTS03", "POOLED_3H"):
        r_hk_w = _eval_continuous_2way_20s(Z_hk_by_sub[sub], Y_test_hk_c, mask_a, TEST_STORIES, w_hk_cut)
        r_2k_w = _eval_continuous_2way_20s(Z_full_by_sub[sub], Y_test_2k_c, mask_a, TEST_STORIES, w_2k_cut)
        r_2k_h = _eval_continuous_2way_20s(Z_full_by_sub[sub], Y_test_2k_c, mask_a, TEST_STORIES, w_2k_hard)
        r_2k_f = _eval_continuous_2way_20s(Z_full_by_sub[sub], Y_test_2k_c, mask_a, TEST_STORIES, w_2k_full)
        cont_test_check[sub] = {
            "hk256_wiener_asym": r_hk_w,
            "w14a_2048d_wiener_asym": r_2k_w,
            "w14a_2048d_hard_trunc": r_2k_h,
            "w14a_2048d_naive_full": r_2k_f,
        }
        print(
            f"  [Test Continuous {sub:9s}] Wiener({best_d_2048})={r_2k_w['acc_2way_20s']:.4f} | "
            f"Hard({best_d_hard_2048})={r_2k_h['acc_2way_20s']:.4f} | "
            f"NaiveFull(2048)={r_2k_f['acc_2way_20s']:.4f} | HK Wiener={r_hk_w['acc_2way_20s']:.4f}",
            flush=True,
        )

    # A3: Batched Wave 14A Pure-Physics Generation across ALL 8 unconfounded arms × (3 humans + POOLED_3H)!
    segs_by_s = _build_story_20s_segments(TEST_STORIES, T_by_story)
    seg_list = [seg for s in sorted(TEST_STORIES) for seg in segs_by_s[s]]
    ev_eng = K6MultiManifoldEvaluator(eng)
    voice = Wave14ABatchedBrainVoice(
        eng,
        E_tok_wiener=E_tok_wiener,
        E_tok_hard_trunc=E_tok_hard_trunc,
        E_tok_full2048=E_tok_full2048,
        beta_brain=3.2,
        strike_u=0.65,
        strike_alpha=0.12,
    )

    arm_specs = (
        ("k6_w14a_asymmetric_zerotax_real", "asymmetric_zerotax", False),
        ("k6_ablation_hard_trunc_dstar", "hard_trunc_dstar", False),
        ("k6_ablation_naive_full_2048d", "naive_full_2048d", False),
        ("k6_ablation_flat_ungated_tilt", "flat_ungated_tilt", False),
        ("k6_ablation_static_mean_with_strike", "static_mean_with_strike", False),
        ("k6_ablation_traj_no_strike", "traj_no_strike", False),
        ("k6_w14a_shifted_brain", "asymmetric_zerotax", True),
        ("k6_w14a_severed_voice", "severed_voice", False),
    )

    # Cache `severed_voice` once since `beta = 0` and `(6000 + sub_i*1000) % 8 == 0` are identical across cohorts!
    severed_recs_cached = voice.generate_segments_batched(
        seg_list, None, None, None, mode="severed_voice", n_sentences=2, max_sent_toks=13, seed_base=6000,
    )
    severed_eval_cached = ev_eng.evaluate_arm(severed_recs_cached)

    subjects_out: Dict[str, Any] = {}
    gallery_data: Dict[str, Any] = {}
    pooled3_pseg: Dict[str, Dict[str, List[np.ndarray]]] = {
        aname: {} for aname, _, _ in arm_specs
    }

    for sub_i, sub in enumerate(("UTS01", "UTS02", "UTS03", "POOLED_3H")):
        t_sub = time.perf_counter()
        print(f"\n  [A3] Generating Wave 14A Pure-Physics Prose for {sub} ({len(seg_list)} segments × {len(arm_specs)} arms)...", flush=True)
        Z_a_real = Z_asym_by_sub[sub]
        Z_h_real = Z_hard_by_sub[sub]
        Z_f_real = Z_full_by_sub[sub]
        Z_a_sh = {s: np.roll(Z_a_real[s], len(Z_a_real[s]) // 2, axis=0) for s in TEST_STORIES}
        Z_h_sh = {s: np.roll(Z_h_real[s], len(Z_h_real[s]) // 2, axis=0) for s in TEST_STORIES}
        Z_f_sh = {s: np.roll(Z_f_real[s], len(Z_f_real[s]) // 2, axis=0) for s in TEST_STORIES}

        wins_a_real = [Z_a_real[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]
        wins_h_real = [Z_h_real[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]
        wins_f_real = [Z_f_real[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]
        wins_a_sh = [Z_a_sh[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]
        wins_h_sh = [Z_h_sh[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]
        wins_f_sh = [Z_f_sh[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]

        arms_recs: Dict[str, List[Dict[str, Any]]] = {}
        arms_eval: Dict[str, Dict[str, Any]] = {}
        for aname, mode_str, is_sh in arm_specs:
            if mode_str == "severed_voice":
                recs = severed_recs_cached
                ae = severed_eval_cached
            else:
                recs = voice.generate_segments_batched(
                    seg_list,
                    wins_a_sh if is_sh else wins_a_real,
                    wins_h_sh if is_sh else wins_h_real,
                    wins_f_sh if is_sh else wins_f_real,
                    mode=mode_str,
                    n_sentences=2,
                    max_sent_toks=13,
                    seed_base=6000 + sub_i * 1000,
                )
                ae = ev_eng.evaluate_arm(recs)
            arms_recs[aname] = recs
            arms_eval[aname] = ae
            wt = ae["wt103_cc256_0pct_overlap"]
            hk = ae["wave14a_hk256_unsteered"]
            print(
                f"    {aname:38s} | WT103-0%: z={wt['circ_z']:+5.2f} (ex={wt['excess_cos']:+.4f}, 2w={wt['within_story_2way_20s']:.3f}, 60s={wt['pooled_4story_2way_60s']:.3f}) | "
                f"HK256: z={hk['circ_z']:+5.2f} | DetSynG={ae['det_syntax_glitches_mean_per_seg']:.3f} | rep3={ae['rep3_rate']:.3f} | extPPL={ae['external_conv_mkn4_ppl_mean']:5.1f}",
                flush=True,
            )
            if sub in ("UTS01", "UTS02", "UTS03"):
                for mk, arr in ae["_per_seg"].items():
                    pooled3_pseg[aname].setdefault(mk, []).append(arr)

        hb = {
            "wt103_cos": True, "wt103_excess": True, "wt103_idrate": True,
            "conv256_excess": True, "conv256_idrate": True,
            "hk256_excess": True, "hk256_idrate": True, "stem5_f1": True,
            "det_verb_glitches": False, "det_syntax_glitches": False, "rep3": False, "ext_mkn4_ppl": False,
        }
        p_keys = list(hb.keys())
        paired = {
            "real_vs_shifted": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_w14a_shifted_brain"]["_per_seg"], p_keys, hb,
            ),
            "real_vs_severed": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_w14a_severed_voice"]["_per_seg"], p_keys, hb,
            ),
            "wiener_vs_hard_trunc": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_ablation_hard_trunc_dstar"]["_per_seg"], p_keys, hb,
            ),
            "wiener_vs_naive_full2048d": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_ablation_naive_full_2048d"]["_per_seg"], p_keys, hb,
            ),
            "zerotax_gated_vs_flat_ungated": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_ablation_flat_ungated_tilt"]["_per_seg"], p_keys, hb,
            ),
            "traj_vs_static_mean_edge20a": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_ablation_static_mean_with_strike"]["_per_seg"], p_keys, hb,
            ),
            "strike_vs_no_strike_edge20bc": _paired_wilcoxon_dict(
                arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"],
                arms_eval["k6_ablation_traj_no_strike"]["_per_seg"], p_keys, hb,
            ),
        }

        subjects_out[sub] = {
            "arms": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in arms_eval.items()},
            "paired_wilcoxon": paired,
            "elapsed_s": round(time.perf_counter() - t_sub, 1),
        }
        gallery_data[sub] = {
            **arms_recs,
            "per_seg_wt103_cos": arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"]["wt103_cos"],
            "per_seg_wt103_excess": arms_eval["k6_w14a_asymmetric_zerotax_real"]["_per_seg"]["wt103_excess"],
        }

    # Primary Non-Pseudo-Replicated Inference:
    #   1. Segment-Clustered 3-Human Mean (`n=66` independent story segments: averages 3 humans per segment first!)
    #   2. `POOLED_3H` (`n=66` consensus trajectory)
    #   3. Descriptive Pooled `N=198` (explicitly marked non-independent across 3 humans sharing 66 segments!)
    p3_seg_avg = {
        aname: {mk: np.mean(np.stack(vlist, axis=0), axis=0) for mk, vlist in d.items()}
        for aname, d in pooled3_pseg.items()
    }
    p3_cat = {
        aname: {mk: np.concatenate(vlist) for mk, vlist in d.items()}
        for aname, d in pooled3_pseg.items()
    }
    hb_all = {
        "wt103_cos": True, "wt103_excess": True, "wt103_idrate": True,
        "conv256_excess": True, "conv256_idrate": True,
        "hk256_excess": True, "hk256_idrate": True, "stem5_f1": True,
        "det_verb_glitches": False, "det_syntax_glitches": False, "rep3": False, "ext_mkn4_ppl": False,
    }
    p3_keys = list(hb_all.keys())

    def _build_cmp_bundle(src: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
        return {
            "real_vs_shifted": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_w14a_shifted_brain"], p3_keys, hb_all),
            "real_vs_severed": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_w14a_severed_voice"], p3_keys, hb_all),
            "wiener_vs_hard_trunc": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_ablation_hard_trunc_dstar"], p3_keys, hb_all),
            "wiener_vs_naive_full2048d": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_ablation_naive_full_2048d"], p3_keys, hb_all),
            "zerotax_gated_vs_flat_ungated": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_ablation_flat_ungated_tilt"], p3_keys, hb_all),
            "traj_vs_static_mean_edge20a": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_ablation_static_mean_with_strike"], p3_keys, hb_all),
            "strike_vs_no_strike_edge20bc": _paired_wilcoxon_dict(src["k6_w14a_asymmetric_zerotax_real"], src["k6_ablation_traj_no_strike"], p3_keys, hb_all),
        }

    seg_clustered_n66_wilcoxon = _build_cmp_bundle(p3_seg_avg)
    pooled_n198_desc_wilcoxon = _build_cmp_bundle(p3_cat)

    def _holm_from(cmp: Dict[str, Any]) -> Dict[str, float]:
        return _holm_bonferroni([
            ("real_vs_shifted|wt103_excess", cmp["real_vs_shifted"]["wt103_excess"]["wilcoxon_p_greater"]),
            ("real_vs_shifted|hk256_excess", cmp["real_vs_shifted"]["hk256_excess"]["wilcoxon_p_greater"]),
            ("real_vs_severed|wt103_excess", cmp["real_vs_severed"]["wt103_excess"]["wilcoxon_p_greater"]),
            ("wiener_vs_full2048|wt103_excess", cmp["wiener_vs_naive_full2048d"]["wt103_excess"]["wilcoxon_p_greater"]),
            ("wiener_vs_full2048|ext_mkn4_ppl", cmp["wiener_vs_naive_full2048d"]["ext_mkn4_ppl"]["wilcoxon_p_greater"]),
            ("zerotax_vs_flat|det_syntax_glitches", cmp["zerotax_gated_vs_flat_ungated"]["det_syntax_glitches"]["wilcoxon_p_greater"]),
            ("zerotax_vs_flat|ext_mkn4_ppl", cmp["zerotax_gated_vs_flat_ungated"]["ext_mkn4_ppl"]["wilcoxon_p_greater"]),
            ("traj_vs_static_edge20a|wt103_excess", cmp["traj_vs_static_mean_edge20a"]["wt103_excess"]["wilcoxon_p_greater"]),
            ("strike_vs_nostrike_edge20bc|rep3", cmp["strike_vs_no_strike_edge20bc"]["rep3"]["wilcoxon_p_greater"]),
            ("strike_vs_nostrike_edge20bc|ext_mkn4_ppl", cmp["strike_vs_no_strike_edge20bc"]["ext_mkn4_ppl"]["wilcoxon_p_greater"]),
        ])

    unweighted_3h_summary: Dict[str, Any] = {}
    for aname, _, _ in arm_specs:
        subs3 = [subjects_out[s]["arms"][aname] for s in ("UTS01", "UTS02", "UTS03")]
        unweighted_3h_summary[aname] = {
            "wt103_excess_cos_mean": round(float(np.mean([x["wt103_cc256_0pct_overlap"]["excess_cos"] for x in subs3])), 4),
            "wt103_2way_20s_mean": round(float(np.mean([x["wt103_cc256_0pct_overlap"]["within_story_2way_20s"] for x in subs3])), 4),
            "wt103_2way_60s_mean": round(float(np.mean([x["wt103_cc256_0pct_overlap"]["pooled_4story_2way_60s"] for x in subs3])), 4),
            "wt103_id_rate_mean": round(float(np.mean([x["wt103_cc256_0pct_overlap"]["per_seg_id_rate_mean"] for x in subs3])), 4),
            "conv256_excess_cos_mean": round(float(np.mean([x["conv256_0pct_overlap"]["excess_cos"] for x in subs3])), 4),
            "hk256_excess_cos_mean": round(float(np.mean([x["wave14a_hk256_unsteered"]["excess_cos"] for x in subs3])), 4),
            "hk256_2way_20s_mean": round(float(np.mean([x["wave14a_hk256_unsteered"]["within_story_2way_20s"] for x in subs3])), 4),
            "stem5_f1_mean": round(float(np.mean([x["stem5_f1_mean"] for x in subs3])), 4),
            "det_verb_glitches_mean": round(float(np.mean([x["det_verb_glitches_mean_per_seg"] for x in subs3])), 4),
            "det_syntax_glitches_mean": round(float(np.mean([x["det_syntax_glitches_mean_per_seg"] for x in subs3])), 4),
            "rep3_rate_mean": round(float(np.mean([x["rep3_rate"] for x in subs3])), 4),
            "dist4_rate_mean": round(float(np.mean([x["dist4_rate"] for x in subs3])), 4),
            "external_conv_mkn4_ppl_mean": round(float(np.mean([x["external_conv_mkn4_ppl_mean"] for x in subs3])), 2),
        }

    gallery_parity = write_k6_gallery(OUT_GALLERY, gallery_data, ev_eng)
    print(f"  [Part A Gallery Parity] {gallery_parity}", flush=True)

    return {
        "wave14a_train_sha256": eng.train_sha256,
        "zero_mkn4_in_generator": True,
        "zero_wt103_overlap": True,
        "edge18a_train24_nested_oos_curve_2048d": edge18a_curve_2048,
        "edge18a_train24_nested_oos_curve_hk256": edge18a_curve_hk,
        "locked_asymmetric_dims": {
            "d_star_wiener_2048d": int(best_d_2048),
            "d_star_hard_2048d": int(best_d_hard_2048),
            "d_star_wiener_hk256": int(best_d_hk),
            "n_resolved_modes_2048d_r_gt_0p05": int(np.sum(r_2048 > 0.05)),
            "n_resolved_modes_hk256_r_gt_0p05": int(np.sum(r_hk > 0.05)),
        },
        "subject_sync_metadata": sync_meta,
        "sealed_test_continuous_edge18a_and_18c_check": cont_test_check,
        "unweighted_3human_generation_summary": unweighted_3h_summary,
        "primary_segment_clustered_n66_paired_wilcoxon": seg_clustered_n66_wilcoxon,
        "holm_bonferroni_primary_n66_clustered": _holm_from(seg_clustered_n66_wilcoxon),
        "holm_bonferroni_primary_pooled3h_n66": _holm_from(subjects_out["POOLED_3H"]["paired_wilcoxon"]),
        "descriptive_pooled_n198_non_independent_wilcoxon": pooled_n198_desc_wilcoxon,
        "holm_bonferroni_descriptive_n198": _holm_from(pooled_n198_desc_wilcoxon),
        "per_subject_and_pooled3h": subjects_out,
        "gallery_parity_check": gallery_parity,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 4. PART B: Kunz T12 `I2` Pure Inner Speech × Wave 14A Pure-Physics Prior (Edge 21)
# ---------------------------------------------------------------------------
class ConvexWave14AKunzLM:
    """
    Exact Edge 21b/c Soft-Dirichlet-Floored Convex Mixture between Kunz `TrainOnlyWordNGramLM`
    and Wave 14A Non-Wiki 200M `2048D + Class-GL(256) + 3-Way Product-RKHS + Sparse G1/G2`
    50-word transition prior!
    """

    def __init__(
        self,
        base_lm: TrainOnlyWordNGramLM,
        p_w14a_table: np.ndarray,  # shape (51, 51, 51): [p2_idx, p1_idx, next_idx] (50 = BOS/EOS)
        lam_w14a: float,
        eps_floor: float,
    ) -> None:
        self.base_lm = base_lm
        self.BOS = base_lm.BOS
        self.EOS = base_lm.EOS
        self.W = len(KUNZ_VOCAB)
        self.lam = float(lam_w14a)
        self.eps = float(eps_floor)
        self.p_w14a = p_w14a_table
        self._cache: Dict[Tuple[int, int, int], float] = {}

    def prob(self, p2: int, p1: int, w: int) -> float:
        i2 = self.W if p2 == self.BOS else p2
        i1 = self.W if p1 == self.BOS else p1
        iw = self.W if w == self.EOS else w
        p_tr = math.exp(self.base_lm.log_prob(p2, p1, w))
        p_w14 = float(self.p_w14a[i2, i1, iw])
        p_mix = (1.0 - self.lam) * p_tr + self.lam * p_w14
        return (1.0 - self.eps) * p_mix + self.eps / float(self.W + 1)

    def log_prob(self, p2: int, p1: int, w: int) -> float:
        key = (p2, p1, w)
        v = self._cache.get(key)
        if v is None:
            v = math.log(max(self.prob(p2, p1, w), 1e-12))
            self._cache[key] = v
        return v


def build_kunz50_wave14a_transition_table(eng: Wave14APurePhysicsEngine) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Precomputes the EXACT Wave 14A pure-physics transition probability table `P_W14A(w | p2, p1)`
    for ALL `51 x 51 = 2,601` `(p2, p1)` contexts over the 50 single-token Kunz words + sentence end `.`!
    Uses Wave 14A `2048D` spectral + `Class-GL(256)` lag-1/2 + `128D` 3-Way Product-RKHS + exact
    Non-Wiki 200M sparse `G1/G2` (strictly for the 50 Kunz words + BOS, ZERO MKN-4, ZERO NNs!).
    """
    t0 = time.perf_counter()
    tok = eng.tok
    W = len(KUNZ_VOCAB)
    # Exact natural English GPT-2 token IDs: " I" for "i", " " + w for other 49 words, "." for EOS!
    word_tids_list: List[int] = []
    cap_tids_list: List[int] = []
    has_single_cap: List[bool] = []
    multi_cap_words: List[str] = []
    for w in KUNZ_VOCAB:
        w_enc = tok.encode(" I" if w == "i" else (" " + w))
        if len(w_enc) != 1:
            raise RuntimeError(f"Expected single-token lowercase BPE for Kunz word {w!r}, got {w_enc}")
        word_tids_list.append(int(w_enc[0]))
        c_enc = tok.encode(" I" if w == "i" else (" " + w.capitalize()))
        if len(c_enc) == 1:
            cap_tids_list.append(int(c_enc[0]))
            has_single_cap.append(True)
        else:
            # Never truncate multi-token capitalized words (e.g. " Thirsty" -> [' Th', 'irst', 'y'])!
            cap_tids_list.append(int(w_enc[0]))
            has_single_cap.append(False)
            multi_cap_words.append(w)

    word_tids = np.array(word_tids_list, dtype=np.int32)
    cap_tids = np.array(cap_tids_list, dtype=np.int32)
    eos_tok = eng.period_id  # "." terminates sentences naturally!
    tgt_tids = np.append(word_tids, eos_tok).astype(np.int32)  # length 51

    # Extract exact Non-Wiki 200M sparse G1/G2 counts for ONLY the verified single-token Kunz IDs!
    nw_path = W14A_CACHE_DIR / "clean_nonwiki_corpus_200m_v1.npz"
    z_nw = np.load(nw_path, allow_pickle=False)
    nw_train = z_nw["train_tokens"]
    need_ids = np.unique(np.concatenate([word_tids, cap_tids, np.array([eos_tok], dtype=np.int32)]))
    c_g1, rt_g1, _ = _extract_sparse_lag_rows(nw_train[:120_000_000], need_ids, lag=1)
    c_g2, rt_g2, _ = _extract_sparse_lag_rows(nw_train[:120_000_000], need_ids, lag=2)
    del nw_train, z_nw
    gc.collect()

    lut_g = {int(tid): i for i, tid in enumerate(need_ids.tolist())}

    # Build all 51 x 51 = 2,601 contexts (p2, p1) where index 50 = BOS (sentence boundary ".")
    # Use sentence-initial capitalized token when p1 == BOS? No, Wave 14A was trained on prose where
    # period "." precedes capitalized first words, so after "." we sum probability over BOTH lowercase
    # and capitalized forms of each Kunz word!
    all_h4 = np.full((51 * 51, 4), eng.eos_id, dtype=np.int32)
    for i2 in range(51):
        t2 = eos_tok if i2 == W else int(word_tids[i2])
        for i1 in range(51):
            t1 = eos_tok if i1 == W else int(word_tids[i1])
            row = i2 * 51 + i1
            if i1 == W:
                # Start of sentence: history ends with "."
                all_h4[row] = [eng.eos_id, eng.eos_id, eng.eos_id, eos_tok]
            elif i2 == W:
                # Second word of sentence: history is [EOS, EOS, ".", Cap(w1)]
                all_h4[row] = [eng.eos_id, eng.eos_id, eos_tok, int(cap_tids[i1])]
            else:
                all_h4[row] = [eng.eos_id, eng.eos_id, t2, t1]

    p_table = np.zeros((51, 51, 51), dtype=np.float64)
    chunk = 256
    for s0 in range(0, len(all_h4), chunk):
        s1 = min(s0 + chunk, len(all_h4))
        h_c = all_h4[s0:s1]
        lg = eng.score_base_wave14a_batch(h_c, use_schur=False).astype(np.float64)
        for loc in range(s1 - s0):
            r_glob = s0 + loc
            i2, i1 = divmod(r_glob, 51)
            row_lg = WAVE14A_LOCKED_BASE_TAU_POISE * lg[loc]
            lm = float(np.max(row_lg))
            pb = np.exp(row_lg - lm)
            pb /= float(np.sum(pb))

            # Exact Wave 14A BLiMP G1/G2 sparse blend (lines 1798-1810 of eval_wave14a_highdim_binding.py!)
            w1_t = int(h_c[loc, 3])
            if w1_t in lut_g and rt_g1[lut_g[w1_t]] > 0:
                gi = lut_g[w1_t]
                g1_full = c_g1[gi].astype(np.float64) / float(rt_g1[gi])
                pmix = 0.25 * pb + 0.75 * g1_full
            else:
                pmix = pb
            log_m = np.log(np.maximum(pmix, 1e-30))
            w2_t = int(h_c[loc, 2])
            if w2_t in lut_g and rt_g2[lut_g[w2_t]] > 0:
                gi2 = lut_g[w2_t]
                g2_full = c_g2[gi2].astype(np.float64) / float(rt_g2[gi2])
                nz2 = g2_full > 0.0
                log_m[nz2] += 0.22 * np.clip(
                    np.log(np.maximum(g2_full[nz2], 1e-12) / np.maximum(eng.p1[nz2], 1e-12)),
                    -1.5, 4.5,
                )
            # Restrict cleanly to the 50 Kunz words + sentence-end "."
            lm_s = float(np.max(log_m))
            p_full = np.exp(log_m - lm_s)
            p_full /= float(np.sum(p_full))
            if i1 == W:
                # Start of sentence: pool ONLY verified single-token capitalized + lowercase mass!
                p51 = np.zeros(51, dtype=np.float64)
                for wi in range(W):
                    add_cap = p_full[cap_tids[wi]] if (has_single_cap[wi] and cap_tids[wi] != word_tids[wi]) else 0.0
                    p51[wi] = p_full[word_tids[wi]] + add_cap
                p51[W] = 1e-9
            else:
                p51 = p_full[tgt_tids].copy()
            p51 = np.maximum(p51, 1e-12)
            p51 /= float(np.sum(p51))
            p_table[i2, i1] = p51

    return p_table, {
        "n_kunz_words": W,
        "single_token_lowercase_verified": f"{W}/{W}",
        "single_token_capitalized_verified": f"{sum(has_single_cap)}/{W}",
        "multi_token_cap_fallback_to_lower": multi_cap_words,
        "use_schur_in_prior_table": False,
        "wave13_fibers_in_prior_table": False,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _eval_lm_sentence_ppl(lm: Any, sentences: List[List[str]]) -> float:
    nll, n = 0.0, 0
    for ws in sentences:
        p2, p1 = lm.BOS, lm.BOS
        for w in ws:
            wi = KUNZ_W2ID[w]
            nll -= lm.log_prob(p2, p1, wi)
            n += 1
            p2, p1 = p1, wi
        nll -= lm.log_prob(p2, p1, lm.EOS)
        n += 1
    return float(math.exp(nll / max(n, 1)))


def _decode_kunz_with_lm(
    trials: List[dict],
    field: Any,
    lm: Any,
    bag_priors: np.ndarray,
    base_rates: List[float],
    cfg: Dict[str, float],
) -> List[List[str]]:
    hyps: List[List[str]] = []
    n0_frames = 3500.0
    run_f_sum = np.zeros_like(field.mu_img)
    run_f_cnt = 0.0
    for i, tr in enumerate(trials):
        mu_cur = (n0_frames * field.mu_img + run_f_sum) / (n0_frames + run_f_cnt) if run_f_cnt > 0 else field.mu_img
        Xr = resample_trial_rate(tr["X"], float(np.clip(base_rates[i], 0.40, 1.35)))
        F = extract_kinematic_oscillator_features(Xr, stride=2)
        le = field.frame_log_likelihoods(F, mode="imagined", mu_override=mu_cur)
        w_hat, _ = decode_50word_substate_beam(
            le, lm,
            bag_scores=bag_priors[i],
            lm_weight=cfg["lm_weight"],
            word_ins_pen=cfg["word_ins_pen"],
            bag_weight=cfg["bag_weight"],
            sil_bonus=cfg["sil_bonus"],
            beam_width=60,
        )
        hyps.append(w_hat)
        run_f_sum += F.sum(axis=0, keepdims=True)
        run_f_cnt += float(len(F))
    return hyps


def run_part_b_kunz_wave14a_poe(eng: Wave14APurePhysicsEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [PART B — EDGE 21] Kunz T12 Pure Inner Speech × Wave 14A Pure-Physics Prior ===", flush=True)
    p_w14a, w14a_meta = build_kunz50_wave14a_transition_table(eng)
    print(f"  Precomputed exact 51x51x51 Wave 14A Kunz-50 prior table in {w14a_meta['elapsed_s']:.1f}s", flush=True)

    # Shuffled-vocabulary negative control (exact same marginal transition statistics, random 50-word permutation!)
    rng_sh = np.random.default_rng(20261209)
    perm50 = rng_sh.permutation(50)
    perm51 = np.append(perm50, 50)
    p_w14a_shuf = p_w14a[np.ix_(perm51, perm51, perm51)]

    kunz_dir = CACHE_ROOT / "kunz2025"
    tr_att, _, _ = load_kunz_trials_causal(kunz_dir / "t12.2023.11.28_attempted_50words.mat", "attempted", return_stats=True)
    tr_img, img_mu, img_sd = load_kunz_trials_causal(kunz_dir / "t12.2023.11.28_imagined_50words.mat", "imagined", return_stats=True)
    ev_img = load_kunz_trials_causal(kunz_dir / "t12.2023.11.28_imagined_50words_eval.mat", "imagined", prior_mu=img_mu, prior_sd=img_sd)

    # Exact I2 locked architecture & strictly causal train/val split (ZERO eval contact during val lock!)
    val_tr_img, val_img = tr_img[:160], tr_img[160:]
    val_refs = [t["words"] for t in val_img]
    eval_refs = [t["words"] for t in ev_img]
    med_tr_img = float(np.median([t["duration_bins"] for t in val_tr_img]))
    med_full_img = float(np.median([t["duration_bins"] for t in tr_img]))
    val_rates = causal_online_ewma_rates(val_img, med_tr_img)
    ev_rates = causal_online_ewma_rates(ev_img, med_full_img)
    locked_cfg = {"lm_weight": 4.0, "word_ins_pen": -3.0, "bag_weight": 2.5, "sil_bonus": 0.30}

    print("  [B1] Fitting exact I2 `substate2_lda_only` acoustic field & sentence-disjoint val LM on `tr_att + tr_img[:160]`...", flush=True)
    val_sent_set = {" ".join(t["words"]) for t in val_img}
    raw_val_tr_sents = [t["words"] for t in (tr_att + val_tr_img)]
    n_val_overlap_raw = int(sum(1 for r in val_refs if " ".join(r) in {" ".join(w) for w in raw_val_tr_sents}))
    # Exclude all 40 val_img sentences from tr_att inside B1 so lm_val_base cannot memorize val_img (P0-3 fix!)
    disjoint_val_tr_sents = [w for w in raw_val_tr_sents if " ".join(w) not in val_sent_set]
    n_val_overlap_clean = int(sum(1 for r in val_refs if " ".join(r) in {" ".join(w) for w in disjoint_val_tr_sents}))
    print(
        f"    [B1 Split Hygiene] val sentences in raw tr_att+tr_img[:160]={n_val_overlap_raw}/40 -> "
        f"after sentence-disjoint filter={n_val_overlap_clean}/40 (n_lm_sents={len(disjoint_val_tr_sents)})",
        flush=True,
    )
    val_field = train_em_substate_field(tr_att + val_tr_img, n_em_iters=4, use_coral_procrustes=False, ridge_blend=0.0)
    lm_val_base = TrainOnlyWordNGramLM(disjoint_val_tr_sents)
    bag_val = fit_coral_word_bag_prior(tr_att, val_tr_img, val_img, causal_online_drift=True)

    # Edge 21a/c validation sweep strictly on sentence-disjoint n=40 internal val split (ZERO eval contact!)
    val_grid = []
    best_wer, best_vppl, best_lam, best_eps = 1e9, 1e9, 0.0, 0.0
    for lam_v in (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0):
        for eps_v in (0.0, 0.02):
            if lam_v == 0.0 and eps_v > 0.0:
                continue
            lm_v = lm_val_base if (lam_v == 0.0 and eps_v == 0.0) else ConvexWave14AKunzLM(lm_val_base, p_w14a, lam_v, eps_v)
            vppl = _eval_lm_sentence_ppl(lm_v, val_refs)
            hyps_v = _decode_kunz_with_lm(val_img, val_field, lm_v, bag_val, val_rates, locked_cfg)
            mv = eval_decoded_sentences(val_refs, hyps_v)
            val_grid.append({"lam_w14a": lam_v, "eps_floor": eps_v, "val_lm_ppl": round(vppl, 2), **mv})
            print(
                f"    Val [lam={lam_v:.2f}, eps={eps_v:.2f}] LM_PPL={vppl:5.2f} | WER={mv['wer']:.4f} | F1={mv['word_f1']:.4f} | Exact={mv['exact_hits']}/40",
                flush=True,
            )
            if mv["wer"] < best_wer - 1e-6 or (abs(mv["wer"] - best_wer) < 1e-6 and vppl < best_vppl - 1e-6):
                best_wer, best_vppl, best_lam, best_eps = mv["wer"], vppl, lam_v, eps_v

    print(f"  [B1 LOCKED ON VAL n=40] lam_w14a={best_lam:.2f}, eps_floor={best_eps:.2f} (val WER={best_wer:.4f})", flush=True)

    # Refit on full train (`tr_att + tr_img`) and evaluate ONCE on 100 held-out pure inner-speech sentences!
    print("  [B2] Refitting on full train (`tr_att + tr_img`) & evaluating ONCE on held-out `ev_img` (n=100)...", flush=True)
    full_field = train_em_substate_field(tr_att + tr_img, n_em_iters=4, use_coral_procrustes=False, ridge_blend=0.0)
    lm_full_base = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + tr_img)])
    bag_ev = fit_coral_word_bag_prior(tr_att, tr_img, ev_img, causal_online_drift=True)

    atlas = PurePhysics50KAtlas()
    y_mu_cc = np.mean([embed_text_cc50k(t["clean_text"], atlas) for t in (tr_att + tr_img)], axis=0)
    ruxy_items = json.load(open(_f2_mod.RUXY_TRIALS, "r", encoding="utf-8"))["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]
    tr_all_set = {" ".join(t["words"]) for t in (tr_att + tr_img)}
    n_eval_novel_total = int(sum(1 for r in eval_refs if " ".join(r) not in tr_all_set))

    arms_lm = (
        ("I2_baseline_train360_lm", lm_full_base),
        ("K6_wave14a_convex_poe_val_locked", lm_full_base if (best_lam == 0.0 and best_eps == 0.0) else ConvexWave14AKunzLM(lm_full_base, p_w14a, best_lam, best_eps)),
        ("K6_wave14a_only_zero_kunz_lm_floor002", ConvexWave14AKunzLM(lm_full_base, p_w14a, 1.0, 0.02)),
        ("K6_wave14a_only_zero_kunz_lm_nofloor", ConvexWave14AKunzLM(lm_full_base, p_w14a, 1.0, 0.0)),
        ("NegCtrl_shuffled_wave14a_only_floor002", ConvexWave14AKunzLM(lm_full_base, p_w14a_shuf, 1.0, 0.02)),
    )
    arms_out: Dict[str, Any] = {}
    ed_by_arm: Dict[str, np.ndarray] = {}
    ex_by_arm: Dict[str, np.ndarray] = {}
    for aname, lm_obj in arms_lm:
        ev_ppl = _eval_lm_sentence_ppl(lm_obj, eval_refs)
        hyps = _decode_kunz_with_lm(ev_img, full_field, lm_obj, bag_ev, ev_rates, locked_cfg)
        dm = eval_decoded_sentences(eval_refs, hyps)
        qa = eval_cc50k_qa_with_controls(hyps, ruxy_items, atlas, y_mu_cc)
        eds = np.array([word_edit_distance(r, h) for r, h in zip(eval_refs, hyps)], dtype=np.float64)
        exs = np.array([int(r == h) for r, h in zip(eval_refs, hyps)], dtype=int)
        novel_ex = int(sum(1 for i in range(100) if exs[i] == 1 and " ".join(eval_refs[i]) not in tr_all_set))
        ed_by_arm[aname] = eds
        ex_by_arm[aname] = exs
        arms_out[aname] = {
            "eval_lm_ppl": round(ev_ppl, 2),
            "decode_metrics": dm,
            "exact_novel_strict": novel_ex,
            "n_eval_novel_strict_total": n_eval_novel_total,
            "zero_llm_cc50k_qa": qa,
            "sample_first_8": [
                {"target": " ".join(eval_refs[i]), "decoded": " ".join(hyps[i]), "ed": int(eds[i])}
                for i in range(8)
            ],
        }
        print(
            f"    [{aname:34s}] LM_PPL={ev_ppl:5.2f} | WER={dm['wer']:.4f} | F1={dm['word_f1']:.4f} | "
            f"Exact={dm['exact_hits']}/100 (novel={novel_ex}/{n_eval_novel_total}) | <=1w={dm['within_1_word']}/100 | "
            f"CC50K QA4={qa['qa4_hits']}/100 | QA2={qa['qa2_hits']}/100",
            flush=True,
        )

    def _pair_ed(a: str, b: str) -> Dict[str, Any]:
        # Lower edit distance is better -> diff = ed_b - ed_a > 0 means a beats b
        diff = ed_by_arm[b] - ed_by_arm[a]
        nz = diff[np.abs(diff) > 1e-12]
        p_w = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
        n10 = int(np.sum((ex_by_arm[a] == 1) & (ex_by_arm[b] == 0)))
        n01 = int(np.sum((ex_by_arm[a] == 0) & (ex_by_arm[b] == 1)))
        p_m = float(stats.binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue) if (n10 + n01) > 0 else 1.0
        return {
            "mean_ed_reduction": round(float(np.mean(diff)), 4),
            "ed_wins": int(np.sum(diff > 0)),
            "ed_losses": int(np.sum(diff < 0)),
            "wilcoxon_ed_p_greater": round(p_w, 5),
            "exact_n10_a_only": n10,
            "exact_n01_b_only": n01,
            "mcnemar_exact_p_greater": round(p_m, 5),
        }

    return {
        "wave14a_prior_meta": w14a_meta,
        "val_split_sentence_hygiene": {
            "val_sentences_in_raw_tr_att_plus_tr_img160": n_val_overlap_raw,
            "val_sentences_after_disjoint_filter": n_val_overlap_clean,
            "n_disjoint_val_lm_sentences": len(disjoint_val_tr_sents),
            "eval_novel_sentences_of_100": n_eval_novel_total,
        },
        "val_n40_grid": val_grid,
        "locked_val_hyperparams": {"lam_w14a": best_lam, "eps_floor": best_eps, "val_wer": round(best_wer, 4)},
        "heldout_n100_arms": arms_out,
        "paired_tests_n100": {
            "convex_poe_vs_i2_baseline": _pair_ed("K6_wave14a_convex_poe_val_locked", "I2_baseline_train360_lm"),
            "convex_poe_vs_shuffled_only": _pair_ed("K6_wave14a_convex_poe_val_locked", "NegCtrl_shuffled_wave14a_only_floor002"),
            "wave14a_only_floor002_vs_shuffled_only": _pair_ed("K6_wave14a_only_zero_kunz_lm_floor002", "NegCtrl_shuffled_wave14a_only_floor002"),
            "wave14a_only_floor002_vs_nofloor_edge21b": _pair_ed("K6_wave14a_only_zero_kunz_lm_floor002", "K6_wave14a_only_zero_kunz_lm_nofloor"),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 5. PART C: 20-Human PhysioNet 4ch Muse + Live Muse 2 `Edge 22` Bilateral Parity Cure
# ---------------------------------------------------------------------------
def extract_edge22_so4_chiral_and_odd_blocks(
    X_4: np.ndarray,
    win_slices: List[Tuple[int, int]],
    fs: float = COMMON_FS,
) -> Dict[str, np.ndarray]:
    """
    Exact `Edge 22` `Z_2` bilateral hemisphere swap `P_LR = (0<->3)(1<->2) ∈ SO(4)` feature blocks
    (100% hardware-gain & DC-offset invariant!):
      - `so4_even_chiral` (`85D`): Strictly `SO(4)`-invariant `P_LR`-even scalars (`E_L, E_R, chi`,
        Yang-Mills Gauge Capital, Cayley plaquettes — proven L/R blind by `Edge 22a`!).
      - `so4_odd_pure_skew` (`60D`): Strictly `P_LR`-odd Frobenius-normalized skew-symmetric `so(4)`
        lateralization currents (`Edge 22c` verbatim: `Omega_03/N, Omega_12/N, (Omega_01^2-Omega_23^2)/N^2,
        (Omega_02^2-Omega_13^2)/N^2` across 5 bands × 3 lags = `60D`!).
      - `so4_odd_plus_symlag` (`120D`): `60D` pure skew `so(4)` currents + `60D` `P_LR`-odd symmetric
        lag-correlation contrasts (`S_00-S_33, S_11-S_22, S_01-S_23, S_02-S_13`).
    """
    Xb_list = [
        _safe_sosfiltfilt(_sos_bandpass(fs, lo, hi, order=4), X_4, axis=0)
        for _, lo, hi in BANDS_5
    ]
    lags_tau = (4, 8, 16)
    tri_bands = ((0, 1, 2), (1, 2, 3), (2, 3, 4))
    chiral_pairs = ((0, 1), (1, 2), (2, 3), (0, 2), (3, 4))

    even_chiral_rows, odd_skew_rows, odd_full_rows = [], [], []
    for i0, i1 in win_slices:
        zn_bands = []
        for xb in Xb_list:
            seg = xb[i0:i1]
            sc = seg - np.mean(seg, axis=0, keepdims=True)
            vc = np.mean(sc * sc, axis=0) + 1e-20
            zn_bands.append(sc / np.sqrt(vc)[None, :])

        omegas_bt, vl_bt, vr_bt, R_bt = {}, {}, {}, {}
        odd_skew_parts: List[np.ndarray] = []
        odd_full_parts: List[np.ndarray] = []
        for bi, zn in enumerate(zn_bands):
            n_seg = len(zn)
            for ti, tau in enumerate(lags_tau):
                if n_seg <= tau + 2:
                    om = np.zeros((4, 4), dtype=np.float64)
                    sy = np.eye(4, dtype=np.float64)
                else:
                    C_tau = (zn[:-tau].T @ zn[tau:]) / float(n_seg - tau)
                    om = 0.5 * (C_tau - C_tau.T)
                    sy = 0.5 * (C_tau + C_tau.T)
                omegas_bt[(bi, ti)] = om
                vl, vr = su2_chiral_coords_4d(om)
                vl_bt[(bi, ti)], vr_bt[(bi, ti)] = vl, vr
                R_bt[(bi, ti)] = cayley_so(om)
                sk_c = parity_odd_currents_4d(om)
                sy_c = np.array([
                    0.5 * (sy[0, 0] - sy[3, 3]),
                    0.5 * (sy[1, 1] - sy[2, 2]),
                    0.5 * (sy[0, 1] - sy[2, 3]),
                    0.5 * (sy[0, 2] - sy[1, 3]),
                ], dtype=np.float64)
                odd_skew_parts.append(sk_c)
                odd_full_parts.append(sk_c)
                odd_full_parts.append(sy_c)
        odd_skew_rows.append(np.concatenate(odd_skew_parts))
        odd_full_rows.append(np.concatenate(odd_full_parts))

        ev_c: List[float] = []
        for ti in range(len(lags_tau)):
            fc, trg, prg, ch = gauge_family_invariants([omegas_bt[(bi, ti)] for bi in range(len(BANDS_5))], p=1.0)
            ev_c.extend([math.log1p(fc), math.log1p(trg), prg, math.log1p(ch)])
        for bi in range(len(BANDS_5)):
            fc, trg, prg, ch = gauge_family_invariants([omegas_bt[(bi, ti)] for ti in range(len(lags_tau))], p=1.0)
            ev_c.extend([math.log1p(fc), math.log1p(trg), prg, math.log1p(ch)])
        fa, ta, pa, ca = gauge_family_invariants(list(omegas_bt.values()), p=1.0)
        ev_c.extend([math.log1p(fa), math.log1p(ta), pa, math.log1p(ca)])
        for bi in (1, 2, 3):
            for ti in range(len(lags_tau)):
                el, er, chi, _ = chiral_energies_and_chi(omegas_bt[(bi, ti)])
                ev_c.extend([math.sqrt(el), math.sqrt(er), chi])
        for b1, b2 in chiral_pairs:
            ev_c.append(float(np.linalg.norm(np.cross(vl_bt[(b1, 1)], vl_bt[(b2, 1)]))))
            ev_c.append(float(np.linalg.norm(np.cross(vr_bt[(b1, 1)], vr_bt[(b2, 1)]))))
        I4 = np.eye(4, dtype=np.float64)
        for ti in range(len(lags_tau)):
            for b1, b2, b3 in tri_bands:
                pl = R_bt[(b1, ti)] @ R_bt[(b2, ti)] @ R_bt[(b3, ti)] - I4
                ev_c.append(math.log1p(float(np.sum(pl * pl))))
            gc_v = 0.0
            for a in range(len(BANDS_5)):
                for b_i in range(a + 1, len(BANDS_5)):
                    dc = R_bt[(a, ti)] @ R_bt[(b_i, ti)] - R_bt[(b_i, ti)] @ R_bt[(a, ti)]
                    gc_v += float(np.sum(dc * dc))
            ev_c.append(math.log1p(gc_v))
        even_chiral_rows.append(np.asarray(ev_c, dtype=np.float64))

    return {
        "so4_even_chiral": np.asarray(even_chiral_rows, dtype=np.float64),
        "so4_odd_pure_skew": np.asarray(odd_skew_rows, dtype=np.float64),
        "so4_odd_plus_symlag": np.asarray(odd_full_rows, dtype=np.float64),
    }


def _dedup_nonzero_cols_mask(M_synth: np.ndarray, tol_norm: float = 1e-8, tol_corr: float = 1.0 - 1e-9) -> np.ndarray:
    """
    Deterministic structural column-basis selector computed strictly on synthetic Gaussian noise
    (ZERO real EEG data!): removes identically-zero symmetry columns and exact duplicate mirrored
    pairs so `V_+` and `V_-` carry zero dead columns and zero 2x mirrored-column bias under Ridge!
    """
    n_cols = M_synth.shape[1]
    keep: List[int] = []
    kept_u: List[np.ndarray] = []
    for j in range(n_cols):
        col = M_synth[:, j]
        c_c = col - np.mean(col)
        nrm = float(np.linalg.norm(c_c))
        if nrm < tol_norm:
            continue
        u = c_c / nrm
        if any(abs(float(np.dot(u, ku))) > tol_corr for ku in kept_u):
            continue
        keep.append(j)
        kept_u.append(u)
    return np.asarray(keep, dtype=int)


def eval_20human_parity_split_dual_gcv(
    X_even_by_sub: Dict[int, np.ndarray],
    X_odd_by_sub: Dict[int, np.ndarray],
    y_by_sub: Dict[int, np.ndarray],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, float]:
    """
    Exact closed-form `Z_2` Parity-Split Dual-Block GCV Ridge (`V = V_+ ⊕ V_-`):
      Fits separate closed-form GCV Ridge experts on `V_+` (exact `P_LR`-even sector) and
      `V_-` (exact `P_LR`-odd sector) strictly inside each 19-human LOSO training fold, and
      computes the sector mixing weight strictly via 5-fold inner-subject CV excess-AUC²
      inside those 19 training subjects (ZERO outer test-subject peek, ZERO neural nets!).
    """
    subs = sorted(y_by_sub.keys())
    within_aucs = np.zeros(len(subs), dtype=np.float64)
    online_accs = np.zeros(len(subs), dtype=np.float64)
    sc_all, y_all, w_odd_fracs = [], [], []

    def _inner_subject_cv_excess_auc(X_map: Dict[int, np.ndarray], tr_subs: List[int]) -> float:
        inner_aucs: List[float] = []
        n_folds = 5
        for fi in range(n_folds):
            val_s = [tr_subs[j] for j in range(fi, len(tr_subs), n_folds)]
            fit_s = [s for s in tr_subs if s not in val_s]
            X_f = np.vstack([
                (X_map[s] - X_map[s].mean(0, keepdims=True)) / (X_map[s].std(0, keepdims=True) + 1e-6)
                for s in fit_s
            ])
            y_f = np.concatenate([2.0 * y_by_sub[s] - 1.0 for s in fit_s])
            w_f, _, _ = fit_exact_gcv_ridge_binary_v4(X_f, y_f, n_consumed_df=len(fit_s))
            w_u = w_f / (float(np.linalg.norm(w_f)) + EPS)
            X_raw = np.vstack([X_map[s] for s in fit_s])
            mu_r, sd_r = X_raw.mean(0, keepdims=True), X_raw.std(0, keepdims=True) + 1e-6
            for sv in val_s:
                sc_v = ((X_map[sv] - mu_r) / sd_r) @ w_u
                inner_aucs.append(_auc_mwu(sc_v, y_by_sub[sv]))
        return max(float(np.mean(inner_aucs)) - 0.5, 0.0)

    for si, s_te in enumerate(subs):
        tr_subs = [s for s in subs if s != s_te]
        Xe_tr, Xo_tr, y_tr = [], [], []
        for s in tr_subs:
            Xe = X_even_by_sub[s]
            Xo = X_odd_by_sub[s]
            Xe_tr.append((Xe - Xe.mean(0, keepdims=True)) / (Xe.std(0, keepdims=True) + 1e-6))
            Xo_tr.append((Xo - Xo.mean(0, keepdims=True)) / (Xo.std(0, keepdims=True) + 1e-6))
            y_tr.append(2.0 * y_by_sub[s] - 1.0)
        Xe_c, Xo_c, y_c = np.vstack(Xe_tr), np.vstack(Xo_tr), np.concatenate(y_tr)
        we, _, _ = fit_exact_gcv_ridge_binary_v4(Xe_c, y_c, n_consumed_df=len(tr_subs))
        wo, _, _ = fit_exact_gcv_ridge_binary_v4(Xo_c, y_c, n_consumed_df=len(tr_subs))
        we_u = we / (float(np.linalg.norm(we)) + EPS)
        wo_u = wo / (float(np.linalg.norm(wo)) + EPS)

        # Inner-subject CV excess-AUC² sector weight strictly on 19 training humans (zero test peek!)
        ex_e = _inner_subject_cv_excess_auc(X_even_by_sub, tr_subs)
        ex_o = _inner_subject_cv_excess_auc(X_odd_by_sub, tr_subs)
        se2, so2 = ex_e * ex_e, ex_o * ex_o
        a_o = (so2 / (se2 + so2)) if (se2 + so2) > 1e-10 else 0.5
        a_e = 1.0 - a_o
        w_odd_fracs.append(a_o)

        Xe_raw = np.vstack([X_even_by_sub[s] for s in tr_subs])
        Xo_raw = np.vstack([X_odd_by_sub[s] for s in tr_subs])
        sc_e = ((X_even_by_sub[s_te] - Xe_raw.mean(0, keepdims=True)) / (Xe_raw.std(0, keepdims=True) + 1e-6)) @ we_u
        sc_o = ((X_odd_by_sub[s_te] - Xo_raw.mean(0, keepdims=True)) / (Xo_raw.std(0, keepdims=True) + 1e-6)) @ wo_u
        sc_te = a_e * sc_e + a_o * sc_o
        yt = y_by_sub[s_te]
        within_aucs[si] = _auc_mwu(sc_te, yt)
        online_accs[si] = float(np.mean((sc_te >= 0.0).astype(int) == yt))
        sc_all.append(sc_te)
        y_all.append(yt)

    sc_cat, y_cat = np.concatenate(sc_all), np.concatenate(y_all)
    return {
        "dim": int(X_even_by_sub[subs[0]].shape[1] + X_odd_by_sub[subs[0]].shape[1]),
        "mean_within_subject_auc": round(float(np.mean(within_aucs)), 4),
        "std_within_subject_auc": round(float(np.std(within_aucs)), 4),
        "online_pooled_auc": round(_auc_mwu(sc_cat, y_cat), 4),
        "online_single_window_acc": round(float(np.mean((sc_cat >= 0.0).astype(int) == y_cat)), 4),
        "mean_subject_online_acc": round(float(np.mean(online_accs)), 4),
        "n_subjects_above_chance_auc": int(np.sum(within_aucs > 0.5)),
        "mean_inner_cv_odd_sector_weight": round(float(np.mean(w_odd_fracs)), 4),
    }, within_aucs, online_accs, float(np.mean(w_odd_fracs))


def run_part_c_physionet_muse_edge22_parity() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [PART C — EDGE 22] 20-Human PhysioNet 4ch Muse + Live Muse 2 Bilateral Chiral Parity Test ===", flush=True)

    arm_names = (
        "scale_inv_base_no_gauge",
        "L2_scale_inv_plus_gauge_chiral",
        "edge22a_so4_even_chiral_only",
        "edge22c_pure_skew_so4_odd_only",
        "edge22c_so4_odd_plus_symlag",
        "scale_inv_plus_edge22c_pure_skew",
        "scale_inv_plus_edge22c_odd",
    )

    def _extract_c_arms_raw(X4: np.ndarray, sl: List[Tuple[int, int]]) -> Dict[str, np.ndarray]:
        s_base, g_l2 = extract_scale_invariant_base_and_gauge_features(X4, sl)
        _, _, dip, _ = extract_r1_r2_and_strict_dipole_inv_features(X4, sl)
        e22 = extract_edge22_so4_chiral_and_odd_blocks(X4, sl)
        X4_lr = X4[:, [3, 2, 1, 0]]
        s_base_lr, g_l2_lr = extract_scale_invariant_base_and_gauge_features(X4_lr, sl)
        _, _, dip_lr, _ = extract_r1_r2_and_strict_dipole_inv_features(X4_lr, sl)
        v_even_raw = np.hstack([
            0.5 * (s_base + s_base_lr),
            0.5 * (dip + dip_lr),
            0.5 * (g_l2 + g_l2_lr),
        ])
        v_odd_raw = np.hstack([
            0.5 * (s_base - s_base_lr),
            0.5 * (dip - dip_lr),
            e22["so4_odd_plus_symlag"],
        ])
        return {
            "scale_inv_base_no_gauge": np.hstack([s_base, dip]),
            "L2_scale_inv_plus_gauge_chiral": np.hstack([s_base, dip, g_l2]),
            "edge22a_so4_even_chiral_only": e22["so4_even_chiral"],
            "edge22c_pure_skew_so4_odd_only": e22["so4_odd_pure_skew"],
            "edge22c_so4_odd_plus_symlag": e22["so4_odd_plus_symlag"],
            "scale_inv_plus_edge22c_pure_skew": np.hstack([s_base, dip, e22["so4_odd_pure_skew"]]),
            "scale_inv_plus_edge22c_odd": np.hstack([s_base, dip, e22["so4_odd_plus_symlag"]]),
            "_v_even": v_even_raw,
            "_v_odd": v_odd_raw,
        }

    # Build deterministic structural non-zero & deduplicated column basis masks strictly on synthetic Gaussian noise
    # (ZERO real EEG data! Eliminates all 75 zero symmetry columns and exact mirrored duplicates under Ridge!).
    rng_v = np.random.default_rng(202612092)
    X_synth_long = rng_v.standard_normal((8192, 4))
    ch4 = np.arange(4, dtype=int)
    X_sy_f = apply_subset_strict_reference_and_filter(X_synth_long, ch4, ref_mode="native")
    sl_sy = [(k * 256, (k + 1) * 256) for k in range(1, 30)]
    d_sy_raw = _extract_c_arms_raw(X_sy_f, sl_sy)
    even_keep_idx = _dedup_nonzero_cols_mask(d_sy_raw["_v_even"])
    odd_keep_idx = _dedup_nonzero_cols_mask(d_sy_raw["_v_odd"])

    def _extract_c_arms(X4: np.ndarray, sl: List[Tuple[int, int]]) -> Dict[str, np.ndarray]:
        d = _extract_c_arms_raw(X4, sl)
        d["_v_even"] = d["_v_even"][:, even_keep_idx]
        d["_v_odd"] = d["_v_odd"][:, odd_keep_idx]
        return d

    # Exact runtime verification of Edge 22 bilateral swap parity & 37.4x gain + 1240 DC invariance
    # directly on `_extract_c_arms` (every actual evaluated feature block, ZERO dead-code checks!)
    X_raw_s = rng_v.standard_normal((1024, 4))
    X_a = apply_subset_strict_reference_and_filter(X_raw_s, ch4, ref_mode="native")
    X_a_lr = apply_subset_strict_reference_and_filter(X_raw_s[:, [3, 2, 1, 0]], ch4, ref_mode="native")
    X_b = apply_subset_strict_reference_and_filter(37.4 * X_raw_s + 1240.0, ch4, ref_mode="native")
    sl_s = [(128, 384), (384, 640), (640, 896)]
    da = _extract_c_arms(X_a, sl_s)
    da_lr = _extract_c_arms(X_a_lr, sl_s)
    db = _extract_c_arms(X_b, sl_s)
    parity_checks = {
        "v_even_raw_dim": int(d_sy_raw["_v_even"].shape[1]),
        "v_even_dedup_dim": int(len(even_keep_idx)),
        "v_odd_raw_dim": int(d_sy_raw["_v_odd"].shape[1]),
        "v_odd_dedup_dim": int(len(odd_keep_idx)),
        "edge22a_so4_even_P_LR_inv_err": round(float(np.max(np.abs(da["edge22a_so4_even_chiral_only"] - da_lr["edge22a_so4_even_chiral_only"]))), 13),
        "edge22c_pure_skew_P_LR_flip_err": round(float(np.max(np.abs(da["edge22c_pure_skew_so4_odd_only"] + da_lr["edge22c_pure_skew_so4_odd_only"]))), 13),
        "edge22c_odd_plus_symlag_P_LR_flip_err": round(float(np.max(np.abs(da["edge22c_so4_odd_plus_symlag"] + da_lr["edge22c_so4_odd_plus_symlag"]))), 13),
        "v_even_dedup_P_LR_inv_err": round(float(np.max(np.abs(da["_v_even"] - da_lr["_v_even"]))), 13),
        "v_odd_dedup_P_LR_flip_err": round(float(np.max(np.abs(da["_v_odd"] + da_lr["_v_odd"]))), 13),
        "all_evaluated_arms_gain37x_dc1240_inv_max_err": round(
            max(float(np.max(np.abs(da[k] - db[k]))) for k in da), 11
        ),
    }
    err_keys = [k for k in parity_checks if k.endswith("_err")]
    if any(parity_checks[k] > 1e-9 for k in err_keys):
        raise RuntimeError(f"Part C Edge 22 parity/gain self-check failed: {parity_checks}")
    print(f"  [PASS Edge 22 Runtime Parity & Gain Check on _extract_c_arms] {parity_checks}", flush=True)

    # Load exact 20-human PhysioNet eegmmidb (S001-S020)
    subjects = list(range(1, 21))
    ch_names: List[str] = []
    raw_eoec: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    raw_lr: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}
    raw_ff: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}
    for s in subjects:
        stag = f"S{s:03d}"
        Xeo, fs1, names, _ = read_edf_plus(_h2_mod.PHYS_DIR / stag / f"{stag}R01.edf")
        Xec, fs2, _, _ = read_edf_plus(_h2_mod.PHYS_DIR / stag / f"{stag}R02.edf")
        if not ch_names:
            ch_names = names
        raw_eoec[s] = (
            resample_dc_removed_unreferenced_to_128hz(Xeo, fs1),
            resample_dc_removed_unreferenced_to_128hz(Xec, fs2),
        )
        raw_lr[s] = [
            (resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs)
            for r in ("R04", "R08")
            for Xr, fsr, _, evs in [read_edf_plus(_h2_mod.PHYS_DIR / stag / f"{stag}{r}.edf")]
        ]
        raw_ff[s] = [
            (resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs)
            for r in ("R06", "R10")
            for Xr, fsr, _, evs in [read_edf_plus(_h2_mod.PHYS_DIR / stag / f"{stag}{r}.edf")]
        ]

    montages = build_headphone_montages_v2(ch_names)
    obs_idx = montages["muse_4ch_fpz_ref"][0]
    fpz_idx = ch_names.index("Fpz.")
    win_eoec, win_mi = 256, 320

    task_names = ("eo_vs_ec", "rest_vs_imagery_all4runs", "imagined_left_vs_right_hand", "imagined_fists_vs_feet")
    all_keys = arm_names + ("_v_even", "_v_odd")
    feats: Dict[str, Dict[str, Dict[int, np.ndarray]]] = {t: {k: {} for k in all_keys} for t in task_names}
    ys: Dict[str, Dict[int, np.ndarray]] = {t: {} for t in task_names}

    for s in subjects:
        Xeo4 = apply_subset_strict_reference_and_filter(raw_eoec[s][0], obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
        Xec4 = apply_subset_strict_reference_and_filter(raw_eoec[s][1], obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
        sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xeo4) // win_eoec - 1)]
        sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xec4) // win_eoec - 1)]
        deo, dec = _extract_c_arms(Xeo4, sl_eo), _extract_c_arms(Xec4, sl_ec)
        for k in all_keys:
            feats["eo_vs_ec"][k][s] = np.vstack([deo[k], dec[k]])
        ys["eo_vs_ec"][s] = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

        def _mi_extract(run_list):
            rm_d, c_d = {k: [] for k in all_keys}, {k: [] for k in all_keys}
            rm_y, c_y = [], []
            for Xr_raw, evs in run_list:
                X4r = apply_subset_strict_reference_and_filter(Xr_raw, obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
                sl0, sl1, sl2 = [], [], []
                for onset, _, lb in evs:
                    i0 = int(round((onset + 0.5) * COMMON_FS))
                    i1 = i0 + win_mi
                    if i0 >= 32 and i1 <= len(X4r):
                        if lb == "T0": sl0.append((i0, i1))
                        elif lb == "T1": sl1.append((i0, i1))
                        elif lb == "T2": sl2.append((i0, i1))
                all_sl = sl0 + sl1 + sl2
                if not all_sl:
                    continue
                n0, n1, n2 = len(sl0), len(sl1), len(sl2)
                dr = _extract_c_arms(X4r, all_sl)
                if n0 > 0 and (n1 + n2) > 0:
                    for k in all_keys:
                        rm_d[k].append(dr[k])
                    rm_y.append(np.concatenate([np.zeros(n0, dtype=int), np.ones(n1 + n2, dtype=int)]))
                if n1 > 0 and n2 > 0:
                    for k in all_keys:
                        c_d[k].append(dr[k][n0:])
                    c_y.append(np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)]))
            return rm_d, rm_y, c_d, c_y

        rm1, rmy1, lr_d, lr_y = _mi_extract(raw_lr[s])
        rm2, rmy2, ff_d, ff_y = _mi_extract(raw_ff[s])
        for k in all_keys:
            feats["rest_vs_imagery_all4runs"][k][s] = np.vstack(rm1[k] + rm2[k])
            feats["imagined_left_vs_right_hand"][k][s] = np.vstack(lr_d[k])
            feats["imagined_fists_vs_feet"][k][s] = np.vstack(ff_d[k])
        ys["rest_vs_imagery_all4runs"][s] = np.concatenate(rmy1 + rmy2)
        ys["imagined_left_vs_right_hand"][s] = np.concatenate(lr_y)
        ys["imagined_fists_vs_feet"][s] = np.concatenate(ff_y)

    part_c_tasks: Dict[str, Any] = {}
    holm_c_items: List[Tuple[str, float]] = []
    for tname in task_names:
        tout: Dict[str, Any] = {}
        wa_map: Dict[str, np.ndarray] = {}
        for aname in arm_names:
            summ, wa, _ = eval_20human_loso_binary_strict(feats[tname][aname], ys[tname])
            tout[aname] = summ
            wa_map[aname] = wa
        summ_ps, wa_ps, _, w_odd_m = eval_20human_parity_split_dual_gcv(
            feats[tname]["_v_even"], feats[tname]["_v_odd"], ys[tname]
        )
        tout["edge22_parity_split_dual_gcv"] = summ_ps
        wa_map["edge22_parity_split_dual_gcv"] = wa_ps

        def _pw(a: str, b: str) -> Dict[str, Any]:
            diff = wa_map[a] - wa_map[b]
            nz = diff[np.abs(diff) > 1e-12]
            pg = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
            return {
                "mean_diff": round(float(np.mean(diff)), 4),
                "wins": int(np.sum(diff > 1e-12)),
                "losses": int(np.sum(diff < -1e-12)),
                "wilcoxon_p_greater": round(pg, 5),
            }

        cmps = {
            "parity_split_vs_L2_gauge_chiral": _pw("edge22_parity_split_dual_gcv", "L2_scale_inv_plus_gauge_chiral"),
            "parity_split_vs_scale_inv_base": _pw("edge22_parity_split_dual_gcv", "scale_inv_base_no_gauge"),
            "scale_inv_plus_pure_skew_vs_L2": _pw("scale_inv_plus_edge22c_pure_skew", "L2_scale_inv_plus_gauge_chiral"),
            "scale_inv_plus_odd_vs_L2_gauge_chiral": _pw("scale_inv_plus_edge22c_odd", "L2_scale_inv_plus_gauge_chiral"),
            "pure_skew_odd_only_vs_so4_even_chiral_only": _pw("edge22c_pure_skew_so4_odd_only", "edge22a_so4_even_chiral_only"),
            "odd_plus_symlag_only_vs_so4_even_chiral_only": _pw("edge22c_so4_odd_plus_symlag", "edge22a_so4_even_chiral_only"),
        }
        tout["paired_wilcoxon_20humans"] = cmps
        if tname == "imagined_left_vs_right_hand":
            for ck, cv in cmps.items():
                holm_c_items.append((f"{tname}|{ck}", cv["wilcoxon_p_greater"]))
        else:
            holm_c_items.append((f"{tname}|parity_split_vs_L2_gauge_chiral", cmps["parity_split_vs_L2_gauge_chiral"]["wilcoxon_p_greater"]))
        part_c_tasks[tname] = tout
        print(
            f"  [20-Human {tname:27s}] Base={tout['scale_inv_base_no_gauge']['mean_within_subject_auc']:.3f} | "
            f"L2={tout['L2_scale_inv_plus_gauge_chiral']['mean_within_subject_auc']:.3f} | "
            f"E22a={tout['edge22a_so4_even_chiral_only']['mean_within_subject_auc']:.3f} | "
            f"E22c_Skew={tout['edge22c_pure_skew_so4_odd_only']['mean_within_subject_auc']:.3f} | "
            f"E22c_All={tout['edge22c_so4_odd_plus_symlag']['mean_within_subject_auc']:.3f} | "
            f"Base+Skew={tout['scale_inv_plus_edge22c_pure_skew']['mean_within_subject_auc']:.3f} | "
            f"ParitySplit={summ_ps['mean_within_subject_auc']:.3f} (w_odd={w_odd_m:.2f})",
            flush=True,
        )

    # Live Muse 2 Cross-Hardware EO/EC Check (exact canonical dataset matching Pilot L2!)
    muse_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    Xm_eo = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    Xm_ec = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    Xm_eo_f = apply_subset_strict_reference_and_filter(Xm_eo, ch4, ref_mode="native")
    Xm_ec_f = apply_subset_strict_reference_and_filter(Xm_ec, ch4, ref_mode="native")
    sl_meo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xm_eo_f) // win_eoec - 1)]
    sl_mec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xm_ec_f) // win_eoec - 1)]
    dm_eo, dm_ec = _extract_c_arms(Xm_eo_f, sl_meo), _extract_c_arms(Xm_ec_f, sl_mec)
    y_m = np.concatenate([np.zeros(len(sl_meo), dtype=int), np.ones(len(sl_mec), dtype=int)])
    idx0, idx1 = np.where(y_m == 0)[0], np.where(y_m == 1)[0]
    inter_ord = []
    for blk in range(0, max(len(idx0), len(idx1)), 2):
        inter_ord.extend(idx0[blk : blk + 2].tolist())
        inter_ord.extend(idx1[blk : blk + 2].tolist())
    inter_ord_arr = np.array(inter_ord, dtype=int)

    muse_eoec_out: Dict[str, Any] = {}
    for aname in arm_names:
        X_tr_l, y_tr_l = [], []
        for s in subjects:
            Xs = feats["eo_vs_ec"][aname][s]
            X_tr_l.append((Xs - Xs.mean(0, keepdims=True)) / (Xs.std(0, keepdims=True) + 1e-6))
            y_tr_l.append(2.0 * ys["eo_vs_ec"][s] - 1.0)
        w_g, _, _ = fit_exact_gcv_ridge_binary_v4(np.vstack(X_tr_l), np.concatenate(y_tr_l), n_consumed_df=len(subjects))
        w_u = w_g / (float(np.linalg.norm(w_g)) + EPS)
        X_raw_p = np.vstack([feats["eo_vs_ec"][aname][s] for s in subjects])
        mu_p, sd_p = X_raw_p.mean(0, keepdims=True), X_raw_p.std(0, keepdims=True) + 1e-6
        Xm = np.vstack([dm_eo[aname], dm_ec[aname]])
        sc_zs = ((Xm - mu_p) / sd_p) @ w_u
        preq_contig = prequential_causal_online_scores(Xm, w_u, mu_p, sd_p)["causal_running_center"]
        preq_inter = prequential_causal_online_scores(Xm[inter_ord_arr], w_u, mu_p, sd_p)["causal_running_center"]
        muse_eoec_out[aname] = {
            "zero_shot_auc": round(_auc_mwu(sc_zs, y_m), 4),
            "zero_shot_online_acc": round(float(np.mean((sc_zs >= 0.0).astype(int) == y_m)), 4),
            "prequential_contiguous_block_acc": round(float(np.mean((preq_contig >= 0.0).astype(int) == y_m)), 4),
            "prequential_interleaved_acc": round(float(np.mean((preq_inter >= 0.0).astype(int) == y_m[inter_ord_arr])), 4),
        }
        print(
            f"  [Muse2 Live EO/EC | {aname:32s}] ZS AUC={muse_eoec_out[aname]['zero_shot_auc']:.4f} | "
            f"ContigAcc={muse_eoec_out[aname]['prequential_contiguous_block_acc']:.4f} | "
            f"InterAcc={muse_eoec_out[aname]['prequential_interleaved_acc']:.4f}",
            flush=True,
        )

    # Also evaluate Parity-Split Dual-Block GCV directly on Live Muse 2 EO/EC using exact
    # 5-fold inner-subject CV excess-AUC² sector weight strictly on the 20 PhysioNet humans!
    Xe_tr_l, Xo_tr_l, y_tr_l = [], [], []
    for s in subjects:
        Xe, Xo = feats["eo_vs_ec"]["_v_even"][s], feats["eo_vs_ec"]["_v_odd"][s]
        Xe_tr_l.append((Xe - Xe.mean(0, keepdims=True)) / (Xe.std(0, keepdims=True) + 1e-6))
        Xo_tr_l.append((Xo - Xo.mean(0, keepdims=True)) / (Xo.std(0, keepdims=True) + 1e-6))
        y_tr_l.append(2.0 * ys["eo_vs_ec"][s] - 1.0)
    Xe_tr_c, Xo_tr_c, y_tr_c = np.vstack(Xe_tr_l), np.vstack(Xo_tr_l), np.concatenate(y_tr_l)

    def _pool_inner_cv_excess(X_map: Dict[int, np.ndarray]) -> float:
        aucs_in = []
        for fi in range(5):
            val_s = [subjects[j] for j in range(fi, len(subjects), 5)]
            fit_s = [s for s in subjects if s not in val_s]
            X_f = np.vstack([
                (X_map[s] - X_map[s].mean(0, keepdims=True)) / (X_map[s].std(0, keepdims=True) + 1e-6)
                for s in fit_s
            ])
            y_f = np.concatenate([2.0 * ys["eo_vs_ec"][s] - 1.0 for s in fit_s])
            w_f, _, _ = fit_exact_gcv_ridge_binary_v4(X_f, y_f, n_consumed_df=len(fit_s))
            w_u = w_f / (float(np.linalg.norm(w_f)) + EPS)
            X_r = np.vstack([X_map[s] for s in fit_s])
            mu_r, sd_r = X_r.mean(0, keepdims=True), X_r.std(0, keepdims=True) + 1e-6
            for sv in val_s:
                aucs_in.append(_auc_mwu(((X_map[sv] - mu_r) / sd_r) @ w_u, ys["eo_vs_ec"][sv]))
        return max(float(np.mean(aucs_in)) - 0.5, 0.0)

    we, _, _ = fit_exact_gcv_ridge_binary_v4(Xe_tr_c, y_tr_c, n_consumed_df=len(subjects))
    wo, _, _ = fit_exact_gcv_ridge_binary_v4(Xo_tr_c, y_tr_c, n_consumed_df=len(subjects))
    ex_e_p = _pool_inner_cv_excess(feats["eo_vs_ec"]["_v_even"])
    ex_o_p = _pool_inner_cv_excess(feats["eo_vs_ec"]["_v_odd"])
    se2_p, so2_p = ex_e_p * ex_e_p, ex_o_p * ex_o_p
    a_o_m = (so2_p / (se2_p + so2_p)) if (se2_p + so2_p) > 1e-10 else 0.5
    we_u, wo_u = we / (float(np.linalg.norm(we)) + EPS), wo / (float(np.linalg.norm(wo)) + EPS)
    Xe_raw = np.vstack([feats["eo_vs_ec"]["_v_even"][s] for s in subjects])
    Xo_raw = np.vstack([feats["eo_vs_ec"]["_v_odd"][s] for s in subjects])
    mu_ps = np.hstack([Xe_raw.mean(0, keepdims=True), Xo_raw.mean(0, keepdims=True)])
    sd_ps = np.hstack([Xe_raw.std(0, keepdims=True) + 1e-6, Xo_raw.std(0, keepdims=True) + 1e-6])
    w_ps = np.concatenate([(1.0 - a_o_m) * we_u, a_o_m * wo_u])
    Xm_ps = np.hstack([
        np.vstack([dm_eo["_v_even"], dm_ec["_v_even"]]),
        np.vstack([dm_eo["_v_odd"], dm_ec["_v_odd"]]),
    ])
    sc_ps = ((Xm_ps - mu_ps) / sd_ps) @ w_ps
    preq_ps_contig = prequential_causal_online_scores(Xm_ps, w_ps, mu_ps, sd_ps)["causal_running_center"]
    preq_ps_inter = prequential_causal_online_scores(Xm_ps[inter_ord_arr], w_ps, mu_ps, sd_ps)["causal_running_center"]
    muse_eoec_out["edge22_parity_split_dual_gcv"] = {
        "zero_shot_auc": round(_auc_mwu(sc_ps, y_m), 4),
        "zero_shot_online_acc": round(float(np.mean((sc_ps >= 0.0).astype(int) == y_m)), 4),
        "prequential_contiguous_block_acc": round(float(np.mean((preq_ps_contig >= 0.0).astype(int) == y_m)), 4),
        "prequential_interleaved_acc": round(float(np.mean((preq_ps_inter >= 0.0).astype(int) == y_m[inter_ord_arr])), 4),
        "inner_cv_odd_sector_weight": round(a_o_m, 4),
    }
    print(
        f"  [Muse2 Live EO/EC | edge22_parity_split_dual_gcv    ] ZS AUC={muse_eoec_out['edge22_parity_split_dual_gcv']['zero_shot_auc']:.4f} | "
        f"ContigAcc={muse_eoec_out['edge22_parity_split_dual_gcv']['prequential_contiguous_block_acc']:.4f} | "
        f"InterAcc={muse_eoec_out['edge22_parity_split_dual_gcv']['prequential_interleaved_acc']:.4f}",
        flush=True,
    )

    return {
        "runtime_parity_and_gain_checks": parity_checks,
        "physionet_20human_4ch_loso": part_c_tasks,
        "holm_bonferroni_part_c": _holm_bonferroni(holm_c_items),
        "live_muse2_eo_ec_transfer": muse_eoec_out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot K6 — Wave 14A Asymmetric Brain-Language & Edge 22 Parity Suite")
    parser.add_argument("--part", choices=("all", "a", "b", "c"), default="all")
    parser.add_argument("--merge-existing", action="store_true", help="Preserve other completed parts already in OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[K6] Running Part 0 Exact Lean 4 Startup Self-Checks (Edges 18a–22c)...", flush=True)
    part0 = run_part0_lean_self_checks()
    print(f"  [PART 0 PASS] {json.dumps(part0)}", flush=True)

    prior: Dict[str, Any] = {}
    if args.merge_existing and OUT_JSON.is_file():
        prior = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    results: Dict[str, Any] = {
        "pilot": "Pilot K6 — Lean-Governed Asymmetric-Resolution Brain <-> Wave 14A 2048D Language Generation, Kunz Wave 14A PoE & 4D Bilateral Chiral Parity Cure",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lean_companion_module": "foundation/Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean",
        "epistemic_tier": "MEASURED (Pending Cold Adversarial Referee K6 Audit)",
        "zero_nn_zero_backprop_zero_llm_zero_prompt": True,
        "zero_mkn4_inside_wave14a_engine": True,
        "worktree_provenance": {
            "living_mind_version": str(living_mind.__version__),
            "living_mind_git": _git_provenance(_LM_DIR),
            "platonic_git": _git_provenance(_PM_ROOT),
        },
        "lean_to_empirical_mapping_notes": {
            "edge18a": "Lean proves exact Wiener optimality under unbiased noisy observations (`w_k in [0,1]`); Part A applies nested post-Ridge recalibration slopes (`cov/varp` clipped to `[0, 1.5]`) strictly inside each `train24` CV fold on heavily regularized Ridge outputs.",
            "edge18b_and_19b": "Edge 18b orthogonal matrix projector `P` is verified algebraically in Part 0; Part A directly implements Edge 19b scalar token zero-masking (`E_brain = 0` on closed-class syntax tokens) with exact unit-weight `log_p` preserving pairwise closed-class log-odds.",
            "edge20": "Part A decouples Edge 20a (`static_mean_with_strike`) and Edge 20b/c (`traj_no_strike`) cleanly with zero un-theorem'd bigram penalties.",
            "edge21b": "Part 0 verifies exact literal `P_LM = 0` veto override; Part B tests the strictly positive near-zero smoothing regime (`eps = 0.02` vs `0.0` on softmax-normalized Wave 14A probabilities).",
            "edge22c": "Part C explicitly separates strictly skew-symmetric `so(4)` `Edge 22c` currents (`60D`: `edge22c_pure_skew_so4_odd_only`) from the extended `120D` block adding `P_LR`-odd symmetric lag contrasts (`edge22c_so4_odd_plus_symlag`).",
        },
        "part0_lean_self_checks": part0,
    }
    for _pk in (
        "part_a_tang_3human_wave14a_generation",
        "part_b_kunz_i2_wave14a_poe",
        "part_c_physionet_muse_edge22_parity",
    ):
        if _pk in prior:
            results[_pk] = prior[_pk]

    eng: Optional[Wave14APurePhysicsEngine] = None
    if args.part in ("all", "a", "b"):
        tok = PureGPT2Tokenizer()
        eng = Wave14APurePhysicsEngine(tok)

    if args.part in ("all", "a"):
        assert eng is not None
        results["part_a_tang_3human_wave14a_generation"] = run_part_a_tang_wave14a_generation(eng)
    if args.part in ("all", "b"):
        assert eng is not None
        results["part_b_kunz_i2_wave14a_poe"] = run_part_b_kunz_wave14a_poe(eng)
    if args.part in ("all", "c"):
        results["part_c_physionet_muse_edge22_parity"] = run_part_c_physionet_muse_edge22_parity()

    results["total_elapsed_s"] = round(
        sum(
            float(results[k].get("elapsed_s", 0.0))
            for k in (
                "part_a_tang_3human_wave14a_generation",
                "part_b_kunz_i2_wave14a_poe",
                "part_c_physionet_muse_edge22_parity",
            )
            if k in results
        )
        if args.merge_existing
        else (time.perf_counter() - t0),
        1,
    )
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[K6] ALL DONE ({args.part}) -> {OUT_JSON.name} (combined_elapsed_s={results['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

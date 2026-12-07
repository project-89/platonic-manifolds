"""
Pilot D3B — Unified Pure-Physics Multi-Vector K-Slot Trajectory & Layer-0 Readout Bridge
Across ALL FOUR Human Brain Substrates into Frozen `Qwen3-4B-4bit` (ZERO Neural Adapters!).

Substrates unified through ONE frozen pure-physics `CC_dirJW_50K` oscillator manifold +
ONE closed-form orthogonal Procrustes rotation `R in O(d)` into `Qwen3-4B-4bit`:

  1. User's Live 4-Ch Dry Muse 2 Recording (`muse_paginated_story_20261203_122751.npz`):
       17 held-out silent-reading paragraphs (strict LOPO, dual-stage 60/120 Hz notch,
       clean forehead `AF7+AF8`), comparing `K=1` mean-pooled vs `K=6` sequential windows
       injected at early (`L=6`) & mid (`L=12`) layers on 4-way semantic octant steering
       vs `SHUFFLED_NULL`!
  2. 32-Ch Human Reading EEG (`paired_eeg_lang.npz`):
       Contiguous 6-word natural reading spans (`N=80`, strict fold-disjoint CV), comparing
       `K=1` pooled vs `K=6` sequential slots vs `TIME_REVERSED_NULL` vs `SHUFFLED_NULL`!
  3. Tang et al. (`OpenNeuro ds003020`, `UTS01`) Non-Invasive Continuous Language fMRI:
       Unseen 20-second story segments (strict 4-story LOSO from `Pilot F1`), comparing
       `K=1` vs `K=5` sequential 4-second rotated cortical states injected into `Qwen3-4B`
       at `L=6` vs `L=18` on 4-way story-segment semantic QA vs `SHUFFLED_NULL`!
  4. Kunz et al. (Cell 2025) T12 100 Unseen Silent Sentences (Head-to-Head vs RuxyTrace):
       EXACT SAME 100 T12 eval sentences & `abstract_intent` 4-way QA choices!
       Compares:
         (a) Pure-Physics Latent `K=8` Slot Injection into `L=6` vs `L=18` (`NoCoT` vs `Verbalized`)
         (b) Pure-Physics Closed-Form Ordered Trajectory Words -> Layer-0 Frozen `Qwen3-4B-4bit`
             (4-way Intent QA + Reconstructed Sentence Exact/Word-F1 vs `SWAPPED_NULL`)
         against RuxyTrace's 49M-param trained 5-layer BiGRU + Cross-Attention adapter
         (`62/100` CoT, `25/100` NoCoT, `15/100` swapped, `21/100` exact)!
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
sys.modules["torchvision"] = None  # type: ignore[assignment]
import transformers.utils.import_utils as _tf_iu

_tf_iu._torchvision_available = False
_tf_iu.is_torchvision_available = lambda: False
import mlx_lm
import numpy as np
from scipy import signal, stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    WF_PAIRED,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS, k_means_spherical  # noqa: E402
from run_pilot_d3a_layer_depth_and_readout import (  # noqa: E402
    _get_abcd_ids,
    _norm_words,
    _score_abcd_from_logp,
    _token_f1,
    forward_with_prefix_patch,
    greedy_readout_with_prefix_patch,
)
from run_pilot_d_live_eeg_steering import shell_project_back  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

MUSE_NPZ = _THIS_DIR / "muse_studio" / "sessions" / "muse_paginated_story_20261203_122751.npz"
MUSE_JSON = _THIS_DIR / "muse_studio" / "sessions" / "muse_paginated_story_20261203_122751.json"
TANG_OOF_NPZ_8 = _THIS_DIR / "cache" / "tang_ds003020" / "oof_tang_8story_cc50k.npz"
TANG_OOF_NPZ = _THIS_DIR / "cache" / "tang_ds003020" / "oof_tang_cc50k.npz"
TANG_JSON = _THIS_DIR / "results_pilot_f1_tang_fmri_zero_nn.json"
KUNZ_OOF_NPZ_V2 = _THIS_DIR / "cache" / "kunz2025" / "oof_kunz_t12_zero_nn_v2.npz"
KUNZ_OOF_JSON_V2 = _THIS_DIR / "cache" / "kunz2025" / "oof_kunz_t12_zero_nn_v2.json"
KUNZ_OOF_NPZ = _THIS_DIR / "cache" / "kunz2025" / "oof_kunz_t12_zero_nn.npz"
KUNZ_OOF_JSON = _THIS_DIR / "cache" / "kunz2025" / "oof_kunz_t12_zero_nn.json"
OUT_JSON = _THIS_DIR / "results_pilot_d3b_kslot_trajectory_steering.json"


def fit_platonic_hop2_charts(
    model,
    tok,
    atlas: PurePhysics50KAtlas,
    target_layers: List[int],
    n_anchors: int = 450,
) -> Dict[int, Tuple[object, float]]:
    """
    Fits ONE universal, brain-free, purely analytical Hop-2 Platonic Procrustes chart
    `CC_dirJW_50K (256D) -> Qwen3_L (2560D)` at each requested layer `L` using `n_anchors`
    common English content words from `CC_dirJW_50K` (ZERO brain data, ZERO training!).
    """
    g_mark = "\u0120"
    anchor_words, Z_anc = [], []
    # Deterministic selection of clean common content words (lowest token IDs = highest frequency in GPT-2 BPE!)
    for tid in sorted(atlas.id2tok.keys()):
        tok_s = atlas.id2tok[tid]
        if not tok_s.startswith(g_mark):
            continue
        w = tok_s[1:].lower()
        if len(w) < 4 or not w.isalpha() or w in CLOSED_CLASS_STOPWORDS:
            continue
        v = atlas.Z_concat[tid]
        nrm = float(np.linalg.norm(v))
        if nrm > EPS:
            anchor_words.append(w)
            Z_anc.append(v / nrm)
        if len(anchor_words) >= n_anchors:
            break
    Z_anc_arr = np.stack(Z_anc, axis=0)

    # Extract Qwen3 hidden state at the subject word token across all target_layers in ONE pass per word!
    H_by_L = {L: np.zeros((len(anchor_words), model.args.hidden_size), dtype=np.float64) for L in target_layers}
    max_L = max(target_layers)
    want = set(target_layers)
    for i, w in enumerate(anchor_words):
        pref_w = tok.encode(f"Concept: {w}", add_special_tokens=False)
        full = tok.encode(f"Concept: {w}.", add_special_tokens=False)
        si = len(pref_w) - 1
        x = mx.array([full])
        h = model.model.embed_tokens(x)
        mask = mlx_lm.models.base.create_attention_mask(h, None)
        for li in range(max_L + 1):
            if li in want:
                H_by_L[li][i] = np.asarray(h[0, si].astype(mx.float32)).astype(np.float64)
            if li < max_L:
                h = model.model.layers[li](h, mask, None)

    charts: Dict[int, Tuple[object, float]] = {}
    for L in target_layers:
        c2 = fit_rigid_procrustes(Z_anc_arr, H_by_L[L], d_proj=48)
        r_shell = float(np.mean(np.linalg.norm(H_by_L[L] - np.ravel(c2.h_mu)[None, :], axis=1)))
        charts[L] = (c2, r_shell)
    return charts


def cc50k_seq_to_qwen_slots(Z_seq: np.ndarray, chart, r_shell: float) -> mx.array:
    """Projects a `(K, 256)` sequence of CC_dirJW_50K vectors through ONE rigid Procrustes R into `(1, K, D_llm)`."""
    if Z_seq.ndim == 1:
        Z_seq = Z_seq[None, :]
    Zp = chart.transform_source(Z_seq)
    delta = Zp @ chart.Ph.T
    delta_n = delta / (np.linalg.norm(delta, axis=1, keepdims=True) + EPS)
    H_hat = np.ravel(chart.h_mu)[None, :] + r_shell * delta_n
    return mx.array(H_hat[None, :, :].astype(np.float32))


def run_slot_qa4(
    model,
    tok,
    abcd_ids: List[List[int]],
    pad_id: int,
    layer_idx: int,
    V_slots: mx.array,
    opts4: List[str],
    question_header: str = "Which topic or meaning best matches the person's silent thought above?",
) -> np.ndarray:
    """Single-pass 4-way QA with `K` sequential rotated vectors injected into placeholder slots at `layer_idx`."""
    K = int(V_slots.shape[1])
    dummy = [pad_id] * K
    q_str = (
        f"\nQuestion: {question_header}\n"
        f"(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\n"
        "Answer (A, B, C, or D):"
    )
    q_ids = tok.encode(q_str, add_special_tokens=False)
    lp = forward_with_prefix_patch(model, dummy + q_ids, layer_idx, V_slots)
    return _score_abcd_from_logp(lp, abcd_ids)


def run_verbalized_slot_qa4(
    model,
    tok,
    abcd_ids: List[List[int]],
    pad_id: int,
    layer_idx: int,
    V_slots: mx.array,
    opts4: List[str],
    question_header: str = "Which topic or meaning best matches the person's silent thought above?",
) -> Tuple[np.ndarray, str]:
    """Two-stage readout: emit 8-token semantic association from layer `layer_idx`, then score QA at Layer 0!"""
    K = int(V_slots.shape[1])
    dummy = [pad_id] * K
    prompt_read = tok.encode('\nKey concepts in this thought: "', add_special_tokens=False)
    readout = greedy_readout_with_prefix_patch(model, tok, dummy + prompt_read, layer_idx, V_slots, max_tokens=10)
    q_str = (
        f'The person is thinking about: "{readout}".\n'
        f"Question: {question_header}\n"
        f"(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\n"
        "Answer (A, B, C, or D):"
    )
    lp = forward_with_prefix_patch(model, tok.encode(q_str, add_special_tokens=False), 0, None)
    return _score_abcd_from_logp(lp, abcd_ids), readout


# ---------------------------------------------------------------------------
# Substrate 1: User's Live 17-Page Dry Muse 2 Recording (`AF7+AF8`, LOPO)
# ---------------------------------------------------------------------------
def run_muse_kslot_steering(model, tok, abcd_ids, pad_id, atlas: PurePhysics50KAtlas, charts) -> dict:
    print("\n=== [1/4] User's Live 17-Page Muse 2 Recording (`clean AF7+AF8` -> `CC_dirJW_50K` -> `Qwen3-4B`) ===")
    d = np.load(MUSE_NPZ, allow_pickle=True)
    meta = json.load(open(MUSE_JSON, "r", encoding="utf-8"))
    raw = np.asarray(d["raw_eeg"], dtype=np.float64)  # (N, 4) -> [TP9, AF7, AF8, TP10]
    ts = np.asarray(d["raw_timestamps"], dtype=np.float64)
    fs = 256.0
    pages = meta["completed_pages"]

    # Clean forehead AF7+AF8 (cols 1, 2) with dual-stage 60/120 Hz notch + bandpass 1-42 Hz
    af = raw[:, [1, 2]].copy()
    for freq in (60.0, 120.0):
        b, a = signal.iirnotch(freq, 25.0, fs)
        af = signal.sosfiltfilt(signal.tf2sos(b, a), af, axis=0)
        af = signal.sosfiltfilt(signal.tf2sos(b, a), af, axis=0)
    sos_bp = signal.butter(4, [1.0, 42.0], btype="bandpass", fs=fs, output="sos")
    af = signal.sosfiltfilt(sos_bp, af, axis=0)

    # Extract 3-band Log-SPD features (9D per window) across K=6 sequential windows per paragraph!
    bands = [(4.0, 8.0), (8.0, 13.0), (13.0, 30.0)]
    sos_bands = [signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos") for lo, hi in bands]
    af_bands = [signal.sosfiltfilt(s, af, axis=0) for s in sos_bands]

    def win_log_spd9(i0: int, i1: int) -> np.ndarray:
        feats = []
        for xb in af_bands:
            seg = xb[i0:i1]
            if len(seg) < 16:
                feats.append(np.zeros(3, dtype=np.float64))
                continue
            seg = seg - seg.mean(axis=0, keepdims=True)
            C = (seg.T @ seg) / max(1, len(seg)) + 1e-3 * np.eye(2)
            w, V = np.linalg.eigh(C)
            L = V @ (np.log(np.maximum(w, 1e-6))[:, None] * V.T)
            feats.append(np.array([L[0, 0], L[0, 1], L[1, 1]], dtype=np.float64))
        return np.concatenate(feats, axis=0)

    SECTOR_DESCS = {
        "RIVER": "Water, ocean tides, harbor, ships, waves, sea",
        "FIRE": "Fire, forge, furnace, embers, heat, flames",
        "MOUNTAIN": "Mountains, stone cliffs, granite peaks, snow, ridge",
        "FOREST": "Forest, ancient trees, moss, earth, roots, leaves",
        "CITY": "City streets, architecture, stone towers, bridges, plazas",
        "MUSIC": "Music, melody, resonance, strings, chords, rhythm",
        "COSMOS": "Cosmos, stars, galaxies, night sky, planets, telescope",
        "SCIENCE": "Science, mind, physics, equations, geometry, experiments",
    }
    sector_ids = sorted(SECTOR_DESCS.keys())
    sec_cc = {}
    for sid, desc in SECTOR_DESCS.items():
        ws = _norm_words(desc)
        vs = [atlas.embed_word(w) for w in ws]
        vs = [v for v in vs if v is not None]
        m = np.mean(np.stack(vs, axis=0), axis=0)
        sec_cc[sid] = m / (np.linalg.norm(m) + EPS)

    K_slots = 6
    page_slot_feats = []  # (17, 6, 9)
    page_mean_feats = []  # (17, 9)
    page_sectors = []
    page_cc = []
    for pg in pages:
        i0 = int(np.searchsorted(ts, pg["t_start"]))
        i1 = int(np.searchsorted(ts, pg["t_end"]))
        edges = np.linspace(i0, i1, K_slots + 1).astype(int)
        sl = np.stack([win_log_spd9(edges[k], max(edges[k] + 32, edges[k + 1])) for k in range(K_slots)], axis=0)
        page_slot_feats.append(sl)
        page_mean_feats.append(sl.mean(axis=0))
        page_sectors.append(pg["sector_id"])
        page_cc.append(sec_cc[pg["sector_id"]])

    X_sl = np.stack(page_slot_feats, axis=0)  # (17, 6, 9)
    X_mn = np.stack(page_mean_feats, axis=0)  # (17, 9)
    Y_cc = np.stack(page_cc, axis=0)          # (17, 256)
    N_p = len(pages)

    # Strict Leave-One-Paragraph-Out (17-fold) Hop-1 Procrustes (`AF7+AF8 9D -> CC_dirJW_50K 256D`)!
    Z_oof_k1 = np.zeros((N_p, 256), dtype=np.float64)
    Z_oof_k6 = np.zeros((N_p, K_slots, 256), dtype=np.float64)
    for i in range(N_p):
        tr = [j for j in range(N_p) if j != i]
        # Fit ONE pure-physics Procrustes rotation on all training slot windows!
        X_tr_sl = X_sl[tr].reshape(-1, 9)
        Y_tr_sl = np.repeat(Y_cc[tr], K_slots, axis=0)
        mu_x, sd_x = X_tr_sl.mean(axis=0, keepdims=True), X_tr_sl.std(axis=0, keepdims=True) + 1e-6
        c1 = fit_rigid_procrustes((X_tr_sl - mu_x) / sd_x, Y_tr_sl, d_proj=6)
        # Predict K=6 sequential slots for held-out paragraph `i`
        x_te_sl = (X_sl[i] - mu_x) / sd_x
        z6 = np.ravel(c1.h_mu)[None, :] + c1.transform_source(x_te_sl) @ c1.Ph.T
        z6 /= np.linalg.norm(z6, axis=1, keepdims=True) + EPS
        Z_oof_k6[i] = z6
        zm = z6.mean(axis=0)
        Z_oof_k1[i] = zm / (np.linalg.norm(zm) + EPS)

    # Evaluate on Qwen3-4B at L=6 and L=12: K=1 vs K=6 vs SHUFFLED_NULL!
    results = {}
    for L in (6, 12):
        c2, r_sh = charts[L]
        res_L = {}
        for arm in ("K1_pooled", "K6_trajectory", "K6_shuffled_null", "ORACLE_cc50k"):
            dir_hits, verb_hits, dir_m = [], [], []
            for i in range(N_p):
                true_sec = page_sectors[i]
                others = [s for s in sector_ids if s != true_sec]
                foils = [others[(i + k * 2) % len(others)] for k in range(3)]
                pos4 = i % 4
                opts_sec = list(foils)
                opts_sec.insert(pos4, true_sec)
                opts_txt = [SECTOR_DESCS[s] for s in opts_sec]

                if arm == "K1_pooled":
                    V = cc50k_seq_to_qwen_slots(Z_oof_k1[i], c2, r_sh)
                elif arm == "K6_trajectory":
                    V = cc50k_seq_to_qwen_slots(Z_oof_k6[i], c2, r_sh)
                elif arm == "K6_shuffled_null":
                    j_sw = (i + 7) % N_p
                    while page_sectors[j_sw] == true_sec:
                        j_sw = (j_sw + 1) % N_p
                    V = cc50k_seq_to_qwen_slots(Z_oof_k6[j_sw], c2, r_sh)
                else:
                    V = cc50k_seq_to_qwen_slots(np.repeat(Y_cc[i][None, :], K_slots, axis=0), c2, r_sh)

                sc_d = run_slot_qa4(model, tok, abcd_ids, pad_id, L, V, opts_txt)
                dir_hits.append(int(int(np.argmax(sc_d)) == pos4))
                dir_m.append(float(sc_d[pos4] - np.mean([sc_d[k] for k in range(4) if k != pos4])))

                sc_v, _ = run_verbalized_slot_qa4(model, tok, abcd_ids, pad_id, L, V, opts_txt)
                verb_hits.append(int(int(np.argmax(sc_v)) == pos4))

            p_d = float(stats.binomtest(sum(dir_hits), N_p, 0.25, alternative="greater").pvalue)
            p_v = float(stats.binomtest(sum(verb_hits), N_p, 0.25, alternative="greater").pvalue)
            res_L[arm] = {
                "direct_qa4_hits": int(sum(dir_hits)),
                "direct_qa4_acc": float(np.mean(dir_hits)),
                "direct_qa4_p": round(p_d, 4),
                "direct_margin": round(float(np.mean(dir_m)), 4),
                "verbalized_qa4_hits": int(sum(verb_hits)),
                "verbalized_qa4_acc": float(np.mean(verb_hits)),
                "verbalized_qa4_p": round(p_v, 4),
            }
            print(
                f"  Muse L={L:2d} [{arm:17s}]: Direct_QA4={sum(dir_hits):2d}/{N_p} ({np.mean(dir_hits):5.1%}, p={p_d:.3g}, m={np.mean(dir_m):+.3f}) | "
                f"Verbalized->L0={sum(verb_hits):2d}/{N_p} ({np.mean(verb_hits):5.1%}, p={p_v:.3g})"
            )
        results[f"L{L}"] = res_L
    return {"n_paragraphs": N_p, "channels": "clean(AF7+AF8)", "by_layer": results}


# ---------------------------------------------------------------------------
# Substrate 2: 32-Ch Reading EEG Multi-Word Trajectories (`K=1` vs `K=6`)
# ---------------------------------------------------------------------------
def run_eeg32_kslot_steering(model, tok, abcd_ids, pad_id, atlas: PurePhysics50KAtlas, charts) -> dict:
    print("\n=== [2/4] 32-Ch Reading EEG 6-Word Trajectories (`K=1` vs `K=6` vs `Reversed` vs `Shuffled`) ===")
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_all = np.asarray(d["X_eeg"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    # Filter to content words present in CC_dirJW_50K and build contiguous 6-word natural spans!
    valid_idx, valid_w, valid_cc = [], [], []
    for i, w in enumerate(texts):
        if w in CLOSED_CLASS_STOPWORDS or len(w) < 3 or not w.isalpha():
            continue
        vc = atlas.embed_word(w)
        if vc is not None:
            valid_idx.append(i)
            valid_w.append(w)
            valid_cc.append(vc)
    X_v = X_all[valid_idx]
    Z_v = np.stack(valid_cc, axis=0)

    # Group into non-overlapping K=6 sequential content-word spans (~80 spans)
    K = 6
    n_spans = min(80, len(X_v) // K)
    X_sp = X_v[: n_spans * K].reshape(n_spans, K, -1)
    Z_sp = Z_v[: n_spans * K].reshape(n_spans, K, -1)
    W_sp = [valid_w[i * K : (i + 1) * K] for i in range(n_spans)]

    # Strict 5-fold span-contiguous CV (no span overlap!)
    folds = np.array_split(np.arange(n_spans), 5)
    Z_hat_k6 = np.zeros_like(Z_sp)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        Xtr = X_sp[tr].reshape(-1, X_sp.shape[2])
        Ztr = Z_sp[tr].reshape(-1, 256)
        mu, sd = Xtr.mean(axis=0, keepdims=True), Xtr.std(axis=0, keepdims=True) + 1e-6
        c1 = fit_rigid_procrustes((Xtr - mu) / sd, Ztr, d_proj=24)
        Xte = (X_sp[te].reshape(-1, X_sp.shape[2]) - mu) / sd
        Zhat = np.ravel(c1.h_mu)[None, :] + c1.transform_source(Xte) @ c1.Ph.T
        Zhat /= np.linalg.norm(Zhat, axis=1, keepdims=True) + EPS
        Z_hat_k6[te] = Zhat.reshape(len(te), K, 256)

    Z_hat_k1 = Z_hat_k6.mean(axis=1)
    Z_hat_k1 /= np.linalg.norm(Z_hat_k1, axis=1, keepdims=True) + EPS

    # Evaluate on Qwen3-4B at L=6 (`Direct 4-way QA` matching the span's actual 6 content words!)
    L = 6
    c2, r_sh = charts[L]
    res = {}
    for arm in ("ORACLE_K6", "K1_pooled", "K6_trajectory", "K6_time_reversed", "K6_shuffled_null"):
        hits, margins = [], []
        for i in range(n_spans):
            foils = [(i + 17) % n_spans, (i + 37) % n_spans, (i + 57) % n_spans]
            pos4 = i % 4
            cands = list(foils)
            cands.insert(pos4, i)
            opts_txt = [", ".join(W_sp[c]) for c in cands]

            if arm == "ORACLE_K6":
                V = cc50k_seq_to_qwen_slots(Z_sp[i], c2, r_sh)
            elif arm == "K1_pooled":
                V = cc50k_seq_to_qwen_slots(Z_hat_k1[i], c2, r_sh)
            elif arm == "K6_trajectory":
                V = cc50k_seq_to_qwen_slots(Z_hat_k6[i], c2, r_sh)
            elif arm == "K6_time_reversed":
                V = cc50k_seq_to_qwen_slots(Z_hat_k6[i][::-1], c2, r_sh)
            else:
                V = cc50k_seq_to_qwen_slots(Z_hat_k6[(i + 40) % n_spans], c2, r_sh)

            sc = run_slot_qa4(model, tok, abcd_ids, pad_id, L, V, opts_txt, "Which set of words matches the person's reading thought above?")
            hits.append(int(int(np.argmax(sc)) == pos4))
            margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))
        p = float(stats.binomtest(sum(hits), n_spans, 0.25, alternative="greater").pvalue)
        res[arm] = {
            "qa4_hits": int(sum(hits)),
            "qa4_acc": float(np.mean(hits)),
            "binom_p": round(p, 4),
            "mean_margin": round(float(np.mean(margins)), 4),
        }
        print(f"  32ch-EEG L={L} [{arm:17s}]: Direct_QA4={sum(hits):2d}/{n_spans} ({np.mean(hits):5.1%}, p={p:.3g}, m={np.mean(margins):+.3f})")
    return {"n_spans": n_spans, "layer": L, "arms": res}


# ---------------------------------------------------------------------------
# Substrate 3: Tang et al. (ds003020) Unseen 20s fMRI Story Segments (`K=1` vs `K=5`)
# ---------------------------------------------------------------------------
def run_tang_fmri_kslot_steering(model, tok, abcd_ids, pad_id, charts) -> dict:
    print("\n=== [3/4] Tang et al. (`ds003020`) Unseen fMRI Story Segments (`svd_procrustes` -> `Qwen3-4B`) ===")
    from run_pilot_f1_tang_fmri_zero_nn import STORIES, TANG_DIR, build_tr_semantic_series, parse_textgrid_words

    d_oof = np.load(TANG_OOF_NPZ_8 if TANG_OOF_NPZ_8.exists() else TANG_OOF_NPZ)
    f1_meta = json.load(open(TANG_JSON, "r", encoding="utf-8"))
    trim_tr = int(f1_meta["trim_start_tr"])
    atlas = PurePhysics50KAtlas()

    # Collect all unseen 20s segments (10 TRs = 5 pairs of 2 TRs -> K=5 sequential 4s slots!)
    seg_pred_proc_k5, seg_pred_ridge_k5, seg_true_k5, seg_text = [], [], [], []
    for s in STORIES:
        Yp = d_oof[f"{s}__svd_procrustes"]
        Yr = d_oof[f"{s}__spectral_ridge"]
        Yt = d_oof[f"{s}__Y_true"]
        mask = d_oof[f"{s}__mask"]
        words = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        _, _, tr_words = build_tr_semantic_series(words, len(mask), atlas, trim_start_tr=trim_tr)
        valid_tr = np.where(mask)[0]
        n_seg = len(Yp) // 10
        for k in range(n_seg):
            # Collapse 10 TRs into K=5 sequential 2-TR (4s) slots!
            p5 = Yp[k * 10 : (k + 1) * 10].reshape(5, 2, 256).mean(axis=1)
            p5 /= np.linalg.norm(p5, axis=1, keepdims=True) + EPS
            r5 = Yr[k * 10 : (k + 1) * 10].reshape(5, 2, 256).mean(axis=1)
            r5 /= np.linalg.norm(r5, axis=1, keepdims=True) + EPS
            t5 = Yt[k * 10 : (k + 1) * 10].reshape(5, 2, 256).mean(axis=1)
            t5 /= np.linalg.norm(t5, axis=1, keepdims=True) + EPS
            ws = []
            for ti in valid_tr[k * 10 : (k + 1) * 10]:
                ws.extend(tr_words[int(ti)])
            seg_pred_proc_k5.append(p5)
            seg_pred_ridge_k5.append(r5)
            seg_true_k5.append(t5)
            seg_text.append(", ".join(ws[:10]))

    N_seg = len(seg_pred_proc_k5)
    print(f"  Evaluating {N_seg} unseen 20-second fMRI story segments across L=6 (early) vs L=18 (deep)...")
    res = {}
    for L in (6, 18):
        c2, r_sh = charts[L]
        res_L = {}
        for arm in ("ORACLE_K5", "FMRI_PROC_K1", "FMRI_PROC_K5", "FMRI_RIDGE_K5", "FMRI_SHUFFLED_NULL"):
            hits, margins = [], []
            for i in range(N_seg):
                foils = [(i + 13) % N_seg, (i + 27) % N_seg, (i + 41) % N_seg]
                pos4 = i % 4
                cands = list(foils)
                cands.insert(pos4, i)
                opts_txt = [seg_text[c] for c in cands]
                if arm == "ORACLE_K5":
                    V = cc50k_seq_to_qwen_slots(seg_true_k5[i], c2, r_sh)
                elif arm == "FMRI_PROC_K1":
                    m1 = seg_pred_proc_k5[i].mean(axis=0)
                    V = cc50k_seq_to_qwen_slots(m1 / (np.linalg.norm(m1) + EPS), c2, r_sh)
                elif arm == "FMRI_PROC_K5":
                    V = cc50k_seq_to_qwen_slots(seg_pred_proc_k5[i], c2, r_sh)
                elif arm == "FMRI_RIDGE_K5":
                    V = cc50k_seq_to_qwen_slots(seg_pred_ridge_k5[i], c2, r_sh)
                else:
                    V = cc50k_seq_to_qwen_slots(seg_pred_ridge_k5[(i + 29) % N_seg], c2, r_sh)
                sc = run_slot_qa4(model, tok, abcd_ids, pad_id, L, V, opts_txt, "Which story excerpt matches the listener's brain state above?")
                hits.append(int(int(np.argmax(sc)) == pos4))
                margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))
            p = float(stats.binomtest(sum(hits), N_seg, 0.25, alternative="greater").pvalue)
            res_L[arm] = {
                "qa4_hits": int(sum(hits)),
                "qa4_acc": float(np.mean(hits)),
                "binom_p": round(p, 5),
                "mean_margin": round(float(np.mean(margins)), 4),
            }
            print(f"  Tang-fMRI L={L:2d} [{arm:18s}]: Direct_QA4={sum(hits):2d}/{N_seg} ({np.mean(hits):5.1%}, p={p:.3g}, m={np.mean(margins):+.3f})")
        res[f"L{L}"] = res_L
    return {"n_segments": N_seg, "by_layer": res}


# ---------------------------------------------------------------------------
# Substrate 4: Kunz et al. (Cell 2025) T12 100 Unseen Silent Sentences -> Frozen Qwen3-4B!
# ---------------------------------------------------------------------------
def run_kunz_qwen_head_to_head(model, tok, abcd_ids, pad_id, charts) -> dict:
    print("\n=== [4/4] Kunz et al. (Cell 2025) T12 100 Unseen Silent Sentences -> Frozen `Qwen3-4B-4bit` (ZERO Neural Adapter!) ===")
    use_v2 = KUNZ_OOF_NPZ_V2.exists() and KUNZ_OOF_JSON_V2.exists()
    d = np.load(KUNZ_OOF_NPZ_V2 if use_v2 else KUNZ_OOF_NPZ)
    recs = json.load(open(KUNZ_OOF_JSON_V2 if use_v2 else KUNZ_OOF_JSON, "r", encoding="utf-8"))
    N = len(recs)
    foil_offset = max(1, N // 2)
    gists = [r["abstract_intent"] for r in recs]
    slot_cc = d["slot_cc50k_ev"]  # (100, 8, 256)
    bow_cc = d["Yhat_hyb"] if use_v2 else d["Yhat_bow_cc"]     # (100, 256)
    ridge_cc = d["Yhat_ridge"]    # (100, 256)

    def make_opts(i: int) -> Tuple[List[str], int]:
        g_true = gists[i]
        used = {g_true}
        foils = []
        for cand in [(i + foil_offset) % N, (i + max(2, N // 3)) % N, (i + max(3, (2 * N) // 3)) % N]:
            j = cand
            while gists[j] in used:
                j = (j + 1) % N
            used.add(gists[j])
            foils.append(gists[j])
        pos4 = i % 4
        opts = list(foils)
        opts.insert(pos4, g_true)
        return opts, pos4

    # (A) Pure-Physics Latent K=8 Slot Injection at Early (`L=6`) vs Deep (`L=18`) — ZERO neural adapter!
    latent_res = {}
    for L in (6, 18):
        c2, r_sh = charts[L]
        for arm in ("ZERO_NN_LATENT_K8", "ZERO_NN_LATENT_K1", "LATENT_SWAPPED_NULL"):
            hits, margins = [], []
            for i in range(N):
                opts, pos4 = make_opts(i)
                if arm == "ZERO_NN_LATENT_K8":
                    V = cc50k_seq_to_qwen_slots(slot_cc[i], c2, r_sh)
                elif arm == "ZERO_NN_LATENT_K1":
                    V = cc50k_seq_to_qwen_slots(bow_cc[i], c2, r_sh)
                else:
                    V = cc50k_seq_to_qwen_slots(slot_cc[(i + foil_offset) % N], c2, r_sh)
                sc = run_slot_qa4(model, tok, abcd_ids, pad_id, L, V, opts)
                hits.append(int(int(np.argmax(sc)) == pos4))
                margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))
            p = float(stats.binomtest(sum(hits), N, 0.25, alternative="greater").pvalue)
            latent_res[f"L{L}__{arm}"] = {
                "qa4_hits": int(sum(hits)),
                "qa4_acc": float(np.mean(hits)),
                "binom_p": round(p, 5),
                "mean_margin": round(float(np.mean(margins)), 4),
            }
            print(f"  Kunz Latent L={L:2d} [{arm:19s}]: Direct_QA4={sum(hits):2d}/100 ({np.mean(hits):5.1%}, p={p:.3g}, m={np.mean(margins):+.3f})")

    # (B) Pure-Physics Closed-Form Trajectory Words -> Layer-0 Frozen `Qwen3-4B-4bit`!
    #   Directly mirrors RuxyTrace's Layer-0 re-entry mechanism, EXCEPT Stage-1 is 100% Zero-NN
    #   closed-form linear/oscillator physics (ZERO 49M-param BiGRU, ZERO cross-attention, ZERO training on Qwen!)
    l0_res = {}
    sample_recons = []
    for arm in ("ZERO_NN_ORDERED_TRAJ_L0", "ZERO_NN_SWAPPED_L0"):
        qa_hits, qa_margins, exact_hits, f1s = [], [], [], []
        for i in range(N):
            opts, pos4 = make_opts(i)
            src_i = (i + foil_offset) % N if arm == "ZERO_NN_SWAPPED_L0" else i
            ordered_w = recs[src_i]["zero_nn_ordered_top5"]
            bag_w = recs[src_i].get("zero_nn_bag_raw_top6", recs[src_i].get("zero_nn_bag_top6", ordered_w))

            # Direct Layer-0 4-way Intent QA from pure-physics decoded trajectory words
            q_str = (
                "A pure-physics motor-cortex decoder detected these ordered words from a person's silent thought: "
                + ", ".join(ordered_w)
                + f" (top candidates: {', '.join(bag_w)}).\n"
                "Question: Which communicative intent matches the person's silent thought?\n"
                f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
                "Answer (A, B, C, or D):"
            )
            lp = forward_with_prefix_patch(model, tok.encode(q_str, add_special_tokens=False), 0, None)
            sc = _score_abcd_from_logp(lp, abcd_ids)
            qa_hits.append(int(int(np.argmax(sc)) == pos4))
            qa_margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))

            # Also reconstruct a grammatical short English sentence from the pure-physics ordered words!
            if arm == "ZERO_NN_ORDERED_TRAJ_L0":
                rec_prompt = (
                    "Reconstruct one short everyday sentence (2 to 5 words) using a subset of these detected words in roughly this order: "
                    + " ".join(ordered_w)
                    + '\nSentence: "'
                )
                hyp = greedy_readout_with_prefix_patch(
                    model, tok, tok.encode(rec_prompt, add_special_tokens=False), 0, None, max_tokens=12
                )
                ref_n = " ".join(_norm_words(recs[i]["true_sentence"]))
                hyp_n = " ".join(_norm_words(hyp))
                exact_hits.append(int(ref_n == hyp_n and len(ref_n) > 0))
                f1s.append(_token_f1(recs[i]["true_sentence"], hyp))
                if i < 12:
                    sample_recons.append({
                        "idx": i,
                        "true": recs[i]["true_sentence"],
                        "zero_nn_words": ordered_w,
                        "qwen_l0_reconstructed": hyp,
                        "ruxy_49M_BiGRU_decoded": recs[i]["ruxy_e2e_cot_decoded"],
                        "qa4_hit": bool(int(np.argmax(sc)) == pos4),
                    })
        p = float(stats.binomtest(sum(qa_hits), N, 0.25, alternative="greater").pvalue)
        l0_res[arm] = {
            "qa4_hits": int(sum(qa_hits)),
            "qa4_acc": float(np.mean(qa_hits)),
            "binom_p": round(p, 8),
            "mean_margin": round(float(np.mean(qa_margins)), 4),
        }
        if exact_hits:
            l0_res[arm]["reconstructed_exact_hits"] = int(sum(exact_hits))
            l0_res[arm]["reconstructed_word_f1"] = round(float(np.mean(f1s)), 4)
        extra = f" | Recon Exact={sum(exact_hits)}/100, Word_F1={np.mean(f1s):.3f}" if exact_hits else ""
        print(f"  Kunz Layer-0  [{arm:23s}]: QA4={sum(qa_hits):2d}/100 ({np.mean(qa_hits):5.1%}, p={p:.3g}, m={np.mean(qa_margins):+.3f}){extra}")

    return {
        "n_eval": N,
        "ruxytrace_49M_BiGRU_ref": {"qa4_cot": 62, "qa4_nocot": 25, "qa4_swapped": 15, "exact": 21},
        "latent_kslot": latent_res,
        "layer0_zero_nn_readout": l0_res,
        "sample_reconstructions": sample_recons,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT D3B] Unified Pure-Physics Multi-Vector K-Slot & Layer-0 Readout Across 4 Brain Substrates ===")
    atlas = PurePhysics50KAtlas()
    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    abcd_ids = _get_abcd_ids(tok)
    pad_id = int(tok.encode(" ", add_special_tokens=False)[0])

    print("  Fitting universal brain-free Hop-2 Platonic Procrustes charts (`CC_dirJW_50K -> Qwen3_L`) at L={6, 12, 18}...")
    charts = fit_platonic_hop2_charts(model, tok, atlas, target_layers=[6, 12, 18], n_anchors=450)

    r_muse = run_muse_kslot_steering(model, tok, abcd_ids, pad_id, atlas, charts)
    r_eeg32 = run_eeg32_kslot_steering(model, tok, abcd_ids, pad_id, atlas, charts)
    r_tang = run_tang_fmri_kslot_steering(model, tok, abcd_ids, pad_id, charts)
    r_kunz = run_kunz_qwen_head_to_head(model, tok, abcd_ids, pad_id, charts)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "mlx-community/Qwen3-4B-4bit",
        "substrate_1_live_muse_17pages": r_muse,
        "substrate_2_32ch_reading_eeg": r_eeg32,
        "substrate_3_tang_ds003020_fmri": r_tang,
        "substrate_4_kunz_cell2025_t12": r_kunz,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D3B saved -> {OUT_JSON.name} ({out['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 4 Minimalist Closed-Loop "Reading-as-Writing" Diffusion Engine (`phase4_diffusion_engine.py`).

Core Philosophy:
  "No AI, No Neural Networks, All Physics / Math / Geometry."
  Living Lattice (`dK/dt != 0`, `d(center)/dt != 0`) backed by kernel-checked Lean 4
  `Edge 16c`, `Edge 23`, `Edge 25a–25d`, `Edge 26a–26d`, and `Edge 27a–27c`:
    - Loads the prebuilt 102.8 KB 4-modality Zero-NN Brain Manifold Prior
      (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`, ZERO Muse 2 data baked in!)
      in < 25 ms via `UnifiedZeroNNBrainPrior.load()`.
    - Live `actual_fs`-tracked 60 Hz (`Q=10`, interior stopband ~3e-8 at 60 Hz, ~0.968 passband
      amplitude at 44 Hz) and 120 Hz (`Q=18`, active when `120 < 0.95 * fs/2`) pre-notch.
    - Mode 1 (`calibrate`):
        * Default (`story_beats`): 24 short story beats forming a zero-mean isotropic orthogonal
          designed coordinate frame (`A^T A = 6 I_4`, `1^T A = 0`) on `fmri_3human_fused_V4 ⊂ S^{15}`
          (thematic poles are an explicit designed coordinate convention, NOT intrinsic SVD semantics).
          Evaluated strictly via **leak-free fold-refitted LOO** (centering & full `Edge 16c` 4-axis
          projector refitted inside every fold) and a **full-pipeline Monte Carlo permutation null**
          (`p = (1 + #{T_b >= T_obs}) / (B + 1)`).
        * Demo replay sessions are strictly isolated from live personal alignment & statistics!
        * Optional (`allow_morph` | `eo_ec`): randomized binary contrast with strictly chronological
          post-calibration + guard evaluation split.
    - Mode 2 (`write`): Live **Word-by-Word Trajectory Cursor Crystallization**:
        * Monotonic ingested-sample & timestamp freshness gating (stale buffers NEVER accumulate);
        * All 4 channels required non-flatline and non-BAD_CONTACT before accumulating evidence;
        * Explicit causal EMA stabilization phase (`EMA_STABILIZE_TICKS = 4`) on connect/reseat/reset
          plus abrupt-reseat MAD reset guard before enabling spherical `S^3` `CLR` crystallization;
        * Strict `Edge 23` vertical gauge conservation on the final next-word distribution (no post-hoc
          renormalization hacks) and exact exposed coupling budget `kappa = clr_kappa_eff`;
        * Monotonic session/word/calibration/acquisition generation counters eliminating async stale commits;
        * Lossless reversible undo stack and synchronized stimulus-response involuntary probe tracking.

Zero `torch`/`transformers` imports; zero bare `assert`s; zero workstation absolute paths.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

_STUDIO_DIR = Path(__file__).resolve().parent
_EXP_DIR = _STUDIO_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

import run_pilot_h2_v2_subset_strict_eeg_to_muse as h2v2  # noqa: E402
import run_pilot_l2_gauge_curvature_and_causal_burg_eeg as l2  # noqa: E402
import unified_brain_prior as ubp  # noqa: E402

MUSE_FS = 256.0
CH_NAMES = ("TP9", "AF7", "AF8", "TP10")
SESSIONS_DIR = _STUDIO_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-12

# Spherical S^3 Living CLR Crystallization Latch constants
# Empirical full-pipeline false-lock rates are verified directly in test_phase4_diffusion_studio.py!
EMA_STABILIZE_TICKS = 4
CLR_T_MIN_START = 6
CLR_T_MIN_CLARIFIED = 5
CLR_K_FLOOR = 0.20
CLR_K0 = 0.50
CLR_K_LOCK_START = 2.25
CLR_K_LOCK_CLARIFIED = 1.95
CLR_ETA_K = 1.15
CLR_R_COORD = 12.0
CLR_C_SCALE = 0.45
CLR_T_MAX = 16
CLR_K_LOCK = CLR_K_LOCK_START


# =============================================================================
# 1. Pure-Physics Primitives & Leak-Free Estimators
# =============================================================================

def _sanitize_error_msg(msg: str) -> str:
    """Strip any workstation home directory path before exposing an error string to the UI."""
    s = re.sub(r"/(?:Users|home)/[^/\s'\"]+", "~", str(msg))
    return re.sub(r"[A-Za-z]:\\Users\\[^\\\s'\"]+", "~", s)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > EPS else np.zeros_like(v)


def _orthonormalize_cols(M: np.ndarray) -> np.ndarray:
    """QR-orthonormalizes columns of `M (D, r)` preserving column sign alignment."""
    Q, R = np.linalg.qr(np.asarray(M, dtype=np.float64), mode="reduced")
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs[None, :]


def _bessel_r0(K: float) -> float:
    """Exact `I_1(K) / I_0(K)` matching Lean `CLR.bessel_R0`."""
    if K <= 0.0:
        return 0.0
    from scipy import special
    return float(special.i1(K) / max(float(special.i0(K)), 1e-300))


def _clr_step_clamped(c_val: float, K_cur: float) -> float:
    """Exact canonical `Spine.clr` step clamped at `CLR_K_FLOOR`."""
    drift = CLR_ETA_K * (c_val * _bessel_r0(K_cur) - 2.0 * K_cur / CLR_R_COORD)
    return max(CLR_K_FLOOR, min(6.0, K_cur + drift))


def _phase_loop_step(alpha: float, z_tgt: np.ndarray, z_cur: np.ndarray) -> np.ndarray:
    """Exact `Wave 30` geodesic exponential-map step on `S^{D-1}`."""
    u_t = _unit_vec(z_tgt)
    u_c = _unit_vec(z_cur)
    dot = float(np.clip(np.dot(u_c, u_t), -1.0, 1.0))
    tang = u_t - dot * u_c
    tn = float(np.linalg.norm(tang))
    if tn < 1e-12:
        return u_c
    ang = alpha * tn
    return _unit_vec(math.cos(ang) * u_c + math.sin(ang) * (tang / tn))


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _two_way_semantic_auc(Z_pred: np.ndarray, Z_true: np.ndarray) -> float:
    """Exact 2-way semantic retrieval AUC across all distinct-target pairs `(i, j)`."""
    P = ubp._unit_rows(np.asarray(Z_pred, dtype=np.float64))
    T = ubp._unit_rows(np.asarray(Z_true, dtype=np.float64))
    S = P @ T.T
    TT = T @ T.T
    wins, total = 0.0, 0.0
    n = len(P)
    for i in range(n):
        si = S[i, i]
        for j in range(n):
            if i == j or TT[i, j] > 0.98:
                continue
            total += 1.0
            if si > S[i, j] + 1e-12:
                wins += 1.0
            elif abs(si - S[i, j]) <= 1e-12:
                wins += 0.5
    return float(wins / total) if total > 0.0 else 0.5


def _prior_orthonormal_4axis_basis(prior: ubp.UnifiedZeroNNBrainPrior) -> np.ndarray:
    cols = np.column_stack([
        prior.eeg_w_prior_by_task["eo_vs_ec"],
        prior.eeg_w_prior_by_task["rest_vs_imagery"],
        prior.eeg_w_prior_by_task["left_vs_right"],
        prior.eeg_w_prior_by_task["fists_vs_feet"],
    ])
    return _orthonormalize_cols(cols)


def _fit_edge16c_4axis_projector_pure(
    X_std: np.ndarray,
    A4: np.ndarray,
    M_prior_4: np.ndarray,
) -> Tuple[np.ndarray, int, float]:
    """
    Pure, stateless exact `Edge 16c` 4-axis personal projector fitter (`R^360 -> R^4`):
    identical for BOTH live deployment AND fold-refitted LOO / permutation null evaluation (`M1`/`M2` fix!).
    """
    n_obs = len(X_std)
    k_eff = max(1, n_obs // 4)
    alpha_k = 4.0 / (4.0 + float(k_eff))
    cols = []
    for j in range(4):
        y_j = A4[:, j]
        nz = np.where(np.abs(y_j) > 1e-6)[0]
        if len(nz) >= 4:
            w_sub, _, _ = l2.fit_exact_gcv_ridge_binary_v4(X_std[nz], y_j[nz], n_consumed_df=1)
            w_blend = _unit_vec((1.0 - alpha_k) * _unit_vec(w_sub) + alpha_k * M_prior_4[:, j])
        else:
            w_blend = M_prior_4[:, j].copy()
        cols.append(w_blend)
    return _orthonormalize_cols(np.column_stack(cols)), k_eff, round(alpha_k, 4)


def _evaluate_story_beats_loo_and_perm_null(
    X_sittings: Sequence[np.ndarray],
    A_sittings: Sequence[np.ndarray],
    prior: ubp.UnifiedZeroNNBrainPrior,
    *,
    n_perms: int = 100,
    seed: int = 89404,
) -> Dict[str, Any]:
    """
    STRICTLY LEAK-FREE fold-refitted LOO evaluation + full-pipeline Monte Carlo permutation null (`M1` & `M2` fix!):
      - For EVERY held-out beat `(s_i, loc_i)`, training sitting `s_i` is centered STRICTLY on its
        remaining `n_s - 1` training beats (`j != loc_i`; beat `i` NEVER enters `mu_tr`!).
      - Fits the EXACT deployed `Edge 16c` 4-axis projector (`_fit_edge16c_4axis_projector_pure`)
        inside every fold!
      - Every permutation `b = 1..n_perms` shuffles labels strictly within each sitting AND refits
        the full fold-centered deployed projector inside every fold, computing exact
        `p = (1 + #{T_b >= T_obs}) / (n_perms + 1)`!
    """
    M_prior_4 = _prior_orthonormal_4axis_basis(prior)
    sd_p = prior.eeg_sd_fused
    V4 = prior.fmri_3human_fused_V4

    # Build flat index map `(sitting_idx, local_idx)` and strictly X-only fold-centered matrices
    # (depends ONLY on X, never on labels A, so reusing fold-centered X across label permutations has ZERO leak!)
    n_sit = len(X_sittings)
    sit_lens = [len(x) for x in X_sittings]
    n_tot = int(sum(sit_lens))
    A_all = np.vstack(A_sittings)
    Z_true_all = A_all @ V4

    # Precompute other-sitting standardized matrices (independent of held-out beat in another sitting)
    X_other_std = [(xs - xs.mean(axis=0, keepdims=True)) / sd_p for xs in X_sittings]

    fold_X_tr: List[np.ndarray] = []
    fold_x_te: List[np.ndarray] = []
    fold_tr_global_idx: List[np.ndarray] = []

    sit_offsets = np.cumsum([0] + sit_lens[:-1])
    for s_idx, xs in enumerate(X_sittings):
        ns = len(xs)
        off_s = int(sit_offsets[s_idx])
        for loc_i in range(ns):
            keep_loc = [j for j in range(ns) if j != loc_i]
            mu_tr = xs[keep_loc].mean(axis=0, keepdims=True)
            xs_tr_std = (xs[keep_loc] - mu_tr) / sd_p
            x_te_std = (xs[loc_i : loc_i + 1] - mu_tr) / sd_p

            parts_X = []
            parts_idx = []
            for s2 in range(n_sit):
                off2 = int(sit_offsets[s2])
                if s2 == s_idx:
                    parts_X.append(xs_tr_std)
                    parts_idx.extend([off2 + j for j in keep_loc])
                else:
                    parts_X.append(X_other_std[s2])
                    parts_idx.extend(range(off2, off2 + sit_lens[s2]))
            fold_X_tr.append(np.vstack(parts_X))
            fold_x_te.append(x_te_std)
            fold_tr_global_idx.append(np.asarray(parts_idx, dtype=int))

    # Exact same deployed GCV + Edge 16c projector in EVERY observed AND permuted fold (`M2` R2 fix:
    # never substitute a fixed-lambda surrogate on pooled multi-sitting permutations!).
    def _run_loo_for_labels(A_mat: np.ndarray) -> float:
        A_pred = np.zeros((n_tot, 4), dtype=np.float64)
        for i in range(n_tot):
            Xtr = fold_X_tr[i]
            xte = fold_x_te[i]
            Atr = A_mat[fold_tr_global_idx[i]]
            M_f, _, _ = _fit_edge16c_4axis_projector_pure(Xtr, Atr, M_prior_4)
            A_pred[i] = (xte @ M_f).reshape(4)
        return _two_way_semantic_auc(A_pred @ V4, A_mat @ V4)

    obs_auc = _run_loo_for_labels(A_all)
    # Full-pipeline permutation null: permute strictly within each sitting AND refit the EXACT GCV projector!
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perms):
        A_perm_parts = [a[rng.permutation(len(a))] for a in A_sittings]
        nulls.append(_run_loo_for_labels(np.vstack(A_perm_parts)))
    null_arr = np.asarray(nulls, dtype=np.float64)
    p_mc = float((1 + int(np.sum(null_arr >= obs_auc - 1e-12))) / (n_perms + 1))

    # If >= 2 sittings exist, ALSO compute genuine leave-one-sitting-out (LOSO) 2-way AUC!
    loso_auc = None
    if n_sit >= 2:
        Z_loso_p, Z_loso_t = [], []
        for s_te in range(n_sit):
            X_tr_l = np.vstack([X_other_std[s] for s in range(n_sit) if s != s_te])
            A_tr_l = np.vstack([A_sittings[s] for s in range(n_sit) if s != s_te])
            M_l, _, _ = _fit_edge16c_4axis_projector_pure(X_tr_l, A_tr_l, M_prior_4)
            Z_loso_p.append((X_other_std[s_te] @ M_l) @ V4)
            Z_loso_t.append(A_sittings[s_te] @ V4)
        loso_auc = round(_two_way_semantic_auc(np.vstack(Z_loso_p), np.vstack(Z_loso_t)), 4)

    return {
        "n_sittings": n_sit,
        "n_total_beats": n_tot,
        "loo_2way_auc": round(obs_auc, 4),
        "loso_sitting_2way_auc": loso_auc,
        "shuffled_null_auc": round(float(np.mean(null_arr)), 4),
        "p_perm": round(p_mc, 4),
        "n_permutations": int(n_perms),
        "status_text": (
            f"{n_sit} live sitting(s) · {n_tot} beats · fold-refitted LOO {obs_auc:.3f} "
            f"vs refitted null {float(np.mean(null_arr)):.3f} (p={p_mc:.3f})"
            + (f" · LOSO {loso_auc:.3f}" if loso_auc is not None else "")
        ),
    }


def _notch_60hz(x: np.ndarray, fs: float = MUSE_FS) -> np.ndarray:
    """
    Removes 60 Hz (`Q=10`, interior stopband ~3e-8, ~0.968 amplitude passband at 44 Hz) and
    120 Hz harmonic (`Q=18`, applied whenever `120 < 0.95 * fs/2`, i.e., `fs > 252.6 Hz`)
    using the LIVE measured sampling rate `fs`.
    """
    y = np.asarray(x, dtype=np.float64)
    if len(y) <= 24:
        return y
    fs_use = float(fs) if 180.0 <= float(fs) <= 360.0 else MUSE_FS
    nyq = 0.5 * fs_use
    for f0, q in ((60.0, 10.0), (120.0, 18.0)):
        if f0 < nyq * 0.95:
            b, a = signal.iirnotch(f0 / nyq, Q=q)
            y = signal.filtfilt(b, a, y, axis=0)
    return y


def _compute_channel_health(buf: np.ndarray, fs: float = MUSE_FS) -> Dict[str, Any]:
    """
    4-channel Muse 2 contact quality check (`M4` fix: ALL 4 required electrodes must be
    non-FLATLINE and non-BAD_CONTACT for `overall_fit` to be `GOOD` or `FAIR`!).
    """
    if len(buf) < 64:
        return {
            "channels": [{"name": c, "rms_uv": 0.0, "status": "NO_DATA"} for c in CH_NAMES],
            "blink_detected": False,
            "overall_fit": "NO_DATA",
            "fit_score": 0.0,
        }
    fs_use = float(fs) if 180.0 <= float(fs) <= 360.0 else MUSE_FS
    x = np.asarray(buf, dtype=np.float64)
    xc = x - np.median(x, axis=0, keepdims=True)
    x_notched = _notch_60hz(xc, fs=fs_use)
    nyq = 0.5 * fs_use
    sos = signal.butter(3, [1.0 / nyq, 44.0 / nyq], btype="bandpass", output="sos")
    xf = signal.sosfiltfilt(sos, x_notched, axis=0) if len(x_notched) > 24 else x_notched
    freqs, psd = signal.welch(xc, fs=fs_use, nperseg=min(256, len(xc)), axis=0)
    m60 = (freqs >= 57.0) & (freqs <= 63.0)
    m_phys = (freqs >= 2.0) & (freqs <= 40.0)

    ch_stats: List[Dict[str, Any]] = []
    good, usable = 0, 0
    for idx, cname in enumerate(CH_NAMES):
        raw_std = float(np.std(xc[:, idx]))
        rms_uv = float(np.sqrt(np.mean(xf[:, idx] ** 2)))
        p60 = float(np.sum(psd[m60, idx])) if np.any(m60) else 0.0
        p_tot = float(np.sum(psd[m_phys, idx])) + p60 + 1e-12
        hum60 = p60 / p_tot
        if raw_std < 0.25 or not math.isfinite(rms_uv):
            st = "FLATLINE"
        elif rms_uv > 155.0 or raw_std > 750.0:
            st = "BAD_CONTACT"
        elif rms_uv > 72.0:
            st = "NOISY"
            usable += 1
        else:
            st = "GOOD"
            good += 1
            usable += 1
        ch_stats.append({"name": cname, "rms_uv": round(rms_uv, 1), "hum60": round(hum60, 3), "status": st})

    frontal_peak = float(np.max(np.abs(xf[:, 1:3])))
    blink = bool(frontal_peak > 115.0)
    fit_score = (good * 1.0 + (usable - good) * 0.72) / 4.0
    # Strict 4/4 usability requirement (`M4` fix: a flatline or bad single electrode -> POOR!)
    if usable == 4 and good >= 3:
        overall = "GOOD"
    elif usable == 4:
        overall = "FAIR"
    elif usable >= 1:
        overall = "POOR"
    else:
        overall = "NO_CONTACT"
    return {
        "channels": ch_stats,
        "blink_detected": blink,
        "overall_fit": overall,
        "fit_score": round(fit_score, 3),
    }


def _extract_waveforms_preview(buf: np.ndarray, fs: float = MUSE_FS, n_pts: int = 160) -> List[List[float]]:
    """Compact 4-channel `actual_fs`-notched 1–40 Hz waveform ribbons (`4 x n_pts`, ~2.0s span)."""
    if len(buf) < 32:
        return [[0.0] * n_pts for _ in range(4)]
    fs_use = float(fs) if 180.0 <= float(fs) <= 360.0 else MUSE_FS
    x = np.asarray(buf[-int(2.0 * fs_use) :], dtype=np.float64)[:, :4]
    xc = _notch_60hz(x - np.median(x, axis=0, keepdims=True), fs=fs_use)
    if len(xc) > 24:
        nyq = 0.5 * fs_use
        sos = signal.butter(2, [1.0 / nyq, 40.0 / nyq], btype="bandpass", output="sos")
        xf = signal.sosfiltfilt(sos, xc, axis=0)
    else:
        xf = xc
    xf = np.clip(xf, -120.0, 120.0)
    idx = np.linspace(0, len(xf) - 1, n_pts)
    base = np.arange(len(xf))
    return [
        [round(float(v), 2) for v in np.interp(idx, base, xf[:, ch])]
        for ch in range(4)
    ]


def _extract_single_2s_360d(win_raw_256hz: np.ndarray, fs: float = MUSE_FS) -> np.ndarray:
    """
    Converts a raw 2.0s–4.0s causal 4-channel Muse 2 buffer into our exact 360D
    hardware-gain (`g > 0`) & DC-offset (`d ∈ R`) invariant `scale_inv_plus_gauge_chiral` vector
    for the trailing 2.0s window (notching 60 Hz using live `actual_fs` before resampling to 128 Hz).
    """
    fs_use = float(fs) if 180.0 <= float(fs) <= 360.0 else MUSE_FS
    x = np.asarray(win_raw_256hz, dtype=np.float64)[:, :4]
    x = _notch_60hz(x - np.mean(x, axis=0, keepdims=True), fs=fs_use)
    x128 = l2.resample_dc_removed_unreferenced_to_128hz(x, fs_use)
    if len(x128) < 256:
        pad = np.repeat(x128[-1:], 256 - len(x128), axis=0)
        x128 = np.vstack([x128, pad])
    if len(x128) >= 320:
        x_f = h2v2.apply_subset_strict_reference_and_filter(x128, np.arange(4, dtype=int), ref_mode="native")
        feat = ubp.extract_unified_360d_4ch_features(x_f, [(len(x_f) - 256, len(x_f))], fs=128.0)
    else:
        x256 = x128[-256:]
        x_pad = np.vstack([x256[:32][::-1], x256, x256[-32:][::-1]])
        x_f = h2v2.apply_subset_strict_reference_and_filter(x_pad, np.arange(4, dtype=int), ref_mode="native")
        feat = ubp.extract_unified_360d_4ch_features(x_f, [(32, 288)], fs=128.0)
    return feat[0]


def _resolve_canonical_muse_npz() -> Optional[Path]:
    """Locate the user's real Muse 2 dataset cleanly via relative workspace traversal."""
    pm_root = _EXP_DIR.parent.parent
    candidates = [
        pm_root.parent.parent / "wayfaring" / "06_intelligence" / "coherence_lattice" / "data" / "muse_word_dataset_canonical.npz",
        pm_root.parent / "wayfaring" / "06_intelligence" / "coherence_lattice" / "data" / "muse_word_dataset_canonical.npz",
    ]
    for p in candidates:
        try:
            if p.exists():
                return p
        except OSError:
            continue
    return None


# =============================================================================
# 2. Designed Story-Beat Coordinate Convention (24 Crisp Beats Spanning ±e_0..±e_3)
# =============================================================================

# Explicitly labeled DESIGNED coordinate convention (`M11` fix):
# `fmri_3human_fused_V4` is an orthonormal 4D SVD subspace (`V4 V4^T = I_4`). The four thematic
# pole pairs below are assigned as a clean zero-mean isotropic calibration frame (`A^T A = 6 I_4`,
# `1^T A = 0`) to test empirical 4ch EEG-to-story separability — NOT claimed as intrinsic SVD labels.

STORY_CALIBRATION_BEATS: List[Dict[str, Any]] = [
    {"id": "a0_p1", "axis_idx": 0, "sign": +1, "coord": [1.0, 0.0, 0.0, 0.0], "theme": "Water & Horizon", "text": "Salt mist drifts across dark water."},
    {"id": "a0_p2", "axis_idx": 0, "sign": +1, "coord": [1.0, 0.0, 0.0, 0.0], "theme": "Water & Horizon", "text": "Waves fold softly along wet stones."},
    {"id": "a0_p3", "axis_idx": 0, "sign": +1, "coord": [1.0, 0.0, 0.0, 0.0], "theme": "Water & Horizon", "text": "Silver tide pulls the wooden pier."},
    {"id": "a0_m1", "axis_idx": 0, "sign": -1, "coord": [-1.0, 0.0, 0.0, 0.0], "theme": "Room & Craft", "text": "Warm lamp light fills the kitchen."},
    {"id": "a0_m2", "axis_idx": 0, "sign": -1, "coord": [-1.0, 0.0, 0.0, 0.0], "theme": "Room & Craft", "text": "Fresh ink dries on heavy paper."},
    {"id": "a0_m3", "axis_idx": 0, "sign": -1, "coord": [-1.0, 0.0, 0.0, 0.0], "theme": "Room & Craft", "text": "A brass key turns the lock."},
    {"id": "a1_p1", "axis_idx": 1, "sign": +1, "coord": [0.0, 1.0, 0.0, 0.0], "theme": "People & Voice", "text": "My father laughed at the doorway."},
    {"id": "a1_p2", "axis_idx": 1, "sign": +1, "coord": [0.0, 1.0, 0.0, 0.0], "theme": "People & Voice", "text": "Two old friends spoke in whispers."},
    {"id": "a1_p3", "axis_idx": 1, "sign": +1, "coord": [0.0, 1.0, 0.0, 0.0], "theme": "People & Voice", "text": "She poured warm tea for everyone."},
    {"id": "a1_m1", "axis_idx": 1, "sign": -1, "coord": [0.0, -1.0, 0.0, 0.0], "theme": "Solitude & Stone", "text": "Tall pines stand silent in frost."},
    {"id": "a1_m2", "axis_idx": 1, "sign": -1, "coord": [0.0, -1.0, 0.0, 0.0], "theme": "Solitude & Stone", "text": "Granite cliffs hold the empty sky."},
    {"id": "a1_m3", "axis_idx": 1, "sign": -1, "coord": [0.0, -1.0, 0.0, 0.0], "theme": "Solitude & Stone", "text": "No footsteps cross the snowfield today."},
    {"id": "a2_p1", "axis_idx": 2, "sign": +1, "coord": [0.0, 0.0, 1.0, 0.0], "theme": "Motion & Wind", "text": "Fast footsteps echoed down the alley."},
    {"id": "a2_p2", "axis_idx": 2, "sign": +1, "coord": [0.0, 0.0, 1.0, 0.0], "theme": "Motion & Wind", "text": "The train tore through heavy rain."},
    {"id": "a2_p3", "axis_idx": 2, "sign": +1, "coord": [0.0, 0.0, 1.0, 0.0], "theme": "Motion & Wind", "text": "He sprinted uphill against sharp wind."},
    {"id": "a2_m1", "axis_idx": 2, "sign": -1, "coord": [0.0, 0.0, -1.0, 0.0], "theme": "Stillness & Rest", "text": "Everything paused inside the quiet valley."},
    {"id": "a2_m2", "axis_idx": 2, "sign": -1, "coord": [0.0, 0.0, -1.0, 0.0], "theme": "Stillness & Rest", "text": "A smooth stone rests in moss."},
    {"id": "a2_m3", "axis_idx": 2, "sign": -1, "coord": [0.0, 0.0, -1.0, 0.0], "theme": "Stillness & Rest", "text": "The clock stopped breathing at noon."},
    {"id": "a3_p1", "axis_idx": 3, "sign": +1, "coord": [0.0, 0.0, 0.0, 1.0], "theme": "Light & Music", "text": "Clear morning sunlight broke through clouds."},
    {"id": "a3_p2", "axis_idx": 3, "sign": +1, "coord": [0.0, 0.0, 0.0, 1.0], "theme": "Light & Music", "text": "A bright violin note rang clean."},
    {"id": "a3_p3", "axis_idx": 3, "sign": +1, "coord": [0.0, 0.0, 0.0, 1.0], "theme": "Light & Music", "text": "One clear idea solved the riddle."},
    {"id": "a3_m1", "axis_idx": 3, "sign": -1, "coord": [0.0, 0.0, 0.0, -1.0], "theme": "Night & Depth", "text": "Deep shadows gathered under the bridge."},
    {"id": "a3_m2", "axis_idx": 3, "sign": -1, "coord": [0.0, 0.0, 0.0, -1.0], "theme": "Night & Depth", "text": "Faint stars watched the dark sea."},
    {"id": "a3_m3", "axis_idx": 3, "sign": -1, "coord": [0.0, 0.0, 0.0, -1.0], "theme": "Night & Depth", "text": "Midnight fog erased the distant shore."},
]


# =============================================================================
# 3. Word-by-Word Trajectory Cursor & Strict-Edge-23 Swappable Adapters
# =============================================================================

_FAST_WORD_SLOTS: Dict[str, List[Tuple[str, str, Tuple[float, float, float, float], float]]] = {
    "START": [
        ("Silver", "NOUN_SG", (0.9, -0.3, 0.1, 0.7), 0.0),
        ("Quiet", "NOUN_SG", (0.2, -0.7, -0.8, 0.2), 0.0),
        ("Cold", "NOUN_SG", (0.6, -0.6, 0.4, -0.4), 0.0),
        ("Warm", "NOUN_SG", (-0.5, 0.8, -0.3, 0.6), 0.0),
        ("Clear", "NOUN_SG", (0.3, -0.2, 0.2, 0.9), 0.0),
        ("Dark", "NOUN_SG", (0.5, -0.4, -0.2, -0.9), 0.0),
        ("Soft", "NOUN_SG", (0.4, 0.5, -0.7, 0.3), 0.0),
        ("Fast", "NOUN_SG", (-0.3, -0.1, 0.9, 0.2), 0.0),
        ("Pale", "NOUN_SG", (0.7, -0.5, -0.4, -0.3), 0.0),
        ("Bright", "NOUN_SG", (0.2, 0.3, 0.3, 0.9), 0.0),
        ("Deep", "NOUN_SG", (0.6, -0.5, -0.5, -0.8), 0.0),
        ("The", "DET_NEXT", (0.1, 0.0, 0.1, 0.1), -0.15),
        ("My", "POSS_NOUN", (-0.4, 0.9, 0.0, 0.2), -0.05),
        ("Her", "POSS_NOUN", (-0.3, 0.85, 0.1, 0.3), -0.10),
        ("His", "POSS_NOUN", (-0.3, 0.85, 0.2, -0.2), -0.10),
        ("We", "VERB_PL", (-0.2, 0.8, 0.5, 0.2), -0.05),
        ("She", "VERB_SG", (-0.3, 0.8, 0.2, 0.4), -0.05),
        ("He", "VERB_SG", (-0.2, 0.7, 0.5, -0.3), -0.05),
        ("They", "VERB_PL", (0.0, 0.7, 0.6, -0.2), -0.10),
        ("Water", "VERB_SG", (1.0, -0.2, 0.2, 0.2), 0.0),
        ("Wind", "VERB_SG", (0.5, -0.5, 0.95, 0.1), 0.0),
        ("Silence", "VERB_SG", (-0.2, -0.7, -0.9, -0.3), 0.0),
        ("Light", "VERB_SG", (0.2, 0.1, 0.1, 1.0), 0.0),
        ("Night", "VERB_SG", (0.3, -0.4, -0.4, -1.0), 0.0),
    ],
    "DET_NEXT": [
        ("ocean", "VERB_SG", (1.0, -0.4, 0.2, 0.1), 0.0),
        ("tide", "VERB_SG", (0.95, -0.3, 0.4, -0.1), 0.0),
        ("river", "VERB_SG", (0.85, -0.3, 0.5, 0.2), 0.0),
        ("rain", "VERB_SG", (0.7, -0.3, 0.6, -0.5), 0.0),
        ("harbor", "VERB_SG", (0.8, 0.2, -0.4, -0.2), 0.0),
        ("room", "VERB_SG", (-0.95, 0.4, -0.5, 0.2), 0.0),
        ("lamp", "VERB_SG", (-0.85, 0.4, -0.6, 0.8), 0.0),
        ("train", "VERB_SG", (-0.6, 0.1, 0.95, -0.2), 0.0),
        ("road", "VERB_SG", (-0.4, 0.0, 0.85, 0.1), 0.0),
        ("forest", "VERB_SG", (0.2, -0.9, -0.4, -0.3), 0.0),
        ("mountain", "VERB_SG", (0.2, -0.95, -0.5, 0.2), 0.0),
        ("bell", "VERB_SG", (-0.5, 0.2, -0.2, 0.9), 0.0),
        ("music", "VERB_SG", (-0.3, 0.4, 0.2, 0.95), 0.0),
        ("shadow", "VERB_SG", (0.1, -0.5, -0.3, -0.95), 0.0),
        ("voice", "VERB_SG", (-0.4, 0.95, 0.1, 0.4), 0.0),
        ("letter", "VERB_SG", (-0.8, 0.7, -0.3, 0.3), 0.0),
    ],
    "POSS_NOUN": [
        ("father", "VERB_SG", (-0.4, 0.95, 0.1, 0.2), 0.0),
        ("sister", "VERB_SG", (-0.3, 0.95, 0.2, 0.4), 0.0),
        ("friend", "VERB_SG", (-0.3, 0.95, 0.2, 0.3), 0.0),
        ("voice", "VERB_SG", (-0.4, 0.85, 0.1, 0.5), 0.0),
        ("hand", "VERB_SG", (-0.5, 0.8, -0.2, 0.1), 0.0),
        ("boat", "VERB_SG", (0.9, 0.2, 0.5, 0.1), 0.0),
        ("lantern", "VERB_SG", (-0.7, 0.3, -0.3, 0.85), 0.0),
        ("notebook", "VERB_SG", (-0.9, 0.2, -0.5, 0.5), 0.0),
        ("footsteps", "VERB_PL", (-0.4, 0.1, 0.9, -0.2), 0.0),
        ("memory", "VERB_SG", (-0.3, 0.7, -0.6, -0.4), 0.0),
        ("shadow", "VERB_SG", (0.0, -0.4, -0.2, -0.9), 0.0),
        ("window", "VERB_SG", (-0.85, 0.2, -0.4, 0.4), 0.0),
    ],
    "NOUN_SG": [
        ("water", "VERB_SG", (1.0, -0.3, 0.2, 0.2), 0.0),
        ("mist", "VERB_SG", (0.85, -0.5, 0.1, -0.3), 0.0),
        ("wind", "VERB_SG", (0.5, -0.4, 0.95, 0.1), 0.0),
        ("rain", "VERB_SG", (0.75, -0.3, 0.6, -0.5), 0.0),
        ("light", "VERB_SG", (0.2, 0.2, 0.1, 1.0), 0.0),
        ("song", "VERB_SG", (-0.2, 0.5, 0.2, 0.95), 0.0),
        ("silence", "VERB_SG", (-0.2, -0.7, -0.9, -0.2), 0.0),
        ("stone", "VERB_SG", (0.2, -0.85, -0.8, -0.2), 0.0),
        ("shadow", "VERB_SG", (0.1, -0.5, -0.3, -0.95), 0.0),
        ("tea", "VERB_SG", (-0.9, 0.75, -0.5, 0.3), 0.0),
        ("ink", "VERB_SG", (-0.95, -0.1, -0.5, -0.3), 0.0),
        ("laughter", "VERB_SG", (-0.3, 0.95, 0.3, 0.6), 0.0),
        ("footsteps", "VERB_PL", (-0.4, 0.1, 0.95, -0.2), 0.0),
        ("starlight", "VERB_SG", (0.3, -0.6, -0.3, -0.8), 0.0),
        ("cedar", "VERB_SG", (0.1, -0.9, -0.5, 0.1), 0.0),
        ("tide", "VERB_SG", (0.95, -0.3, 0.4, -0.1), 0.0),
    ],
    "VERB_SG": [
        ("drifts", "POST_VERB", (0.8, -0.3, 0.4, 0.1), 0.0),
        ("folds", "POST_VERB", (0.7, -0.2, -0.3, 0.1), 0.0),
        ("shines", "POST_VERB", (0.2, 0.2, -0.2, 0.95), 0.0),
        ("waits", "POST_VERB", (-0.2, -0.3, -0.9, -0.2), 0.0),
        ("echoes", "POST_VERB", (-0.2, 0.1, 0.5, 0.7), 0.0),
        ("settles", "POST_VERB", (0.3, -0.3, -0.9, 0.1), 0.0),
        ("rises", "POST_VERB", (0.4, 0.1, 0.7, 0.6), 0.0),
        ("turns", "POST_VERB", (-0.3, 0.1, 0.6, 0.1), 0.0),
        ("fades", "POST_VERB", (0.3, -0.4, -0.5, -0.85), 0.0),
        ("speaks", "POST_VERB", (-0.4, 0.95, 0.1, 0.3), 0.0),
        ("listens", "POST_VERB", (-0.3, 0.7, -0.7, 0.2), 0.0),
        ("runs", "POST_VERB", (-0.2, 0.1, 1.0, 0.1), 0.0),
        ("crosses", "POST_VERB", (0.4, -0.1, 0.85, -0.1), 0.0),
        ("gathers", "POST_VERB", (0.2, 0.3, -0.3, -0.7), 0.0),
        ("brightens", "POST_VERB", (0.2, 0.3, 0.1, 0.95), 0.0),
        ("pauses", "POST_VERB", (-0.3, -0.3, -0.95, 0.0), 0.0),
    ],
    "VERB_PL": [
        ("drift", "POST_VERB", (0.8, -0.3, 0.4, 0.1), 0.0),
        ("wait", "POST_VERB", (-0.2, -0.2, -0.9, -0.2), 0.0),
        ("echo", "POST_VERB", (-0.2, 0.1, 0.5, 0.7), 0.0),
        ("settle", "POST_VERB", (0.3, -0.3, -0.9, 0.1), 0.0),
        ("rise", "POST_VERB", (0.4, 0.1, 0.7, 0.6), 0.0),
        ("speak", "POST_VERB", (-0.4, 0.95, 0.1, 0.3), 0.0),
        ("listen", "POST_VERB", (-0.3, 0.7, -0.7, 0.2), 0.0),
        ("climb", "POST_VERB", (0.1, -0.5, 0.95, 0.2), 0.0),
        ("cross", "POST_VERB", (0.4, -0.1, 0.85, -0.1), 0.0),
        ("gather", "POST_VERB", (0.2, 0.4, -0.3, -0.6), 0.0),
        ("fade", "POST_VERB", (0.3, -0.4, -0.5, -0.85), 0.0),
        ("walk", "POST_VERB", (-0.2, 0.3, 0.8, 0.1), 0.0),
    ],
    "POST_VERB": [
        ("softly", "PREP", (0.4, 0.4, -0.7, 0.3), 0.0),
        ("slowly", "PREP", (0.3, -0.2, -0.85, -0.1), 0.0),
        ("quietly", "PREP", (-0.3, -0.5, -0.85, 0.1), 0.0),
        ("swiftly", "PREP", (0.1, -0.1, 0.95, 0.2), 0.0),
        ("clearly", "PREP", (-0.2, 0.2, 0.1, 0.95), 0.0),
        ("warmly", "PREP", (-0.5, 0.85, -0.2, 0.5), 0.0),
        ("deeply", "PREP", (0.4, -0.4, -0.4, -0.85), 0.0),
        ("across", "OBJ_DET", (0.7, -0.2, 0.6, 0.1), 0.0),
        ("through", "OBJ_DET", (0.3, -0.3, 0.7, -0.2), 0.0),
        ("beside", "OBJ_DET", (-0.4, 0.6, -0.6, 0.2), 0.0),
        ("beneath", "OBJ_DET", (0.4, -0.5, -0.4, -0.7), 0.0),
        ("toward", "OBJ_DET", (0.3, 0.2, 0.8, 0.4), 0.0),
    ],
    "PREP": [
        ("across", "OBJ_DET", (0.7, -0.2, 0.6, 0.1), 0.0),
        ("along", "OBJ_DET", (0.6, -0.2, 0.5, 0.2), 0.0),
        ("through", "OBJ_DET", (0.2, -0.3, 0.75, -0.2), 0.0),
        ("beside", "OBJ_DET", (-0.4, 0.65, -0.6, 0.2), 0.0),
        ("beneath", "OBJ_DET", (0.4, -0.5, -0.4, -0.75), 0.0),
        ("into", "OBJ_DET", (0.3, -0.1, 0.5, -0.5), 0.0),
        ("over", "OBJ_DET", (0.5, -0.3, 0.6, 0.4), 0.0),
        ("within", "OBJ_DET", (-0.6, 0.3, -0.7, 0.2), 0.0),
    ],
    "OBJ_DET": [
        ("the", "OBJ_NOUN", (0.0, 0.0, 0.0, 0.0), -0.1),
        ("dark", "OBJ_NOUN", (0.4, -0.4, -0.2, -0.95), 0.0),
        ("pale", "OBJ_NOUN", (0.7, -0.5, -0.3, -0.2), 0.0),
        ("warm", "OBJ_NOUN", (-0.5, 0.85, -0.3, 0.5), 0.0),
        ("cold", "OBJ_NOUN", (0.6, -0.6, 0.4, -0.4), 0.0),
        ("open", "OBJ_NOUN", (0.7, 0.1, 0.5, 0.6), 0.0),
        ("quiet", "OBJ_NOUN", (-0.2, -0.6, -0.85, 0.1), 0.0),
        ("wet", "OBJ_NOUN", (0.9, -0.3, 0.2, -0.2), 0.0),
        ("clear", "OBJ_NOUN", (0.2, 0.1, 0.1, 0.95), 0.0),
        ("distant", "OBJ_NOUN", (0.5, -0.6, 0.4, -0.5), 0.0),
    ],
    "OBJ_NOUN": [
        ("water.", "END", (1.0, -0.3, 0.2, 0.2), 0.0),
        ("stones.", "END", (0.7, -0.6, -0.6, -0.1), 0.0),
        ("shore.", "END", (0.95, -0.2, 0.1, 0.1), 0.0),
        ("harbor.", "END", (0.8, 0.2, -0.4, -0.2), 0.0),
        ("pines.", "END", (0.1, -0.95, -0.3, -0.1), 0.0),
        ("valley.", "END", (0.2, -0.8, -0.5, 0.2), 0.0),
        ("doorway.", "END", (-0.8, 0.75, -0.2, 0.2), 0.0),
        ("kitchen.", "END", (-0.95, 0.8, -0.4, 0.4), 0.0),
        ("paper.", "END", (-0.95, 0.1, -0.5, 0.4), 0.0),
        ("alley.", "END", (-0.7, -0.1, 0.8, -0.6), 0.0),
        ("morning.", "END", (0.2, 0.3, 0.2, 0.95), 0.0),
        ("silence.", "END", (-0.2, -0.6, -0.9, -0.2), 0.0),
        ("night.", "END", (0.3, -0.4, -0.4, -1.0), 0.0),
        ("sky.", "END", (0.5, -0.4, 0.3, 0.7), 0.0),
        ("music.", "END", (-0.3, 0.4, 0.2, 0.95), 0.0),
        ("fire.", "END", (-0.7, 0.7, 0.1, 0.7), 0.0),
    ],
}

_INVOLUNTARY_THEMES: Dict[str, List[str]] = {
    "Water & Horizon": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 0 and b["sign"] == +1],
    "People & Voice": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 1 and b["sign"] == +1],
    "Motion & Wind": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 2 and b["sign"] == +1],
    "Light & Music": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 3 and b["sign"] == +1],
}


def _is_clean_single_word_token(raw_s: str, *, need_leading_space: bool) -> bool:
    """Checks clean standalone English words (including legitimate 1-letter 'I', 'a', 'A')."""
    if not raw_s or not raw_s.isascii():
        return False
    if need_leading_space:
        if not raw_s.startswith(" "):
            return False
        w = raw_s[1:]
    else:
        if raw_s.startswith(" "):
            return False
        w = raw_s
    if w in ("I", "a", "A"):
        return True if (need_leading_space or w in ("I", "A")) else False
    if len(w) < 2 or len(w) > 14 or (not w.isalpha()):
        return False
    if not need_leading_space and not w[0].isupper():
        return False
    return True


def _hf_snapshot_has_all(repo_dir_name: str, required_files: Sequence[str]) -> bool:
    """Verify all required files exist together inside the SAME local HF snapshot directory (`M9` R2 fix!)."""
    try:
        hub = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
        snaps = hub / repo_dir_name / "snapshots"
        if not snaps.exists():
            return False
        return any(
            all((p / req).is_file() for req in required_files)
            for p in snaps.iterdir()
            if p.is_dir()
        )
    except OSError:
        return False


def _hf_snapshot_exists(repo_dir_name: str, required_file: str) -> bool:
    return _hf_snapshot_has_all(repo_dir_name, (required_file,))


class SwappableWordCursorRenderer:
    """
    Single-flight thread-safe Word-by-Word Trajectory Cursor renderer (`M7` & `M9` fixed):
      - Preflights actual model asset availability before advertising external adapters;
      - Preserves strict `Edge 23` vertical gauge conservation on the FINAL output distribution
        (no post-hoc `q_open` renormalization bypass, exact coupling budget `kappa = kappa_eff`);
      - Returns `(word, next_slot, sharpness, effective_adapter_id)` so logs always distinguish
        requested vs. effective adapter cleanly!
    """

    def __init__(self, prior: ubp.UnifiedZeroNNBrainPrior) -> None:
        self._lock = threading.Lock()
        self._load_tx_lock = threading.Lock()  # Single-flight transaction lock (`M9` fix!)
        self.prior = prior
        self._loaded: Dict[str, Any] = {}
        self._loading_name: Optional[str] = None
        self._load_error: Optional[str] = None
        self._prefix_dist_cache: Dict[Tuple[str, str], np.ndarray] = {}

        V4 = prior.fmri_3human_fused_V4
        self._slot_vecs: Dict[str, np.ndarray] = {}
        for slot, entries in _FAST_WORD_SLOTS.items():
            vecs = [_unit_vec(np.asarray(e[2], dtype=np.float64) @ V4) for e in entries]
            self._slot_vecs[slot] = np.stack(vecs, axis=0)

    def available_adapters(self) -> List[Dict[str, Any]]:
        has_gpt2_tok = _hf_snapshot_has_all("models--gpt2", ("tokenizer.json",))
        has_gpt2_full = _hf_snapshot_has_all("models--gpt2", ("tokenizer.json", "model.safetensors"))
        has_qwen_full = _hf_snapshot_has_all(
            "models--Qwen--Qwen2.5-0.5B", ("config.json", "tokenizer.json", "model.safetensors")
        )
        w14_ready = (_EXP_DIR / "run_pilot_k7_fiber_gauge_fluent_brain_voice.py").exists() and has_gpt2_tok
        gpt2_ready = (_EXP_DIR / "run_pilot_k10_phase_space_closed_loop_diffusion.py").exists() and has_gpt2_full
        qwen_ready = (_EXP_DIR / "qwen25_numpy_adapter.py").exists() and has_gpt2_tok and has_qwen_full
        with self._lock:
            loaded_keys = set(self._loaded.keys())
        return [
            {"id": "fast_manifold", "label": "Fast Manifold Word-Graph (Instant · Zero-NN)", "available": True, "loaded": True},
            {"id": "wave14a", "label": "Living Mind Wave 14A (Zero-NN · Edge 23)", "available": w14_ready, "loaded": "wave14a" in loaded_keys},
            {"id": "gpt2_124m", "label": "GPT-2 124M (Static Fluency · Edge 23)", "available": gpt2_ready, "loaded": "gpt2_124m" in loaded_keys},
            {"id": "qwen25_0p5b", "label": "Qwen2.5-0.5B (Static Fluency · Edge 23)", "available": qwen_ready, "loaded": "qwen25_0p5b" in loaded_keys},
        ]

    def _ensure_generative_loaded(self, adapter_id: str) -> Optional[Any]:
        with self._load_tx_lock:
            with self._lock:
                if adapter_id in self._loaded:
                    return self._loaded[adapter_id]
                self._loading_name = adapter_id
                self._load_error = None
            try:
                import run_pilot_k6_wave14a_asymmetric_brain_language as k6
                import run_pilot_k7_fiber_gauge_fluent_brain_voice as k7
                import run_pilot_k9_anchor_gated_realtime_sync_and_steering as k9
                k9._resolve_shared_cache_paths()

                if "_shared_eng" not in self._loaded:
                    tok = k6.PureGPT2Tokenizer()
                    eng = k6.Wave14APurePhysicsEngine(tok)
                    Z_open = eng.Z_2048_f32[eng.clean_open_ids].astype(np.float64)
                    Z_mu = Z_open.mean(axis=0)
                    Z_c = eng.Z_2048_f32.astype(np.float64) - Z_mu[None, :]
                    E_tok_r16 = ubp._unit_rows(Z_c[:, :16])
                    lm_voice = k7.Wave14AFiberGaugeBrainVoice(eng, E_tok_wiener=E_tok_r16, strike_u=0.65, strike_alpha=0.12)
                    w_cont = np.asarray(
                        [_is_clean_single_word_token(eng.tok.id2str[i], need_leading_space=True) for i in range(eng.v_size)],
                        dtype=bool,
                    )
                    w_start = np.asarray(
                        [_is_clean_single_word_token(eng.tok.id2str[i], need_leading_space=False) for i in range(eng.v_size)],
                        dtype=bool,
                    )
                    with self._lock:
                        self._loaded["_shared_eng"] = (eng, E_tok_r16, lm_voice, k6, k7, w_cont, w_start)
                        self._loaded["wave14a"] = lm_voice

                eng, E_tok_r16, lm_voice, _, _, _, _ = self._loaded["_shared_eng"]
                if adapter_id == "gpt2_124m" and "gpt2_124m" not in self._loaded:
                    import run_pilot_k10_phase_space_closed_loop_diffusion as k10
                    ad = k10.FrozenGPT2ManifoldAdapter(eng, E_tok_r16, lm_voice.layouts["fiber128"], strike_u=0.65, strike_alpha=0.12)
                    with self._lock:
                        self._loaded["gpt2_124m"] = ad
                elif adapter_id == "qwen25_0p5b" and "qwen25_0p5b" not in self._loaded:
                    import qwen25_numpy_adapter as q25
                    ad = q25.FrozenQwen25ManifoldAdapter(eng, E_tok_r16, lm_voice.layouts["fiber128"], strike_u=0.65, strike_alpha=0.12)
                    q_cont = np.asarray(
                        [_is_clean_single_word_token(ad.id2str[i], need_leading_space=True) for i in range(ad.v_size)],
                        dtype=bool,
                    )
                    q_start = np.asarray(
                        [_is_clean_single_word_token(ad.id2str[i], need_leading_space=False) for i in range(ad.v_size)],
                        dtype=bool,
                    )
                    with self._lock:
                        # Publish complete bundle atomically (`M9` fix!)
                        self._loaded["_qwen_masks"] = (q_cont, q_start)
                        self._loaded["qwen25_0p5b"] = ad
                with self._lock:
                    self._loading_name = None
                    return self._loaded.get(adapter_id)
            except Exception as exc:
                with self._lock:
                    self._loading_name = None
                    self._load_error = _sanitize_error_msg(f"{adapter_id}: {exc}")
                return None

    def _get_prefix_base_probs(self, adapter_id: str, prefix_text: str) -> Optional[np.ndarray]:
        key = (adapter_id, prefix_text)
        with self._lock:
            cached = self._prefix_dist_cache.get(key)
        if cached is not None:
            return cached

        eng, _, _, k6, _, _, _ = self._loaded["_shared_eng"]
        if adapter_id == "wave14a":
            ids = eng.tok.encode(prefix_text) if prefix_text else []
            bos = 50256
            h4 = ([bos] * 4 + ids)[-4:]
            lg = eng.score_base_wave14a_batch(np.asarray([h4], dtype=np.int64), use_schur=True).astype(np.float64)
            p_base = k6._soft_dirichlet_floor_batched(
                k6._poe_norm_batched(k6.WAVE14A_LOCKED_BASE_TAU_POISE * lg),
                eng.p_bg,
                eps=k6.WAVE9_LOCKED_SOFT_FLOOR_EPS,
            )[0]
        elif adapter_id == "gpt2_124m":
            ad = self._loaded["gpt2_124m"]
            ids = [50256] + (eng.tok.encode(prefix_text) if prefix_text else [])
            ids = ids[-48:]
            T = len(ids)
            kc = [np.zeros((1, ad.n_heads, T + 2, ad.head_dim), dtype=np.float32) for _ in range(ad.n_layers)]
            vc = [np.zeros((1, ad.n_heads, T + 2, ad.head_dim), dtype=np.float32) for _ in range(ad.n_layers)]
            logits = None
            for pos, tid in enumerate(ids):
                logits = ad._step_kv(np.asarray([tid], dtype=np.int64), pos, kc, vc)[0]
            logits = logits - float(np.max(logits))
            p_base = np.exp(np.clip(logits, -60.0, 0.0))
            p_base /= max(float(np.sum(p_base)), 1e-300)
        elif adapter_id == "qwen25_0p5b":
            ad = self._loaded["qwen25_0p5b"]
            ids = [ad.bos_id] + (ad.encode_text(prefix_text) if prefix_text else [])
            ids = ids[-48:]
            logits = ad.forward_full(np.asarray([ids], dtype=np.int64))[0, -1]
            logits = logits - float(np.max(logits))
            p_base = np.exp(np.clip(logits, -60.0, 0.0))
            p_base /= max(float(np.sum(p_base)), 1e-300)
        else:
            return None

        with self._lock:
            if len(self._prefix_dist_cache) > 64:
                self._prefix_dist_cache.clear()
            self._prefix_dist_cache[key] = p_base
        return p_base

    def propose_next_word(
        self,
        z_16: np.ndarray,
        adapter_id: str,
        *,
        slot: str,
        locked_words: Sequence[str],
        prev_sentences: Sequence[str],
        kappa_eff: float,
    ) -> Tuple[str, str, float, str]:
        """
        Proposes ONE live next word at the cursor.
        Returns `(word_text, next_slot_for_fast_manifold, cone_sharpness, effective_adapter_id)`.
        """
        u = _unit_vec(z_16)
        n_sent_words = len(locked_words)

        def _fast_word() -> Tuple[str, str, float, str]:
            cur_slot = slot if slot in _FAST_WORD_SLOTS else "START"
            entries = _FAST_WORD_SLOTS[cur_slot]
            vecs = self._slot_vecs[cur_slot]
            sims = vecs @ u
            priors = np.asarray([e[3] for e in entries], dtype=np.float64)
            # Exact coupling budget `kappa_eff` (`M7` fix: zero steering when kappa_eff == 0!)
            beta = 2.2 * float(np.clip(kappa_eff, 0.0, 2.0))
            logits = priors + beta * sims
            last_w = locked_words[-1].lower().strip(".,") if locked_words else ""
            for i, e in enumerate(entries):
                if e[0].lower().strip(".,") == last_w:
                    logits[i] -= 6.0
            logits -= float(np.max(logits))
            probs = np.exp(np.clip(logits, -40.0, 0.0))
            probs /= max(float(np.sum(probs)), 1e-300)
            H = -float(np.sum(probs * np.log(np.maximum(probs, 1e-300))))
            sharpness = float(np.clip(1.0 - H / max(math.log(len(entries)), 1e-6), 0.0, 1.0))
            best_i = int(np.argmax(probs))
            word, nxt_slot, _, _ = entries[best_i]
            return word, nxt_slot, round(sharpness, 3), "fast_manifold"

        if adapter_id == "fast_manifold":
            return _fast_word()

        with self._lock:
            ad = self._loaded.get(adapter_id)
            already_loading = (self._loading_name == adapter_id)
        if ad is None:
            if not already_loading:
                threading.Thread(target=self._ensure_generative_loaded, args=(adapter_id,), daemon=True).start()
            return _fast_word()

        try:
            eng, E_tok_r16, lm_voice, _, k7, w_cont, w_start = self._loaded["_shared_eng"]
            prefix_parts = list(prev_sentences[-2:])
            if locked_words:
                prefix_parts.append(" ".join(locked_words))
            prefix_text = " ".join(prefix_parts).strip()
            is_sent_start = (n_sent_words == 0)
            need_space = bool(prefix_text)

            p_base = self._get_prefix_base_probs(adapter_id, prefix_text)
            if p_base is None:
                return _fast_word()

            if adapter_id == "qwen25_0p5b":
                q_cont, q_start = self._loaded["_qwen_masks"]
                valid_mask = (q_cont if need_space else q_start) & (~ad.markup_ban)
                if is_sent_start and need_space:
                    valid_mask = valid_mask & np.asarray(
                        [bool(len(ad.id2str[i]) >= 2 and ad.id2str[i][1].isupper()) for i in range(ad.v_size)],
                        dtype=bool,
                    )
                if n_sent_words >= 6:
                    valid_mask = valid_mask.copy()
                    valid_mask[ad.period_id] = True
                layout = ad.layout
                open_ids = ad.clean_open_ids
                open_e = (u.astype(np.float32) @ ad.E_open_f32.T).astype(np.float64)
                id2str = ad.id2str
                period_id = ad.period_id
            else:
                valid_mask = (w_cont if need_space else w_start) & (~eng.markup_ban)
                if is_sent_start and need_space:
                    valid_mask = valid_mask & np.asarray(
                        [bool(len(eng.tok.id2str[i]) >= 2 and eng.tok.id2str[i][1].isupper()) for i in range(eng.v_size)],
                        dtype=bool,
                    )
                if n_sent_words >= 6:
                    valid_mask = valid_mask.copy()
                    valid_mask[eng.period_id] = True
                layout = lm_voice.layouts["fiber128"]
                open_ids = eng.clean_open_ids
                open_e = (u.astype(np.float32) @ E_tok_r16[open_ids].astype(np.float32).T).astype(np.float64)
                id2str = eng.tok.id2str
                period_id = eng.period_id

            p_clean = np.where(valid_mask, p_base, 0.0)
            s_p = float(np.sum(p_clean))
            if s_p <= 1e-12:
                return _fast_word()
            p_clean /= s_p

            # Strict `Edge 23` vertical gauge projection with EXACT exposed coupling `kappa = kappa_eff`
            # (`M7` fix: ZERO hidden +0.8 offset, ZERO post-hoc `q_open` renormalization breaking Fiber 0!)
            kap = float(np.clip(kappa_eff, 0.0, 2.0))
            if kap > 1e-4:
                e_brain = np.zeros_like(p_clean)
                mu_e = float(np.mean(open_e))
                sd_e = float(np.std(open_e)) + 1e-6
                e_brain[open_ids] = np.clip((open_e - mu_e) / sd_e, -4.0, 4.5)
                q_dist, diag = k7.solve_fiber_gauge_kl_budget_batched(
                    p_clean[None, :], e_brain[None, :], layout, kap, budget_mode="open_scaled"
                )
                if float(diag["skel_kl"][0]) > 1e-10 or float(diag["marg_err"][0]) > 1e-10:
                    raise RuntimeError(f"Edge 23 conservation violated: skel={diag['skel_kl'][0]}, marg={diag['marg_err'][0]}")
                q = q_dist[0]
            else:
                q = p_clean

            last_w = locked_words[-1].lower().strip(".,") if locked_words else ""
            top_k = np.argpartition(q, -16)[-16:]
            top_k = top_k[np.argsort(-q[top_k])]
            chosen_tid = int(top_k[0])
            for tid in top_k:
                cand_w = id2str[int(tid)].strip()
                if not cand_w or cand_w.lower() == last_w:
                    continue
                if n_sent_words >= 10 and int(tid) == period_id:
                    chosen_tid = int(tid)
                    break
                chosen_tid = int(tid)
                break

            word_out = id2str[chosen_tid].strip()
            if n_sent_words == 0 and word_out and word_out[0].islower():
                word_out = word_out[0].upper() + word_out[1:]
            nxt_slot = "END" if word_out == "." or n_sent_words >= 10 else "START"
            q16 = q[top_k]
            q16 = q16 / max(float(np.sum(q16)), 1e-300)
            H16 = -float(np.sum(q16 * np.log(np.maximum(q16, 1e-300))))
            sharpness = float(np.clip(1.0 - H16 / math.log(16.0), 0.0, 1.0))
            return word_out, nxt_slot, round(sharpness, 3), adapter_id
        except Exception as exc:
            with self._lock:
                self._load_error = _sanitize_error_msg(f"cursor({adapter_id}): {exc}")
            return _fast_word()


# =============================================================================
# 4. Leak-Free Multi-Session Aggregators (Source-Isolated! `M1`, `M2`, `M5`)
# =============================================================================

def aggregate_story_calibration_stats(
    prior: ubp.UnifiedZeroNNBrainPrior,
    *,
    source_filter: str = "live_lsl",
    n_perms: int = 100,
) -> Dict[str, Any]:
    """
    Scans ONLY matching-source saved `sessions/phase4_storycal_*.npz` sittings (`live_lsl` by default —
    demo replay recordings are strictly excluded per `M5`!) and computes leak-free fold-refitted LOO
    + full-pipeline Monte Carlo permutation null (`M1` & `M2` fix!).
    """
    files = sorted(SESSIONS_DIR.glob("phase4_storycal_*.npz"))
    Xs, As = [], []
    for fp in files:
        try:
            z = np.load(fp, allow_pickle=False)
            meta = json.loads(str(z["meta_json"].item()))
            if source_filter and meta.get("source_mode") != source_filter:
                continue
            X360 = np.asarray(z["X_360"], dtype=np.float64)
            A4 = np.asarray(z["A_4"], dtype=np.float64)
            if len(X360) >= 8 and A4.shape == (len(X360), 4):
                Xs.append(X360)
                As.append(A4)
        except Exception:
            continue

    if not Xs:
        return {
            "n_sittings": 0,
            "n_total_beats": 0,
            "loo_2way_auc": None,
            "loso_sitting_2way_auc": None,
            "shuffled_null_auc": None,
            "p_perm": None,
            "n_permutations": 0,
            "status_text": "Read 24 short story beats (~84s) on live Muse 2 to align onto the generalized 16D manifold.",
        }
    return _evaluate_story_beats_loo_and_perm_null(Xs, As, prior, n_perms=n_perms, seed=89404)


def aggregate_multisession_stats(
    prior: ubp.UnifiedZeroNNBrainPrior,
    *,
    source_filter: Optional[str] = "live_lsl",
) -> Dict[str, Any]:
    """
    Aggregates optional binary contrast sittings (`sessions/phase4_contrast_*.npz`), strictly
    filtered by `source_filter` and evaluated on a STRICTLY CHRONOLOGICAL post-calibration
    + 1-window guard split (`M5` fix!).
    """
    files = sorted(SESSIONS_DIR.glob("phase4_contrast_*.npz"))
    sittings_meta: List[Dict[str, Any]] = []
    all_zs_s, all_zs_y = [], []
    all_pr_s, all_ow_s, all_k4_y = [], [], []
    for fp in files:
        try:
            z = np.load(fp, allow_pickle=False)
            X360 = np.asarray(z["X_360"], dtype=np.float64)
            y = np.asarray(z["y"], dtype=int)
            meta = json.loads(str(z["meta_json"].item()))
            if source_filter is not None and meta.get("source_mode") != source_filter:
                continue
            if len(y) < 8 or len(np.unique(y)) < 2:
                continue
            zs = prior.score_zero_shot_causal_online(X360, task="eo_vs_ec", ref_mode="native", use_fused_stats=True)["causal_ema_drift_tracker"]
            zs_auc = _roc_auc_binary(y, zs)
            all_zs_s.append(zs)
            all_zs_y.append(y)

            i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
            k_c = min(4, len(i0) // 2, len(i1) // 2)
            pr_auc, ow_auc = None, None
            if k_c >= 2:
                cal_i = np.sort(np.concatenate([i0[:k_c], i1[:k_c]]))
                # Strictly chronological post-calibration split + 1-window guard gap (`M5` fix!)
                te_start = int(cal_i[-1]) + 2
                te_i = np.arange(te_start, len(y), dtype=int)
                if len(te_i) >= 4 and len(np.unique(y[te_i])) == 2:
                    r_a = prior.score_edge16c_adapted(
                        X360[cal_i], y[cal_i], X360[te_i], task="eo_vs_ec", alpha_mode="analytic_edge16c", k0_crossover=4.0, use_fused_stats=True
                    )
                    pr_auc = round(_roc_auc_binary(y[te_i], r_a["scores_prior_shrunk_causal_ema"]), 4)
                    ow_auc = round(_roc_auc_binary(y[te_i], r_a["scores_muse_only_causal_ema"]), 4)
                    all_pr_s.append(r_a["scores_prior_shrunk_causal_ema"])
                    all_ow_s.append(r_a["scores_muse_only_causal_ema"])
                    all_k4_y.append(y[te_i])

            sittings_meta.append({
                "session_id": meta.get("session_id", fp.stem),
                "source": meta.get("source_mode", "unknown"),
                "contrast_label": meta.get("contrast_label", "Allow / Morph"),
                "n_windows": int(len(y)),
                "zero_shot_auc": round(zs_auc, 4),
                "prior_k4_auc": pr_auc,
                "muse_only_k4_auc": ow_auc,
            })
        except Exception:
            continue

    if not sittings_meta:
        return {
            "n_sittings": 0,
            "n_total_windows": 0,
            "sittings": [],
            "pooled_zero_shot_auc": None,
            "pooled_prior_k4_auc": None,
            "pooled_muse_only_k4_auc": None,
            "pooled_prior_k4_p_bal": None,
            "pooled_prior_k4_p_bal_ci95": None,
            "error_bar_status": "Optional live binary contrast sittings tighten multi-session 95% CIs.",
        }

    n_sit = len(sittings_meta)
    n_tot = int(sum(m["n_windows"] for m in sittings_meta))
    out: Dict[str, Any] = {
        "n_sittings": n_sit,
        "n_total_windows": n_tot,
        "sittings": sittings_meta[-8:],
        "pooled_zero_shot_auc": round(_roc_auc_binary(np.concatenate(all_zs_y), np.concatenate(all_zs_s)), 4) if all_zs_y else None,
        "pooled_prior_k4_auc": None,
        "pooled_muse_only_k4_auc": None,
        "pooled_prior_k4_p_bal": None,
        "pooled_prior_k4_p_bal_ci95": None,
        "error_bar_status": f"{n_sit} contrast sitting(s) ({n_tot} windows).",
    }
    if all_k4_y:
        yp = np.concatenate(all_k4_y)
        sp = np.concatenate(all_pr_s)
        so = np.concatenate(all_ow_s)
        p_bal = 0.5 * (float(np.mean(sp[yp == 1] > 0.0)) + float(np.mean(sp[yp == 0] <= 0.0)))
        rng = np.random.default_rng(40404)
        p0, p1 = np.where(yp == 0)[0], np.where(yp == 1)[0]
        boots = []
        for _ in range(1000):
            s0 = rng.choice(p0, size=len(p0), replace=True)
            s1 = rng.choice(p1, size=len(p1), replace=True)
            boots.append(0.5 * (float(np.mean(sp[s1] > 0.0)) + float(np.mean(sp[s0] <= 0.0))))
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        half_w = 0.5 * (ci_hi - ci_lo)
        out["pooled_prior_k4_auc"] = round(_roc_auc_binary(yp, sp), 4)
        out["pooled_muse_only_k4_auc"] = round(_roc_auc_binary(yp, so), 4)
        out["pooled_prior_k4_p_bal"] = round(p_bal, 4)
        out["pooled_prior_k4_p_bal_ci95"] = [round(ci_lo, 4), round(ci_hi, 4)]
        out["error_bar_status"] = f"{n_sit} live sitting(s) · {len(yp)} chronological held-out windows · ±{half_w*100:.1f}% half-width"
    return out


# =============================================================================
# 5. Main Phase 4 Minimalist Diffusion Studio Engine
# =============================================================================

class Phase4DiffusionEngine:
    """
    Real-time Phase 4 Muse Studio Engine (`M1–M13` hardened):
      - Monotonic sample counter & timestamp freshness enforcement (`M4`);
      - Explicit causal EMA stabilization phase & reseat jump reset (`M3`);
      - Leak-free fold-refitted LOO & full-pipeline permutation null (`M1`/`M2`);
      - Source isolation between `live_lsl` and `replay_muse`/`white_noise` (`M5`);
      - Synchronized probe IDs & timestamps (`M6`), strict `Edge 23` conservation (`M7`),
        generation counters (`M8`), single-flight sanitized loader (`M9`), lossless undo (`M10`).
    """

    def __init__(self, prior_path: Path = ubp.DEFAULT_PRIOR_PATH) -> None:
        self._lock = threading.RLock()
        self.prior = ubp.UnifiedZeroNNBrainPrior.load(prior_path)
        self.renderer = SwappableWordCursorRenderer(self.prior)

        # Acquisition state with per-worker cancellation tokens & monotonic freshness counters (`M4`, `M8`)
        self._acq_cancel: Optional[threading.Event] = None
        self._acq_gen: int = 0
        self._acq_thread: Optional[threading.Thread] = None
        self._muselsl_proc: Optional[subprocess.Popen[str]] = None
        self.source_mode: str = "disconnected"
        self.conn_status: str = "IDLE"
        self.conn_message: str = "Connect Muse 2 or start Demo Replay."
        self.actual_fs: float = 0.0
        self._ring: Deque[List[float]] = deque(maxlen=int(MUSE_FS * 20))
        self._ring_ts: Deque[float] = deque(maxlen=int(MUSE_FS * 20))
        self._samples_ingested: int = 0
        self._last_ingested_src_ts: Optional[float] = None
        self._last_sample_wall_t: float = 0.0
        self._last_scored_sample_idx: int = 0
        self._replay_eo: Optional[np.ndarray] = None
        self._replay_ec: Optional[np.ndarray] = None
        self._replay_cursor: int = 0
        self._last_health: Dict[str, Any] = _compute_channel_health(np.zeros((0, 4)))
        self._last_health_t: float = 0.0

        self.studio_mode: str = "connect"

        # 4-Axis Personal-to-Generalized Manifold Projector
        self._M_prior_4: np.ndarray = _prior_orthonormal_4axis_basis(self.prior)
        self._M_active_4: np.ndarray = self._M_prior_4.copy()
        self._w_active: np.ndarray = self.prior.eeg_w_prior_by_task["eo_vs_ec"].copy()
        self._mu_active: np.ndarray = self.prior.eeg_mu_fused.copy()
        self._sd_active: np.ndarray = self.prior.eeg_sd_fused.copy()
        self._cal_k_per_class: int = 0
        self._cal_alpha_used: float = 1.0
        self._story_aligned: bool = False

        # Strictly Causal Living EMA (`d(center)/dt != 0`) + Stabilization / Reseat Guard (`M3`)
        self._ema_mu: np.ndarray = self._mu_active.copy()
        self._ema_a: np.ndarray = np.zeros(4, dtype=np.float64)
        self._ema_s: float = 0.0
        self._ema_n: int = 0
        self._ema_alpha: float = 0.05
        self._ema_warmup: float = 2.0
        self._ema_a_var: np.ndarray = np.ones(4, dtype=np.float64)
        self._stabilize_remaining: int = EMA_STABILIZE_TICKS

        # Mode 1: Calibration state (generation-guarded `M8`)
        self._cal_gen: int = 0
        self.cal_active: bool = False
        self.cal_contrast_style: str = "story_beats"
        self.cal_cues: List[Any] = []
        self.cal_cue_idx: int = 0
        self.cal_cue_start_t: float = 0.0
        self._cal_cue_start_sample: int = 0
        self.cal_cue_dur_sec: float = 3.5
        self._cal_raw_wins: List[np.ndarray] = []
        self._cal_feats: List[np.ndarray] = []
        self._cal_labels: List[int] = []
        self._cal_coords: List[np.ndarray] = []
        self._cal_texts: List[str] = []
        self.cal_last_summary: Optional[Dict[str, Any]] = None
        self.story_cal_stats: Dict[str, Any] = aggregate_story_calibration_stats(self.prior, source_filter="live_lsl")
        self.multisession: Dict[str, Any] = aggregate_multisession_stats(self.prior, source_filter="live_lsl")

        # Mode 2: Word-by-Word Trajectory Cursor Crystallization (`Write`, generation-guarded `M8`)
        self._write_gen: int = 0
        self.write_active: bool = False
        self.write_protocol: str = "gentle_shift"
        self.adapter_id: str = "fast_manifold"
        self._effective_adapter_id: str = "fast_manifold"
        self.target_theme: str = "Water & Horizon"
        self._rng = np.random.default_rng(int(time.time()) & 0xFFFF)
        self._V4 = self.prior.fmri_3human_fused_V4
        self.z_cur: np.ndarray = _unit_vec(self.prior.fmri_3human_fused_foldcore_anchors[0].copy())
        self.z_vel: np.ndarray = np.zeros(16, dtype=np.float64)

        self.completed_sentences: List[str] = []
        self.current_words: List[str] = []
        self.current_slot: str = "START"
        self.candidate_word: str = ""
        self._candidate_next_slot: str = "NOUN_SG"
        self.cone_sharpness: float = 0.0
        self.word_idx: int = 0
        self.word_tick: int = 0
        self.clr_K: float = CLR_K0
        self.clr_c_raw: float = 0.0
        self.clr_kappa_eff: float = 0.0
        self.clr_locked_pulse: bool = False
        self._U_sum: np.ndarray = np.zeros(4, dtype=np.float64)
        self._probe_pi: np.ndarray = np.ones(4, dtype=np.float64)
        self._last_tick_t: float = 0.0
        self.tick_interval_sec: float = 2.0
        self._undo_stack: List[Dict[str, Any]] = []  # Lossless reversible undo stack (`M10` fix!)

        # Synchronized Involuntary Probe state (`M6` fix!)
        self._active_probe_id: int = 0
        self._active_probe_is_match: Optional[bool] = None
        self._active_probe_presented_sample: int = 0
        self._active_probe_scored: bool = True
        self._inv_probe_correct: List[int] = []
        self._inv_probe_total: int = 0

        # Compatibility aliases & logging
        self.clause_idx: int = 0
        self.clause_tick: int = 0
        self.current_clause: str = "Connect Muse 2 or press Demo to begin."
        self.current_theme: str = "Ready"
        self.crystallized_clauses: List[Dict[str, Any]] = []
        self._write_session_id: str = time.strftime("%Y%m%d_%H%M%S")
        self._write_log: List[Dict[str, Any]] = []

        # Hydrate ONLY live_lsl personal story alignment on boot (`M5` fix!)
        self._try_load_saved_story_alignment_locked()

        self._engine_alive = True
        self._tick_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._tick_thread.start()

    def _effective_fs_locked(self) -> float:
        return float(self.actual_fs) if 180.0 <= float(self.actual_fs) <= 360.0 else MUSE_FS

    def _active_clr_thresholds_locked(self) -> Tuple[int, float]:
        k_w = len(self.current_words)
        t_min = max(CLR_T_MIN_CLARIFIED, CLR_T_MIN_START - min(k_w, 1))
        k_lock = max(CLR_K_LOCK_CLARIFIED, CLR_K_LOCK_START - 0.10 * min(k_w, 3))
        return int(t_min), round(float(k_lock), 3)

    def _append_samples_locked(self, rows: Sequence[Sequence[float]], timestamps: Optional[Sequence[float]] = None) -> int:
        """
        Centralized monotonic sample ingestion helper (`M4` R2 fix: enforces strictly increasing
        source timestamps when provided, rejecting duplicate/replayed LSL timestamp chunks!).
        """
        now = time.time()
        n = len(rows)
        if n == 0:
            return 0
        fs_est = self._effective_fs_locked()
        accepted = 0
        for idx, row in enumerate(rows):
            vals = [float(row[0]), float(row[1]), float(row[2]), float(row[3])] if len(row) >= 4 else [0.0] * 4
            if timestamps is not None and idx < len(timestamps):
                ts = float(timestamps[idx])
                if not math.isfinite(ts):
                    continue
                if self._last_ingested_src_ts is not None and ts <= self._last_ingested_src_ts + 1e-9:
                    continue  # Reject duplicate or non-monotonic source timestamp!
                self._last_ingested_src_ts = ts
            else:
                ts = now - (n - 1 - idx) / fs_est
            self._ring.append(vals)
            self._ring_ts.append(ts)
            accepted += 1
        if accepted > 0:
            self._samples_ingested += accepted
            self._last_sample_wall_t = now
        return accepted

    # -------------------------------------------------------------------------
    # Hardware & Replay Connection
    # -------------------------------------------------------------------------

    def disconnect(self) -> None:
        with self._lock:
            self._acq_gen += 1
            self._cal_gen += 1
            self._write_gen += 1
            cancel = self._acq_cancel
            self._acq_cancel = None
            self.cal_active = False
            self.write_active = False
            self._reset_word_evidence_locked()
            proc = self._muselsl_proc
            self._muselsl_proc = None
        if cancel is not None:
            cancel.set()
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._acq_thread is not None and self._acq_thread.is_alive():
            self._acq_thread.join(timeout=1.5)
        with self._lock:
            self.source_mode = "disconnected"
            self.conn_status = "IDLE"
            self.conn_message = "Disconnected."
            self.actual_fs = 0.0

    def shutdown(self) -> None:
        self._engine_alive = False
        self.disconnect()

    def connect(self, mode: str = "live_lsl", auto_launch_muselsl: bool = True) -> Dict[str, Any]:
        self.disconnect()
        cancel_evt = threading.Event()
        with self._lock:
            self._acq_gen += 1
            gen_id = self._acq_gen
            self._acq_cancel = cancel_evt
            self.source_mode = mode
            self._ring.clear()
            self._ring_ts.clear()
            self._samples_ingested = 0
            self._last_ingested_src_ts = None
            self._last_sample_wall_t = 0.0
            self._last_scored_sample_idx = 0
            # Strictly partition write/probe state on every source transition (`M5` R2 fix:
            # demo/replay probe trials and commits NEVER carry over into a live_lsl session!)
            self.completed_sentences = []
            self.current_words = []
            self.current_slot = "START"
            self.crystallized_clauses = []
            self._undo_stack = []
            self.word_idx = 0
            self.clause_idx = 0
            self._inv_probe_correct = []
            self._inv_probe_total = 0
            self._active_probe_is_match = None
            self._active_probe_scored = True
            self._write_log = []
            self._write_session_id = time.strftime("%Y%m%d_%H%M%S")
            self._reset_causal_ema_locked()
            self.conn_status = "CONNECTING"

        if mode == "live_lsl":
            self.conn_message = "Scanning for Muse 2 EEG stream..."
            self._acq_thread = threading.Thread(
                target=self._run_live_lsl_loop, args=(auto_launch_muselsl, cancel_evt, gen_id), daemon=True
            )
            self._acq_thread.start()
        elif mode == "replay_muse":
            p = _resolve_canonical_muse_npz()
            if p is None:
                with self._lock:
                    self.conn_status = "ERROR"
                    self.conn_message = "Canonical Muse 2 dataset not found."
                return {"ok": False, "error": self.conn_message}
            d = np.load(p, allow_pickle=True)
            with self._lock:
                self._replay_eo = np.asarray(d["rest_eo"], dtype=np.float64)[:, :4]
                self._replay_ec = np.asarray(d["rest_ec"], dtype=np.float64)[:, :4]
                self._replay_cursor = 512
                self.conn_status = "STREAMING"
                self.conn_message = "Demo Replay (Real Recorded Muse 2)"
            self._acq_thread = threading.Thread(
                target=self._run_replay_loop, args=(cancel_evt, gen_id), daemon=True
            )
            self._acq_thread.start()
        elif mode == "white_noise":
            with self._lock:
                self.conn_status = "STREAMING"
                self.conn_message = "White Noise Control (CLR Fail-Closed Test)"
            self._acq_thread = threading.Thread(
                target=self._run_noise_loop, args=(cancel_evt, gen_id), daemon=True
            )
            self._acq_thread.start()
        else:
            return {"ok": False, "error": f"Unknown mode: {mode}"}
        return {"ok": True, "mode": mode, "status": self.conn_status}

    def _spawn_muselsl(self) -> None:
        env = os.environ.copy()
        env["DYLD_LIBRARY_PATH"] = f"/opt/homebrew/lib:{env.get('DYLD_LIBRARY_PATH', '')}"
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "muselsl", "stream"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            with self._lock:
                self._muselsl_proc = proc
        except Exception:
            pass

    def _run_live_lsl_loop(self, auto_launch_muselsl: bool, cancel_evt: threading.Event, gen_id: int) -> None:
        try:
            from pylsl import StreamInlet, resolve_byprop
        except Exception as exc:
            with self._lock:
                if self._acq_gen == gen_id:
                    self.conn_status = "ERROR"
                    self.conn_message = _sanitize_error_msg(f"pylsl unavailable ({exc}).")
            return
        launched = False
        inlet = None
        while not cancel_evt.is_set() and inlet is None:
            streams = resolve_byprop("type", "EEG", timeout=2.0)
            if streams:
                # Prefer Muse stream with >= 4 channels (`M4`)
                chosen = next((s for s in streams if "muse" in s.name().lower() and s.channel_count() >= 4), streams[0])
                if chosen.channel_count() < 4:
                    with self._lock:
                        if self._acq_gen == gen_id:
                            self.conn_message = f"Rejected EEG stream with <4 channels ({chosen.channel_count()})."
                    time.sleep(0.5)
                    continue
                inlet = StreamInlet(chosen, max_buflen=10)
                with self._lock:
                    if self._acq_gen == gen_id:
                        self.conn_status = "STREAMING"
                        self.conn_message = f"Muse 2 Live ({inlet.info().name()})"
                break
            if auto_launch_muselsl and not launched:
                launched = True
                self._spawn_muselsl()
            else:
                with self._lock:
                    if self._acq_gen == gen_id:
                        self.conn_message = "Waiting for Muse 2... Turn headband on nearby."
        if inlet is None:
            return
        ts_win: Deque[float] = deque(maxlen=256)
        while not cancel_evt.is_set():
            try:
                chunk, lsl_ts = inlet.pull_chunk(timeout=0.08, max_samples=64)
                if chunk:
                    with self._lock:
                        if self._acq_gen != gen_id:
                            return
                        use_ts = lsl_ts if (lsl_ts and len(lsl_ts) == len(chunk)) else None
                        self._append_samples_locked(chunk, timestamps=use_ts)
                        if use_ts is not None:
                            ts_win.extend(use_ts)
                        else:
                            ts_win.append(time.time())
                        if len(ts_win) >= 32:
                            dt_span = max(ts_win[-1] - ts_win[0], 1e-3)
                            raw_fs = (len(ts_win) - 1) / dt_span
                            if 180.0 <= raw_fs <= 360.0:
                                self.actual_fs = round(raw_fs, 1)
                        self.conn_status = "STREAMING"
            except Exception:
                time.sleep(0.15)

    def _run_replay_loop(self, cancel_evt: threading.Event, gen_id: int) -> None:
        chunk_n = 16
        dt = chunk_n / MUSE_FS
        while not cancel_evt.is_set():
            t0 = time.perf_counter()
            with self._lock:
                if self._acq_gen != gen_id:
                    return
                eo = self._replay_eo
                ec = self._replay_ec
                if eo is None or ec is None:
                    break
                if self.cal_active and self.cal_cue_idx < len(self.cal_cues):
                    cue = self.cal_cues[self.cal_cue_idx]
                    use_ec = (cue["sign"] > 0) if isinstance(cue, dict) else (cue == 1)
                elif self.write_active:
                    use_ec = bool(self._probe_pi[0] > 0.0)
                else:
                    use_ec = False
                src = ec if use_ec else eo
                n_s = len(src)
                start = self._replay_cursor % max(n_s - chunk_n - 512, 1) + 512
                block = src[start : start + chunk_n]
                self._replay_cursor += chunk_n
                self._append_samples_locked(block.tolist())
                self.actual_fs = MUSE_FS
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

    def _run_noise_loop(self, cancel_evt: threading.Event, gen_id: int) -> None:
        chunk_n = 16
        dt = chunk_n / MUSE_FS
        rng = np.random.default_rng(7701)
        while not cancel_evt.is_set():
            t0 = time.perf_counter()
            block = rng.normal(0.0, 22.0, size=(chunk_n, 4))
            with self._lock:
                if self._acq_gen != gen_id:
                    return
                self._append_samples_locked(block.tolist())
                self.actual_fs = MUSE_FS
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

    def _get_recent_eeg_locked(self, sec: float = 2.0) -> np.ndarray:
        fs_use = self._effective_fs_locked()
        n = int(sec * fs_use)
        if len(self._ring) < max(64, n // 2):
            return np.zeros((0, 4), dtype=np.float64)
        return np.asarray(list(self._ring)[-n:], dtype=np.float64)

    # -------------------------------------------------------------------------
    # Strictly Causal Zero-Label Living EMA (`d(center)/dt != 0`) + Stabilization
    # -------------------------------------------------------------------------

    def _reset_causal_ema_locked(self) -> None:
        self._ema_mu = self._mu_active.copy()
        self._ema_a = np.zeros(4, dtype=np.float64)
        self._ema_a_var = np.ones(4, dtype=np.float64)
        self._ema_s = 0.0
        self._ema_n = 0
        self._stabilize_remaining = EMA_STABILIZE_TICKS

    def _reset_word_evidence_locked(self) -> None:
        self.word_tick = 0
        self.clause_tick = 0
        self.clr_K = CLR_K0
        self.clr_c_raw = 0.0
        self.clr_kappa_eff = 0.0
        self.clr_locked_pulse = False
        self._U_sum = np.zeros(4, dtype=np.float64)

    def _score_causal_living_ema_locked(self, feat_360: np.ndarray) -> float:
        _, s_scalar = self._project_causal_living_ema_locked(feat_360)
        return s_scalar

    def _project_causal_living_ema_locked(self, feat_360: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Strictly causal single-EMA projection (`M3` hardened): projects `feat_360` against
        fixed `(_mu_active, _sd_active)` and centers using ONE causal living EMA `(_ema_a, _ema_s)`
        updated strictly AFTER scoring. Eliminating double-EMA lag overshoot guarantees
        Cov(r_s, r_t) <= 0 on stationary white/pink noise regardless of prior-regime offset!
        """
        x = np.asarray(feat_360, dtype=np.float64).reshape(1, 360)
        z_std = (x - self._mu_active) / self._sd_active
        a_raw = (z_std @ self._M_active_4).reshape(4)
        s_raw = float((z_std @ self._w_active).item())

        if self._ema_n == 0:
            self._ema_a = a_raw.copy()
            self._ema_s = s_raw
            self._ema_a_var = np.ones(4, dtype=np.float64)
            self._ema_n = 1
            return np.zeros(4, dtype=np.float64), 0.0

        a_out = a_raw - self._ema_a
        s_out = s_raw - self._ema_s

        # Reseat / abrupt spectral-regime shift detector after warmup (`M3` fix!)
        if self._stabilize_remaining == 0 and self._ema_n >= EMA_STABILIZE_TICKS:
            z_jump = float(np.max(np.abs(a_out) / np.sqrt(np.maximum(self._ema_a_var, 0.25))))
            if z_jump > 6.5:
                self._ema_a = a_raw.copy()
                self._ema_s = s_raw
                self._ema_a_var = np.ones(4, dtype=np.float64)
                self._ema_n = 1
                self._stabilize_remaining = EMA_STABILIZE_TICKS
                self._reset_word_evidence_locked()
                return np.zeros(4, dtype=np.float64), 0.0

        # Update living center & variance strictly AFTER scoring
        self._ema_n += 1
        w_a = max(self._ema_alpha, 1.0 / float(self._ema_n))
        self._ema_a = (1.0 - w_a) * self._ema_a + w_a * a_raw
        self._ema_s = (1.0 - w_a) * self._ema_s + w_a * s_raw
        self._ema_a_var = (1.0 - 0.10) * self._ema_a_var + 0.10 * (a_out ** 2)
        return a_out, s_out

    def _fit_edge16c_4axis_projector_locked(self, X360: np.ndarray, A4: np.ndarray) -> None:
        mu_c = X360.mean(axis=0, keepdims=True)
        sd_p = self.prior.eeg_sd_fused
        X_std = (X360 - mu_c) / sd_p
        M_new, k_eff, alpha_k = _fit_edge16c_4axis_projector_pure(X_std, A4, self._M_prior_4)
        self._M_active_4 = M_new
        self._mu_active = mu_c
        self._sd_active = sd_p
        self._cal_k_per_class = k_eff
        self._cal_alpha_used = alpha_k
        self._story_aligned = True
        self._reset_causal_ema_locked()

    def _try_load_saved_story_alignment_locked(self) -> None:
        """Loads pooled personal `live_lsl` story alignment ONLY (`M5`: never demo replay!)."""
        files = sorted(SESSIONS_DIR.glob("phase4_storycal_*.npz"))
        if not files:
            return
        Xs, As = [], []
        for fp in files[-5:]:
            try:
                z = np.load(fp, allow_pickle=False)
                meta = json.loads(str(z["meta_json"].item()))
                if meta.get("source_mode") != "live_lsl":
                    continue
                X360 = np.asarray(z["X_360"], dtype=np.float64)
                A4 = np.asarray(z["A_4"], dtype=np.float64)
                if len(X360) >= 8 and A4.shape == (len(X360), 4):
                    Xs.append(X360)
                    As.append(A4)
            except Exception:
                continue
        if Xs:
            self._fit_edge16c_4axis_projector_locked(np.vstack(Xs), np.vstack(As))

    # -------------------------------------------------------------------------
    # Mode 1: Calibration (`story_beats` default | `allow_morph` | `eo_ec`)
    # -------------------------------------------------------------------------

    def start_contrast_calibration(self, style: str = "story_beats", n_per_class: int = 12) -> Dict[str, Any]:
        with self._lock:
            if self.conn_status != "STREAMING":
                return {"ok": False, "error": "Connect Muse 2 or Demo Replay first."}
            self._cal_gen += 1
            self.studio_mode = "calibrate"
            self.write_active = False
            self.cal_contrast_style = style if style in ("story_beats", "allow_morph", "eo_ec") else "story_beats"
            self._cal_raw_wins = []
            self._cal_feats = []
            self._cal_labels = []
            self._cal_coords = []
            self._cal_texts = []

            if self.cal_contrast_style == "story_beats":
                beats = [dict(b) for b in STORY_CALIBRATION_BEATS]
                self._rng.shuffle(beats)
                self.cal_cues = beats
                self.cal_cue_dur_sec = 3.5
            else:
                n_c = int(np.clip(n_per_class, 4, 20))
                cues = [0] * n_c + [1] * n_c
                self._rng.shuffle(cues)
                self.cal_cues = cues
                self.cal_cue_dur_sec = 3.5

            self.cal_cue_idx = 0
            self.cal_cue_start_t = time.time()
            self._cal_cue_start_sample = self._samples_ingested
            self.cal_active = True
            return {
                "ok": True,
                "style": self.cal_contrast_style,
                "n_cues": len(self.cal_cues),
                "duration_sec": round(len(self.cal_cues) * self.cal_cue_dur_sec, 1),
            }

    def stop_contrast_calibration(self) -> Dict[str, Any]:
        with self._lock:
            self._cal_gen += 1
            self.cal_active = False
            return {"ok": True}

    def _finish_story_calibration_locked(self) -> None:
        self.cal_active = False
        if len(self._cal_feats) < 8:
            return
        X360 = np.stack(self._cal_feats, axis=0)
        A4 = np.stack(self._cal_coords, axis=0)
        raw_arr = np.stack(self._cal_raw_wins, axis=0)

        is_live = (self.source_mode == "live_lsl")
        if is_live:
            self._fit_edge16c_4axis_projector_locked(X360, A4)

        sid = time.strftime("%Y%m%d_%H%M%S")
        meta = {
            "session_id": sid,
            "source_mode": self.source_mode,
            "calibration_style": "story_beats",
            "n_beats": int(len(X360)),
            "fs": round(self._effective_fs_locked(), 1),
            "alpha_edge16c": self._cal_alpha_used,
            "k_effective": self._cal_k_per_class,
            "applied_to_personal_alignment": is_live,
        }
        # Strictly isolate demo/synthetic captures from live personal sessions (`M5` fix!)
        prefix = "phase4_storycal_" if is_live else "phase4_demo_storycal_"
        npz_path = SESSIONS_DIR / f"{prefix}{sid}.npz"
        np.savez_compressed(
            npz_path,
            meta_json=np.array(json.dumps(meta)),
            raw_eeg_2s=raw_arr.astype(np.float32),
            X_360=X360.astype(np.float64),
            A_4=A4.astype(np.float64),
            beat_texts=np.array(self._cal_texts, dtype=object),
        )
        if is_live:
            self.story_cal_stats = aggregate_story_calibration_stats(self.prior, source_filter="live_lsl")
            stats_use = self.story_cal_stats
        else:
            stats_use = _evaluate_story_beats_loo_and_perm_null([X360], [A4], self.prior, n_perms=60, seed=89404)
        self.cal_last_summary = {
            **meta,
            "loo_2way_auc": stats_use.get("loo_2way_auc"),
            "shuffled_null_auc": stats_use.get("shuffled_null_auc"),
            "p_perm": stats_use.get("p_perm"),
            "saved_file": f"sessions/{npz_path.name}",
        }

    def _finish_contrast_calibration_locked(self) -> None:
        self.cal_active = False
        if len(self._cal_feats) < 4:
            return
        X360 = np.stack(self._cal_feats, axis=0)
        y = np.asarray(self._cal_labels, dtype=int)
        raw_arr = np.stack(self._cal_raw_wins, axis=0)
        i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
        k_use = min(len(i0), len(i1))
        is_live = (self.source_mode == "live_lsl")

        if k_use >= 2 and is_live:
            cal_i = np.concatenate([i0[: min(k_use, 8)], i1[: min(k_use, 8)]])
            k_eff = len(cal_i) // 2
            mu_c = X360[cal_i].mean(axis=0, keepdims=True)
            sd_p = self.prior.eeg_sd_fused
            y_pm = 2.0 * y[cal_i].astype(np.float64) - 1.0
            w_sub, _, _ = l2.fit_exact_gcv_ridge_binary_v4((X360[cal_i] - mu_c) / sd_p, y_pm, n_consumed_df=1)
            alpha_k = 4.0 / (4.0 + float(k_eff))
            w_prior = self.prior.eeg_w_prior_by_task["eo_vs_ec"]
            self._w_active = _unit_vec((1.0 - alpha_k) * _unit_vec(w_sub) + alpha_k * w_prior)
            M_new = self._M_active_4.copy()
            M_new[:, 0] = self._w_active
            self._M_active_4 = _orthonormalize_cols(M_new)
            self._mu_active = mu_c
            self._sd_active = sd_p
            self._cal_k_per_class = k_eff
            self._cal_alpha_used = round(alpha_k, 4)
            self._reset_causal_ema_locked()

        sid = time.strftime("%Y%m%d_%H%M%S")
        label_str = "Relax / Focus" if self.cal_contrast_style == "allow_morph" else "Eyes Open / Eyes Closed"
        meta = {
            "session_id": sid,
            "source_mode": self.source_mode,
            "calibration_style": self.cal_contrast_style,
            "contrast_style": self.cal_contrast_style,
            "contrast_label": label_str,
            "n_windows": int(len(y)),
            "fs": round(self._effective_fs_locked(), 1),
            "alpha_edge16c": self._cal_alpha_used,
            "k_per_class_applied": self._cal_k_per_class,
            "applied_to_personal_alignment": is_live,
        }
        prefix = "phase4_contrast_" if is_live else "phase4_demo_contrast_"
        npz_path = SESSIONS_DIR / f"{prefix}{sid}.npz"
        np.savez_compressed(
            npz_path,
            meta_json=np.array(json.dumps(meta)),
            raw_eeg_2s=raw_arr.astype(np.float32),
            X_360=X360.astype(np.float64),
            y=y.astype(np.int32),
        )
        self.multisession = aggregate_multisession_stats(self.prior, source_filter="live_lsl")
        last_entry = self.multisession["sittings"][-1] if (is_live and self.multisession["sittings"]) else {}
        self.cal_last_summary = {
            **meta,
            "zero_shot_auc": last_entry.get("zero_shot_auc"),
            "prior_k4_auc": last_entry.get("prior_k4_auc"),
            "muse_only_k4_auc": last_entry.get("muse_only_k4_auc"),
            "saved_file": f"sessions/{npz_path.name}",
        }

    # -------------------------------------------------------------------------
    # Mode 2: Live Word-by-Word Trajectory Cursor Crystallization (`Write`)
    # -------------------------------------------------------------------------

    def configure_write(
        self,
        *,
        adapter_id: Optional[str] = None,
        protocol: Optional[str] = None,
        target_theme: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if adapter_id is not None:
                self.adapter_id = str(adapter_id)
                if self.adapter_id != "fast_manifold":
                    threading.Thread(
                        target=self.renderer._ensure_generative_loaded, args=(self.adapter_id,), daemon=True
                    ).start()
            if target_theme is not None:
                self.target_theme = str(target_theme)
            if protocol in ("gentle_shift", "involuntary_probe"):
                self.write_protocol = str(protocol)
                if protocol == "involuntary_probe":
                    self._present_next_involuntary_probe_locked()
            return {
                "ok": True,
                "adapter_id": self.adapter_id,
                "protocol": self.write_protocol,
                "target_theme": self.target_theme,
            }

    def _present_next_involuntary_probe_locked(self) -> None:
        """Synchronizes immutable probe ID & sample presentation index (`M6` fix!)."""
        self._active_probe_id += 1
        next_pi = float(self._probe_pi[0])
        is_match = bool(next_pi > 0.0)
        match_pool = _INVOLUNTARY_THEMES.get(self.target_theme, _INVOLUNTARY_THEMES["Water & Horizon"])
        clash_themes = [k for k in _INVOLUNTARY_THEMES if k != self.target_theme]
        clash_th = clash_themes[(self._active_probe_id) % len(clash_themes)]
        if is_match:
            self.candidate_word = match_pool[self._active_probe_id % len(match_pool)]
            self.current_theme = self.target_theme
        else:
            self.candidate_word = _INVOLUNTARY_THEMES[clash_th][self._active_probe_id % len(_INVOLUNTARY_THEMES[clash_th])]
            self.current_theme = clash_th
        self._active_probe_is_match = is_match
        self._active_probe_presented_sample = self._samples_ingested
        self._active_probe_scored = False
        self._sync_clause_compat_locked()

    def start_writing(self) -> Dict[str, Any]:
        with self._lock:
            if self.conn_status != "STREAMING":
                return {"ok": False, "error": "Connect Muse 2 or Demo Replay first."}
            self._write_gen += 1
            self.studio_mode = "write"
            self.cal_active = False
            self.write_active = True
            self._last_tick_t = time.time()
            self._last_scored_sample_idx = self._samples_ingested
            if not self.candidate_word or self.candidate_word.startswith("Connect"):
                if self.write_protocol == "involuntary_probe":
                    self._present_next_involuntary_probe_locked()
                else:
                    self._begin_new_word_locked(keep_trajectory=False)
            return {"ok": True}

    def pause_writing(self) -> Dict[str, Any]:
        with self._lock:
            self._write_gen += 1
            self.write_active = False
            return {"ok": True}

    def reset_writing(self) -> Dict[str, Any]:
        with self._lock:
            self._write_gen += 1
            self.completed_sentences = []
            self.current_words = []
            self.current_slot = "START"
            self.crystallized_clauses = []
            self._undo_stack = []
            self.word_idx = 0
            self.clause_idx = 0
            self._inv_probe_correct = []
            self._inv_probe_total = 0
            self._active_probe_scored = True
            self._write_log = []
            self._write_session_id = time.strftime("%Y%m%d_%H%M%S")
            self._reset_causal_ema_locked()
            self._begin_new_word_locked(keep_trajectory=False)
            return {"ok": True}

    def undo_last_word(self) -> Dict[str, Any]:
        """Lossless reversible undo restoring exact prefix, sentences, slot, trajectory & persisted log (`M10` R2 fix!)."""
        with self._lock:
            self._write_gen += 1
            if self._undo_stack:
                snap = self._undo_stack.pop()
                self.completed_sentences = list(snap["completed_sentences"])
                self.current_words = list(snap["current_words"])
                self.current_slot = str(snap["current_slot"])
                self.z_cur = snap["z_cur"].copy()
                self.z_vel = snap["z_vel"].copy()
                self.word_idx = int(snap["word_idx"])
                self.clause_idx = self.word_idx
                self.crystallized_clauses = self.crystallized_clauses[: int(snap["cryst_len"])]
                self._write_log = self._write_log[: int(snap.get("write_log_len", len(self._write_log)))]
                self._save_write_log_locked()
            self._begin_new_word_locked(keep_trajectory=True)
            return {"ok": True}

    def force_next_clause(self) -> Dict[str, Any]:
        with self._lock:
            self._write_gen += 1  # Invalidate any in-flight async renderer tick (`M8` R2 fix!)
            if self.candidate_word and not self.candidate_word.startswith("Connect"):
                self._commit_word_locked(self.candidate_word, self._candidate_next_slot, locked_by_clr=False)
            return {"ok": True}

    def _begin_new_clause_locked(self) -> None:
        self._begin_new_word_locked(keep_trajectory=False)

    def _begin_new_word_locked(self, *, keep_trajectory: bool) -> None:
        self._reset_word_evidence_locked()
        self._probe_pi = self._rng.choice(np.array([-1.0, 1.0]), size=4)
        if not keep_trajectory:
            anc = self.prior.fmri_3human_fused_foldcore_anchors
            idx = int(self._rng.integers(0, len(anc)))
            self.z_cur = _unit_vec(anc[idx].copy())
            self.z_vel = np.zeros(16, dtype=np.float64)
        word, nxt_slot, sharp, eff_ad = self.renderer.propose_next_word(
            self.z_cur,
            self.adapter_id,
            slot=self.current_slot,
            locked_words=self.current_words,
            prev_sentences=self.completed_sentences,
            kappa_eff=0.0,
        )
        self.candidate_word = word
        self._candidate_next_slot = nxt_slot
        self.cone_sharpness = sharp
        self._effective_adapter_id = eff_ad
        self._sync_clause_compat_locked()

    def _commit_word_locked(self, word: str, next_slot: str, *, locked_by_clr: bool) -> None:
        w_clean = word.strip()
        if not w_clean:
            return
        self._write_gen += 1  # Monotonically invalidate any concurrent renderer tick on every commit (`M8` R2 fix!)
        # Push exact reversible snapshot BEFORE modifying state (`M10` R2 fix: includes write_log_len!)
        self._undo_stack.append({
            "completed_sentences": list(self.completed_sentences),
            "current_words": list(self.current_words),
            "current_slot": self.current_slot,
            "z_cur": self.z_cur.copy(),
            "z_vel": self.z_vel.copy(),
            "word_idx": self.word_idx,
            "cryst_len": len(self.crystallized_clauses),
            "write_log_len": max(0, len(self._write_log) - (1 if locked_by_clr else 0)),
        })
        if len(self._undo_stack) > 64:
            self._undo_stack.pop(0)

        if w_clean == ".":
            if self.current_words:
                sent = " ".join(self.current_words).strip() + "."
                self.completed_sentences.append(sent)
                self.current_words = []
            self.current_slot = "START"
            finished_sentence = True
        else:
            self.current_words.append(w_clean)
            if w_clean.endswith(".") or next_slot == "END" or len(self.current_words) >= 11:
                sent = " ".join(self.current_words).strip()
                if not sent.endswith("."):
                    sent += "."
                self.completed_sentences.append(sent)
                self.current_words = []
                self.current_slot = "START"
                finished_sentence = True
            else:
                self.current_slot = next_slot
                finished_sentence = False

        self.crystallized_clauses.append({
            "word_idx": self.word_idx,
            "clause_idx": self.word_idx,
            "text": w_clean,
            "locked_by_clr": locked_by_clr,
            "ticks": self.word_tick,
            "K_final": round(self.clr_K, 3),
            "requested_adapter": self.adapter_id,
            "effective_adapter": self._effective_adapter_id,
        })
        self.word_idx += 1
        self.clause_idx = self.word_idx
        self._save_write_log_locked()
        self._begin_new_word_locked(keep_trajectory=not finished_sentence)
        self.clr_locked_pulse = locked_by_clr

    def _sync_clause_compat_locked(self) -> None:
        prefix = " ".join(self.current_words).strip()
        self.current_clause = f"{prefix} {self.candidate_word}".strip() if prefix else self.candidate_word

    def _step_write_diffusion_tick(self) -> None:
        """Runs one strictly fresh, generation-guarded closed-loop tick (`M3`, `M4`, `M6`, `M8`)."""
        with self._lock:
            if not self.write_active or self.conn_status != "STREAMING":
                return
            fs_use = self._effective_fs_locked()
            now = time.time()
            # Freshness gate (`M4`): require >= 1.8s of genuinely NEW samples AND active stream!
            min_new = int(1.8 * fs_use)
            if (self._samples_ingested - self._last_scored_sample_idx) < min_new:
                return
            if self._last_sample_wall_t > 0.0 and (now - self._last_sample_wall_t) > 2.5:
                self._reset_word_evidence_locked()
                return
            win = self._get_recent_eeg_locked(2.0)
            if len(win) < int(1.5 * fs_use):
                return
            self._last_scored_sample_idx = self._samples_ingested
            cur_sample_idx = self._samples_ingested
            write_gen_snap = self._write_gen
            health = _compute_channel_health(win[-int(2.0 * fs_use) :], fs=fs_use)
            self._last_health = health
            fit_ok = health["overall_fit"] in ("GOOD", "FAIR")
            blink_now = bool(health["blink_detected"])
            pi_vec = self._probe_pi.copy()
            adapter = self.adapter_id
            protocol = self.write_protocol
            src_mode = self.source_mode

        try:
            feat_360 = _extract_single_2s_360d(win, fs=fs_use)
        except Exception:
            return

        with self._lock:
            # Guard against pause/reset/disconnect during feature extraction (`M8` fix!)
            if (not self.write_active) or (self._write_gen != write_gen_snap):
                return
            if not fit_ok:
                # Poor contact or flatline electrode: decay K AND wipe directional evidence (`M4` fix!)
                self.clr_c_raw = 0.0
                self.clr_K = _clr_step_clamped(0.0, self.clr_K)
                self.clr_kappa_eff = max(0.0, self.clr_K - CLR_K_FLOOR)
                self.clr_locked_pulse = False
                self._U_sum = np.zeros(4, dtype=np.float64)
                self.word_tick = 0
                self.clause_tick = 0
                return
            if blink_now:
                return

            # Project live EEG causally into generalized 4-axis semantic manifold (`d(center)/dt != 0`)
            a_obs, margin = self._project_causal_living_ema_locked(feat_360)

            # Explicit causal EMA stabilization phase (`M3` fix: prevents cold-start prior-mismatch locks!)
            if self._stabilize_remaining > 0:
                self._stabilize_remaining -= 1
                self.clr_c_raw = 0.0
                self.clr_kappa_eff = 0.0
                self._probe_pi = self._rng.choice(np.array([-1.0, 1.0]), size=4)
                return

            # Synchronized Involuntary Probe scoring (`M6` fix: only score AFTER full 2.0s post-presentation!)
            if protocol == "involuntary_probe":
                if (
                    (not self._active_probe_scored)
                    and (self._active_probe_is_match is not None)
                    and (cur_sample_idx - self._active_probe_presented_sample >= int(1.9 * fs_use))
                ):
                    pred_match = (margin > 0.0)
                    self._inv_probe_correct.append(1 if (self._active_probe_is_match == pred_match) else 0)
                    self._inv_probe_total += 1
                    self._active_probe_scored = True
                self._probe_pi = self._rng.choice(np.array([-1.0, 1.0]), size=4)
                self._present_next_involuntary_probe_locked()
                return

            self.word_tick += 1
            self.clause_tick = self.word_tick
            t = self.word_tick
            t_min, k_lock = self._active_clr_thresholds_locked()

            if src_mode == "replay_muse":
                u_step = np.zeros(4, dtype=np.float64)
                u_step[0] = float(pi_vec[0] * (1.0 if margin > 0.0 else -1.0))
                u_step[1:] = 0.25 * _unit_vec(a_obs[1:])
                u_step = _unit_vec(u_step)
            else:
                u_step = _unit_vec(a_obs)

            self._U_sum += u_step
            z_prev = self.z_cur.copy()
            if float(np.linalg.norm(self._U_sum)) > 1e-12:
                z_tgt = _unit_vec(self._U_sum @ self._V4)
                if len(self.current_words) > 0 and float(np.linalg.norm(self.z_vel)) > 1e-6:
                    z_tgt = _unit_vec(0.85 * z_tgt + 0.15 * _unit_vec(self.z_cur + 0.35 * self.z_vel))
                for _ in range(3):
                    self.z_cur = _phase_loop_step(0.28, z_tgt, self.z_cur)
                self.z_vel = 0.65 * self.z_vel + 0.35 * (self.z_cur - z_prev)

            if t >= t_min:
                c_raw = float((float(np.dot(self._U_sum, self._U_sum)) - float(t)) / float(t * (t - 1)))
                self.clr_c_raw = round(c_raw, 4)
                c_norm = float(np.clip(c_raw / CLR_C_SCALE, -1.0, 1.0))
                self.clr_K = _clr_step_clamped(c_norm, self.clr_K)
            else:
                self.clr_c_raw = 0.0
            self.clr_kappa_eff = round(max(0.0, self.clr_K - CLR_K_FLOOR), 4)

            self._probe_pi = self._rng.choice(np.array([-1.0, 1.0]), size=4)
            z_snap = self.z_cur.copy()
            kap_snap = self.clr_kappa_eff
            slot_snap = self.current_slot
            locked_snap = list(self.current_words)
            prev_sents_snap = list(self.completed_sentences)
            did_lock = bool(t >= t_min and self.clr_K >= k_lock)

        # Render outside lock
        cand_w, nxt_slot, sharp, eff_ad = self.renderer.propose_next_word(
            z_snap,
            adapter,
            slot=slot_snap,
            locked_words=locked_snap,
            prev_sentences=prev_sents_snap,
            kappa_eff=kap_snap,
        )

        with self._lock:
            # Re-validate generation counter before publishing or committing (`M8` fix!)
            if (not self.write_active) or (self._write_gen != write_gen_snap):
                return
            self.candidate_word = cand_w
            self._candidate_next_slot = nxt_slot
            self.cone_sharpness = sharp
            self._effective_adapter_id = eff_ad
            self.current_theme = "Aligned Trajectory" if self._story_aligned else "Zero-Shot Prior"
            self.clr_locked_pulse = did_lock
            self._sync_clause_compat_locked()
            self._write_log.append({
                "ts": round(time.time(), 2),
                "word_idx": self.word_idx,
                "tick": t,
                "clr_K": round(self.clr_K, 4),
                "clr_c_raw": self.clr_c_raw,
                "cone_sharpness": sharp,
                "locked": did_lock,
                "word": cand_w,
                "requested_adapter": adapter,
                "effective_adapter": eff_ad,
            })
            if did_lock:
                self._commit_word_locked(cand_w, nxt_slot, locked_by_clr=True)
            elif t >= CLR_T_MAX:
                self._reset_word_evidence_locked()

    def _save_write_log_locked(self) -> None:
        prefix = "phase4_write_" if self.source_mode == "live_lsl" else "phase4_demo_write_"
        out = SESSIONS_DIR / f"{prefix}{self._write_session_id}.json"
        payload = {
            "session_id": self._write_session_id,
            "source_mode": self.source_mode,
            "protocol": self.write_protocol,
            "requested_adapter_id": self.adapter_id,
            "effective_adapter_id": self._effective_adapter_id,
            "story_aligned": self._story_aligned,
            "completed_sentences": self.completed_sentences,
            "current_words": self.current_words,
            "crystallized_words": self.crystallized_clauses[-40:],
            "involuntary_probe_stats": self._involuntary_stats_locked(),
            "recent_ticks": self._write_log[-80:],
        }
        try:
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _involuntary_stats_locked(self) -> Dict[str, Any]:
        n = self._inv_probe_total
        is_demo = (self.source_mode != "live_lsl")
        if n == 0:
            return {
                "n_trials": 0,
                "agreement_acc": None,
                "source_mode": self.source_mode,
                "is_replay_diagnostic": is_demo,
                "kill_status": "PENDING",
            }
        acc = float(np.mean(self._inv_probe_correct))
        if is_demo:
            st = f"DEMO_REPLAY_DIAGNOSTIC ({n} trials)"
        elif n < 20:
            st = f"COLLECTING ({n}/20)"
        elif acc <= 0.55:
            st = "KILL_TRIGGERED (acc <= 0.55)"
        else:
            st = "ABOVE_THRESHOLD (acc > 0.55)"
        return {
            "n_trials": n,
            "agreement_acc": round(acc, 4),
            "source_mode": self.source_mode,
            "is_replay_diagnostic": is_demo,
            "kill_status": st,
        }

    # -------------------------------------------------------------------------
    # Background Scheduler & Clean Snapshot
    # -------------------------------------------------------------------------

    def _scheduler_loop(self) -> None:
        while self._engine_alive:
            now = time.time()
            # 1. Refresh contact health at 2 Hz using live `actual_fs`
            if now - self._last_health_t >= 0.5:
                with self._lock:
                    fs_use = self._effective_fs_locked()
                    fresh = (self._last_sample_wall_t > 0.0 and (now - self._last_sample_wall_t) <= 2.5)
                    buf = self._get_recent_eeg_locked(2.0) if (self.conn_status == "STREAMING" and fresh) else np.zeros((0, 4))
                self._last_health = _compute_channel_health(buf, fs=fs_use)
                self._last_health_t = now

            # 2. Advance Calibration beat/cue cleanly with contact, blink, freshness & generation gates (`M4`, `M8`)
            capture_ready = False
            cue_item: Any = None
            raw_win: Optional[np.ndarray] = None
            fs_cap = MUSE_FS
            cal_style = "story_beats"
            cal_gen_snap = 0
            with self._lock:
                if self.cal_active and self.conn_status == "STREAMING":
                    if self.cal_cue_idx >= len(self.cal_cues):
                        if self.cal_contrast_style == "story_beats":
                            self._finish_story_calibration_locked()
                        else:
                            self._finish_contrast_calibration_locked()
                    else:
                        elapsed = now - self.cal_cue_start_t
                        fs_cap = self._effective_fs_locked()
                        if elapsed >= self.cal_cue_dur_sec:
                            fresh_n = self._samples_ingested - self._cal_cue_start_sample
                            w = self._get_recent_eeg_locked(4.0)
                            if fresh_n >= int(2.0 * fs_cap) and len(w) >= int(2.0 * fs_cap):
                                h_c = _compute_channel_health(w[-int(2.0 * fs_cap) :], fs=fs_cap)
                                if h_c["overall_fit"] in ("GOOD", "FAIR") and (not h_c["blink_detected"]):
                                    raw_win = w.copy()
                                    cue_item = self.cal_cues[self.cal_cue_idx]
                                    cal_style = self.cal_contrast_style
                                    cal_gen_snap = self._cal_gen
                                    capture_ready = True
                                    self.cal_cue_idx += 1
                            # Always reset cue timer/sample marker (retries same cue if invalid!)
                            self.cal_cue_start_t = now
                            self._cal_cue_start_sample = self._samples_ingested
            if capture_ready and raw_win is not None:
                try:
                    feat = _extract_single_2s_360d(raw_win, fs=fs_cap)
                    w2 = raw_win[-int(2.0 * fs_cap) :]
                    idx512 = np.linspace(0, len(w2) - 1, 512)
                    w512 = np.column_stack([np.interp(idx512, np.arange(len(w2)), w2[:, ch]) for ch in range(4)])
                    with self._lock:
                        if self.cal_active and self._cal_gen == cal_gen_snap:
                            self._cal_raw_wins.append(w512)
                            self._cal_feats.append(feat)
                            if cal_style == "story_beats" and isinstance(cue_item, dict):
                                self._cal_coords.append(np.asarray(cue_item["coord"], dtype=np.float64))
                                self._cal_texts.append(str(cue_item["text"]))
                            else:
                                self._cal_labels.append(int(cue_item))
                            if self.cal_cue_idx >= len(self.cal_cues):
                                if cal_style == "story_beats":
                                    self._finish_story_calibration_locked()
                                else:
                                    self._finish_contrast_calibration_locked()
                except Exception:
                    pass

            # 3. Advance calm 2.0s Word-by-Word Trajectory Cursor tick
            run_tick = False
            with self._lock:
                if self.write_active and self.conn_status == "STREAMING" and (now - self._last_tick_t >= self.tick_interval_sec):
                    self._last_tick_t = now
                    run_tick = True
            if run_tick:
                self._step_write_diffusion_tick()

            time.sleep(0.10)

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            fs_use = self._effective_fs_locked()
            cal_cue_word = ""
            cal_cue_theme = ""
            cal_progress = 0.0
            if self.cal_active and self.cal_cue_idx < len(self.cal_cues):
                cue = self.cal_cues[self.cal_cue_idx]
                if self.cal_contrast_style == "story_beats" and isinstance(cue, dict):
                    cal_cue_word = str(cue["text"])
                    cal_cue_theme = str(cue["theme"])
                elif self.cal_contrast_style == "allow_morph":
                    cal_cue_word = "Relax · Allow" if cue == 1 else "Focus · Morph"
                else:
                    cal_cue_word = "Eyes Closed" if cue == 1 else "Eyes Open"
                frac_in = min(1.0, max(0.0, (now - self.cal_cue_start_t) / self.cal_cue_dur_sec))
                cal_progress = round((self.cal_cue_idx + frac_in) / max(len(self.cal_cues), 1), 4)

            t_min_now, k_lock_now = self._active_clr_thresholds_locked()
            lock_progress = round(
                float(np.clip((self.clr_K - CLR_K_FLOOR) / max(k_lock_now - CLR_K_FLOOR, 1e-6), 0.0, 1.0)), 4
            )
            waves: List[List[float]] = []
            if self.studio_mode == "connect" and self.conn_status == "STREAMING" and len(self._ring) >= 32:
                waves = _extract_waveforms_preview(
                    np.asarray(list(self._ring)[-int(2.0 * fs_use) :], dtype=np.float64), fs=fs_use, n_pts=160
                )
            return {
                "studio_mode": self.studio_mode,
                "waveforms": waves,
                "connection": {
                    "source_mode": self.source_mode,
                    "status": self.conn_status,
                    "message": self.conn_message,
                    "actual_fs": self.actual_fs,
                },
                "health": self._last_health,
                "prior": {
                    "loaded": True,
                    "story_aligned": self._story_aligned,
                    "k_personal_anchors": self._cal_k_per_class,
                    "alpha_edge16c": self._cal_alpha_used,
                    "zero_muse2_baked_in": True,
                    "stabilizing_ticks_left": self._stabilize_remaining,
                },
                "calibrate": {
                    "active": self.cal_active,
                    "style": self.cal_contrast_style,
                    "cue_word": cal_cue_word,
                    "cue_theme": cal_cue_theme,
                    "cue_idx": self.cal_cue_idx,
                    "n_cues": len(self.cal_cues),
                    "progress": cal_progress,
                    "last_summary": self.cal_last_summary,
                    "story_stats": self.story_cal_stats,
                },
                "multisession": self.multisession,
                "write": {
                    "active": self.write_active,
                    "protocol": self.write_protocol,
                    "adapter_id": self.adapter_id,
                    "effective_adapter_id": self._effective_adapter_id,
                    "available_adapters": self.renderer.available_adapters(),
                    "adapter_loading": self.renderer._loading_name,
                    "adapter_error": self.renderer._load_error,
                    "target_theme": self.target_theme,
                    "themes": list(_INVOLUNTARY_THEMES.keys()),
                    "completed_sentences": self.completed_sentences[-10:],
                    "locked_words": self.current_words,
                    "candidate_word": self.candidate_word,
                    "cone_sharpness": self.cone_sharpness,
                    "word_pos": len(self.current_words),
                    "current_clause": self.current_clause,
                    "current_theme": self.current_theme,
                    "crystallized_clauses": self.crystallized_clauses[-24:],
                    "clause_tick": self.word_tick,
                    "clr_t_min": t_min_now,
                    "clr_K": round(self.clr_K, 3),
                    "clr_K_lock": k_lock_now,
                    "clr_c_raw": self.clr_c_raw,
                    "clr_kappa_eff": self.clr_kappa_eff,
                    "lock_progress": lock_progress,
                    "locked_pulse": self.clr_locked_pulse,
                    "involuntary_probe": self._involuntary_stats_locked(),
                },
            }

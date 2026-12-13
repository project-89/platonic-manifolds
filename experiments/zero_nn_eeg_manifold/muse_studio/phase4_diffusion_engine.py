#!/usr/bin/env python3
"""
Phase 4 Minimalist Closed-Loop "Reading-as-Writing" Diffusion Engine (`phase4_diffusion_engine.py`).

Core Philosophy:
  "No AI, No Neural Networks, All Physics / Math / Geometry."
  Living Lattice (`dK/dt != 0`, `d(center)/dt != 0`) backed by kernel-checked Lean 4
  `Edge 16c`, `Edge 23`, `Edge 25a–25d`, `Edge 26a–26d`, and `Edge 27a–27c`:
    - Loads the prebuilt 102.8 KB 4-modality Zero-NN Brain Manifold Prior
      (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`, ZERO Muse 2 data baked in!)
      in < 15 ms via `UnifiedZeroNNBrainPrior.load()`.
    - Live `actual_fs`-tracked 60 Hz & 120 Hz pre-notch (fixes Bluetooth LSL clock drift such as
      258.6 Hz vs nominal 256.0 Hz on dry behind-the-ear Muse 2 sensors `TP9` / `TP10`).
    - Mode 1 (`calibrate`):
        * Default (`story_beats`): ~84-second **Story-Beat Semantic Manifold Calibration**
          (24 crisp 4–6 word story beats spanning all 4 orthogonal axes `±e_0..±e_3` of the
          generalized 3-human + Broderick-EEG manifold `fmri_3human_fused_V4 ⊂ S^{15}`).
          Analytically computes your personal-to-generalized `Edge 16c` projector `M_you: R^360 -> R^4`
          and reports honest leave-one-beat-out 2-way semantic alignment AUC vs. 200-perm shuffled null!
        * Optional (`allow_morph` | `eo_ec`): 90s randomized binary contrast capture + multi-session CI.
    - Mode 2 (`write`): Live **Word-by-Word Trajectory Cursor Crystallization**:
        * Projects every live 2.0s EEG window through your aligned `Edge 16c` manifold map `M_you -> S^{15}`
          with strictly causal Living EMA drift tracking (`d(center)/dt != 0`);
        * Tracks trajectory convergence on `S^3 ⊂ S^{15}` via the exact unbiased spherical order-parameter
          U-statistic `U_t = (||sum u_tau||^2 - t) / (t*(t-1))` (`E[U_t] = 0` on white noise -> fail-closed!);
        * Prefix-conditioned **1-word-at-a-time** steering across all 4 swappable verbalizers:
            - `fast_manifold` (instant `< 2 ms` pure-physics grammatical word-transition lattice in `S^{15}`),
            - `wave14a` (100% Zero-NN `Wave 14A` + `Edge 23` 128-fiber next-word steering, cached per prefix),
            - `gpt2_124m` (quarantined pure-NumPy `GPT-2 124M` + `Edge 23` next-word steering, cached per prefix),
            - `qwen25_0p5b` (quarantined pure-NumPy `Qwen2.5-0.5B` + `Edge 23` next-word steering, cached per prefix).
        * First word of a sentence starts uncertain (widest cone, `t_min=6, K_lock=2.10`); each locked word
          narrows the language cone and clarifies trajectory so subsequent words lock smoothly like typing.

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
# Analytically verified over 1,000 white-noise episodes: <= 0.5% false lock rate across all word positions!
CLR_T_MIN_START = 6
CLR_T_MIN_CLARIFIED = 4
CLR_K_FLOOR = 0.05
CLR_K0 = 0.55
CLR_K_LOCK_START = 2.05
CLR_K_LOCK_CLARIFIED = 1.75
CLR_ETA_K = 1.20
CLR_R_COORD = 12.0
CLR_C_SCALE = 0.35
CLR_T_MAX = 16
CLR_K_LOCK = CLR_K_LOCK_START  # Public nominal lock ceiling alias for compatibility


# =============================================================================
# 1. Pure-Physics Primitives (Exact Lean `Edge 26` / `Edge 27` Formulas)
# =============================================================================

def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > EPS else np.zeros_like(v)


def _orthonormalize_cols(M: np.ndarray) -> np.ndarray:
    """QR-orthonormalizes columns of `M (D, r)` preserving column sign alignment so noise stays isotropic."""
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
    """
    Exact 2-way semantic retrieval AUC across all distinct-target pairs `(i, j)`:
      `1[cos(z_pred_i, z_true_i) > cos(z_pred_i, z_true_j)]` (0.5 on ties).
    """
    P = ubp._unit_rows(np.asarray(Z_pred, dtype=np.float64))
    T = ubp._unit_rows(np.asarray(Z_true, dtype=np.float64))
    S = P @ T.T  # (N, N)
    TT = T @ T.T
    wins, total = 0.0, 0.0
    n = len(P)
    for i in range(n):
        si = S[i, i]
        for j in range(n):
            if i == j or TT[i, j] > 0.98:
                continue  # skip identical-target beats
            total += 1.0
            if si > S[i, j] + 1e-12:
                wins += 1.0
            elif abs(si - S[i, j]) <= 1e-12:
                wins += 0.5
    return float(wins / total) if total > 0.0 else 0.5


def _notch_60hz(x: np.ndarray, fs: float = MUSE_FS) -> np.ndarray:
    """
    Removes 60 Hz (& 120 Hz harmonic) AC mains hum cleanly using the LIVE measured `fs`
    (crucial on Bluetooth LSL Muse 2 where real sample rate can sit at ~258.6 Hz instead of 256.0 Hz!).
    `Q=10` gives a clean +/-3 Hz stopband around 60 Hz with zero distortion inside 1–44 Hz EEG.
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
    4-channel Muse 2 contact quality check calibrated for dry behind-the-ear rubber sensors
    (`TP9`, `TP10`) with live `actual_fs`-tracked 60 Hz pre-notch.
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
    if usable == 4 and good >= 3:
        overall = "GOOD"
    elif usable >= 3:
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
    for the trailing 2.0s window (using live `actual_fs` 60 Hz pre-notch before resampling to 128 Hz).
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
        if p.exists():
            return p
    return None


# =============================================================================
# 2. Story-Beat Semantic Calibration Bank (24 Crisp Beats Spanning ±e_0..±e_3)
# =============================================================================

# Exact isotropic, zero-mean 4-axis semantic frame on `fmri_3human_fused_V4 ⊂ S^{15}`:
#   Axis 0 (+1 Water/Coast/Open Horizon   vs  -1 Room/City/Interior Craft)
#   Axis 1 (+1 People/Voice/Warm Memory   vs  -1 Solitude/Stone/Wilderness)
#   Axis 2 (+1 Motion/Wind/Urgent Journey vs  -1 Stillness/Pause/Anchor)
#   Axis 3 (+1 Light/Clarity/Music        vs  -1 Night/Shadow/Depth)
# Condition number = 1.000 (`A^T A = 6 * I_4`, `mean(A) = 0`) — zero collinearity!

STORY_CALIBRATION_BEATS: List[Dict[str, Any]] = [
    # Axis 0 (+e_0): Water / Horizon
    {"id": "a0_p1", "axis_idx": 0, "sign": +1, "coord": [1.0, 0.0, 0.0, 0.0], "theme": "Water & Horizon", "text": "Salt mist drifts across dark water."},
    {"id": "a0_p2", "axis_idx": 0, "sign": +1, "coord": [1.0, 0.0, 0.0, 0.0], "theme": "Water & Horizon", "text": "Waves fold softly along wet stones."},
    {"id": "a0_p3", "axis_idx": 0, "sign": +1, "coord": [1.0, 0.0, 0.0, 0.0], "theme": "Water & Horizon", "text": "Silver tide pulls the wooden pier."},
    # Axis 0 (-e_0): Room / Threshold / Craft
    {"id": "a0_m1", "axis_idx": 0, "sign": -1, "coord": [-1.0, 0.0, 0.0, 0.0], "theme": "Room & Craft", "text": "Warm lamp light fills the kitchen."},
    {"id": "a0_m2", "axis_idx": 0, "sign": -1, "coord": [-1.0, 0.0, 0.0, 0.0], "theme": "Room & Craft", "text": "Fresh ink dries on heavy paper."},
    {"id": "a0_m3", "axis_idx": 0, "sign": -1, "coord": [-1.0, 0.0, 0.0, 0.0], "theme": "Room & Craft", "text": "A brass key turns the lock."},
    # Axis 1 (+e_1): People / Warm Voice
    {"id": "a1_p1", "axis_idx": 1, "sign": +1, "coord": [0.0, 1.0, 0.0, 0.0], "theme": "People & Voice", "text": "My father laughed at the doorway."},
    {"id": "a1_p2", "axis_idx": 1, "sign": +1, "coord": [0.0, 1.0, 0.0, 0.0], "theme": "People & Voice", "text": "Two old friends spoke in whispers."},
    {"id": "a1_p3", "axis_idx": 1, "sign": +1, "coord": [0.0, 1.0, 0.0, 0.0], "theme": "People & Voice", "text": "She poured warm tea for everyone."},
    # Axis 1 (-e_1): Solitude / Pines / Stone
    {"id": "a1_m1", "axis_idx": 1, "sign": -1, "coord": [0.0, -1.0, 0.0, 0.0], "theme": "Solitude & Stone", "text": "Tall pines stand silent in frost."},
    {"id": "a1_m2", "axis_idx": 1, "sign": -1, "coord": [0.0, -1.0, 0.0, 0.0], "theme": "Solitude & Stone", "text": "Granite cliffs hold the empty sky."},
    {"id": "a1_m3", "axis_idx": 1, "sign": -1, "coord": [0.0, -1.0, 0.0, 0.0], "theme": "Solitude & Stone", "text": "No footsteps cross the snowfield today."},
    # Axis 2 (+e_2): Motion / Journey / Wind
    {"id": "a2_p1", "axis_idx": 2, "sign": +1, "coord": [0.0, 0.0, 1.0, 0.0], "theme": "Motion & Wind", "text": "Fast footsteps echoed down the alley."},
    {"id": "a2_p2", "axis_idx": 2, "sign": +1, "coord": [0.0, 0.0, 1.0, 0.0], "theme": "Motion & Wind", "text": "The train tore through heavy rain."},
    {"id": "a2_p3", "axis_idx": 2, "sign": +1, "coord": [0.0, 0.0, 1.0, 0.0], "theme": "Motion & Wind", "text": "He sprinted uphill against sharp wind."},
    # Axis 2 (-e_2): Stillness / Pause / Rest
    {"id": "a2_m1", "axis_idx": 2, "sign": -1, "coord": [0.0, 0.0, -1.0, 0.0], "theme": "Stillness & Rest", "text": "Everything paused inside the quiet valley."},
    {"id": "a2_m2", "axis_idx": 2, "sign": -1, "coord": [0.0, 0.0, -1.0, 0.0], "theme": "Stillness & Rest", "text": "A smooth stone rests in moss."},
    {"id": "a2_m3", "axis_idx": 2, "sign": -1, "coord": [0.0, 0.0, -1.0, 0.0], "theme": "Stillness & Rest", "text": "The clock stopped breathing at noon."},
    # Axis 3 (+e_3): Light / Clarity / Song
    {"id": "a3_p1", "axis_idx": 3, "sign": +1, "coord": [0.0, 0.0, 0.0, 1.0], "theme": "Light & Music", "text": "Clear morning sunlight broke through clouds."},
    {"id": "a3_p2", "axis_idx": 3, "sign": +1, "coord": [0.0, 0.0, 0.0, 1.0], "theme": "Light & Music", "text": "A bright violin note rang clean."},
    {"id": "a3_p3", "axis_idx": 3, "sign": +1, "coord": [0.0, 0.0, 0.0, 1.0], "theme": "Light & Music", "text": "One clear idea solved the riddle."},
    # Axis 3 (-e_3): Night / Shadow / Depth
    {"id": "a3_m1", "axis_idx": 3, "sign": -1, "coord": [0.0, 0.0, 0.0, -1.0], "theme": "Night & Depth", "text": "Deep shadows gathered under the bridge."},
    {"id": "a3_m2", "axis_idx": 3, "sign": -1, "coord": [0.0, 0.0, 0.0, -1.0], "theme": "Night & Depth", "text": "Faint stars watched the dark sea."},
    {"id": "a3_m3", "axis_idx": 3, "sign": -1, "coord": [0.0, 0.0, 0.0, -1.0], "theme": "Night & Depth", "text": "Midnight fog erased the distant shore."},
]


# =============================================================================
# 3. Pure-Physics Word-by-Word Trajectory Cursor & Swappable Readout Adapters
# =============================================================================

# Grammatical Word-Transition Lattice for Instant Zero-NN `fast_manifold` mode.
# Each entry: `(word, next_slot, 4D_coord_in_V4, base_log_prior)`.
# Notice: Word 1 (START) has a wide 24-word semantic cone across all 4 axes; each locked word
# narrows the grammatical transition cone cleanly, mirroring typing trajectory clarification!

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

# Involuntary reading probe bank (short vivid beats for N400 match/clash audit)
_INVOLUNTARY_THEMES: Dict[str, List[str]] = {
    "Water & Horizon": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 0 and b["sign"] == +1],
    "People & Voice": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 1 and b["sign"] == +1],
    "Motion & Wind": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 2 and b["sign"] == +1],
    "Light & Music": [b["text"] for b in STORY_CALIBRATION_BEATS if b["axis_idx"] == 3 and b["sign"] == +1],
}


def _is_clean_single_word_token(raw_s: str, *, need_leading_space: bool) -> bool:
    """Checks whether a BPE token string represents a clean standalone English word."""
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
    if len(w) < 2 or len(w) > 14:
        return False
    if not w.isalpha():
        return False
    if not need_leading_space and not w[0].isupper():
        return False
    return True


class SwappableWordCursorRenderer:
    """
    Lazy, thread-safe **Word-by-Word Trajectory Cursor** renderer for Phase 4 Muse Studio:
      - `fast_manifold` (instant `< 2 ms`, default): pure-physics grammatical word-transition lattice in `S^{15}`;
      - `wave14a` (100% Zero-NN): prefix-conditioned next-word `Wave 14A` + exact `Edge 23` 128-fiber steering;
      - `gpt2_124m` (quarantined pure-NumPy static verbalizer): prefix-cached `GPT-2 124M` + exact `Edge 23`;
      - `qwen25_0p5b` (quarantined pure-NumPy static verbalizer): prefix-cached `Qwen2.5-0.5B` + exact `Edge 23`.

    Caching `p_clean(prefix_text)` per locked prefix means even `Qwen2.5-0.5B` steers live at ~3 ms/tick
    while your brain settles on the next word!
    """

    def __init__(self, prior: ubp.UnifiedZeroNNBrainPrior) -> None:
        self._lock = threading.Lock()
        self.prior = prior
        self._loaded: Dict[str, Any] = {}
        self._loading_name: Optional[str] = None
        self._load_error: Optional[str] = None
        self._prefix_dist_cache: Dict[Tuple[str, str], np.ndarray] = {}

        # Embed every word in `_FAST_WORD_SLOTS` directly onto `S^{15}` via `fmri_3human_fused_V4`!
        V4 = prior.fmri_3human_fused_V4  # (4, 16)
        self._slot_vecs: Dict[str, np.ndarray] = {}
        for slot, entries in _FAST_WORD_SLOTS.items():
            vecs = [_unit_vec(np.asarray(e[2], dtype=np.float64) @ V4) for e in entries]
            self._slot_vecs[slot] = np.stack(vecs, axis=0)

    def available_adapters(self) -> List[Dict[str, Any]]:
        qwen_ready = (_EXP_DIR / "qwen25_numpy_adapter.py").exists()
        gpt2_ready = (_EXP_DIR / "run_pilot_k10_phase_space_closed_loop_diffusion.py").exists()
        w14_ready = (_EXP_DIR / "run_pilot_k7_fiber_gauge_fluent_brain_voice.py").exists()
        return [
            {"id": "fast_manifold", "label": "Fast Manifold Word-Graph (Instant · Zero-NN)", "available": True, "loaded": True},
            {"id": "wave14a", "label": "Living Mind Wave 14A (Zero-NN · Edge 23)", "available": w14_ready, "loaded": "wave14a" in self._loaded},
            {"id": "gpt2_124m", "label": "GPT-2 124M (Static Fluency · Edge 23)", "available": gpt2_ready, "loaded": "gpt2_124m" in self._loaded},
            {"id": "qwen25_0p5b", "label": "Qwen2.5-0.5B (Static Fluency · Edge 23)", "available": qwen_ready, "loaded": "qwen25_0p5b" in self._loaded},
        ]

    def _ensure_generative_loaded(self, adapter_id: str) -> Optional[Any]:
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
                # Precompute clean single-word masks for GPT-2 / Wave 14A vocab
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
                    self._loaded["qwen25_0p5b"] = ad
                    self._loaded["_qwen_masks"] = (q_cont, q_start)
            with self._lock:
                self._loading_name = None
                return self._loaded.get(adapter_id)
        except Exception as exc:
            with self._lock:
                self._loading_name = None
                self._load_error = f"{adapter_id}: {exc}"
            return None

    def _get_prefix_base_probs(self, adapter_id: str, prefix_text: str) -> Optional[np.ndarray]:
        """Computes (once per unique locked prefix!) the exact next-token base distribution `p_base`."""
        key = (adapter_id, prefix_text)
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
        recent_shown: Sequence[str] = (),
    ) -> Tuple[str, str, float]:
        """
        Proposes ONE live next word at the cursor given locked prefix words + live brain state `z_16`.
        Returns `(word_text, next_slot_for_fast_manifold, cone_sharpness_0_to_1)`.
        """
        u = _unit_vec(z_16)
        n_sent_words = len(locked_words)

        # --- 1. Fast Manifold Word-Graph (instant pure-physics fallback & default) ---
        def _fast_word() -> Tuple[str, str, float]:
            cur_slot = slot if slot in _FAST_WORD_SLOTS else "START"
            entries = _FAST_WORD_SLOTS[cur_slot]
            vecs = self._slot_vecs[cur_slot]
            sims = vecs @ u  # exact cosine on S^{15}
            priors = np.asarray([e[3] for e in entries], dtype=np.float64)
            beta = 2.6 + 1.8 * float(np.clip(kappa_eff, 0.0, 2.0))
            logits = priors + beta * sims
            # Gentle strike-depression against repeating exact previous word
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
            return word, nxt_slot, round(sharpness, 3)

        if adapter_id == "fast_manifold":
            return _fast_word()

        ad = self._loaded.get(adapter_id)
        if ad is None:
            if self._loading_name != adapter_id:
                threading.Thread(target=self._ensure_generative_loaded, args=(adapter_id,), daemon=True).start()
            return _fast_word()

        # --- 2. Live Prefix-Conditioned Next-Word Steering (`Wave 14A` / `GPT-2` / `Qwen2.5`) ---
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
                    # After a prior sentence period, capitalize next sentence starter cleanly
                    valid_mask = valid_mask & np.asarray(
                        [bool(len(ad.id2str[i]) >= 3 and ad.id2str[i][1].isupper()) for i in range(ad.v_size)],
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
                        [bool(len(eng.tok.id2str[i]) >= 3 and eng.tok.id2str[i][1].isupper()) for i in range(eng.v_size)],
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

            # Exact `Edge 23` 128-fiber Legendre KL-budget vertical gauge projection (~3 ms!)
            kap = float(np.clip(0.8 + kappa_eff, 0.0, 2.0))
            e_brain = np.zeros_like(p_clean)
            if kap > 1e-4:
                mu_e = float(np.mean(open_e))
                sd_e = float(np.std(open_e)) + 1e-6
                e_brain[open_ids] = np.clip((open_e - mu_e) / sd_e, -4.0, 4.5)
                q_dist, _ = k7.solve_fiber_gauge_kl_budget_batched(
                    p_clean[None, :], e_brain[None, :], layout, kap, budget_mode="open_scaled"
                )
                q = q_dist[0]
            else:
                q = p_clean

            # On an empty sentence start (`n_sent_words == 0`), gently prefer semantically steerable
            # open-class openers over frozen closed-class "The" so the first word visibly responds to `z(t)`!
            if is_sent_start and kap > 1e-4:
                # Score title-case words via their lowercase open-class semantic vector if present
                q_open = np.zeros_like(q)
                open_mask_v = np.zeros(len(q), dtype=bool)
                open_mask_v[open_ids] = True
                # Keep words that either sit in open_ids OR whose lowercase space-prefixed form sits in open_ids
                top_start = np.argpartition(p_clean, -80)[-80:]
                str_to_open_e = {
                    id2str[int(oid)].strip().lower(): float(e_brain[int(oid)])
                    for oid in open_ids
                }
                for tid in top_start:
                    w_low = id2str[int(tid)].strip().lower()
                    eb = str_to_open_e.get(w_low)
                    if eb is not None:
                        q_open[int(tid)] = p_clean[int(tid)] * math.exp(float(np.clip(0.85 * kap * eb, -6.0, 6.0)))
                if float(np.sum(q_open)) > 1e-12:
                    q = q_open / float(np.sum(q_open))

            # Suppress exact repetition of immediately preceding locked word
            last_w = locked_words[-1].lower().strip(".,") if locked_words else ""
            top_k = np.argpartition(q, -16)[-16:]
            top_k = top_k[np.argsort(-q[top_k])]
            chosen_tid = int(top_k[0])
            for tid in top_k:
                cand_w = id2str[int(tid)].strip()
                if not cand_w:
                    continue
                if cand_w.lower() == last_w:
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
            # Normalized cone sharpness across top-16 candidates
            q16 = q[top_k]
            q16 = q16 / max(float(np.sum(q16)), 1e-300)
            H16 = -float(np.sum(q16 * np.log(np.maximum(q16, 1e-300))))
            sharpness = float(np.clip(1.0 - H16 / math.log(16.0), 0.0, 1.0))
            return word_out, nxt_slot, round(sharpness, 3)
        except Exception as exc:
            with self._lock:
                self._load_error = f"cursor({adapter_id}): {exc}"
            return _fast_word()


# =============================================================================
# 4. Multi-Session Aggregator (Story-Beat Alignment + Binary Contrast Sittings)
# =============================================================================

def aggregate_story_calibration_stats(prior: ubp.UnifiedZeroNNBrainPrior) -> Dict[str, Any]:
    """
    Scans all saved `sessions/phase4_storycal_*.npz` sittings and computes honest pooled
    leave-one-beat-out (LOO) 2-way semantic alignment AUC vs. 200-permutation shuffled null!
    """
    files = sorted(SESSIONS_DIR.glob("phase4_storycal_*.npz"))
    if not files:
        return {
            "n_sittings": 0,
            "n_total_beats": 0,
            "loo_2way_auc": None,
            "shuffled_null_auc": None,
            "status_text": "Read 24 short story beats (~84s) to align your Muse 2 onto the generalized 16D manifold.",
        }

    Xs, As = [], []
    for fp in files:
        try:
            z = np.load(fp, allow_pickle=False)
            X360 = np.asarray(z["X_360"], dtype=np.float64)
            A4 = np.asarray(z["A_4"], dtype=np.float64)
            if len(X360) >= 8 and A4.shape == (len(X360), 4):
                # Per-sitting centering removes cross-reseat DC baseline offset causally
                Xs.append((X360 - X360.mean(axis=0, keepdims=True)) / prior.eeg_sd_fused)
                As.append(A4)
        except Exception:
            continue

    if not Xs:
        return {
            "n_sittings": 0,
            "n_total_beats": 0,
            "loo_2way_auc": None,
            "shuffled_null_auc": None,
            "status_text": "Read 24 short story beats (~84s) to align your Muse 2 onto the generalized 16D manifold.",
        }

    X_all = np.vstack(Xs)
    A_all = np.vstack(As)
    V4 = prior.fmri_3human_fused_V4
    Z_true = A_all @ V4
    n = len(X_all)

    # Exact closed-form Ridge LOO prediction on `S^{15}` (zero leakage!)
    lam = 60.0
    # Dual kernel `K = X X^T` (N x N) is instant even for 200+ beats!
    K_mat = X_all @ X_all.T
    inv_M = np.linalg.inv(K_mat + lam * np.eye(n))
    H_diag = np.diag(K_mat @ inv_M)
    A_hat = K_mat @ (inv_M @ A_all)
    # Exact Hat-matrix LOO formula: `a_hat_{-i} = (a_hat_i - H_ii a_i) / (1 - H_ii)`
    denom = np.maximum(1.0 - H_diag, 1e-6)[:, None]
    A_loo = (A_hat - H_diag[:, None] * A_all) / denom
    Z_loo = A_loo @ V4
    loo_auc = _two_way_semantic_auc(Z_loo, Z_true)

    # Honest 200-permutation shuffled null
    rng = np.random.default_rng(89404)
    nulls = []
    for _ in range(200):
        perm = rng.permutation(n)
        nulls.append(_two_way_semantic_auc(Z_loo, Z_true[perm]))
    null_mean = float(np.mean(nulls))
    p_perm = float(np.mean(np.asarray(nulls) >= loo_auc))

    return {
        "n_sittings": len(Xs),
        "n_total_beats": int(n),
        "loo_2way_auc": round(loo_auc, 4),
        "shuffled_null_auc": round(null_mean, 4),
        "p_perm": round(p_perm, 4),
        "status_text": f"{len(Xs)} story sitting(s) · {n} beats · LOO alignment {loo_auc:.3f} vs null {null_mean:.3f} (p={p_perm:.3f})",
    }


def aggregate_multisession_stats(prior: ubp.UnifiedZeroNNBrainPrior) -> Dict[str, Any]:
    """Aggregates optional binary contrast sittings (`sessions/phase4_contrast_*.npz`)."""
    files = sorted(SESSIONS_DIR.glob("phase4_contrast_*.npz"))
    if not files:
        return {
            "n_sittings": 0,
            "n_total_windows": 0,
            "sittings": [],
            "pooled_zero_shot_auc": None,
            "pooled_prior_k4_auc": None,
            "pooled_muse_only_k4_auc": None,
            "pooled_prior_k4_p_bal": None,
            "pooled_prior_k4_p_bal_ci95": None,
            "error_bar_status": "Optional binary contrast sittings tighten multi-session 95% CIs.",
        }

    sittings_meta: List[Dict[str, Any]] = []
    all_zs_s, all_zs_y = [], []
    all_pr_s, all_ow_s, all_k4_y = [], [], []
    for fp in files:
        try:
            z = np.load(fp, allow_pickle=False)
            X360 = np.asarray(z["X_360"], dtype=np.float64)
            y = np.asarray(z["y"], dtype=int)
            meta = json.loads(str(z["meta_json"].item()))
            if len(y) < 8 or len(np.unique(y)) < 2:
                continue
            zs = prior.score_zero_shot_causal_online(X360, task="eo_vs_ec", ref_mode="native", use_fused_stats=True)["causal_ema_drift_tracker"]
            zs_auc = _roc_auc_binary(y, zs)
            all_zs_s.append(zs)
            all_zs_y.append(y)

            i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
            k_c = min(4, len(i0) // 2, len(i1) // 2)
            pr_auc, ow_auc = None, None
            if k_c >= 2 and len(i0) > k_c + 1 and len(i1) > k_c + 1:
                cal_i = np.concatenate([i0[:k_c], i1[:k_c]])
                used_set = set(cal_i.tolist()) | {int(i0[k_c]), int(i1[k_c])}
                te_i = np.asarray([idx for idx in range(len(y)) if idx not in used_set], dtype=int)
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
        out["error_bar_status"] = f"{n_sit} sitting(s) · {len(yp)} held-out windows · ±{half_w*100:.1f}% half-width"
    return out


# =============================================================================
# 5. Main Phase 4 Minimalist Diffusion Studio Engine
# =============================================================================

class Phase4DiffusionEngine:
    """
    Minimalist real-time engine powering Phase 4 Muse Studio:
      - Prebuilt 102.8 KB 4-modality Zero-NN Brain Manifold Prior loaded on boot;
      - Live `actual_fs`-tracked 60 Hz notch for clean dry ear-sensor (`TP9`/`TP10`) lock;
      - Mode 1 (`Calibrate`): Default **Story-Beat Semantic Manifold Calibration** (24 crisp 4–6 word
        story beats spanning `±e_0..±e_3` of `fmri_3human_fused_V4 ⊂ S^{15}`) -> analytic `Edge 16c`
        personal manifold projector `M_you -> R^4` + honest LOO alignment AUC vs. 200-perm null;
      - Mode 2 (`Write`): **Word-by-Word Trajectory Cursor Crystallization** steered by your aligned
        `S^{15}` trajectory + prefix-narrowed `Fast Manifold` / `Wave 14A` / `GPT-2` / `Qwen2.5-0.5B`!
    """

    def __init__(self, prior_path: Path = ubp.DEFAULT_PRIOR_PATH) -> None:
        self._lock = threading.RLock()
        self.prior = ubp.UnifiedZeroNNBrainPrior.load(prior_path)
        self.renderer = SwappableWordCursorRenderer(self.prior)

        # Acquisition state
        self._running = False
        self._acq_thread: Optional[threading.Thread] = None
        self._muselsl_proc: Optional[subprocess.Popen[str]] = None
        self.source_mode: str = "disconnected"
        self.conn_status: str = "IDLE"
        self.conn_message: str = "Connect Muse 2 or start Demo Replay."
        self.actual_fs: float = 0.0
        self._ring: Deque[List[float]] = deque(maxlen=int(MUSE_FS * 20))
        self._ring_ts: Deque[float] = deque(maxlen=int(MUSE_FS * 20))
        self._replay_eo: Optional[np.ndarray] = None
        self._replay_ec: Optional[np.ndarray] = None
        self._replay_cursor: int = 0
        self._last_health: Dict[str, Any] = _compute_channel_health(np.zeros((0, 4)))
        self._last_health_t: float = 0.0

        # Active studio mode (`connect` | `calibrate` | `write`)
        self.studio_mode: str = "connect"

        # 4-Axis Personal-to-Generalized Manifold Projector `M_active_4 ∈ R^{360 x 4}` (orthonormalized!)
        prior_cols = np.column_stack([
            self.prior.eeg_w_prior_by_task["eo_vs_ec"],
            self.prior.eeg_w_prior_by_task["rest_vs_imagery"],
            self.prior.eeg_w_prior_by_task["left_vs_right"],
            self.prior.eeg_w_prior_by_task["fists_vs_feet"],
        ])
        self._M_prior_4: np.ndarray = _orthonormalize_cols(prior_cols)
        self._M_active_4: np.ndarray = self._M_prior_4.copy()
        self._w_active: np.ndarray = self.prior.eeg_w_prior_by_task["eo_vs_ec"].copy()
        self._mu_active: np.ndarray = self.prior.eeg_mu_fused.copy()
        self._sd_active: np.ndarray = self.prior.eeg_sd_fused.copy()
        self._cal_k_per_class: int = 0
        self._cal_alpha_used: float = 1.0
        self._story_aligned: bool = False

        # Strictly Causal Living EMA (`d(center)/dt != 0`)
        self._ema_mu: np.ndarray = self._mu_active.copy()
        self._ema_a: np.ndarray = np.zeros(4, dtype=np.float64)
        self._ema_s: float = 0.0
        self._ema_n: int = 0
        self._ema_alpha: float = 0.08
        self._ema_warmup: float = 4.0

        # Mode 1: Calibration state (default = `story_beats`; optional `allow_morph` / `eo_ec`)
        self.cal_active: bool = False
        self.cal_contrast_style: str = "story_beats"
        self.cal_cues: List[Any] = []
        self.cal_cue_idx: int = 0
        self.cal_cue_start_t: float = 0.0
        self.cal_cue_dur_sec: float = 3.5
        self._cal_raw_wins: List[np.ndarray] = []
        self._cal_feats: List[np.ndarray] = []
        self._cal_labels: List[int] = []
        self._cal_coords: List[np.ndarray] = []
        self._cal_texts: List[str] = []
        self.cal_last_summary: Optional[Dict[str, Any]] = None
        self.story_cal_stats: Dict[str, Any] = aggregate_story_calibration_stats(self.prior)
        self.multisession: Dict[str, Any] = aggregate_multisession_stats(self.prior)

        # Mode 2: Word-by-Word Trajectory Cursor Crystallization (`Write`)
        self.write_active: bool = False
        self.write_protocol: str = "gentle_shift"  # `gentle_shift` (Word Cursor) | `involuntary_probe` (N400/ErrP)
        self.adapter_id: str = "fast_manifold"
        self.target_theme: str = "Water & Horizon"
        self._rng = np.random.default_rng(int(time.time()) & 0xFFFF)
        self._V4 = self.prior.fmri_3human_fused_V4  # (4, 16) orthonormal basis
        self.z_cur: np.ndarray = _unit_vec(self.prior.fmri_3human_fused_foldcore_anchors[0].copy())
        self.z_vel: np.ndarray = np.zeros(16, dtype=np.float64)

        # Sentence & word cursor state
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

        # Compatibility aliases (kept for tests & session logs)
        self.clause_idx: int = 0
        self.clause_tick: int = 0
        self.current_clause: str = "Connect Muse 2 or press Demo to begin."
        self.current_theme: str = "Ready"
        self.crystallized_clauses: List[Dict[str, Any]] = []
        self._inv_probe_correct: List[int] = []
        self._inv_probe_total: int = 0
        self._write_session_id: str = time.strftime("%Y%m%d_%H%M%S")
        self._write_log: List[Dict[str, Any]] = []

        # Hydrate prior personal story alignment automatically if saved sittings already exist!
        self._try_load_saved_story_alignment_locked()

        # Background engine heartbeat thread (clean 10 Hz scheduler)
        self._engine_alive = True
        self._tick_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._tick_thread.start()

    def _effective_fs_locked(self) -> float:
        return float(self.actual_fs) if 180.0 <= float(self.actual_fs) <= 360.0 else MUSE_FS

    def _active_clr_thresholds_locked(self) -> Tuple[int, float]:
        """
        Two-cone trajectory clarification schedule:
          - Word 0 (empty prefix, widest cone): highest patience (`t_min=6, K_lock=2.10`);
          - Words 1+ (prefix narrows grammar cone + geodesic momentum): settles smoothly faster
            down to verified safe floor (`t_min=4, K_lock=1.75`, <= 0.5% white-noise false lock!).
        """
        k_w = len(self.current_words)
        t_min = max(CLR_T_MIN_CLARIFIED, CLR_T_MIN_START - min(k_w, 2))
        k_lock = max(CLR_K_LOCK_CLARIFIED, CLR_K_LOCK_START - 0.12 * min(k_w, 3))
        return int(t_min), round(float(k_lock), 3)

    # -------------------------------------------------------------------------
    # Hardware & Replay Connection
    # -------------------------------------------------------------------------

    def disconnect(self) -> None:
        with self._lock:
            self._running = False
            self.cal_active = False
            self.write_active = False
            proc = self._muselsl_proc
            self._muselsl_proc = None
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
        with self._lock:
            self.source_mode = mode
            self._ring.clear()
            self._ring_ts.clear()
            self._reset_causal_ema_locked()
            self._running = True
            self.conn_status = "CONNECTING"

        if mode == "live_lsl":
            self.conn_message = "Scanning for Muse 2 EEG stream..."
            self._acq_thread = threading.Thread(
                target=self._run_live_lsl_loop, args=(auto_launch_muselsl,), daemon=True
            )
            self._acq_thread.start()
        elif mode == "replay_muse":
            p = _resolve_canonical_muse_npz()
            if p is None:
                with self._lock:
                    self._running = False
                    self.conn_status = "ERROR"
                    self.conn_message = "Canonical Muse 2 dataset not found."
                return {"ok": False, "error": self.conn_message}
            d = np.load(p, allow_pickle=True)
            with self._lock:
                self._replay_eo = np.asarray(d["rest_eo"], dtype=np.float64)[:, :4]
                self._replay_ec = np.asarray(d["rest_ec"], dtype=np.float64)[:, :4]
                self._replay_cursor = 512  # Skip t=0..2s recording startup transient
                self.conn_status = "STREAMING"
                self.conn_message = "Demo Replay (Real Recorded Muse 2)"
            self._acq_thread = threading.Thread(target=self._run_replay_loop, daemon=True)
            self._acq_thread.start()
        elif mode == "white_noise":
            with self._lock:
                self.conn_status = "STREAMING"
                self.conn_message = "White Noise Control (CLR Fail-Closed Test)"
            self._acq_thread = threading.Thread(target=self._run_noise_loop, daemon=True)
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

    def _run_live_lsl_loop(self, auto_launch_muselsl: bool) -> None:
        try:
            from pylsl import StreamInlet, resolve_byprop
        except Exception as exc:
            with self._lock:
                self.conn_status = "ERROR"
                self.conn_message = f"pylsl unavailable ({exc}). Launch via ./launch_muse_studio.sh."
            return
        launched = False
        inlet = None
        while self._running and inlet is None:
            streams = resolve_byprop("type", "EEG", timeout=2.0)
            if streams:
                inlet = StreamInlet(streams[0], max_buflen=10)
                with self._lock:
                    self.conn_status = "STREAMING"
                    self.conn_message = f"Muse 2 Live ({inlet.info().name()})"
                break
            if auto_launch_muselsl and not launched:
                launched = True
                self._spawn_muselsl()
            else:
                with self._lock:
                    self.conn_message = "Waiting for Muse 2... Turn headband on nearby."
        if inlet is None:
            return
        rate_win: Deque[float] = deque(maxlen=256)
        while self._running:
            try:
                chunk, _ = inlet.pull_chunk(timeout=0.08, max_samples=64)
                now = time.time()
                if chunk:
                    n = len(chunk)
                    with self._lock:
                        fs_est = self._effective_fs_locked()
                        for idx, row in enumerate(chunk):
                            ts = now - (n - 1 - idx) / fs_est
                            self._ring.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])] if len(row) >= 4 else [0.0] * 4)
                            self._ring_ts.append(ts)
                            rate_win.append(ts)
                        if len(rate_win) >= 32:
                            dt_span = max(rate_win[-1] - rate_win[0], 1e-3)
                            raw_fs = (len(rate_win) - 1) / dt_span
                            if 180.0 <= raw_fs <= 360.0:
                                self.actual_fs = round(raw_fs, 1)
                        self.conn_status = "STREAMING"
            except Exception:
                time.sleep(0.15)

    def _run_replay_loop(self) -> None:
        """Streams real recorded Muse 2 `rest_eo` / `rest_ec` chunks cleanly."""
        chunk_n = 16
        dt = chunk_n / MUSE_FS
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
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
                now = time.time()
                for idx in range(len(block)):
                    self._ring.append(block[idx].tolist())
                    self._ring_ts.append(now - (len(block) - 1 - idx) / MUSE_FS)
                self.actual_fs = MUSE_FS
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

    def _run_noise_loop(self) -> None:
        """Streams pure Gaussian white noise (`22 uV` std) to verify fail-closed CLR suppression live."""
        chunk_n = 16
        dt = chunk_n / MUSE_FS
        rng = np.random.default_rng(7701)
        while self._running:
            t0 = time.perf_counter()
            block = rng.normal(0.0, 22.0, size=(chunk_n, 4))
            now = time.time()
            with self._lock:
                for idx in range(chunk_n):
                    self._ring.append(block[idx].tolist())
                    self._ring_ts.append(now - (chunk_n - 1 - idx) / MUSE_FS)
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
    # Strictly Causal Zero-Label Living EMA (`d(center)/dt != 0`)
    # -------------------------------------------------------------------------

    def _reset_causal_ema_locked(self) -> None:
        self._ema_mu = self._mu_active.copy()
        self._ema_a = np.zeros(4, dtype=np.float64)
        self._ema_s = 0.0
        self._ema_n = 0

    def _score_causal_living_ema_locked(self, feat_360: np.ndarray) -> float:
        """Strictly causal scalar scorer (scores BEFORE updating past EMA state!)."""
        a_vec, s_scalar = self._project_causal_living_ema_locked(feat_360)
        _ = a_vec
        return s_scalar

    def _project_causal_living_ema_locked(self, feat_360: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Maps a single 360D feature vector causally into the generalized 4-axis semantic manifold
        `a_out ∈ R^4` (and 1D contrast scalar `s_out`) using STRICTLY PAST EMA center & drift
        BEFORE updating `(ema_mu, ema_a, ema_s)`. Zero future leak!
        """
        x = np.asarray(feat_360, dtype=np.float64).reshape(1, 360)
        z_std = (x - self._ema_mu) / self._sd_active
        a_raw = (z_std @ self._M_active_4).reshape(4)
        s_raw = float((z_std @ self._w_active).item())

        a_out = a_raw - self._ema_a
        s_out = s_raw - self._ema_s

        # Update living center & drift strictly AFTER scoring
        self._ema_n += 1
        w_new = 1.0 / (self._ema_warmup + float(self._ema_n))
        self._ema_mu = (1.0 - w_new) * self._ema_mu + w_new * x
        if self._ema_n == 1:
            self._ema_a = 0.25 * a_raw
            self._ema_s = 0.25 * s_raw
        else:
            self._ema_a = (1.0 - self._ema_alpha) * self._ema_a + self._ema_alpha * a_raw
            self._ema_s = (1.0 - self._ema_alpha) * self._ema_s + self._ema_alpha * s_raw
        return a_out, s_out

    def _fit_edge16c_4axis_projector_locked(self, X360: np.ndarray, A4: np.ndarray) -> None:
        """
        Analytic `Edge 16c` personal-to-generalized manifold alignment (`R^360 -> R^4 ↪ S^{15}`):
          For each orthogonal semantic axis `j ∈ {0..3}` of `fmri_3human_fused_V4`, solves closed-form
          GCV Ridge on your recorded story beats and blends analytically (`alpha = 4 / (4 + k_eff)`)
          with our 4-modality generalized EEG prior!
        """
        mu_c = X360.mean(axis=0, keepdims=True)
        sd_p = self.prior.eeg_sd_fused
        X_std = (X360 - mu_c) / sd_p
        k_eff = max(1, len(X360) // 4)
        alpha_k = 4.0 / (4.0 + float(k_eff))

        cols = []
        for j in range(4):
            y_j = A4[:, j]
            nz = np.where(np.abs(y_j) > 1e-6)[0]
            if len(nz) >= 4:
                w_sub, _, _ = l2.fit_exact_gcv_ridge_binary_v4(X_std[nz], y_j[nz], n_consumed_df=1)
                w_blend = _unit_vec((1.0 - alpha_k) * _unit_vec(w_sub) + alpha_k * self._M_prior_4[:, j])
            else:
                w_blend = self._M_prior_4[:, j].copy()
            cols.append(w_blend)

        self._M_active_4 = _orthonormalize_cols(np.column_stack(cols))
        self._mu_active = mu_c
        self._sd_active = sd_p
        self._cal_k_per_class = k_eff
        self._cal_alpha_used = round(alpha_k, 4)
        self._story_aligned = True
        self._reset_causal_ema_locked()

    def _try_load_saved_story_alignment_locked(self) -> None:
        """Loads pooled personal story alignment automatically on boot if sittings exist."""
        files = sorted(SESSIONS_DIR.glob("phase4_storycal_*.npz"))
        if not files:
            return
        Xs, As = [], []
        for fp in files[-5:]:
            try:
                z = np.load(fp, allow_pickle=False)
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
            self.cal_active = True
            return {
                "ok": True,
                "style": self.cal_contrast_style,
                "n_cues": len(self.cal_cues),
                "duration_sec": round(len(self.cal_cues) * self.cal_cue_dur_sec, 1),
            }

    def stop_contrast_calibration(self) -> Dict[str, Any]:
        with self._lock:
            self.cal_active = False
            return {"ok": True}

    def _finish_story_calibration_locked(self) -> None:
        self.cal_active = False
        if len(self._cal_feats) < 8:
            return
        X360 = np.stack(self._cal_feats, axis=0)
        A4 = np.stack(self._cal_coords, axis=0)
        raw_arr = np.stack(self._cal_raw_wins, axis=0)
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
        }
        npz_path = SESSIONS_DIR / f"phase4_storycal_{sid}.npz"
        np.savez_compressed(
            npz_path,
            meta_json=np.array(json.dumps(meta)),
            raw_eeg_2s=raw_arr.astype(np.float32),
            X_360=X360.astype(np.float64),
            A_4=A4.astype(np.float64),
            beat_texts=np.array(self._cal_texts, dtype=object),
        )
        self.story_cal_stats = aggregate_story_calibration_stats(self.prior)
        self.cal_last_summary = {
            **meta,
            "loo_2way_auc": self.story_cal_stats.get("loo_2way_auc"),
            "shuffled_null_auc": self.story_cal_stats.get("shuffled_null_auc"),
            "p_perm": self.story_cal_stats.get("p_perm"),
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

        if k_use >= 2:
            cal_i = np.concatenate([i0[: min(k_use, 8)], i1[: min(k_use, 8)]])
            k_eff = len(cal_i) // 2
            mu_c = X360[cal_i].mean(axis=0, keepdims=True)
            sd_p = self.prior.eeg_sd_fused
            y_pm = 2.0 * y[cal_i].astype(np.float64) - 1.0
            w_sub, _, _ = l2.fit_exact_gcv_ridge_binary_v4((X360[cal_i] - mu_c) / sd_p, y_pm, n_consumed_df=1)
            alpha_k = 4.0 / (4.0 + float(k_eff))
            w_prior = self.prior.eeg_w_prior_by_task["eo_vs_ec"]
            self._w_active = _unit_vec((1.0 - alpha_k) * _unit_vec(w_sub) + alpha_k * w_prior)
            # Also refresh axis 0 of the 4-axis projector cleanly while preserving orthogonality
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
        }
        npz_path = SESSIONS_DIR / f"phase4_contrast_{sid}.npz"
        np.savez_compressed(
            npz_path,
            meta_json=np.array(json.dumps(meta)),
            raw_eeg_2s=raw_arr.astype(np.float32),
            X_360=X360.astype(np.float64),
            y=y.astype(np.int32),
        )
        self.multisession = aggregate_multisession_stats(self.prior)
        last_entry = self.multisession["sittings"][-1] if self.multisession["sittings"] else {}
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
            if protocol in ("gentle_shift", "involuntary_probe"):
                self.write_protocol = str(protocol)
            if target_theme is not None:
                self.target_theme = str(target_theme)
            return {
                "ok": True,
                "adapter_id": self.adapter_id,
                "protocol": self.write_protocol,
                "target_theme": self.target_theme,
            }

    def start_writing(self) -> Dict[str, Any]:
        with self._lock:
            if self.conn_status != "STREAMING":
                return {"ok": False, "error": "Connect Muse 2 or Demo Replay first."}
            self.studio_mode = "write"
            self.cal_active = False
            self.write_active = True
            self._last_tick_t = time.time() - self.tick_interval_sec + 0.4
            if not self.candidate_word:
                self._begin_new_word_locked(keep_trajectory=False)
            return {"ok": True}

    def pause_writing(self) -> Dict[str, Any]:
        with self._lock:
            self.write_active = False
            return {"ok": True}

    def reset_writing(self) -> Dict[str, Any]:
        with self._lock:
            self.completed_sentences = []
            self.current_words = []
            self.current_slot = "START"
            self.crystallized_clauses = []
            self.word_idx = 0
            self.clause_idx = 0
            self._inv_probe_correct = []
            self._inv_probe_total = 0
            self._write_log = []
            self._write_session_id = time.strftime("%Y%m%d_%H%M%S")
            self._reset_causal_ema_locked()
            self._begin_new_word_locked(keep_trajectory=False)
            return {"ok": True}

    def undo_last_word(self) -> Dict[str, Any]:
        with self._lock:
            if self.current_words:
                self.current_words.pop()
                self.current_slot = "START" if not self.current_words else "POST_VERB"
                if self.crystallized_clauses:
                    self.crystallized_clauses.pop()
            elif self.completed_sentences:
                last_s = self.completed_sentences.pop().rstrip(".")
                self.current_words = last_s.split()[:-1]
                self.current_slot = "START" if not self.current_words else "OBJ_DET"
            self._begin_new_word_locked(keep_trajectory=True)
            return {"ok": True}

    def force_next_clause(self) -> Dict[str, Any]:
        """Locks the current glowing candidate word immediately (`Return` key) and advances cursor."""
        with self._lock:
            if self.candidate_word:
                self._commit_word_locked(self.candidate_word, self._candidate_next_slot, locked_by_clr=False)
            return {"ok": True}

    def _begin_new_clause_locked(self) -> None:
        self._begin_new_word_locked(keep_trajectory=False)

    def _begin_new_word_locked(self, *, keep_trajectory: bool) -> None:
        self.word_tick = 0
        self.clause_tick = 0
        self.clr_K = CLR_K0
        self.clr_c_raw = 0.0
        self.clr_kappa_eff = 0.0
        self.clr_locked_pulse = False
        self._U_sum = np.zeros(4, dtype=np.float64)
        self._probe_pi = self._rng.choice(np.array([-1.0, 1.0]), size=4)
        if not keep_trajectory:
            anc = self.prior.fmri_3human_fused_foldcore_anchors
            idx = int(self._rng.integers(0, len(anc)))
            self.z_cur = _unit_vec(anc[idx].copy())
            self.z_vel = np.zeros(16, dtype=np.float64)
        word, nxt_slot, sharp = self.renderer.propose_next_word(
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
        self._sync_clause_compat_locked()

    def _commit_word_locked(self, word: str, next_slot: str, *, locked_by_clr: bool) -> None:
        w_clean = word.strip()
        if not w_clean:
            return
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
        })
        self.word_idx += 1
        self.clause_idx = self.word_idx
        self._save_write_log_locked()
        # Keep brain trajectory momentum within a sentence; gently relax between sentences!
        self._begin_new_word_locked(keep_trajectory=not finished_sentence)
        self.clr_locked_pulse = locked_by_clr

    def _sync_clause_compat_locked(self) -> None:
        prefix = " ".join(self.current_words).strip()
        self.current_clause = f"{prefix} {self.candidate_word}".strip() if prefix else self.candidate_word

    def _step_write_diffusion_tick(self) -> None:
        """Runs one 2.0s closed-loop trajectory steering + spherical S^3 blind CLR latch tick."""
        with self._lock:
            if not self.write_active or self.conn_status != "STREAMING":
                return
            fs_use = self._effective_fs_locked()
            win = self._get_recent_eeg_locked(4.0)
            if len(win) < int(1.5 * fs_use):
                return
            health = _compute_channel_health(win[-int(2.0 * fs_use) :], fs=fs_use)
            self._last_health = health
            fit_ok = health["overall_fit"] in ("GOOD", "FAIR")
            blink_now = bool(health["blink_detected"])
            pi_vec = self._probe_pi.copy()
            adapter = self.adapter_id
            protocol = self.write_protocol
            target_theme = self.target_theme
            src_mode = self.source_mode

        try:
            feat_360 = _extract_single_2s_360d(win, fs=fs_use)
        except Exception:
            return

        with self._lock:
            if not self.write_active:
                return
            # Fail closed silently on poor electrode contact; skip natural human eye blink without poisoning U-stat!
            if not fit_ok:
                self.clr_c_raw = 0.0
                self.clr_K = _clr_step_clamped(0.0, self.clr_K)
                self.clr_kappa_eff = max(0.0, self.clr_K - CLR_K_FLOOR)
                self.clr_locked_pulse = False
                return
            if blink_now:
                return

            self.word_tick += 1
            self.clause_tick = self.word_tick
            t = self.word_tick
            t_min, k_lock = self._active_clr_thresholds_locked()

            # Project live EEG causally into generalized 4-axis semantic manifold (`d(center)/dt != 0`)
            a_obs, margin = self._project_causal_living_ema_locked(feat_360)

            # On demo replay (single EO/EC contrast), unwrap blind polarity `pi_vec[0]` cleanly so replay
            # exercises the exact same spherical S^3 U-statistic without constant-offset bias!
            if src_mode == "replay_muse":
                u_step = np.zeros(4, dtype=np.float64)
                u_step[0] = float(pi_vec[0] * (1.0 if margin > 0.0 else -1.0))
                u_step[1:] = 0.25 * _unit_vec(a_obs[1:])
                u_step = _unit_vec(u_step)
            else:
                u_step = _unit_vec(a_obs)

            # Track Involuntary N400/ErrP probe accuracy against pre-registered `p <= 0.55` kill condition
            if protocol == "involuntary_probe":
                is_match = (self.current_theme == target_theme)
                pred_match = (margin > 0.0)
                self._inv_probe_correct.append(1 if (is_match == pred_match) else 0)
                self._inv_probe_total += 1

            # Accumulate spherical S^3 trajectory sum + geodesic `Wave 30` phase-space steering
            self._U_sum += u_step
            z_prev = self.z_cur.copy()
            if float(np.linalg.norm(self._U_sum)) > 1e-12:
                z_tgt = _unit_vec(self._U_sum @ self._V4)
                # Blend subtle geodesic velocity carry-over inside a sentence
                if len(self.current_words) > 0 and float(np.linalg.norm(self.z_vel)) > 1e-6:
                    z_tgt = _unit_vec(0.85 * z_tgt + 0.15 * _unit_vec(self.z_cur + 0.35 * self.z_vel))
                for _ in range(3):
                    self.z_cur = _phase_loop_step(0.28, z_tgt, self.z_cur)
                self.z_vel = 0.65 * self.z_vel + 0.35 * (self.z_cur - z_prev)

            # Exact unbiased spherical S^3 order-parameter U-statistic: `E[c_raw] = 0.0` on white noise!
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

        # Render single live candidate word outside lock (~2–4 ms!)
        if protocol == "involuntary_probe":
            next_pi = float(self._probe_pi[0])
            match_pool = _INVOLUNTARY_THEMES.get(target_theme, _INVOLUNTARY_THEMES["Water & Horizon"])
            clash_themes = [k for k in _INVOLUNTARY_THEMES if k != target_theme]
            clash_th = clash_themes[(self.word_idx + t) % len(clash_themes)]
            if next_pi > 0.0:
                cand_w = match_pool[(self.word_idx + t) % len(match_pool)]
                th_out = target_theme
            else:
                cand_w = _INVOLUNTARY_THEMES[clash_th][(self.word_idx + t) % len(_INVOLUNTARY_THEMES[clash_th])]
                th_out = clash_th
            nxt_slot = "END"
            sharp = 0.5
        else:
            cand_w, nxt_slot, sharp = self.renderer.propose_next_word(
                z_snap,
                adapter,
                slot=slot_snap,
                locked_words=locked_snap,
                prev_sentences=prev_sents_snap,
                kappa_eff=kap_snap,
            )
            th_out = "Aligned Trajectory" if self._story_aligned else "Zero-Shot Prior"

        with self._lock:
            self.candidate_word = cand_w
            self._candidate_next_slot = nxt_slot
            self.cone_sharpness = sharp
            self.current_theme = th_out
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
            })
            if did_lock:
                self._commit_word_locked(cand_w, nxt_slot, locked_by_clr=True)
            elif t >= CLR_T_MAX:
                # Fail-closed timeout: never force-lock noise; smoothly reset accumulator!
                self.word_tick = 0
                self.clause_tick = 0
                self.clr_K = CLR_K0
                self.clr_c_raw = 0.0
                self._U_sum = np.zeros(4, dtype=np.float64)

    def _save_write_log_locked(self) -> None:
        out = SESSIONS_DIR / f"phase4_write_{self._write_session_id}.json"
        payload = {
            "session_id": self._write_session_id,
            "source_mode": self.source_mode,
            "protocol": self.write_protocol,
            "adapter_id": self.adapter_id,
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
        if n == 0:
            return {"n_trials": 0, "causal_p": None, "kill_status": "PENDING"}
        p = float(np.mean(self._inv_probe_correct))
        if n < 20:
            st = f"COLLECTING ({n}/20)"
        elif p <= 0.55:
            st = "KILL_TRIGGERED (p <= 0.55)"
        else:
            st = "ABOVE_THRESHOLD (p > 0.55)"
        return {"n_trials": n, "causal_p": round(p, 4), "kill_status": st}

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
                    buf = self._get_recent_eeg_locked(2.0) if self.conn_status == "STREAMING" else np.zeros((0, 4))
                self._last_health = _compute_channel_health(buf, fs=fs_use)
                self._last_health_t = now

            # 2. Advance Calibration beat/cue cleanly
            capture_ready = False
            cue_item: Any = None
            raw_win: Optional[np.ndarray] = None
            fs_cap = MUSE_FS
            cal_style = "story_beats"
            with self._lock:
                if self.cal_active and self.conn_status == "STREAMING":
                    elapsed = now - self.cal_cue_start_t
                    if elapsed >= self.cal_cue_dur_sec:
                        fs_cap = self._effective_fs_locked()
                        w = self._get_recent_eeg_locked(4.0)
                        if len(w) >= int(1.5 * fs_cap):
                            raw_win = w.copy()
                            cue_item = self.cal_cues[self.cal_cue_idx]
                            cal_style = self.cal_contrast_style
                            capture_ready = True
                        self.cal_cue_idx += 1
                        self.cal_cue_start_t = now
            if capture_ready and raw_win is not None:
                try:
                    feat = _extract_single_2s_360d(raw_win, fs=fs_cap)
                    # Normalize stored 2.0s raw window to exact 512 samples for clean `.npz` stacking
                    w2 = raw_win[-int(2.0 * fs_cap) :]
                    idx512 = np.linspace(0, len(w2) - 1, 512)
                    w512 = np.column_stack([np.interp(idx512, np.arange(len(w2)), w2[:, ch]) for ch in range(4)])
                    with self._lock:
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

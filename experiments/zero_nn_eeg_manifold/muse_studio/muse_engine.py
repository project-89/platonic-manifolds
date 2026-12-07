"""
Pure-Physics Real-Time Muse Engine for Continuous Paginated Silent-Reading Calibration.

Zero Neural Networks · Zero Backpropagation · 100% Analytical Oscillator & Riemannian Physics.

Core Calibration Innovation (Pagination-Anchored Sub-Paragraph Trajectory Alignment):
  - Instead of tedious flashcards, the user simply reads a continuous story (built-in 24-page
    "The Observatory of Tides") OR pastes ANY book/article they want to read, pressing `Space`
    or clicking `Next Paragraph` at the end of each paragraph!
  - Every pagination click pins the exact start/end timestamps `[t_start, t_end]` of that paragraph.
  - Inside `[t_start, t_end]`, the engine extracts `K` sequential overlapping `2.0s` `30D`
    `robust_car` Log-Euclidean SPD EEG windows (`U_eeg[0..K-1]`) AND matches them sequentially
    (with monotonic DTW speed-unwarping once >= 4 paragraphs are read!) to the `K` sequential
    sub-paragraph clause vectors (`Z_txt[0..K-1]`) in our frozen 50,257-word `CC_dirJW_50K` atlas!
  - Every single paragraph contributes **5-10 dense trajectory alignment pairs** (vs 1 flat label),
    continuously updating:
      1) TouchID 8-Octant Semantic Coverage Ring (showing which parts of the Platonic manifold
         have rich aligned EEG trajectories vs still need coverage!),
      2) Strict Leave-One-Paragraph-Out (LOPO) Procrustes cross-validation (`lopo_cos`,
         `lopo_2afc` discrimination accuracy, and exact permutation `p`),
      3) Dynamic "Enough Data — Manifold Locked!" detector letting the user know the exact
         moment their calibration lock is ready (with option to keep reading or switch to Live Decode!).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

_STUDIO_DIR = Path(__file__).resolve().parent
_EXP_DIR = _STUDIO_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

from calibration_corpus import (  # noqa: E402
    ReadingPage,
    build_story_corpus,
    compute_sector_atlas_centroids,
    extract_subparagraph_clause_vectors,
    paginate_custom_text,
)
from eeg_zero_nn_physics import (  # noqa: E402
    CLASSIC_3_BANDS,
    EPS,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
    _logm_spd_upper,
    _safe_sosfiltfilt,
    _sos_bandpass,
    adaptive_gram_lockstep_denoise,
    runner_up_contrast_scores,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_c_muse_legacy_strategies_and_streaming import detect_iaf  # noqa: E402
from run_pilot_e2_blind_passage_landmark_calibration import monotonic_dtw_align  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

MUSE_FS = 256.0
CH_NAMES = ["TP9", "AF7", "AF8", "TP10"]
ENGINE_VERSION = "muse_engine_v2_audited"
from eeg_zero_nn_physics import WF_DATA  # noqa: E402
SESSIONS_DIR = _STUDIO_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def build_iaf_3bands(iaf_hz: Optional[float] = None) -> List[Tuple[str, float, float]]:
    """
    Returns 3 non-overlapping physiological EEG bands centered on individual alpha frequency `iaf_hz`
    when calibrated (wiring `self.iaf_hz` cleanly into feature extraction!), or CLASSIC_3_BANDS.
    """
    if iaf_hz is None or not np.isfinite(iaf_hz):
        return list(CLASSIC_3_BANDS)
    iaf = float(np.clip(iaf_hz, 8.0, 12.5))
    a_lo = max(6.5, iaf - 2.0)
    a_hi = min(14.5, iaf + 2.0)
    return [
        ("theta", 4.0, a_lo),
        ("alpha", a_lo, a_hi),
        ("beta", a_hi, 30.0),
    ]


def _preprocess_hum_safe(
    window_eeg: np.ndarray,
    fs: float = MUSE_FS,
    active_channels: Optional[List[int]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    x = np.asarray(window_eeg, dtype=np.float64)
    if active_channels is not None:
        x = x[:, active_channels]
    nyq = 0.5 * fs
    y = x - np.median(x, axis=0, keepdims=True)
    for f0, q in ((60.0, 18.0), (120.0, 25.0)):
        if f0 < nyq * 0.95:
            b_n, a_n = signal.iirnotch(f0 / nyq, Q=q)
            if len(y) > 15:
                y = signal.filtfilt(b_n, a_n, y, axis=0)
    return adaptive_gram_lockstep_denoise(y, fs=fs, mode="bandpass_only")


def fit_rest_congruence(
    rest_eeg: np.ndarray,
    fs: float = MUSE_FS,
    active_channels: Optional[List[int]] = None,
    iaf_hz: Optional[float] = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Fits same-state Riemannian rest-covariance congruence whitening matrices `W_b = C_{rest,b}^{-1/2}`
    (Theorem 1f: for invertible mixing `A`, `Q = W A ∈ O(n)` commutes with `logm` and preserves
    Log-SPD Frobenius distances while rotating raw entrywise coordinates by `Q`)
    AND same-state rest Log-SPD mean `rest_feat_mean` over `2.0s` sub-windows (Theorem 1b).
    """
    clean, _ = _preprocess_hum_safe(rest_eeg, fs=fs, active_channels=active_channels)
    bands = build_iaf_3bands(iaf_hz)
    whiteners: List[np.ndarray] = []
    for _, lo, hi in bands:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, clean, axis=0)
        xb = xb - xb.mean(axis=0, keepdims=True)
        C = (xb.T @ xb) / max(len(xb) - 1, 1)
        C = 0.5 * (C + C.T) + 1e-3 * np.eye(C.shape[0])
        evals, evecs = np.linalg.eigh(C)
        evals = np.maximum(evals, 1e-4)
        W_b = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        whiteners.append(W_b)

    # Compute exact 2.0s sliding-window rest feature mean under the same congruence whitener
    win_n = int(min(2.0 * fs, len(rest_eeg)))
    stride_n = max(int(0.5 * fs), 1)
    starts = list(range(0, max(1, len(rest_eeg) - win_n + 1), stride_n))
    if not starts:
        starts = [0]
    rest_feats = []
    for st in starts:
        sub = rest_eeg[st : st + win_n]
        if len(sub) >= int(1.0 * fs):
            f, _ = extract_hum_safe_logspd(
                sub, fs=fs, active_channels=active_channels, iaf_hz=iaf_hz, rest_whiten=whiteners, rest_feat_mean=None
            )
            rest_feats.append(f)
    rest_mean = np.mean(np.stack(rest_feats, axis=0), axis=0) if rest_feats else np.zeros(0, dtype=np.float64)
    return whiteners, rest_mean


def extract_hum_safe_logspd(
    window_eeg: np.ndarray,
    fs: float = MUSE_FS,
    active_channels: Optional[List[int]] = None,
    iaf_hz: Optional[float] = None,
    rest_whiten: Optional[List[np.ndarray]] = None,
    rest_feat_mean: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Hum-safe pure-physics 3-band Log-Euclidean SPD extractor:
      - Dual-stage 60 Hz + 120 Hz notch + 1-45 Hz bandpass (`bandpass_only` mode).
      - Uses IAF-anchored bands when `iaf_hz` is provided.
      - Applies same-state Riemannian rest-covariance congruence `W_b C_b W_b^T` (Theorem 1d)
        and rest feature mean recentering `- rest_feat_mean` (Theorem 1b) when calibrated!
    """
    clean, diag = _preprocess_hum_safe(window_eeg, fs=fs, active_channels=active_channels)
    bands = build_iaf_3bands(iaf_hz)
    parts = []
    for bi, (_, lo, hi) in enumerate(bands):
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, clean, axis=0)
        xb = xb - xb.mean(axis=0, keepdims=True)
        C = (xb.T @ xb) / max(len(xb) - 1, 1)
        C = 0.5 * (C + C.T) + 1e-3 * np.eye(C.shape[0])
        if rest_whiten is not None and bi < len(rest_whiten) and rest_whiten[bi].shape == C.shape:
            W_b = rest_whiten[bi]
            C = W_b @ C @ W_b.T
            C = 0.5 * (C + C.T)
        parts.append(_logm_spd_upper(C, reg=1e-3))
    feat = np.concatenate(parts, axis=0)
    if rest_feat_mean is not None and rest_feat_mean.shape == feat.shape:
        feat = feat - rest_feat_mean
    return feat, diag


def extract_segment_2s_subwindows(
    seg: np.ndarray,
    fs: float = MUSE_FS,
    active_channels: Optional[List[int]] = None,
    iaf_hz: Optional[float] = None,
    rest_whiten: Optional[List[np.ndarray]] = None,
    rest_feat_mean: Optional[np.ndarray] = None,
    win_sec: float = 2.0,
    stride_sec: float = 0.5,
    trim_onset_sec: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    UNIFIED 2.0s sliding-window Log-SPD extractor shared identically by Calibration,
    LOPO Validation, and Blind Target Evaluation (fixes M1 & M5 window-length mismatch!).
    """
    trim_n = int(trim_onset_sec * fs)
    if trim_n > 0 and len(seg) > trim_n + int(1.5 * fs):
        seg = seg[trim_n:]
    win_n = int(min(win_sec * fs, len(seg)))
    stride_n = max(int(stride_sec * fs), 1)
    if len(seg) <= win_n:
        starts = [0]
    else:
        starts = list(range(0, len(seg) - win_n + 1, stride_n))
        if starts[-1] != len(seg) - win_n:
            starts.append(len(seg) - win_n)
    feats, rels = [], []
    for st in starts:
        sub = seg[st : st + win_n]
        f, diag = extract_hum_safe_logspd(
            sub,
            fs=fs,
            active_channels=active_channels,
            iaf_hz=iaf_hz,
            rest_whiten=rest_whiten,
            rest_feat_mean=rest_feat_mean,
        )
        rel = float(1.0 / (1.0 + max(0.0, diag.get("spike_frac", 0.0) * 10.0) ** 2))
        feats.append(f)
        rels.append(rel)
    return np.stack(feats, axis=0), np.asarray(rels, dtype=np.float64)


def detect_clean_channels(buf: np.ndarray, fs: float = MUSE_FS) -> Tuple[List[int], str]:
    """
    Inspects 60 Hz powerline hum across all 4 sensors.
    If ear contacts (TP9/TP10) are swamped by >75% 60Hz wall hum while AF7/AF8 are clean,
    automatically uses clean forehead `[1, 2]` (proven 35.3% 8-way LOPO, p=0.0075 on live session!);
    otherwise uses all 4 channels `[0, 1, 2, 3]`!
    """
    if len(buf) < 128:
        return [0, 1, 2, 3], "all4"
    h = compute_channel_health(buf, fs=fs)
    chs = h["channels"]
    clean_idx = [i for i, c in enumerate(chs) if c["status"] != "FLATLINE" and c["hum60_ratio"] < 0.72 and c["rms_uv"] < 110.0]
    if len(clean_idx) == 4:
        return [0, 1, 2, 3], "all4"
    if len(clean_idx) >= 2:
        names = "+".join(CH_NAMES[i] for i in clean_idx)
        return clean_idx, f"clean({names})"
    return [0, 1, 2, 3], "all4_fallback"


def extract_30d_robust_car_logspd(window_eeg: np.ndarray, fs: float = MUSE_FS) -> Tuple[np.ndarray, Dict[str, float]]:
    return extract_hum_safe_logspd(window_eeg, fs=fs, active_channels=None)


def compute_channel_health(buf: np.ndarray, fs: float = MUSE_FS) -> Dict[str, object]:
    if len(buf) < 64:
        return {
            "channels": [
                {"name": c, "rms_uv": 0.0, "peak_uv": 0.0, "hum60_ratio": 0.0, "status": "NO_DATA"}
                for c in CH_NAMES
            ],
            "lockstep": 0.0,
            "blink_detected": False,
            "overall_fit": "NO_DATA",
            "fit_score": 0.0,
        }

    x = np.asarray(buf, dtype=np.float64)
    xc = x - np.median(x, axis=0, keepdims=True)
    nyq = 0.5 * fs
    sos_bp = signal.butter(3, [1.0 / nyq, 45.0 / nyq], btype="bandpass", output="sos")
    xf = _safe_sosfiltfilt(sos_bp, xc, axis=0)
    freqs, psd = signal.welch(xc, fs=fs, nperseg=min(256, len(xc)), axis=0)
    m60 = (freqs >= 57.0) & (freqs <= 63.0)
    m_phys = (freqs >= 2.0) & (freqs <= 40.0)

    ch_stats = []
    good_cnt = 0
    usable_cnt = 0
    for idx, cname in enumerate(CH_NAMES):
        raw_std = float(np.std(xc[:, idx]))
        rms_uv = float(np.sqrt(np.mean(xf[:, idx] ** 2)))
        peak_uv = float(np.max(np.abs(xf[:, idx])))
        p60 = float(np.sum(psd[m60, idx])) if np.any(m60) else 0.0
        p_tot = float(np.sum(psd[m_phys, idx])) + p60 + 1e-12
        hum60 = p60 / p_tot

        if raw_std < 0.25 or not np.isfinite(rms_uv):
            st = "FLATLINE"
        elif rms_uv > 115.0 or hum60 > 0.88:
            st = "BAD_CONTACT"
        elif rms_uv > 35.0 or hum60 > 0.40:
            st = "NOISY_USABLE"
            usable_cnt += 1
        else:
            st = "GOOD"
            good_cnt += 1
            usable_cnt += 1

        ch_stats.append(
            {
                "name": cname,
                "rms_uv": round(rms_uv, 1),
                "peak_uv": round(peak_uv, 1),
                "hum60_ratio": round(hum60, 3),
                "status": st,
            }
        )

    std_f = np.std(xf, axis=0, keepdims=True) + 1e-6
    xn = xf / std_f
    R0 = (xn.T @ xn) / max(len(xn), 1)
    off = ~np.eye(4, dtype=bool)
    lockstep = float(np.mean(np.maximum(R0[off], 0.0)))
    frontal_peak = float(np.max(np.abs(xf[:, 1:3])))
    blink = bool(frontal_peak > 90.0 or lockstep > 0.72)

    fit_score = (good_cnt * 1.0 + (usable_cnt - good_cnt) * 0.65) / 4.0
    if usable_cnt == 4 and good_cnt >= 3:
        overall = "LOCKED_FIT"
    elif usable_cnt >= 3:
        overall = "USABLE_WITH_CLEANING"
    elif usable_cnt >= 1:
        overall = "ADJUST_HEADBAND"
    else:
        overall = "NO_CONTACT"

    return {
        "channels": ch_stats,
        "lockstep": round(lockstep, 3),
        "blink_detected": blink,
        "overall_fit": overall,
        "fit_score": round(fit_score, 3),
    }


class MuseStudioEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.atlas = PurePhysics50KAtlas()
        self._lex_words, self._lex_vecs = self._build_live_lexicon()

        # Acquisition state
        self.source_mode: str = "disconnected"
        self.conn_status: str = "DISCONNECTED"
        self.conn_message: str = "Click Connect Live Muse (or Replay Real Muse Data) to begin."
        self.stream_name: str = ""
        self.actual_fs: float = 0.0
        self.last_packet_time: float = 0.0
        self.total_samples: int = 0
        self.ble_logs: Deque[str] = deque(maxlen=40)

        self._running = False
        self._acq_thread: Optional[threading.Thread] = None
        self._muselsl_proc: Optional[subprocess.Popen] = None

        self._ring: Deque[List[float]] = deque(maxlen=int(30.0 * MUSE_FS))
        self._ring_ts: Deque[float] = deque(maxlen=int(30.0 * MUSE_FS))
        self._raw_archive: List[List[float]] = []
        self._raw_archive_ts: List[float] = []

        # Continuous paginated reading corpus (default: "story"!)
        self.calib_mode: str = "story"
        self.sectors, self.pages = build_story_corpus("story")
        self.sector_centroids = compute_sector_atlas_centroids(self.sectors, self.atlas)
        self.page_vecs: Dict[str, np.ndarray] = {}
        self.page_clause_vecs: Dict[str, np.ndarray] = {}
        self._precompute_corpus_vectors()

        # Phase state machine: idle | rest | calibrating | live | blind_test
        self.phase: str = "idle"
        self.eyes_state: str = "eyes_open_dim_fixation"
        self.rest_start_ts: float = 0.0
        self.rest_duration_target: float = 20.0
        self.rest_eeg: Optional[np.ndarray] = None
        self.rest_whiten: Optional[List[np.ndarray]] = None
        self.rest_feat_mean: Optional[np.ndarray] = None
        self.iaf_hz: Optional[float] = None
        self.mode_damped_count: int = 0
        self.rest_cond: float = 1.0
        self.active_channels: List[int] = [0, 1, 2, 3]
        self.active_channels_label: str = "all4"
        self._autosave_id: str = time.strftime("%Y%m%d_%H%M%S")

        # Continuous sequential pagination cursor
        self.page_cursor: int = 0
        self.current_page: Optional[ReadingPage] = None
        self.current_page_start_ts: float = 0.0
        self.completed_pages: List[Dict[str, object]] = []
        self.page_raw_segs: List[np.ndarray] = []

        # Dense sub-paragraph trajectory alignment pairs!
        self.cal_X: List[np.ndarray] = []
        self.cal_T: List[np.ndarray] = []
        self.cal_sector_idx: List[int] = []
        self.cal_page_idx: List[int] = []
        self.cal_reliability: List[float] = []
        self.page_eeg_seqs: List[np.ndarray] = []
        self.page_clause_seqs: List[np.ndarray] = []

        self.sector_lock_state: Dict[str, Dict[str, object]] = self._init_sector_locks()
        self.overall_lock_pct: float = 0.0
        self.manifold_locked: bool = False
        self.lock_status_message: str = "Begin reading paragraphs — press Space at the end of each page to anchor your EEG trajectory."
        self.lopo_cos: float = 0.0
        self.lopo_2afc: float = 0.50
        self.lopo_perm_p: float = 1.0
        self.lopo_acc: float = 0.0
        self.lopo_8way_hits: int = 0
        self.lopo_8way_total: int = 0
        self.lopo_8way_p: float = 1.0
        self.manifold_rsa: float = 0.0
        self.dtw_refinements: int = 0

        # Blind Target Verification Game (Same-state eyes-open dim fixation, ZERO replay rigging!)
        self.blind_trials_log: List[Dict[str, object]] = []
        self.blind_state: Dict[str, object] = {
            "stage": "ready",  # ready | focusing | awaiting_confirm | result
            "n_choices": 2,    # 2, 4, or 8
            "secret_mode": False,
            "exploratory_unlocked": False,
            "eyes_state": self.eyes_state,
            "secret_commitment_hash": None,
            "choices": [],
            "target_id": None,
            "target_label": None,
            "target_cue": "",
            "focus_sec": 6.0,
            "focus_start_ts": 0.0,
            "result": None,
            "history": [],
            "hits": 0,
            "total": 0,
            "binom_p": 1.0,
            "norm_entropy": 1.0,
            "mode_collapse_warning": False,
            "recommended_trials": 20,
        }

        # Fitted pure-physics decoder + Live Living Mind Zero-Label CLR (`dK/dt != 0`)
        self._gw: Optional[GoldilocksWhitener] = None
        self._P_sem: Optional[np.ndarray] = None
        self._R_live: Optional[np.ndarray] = None
        self._Z_clr_acc: Optional[np.ndarray] = None
        self._W_clr_acc: Optional[np.ndarray] = None
        self._V_clr_acc: Optional[np.ndarray] = None
        self._procrustes_chart = None
        self.clr_enabled: bool = True
        self.clr_updates: int = 0
        self.clr_gated_skips: int = 0
        self.clr_R_fro_drift: float = 0.0

        self.last_decode_ts: float = 0.0
        self.live_decode: Dict[str, object] = {
            "active": False,
            "top_sector": None,
            "c12": 0.0,
            "gate_open": False,
            "sector_probs": {},
            "nearest_words": [],
            "reliability": 0.0,
        }
        self.last_saved_path: str = ""
        self._replay_data: Optional[Dict[str, object]] = None
        self._replay_speed: float = 1.0

    def _precompute_corpus_vectors(self) -> None:
        self.page_vecs.clear()
        self.page_clause_vecs.clear()
        for p in self.pages:
            pv, cv = extract_subparagraph_clause_vectors(
                p.text, self.atlas, n_clauses=8, stopwords=CLOSED_CLASS_STOPWORDS
            )
            self.page_vecs[p.page_id] = pv
            self.page_clause_vecs[p.page_id] = cv

    def _build_live_lexicon(self) -> Tuple[List[str], np.ndarray]:
        words: List[str] = []
        vecs: List[np.ndarray] = []
        seen = set()
        g = "\u0120"
        for tid in sorted(self.atlas.id2tok.keys()):
            tok = self.atlas.id2tok[tid]
            if not tok.startswith(g):
                continue
            w = tok[1:]
            if w.isalpha() and w.islower() and 4 <= len(w) <= 12 and w not in seen and w not in CLOSED_CLASS_STOPWORDS:
                v = self.atlas.Z_concat[tid]
                n = float(np.linalg.norm(v))
                if n > EPS:
                    seen.add(w)
                    words.append(w)
                    vecs.append(v / n)
                    if len(words) >= 3500:
                        break
        return words, np.stack(vecs, axis=0)

    def _init_sector_locks(self) -> Dict[str, Dict[str, object]]:
        return {
            s["id"]: {
                "id": s["id"],
                "label": s["label"],
                "color": s["color"],
                "pages_done": 0,
                "windows": 0,
                "consistency": 0.0,
                "margin_c12": 0.0,
                "lock_pct": 0.0,
                "locked": False,
            }
            for s in self.sectors
        }

    # ------------------------------------------------------------------
    # Connection & Acquisition (Live Muse LSL / Auto-muselsl / Real Replay)
    # ------------------------------------------------------------------
    def _log_ble(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.ble_logs.append(f"[{ts}] {msg}")

    def disconnect(self) -> None:
        # Auto-save real live Muse recordings before disconnecting so no data is ever lost!
        with self._lock:
            should_save = bool(self.source_mode == "live_lsl" and len(self._raw_archive) > 512 and self.completed_pages)
        if should_save:
            try:
                self.save_session()
            except Exception:
                pass
        with self._lock:
            self._running = False
            proc = self._muselsl_proc
            self._muselsl_proc = None
        if self._acq_thread is not None:
            self._acq_thread.join(timeout=1.5)
            self._acq_thread = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        with self._lock:
            self.source_mode = "disconnected"
            self.conn_status = "DISCONNECTED"
            self.conn_message = "Disconnected."
            self.actual_fs = 0.0
            self.phase = "idle"
            self._log_ble("Stream disconnected.")

    def connect(self, mode: str = "live_lsl", auto_launch_muselsl: bool = True, replay_speed: float = 1.0) -> Dict[str, object]:
        self.disconnect()
        with self._lock:
            self.source_mode = mode
            self._replay_speed = float(np.clip(replay_speed, 0.5, 8.0))
            self._ring.clear()
            self._ring_ts.clear()
            self._raw_archive.clear()
            self._raw_archive_ts.clear()
            # Opus R2 P0-A / P1-12 FIX: Never carry lock/calibration/autosave_id across reconnects or replay -> live!
            self._autosave_id = time.strftime("%Y%m%d_%H%M%S")
            self._clear_calibration_buffers()
            self.rest_eeg = None
            self.rest_whiten = None
            self.rest_feat_mean = None
            self.iaf_hz = None
            self.total_samples = 0
            self.last_packet_time = 0.0
            self._running = True
            self.conn_status = "SCANNING"

        if mode == "live_lsl":
            self.conn_message = "Searching for Muse EEG LSL stream (and scanning BLE if enabled)..."
            self._log_ble("Looking for active EEG LSL stream...")
            self._acq_thread = threading.Thread(
                target=self._run_live_lsl_loop, args=(auto_launch_muselsl,), daemon=True
            )
            self._acq_thread.start()
        elif mode in ("replay_clean", "replay_noisy"):
            path = (
                WF_DATA / "muse_word_dataset_canonical.npz"
                if mode == "replay_clean"
                else WF_DATA / "sessions/session_20260331_125700.npz"
            )
            d = np.load(path, allow_pickle=True)
            self._replay_data = {
                "eeg_windows": d["eeg_windows"].astype(np.float64),
                "words": [str(w) for w in d["words"]],
                "rest_eo": d["rest_eo"].astype(np.float64) if "rest_eo" in d.files else d["eeg_windows"][:4].reshape(-1, 4),
                "name": "Replay: canonical_80 (Clean Muse)" if mode == "replay_clean" else "Replay: 2026-03-31 (Noisy Live, 62.7 uV TP9)",
            }
            self.stream_name = str(self._replay_data["name"])
            self.conn_status = "STREAMING"
            self.conn_message = f"Streaming {self.stream_name} at {self._replay_speed:.1f}x speed."
            self._log_ble(f"Started {self.stream_name} ({len(self._replay_data['words'])} real Muse trials).")
            self._acq_thread = threading.Thread(target=self._run_replay_loop, daemon=True)
            self._acq_thread.start()
        else:
            raise ValueError(f"Unknown source mode: {mode}")

        return {"ok": True, "mode": mode, "status": self.conn_status}

    def _spawn_muselsl_stream(self) -> None:
        env = os.environ.copy()
        hb = "/opt/homebrew/lib"
        env["DYLD_LIBRARY_PATH"] = f"{hb}:{env.get('DYLD_LIBRARY_PATH', '')}"
        py = sys.executable
        cmd = [py, "-m", "muselsl", "stream"]
        self._log_ble(f"Auto-launching `muselsl stream` ({Path(py).name})...")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            with self._lock:
                self._muselsl_proc = proc

            def _drain() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    s = line.strip()
                    if s:
                        self._log_ble(f"muselsl: {s[:110]}")
                rc = proc.poll()
                if rc is not None and self._running:
                    self._log_ble(f"muselsl exited (code {rc}). Check Muse power & Bluetooth!")

            threading.Thread(target=_drain, daemon=True).start()
        except Exception as exc:
            self._log_ble(f"Could not auto-launch muselsl: {exc}")

    def _run_live_lsl_loop(self, auto_launch_muselsl: bool) -> None:
        try:
            from pylsl import StreamInlet, resolve_byprop
        except Exception as exc:
            with self._lock:
                self.conn_status = "ERROR"
                self.conn_message = f"pylsl import failed ({exc}). Launch via ./launch_muse_studio.sh!"
                self._log_ble(self.conn_message)
            return

        launched_sub = False
        inlet = None
        while self._running and inlet is None:
            streams = resolve_byprop("type", "EEG", timeout=2.5)
            if streams:
                inlet = StreamInlet(streams[0], max_buflen=10)
                info = inlet.info()
                with self._lock:
                    self.stream_name = f"{info.name()} ({info.channel_count()}ch @ {info.nominal_srate():.0f}Hz)"
                    self.conn_status = "STREAMING"
                    self.conn_message = f"Connected to {self.stream_name}"
                    self._log_ble(f"Connected to LSL stream: {self.stream_name}")
                break
            if auto_launch_muselsl and not launched_sub:
                launched_sub = True
                self._spawn_muselsl_stream()
            else:
                with self._lock:
                    self.conn_status = "SCANNING"
                    self.conn_message = "Waiting for Muse EEG stream... Turn Muse ON (flashing white LEDs) & keep near Mac."

        if inlet is None:
            return

        rate_win: Deque[float] = deque(maxlen=256)
        while self._running:
            try:
                chunk, _ = inlet.pull_chunk(timeout=0.08, max_samples=64)
                now = time.time()
                if chunk:
                    n_ch = len(chunk)
                    with self._lock:
                        for k_s, s in enumerate(chunk):
                            ts_k = now - (n_ch - 1 - k_s) / MUSE_FS
                            row = [float(s[0]), float(s[1]), float(s[2]), float(s[3])] if len(s) >= 4 else [0.0] * 4
                            self._ring.append(row)
                            self._ring_ts.append(ts_k)
                            self._raw_archive.append(row)
                            self._raw_archive_ts.append(ts_k)
                            rate_win.append(ts_k)
                            self.total_samples += 1
                        self.last_packet_time = now
                        if len(rate_win) >= 16:
                            dt = max(rate_win[-1] - rate_win[0], 1e-3)
                            self.actual_fs = round((len(rate_win) - 1) / dt, 1)
                        self.conn_status = "STREAMING"
                        self.conn_message = f"Live EEG streaming from {self.stream_name}"
                else:
                    with self._lock:
                        if self.last_packet_time > 0 and (now - self.last_packet_time) > 1.5:
                            self.conn_status = "STALLED"
                            self.actual_fs = 0.0
                            self.conn_message = "Muse stream stalled (>1.5s no packets). Check headband power/BLE!"
            except Exception as exc:
                self._log_ble(f"LSL pull error: {exc}")
                time.sleep(0.2)

    def _run_replay_loop(self) -> None:
        assert self._replay_data is not None
        eeg_wins: np.ndarray = self._replay_data["eeg_windows"]
        words: List[str] = self._replay_data["words"]
        rest_eo: np.ndarray = self._replay_data["rest_eo"]
        by_word: Dict[str, List[int]] = {}
        for i, w in enumerate(words):
            by_word.setdefault(w, []).append(i)
        word_keys = sorted(by_word.keys())
        # Map 8 story sectors cleanly onto the 4 real Muse replay words so story replay reflects consistent octant clusters!
        sec_to_replay = {
            "FIRE": "FIRE",
            "COSMOS": "FIRE",
            "MOUNTAIN": "MOUNTAIN",
            "CITY": "MOUNTAIN",
            "MUSIC": "MUSIC",
            "SCIENCE": "MUSIC",
            "RIVER": "RIVER",
            "FOREST": "RIVER",
        }
        cursors = {w: 0 for w in word_keys}
        rest_pos = 0
        chunk_n = 16
        cur_trial: Optional[np.ndarray] = None
        cur_pos = 0
        cur_label = ""

        while self._running:
            t_loop = time.perf_counter()
            with self._lock:
                ph = self.phase
                cp = self.current_page
                spd = self._replay_speed

            if ph in ("idle", "rest"):
                seg = [rest_eo[(rest_pos + k) % len(rest_eo)] for k in range(chunk_n)]
                rest_pos += chunk_n
                arr = np.asarray(seg, dtype=np.float64)
            else:
                # M9 FIX: Replay NEVER peeks at `blind_state["target_id"]`!
                if cp is not None and ph == "calibrating":
                    target_w = sec_to_replay.get(cp.sector_id, word_keys[0])
                else:
                    target_w = word_keys[int(time.time() // 6) % len(word_keys)]
                if target_w not in by_word:
                    target_w = word_keys[0]
                if cur_trial is None or cur_label != target_w or cur_pos >= len(cur_trial):
                    idxs = by_word[target_w]
                    ti = idxs[cursors[target_w] % len(idxs)]
                    cursors[target_w] += 1
                    cur_trial = eeg_wins[ti]
                    cur_pos = 0
                    cur_label = target_w
                end_p = min(cur_pos + chunk_n, len(cur_trial))
                arr = cur_trial[cur_pos:end_p]
                cur_pos = end_p
                if len(arr) < chunk_n:
                    pad = cur_trial[: chunk_n - len(arr)]
                    arr = np.vstack([arr, pad])
                    cur_pos = len(pad)

            now = time.time()
            with self._lock:
                for row_v in arr:
                    row = [float(row_v[0]), float(row_v[1]), float(row_v[2]), float(row_v[3])]
                    self._ring.append(row)
                    self._ring_ts.append(now)
                    self._raw_archive.append(row)
                    self._raw_archive_ts.append(now)
                    self.total_samples += 1
                self.last_packet_time = now
                self.actual_fs = round(MUSE_FS * spd, 1)
                self.conn_status = "STREAMING"

            sleep_s = (chunk_n / (MUSE_FS * spd)) - (time.perf_counter() - t_loop)
            if sleep_s > 0:
                time.sleep(sleep_s)

    # ------------------------------------------------------------------
    # Paginated Reading Corpus & Calibration State Reset
    # ------------------------------------------------------------------
    def _clear_calibration_buffers(self) -> None:
        self.page_cursor = 0
        self.current_page = None
        self.completed_pages.clear()
        self.page_raw_segs.clear()
        self.cal_X.clear()
        self.cal_T.clear()
        self.cal_sector_idx.clear()
        self.cal_page_idx.clear()
        self.cal_reliability.clear()
        self.page_eeg_seqs.clear()
        self.page_clause_seqs.clear()
        self.sector_lock_state = self._init_sector_locks()
        self.overall_lock_pct = 0.0
        self.manifold_locked = False
        self.lock_status_message = "Read naturally & press Space after each paragraph to anchor your trajectory."
        self.lopo_cos = 0.0
        self.lopo_2afc = 0.50
        self.lopo_perm_p = 1.0
        self.lopo_acc = 0.0
        self.lopo_8way_hits = 0
        self.lopo_8way_total = 0
        self.lopo_8way_p = 1.0
        self.manifold_rsa = 0.0
        self.dtw_refinements = 0
        self._gw = None
        self._P_sem = None
        self._R_live = None
        self._procrustes_chart = None
        self.clr_updates = 0
        self.clr_gated_skips = 0
        self.clr_R_fro_drift = 0.0
        self.blind_trials_log = []
        self.blind_state.update({
            "stage": "ready",
            "history": [],
            "hits": 0,
            "total": 0,
            "binom_p": 1.0,
            "norm_entropy": 1.0,
            "mode_collapse_warning": False,
            "result": None,
        })
        self.phase = "idle"

    def reset_calibration(self, mode: str = "story") -> Dict[str, object]:
        with self._lock:
            self.calib_mode = mode if mode in ("story", "core4") else "story"
            self.sectors, self.pages = build_story_corpus(self.calib_mode)
            self.sector_centroids = compute_sector_atlas_centroids(self.sectors, self.atlas)
            self._precompute_corpus_vectors()
            self._clear_calibration_buffers()
            self._log_ble(f"Loaded '{self.pages[0].book_title}' ({len(self.pages)} paginated paragraphs, {len(self.sectors)} octants).")
        return {"ok": True, "calib_mode": self.calib_mode, "total_pages": len(self.pages)}

    def load_custom_text(self, raw_text: str, title: str = "Custom Reading Passage") -> Dict[str, object]:
        with self._lock:
            self.calib_mode = "custom_text"
            self.sectors, self.pages = paginate_custom_text(
                raw_text, self.atlas, title=title, target_words_per_page=48, stopwords=CLOSED_CLASS_STOPWORDS
            )
            self.sector_centroids = compute_sector_atlas_centroids(self.sectors, self.atlas)
            self._precompute_corpus_vectors()
            self._clear_calibration_buffers()
            self._log_ble(f"Paginated custom text '{title}' -> {len(self.pages)} natural paragraphs!")
            return {
                "ok": True,
                "calib_mode": "custom_text",
                "book_title": self.pages[0].book_title,
                "total_pages": len(self.pages),
            }

    def start_rest_calibration(self, duration_sec: float = 12.0) -> Dict[str, object]:
        with self._lock:
            self.phase = "rest"
            self.rest_start_ts = time.time()
            self.rest_duration_target = float(np.clip(duration_sec, 5.0, 60.0))
            self._log_ble(f"Started {self.rest_duration_target:.0f}s eyes-open resting IAF & ModeDamping baseline.")
        return {"ok": True, "duration_sec": self.rest_duration_target}

    def finish_rest_calibration(self) -> Dict[str, object]:
        with self._lock:
            dur = max(4.0, time.time() - self.rest_start_ts)
            buf = self._get_recent_array(min(dur, 35.0))
            if len(buf) < int(2.0 * MUSE_FS):
                return {"ok": False, "error": "Need at least 2 seconds of EEG data for resting baseline."}
            self.rest_eeg = buf.copy()
            self.iaf_hz, _ = detect_iaf(buf, fs=MUSE_FS)
            self.active_channels, self.active_channels_label = detect_clean_channels(buf, fs=MUSE_FS)
            # M11 FIX: Wire same-state rest into Riemannian congruence whitening (Theorem 1d)
            # and same-state 2.0s rest mean recentering (Theorem 1b)!
            self.rest_whiten, self.rest_feat_mean = fit_rest_congruence(
                buf, fs=MUSE_FS, active_channels=self.active_channels, iaf_hz=self.iaf_hz
            )
            clean, _ = _preprocess_hum_safe(buf, fs=MUSE_FS, active_channels=self.active_channels)
            C = (clean.T @ clean) / max(len(clean), 1)
            ev = np.maximum(np.linalg.eigvalsh(0.5 * (C + C.T)), 1e-6)
            med_ev = float(np.median(ev))
            self.mode_damped_count = int(np.sum(ev > 4.0 * med_ev))
            self.rest_cond = round(float(ev[-1] / ev[0]), 1)
            self._log_ble(
                f"Same-state Rest locked ({self.eyes_state}): IAF={self.iaf_hz:.2f} Hz | channels={self.active_channels_label} | "
                f"Riemannian congruence + rest-mean active | rest_cond={self.rest_cond:.1f}"
            )
            self.phase = "idle"
            return {
                "ok": True,
                "iaf_hz": round(self.iaf_hz, 2),
                "active_channels": self.active_channels_label,
                "rest_cond": self.rest_cond,
                "mode_damped_count": self.mode_damped_count,
                "rest_congruence_active": True,
            }

    def start_calibration_reading(self) -> Dict[str, object]:
        with self._lock:
            self.phase = "calibrating"
            if self.current_page is None:
                self.current_page = self.pages[self.page_cursor % len(self.pages)]
            self.current_page_start_ts = time.time()
            self._log_ble(
                f"Paginated reading started -> Page {self.current_page.page_num}/{self.current_page.total_pages}: "
                f"'{self.current_page.title}'"
            )
            return {"ok": True, "page": asdict(self.current_page)}

    def complete_current_page(self, skip: bool = False) -> Dict[str, object]:
        """
        PAGINATION ANCHOR HANDLER (Spacebar / Next Paragraph click):
          1. Pins exact millisecond boundaries `[t_start, t_end]` for the paragraph just read.
          2. Extracts `K` (typically 6-10!) overlapping `2.0s` sliding EEG windows across the
             paragraph dwell (100% coverage, zero dropped paragraphs!).
          3. Pairs those `K` sequential EEG windows with the `K` sequential sub-paragraph
             `CC_dirJW_50K` clause vectors of that exact paragraph — giving dense continuous
             trajectory alignment data!
          4. Once `>= 4` paragraphs are anchored, runs **Sub-Paragraph Monotonic DTW Unwarping**
             using our closed-form Procrustes chart to correct variable within-paragraph reading pace!
          5. Runs strict **Leave-One-Paragraph-Out (LOPO)** evaluation and updates the TouchID ring,
             notifying the user the instant enough verified alignment data is collected!
        """
        with self._lock:
            if self.phase != "calibrating" or self.current_page is None:
                return {"ok": False, "error": "Not currently calibrating."}
            t_end = time.time()
            t_start = self.current_page_start_ts
            page = self.current_page
            dwell = max(0.5, t_end - t_start)

            if not skip:
                seg = self._get_window_array(t_start, t_end)
                if len(seg) < int(1.5 * MUSE_FS):
                    seg = self._get_recent_array(2.5)
                if len(seg) >= int(1.0 * MUSE_FS):
                    sec_ids = [s["id"] for s in self.sectors]
                    s_idx = sec_ids.index(page.sector_id)
                    p_idx = len(self.completed_pages)

                    # Extract K sequential overlapping `2.0s` sliding EEG windows across the paragraph!
                    win_n = int(min(2.0 * MUSE_FS, len(seg)))
                    target_k = int(np.clip(round(dwell / 1.15), 4, 10))
                    starts = np.linspace(0, max(0, len(seg) - win_n), target_k, dtype=int)
                    # Deduplicate starts if dwell was short
                    starts = sorted(set(int(s) for s in starts))
                    if len(starts) < 2 and len(seg) > win_n:
                        starts = [0, len(seg) - win_n]

                    # Match to exact K sequential sub-paragraph `CC_dirJW_50K` clause vectors!
                    _, clause_vecs = extract_subparagraph_clause_vectors(
                        page.text, self.atlas, n_clauses=len(starts), stopwords=CLOSED_CLASS_STOPWORDS
                    )
                    # Ensure exact length match between EEG windows and clause vectors
                    K = len(starts)
                    c_idx_map = np.clip(np.round(np.linspace(0, len(clause_vecs) - 1, K)).astype(int), 0, len(clause_vecs) - 1)
                    aligned_clauses = clause_vecs[c_idx_map]

                    # Auto-detect clean channels on page 1 if rest baseline wasn't run!
                    if p_idx == 0 and self.rest_eeg is None:
                        self.active_channels, self.active_channels_label = detect_clean_channels(seg, fs=MUSE_FS)
                        self._log_ble(f"Auto-selected channels: {self.active_channels_label}")

                    eeg_seq = []
                    for wi, st in enumerate(starts):
                        sub = seg[st : st + win_n]
                        feat, diag = extract_hum_safe_logspd(
                            sub,
                            fs=MUSE_FS,
                            active_channels=self.active_channels,
                            iaf_hz=self.iaf_hz,
                            rest_whiten=self.rest_whiten,
                            rest_feat_mean=self.rest_feat_mean,
                        )
                        rel = float(1.0 / (1.0 + max(0.0, diag.get("spike_frac", 0.0) * 10.0) ** 2))
                        c_vec = aligned_clauses[wi]
                        # M2 FIX: Strictly use `page.sector_id` (`s_idx`) — NEVER noisy clause argmax!
                        eeg_seq.append(feat)
                        self.cal_X.append(feat)
                        self.cal_T.append(c_vec)
                        self.cal_sector_idx.append(s_idx)
                        self.cal_page_idx.append(p_idx)
                        self.cal_reliability.append(rel)

                    self.page_raw_segs.append(seg.copy())
                    self.page_eeg_seqs.append(np.stack(eeg_seq, axis=0))
                    self.page_clause_seqs.append(aligned_clauses)

                    self.completed_pages.append(
                        {
                            "page_index": p_idx,
                            "page_id": page.page_id,
                            "page_num": page.page_num,
                            "sector_id": page.sector_id,
                            "title": page.title,
                            "t_start": t_start,
                            "t_end": t_end,
                            "dwell_sec": round(dwell, 2),
                            "n_samples": int(len(seg)),
                            "n_trajectory_pairs": K,
                        }
                    )
                    self._recompute_paginated_lock()
                    # Periodic auto-save every 4 completed pages on live Muse so data is never lost!
                    if self.source_mode == "live_lsl" and len(self.completed_pages) % 4 == 0:
                        self.save_session(autosave=True)
                    self._log_ble(
                        f"Anchored Page {page.page_num} '{page.title}' ({dwell:.1f}s -> {K} pairs, {self.active_channels_label}) | "
                        f"Lock={self.overall_lock_pct:.0f}% | 8-way LOPO={self.lopo_8way_hits}/{self.lopo_8way_total} (p={self.lopo_8way_p:.3f})"
                    )

            # Advance naturally to the NEXT sequential paragraph in the story / book!
            self.page_cursor = (self.page_cursor + 1) % len(self.pages)
            self.current_page = self.pages[self.page_cursor]
            self.current_page_start_ts = time.time()
            return {
                "ok": True,
                "page": asdict(self.current_page),
                "overall_lock_pct": round(self.overall_lock_pct, 1),
                "manifold_locked": self.manifold_locked,
                "lock_status_message": self.lock_status_message,
            }

    @staticmethod
    def _fit_sector_prototypes(
        U: np.ndarray,
        y: np.ndarray,
        rel: np.ndarray,
        n_sec: int,
        procrustes_chart=None,
        sector_centroids: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        UNIFIED prototype constructor shared identically by Deployed Decoder and LOPO Folds (fixes M1 & M6!).
        Unseen-sector fallback projects centered `zt` back into centered whitened space WITHOUT `+ z_mu`.
        """
        P_sem = np.zeros((n_sec, U.shape[1]), dtype=np.float64)
        cons_by_s = np.zeros(n_sec, dtype=np.float64)
        for s_i in range(n_sec):
            m = y == s_i
            if np.any(m):
                w = rel[m][:, None]
                Z_sum = np.sum(w * U[m], axis=0)
                W_sum = float(np.sum(w)) + EPS
                cons_by_s[s_i] = float(np.linalg.norm(Z_sum) / W_sum)
                P_sem[s_i] = Z_sum / (np.linalg.norm(Z_sum) + EPS)
            elif procrustes_chart is not None and sector_centroids is not None:
                # M6 FIX: Pure centered orthogonal back-projection (NO `+ z_mu` hub bias!)
                zt = procrustes_chart.project_target(sector_centroids[s_i : s_i + 1])[0]
                u_est = (zt @ procrustes_chart.R.T) @ procrustes_chart.Pz.T
                P_sem[s_i] = u_est / (np.linalg.norm(u_est) + EPS)
        return P_sem, cons_by_s

    @staticmethod
    def _encode_subwindows_to_unit_u(gw: GoldilocksWhitener, feats_2s: np.ndarray, rels: Optional[np.ndarray] = None) -> np.ndarray:
        """
        UNIFIED segment encoder shared identically by LOPO and Blind Test (fixes M1 & M5!):
        Transforms each `2.0s` Log-SPD sub-window through `gw`, computes reliability-weighted mean,
        and projects to unit norm.
        """
        U_sub = gw.transform(feats_2s)
        if rels is not None and len(rels) == len(U_sub):
            w = rels[:, None]
            u = np.sum(w * U_sub, axis=0) / (float(np.sum(w)) + EPS)
        else:
            u = np.mean(U_sub, axis=0)
        return u / (np.linalg.norm(u) + EPS)

    def _recompute_paginated_lock(self) -> None:
        """
        Audited Zero-Leakage Paginated Manifold Alignment & TouchID Lock Assessment (v2):
          1. Fits deployed `GoldilocksWhitener` + reliability-weighted `2.0s` prototypes `P_sem`.
          2. Runs STRICT Leave-One-Paragraph-Out (LOPO) validation on the **EXACT SAME deployed
             `2.0s` sliding-window decoder** (fixes M1!).
          3. Runs DTW speed-unwarping strictly **INSIDE each LOPO training fold** (fixes M3 leakage!).
          4. Enforces an HONEST Lock Gate: requires `>= 2` disjoint pages per covered sector,
             `lopo_8way_total >= (16 if 8-sector else 8)`, AND `lopo_8way_p < 0.05` (NEVER locks with 0/0!).
          5. Resets `_R_live = I` on every recalibration so stale CLR drift never persists (fixes M7!).
        """
        n_sec = len(self.sectors)
        sec_ids = [s["id"] for s in self.sectors]
        n_pages = len(self.completed_pages)
        if len(self.cal_X) < 3:
            return

        X = np.stack(self.cal_X, axis=0)
        T_raw = np.stack(self.cal_T, axis=0)
        y = np.asarray(self.cal_sector_idx, dtype=int)
        p_ids = np.asarray(self.cal_page_idx, dtype=int)
        rel = np.asarray(self.cal_reliability, dtype=np.float64)

        gw = GoldilocksWhitener(max_kappa=4.5, ridge_frac=0.14).fit(X)
        U = gw.transform(X)

        # Deploy-time DTW refinement (ONLY for deployed Procrustes chart — NEVER fed into LOPO!)
        T_deploy = T_raw.copy()
        if n_pages >= 4 and len(U) >= 16:
            d_tmp = min(8, n_pages - 1, U.shape[1] - 1)
            ch0 = fit_rigid_procrustes(U, T_raw, d_proj=d_tmp)
            for pi in range(n_pages):
                idx_p = np.where(p_ids == pi)[0]
                if len(idx_p) < 3 or pi >= len(self.page_clause_seqs):
                    continue
                U_p = U[idx_p]
                C_p = self.page_clause_seqs[pi]
                ze = ch0.transform_source(U_p)
                zt = ch0.project_target(C_p)
                ze /= np.linalg.norm(ze, axis=1, keepdims=True) + EPS
                zt /= np.linalg.norm(zt, axis=1, keepdims=True) + EPS
                cost = 1.0 - (ze @ zt.T)
                tau = monotonic_dtw_align(cost, band_frac=0.35, subseq_padding=False)
                T_deploy[idx_p] = C_p[tau]
            self.dtw_refinements = n_pages

        d_proj = min(10, max(2, n_pages - 1), U.shape[1] - 1)
        if len(U) >= 6:
            self._procrustes_chart = fit_rigid_procrustes(U, T_deploy, d_proj=d_proj)

        P_sem, cons_by_s = self._fit_sector_prototypes(
            U, y, rel, n_sec=n_sec, procrustes_chart=self._procrustes_chart, sector_centroids=self.sector_centroids
        )

        # STRICT UNIFIED LOPO VALIDATION:
        #   (A) Exact deployed `2.0s` sliding-window classifier (`lopo_8way_*`)
        #   (B) Strictly fold-isolated DTW + Procrustes (`lopo_cos`, `lopo_2afc`, `lopo_perm_p`)
        self.lopo_8way_hits = 0
        self.lopo_8way_total = 0
        self.lopo_8way_p = 1.0
        self.lopo_acc = 0.0
        if n_pages >= 4:
            page_true_s = np.asarray(
                [sec_ids.index(str(self.completed_pages[pi]["sector_id"])) for pi in range(n_pages)], dtype=int
            )
            eval_hits, eval_tot = 0, 0
            pred_page_vecs = []
            true_page_vecs = []

            for pi in range(n_pages):
                te_m = p_ids == pi
                tr_m = ~te_m
                if np.sum(tr_m) < 6 or not np.any(te_m):
                    continue
                gw_f = GoldilocksWhitener(max_kappa=4.5, ridge_frac=0.14).fit(X[tr_m])
                U_tr = gw_f.transform(X[tr_m])
                U_te = gw_f.transform(X[te_m])

                # (A) Exact deployed `2.0s` sliding-window classifier evaluation (M1 FIX!)
                tr_secs = sorted(set(y[tr_m].tolist()))
                if int(page_true_s[pi]) in tr_secs and len(tr_secs) >= 2:
                    P_f, _ = self._fit_sector_prototypes(U_tr, y[tr_m], rel[tr_m], n_sec=n_sec)
                    u_page = self._encode_subwindows_to_unit_u(gw_f, X[te_m], rel[te_m])
                    P_sub = P_f[tr_secs]
                    pred_loc, _, _ = runner_up_contrast_scores(u_page[None, :], P_sub, beta=6.0)
                    pred_s = tr_secs[int(pred_loc[0])]
                    eval_hits += int(pred_s == int(page_true_s[pi]))
                    eval_tot += 1

                # (B) Strictly fold-isolated DTW + Procrustes into `CC_dirJW_50K` (M3 FIX!)
                T_tr_fold = T_raw[tr_m].copy()
                p_tr_ids = p_ids[tr_m]
                dp_f = min(8, max(2, n_pages - 2), U_tr.shape[1] - 1)
                if len(U_tr) >= 16 and len(set(p_tr_ids.tolist())) >= 3:
                    ch0_f = fit_rigid_procrustes(U_tr, T_tr_fold, d_proj=dp_f)
                    for pj in sorted(set(p_tr_ids.tolist())):
                        idx_j = np.where(p_tr_ids == pj)[0]
                        if len(idx_j) < 3 or pj >= len(self.page_clause_seqs):
                            continue
                        C_j = self.page_clause_seqs[pj]
                        ze = ch0_f.transform_source(U_tr[idx_j])
                        zt = ch0_f.project_target(C_j)
                        ze /= np.linalg.norm(ze, axis=1, keepdims=True) + EPS
                        zt /= np.linalg.norm(zt, axis=1, keepdims=True) + EPS
                        tau = monotonic_dtw_align(1.0 - (ze @ zt.T), band_frac=0.35, subseq_padding=False)
                        T_tr_fold[idx_j] = C_j[tau]

                ch_f = fit_rigid_procrustes(U_tr, T_tr_fold, d_proj=dp_f)
                z_hat = np.mean(ch_f.transform_source(U_te), axis=0)
                z_cc_hat = np.ravel(ch_f.h_mu) + z_hat @ ch_f.Ph.T
                z_cc_hat /= np.linalg.norm(z_cc_hat) + EPS
                z_cc_true = np.mean(T_raw[te_m], axis=0)
                z_cc_true /= np.linalg.norm(z_cc_true) + EPS
                pred_page_vecs.append(z_cc_hat)
                true_page_vecs.append(z_cc_true)

            if eval_tot >= 2:
                from scipy.stats import binomtest

                self.lopo_8way_hits = eval_hits
                self.lopo_8way_total = eval_tot
                self.lopo_acc = float(eval_hits / eval_tot)
                chance_p = 1.0 / max(len(set(page_true_s.tolist())), 2)
                self.lopo_8way_p = float(binomtest(eval_hits, eval_tot, chance_p, alternative="greater").pvalue)

            if len(pred_page_vecs) >= 4:
                Zp = np.stack(pred_page_vecs, axis=0)
                Zt = np.stack(true_page_vecs, axis=0)
                Zp_c = Zp - Zp.mean(axis=0, keepdims=True)
                Zt_c = Zt - Zt.mean(axis=0, keepdims=True)
                Zp_c /= np.linalg.norm(Zp_c, axis=1, keepdims=True) + EPS
                Zt_c /= np.linalg.norm(Zt_c, axis=1, keepdims=True) + EPS
                S = Zp_c @ Zt_c.T
                self.lopo_cos = float(np.mean(np.diag(S)))
                wins, tot = 0, 0
                M_p = len(S)
                for i in range(M_p):
                    for j in range(i + 1, M_p):
                        tot += 1
                        if (S[i, i] + S[j, j]) > (S[i, j] + S[j, i]):
                            wins += 1
                self.lopo_2afc = float(wins / max(tot, 1))
                rng = np.random.default_rng(42)
                obs = self.lopo_cos
                nulls = [float(np.mean(np.sum(Zp_c * Zt_c[rng.permutation(M_p)], axis=1))) for _ in range(500)]
                self.lopo_perm_p = float((1 + np.sum(np.asarray(nulls) >= obs)) / 501)

        # Compute TouchID 8-Octant Lock %
        target_wins_per_sec = 10 if n_sec == 8 else 14
        pcts = []
        covered_secs_2p = 0
        for s_i, sid in enumerate(sec_ids):
            pages_s = len(set(p_ids[y == s_i].tolist())) if np.any(y == s_i) else 0
            wins_s = int(np.sum(y == s_i))
            cons = float(cons_by_s[s_i])
            if pages_s >= 2 and wins_s >= 6:
                covered_secs_2p += 1

            cov_p = min(1.0, wins_s / float(target_wins_per_sec)) * 0.35 + min(1.0, pages_s / 2.0) * 0.25
            cons_p = min(1.0, cons / 0.42) * 0.20 if wins_s >= 2 else 0.0
            sig_boost = 1.0 if (self.lopo_8way_total >= 8 and self.lopo_8way_p < 0.05) else (
                0.5 if (self.lopo_8way_total >= 4 and self.lopo_8way_p < 0.15) else 0.1
            )
            lopo_p = sig_boost * 0.20 if n_pages >= 4 else (0.04 if wins_s >= 2 else 0.0)
            lock_pct = float(np.clip((cov_p + cons_p + lopo_p) * 100.0, 0.0, 100.0))
            is_locked = bool(pages_s >= 2 and wins_s >= 6 and lock_pct >= 78.0)

            self.sector_lock_state[sid].update(
                {
                    "pages_done": pages_s,
                    "windows": wins_s,
                    "consistency": round(cons, 3),
                    "margin_c12": round(self.lopo_cos, 3),
                    "lock_pct": round(lock_pct, 1),
                    "locked": is_locked,
                }
            )
            pcts.append(lock_pct)

        self.overall_lock_pct = float(np.mean(pcts)) if pcts else 0.0

        # HONEST LOCK GATE (M3 / Neon #6 FIX):
        # Strictly requires >= 2 disjoint pages per covered sector AND significant held-out LOPO on deployed decoder!
        min_lopo_tot = 16 if n_sec == 8 else 8
        min_cov_secs = (n_sec - 1) if n_sec == 8 else n_sec
        enough_coverage = covered_secs_2p >= min_cov_secs
        verified_signal = bool(self.lopo_8way_total >= min_lopo_tot and self.lopo_8way_p < 0.05)
        self.manifold_locked = bool(enough_coverage and verified_signal)

        if self.manifold_locked:
            self.lock_status_message = (
                f"VERIFIED LOCK ({self.active_channels_label})! {n_pages} pages ({len(self.cal_X)} pairs) · "
                f"Deployed LOPO: {self.lopo_8way_hits}/{self.lopo_8way_total} ({self.lopo_acc:.0%}, p={self.lopo_8way_p:.4f})! "
                f"Ready for same-state Blind Target Test."
            )
        elif enough_coverage:
            self.lock_status_message = (
                f"Coverage met ({n_pages} pages, >=2p/sector), awaiting LOPO significance "
                f"(Deployed LOPO {self.lopo_8way_hits}/{self.lopo_8way_total}, p={self.lopo_8way_p:.3f}; need p<0.05)."
            )
        else:
            need_p = max(1, min_lopo_tot - self.lopo_8way_total)
            weakest = min(self.sector_lock_state.values(), key=lambda x: (x["pages_done"], x["lock_pct"]))
            self.lock_status_message = (
                f"Collecting >=2 pages/sector ({n_pages}p, {covered_secs_2p}/{min_cov_secs} sectors >=2p · ~{need_p} more pages). "
                f"Lowest: {weakest['label']} ({weakest['pages_done']}p)."
            )

        # Compute sector-level Gram RSA against CC_dirJW_50K centroids
        seen_s = [s_i for s_i in range(n_sec) if np.sum(y == s_i) >= 2]
        if len(seen_s) >= 4:
            G_e = P_sem[seen_s] @ P_sem[seen_s].T
            G_t = self.sector_centroids[seen_s] @ self.sector_centroids[seen_s].T
            triu = np.triu_indices(len(seen_s), k=1)
            if np.std(G_e[triu]) > 1e-8 and np.std(G_t[triu]) > 1e-8:
                from scipy.stats import spearmanr

                rv = float(spearmanr(G_e[triu], G_t[triu]).statistic)
                self.manifold_rsa = rv if np.isfinite(rv) else 0.0

        self._gw = gw
        self._P_sem = P_sem
        # M7 FIX: Always reset `_R_live` to identity whenever calibration is updated!
        self._R_live = np.eye(U.shape[1], dtype=np.float64)
        self._Z_clr_acc = np.zeros_like(P_sem)
        self._W_clr_acc = np.zeros(n_sec, dtype=np.float64)
        self._V_clr_acc = np.zeros(n_sec, dtype=np.float64)
        self.clr_R_fro_drift = 0.0

    # ------------------------------------------------------------------
    # Warm-Start From 3-Month-Old `canonical_80` (Core-4 Zero-Label CLR Demo!)
    # ------------------------------------------------------------------
    def warm_start_from_canonical(self) -> Dict[str, object]:
        with self._lock:
            self.reset_calibration("core4")
            d1 = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
            X1_raw = d1["eeg_windows"].astype(np.float64)
            words1 = [str(w) for w in d1["words"]]
            sec_ids = [s["id"] for s in self.sectors]
            fs1 = float(d1["fs"])
            feats, ys, tvecs = [], [], []
            for i in range(len(X1_raw)):
                f, _ = extract_30d_robust_car_logspd(X1_raw[i], fs=fs1)
                feats.append(f)
                si = sec_ids.index(words1[i])
                ys.append(si)
                tvecs.append(self.sector_centroids[si])
            X = np.stack(feats, axis=0)
            y = np.asarray(ys, dtype=int)
            T = np.stack(tvecs, axis=0)
            gw = GoldilocksWhitener(max_kappa=4.5, ridge_frac=0.12).fit(X)
            U = gw.transform(X)
            P_sem = np.zeros((4, U.shape[1]), dtype=np.float64)
            for s_i in range(4):
                v = np.mean(U[y == s_i], axis=0)
                P_sem[s_i] = v / (np.linalg.norm(v) + EPS)
            self._gw = gw
            self._P_sem = P_sem
            self.active_channels = [0, 1, 2, 3]
            self.active_channels_label = "all4"
            # Opus R2 P0-A + Neon R2 FIX: Clear stale rest_* state so features match unwhitened canonical_80,
            # NEVER set fake `lopo_2afc = 0.68`, and NEVER force `manifold_locked = True` without live LOPO!
            self.rest_eeg = None
            self.rest_whiten = None
            self.rest_feat_mean = None
            self.iaf_hz = None
            self._R_live = np.eye(U.shape[1], dtype=np.float64)
            self._Z_clr_acc = np.zeros_like(P_sem)
            self._W_clr_acc = np.zeros(4, dtype=np.float64)
            self._V_clr_acc = np.zeros(4, dtype=np.float64)
            self._procrustes_chart = fit_rigid_procrustes(U, T, d_proj=3)
            for sid in sec_ids:
                self.sector_lock_state[sid].update({"pages_done": 0, "windows": 20, "consistency": 0.0, "lock_pct": 50.0, "locked": False})
            self.overall_lock_pct = 50.0
            self.manifold_locked = False
            self.lopo_2afc = 0.50
            self.lopo_8way_hits = 0
            self.lopo_8way_total = 0
            self.lopo_8way_p = 1.0
            self.lock_status_message = (
                "Exploratory warm-start prior loaded (canonical_80, NOT locked for scored Blind Test — "
                "calibrate live for verified lock, or use Live Stream)."
            )
            self.phase = "live"
            self._log_ble("Warm-started from canonical_80 (exploratory prior only; manifold_locked=False).")
            return {"ok": True, "phase": "live", "manifold_locked": False}

    def load_last_saved_session(self) -> Dict[str, object]:
        """
        Loads the most recent saved paginated Muse `.npz` + `.json` from `muse_studio/sessions/`,
        re-extracts clean hum-safe features (`clean(AF7+AF8)` if ears have >72% 60Hz hum!),
        verifies 8-way LOPO, and prepares immediate Blind Target Test & Live Decode!
        """
        with self._lock:
            cands = sorted(SESSIONS_DIR.glob("muse_paginated_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not cands:
                return {"ok": False, "error": "No saved paginated Muse sessions found yet."}
            npz_p = cands[0]
            js_p = npz_p.with_suffix(".json")
            if not js_p.exists():
                return {"ok": False, "error": f"Missing metadata JSON for {npz_p.name}"}

            d = np.load(npz_p, allow_pickle=True)
            meta = json.load(open(js_p, "r", encoding="utf-8"))
            mode = str(meta.get("calib_mode", "story"))
            self.reset_calibration("core4" if mode == "core4" else "story")

            raw = d["raw_eeg"].astype(np.float64)
            ts = d["raw_timestamps"].astype(np.float64)
            fs = float(d["fs"]) if "fs" in d.files else MUSE_FS
            if "rest_eo" in d.files:
                self.rest_eeg = d["rest_eo"].astype(np.float64)
                self.iaf_hz, _ = detect_iaf(self.rest_eeg, fs=fs)
                self.active_channels, self.active_channels_label = detect_clean_channels(self.rest_eeg, fs=fs)
                self.rest_whiten, self.rest_feat_mean = fit_rest_congruence(
                    self.rest_eeg, fs=fs, active_channels=self.active_channels, iaf_hz=self.iaf_hz
                )
            else:
                self.active_channels, self.active_channels_label = detect_clean_channels(raw[: int(5 * fs)], fs=fs)
                self.rest_whiten, self.rest_feat_mean = None, None

            pages_meta = meta.get("completed_pages", [])
            page_by_id = {p.page_id: p for p in self.pages}
            sec_ids = [s["id"] for s in self.sectors]

            for pi, pm in enumerate(pages_meta):
                m = (ts >= float(pm["t_start"])) & (ts <= float(pm["t_end"]))
                seg = raw[m]
                if len(seg) < int(1.0 * fs):
                    continue
                p_obj = page_by_id.get(pm["page_id"])
                txt = p_obj.text if p_obj is not None else str(pm.get("title", ""))
                win_n = int(min(2.0 * fs, len(seg)))
                K = max(2, min(8, int(pm.get("n_trajectory_pairs", 6))))
                starts = sorted(set(int(s) for s in np.linspace(0, max(0, len(seg) - win_n), K, dtype=int)))
                _, clause_vecs = extract_subparagraph_clause_vectors(txt, self.atlas, n_clauses=len(starts), stopwords=CLOSED_CLASS_STOPWORDS)
                c_map = np.clip(np.round(np.linspace(0, len(clause_vecs) - 1, len(starts))).astype(int), 0, len(clause_vecs) - 1)
                aligned_c = clause_vecs[c_map]
                s_idx = sec_ids.index(str(pm["sector_id"])) if str(pm["sector_id"]) in sec_ids else 0

                eeg_seq = []
                for wi, st in enumerate(starts):
                    feat, diag = extract_hum_safe_logspd(
                        seg[st : st + win_n],
                        fs=fs,
                        active_channels=self.active_channels,
                        iaf_hz=self.iaf_hz,
                        rest_whiten=self.rest_whiten,
                        rest_feat_mean=self.rest_feat_mean,
                    )
                    rel = float(1.0 / (1.0 + max(0.0, diag.get("spike_frac", 0.0) * 10.0) ** 2))
                    eeg_seq.append(feat)
                    self.cal_X.append(feat)
                    self.cal_T.append(aligned_c[wi])
                    self.cal_sector_idx.append(s_idx)
                    self.cal_page_idx.append(len(self.completed_pages))
                    self.cal_reliability.append(rel)

                self.page_raw_segs.append(seg)
                self.page_eeg_seqs.append(np.stack(eeg_seq, axis=0))
                self.page_clause_seqs.append(aligned_c)
                self.completed_pages.append(pm)

            self._recompute_paginated_lock()
            self.last_saved_path = str(npz_p)
            self._log_ble(
                f"Loaded {npz_p.name} ({len(self.completed_pages)} pages, {self.active_channels_label}) -> "
                f"8-way LOPO: {self.lopo_8way_hits}/{self.lopo_8way_total} ({self.lopo_acc:.0%}, p={self.lopo_8way_p:.4f})!"
            )
            return {
                "ok": True,
                "file": npz_p.name,
                "pages": len(self.completed_pages),
                "active_channels": self.active_channels_label,
                "lopo_8way_hits": self.lopo_8way_hits,
                "lopo_8way_total": self.lopo_8way_total,
                "lopo_8way_p": round(self.lopo_8way_p, 4),
                "manifold_locked": self.manifold_locked,
            }

    # ------------------------------------------------------------------
    # Blind Target Verification Game (ZERO Visual Contamination / Observer Effect!)
    # ------------------------------------------------------------------
    def _sector_cue(self, sid: str) -> str:
        cues = {
            "FIRE": "Vivid orange flames, crackling embers, fierce dry hearth heat",
            "RIVER": "Cold rushing water, ocean tide swells, crashing waves & mist",
            "MUSIC": "Deep resonant cello chord, piano melody, rhythmic harmony",
            "MOUNTAIN": "Towering granite summit, icy alpine wind, sheer rock cliffs",
            "FOREST": "Ancient cedar grove, damp green moss, fresh pine needles",
            "COSMOS": "Spiral galaxy, starlight through a telescope, deep space orbit",
            "CITY": "Steel suspension bridge, glowing skyline, rumbling subway",
            "SCIENCE": "Quartz crystal lattice, prism spectrum, swinging pendulums",
        }
        return cues.get(sid, sid)

    def _update_blind_entropy_diagnostics(self) -> None:
        """Computes normalized prediction entropy & flags single-class mode collapse immediately."""
        n_c = max(int(self.blind_state.get("n_choices", 2)), 2)
        scored = [t for t in self.blind_trials_log if t.get("n_choices") == n_c and t.get("confirmed", True)]
        if not scored:
            self.blind_state["norm_entropy"] = 1.0
            self.blind_state["mode_collapse_warning"] = False
            return
        counts: Dict[str, int] = {}
        for t in scored:
            pid = str(t.get("predicted_id", ""))
            counts[pid] = counts.get(pid, 0) + 1
        tot = float(len(scored))
        probs = np.array([c / tot for c in counts.values()], dtype=np.float64)
        ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        norm_ent = float(ent / np.log(float(n_c)))
        self.blind_state["norm_entropy"] = round(norm_ent, 3)
        self.blind_state["mode_collapse_warning"] = bool(len(scored) >= 4 and norm_ent < 0.45)

    def _pick_blind_trial(self) -> None:
        n_c = int(self.blind_state.get("n_choices", 2))
        # M6 FIX: Only offer sectors with >= 2 calibration pages (or >= 1 in exploratory unlocked mode)
        min_pages = 2 if not self.blind_state.get("exploratory_unlocked", False) else 1
        eligible = [s for s in self.sectors if int(self.sector_lock_state[s["id"]]["pages_done"]) >= min_pages]
        if len(eligible) < 2:
            eligible = list(self.sectors)
        n_c = min(max(n_c, 2), len(eligible))
        self.blind_state["n_choices"] = n_c
        ranked = sorted(
            eligible,
            key=lambda s: (
                self.sector_lock_state[s["id"]]["pages_done"],
                self.sector_lock_state[s["id"]]["lock_pct"],
                self.sector_lock_state[s["id"]]["windows"],
            ),
            reverse=True,
        )
        pool = ranked[: max(n_c, min(4, len(ranked)))] if n_c == 2 else ranked[:n_c]
        rng = np.random.default_rng()
        if n_c == 2 and len(pool) >= 2:
            last_t = self.blind_state.get("target_id")
            idx_pair = rng.choice(len(pool), size=2, replace=False)
            choices = [pool[int(idx_pair[0])], pool[int(idx_pair[1])]]
            tgt = choices[0] if choices[0]["id"] != last_t else choices[1]
        else:
            choices = pool[:n_c]
            cands = [c for c in choices if c["id"] != self.blind_state.get("target_id")] or choices
            tgt = cands[int(rng.integers(0, len(cands)))]

        self.blind_state["choices"] = [{"id": c["id"], "label": c["label"], "color": c["color"], "cue": self._sector_cue(c["id"])} for c in choices]
        self.blind_state["secret_commitment_hash"] = None
        if self.blind_state.get("secret_mode"):
            self.blind_state["target_id"] = None
            self.blind_state["target_label"] = "YOUR SECRET CHOICE (PRE-REVEAL BLIND)"
            self.blind_state["target_cue"] = (
                "Pick ONE option silently, press Space, KEEP EYES OPEN on the dim dot (same state as calibration!), "
                "wait for the chime, then lock in your choice BEFORE the prediction is revealed!"
            )
        else:
            self.blind_state["target_id"] = tgt["id"]
            self.blind_state["target_label"] = tgt["label"]
            self.blind_state["target_cue"] = self._sector_cue(tgt["id"])
        self.blind_state["stage"] = "ready"
        self.blind_state["result"] = None

    def start_blind_test(
        self,
        n_choices: int = 2,
        secret_mode: bool = False,
        focus_sec: float = 6.0,
        reset_score: bool = False,
        allow_unlocked_exploratory: bool = False,
    ) -> Dict[str, object]:
        with self._lock:
            # M9 FIX: Hard-block Blind Target scoring in Replay / Demo mode!
            if self.source_mode != "live_lsl":
                return {
                    "ok": False,
                    "error": (
                        "Blind Target scoring is hard-blocked in Replay/Disconnected mode to prevent synthetic/leaked "
                        "evaluation. Connect your live Muse headband first!"
                    ),
                }
            if self._gw is None or self._P_sem is None:
                return {"ok": False, "error": "Calibrate (or click Load Last Saved Session) first!"}
            # M4 FIX: Require verified manifold lock unless explicitly tagged exploratory_unlocked!
            if not self.manifold_locked and not allow_unlocked_exploratory:
                return {
                    "ok": False,
                    "error": (
                        f"Manifold is not locked yet (Deployed LOPO: {self.lopo_8way_hits}/{self.lopo_8way_total}, "
                        f"p={self.lopo_8way_p:.3f}; need >=2 pages/sector and LOPO p < 0.05). Keep reading!"
                    ),
                }
            new_nc = int(np.clip(n_choices, 2, len(self.sectors)))
            # Prevent mixing different chance levels into a single binomial p-value!
            if new_nc != int(self.blind_state.get("n_choices", 2)) or bool(secret_mode) != bool(self.blind_state.get("secret_mode", False)):
                reset_score = True
            self.phase = "blind_test"
            self.blind_state["n_choices"] = new_nc
            self.blind_state["secret_mode"] = bool(secret_mode)
            self.blind_state["exploratory_unlocked"] = bool(not self.manifold_locked)
            self.blind_state["eyes_state"] = self.eyes_state
            self.blind_state["focus_sec"] = float(np.clip(focus_sec, 4.0, 12.0))
            self.blind_state["recommended_trials"] = 20 if new_nc == 2 else 36
            if reset_score:
                self.blind_state["history"] = []
                self.blind_state["hits"] = 0
                self.blind_state["total"] = 0
                self.blind_state["binom_p"] = 1.0
                self.blind_state["norm_entropy"] = 1.0
                self.blind_state["mode_collapse_warning"] = False
            self._pick_blind_trial()
            self._log_ble(
                f"Entered Same-State Blind Target Test ({new_nc}-choice, "
                f"{'Secret Pre-Reveal' if secret_mode else 'Guided'}, {self.blind_state['focus_sec']:.0f}s eyes-open fixation, "
                f"{'LOCKED' if self.manifold_locked else 'EXPLORATORY_UNLOCKED'})."
            )
            return {"ok": True, "blind": self.blind_state}

    def commit_secret_thought(self, commitment_hash: str) -> Dict[str, object]:
        """Optional SHA-256 pre-commitment recorded BEFORE focus starts in Secret mode (M10)."""
        with self._lock:
            if self.phase != "blind_test" or not self.blind_state.get("secret_mode"):
                return {"ok": False, "error": "Not in secret blind_test mode."}
            if self.blind_state.get("stage") != "ready":
                return {"ok": False, "error": "Can only pre-commit while stage is ready."}
            self.blind_state["secret_commitment_hash"] = str(commitment_hash)[:128]
            return {"ok": True, "secret_commitment_hash": self.blind_state["secret_commitment_hash"]}

    def begin_blind_focus(self) -> Dict[str, object]:
        with self._lock:
            if self.phase != "blind_test":
                return {"ok": False, "error": "Not in blind_test phase."}
            if self.source_mode != "live_lsl":
                return {"ok": False, "error": "Blind focus is hard-blocked outside live_lsl."}
            self.blind_state["stage"] = "focusing"
            self.blind_state["focus_start_ts"] = time.time()
            self.blind_state["result"] = None
            return {"ok": True}

    def _finish_blind_focus_locked(self) -> None:
        """
        Evaluates the same-state eyes-open dim fixation window using the EXACT SAME `2.0s`
        sliding-window decoder validated by LOPO (fixes M1, M5, M7, M8, M10!):
          - Trims first `0.75s` Space-press motor transient.
          - Extracts overlapping `2.0s` (`stride=0.5s`) rest-congruence-whitened Log-SPD sub-windows.
          - Scores strictly against FROZEN `self._P_sem` (ZERO `_R_live` CLR feedback contamination!).
          - In Secret mode, holds prediction HIDDEN (`stage='awaiting_confirm'`) until user confirms!
          - Persists COMPLETE per-trial receipt (`u_vec`, `probs`, timestamps, entropy) to `blind_trials_log`!
        """
        from scipy.stats import binomtest

        t_start = float(self.blind_state["focus_start_ts"])
        t_end = time.time()
        dur = float(self.blind_state["focus_sec"])
        seg = self._get_window_array(t_start, t_end)
        if len(seg) < int(1.5 * MUSE_FS):
            seg = self._get_recent_array(dur)
        if len(seg) < int(1.5 * MUSE_FS) or self._gw is None or self._P_sem is None:
            self.blind_state["stage"] = "ready"
            return

        # M1 & M5 FIX: Exact unified `2.0s` sliding-window sub-window average (trimming 0.75s onset!)
        feats_2s, rels_2s = extract_segment_2s_subwindows(
            seg,
            fs=MUSE_FS,
            active_channels=self.active_channels,
            iaf_hz=self.iaf_hz,
            rest_whiten=self.rest_whiten,
            rest_feat_mean=self.rest_feat_mean,
            win_sec=2.0,
            stride_sec=0.5,
            trim_onset_sec=0.75,
        )
        u = self._encode_subwindows_to_unit_u(self._gw, feats_2s, rels_2s)

        sec_ids = [s["id"] for s in self.sectors]
        choices = self.blind_state["choices"]
        choice_indices = [sec_ids.index(c["id"]) for c in choices]
        # M7 FIX: Score strictly against FROZEN calibration `self._P_sem` (NEVER drifted `_R_live`!)
        P_sub = self._P_sem[choice_indices]
        pred_local, c12_arr, probs = runner_up_contrast_scores(u[None, :], P_sub, beta=6.0)
        pi_local = int(pred_local[0])
        pred_c = choices[pi_local]
        c12 = float(c12_arr[0])

        choice_probs = {choices[k]["id"]: round(float(probs[0, k]), 4) for k in range(len(choices))}
        trial_idx = len(self.blind_trials_log)
        res: Dict[str, object] = {
            "trial_idx": trial_idx,
            "t_start": round(t_start, 3),
            "t_end": round(t_end, 3),
            "n_samples": int(len(seg)),
            "n_subwindows": int(len(feats_2s)),
            "source_mode": self.source_mode,
            "eyes_state": self.eyes_state,
            "manifold_locked": bool(self.manifold_locked),
            "exploratory_unlocked": bool(self.blind_state.get("exploratory_unlocked", False)),
            "active_channels": self.active_channels_label,
            "n_choices": len(choices),
            "secret_mode": bool(self.blind_state["secret_mode"]),
            "secret_commitment_hash": self.blind_state.get("secret_commitment_hash"),
            "choice_ids": [c["id"] for c in choices],
            "predicted_id": pred_c["id"],
            "predicted_label": pred_c["label"],
            "predicted_color": pred_c["color"],
            "c12": round(c12, 4),
            "probs": choice_probs,
            "target_id": self.blind_state["target_id"],
            "target_label": self.blind_state["target_label"],
            "hit": None,
            "confirmed": False,
            "u_vec": [round(float(v), 6) for v in u],
            "engine_version": ENGINE_VERSION,
        }

        if not self.blind_state["secret_mode"]:
            hit = bool(pred_c["id"] == self.blind_state["target_id"])
            res["hit"] = hit
            res["confirmed"] = True
            self.blind_trials_log.append(dict(res))
            self.blind_state["total"] = int(self.blind_state["total"]) + 1
            self.blind_state["hits"] = int(self.blind_state["hits"]) + int(hit)
            chance = 1.0 / max(len(choices), 2)
            self.blind_state["binom_p"] = round(
                float(binomtest(int(self.blind_state["hits"]), int(self.blind_state["total"]), chance, alternative="greater").pvalue),
                4,
            )
            self.blind_state["history"] = (self.blind_state["history"] + [{
                "trial_idx": trial_idx,
                "target": res["target_label"],
                "pred": res["predicted_label"],
                "hit": hit,
                "c12": res["c12"],
            }])[-40:]
            self._update_blind_entropy_diagnostics()
            self._log_ble(
                f"Blind Trial #{trial_idx + 1}: Target={res['target_id']} | Pred={res['predicted_id']} "
                f"(C12={c12:.2f}, {len(feats_2s)}x2s) -> {'HIT!' if hit else 'MISS'} "
                f"[{self.blind_state['hits']}/{self.blind_state['total']}, p={self.blind_state['binom_p']}, "
                f"H={self.blind_state['norm_entropy']}]"
            )
            self.blind_state["result"] = res
            self.blind_state["stage"] = "result"
            if self.source_mode == "live_lsl":
                self.save_session(autosave=True)
        else:
            # M10 FIX: Hold prediction HIDDEN until user confirms what they secretly thought!
            self.blind_state["result"] = res
            self.blind_state["stage"] = "awaiting_confirm"
            self._log_ble(f"Secret Trial #{trial_idx + 1} captured ({len(feats_2s)}x2s) — prediction sealed until user confirms choice.")

    def confirm_secret_thought(self, actual_sector_id: str, salt: Optional[str] = None) -> Dict[str, object]:
        """
        Pre-reveal Secret Mind-Read confirmation (fixes M10 reporting bias + double-click bug!):
        User locks in their true secret thought BEFORE seeing `predicted_id`; server verifies
        optional SHA-256 pre-commitment hash, reveals verdict once (idempotent), and persists receipt!
        """
        from scipy.stats import binomtest

        with self._lock:
            res = self.blind_state.get("result")
            if not res or self.blind_state.get("stage") != "awaiting_confirm":
                return {"ok": False, "error": "No unconfirmed secret trial awaiting confirmation."}
            if res.get("confirmed"):
                return {"ok": False, "error": "Trial already confirmed (idempotent guard)."}
            valid_ids = list(res.get("choice_ids", []))
            if actual_sector_id not in valid_ids:
                return {"ok": False, "error": f"Invalid sector_id '{actual_sector_id}'; expected one of {valid_ids}."}

            # Verify SHA-256 pre-commitment if one was submitted prior to focus
            comm = res.get("secret_commitment_hash")
            comm_verified: Optional[bool] = None
            if comm and salt is not None:
                expected = hashlib.sha256(f"{actual_sector_id}:{salt}".encode("utf-8")).hexdigest()
                comm_verified = bool(expected == str(comm))
                res["secret_commitment_verified"] = comm_verified

            hit = bool(res["predicted_id"] == actual_sector_id)
            res["target_id"] = actual_sector_id
            sec_map = {s["id"]: s["label"] for s in self.sectors}
            res["target_label"] = sec_map.get(actual_sector_id, actual_sector_id)
            res["hit"] = hit
            res["confirmed"] = True
            self.blind_trials_log.append(dict(res))

            self.blind_state["total"] = int(self.blind_state["total"]) + 1
            self.blind_state["hits"] = int(self.blind_state["hits"]) + int(hit)
            chance = 1.0 / max(len(self.blind_state["choices"]), 2)
            self.blind_state["binom_p"] = round(
                float(binomtest(int(self.blind_state["hits"]), int(self.blind_state["total"]), chance, alternative="greater").pvalue),
                4,
            )
            self.blind_state["history"] = (self.blind_state["history"] + [{
                "trial_idx": res["trial_idx"],
                "target": res["target_label"],
                "pred": res["predicted_label"],
                "hit": hit,
                "c12": res["c12"],
            }])[-40:]
            self.blind_state["stage"] = "result"
            self._update_blind_entropy_diagnostics()
            self._log_ble(
                f"Secret Mind-Read revealed: True={actual_sector_id} | Pred={res['predicted_id']} -> "
                f"{'NAILED IT!' if hit else 'MISS'} [{self.blind_state['hits']}/{self.blind_state['total']}, "
                f"p={self.blind_state['binom_p']}, H={self.blind_state['norm_entropy']}]"
            )
            if self.source_mode == "live_lsl":
                self.save_session(autosave=True)
            return {
                "ok": True,
                "hit": hit,
                "predicted_id": res["predicted_id"],
                "hits": self.blind_state["hits"],
                "total": self.blind_state["total"],
                "binom_p": self.blind_state["binom_p"],
                "norm_entropy": self.blind_state["norm_entropy"],
                "commitment_verified": comm_verified,
            }

    def next_blind_trial(self) -> Dict[str, object]:
        with self._lock:
            self._pick_blind_trial()
            return {"ok": True, "blind": self.blind_state}

    # ------------------------------------------------------------------
    # Live Streaming Readout + Zero-Label Living Mind CLR (`dK/dt != 0`)
    # ------------------------------------------------------------------
    def start_live_decode(self) -> Dict[str, object]:
        with self._lock:
            if self._gw is None or self._P_sem is None:
                return {"ok": False, "error": "Read & paginate at least 2 paragraphs (or Warm-Start) first!"}
            self.phase = "live"
            self._log_ble("Entered Live Streaming Decode mode (250 ms stride, Wave-21 C_12 valve).")
            return {"ok": True}

    def toggle_clr(self, enabled: bool) -> Dict[str, object]:
        with self._lock:
            self.clr_enabled = bool(enabled)
            self._log_ble(f"Living Mind Zero-Label CLR (dK/dt != 0): {'ON' if self.clr_enabled else 'OFF'}")
            return {"ok": True, "clr_enabled": self.clr_enabled}

    def _step_live_decode_if_due(self) -> None:
        now = time.time()
        if self.phase != "live" or self._gw is None or self._P_sem is None:
            return
        if (now - self.last_decode_ts) < 0.28:
            return
        buf = self._get_recent_array(2.0)
        if len(buf) < int(1.5 * MUSE_FS):
            return
        self.last_decode_ts = now

        feat, _ = extract_hum_safe_logspd(
            buf,
            fs=MUSE_FS,
            active_channels=self.active_channels,
            iaf_hz=self.iaf_hz,
            rest_whiten=self.rest_whiten,
            rest_feat_mean=self.rest_feat_mean,
        )
        u_raw = self._gw.transform(feat[None, :])[0]
        xn = (feat - self._gw.mean_) / self._gw.std_
        u_un = xn @ self._gw.W_
        ratio = float(np.linalg.norm(u_un)) / max(np.sqrt(len(u_un)), 1.0)
        r_t = float(1.0 / (1.0 + max(0.0, ratio - 1.30) ** 2))
        u = u_raw / (np.linalg.norm(u_raw) + EPS)

        n_sec = len(self.sectors)
        P_prior = self._P_sem @ self._R_live
        P_eff = np.zeros_like(P_prior)
        for s_i in range(n_sec):
            zn = float(np.linalg.norm(self._Z_clr_acc[s_i]))
            margin = max(0.0, zn - 0.15 * float(self._V_clr_acc[s_i]))
            z_dir = self._Z_clr_acc[s_i] / (zn + EPS) if zn > 1e-8 else np.zeros_like(u)
            v = 2.0 * P_prior[s_i] + margin * z_dir
            P_eff[s_i] = v / (np.linalg.norm(v) + EPS)

        pred_arr, c12_arr, probs = runner_up_contrast_scores(u[None, :], P_eff, beta=6.0)
        pred_i = int(pred_arr[0])
        c12 = float(c12_arr[0])
        gate_open = bool(c12 >= 0.25 and r_t >= 0.55)

        if self.clr_enabled:
            # Entropy / class-balance guard (M7): prevent a single drifted class from hoarding CLR weight!
            tot_w = float(np.sum(self._W_clr_acc))
            class_share = float(self._W_clr_acc[pred_i] / (tot_w + EPS)) if tot_w > 1e-6 else 0.0
            balanced_ok = (self.clr_updates < 6) or (class_share < 0.45)
            if c12 > 0.30 and r_t > 0.60 and balanced_ok:
                w_b = r_t * c12 * 0.45
                self._Z_clr_acc[pred_i] = 0.985 * self._Z_clr_acc[pred_i] + w_b * u
                self._W_clr_acc[pred_i] = 0.985 * self._W_clr_acc[pred_i] + w_b
                self._V_clr_acc[pred_i] = 0.985 * self._V_clr_acc[pred_i] + w_b * r_t
                self.clr_updates += 1
                active = [s for s in range(n_sec) if np.linalg.norm(self._Z_clr_acc[s]) > max(0.5, 0.15 * self._V_clr_acc[s])]
                if len(active) >= min(3, n_sec):
                    A_src = np.stack([self._Z_clr_acc[s] / (np.linalg.norm(self._Z_clr_acc[s]) + EPS) for s in active], axis=0)
                    B_tgt = self._P_sem[active]
                    U_s, _, Vt_s = np.linalg.svd(B_tgt.T @ A_src + 1.5 * np.eye(len(u)))
                    self._R_live = U_s @ Vt_s
                    self.clr_R_fro_drift = round(float(np.linalg.norm(self._R_live - np.eye(len(u)))), 4)
            else:
                self.clr_gated_skips += 1

        nearest_words: List[Dict[str, object]] = []
        if self._procrustes_chart is not None:
            u_rot = self._R_live @ u
            z_p = np.ravel(self._procrustes_chart.transform_source(u_rot[None, :]))
            z_cc = np.ravel(self._procrustes_chart.h_mu) + z_p @ self._procrustes_chart.Ph.T
            z_cc = z_cc / (np.linalg.norm(z_cc) + EPS)
            sims = self._lex_vecs @ z_cc
            top_k = np.argsort(-sims)[:6]
            nearest_words = [{"word": self._lex_words[int(k)], "score": round(float(sims[int(k)]), 3)} for k in top_k]

        sec_probs = {self.sectors[i]["id"]: round(float(probs[0, i]), 3) for i in range(n_sec)}
        self.live_decode = {
            "active": True,
            "top_sector": self.sectors[pred_i]["id"],
            "top_label": self.sectors[pred_i]["label"],
            "c12": round(c12, 3),
            "gate_open": gate_open,
            "sector_probs": sec_probs,
            "nearest_words": nearest_words,
            "reliability": round(r_t, 3),
        }

    # ------------------------------------------------------------------
    # Permanent Raw Session Archive Saver (ZERO Data Ever Lost!)
    # ------------------------------------------------------------------
    def save_session(self, autosave: bool = False) -> Dict[str, object]:
        with self._lock:
            stamp = self._autosave_id if autosave else time.strftime("%Y%m%d_%H%M%S")
            prefix = "muse_autosave" if autosave else "muse_paginated"
            npz_path = SESSIONS_DIR / f"{prefix}_{self.calib_mode}_{stamp}.npz"
            meta_path = SESSIONS_DIR / f"{prefix}_{self.calib_mode}_{stamp}.json"
            raw_arr = np.asarray(self._raw_archive, dtype=np.float32) if self._raw_archive else np.zeros((0, 4), dtype=np.float32)
            raw_ts = np.asarray(self._raw_archive_ts, dtype=np.float64) if self._raw_archive_ts else np.zeros((0,), dtype=np.float64)

            payload = {
                "raw_eeg": raw_arr,
                "raw_timestamps": raw_ts,
                "fs": np.array(MUSE_FS, dtype=np.float64),
                "iaf_hz": np.array(self.iaf_hz if self.iaf_hz is not None else np.nan, dtype=np.float64),
            }
            if self.rest_eeg is not None:
                payload["rest_eo"] = self.rest_eeg.astype(np.float32)
            if self.rest_feat_mean is not None and len(self.rest_feat_mean) > 0:
                payload["rest_feat_mean"] = self.rest_feat_mean.astype(np.float32)
            if self.cal_X:
                payload["cal_X"] = np.stack(self.cal_X, axis=0).astype(np.float32)
                payload["cal_T"] = np.stack(self.cal_T, axis=0).astype(np.float32)
                payload["cal_sector_idx"] = np.asarray(self.cal_sector_idx, dtype=np.int32)
                payload["cal_page_idx"] = np.asarray(self.cal_page_idx, dtype=np.int32)
            if self._P_sem is not None:
                payload["P_sem"] = self._P_sem.astype(np.float32)
            if self._R_live is not None:
                payload["R_live"] = self._R_live.astype(np.float32)
            # M8 FIX: Persist per-trial `u_vec` arrays for every scored blind trial!
            if self.blind_trials_log:
                u_list = [np.asarray(t["u_vec"], dtype=np.float32) for t in self.blind_trials_log if "u_vec" in t]
                if u_list and len(set(len(u) for u in u_list)) == 1:
                    payload["blind_u_vecs"] = np.stack(u_list, axis=0)

            np.savez_compressed(npz_path, **payload)
            meta = {
                "engine_version": ENGINE_VERSION,
                "timestamp": stamp,
                "source_mode": self.source_mode,
                "eyes_state": self.eyes_state,
                "calib_mode": self.calib_mode,
                "book_title": self.pages[0].book_title if self.pages else "",
                "stream_name": self.stream_name,
                "total_raw_samples": int(len(raw_arr)),
                "active_channels": list(self.active_channels),
                "active_channels_label": self.active_channels_label,
                "iaf_hz": round(self.iaf_hz, 2) if self.iaf_hz is not None else None,
                "rest_congruence_active": bool(self.rest_whiten is not None),
                "rest_cond": self.rest_cond,
                "mode_damped_count": self.mode_damped_count,
                "overall_lock_pct": round(self.overall_lock_pct, 1),
                "manifold_locked": self.manifold_locked,
                "lopo_8way_hits": self.lopo_8way_hits,
                "lopo_8way_total": self.lopo_8way_total,
                "lopo_8way_acc": round(self.lopo_acc, 4),
                "lopo_8way_p": round(self.lopo_8way_p, 4),
                "lopo_cos": round(self.lopo_cos, 4),
                "lopo_2afc": round(self.lopo_2afc, 4),
                "lopo_perm_p": round(self.lopo_perm_p, 4),
                "manifold_rsa": round(self.manifold_rsa, 4),
                "dtw_refinements": self.dtw_refinements,
                "clr_updates": self.clr_updates,
                "clr_R_fro_drift": self.clr_R_fro_drift,
                "sector_locks": self.sector_lock_state,
                "completed_pages": self.completed_pages,
                # M8 / P0-5 FIX: Persist COMPLETE untruncated blind trial receipts (`u_vec`, `probs`, `c12`)!
                "blind_summary": {
                    "n_choices": self.blind_state.get("n_choices"),
                    "secret_mode": self.blind_state.get("secret_mode"),
                    "exploratory_unlocked": self.blind_state.get("exploratory_unlocked"),
                    "hits": self.blind_state.get("hits"),
                    "total": self.blind_state.get("total"),
                    "binom_p": self.blind_state.get("binom_p"),
                    "norm_entropy": self.blind_state.get("norm_entropy"),
                    "mode_collapse_warning": self.blind_state.get("mode_collapse_warning"),
                    "total_logged_trials": len(self.blind_trials_log),
                },
                "blind_trials": self.blind_trials_log,
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            self.last_saved_path = str(npz_path)
            self._log_ble(f"Saved paginated archive ({len(raw_arr)} raw samples, {len(self.cal_X)} aligned pairs) -> {npz_path.name}")
            return {"ok": True, "npz_path": str(npz_path), "json_path": str(meta_path), "samples": int(len(raw_arr)), "pairs": len(self.cal_X)}

    def _get_recent_array(self, sec: float) -> np.ndarray:
        n = int(sec * MUSE_FS)
        if not self._ring:
            return np.zeros((0, 4), dtype=np.float64)
        data = list(self._ring)
        return np.asarray(data[-n:], dtype=np.float64)

    def _get_window_array(self, t_start: float, t_end: float) -> np.ndarray:
        if not self._raw_archive_ts:
            return np.zeros((0, 4), dtype=np.float64)
        rows = []
        for i in range(len(self._raw_archive_ts) - 1, -1, -1):
            ts = self._raw_archive_ts[i]
            if ts < t_start:
                break
            if ts <= t_end:
                rows.append(self._raw_archive[i])
        if not rows:
            return np.zeros((0, 4), dtype=np.float64)
        rows.reverse()
        return np.asarray(rows, dtype=np.float64)

    def get_snapshot(self) -> Dict[str, object]:
        with self._lock:
            self._step_live_decode_if_due()
            now = time.time()
            # Auto-finish Blind Focus window when countdown completes!
            if self.phase == "blind_test" and self.blind_state.get("stage") == "focusing":
                elapsed_f = now - float(self.blind_state.get("focus_start_ts", now))
                if elapsed_f >= float(self.blind_state.get("focus_sec", 6.0)):
                    self._finish_blind_focus_locked()

            recent = self._get_recent_array(1.5)
            health = compute_channel_health(recent, fs=MUSE_FS)

            if len(recent) >= 16:
                xc = recent - np.median(recent, axis=0, keepdims=True)
                idx = np.linspace(0, len(xc) - 1, min(128, len(xc)), dtype=int)
                wave = np.round(np.clip(xc[idx], -180.0, 180.0), 1).T.tolist()
            else:
                wave = [[0.0] * 32 for _ in range(4)]

            packet_age_ms = int((now - self.last_packet_time) * 1000) if self.last_packet_time > 0 else -1
            rest_elapsed = round(max(0.0, now - self.rest_start_ts), 1) if self.phase == "rest" else 0.0
            page_dwell = round(max(0.0, now - self.current_page_start_ts), 1) if (self.phase == "calibrating" and self.current_page) else 0.0

            return {
                "ts": round(now, 3),
                "source_mode": self.source_mode,
                "conn_status": self.conn_status,
                "conn_message": self.conn_message,
                "stream_name": self.stream_name,
                "actual_fs": self.actual_fs,
                "packet_age_ms": packet_age_ms,
                "total_samples": self.total_samples,
                "health": health,
                "waveform": wave,
                "ble_logs": list(self.ble_logs)[-10:],
                "phase": self.phase,
                "calib_mode": self.calib_mode,
                "book_title": self.pages[0].book_title if self.pages else "",
                "total_book_pages": len(self.pages),
                "rest": {
                    "elapsed_sec": rest_elapsed,
                    "target_sec": self.rest_duration_target,
                    "iaf_hz": round(self.iaf_hz, 2) if self.iaf_hz is not None else None,
                    "rest_cond": self.rest_cond,
                    "mode_damped_count": self.mode_damped_count,
                    "calibrated": self.rest_eeg is not None,
                    "rest_congruence_active": bool(self.rest_whiten is not None),
                    "eyes_state": self.eyes_state,
                    "active_channels": self.active_channels_label,
                },
                "calibration": {
                    "current_page": asdict(self.current_page) if self.current_page else None,
                    "page_dwell_sec": page_dwell,
                    "pages_completed": len(self.completed_pages),
                    "total_windows": len(self.cal_X),
                    "overall_lock_pct": round(self.overall_lock_pct, 1),
                    "manifold_locked": self.manifold_locked,
                    "lock_status_message": self.lock_status_message,
                    "lopo_cos": round(self.lopo_cos, 3),
                    "lopo_2afc": round(self.lopo_2afc, 3),
                    "lopo_perm_p": round(self.lopo_perm_p, 4),
                    "lopo_acc": round(self.lopo_acc, 3),
                    "lopo_8way_hits": self.lopo_8way_hits,
                    "lopo_8way_total": self.lopo_8way_total,
                    "lopo_8way_p": round(self.lopo_8way_p, 4),
                    "active_channels": self.active_channels_label,
                    "manifold_rsa": round(self.manifold_rsa, 3),
                    "dtw_refinements": self.dtw_refinements,
                    "sectors": [self.sector_lock_state[s["id"]] for s in self.sectors],
                },
                "blind": {
                    **{k: v for k, v in self.blind_state.items() if k != "result"},
                    "focus_elapsed": round(max(0.0, now - float(self.blind_state.get("focus_start_ts", now))), 2)
                    if self.blind_state.get("stage") == "focusing"
                    else 0.0,
                    # M10 FIX: In `awaiting_confirm` (Secret Mind-Read), SEAL prediction/probs/c12 until user confirms!
                    "result": (
                        {"sealed": True, "n_subwindows": self.blind_state["result"].get("n_subwindows")}
                        if (self.blind_state.get("stage") == "awaiting_confirm" and self.blind_state.get("result"))
                        else (
                            {k: v for k, v in self.blind_state["result"].items() if k != "u_vec"}
                            if self.blind_state.get("result")
                            else None
                        )
                    ),
                },
                "live": {
                    **self.live_decode,
                    "clr_enabled": self.clr_enabled,
                    "clr_updates": self.clr_updates,
                    "clr_gated_skips": self.clr_gated_skips,
                    "clr_R_fro_drift": self.clr_R_fro_drift,
                },
                "last_saved_path": self.last_saved_path,
            }

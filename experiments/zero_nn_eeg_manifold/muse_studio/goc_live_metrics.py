"""Additive, Read-Only Live Geometry of Consciousness (protocols-v0.4) Telemetry for Muse Studio.

Purely read-only observer over MuseStudioEngine's rolling EEG ring buffer (`_ring`)
or any `(N, 4)` 256 Hz Muse EEG array. Never mutates engine calibration, whitening,
blind-test commitment, or Procrustes lock state.

Explicit scope (Geometry of Consciousness Part IX §6):
  - 4-channel dry consumer Muse (`TP9, AF7, AF8, TP10`) is scoped to within-person
    contrasts on carrier-safe `C4` phase synchrony/metastability (`PAS`), `C2`
    recurrence/winding on the 30D multiband Log-SPD tangent manifold, physiological
    benchmarks (`LZC`, `IAF`, `1/f` slope), and `C5(a)` predictive self-access.
  - Exploratory signed `C3''` intrinsic curvature is reported as a diagnostic only
    (not a whole-cortex topological test).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, iirnotch, welch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def _preprocess_4ch(raw: np.ndarray, fs: float = 256.0) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError(f"Expected (N, C>=2) EEG array, got {x.shape}")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - np.mean(x, axis=0, keepdims=True)
    nyq = 0.5 * fs
    b, a = butter(4, [max(1.0 / nyq, 1e-4), min(45.0 / nyq, 0.98)], btype="bandpass")
    if len(x) > 3 * max(len(a), len(b)) + 4:
        x = filtfilt(b, a, x, axis=0)
        for f0 in (60.0, 50.0):
            if 0.0 < f0 < nyq - 1.0:
                bn, an = iirnotch(f0 / nyq, Q=30.0)
                x = filtfilt(bn, an, x, axis=0)
    return x


def _spd_log_vec(cov: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    m = cov.shape[0]
    scale = max(float(np.trace(cov)) / max(m, 1), 1e-12)
    reg = (1.0 - shrink) * cov + shrink * scale * np.eye(m, dtype=np.float64)
    reg = 0.5 * (reg + reg.T)
    w, v = np.linalg.eigh(reg)
    w = np.clip(w, 1e-10, None)
    log_c = (v * np.log(w)) @ v.T
    iu = np.triu_indices(m)
    vec = log_c[iu].copy()
    vec[iu[0] != iu[1]] *= math.sqrt(2.0)
    return vec


def _carrier_safe_pas(x: np.ndarray, fs: float, f_lo: float, f_hi: float,
                      win_sec: float = 0.5, hop_sec: float = 0.25) -> Dict[str, float]:
    nyq = 0.5 * fs
    b, a = butter(3, [max(f_lo / nyq, 1e-4), min(f_hi / nyq, 0.98)], btype="bandpass")
    xf = filtfilt(b, a, x, axis=0)
    an = hilbert(xf, axis=0)
    r_inst = np.abs(np.mean(an / (np.abs(an) + 1e-12), axis=1))
    win = max(int(round(win_sec * fs)), 16)
    hop = max(int(round(hop_sec * fs)), 4)
    r_win = np.array([float(np.mean(r_inst[s: s + win])) for s in range(0, len(r_inst) - win + 1, hop)])
    if len(r_win) == 0:
        return {"mean_pas": 0.0, "metastability_std": 0.0, "band_residence_06_09": 0.0}
    inband = (r_win >= 0.6) & (r_win <= 0.9)
    return {
        "mean_pas": float(np.mean(r_win)),
        "metastability_std": float(np.std(r_win)),
        "band_residence_06_09": float(np.mean(inband)),
    }


def _signed_c3_quick(X: np.ndarray, max_tri: int = 400, seed: int = 0) -> Dict[str, Any]:
    """Fast real-time signed Gauss-Bonnet C3'' diagnostic on 30D Log-SPD trajectory."""
    n = len(X)
    if n < 30:
        return {"K_hat": None, "spearman": None, "n_triangles": 0}
    xc = X - np.mean(X, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(xc * xc, axis=1))))
    P = xc / max(rms, 1e-12)
    k = int(np.clip(round(1.3 * math.sqrt(n)), 10, min(28, n - 3)))
    rng = np.random.default_rng(seed)
    _, nbr = cKDTree(P).query(P, k=k + 1)
    nbr = nbr[:, 1:]
    T = np.empty((n, P.shape[1], 2), dtype=np.float64)
    for i in range(n):
        Y = P[nbr[i]] - np.mean(P[nbr[i]], axis=0)
        _, _, vt = np.linalg.svd(Y, full_matrices=False)
        T[i] = vt[:2].T
    nbr_sets = [set(row.tolist()) for row in nbr]
    tris = []
    for i in rng.permutation(n):
        js = nbr[i]
        for a in range(k):
            j = int(js[a])
            for b in range(a + 1, k):
                l = int(js[b])
                if l in nbr_sets[j] or j in nbr_sets[l]:
                    tris.append((int(i), j, l))
        if len(tris) >= 2 * max_tri:
            break
    if len(tris) < 12:
        return {"K_hat": None, "spearman": None, "n_triangles": len(tris)}
    tris_arr = np.asarray(tris, dtype=np.int64)
    if len(tris_arr) > max_tri:
        tris_arr = tris_arr[rng.choice(len(tris_arr), max_tri, replace=False)]

    def _pol(m: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(m)
        return u @ vt

    ang, area = [], []
    for i, j, l in tris_arr:
        ua = T[i].T @ (P[j] - P[i])
        ub = T[i].T @ (P[l] - P[i])
        cr = float(ua[0] * ub[1] - ua[1] * ub[0])
        if abs(cr) < 1e-12:
            continue
        jj, ll = (j, l) if cr > 0.0 else (l, j)
        H = _pol(T[i].T @ T[ll]) @ _pol(T[ll].T @ T[jj]) @ _pol(T[jj].T @ T[i])
        if float(np.linalg.det(H)) > 0.0:
            ang.append(float(np.arctan2(H[1, 0], H[0, 0])))
            area.append(0.5 * abs(cr))
    if len(ang) < 12:
        return {"K_hat": None, "spearman": None, "n_triangles": len(ang)}
    ang_a, area_a = np.asarray(ang), np.asarray(area)
    rho = float(spearmanr(area_a, ang_a).statistic)
    mask = area_a >= float(np.percentile(area_a, 25.0))
    k_hat = float(np.median(ang_a[mask] / np.maximum(area_a[mask], 1e-12)))
    return {
        "K_hat": k_hat,
        "spearman": rho if np.isfinite(rho) else 0.0,
        "n_triangles": int(len(ang)),
    }


def compute_live_goc_metrics(
    raw_eeg: np.ndarray,
    *,
    fs: float = 256.0,
    iaf_hz: Optional[float] = None,
    win_sec: float = 0.5,
    hop_sec: float = 0.25,
) -> Dict[str, Any]:
    """Compute live Geometry of Consciousness (protocols-v0.4) telemetry on a Muse buffer."""
    arr = np.asarray(raw_eeg, dtype=np.float64)
    n_s = len(arr)
    min_samples = int(4.0 * fs)
    if arr.ndim != 2 or n_s < min_samples:
        return {
            "ok": True,
            "ready": False,
            "protocol_tag": "protocols-v0.4",
            "buffered_sec": round(n_s / max(fs, 1.0), 2),
            "min_required_sec": 4.0,
        }

    x = _preprocess_4ch(arr, fs=fs)
    nperseg = min(int(4 * fs), len(x))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, axis=0)
    mean_psd = np.mean(psd, axis=1) + 1e-20

    if iaf_hz is not None and np.isfinite(iaf_hz):
        iaf = float(np.clip(iaf_hz, 7.5, 13.0))
    else:
        ma = (freqs >= 7.0) & (freqs <= 13.5)
        iaf = float(freqs[ma][int(np.argmax(mean_psd[ma]))]) if np.any(ma) else 10.0

    # 1/f aperiodic slope
    mf = ((freqs >= 2.0) & (freqs <= 7.0)) | ((freqs >= 14.0) & (freqs <= 40.0))
    slope = float(np.polyfit(np.log10(freqs[mf]), np.log10(mean_psd[mf]), 1)[0]) if np.sum(mf) >= 5 else None

    # Carrier-safe C4 PAS in IAF-alpha and delta
    c4_alpha = _carrier_safe_pas(x, fs, max(5.5, iaf - 2.0), min(14.5, iaf + 2.0), win_sec, hop_sec)
    c4_delta = _carrier_safe_pas(x, fs, 1.0, 4.0, win_sec, hop_sec)

    # 30D 3-band Log-SPD trajectory
    nyq = 0.5 * fs
    bands = [(4.0, 8.0), (max(5.5, iaf - 2.0), min(14.5, iaf + 2.0)), (13.0, 30.0)]
    bsigs = [
        filtfilt(*butter(3, [max(lo / nyq, 1e-4), min(hi / nyq, 0.98)], btype="bandpass"), x, axis=0)
        for lo, hi in bands
    ]
    win = max(int(round(win_sec * fs)), 16)
    hop = max(int(round(hop_sec * fs)), 4)
    hann = np.hanning(win)[:, None]
    w_sum = float(np.sum(hann * hann))
    starts = list(range(0, len(x) - win + 1, hop))
    traj = np.empty((len(starts), len(bands) * (x.shape[1] * (x.shape[1] + 1) // 2)), dtype=np.float64)
    for ti, st in enumerate(starts):
        parts = []
        for bs in bsigs:
            seg = (bs[st: st + win] - np.mean(bs[st: st + win], axis=0, keepdims=True)) * hann
            parts.append(_spd_log_vec((seg.T @ seg) / max(w_sum, 1e-12)))
        traj[ti] = np.concatenate(parts)

    # Centered trajectory C2 returns & C4 adjacent alignment
    xc = traj - np.mean(traj, axis=0, keepdims=True)
    u = xc / (np.linalg.norm(xc, axis=1, keepdims=True) + 1e-12)
    adj_align = float(np.mean(np.sum(u[:-1] * u[1:], axis=1))) if len(u) > 1 else 0.0

    # C2 greedy returns at q99 baseline-relative threshold
    min_lag = max(4, int(round(win_sec / hop_sec)) + 2)
    n_returns = 0
    n_winding = 0
    if len(u) > min_lag + 4:
        C = u @ u.T
        iu = np.triu_indices(len(u), k=min_lag)
        thr = float(np.percentile(C[iu], 99.0))
        _, _, vt = np.linalg.svd(u - u.mean(axis=0), full_matrices=False)
        basis = vt[:2]
        ctr = u.mean(axis=0)
        t_idx = 0
        while t_idx < len(u) - min_lag:
            hits = np.where(C[t_idx, t_idx + min_lag:] > thr)[0]
            if len(hits):
                te = t_idx + min_lag + int(hits[0])
                n_returns += 1
                proj = (u[t_idx: te + 1] - ctr) @ basis.T
                ang = np.arctan2(proj[:, 1], proj[:, 0])
                da = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
                if int(np.round(da.sum() / (2.0 * np.pi))) != 0:
                    n_winding += 1
                t_idx = te
            else:
                t_idx += 1

    c3_diag = _signed_c3_quick(traj, max_tri=400, seed=0)

    return {
        "ok": True,
        "ready": True,
        "protocol_tag": "protocols-v0.4",
        "scope_note": "4-ch Muse: within-person C2/C4 telemetry; C3'' exploratory diagnostic only (Part IX §6).",
        "buffered_sec": round(n_s / fs, 2),
        "n_windows": int(len(traj)),
        "state_dim": int(traj.shape[1]),
        "iaf_hz": round(iaf, 2),
        "aperiodic_slope": round(slope, 3) if slope is not None else None,
        "c2_looping": {"n_returns_q99": int(n_returns), "n_nonzero_winding": int(n_winding)},
        "c4_alpha_pas": c4_alpha,
        "c4_delta_pas": c4_delta,
        "c4_adjacent_alignment": round(adj_align, 4),
        "c3_double_prime_exploratory": c3_diag,
    }


def compute_engine_goc_snapshot(engine: Any) -> Dict[str, Any]:
    """Read-only live GoC snapshot extracted safely from a MuseStudioEngine instance."""
    with engine._lock:
        ring_copy = list(engine._ring)
        iaf = engine.iaf_hz
        active_ch = list(engine.active_channels)
    if not ring_copy:
        return {"ok": True, "ready": False, "protocol_tag": "protocols-v0.4", "buffered_sec": 0.0}
    arr = np.asarray(ring_copy, dtype=np.float64)
    if active_ch and arr.shape[1] >= max(active_ch) + 1:
        arr = arr[:, active_ch]
    return compute_live_goc_metrics(arr, fs=256.0, iaf_hz=iaf)

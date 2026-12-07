"""
Clean-Room Pure-Physics Zero-NN EEG Manifold, Denoising & Language Alignment Module.

Core Philosophy: No AI, No Neural Networks, All Physics, Math, and Geometry.
- Strictly stdlib + NumPy + SciPy signal/linalg + existing `zero_nn` library.
- Zero PyTorch, zero sklearn, zero backpropagation, zero edits to legacy `wayfaring/`.

Implements the formal Foundation Lean 4 + `zero_nn v0.16.0` + Wave 21 upgrades directly
on raw consumer (4-ch Muse) and higher-density (32-ch) EEG:
1. Consumer-grade physics denoising:
   - Zero-phase 60/120 Hz notch + 1-45 Hz bandpass.
   - Adaptive Robust Channel Scaling & Huber Spike Clipping (survives bad dry contact).
   - Adaptive Wave-20 Gram-Lockstep Common-Mode Repulsion (removes correlated ocular/EMG
     bursts ONLY when common-mode correlation dominates; leaves clean signals intact).
2. Forensic bug fixes vs legacy `wayfaring/` EEG code:
   - Carrier-safe Log-Euclidean SPD band covariances + debiased imaginary/phase coherence
     + demod/global-ref phasors (fixing `mean_analytic` multi-cycle carrier cancellation).
   - True cross-frequency Phase-Amplitude Coupling (PAC) + 2:1 harmonic locking
     (replacing invalid 1:1 theta-vs-beta PLV).
   - Fixed `EXP-EEG-02` Tangent PR (`wrap(diff(phi)) / dt`, fixing the 256x wrap bug).
   - Symmetric Mahalanobis pullback `W = (G_bg + eps I)^{-1/2}` inside Goldilocks kappa
     (replacing degenerate concentric linear OLS `s_off` and curing O(1/kappa) collapse).
3. Zero-NN Coherence Capital EEG Manifold (`solve_coherence_capital_lohe` + zero-drift
   frozen-bath insertion) + Wave 21 Thm 4 all-oscillator runner-up contrast `C_12`
   abstention + Sherman-Morrison MDL predictive novelty.
4. Orthogonal `tensorBind` phase-bound sentence trajectories (Module 31 / Wave 21 Thm 1)
   and Non-Abelian O(D) vs Frobenius-matched Commuting Abelian SO(2) trajectory operators.
5. Offline pure-physics `CC_dirJW_p0.5` 50,257-word English oscillator atlas loader +
   Wave 21 Thm 2a syntax-confidence-gated convex mixing (`alpha(delta) < delta/(delta+1)`).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, signal

# Wire `platonic-manifolds` root so we can reuse audited `zero_nn` directly.
_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parent.parent
if str(_PM_ROOT) not in sys.path:
    sys.path.insert(0, str(_PM_ROOT))

from zero_nn.coherence_capital import (  # noqa: E402
    insert_online_coherence_capital,
    solve_coherence_capital_lohe,
)
from zero_nn.procrustes import (  # noqa: E402
    fit_rigid_procrustes,
    linear_cka,
    pairwise_rsa_spearman,
)
from zero_nn.wave14_continuous_fiber import (  # noqa: E402
    fit_symmetric_mahalanobis_whitener,
)

EPS = 1e-12


def resolve_wayfaring_cl_root() -> Path:
    """
    Portable resolver for the sibling `wayfaring/06_intelligence/coherence_lattice` data root.
    Respects `WAYFARING_CL_ROOT` env var first; falls back to sibling checkout relative to repo.
    """
    env_root = os.environ.get("WAYFARING_CL_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / "wayfaring" / "06_intelligence" / "coherence_lattice"


WF_CL_ROOT: Path = resolve_wayfaring_cl_root()
WF_DATA: Path = Path(os.environ.get("WAYFARING_EEG_DATA_DIR", str(WF_CL_ROOT / "data")))
WF_PAIRED: Path = Path(
    os.environ.get(
        "WAYFARING_PAIRED_EEG_PATH",
        str(WF_CL_ROOT / "experiments" / "eeg_transference" / "data" / "paired_eeg_lang.npz"),
    )
)

# Physiological bands tuned for 4-ch Muse / headphone EEG (fs = 256 Hz)
PHYS_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("delta", 1.5, 4.0),
    ("theta", 4.0, 8.0),
    ("lo_alpha", 8.0, 10.5),
    ("hi_alpha", 10.5, 13.0),
    ("lo_beta", 13.0, 20.0),
    ("hi_beta", 20.0, 30.0),
    ("lo_gamma", 30.0, 42.0),
)

CLASSIC_3_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
)


# ---------------------------------------------------------------------------
# 1. Pure-Physics Consumer EEG Denoising (Headphone / Dry-Electrode Ready)
# ---------------------------------------------------------------------------
def _sos_bandpass(fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    lo_n = max(lo / nyq, 1e-4)
    hi_n = min(hi / nyq, 0.999)
    return signal.butter(order, [lo_n, hi_n], btype="bandpass", output="sos")


def _safe_sosfiltfilt(sos: np.ndarray, x: np.ndarray, axis: int = 0) -> np.ndarray:
    padlen = min(3 * (2 * sos.shape[0] + 1), x.shape[axis] - 1)
    if padlen < 1:
        return x.copy()
    return signal.sosfiltfilt(sos, x, axis=axis, padlen=padlen)


def notch_and_detrend(
    x: np.ndarray,
    fs: float = 256.0,
    line_freqs: Sequence[float] = (60.0, 120.0),
    hp_hz: float = 1.0,
    lp_hz: float = 45.0,
) -> np.ndarray:
    """Zero-phase linear detrend, line-noise notch, and physiological bandpass."""
    y = np.asarray(x, dtype=np.float64)
    y = signal.detrend(y, axis=0, type="linear")
    T = y.shape[0]
    if T < 16:
        return y
    nyq = 0.5 * fs
    for f0 in line_freqs:
        if 0.0 < f0 < nyq - 1.0:
            b, a = signal.iirnotch(f0 / nyq, Q=30.0)
            padlen = min(3 * max(len(a), len(b)), T - 1)
            if padlen >= 1:
                y = signal.filtfilt(b, a, y, axis=0, padlen=padlen)
    if hp_hz > 0.0 and lp_hz < nyq:
        sos = _sos_bandpass(fs, hp_hz, lp_hz, order=4)
        y = _safe_sosfiltfilt(sos, y, axis=0)
    return y


def huber_spike_clip(x: np.ndarray, k_mad: float = 5.0) -> Tuple[np.ndarray, float]:
    """
    Smooth channel-wise Huber clipping around median using MAD scale.
    Preserves phase continuity (unlike hard zeroing) while taming dry-electrode pops.
    Returns (clipped_signal, spike_fraction).
    """
    y = np.asarray(x, dtype=np.float64)
    med = np.median(y, axis=0, keepdims=True)
    mad = np.median(np.abs(y - med), axis=0, keepdims=True) * 1.4826 + 1e-6
    z = (y - med) / mad
    abs_z = np.abs(z)
    spike_frac = float(np.mean(abs_z > k_mad))
    # Smooth tanh saturation beyond k_mad preserves derivative continuity
    excess = np.maximum(abs_z - k_mad, 0.0)
    z_clean = np.sign(z) * (np.minimum(abs_z, k_mad) + 1.5 * np.tanh(excess / 1.5))
    return med + z_clean * mad, spike_frac


def adaptive_gram_lockstep_denoise(
    x: np.ndarray,
    fs: float = 256.0,
    car_corr_thresh: float = 0.55,
    ch_bad_ratio: float = 2.5,
    mode: str = "adaptive_lockstep",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Pure-physics consumer EEG denoiser combining:
    1) Zero-phase notch + 1-45 Hz bandpass.
    2) Smooth MAD-Huber transient spike taming.
    3) Bad-contact impedance equalization (downweighting blown-out channels like 63 uV TP9).
    4) Wave-20 Gram-Lockstep Common-Mode Repulsion:
       Computes off-diagonal zero-lag correlation matrix R_0 on the trial.
       Only projects out the rank-1 common-mode artifact vector when channels move in
       unphysiological lockstep (mean off-diag corr > car_corr_thresh) OR when channel
       imbalance exceeds ch_bad_ratio. On clean low-correlation trials, leaves spatial
       dipole untouched!

    Modes:
      - "none": raw signal (zero cleaning)
      - "bandpass_only": notch + 1-45 Hz bandpass only
      - "robust_car": bandpass + Huber + unconditional median CAR
      - "adaptive_lockstep": bandpass + Huber + adaptive Gram-lockstep common-mode
        projection + inverse-MAD bad-contact stabilization
    """
    raw = np.asarray(x, dtype=np.float64)
    T, S = raw.shape
    raw_rms = float(np.sqrt(np.mean(raw ** 2)))
    if mode == "none":
        return raw.copy(), {"raw_rms": raw_rms, "spike_frac": 0.0, "lockstep": 0.0, "car_weight": 0.0}

    y = notch_and_detrend(raw, fs=fs)
    if mode == "bandpass_only":
        return y, {"raw_rms": raw_rms, "spike_frac": 0.0, "lockstep": 0.0, "car_weight": 0.0}

    y, spike_frac = huber_spike_clip(y, k_mad=4.5)

    # Channel noise diagnostics via robust MAD scale
    ch_scale = np.median(np.abs(y - np.median(y, axis=0, keepdims=True)), axis=0) * 1.4826 + 1e-6
    med_scale = float(np.median(ch_scale))
    imbalance = float(np.max(ch_scale) / max(med_scale, 1e-6))

    # Zero-lag Gram lockstep across channels (standardized)
    y_std = (y - np.mean(y, axis=0, keepdims=True)) / (np.std(y, axis=0, keepdims=True) + 1e-8)
    R0 = (y_std.T @ y_std) / max(T, 1)
    off_mask = ~np.eye(S, dtype=bool)
    mean_off_corr = float(np.mean(R0[off_mask])) if S > 1 else 0.0
    pos_lockstep = float(np.mean(np.maximum(R0[off_mask], 0.0))) if S > 1 else 0.0

    if mode == "robust_car":
        cm = np.median(y, axis=1, keepdims=True)
        y_out = y - cm
        car_w = 1.0
    elif mode == "adaptive_lockstep":
        # Continuous smooth gate: activates when either correlated lockstep (blink/EMG)
        # or severe dry-electrode imbalance is present; stays near 0 on clean trials.
        w_corr = float(np.clip((pos_lockstep - car_corr_thresh) / max(1.0 - car_corr_thresh, 0.1), 0.0, 1.0))
        w_imb = float(np.clip((imbalance - ch_bad_ratio) / 2.5, 0.0, 1.0))
        car_w = max(w_corr, 0.65 * w_imb)
        # Inverse-variance weighted common reference (so a blown-out 63 uV TP9 does not
        # contaminate the reference subtracted from clean AF7/AF8!)
        inv_var = 1.0 / (ch_scale ** 2)
        w_ref = inv_var / np.sum(inv_var)
        cm = (y @ w_ref)[:, None]
        y_out = y - car_w * cm
        # Gentle bad-contact gain compression if a single channel is >2.5x median scale
        if imbalance > ch_bad_ratio:
            cap = ch_bad_ratio * med_scale
            gain = np.minimum(1.0, cap / ch_scale)
            y_out = y_out * gain[None, :]
    else:
        raise ValueError(f"Unknown denoise mode: {mode}")

    return y_out, {
        "raw_rms": raw_rms,
        "clean_rms": float(np.sqrt(np.mean(y_out ** 2))),
        "spike_frac": spike_frac,
        "mean_off_corr": mean_off_corr,
        "lockstep": pos_lockstep,
        "imbalance": imbalance,
        "car_weight": car_w,
    }


# ---------------------------------------------------------------------------
# 2. Forensic Bug-Fix Benchmark: Legacy vs Fixed Tangent PR & Carrier Snapshots
# ---------------------------------------------------------------------------
def compute_tangent_pr_comparison(
    eeg_trial: np.ndarray,
    fs: float = 256.0,
    lo: float = 8.0,
    hi: float = 13.0,
) -> Dict[str, float]:
    """
    Directly compares:
      - `legacy_buggy_pr`: wayfaring/eeg02_tangent_pr_quality.py:72-73 (`diff/dt` THEN wrap!)
      - `fixed_tangent_pr`: wrap `diff(phi)` FIRST into [-pi, pi], THEN divide by `dt`!
      - `analytic_inst_freq_pr`: PR of instantaneous frequency covariance after smooth SavGol
    """
    y = notch_and_detrend(eeg_trial, fs=fs, hp_hz=lo, lp_hz=hi)
    z = signal.hilbert(y, axis=0)
    phases = np.angle(z)
    dt = 1.0 / fs

    def _pr_of_vel(v: np.ndarray) -> float:
        C = np.cov(v.T)
        if C.ndim == 0:
            return 1.0
        ev = np.maximum(np.linalg.eigvalsh(C), 0.0)
        s2 = float(np.sum(ev ** 2))
        return float((np.sum(ev) ** 2) / s2) if s2 > 1e-30 else 0.0

    # Buggy legacy order: divide by dt (x256) BEFORE wrapping mod 2*pi
    v_buggy = np.diff(phases, axis=0) / dt
    v_buggy = np.angle(np.exp(1j * v_buggy))

    # Fixed order: wrap phase increment FIRST, then divide by dt
    dphi = np.angle(np.exp(1j * np.diff(phases, axis=0)))
    v_fixed = dphi / dt

    # Also compute cross-channel *relative* phase velocity PR (removes common carrier freq!)
    v_rel = v_fixed - np.mean(v_fixed, axis=1, keepdims=True)
    # Remove 1 zero-eigenvalue trivial mode -> PR in [1, S-1]

    return {
        "legacy_buggy_pr": _pr_of_vel(v_buggy),
        "fixed_tangent_pr": _pr_of_vel(v_fixed),
        "fixed_rel_tangent_pr": _pr_of_vel(v_rel),
    }


def legacy_mean_analytic_vs_safe_snapshot(
    eeg_block: np.ndarray,
    fs: float = 256.0,
    bands: Sequence[Tuple[str, float, float]] = CLASSIC_3_BANDS,
) -> Dict[str, np.ndarray]:
    """Extracts legacy `mean_analytic` vs carrier-safe `demod` and `global_ref` snapshots."""
    T, S = eeg_block.shape
    B = len(bands)
    out = {
        "mean_analytic": np.zeros((S, B), dtype=np.complex128),
        "demod": np.zeros((S, B), dtype=np.complex128),
        "global_ref": np.zeros((S, B), dtype=np.complex128),
    }
    t = (np.arange(T, dtype=np.float64) / fs)[:, None]
    for b, (_, lo, hi) in enumerate(bands):
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, eeg_block, axis=0)
        zb = signal.hilbert(xb, axis=0)
        # 1) Legacy mean_analytic (carrier cancellation!)
        out["mean_analytic"][:, b] = np.mean(zb, axis=0)
        # 2) Carrier demodulated baseband envelope
        f0 = 0.5 * (lo + hi)
        zb_bb = zb * np.exp(-1j * 2.0 * np.pi * f0 * t)
        out["demod"][:, b] = np.mean(zb_bb, axis=0)
        # 3) Global-reference phase-aligned amplitude
        mag = np.abs(zb) + EPS
        u = zb / mag
        g = np.mean(u, axis=1, keepdims=True)
        g = g / (np.abs(g) + EPS)
        rel = np.mean(u * np.conj(g), axis=0)
        out["global_ref"][:, b] = rel * np.mean(mag, axis=0)
    return out


# ---------------------------------------------------------------------------
# 3. Carrier-Safe Riemannian SPD + Debiased PLV + True PAC Feature Physics
# ---------------------------------------------------------------------------
def _logm_spd_upper(C: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """
    Exact Log-Euclidean tangent mapping for an SxS SPD matrix C:
      logm(C + reg * tr(C)/S * I) -> scaled upper-triangular vector (off-diag * sqrt(2))
    so Euclidean distance in tangent space equals Riemannian Log-Euclidean distance!
    """
    S = C.shape[0]
    C_sym = 0.5 * (C + C.T)
    tr = float(np.trace(C_sym))
    C_reg = C_sym + (reg * max(tr / S, 1e-8) + 1e-10) * np.eye(S)
    ev, V = np.linalg.eigh(C_reg)
    ev = np.maximum(ev, 1e-12)
    L = (V * np.log(ev)[None, :]) @ V.T
    L = 0.5 * (L + L.T)
    vec = []
    sqrt2 = np.sqrt(2.0)
    for i in range(S):
        vec.append(L[i, i])
        for j in range(i + 1, S):
            vec.append(sqrt2 * L[i, j])
    return np.asarray(vec, dtype=np.float64)


def extract_physics_eeg_features(
    eeg_window: np.ndarray,
    fs: float = 256.0,
    bands: Sequence[Tuple[str, float, float]] = PHYS_BANDS,
    return_suborgans: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Carrier-safe, zero-NN, rotation-safe oscillatory feature extraction for any S-channel
    EEG window (T, S):
      1. Per-band Log-Euclidean SPD covariance tangent vector (S*(S+1)/2 per band):
         captures exact log-bandpower AND inter-channel zero-lag coherence simultaneously,
         invariant to carrier phase!
      2. Per-band within-band PLV & imaginary-part-of-coherency (iCoh) upper triangles
         (S*(S-1)/2 each per band): iCoh is strictly zero for instantaneous volume-conduction
         artifacts (blinks/EMG), isolating true lagged cortical phase coupling!
      3. Per-band frontal/hemispheric spatial phase-gradient & carrier-safe global_ref
         amplitude-weighted synchrony (PAS_band = |mean_t mean_s u_{t,s}|).
      4. True cross-frequency Phase-Amplitude Coupling (PAC: Modulation Vector Length)
         between low-freq phase (delta, theta, lo_alpha) and high-freq amplitude
         (lo_alpha, hi_alpha, lo_beta, hi_beta, lo_gamma) + 2:1 harmonic locking (theta:alpha,
         alpha:beta) — replacing legacy invalid 1:1 cross-band PLV!
      5. Fixed Tangent PR (wrap BEFORE /dt) & relative-velocity PR per band.
    """
    x = np.asarray(eeg_window, dtype=np.float64)
    T, S = x.shape
    iu = np.triu_indices(S, k=1)
    dt = 1.0 / fs

    band_analytic: Dict[str, np.ndarray] = {}
    band_amp: Dict[str, np.ndarray] = {}
    band_phase: Dict[str, np.ndarray] = {}
    suborgans: Dict[str, np.ndarray] = {}

    all_blocks: List[np.ndarray] = []

    for name, lo, hi in bands:
        if hi >= 0.49 * fs or T < 24:
            continue
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, x, axis=0)
        zb = signal.hilbert(xb, axis=0)
        amp = np.abs(zb) + EPS
        phi = np.angle(zb)
        u = zb / amp

        band_analytic[name] = zb
        band_amp[name] = amp
        band_phase[name] = phi

        # (a) Log-Euclidean SPD covariance (real bandpassed covariance)
        xb_c = xb - np.mean(xb, axis=0, keepdims=True)
        C_real = (xb_c.T @ xb_c) / max(T - 1, 1)
        log_spd = _logm_spd_upper(C_real, reg=1e-3)

        # (b) Complex cross-spectral coherence -> PLV & Imaginary Coherence (iCoh)
        C_u = (u.T @ np.conj(u)) / max(T, 1)
        plv_vec = np.abs(C_u[iu])
        # Imaginary part of unit-phasor coherence (iPLV) — strictly immune to 0-lag volume conduction!
        iplv_vec = np.abs(np.imag(C_u[iu]))
        # Signed lag direction (mean sin(phi_i - phi_j)) — directional wave propagation!
        lag_sin = np.imag(C_u[iu])

        # (c) Band Kuramoto order & channel log-power asymmetry
        kur_r = float(np.mean(np.abs(np.mean(u, axis=1))))
        log_pow = np.log(np.mean(amp ** 2, axis=0) + 1e-10)
        rel_pow = log_pow - np.mean(log_pow)

        # (d) Fixed Tangent PR (wrap BEFORE /dt!)
        dphi = np.angle(np.exp(1j * np.diff(phi, axis=0))) / dt
        Cv = np.cov(dphi.T)
        ev = np.maximum(np.linalg.eigvalsh(Cv), 0.0) if Cv.ndim == 2 else np.array([1.0])
        tpr = float((np.sum(ev) ** 2) / max(float(np.sum(ev ** 2)), 1e-30))
        mean_inst_f = np.median(dphi, axis=0) / (2.0 * np.pi)

        b_feat = np.concatenate([
            log_spd,
            plv_vec,
            iplv_vec,
            lag_sin,
            rel_pow,
            np.array([kur_r, tpr], dtype=np.float64),
            mean_inst_f,
        ])
        suborgans[f"band_{name}"] = b_feat
        all_blocks.append(b_feat)

    # True Cross-Frequency PAC + 2:1 Harmonic Locking (no invalid 1:1 cross-band PLV!)
    pac_vals: List[float] = []
    pac_pairs = [
        ("theta", "lo_alpha"),
        ("theta", "hi_alpha"),
        ("theta", "lo_beta"),
        ("theta", "hi_beta"),
        ("lo_alpha", "lo_beta"),
        ("lo_alpha", "hi_beta"),
        ("hi_alpha", "hi_beta"),
        ("theta", "lo_gamma"),
        ("lo_alpha", "lo_gamma"),
    ]
    for low_b, high_b in pac_pairs:
        if low_b in band_phase and high_b in band_amp:
            ph_lo = band_phase[low_b]
            am_hi = band_amp[high_b]
            # Normalize amplitude envelope per channel so PAC is scale-invariant
            am_n = am_hi / (np.mean(am_hi, axis=0, keepdims=True) + EPS)
            # Per-channel modulation vector length |mean_t am_n * exp(i * ph_lo)|
            mvl = np.abs(np.mean(am_n * np.exp(1j * ph_lo), axis=0))
            pac_vals.extend(mvl.tolist())
    # True 2:1 harmonic phase locking: |mean_t exp(i * (2*phi_low - phi_high))|
    harm_pairs = [("theta", "lo_alpha"), ("theta", "hi_alpha"), ("lo_alpha", "lo_beta"), ("hi_alpha", "hi_beta")]
    for low_b, high_b in harm_pairs:
        if low_b in band_phase and high_b in band_phase:
            plv_2to1 = np.abs(np.mean(np.exp(1j * (2.0 * band_phase[low_b] - band_phase[high_b])), axis=0))
            pac_vals.extend(plv_2to1.tolist())

    pac_vec = np.asarray(pac_vals, dtype=np.float64) if pac_vals else np.zeros(1, dtype=np.float64)
    suborgans["pac_harmonic"] = pac_vec
    all_blocks.append(pac_vec)

    # Broadband spatial SPD + hemispheric/frontal asymmetry (captures AF7-AF8 & TP9-TP10 directly)
    x_c = x - np.mean(x, axis=0, keepdims=True)
    C_broad = (x_c.T @ x_c) / max(T - 1, 1)
    broad_spd = _logm_spd_upper(C_broad, reg=1e-3)
    suborgans["broad_spd"] = broad_spd
    all_blocks.append(broad_spd)

    feat = np.concatenate(all_blocks)
    if return_suborgans:
        return feat, suborgans
    return feat


def extract_trial_trajectory_features(
    eeg_trial: np.ndarray,
    fs: float = 256.0,
    n_slots: int = 4,
    win_sec: float = 1.0,
    bands: Sequence[Tuple[str, float, float]] = PHYS_BANDS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Splits a multi-second EEG trial (T, S) into `n_slots` overlapping temporal phases
    (preserving temporal order for `tensorBind` orthogonal role binding!) AND also
    computes the full-trial physics vector.

    Returns:
      - full_feat: (F,)
      - slot_feats: (n_slots, F)
    """
    T, _ = eeg_trial.shape
    full_feat = extract_physics_eeg_features(eeg_trial, fs=fs, bands=bands)
    win_n = min(int(round(win_sec * fs)), T)
    if T <= win_n or n_slots <= 1:
        return full_feat, np.repeat(full_feat[None, :], n_slots, axis=0)
    starts = np.linspace(0, T - win_n, n_slots).round().astype(int)
    slots = [extract_physics_eeg_features(eeg_trial[s : s + win_n], fs=fs, bands=bands) for s in starts]
    return full_feat, np.stack(slots, axis=0)


# ---------------------------------------------------------------------------
# 4. Goldilocks Symmetric Mahalanobis + Zero-NN Coherence Capital EEG Manifold
# ---------------------------------------------------------------------------
class GoldilocksWhitener:
    """
    Wave 14-A / Wave 16-B Goldilocks Symmetric Mahalanobis Pullback:
      W = (G_bg + eps I)^{-1/2} capped to moderate condition number `max_kappa`,
    fit STRICTLY on training/REST data only!
    """

    def __init__(self, max_kappa: float = 6.0, ridge_frac: float = 0.05) -> None:
        self.max_kappa = float(max_kappa)
        self.ridge_frac = float(ridge_frac)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "GoldilocksWhitener":
        X = np.asarray(X_train, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0) + 1e-6
        Xn = (X - self.mean_) / self.std_
        N, D = Xn.shape
        G = (Xn.T @ Xn) / max(N, 1)
        G = 0.5 * (G + G.T)
        ev, V = np.linalg.eigh(G)
        ev_max = max(float(np.max(ev)), 1e-8)
        # Goldilocks floor ensures condition number <= max_kappa^2 on G (<= max_kappa on W)
        floor = max(self.ridge_frac * ev_max, ev_max / (self.max_kappa ** 2))
        ev_clamped = np.maximum(ev, floor)
        self.W_ = (V * (1.0 / np.sqrt(ev_clamped))[None, :]) @ V.T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.W_ is not None
        Xn = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        Xw = Xn @ self.W_
        norms = np.linalg.norm(Xw, axis=1, keepdims=True) + EPS
        return Xw / norms


class ZeroNNCoherenceCapitalEEGManifold:
    """
    100% Pure-Physics Zero-NN EEG Manifold:
      1. Goldilocks Symmetric Mahalanobis pullback (strictly train-only).
      2. Unsupervised RBF similarity coupling kernel K_ij (zero labels, zero neural net).
      3. Self-tuning Scale-Invariant Coherence Capital C_p(Z) = I_phi(Z) * PR(Z)^p
         (`solve_coherence_capital_lohe`, zero gamma hyperparameter!).
      4. Zero-drift frozen-bath online insertion (`insert_online_coherence_capital`,
         0.0 anchor drift, zero eigh sign flips!).
      5. Causal Sherman-Morrison precision matrix P_train for exact MDL novelty
         I(z) = log(1 + z^T P_train z).
    """

    def __init__(
        self,
        dim: int = 16,
        p: float = 0.5,
        max_kappa: float = 6.0,
        n_steps: int = 120,
        sm_eps: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.dim = int(dim)
        self.p = float(p)
        self.max_kappa = float(max_kappa)
        self.n_steps = int(n_steps)
        self.sm_eps = float(sm_eps)
        self.seed = int(seed)
        self.whitener = GoldilocksWhitener(max_kappa=max_kappa)
        self.X_ref_: Optional[np.ndarray] = None
        self.sigma2_: float = 1.0
        self.Z_ref_: Optional[np.ndarray] = None
        self.bath_ = None
        self.gamma_auto_: float = 1.0
        self.P_sm_: Optional[np.ndarray] = None
        self.fit_info_: Dict[str, float] = {}

    def _rbf_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # Both A, B are unit-norm -> ||a-b||^2 = 2 - 2 a.b
        d2 = np.maximum(2.0 - 2.0 * (A @ B.T), 0.0)
        return np.exp(-d2 / (2.0 * max(self.sigma2_, 1e-6)))

    def fit(self, X_train: np.ndarray) -> "ZeroNNCoherenceCapitalEEGManifold":
        Xw = self.whitener.fit(X_train).transform(X_train)
        self.X_ref_ = Xw
        N = Xw.shape[0]
        d2 = np.maximum(2.0 - 2.0 * (Xw @ Xw.T), 0.0)
        tri = d2[np.triu_indices(N, k=1)]
        self.sigma2_ = float(np.median(tri)) if len(tri) > 0 and np.median(tri) > 1e-6 else 1.0
        K = np.exp(-d2 / (2.0 * self.sigma2_))
        np.fill_diagonal(K, 0.0)
        # Symmetric degree normalization (Diffusion Laplacian form)
        deg = np.sum(K, axis=1) + EPS
        d_inv_sqrt = 1.0 / np.sqrt(deg)
        K_norm = (K * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
        # Shift slightly positive-definite for clean coherence capital ascent
        K_norm = 0.5 * (K_norm + K_norm.T) + 0.10 * np.eye(N)

        eff_dim = min(self.dim, max(2, N - 1))
        Z_ref, bath = solve_coherence_capital_lohe(
            K_norm,
            dim=eff_dim,
            p=self.p,
            steps=self.n_steps,
            seed=self.seed,
        )
        self.Z_ref_ = Z_ref
        self.bath_ = bath
        self.gamma_auto_ = float(bath.gamma_self)
        # Build Sherman-Morrison precision matrix over the frozen manifold anchors
        S_mat = self.sm_eps * np.eye(eff_dim) + (Z_ref.T @ Z_ref)
        self.P_sm_ = np.linalg.inv(S_mat)
        self.fit_info_ = {
            "dim": eff_dim,
            "gamma_auto": self.gamma_auto_,
            "pr_final": float(bath.pr),
            "C_p_final": float(bath.capital_value),
            "monotone_legal": bool(bath.monotone_legal),
        }
        return self

    def transform(self, X: np.ndarray, n_steps: int = 80) -> Tuple[np.ndarray, np.ndarray]:
        """
        Zero-drift frozen-bath insertion of unseen EEG trials onto the learned sphere.
        Returns (Z_new, mdl_novelty) where mdl_novelty[i] = log(1 + z_i^T P_sm z_i).
        """
        assert self.X_ref_ is not None and self.Z_ref_ is not None and self.P_sm_ is not None and self.bath_ is not None
        Xw = self.whitener.transform(X)
        K_new = self._rbf_kernel(Xw, self.X_ref_)
        # Row-normalize cross-coupling to match degree scaling of training kernel
        row_sum = np.sum(K_new, axis=1, keepdims=True) + EPS
        K_new_norm = K_new / row_sum

        Z_new = insert_online_coherence_capital(
            K_new_norm,
            self.bath_,
            query_steps=n_steps,
        )
        # Exact Matrix Determinant Lemma predictive novelty (Sherman-Morrison)
        q = np.einsum("ni,ij,nj->n", Z_new, self.P_sm_, Z_new)
        mdl_novelty = np.log1p(np.maximum(q, 0.0))
        return Z_new, mdl_novelty


# ---------------------------------------------------------------------------
# 5. Wave 21 Thm 4 Runner-Up Contrast Abstention & Module 31 Tensor Binding
# ---------------------------------------------------------------------------
def runner_up_contrast_scores(
    Z_query: np.ndarray,
    prototypes: np.ndarray,
    beta: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Boltzmann competition amplitudes a_k = softmax(beta * <z, proto_k>)
    and Wave 21 Thm 4 all-oscillator runner-up contrast:
      C_12 = (a_(1) - a_(2)) / a_(1) in [0, 1]
    Returns (pred_idx, C_12, probs).
    """
    sims = Z_query @ prototypes.T  # (N, C)
    logits = beta * sims
    logits = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=1, keepdims=True) + EPS

    order = np.argsort(probs, axis=1)
    pred = order[:, -1]
    a1 = probs[np.arange(len(probs)), order[:, -1]]
    a2 = probs[np.arange(len(probs)), order[:, -2]] if probs.shape[1] >= 2 else np.zeros_like(a1)
    c12 = (a1 - a2) / np.maximum(a1, EPS)
    return pred, c12, probs


def orthogonal_role_keys(n_slots: int, dim: int, seed: int = 12345) -> np.ndarray:
    """Generates exact orthonormal role keys K in R^{n_slots x dim} (Module 31)."""
    assert n_slots <= dim, f"Need n_slots ({n_slots}) <= dim ({dim}) for exact orthogonality"
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, n_slots))
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q.T  # (n_slots, dim), Q.T @ Q = I


def tensor_bind_trajectory(slot_vecs: np.ndarray, role_keys: np.ndarray) -> np.ndarray:
    """
    Module 31 / Wave 21 Thm 1 orthogonal role tensor binding:
      T = sum_{p=0}^{P-1} z_p k_p^T   (flattened & unit-normalized)
    Strictly separates temporal-order swaps (SRO vs ORS) where flat bag pooling = 0!
    """
    # slot_vecs: (P, D_val), role_keys: (P, D_key)
    T_mat = slot_vecs.T @ role_keys  # (D_val, D_key)
    flat = T_mat.reshape(-1)
    return flat / (np.linalg.norm(flat) + EPS)


def fit_nonabelian_vs_abelian_trajectory_ops(
    Z_seq_list: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Given a sequence of unit vectors z_0, ..., z_{L-1} on S^{D-1}, fits:
      - Non-Abelian orthogonal Procrustes transition operator R_na in O(D)
      - Frobenius-matched Commuting Abelian SO(2)^{floor(D/2)} comparator R_ab
        built in the real Schur eigenbasis of R_na (`d438` M3 fair comparator rule!)
    Returns (R_na, R_ab, non_comm_or_fit_gain).
    """
    X_prev = np.vstack([Z[:-1] for Z in Z_seq_list if len(Z) >= 2])
    X_next = np.vstack([Z[1:] for Z in Z_seq_list if len(Z) >= 2])
    M = X_prev.T @ X_next
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R_na = U @ Vt
    # Real Schur form gives block-diagonal orthogonal commuting basis
    T_schur, Q_schur = linalg.schur(R_na, output="real")
    D = R_na.shape[0]
    # Project onto 2x2 commuting rotation blocks in Q_schur basis
    B_ab = np.eye(D)
    i = 0
    while i < D - 1:
        blk = T_schur[i : i + 2, i : i + 2]
        if abs(blk[1, 0]) > 1e-6:
            ang = np.arctan2(blk[1, 0] - blk[0, 1], blk[0, 0] + blk[1, 1])
            c, s = np.cos(ang), np.sin(ang)
            B_ab[i : i + 2, i : i + 2] = np.array([[c, -s], [s, c]])
            i += 2
        else:
            B_ab[i, i] = 1.0 if blk[0, 0] >= 0 else -1.0
            i += 1
    R_ab = Q_schur @ B_ab @ Q_schur.T
    na_fit = float(np.mean(np.sum((X_prev @ R_na) * X_next, axis=1)))
    return R_na, R_ab, na_fit


# ---------------------------------------------------------------------------
# 6. Pure-Physics 50,257-Word `CC_dirJW_p0.5` Oscillator Atlas Loader
# ---------------------------------------------------------------------------
class PurePhysics50KAtlas:
    """
    Loads the frozen pure-physics 50,257-word Coherence Capital English atlas
    (`cc_dirjw_p05_80st_s911.npz`, zero neural weights!) and maps English words
    to unit-sphere oscillator coordinates via offline GPT-2 `tokenizer.json`.
    """

    def __init__(self) -> None:
        atlas_path = (
            _PM_ROOT
            / "experiments"
            / "exp_next_15_multimodel_harvesting"
            / "cache"
            / "cc_dirjw_p05_80st_s911.npz"
        )
        if not atlas_path.exists():
            raise FileNotFoundError(f"50K Coherence Capital atlas not found: {atlas_path}")
        d = np.load(atlas_path, allow_pickle=True)
        self.Z_concat = np.asarray(d["Z_concat"], dtype=np.float64)  # (50257, 256)
        self.U_out = np.asarray(d["U_out"], dtype=np.float64)        # (50257, 128)
        self.W_in = np.asarray(d["W_in"], dtype=np.float64)          # (50257, 128)

        tok_files = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--gpt2/snapshots/*/tokenizer.json"))
        if not tok_files:
            raise FileNotFoundError("Offline GPT-2 tokenizer.json not found in ~/.cache/huggingface/hub")
        tj = json.load(open(tok_files[0], "r", encoding="utf-8"))
        self.vocab: Dict[str, int] = tj["model"]["vocab"]
        self.id2tok: Dict[int, str] = {int(v): k for k, v in self.vocab.items()}

    def word_to_token_id(self, word: str) -> Optional[int]:
        w = word.strip()
        if not w:
            return None
        g = "\u0120"  # GPT-2 leading space marker 'Ġ'
        for cand in (g + w.lower(), g + w.capitalize(), g + w, w.lower(), w.capitalize(), w):
            if cand in self.vocab:
                return int(self.vocab[cand])
        return None

    def embed_word(self, word: str) -> Optional[np.ndarray]:
        tid = self.word_to_token_id(word)
        if tid is None:
            return None
        v = self.Z_concat[tid]
        n = float(np.linalg.norm(v))
        return v / n if n > EPS else None

    def embed_sentence_tokens(self, sentence: str) -> Tuple[List[str], np.ndarray]:
        """Returns (matched_words, (L, 256) unit-sphere sequence) strictly in CC_dirJW_p0.5."""
        import re
        words = re.findall(r"[A-Za-z]+", sentence)
        kept_w: List[str] = []
        vecs: List[np.ndarray] = []
        for w in words:
            v = self.embed_word(w)
            if v is not None:
                kept_w.append(w.lower())
                vecs.append(v)
        if not vecs:
            return [], np.zeros((0, self.Z_concat.shape[1]), dtype=np.float64)
        return kept_w, np.stack(vecs, axis=0)


# ---------------------------------------------------------------------------
# 7. Wave 21 Thm 2a Syntax-Confidence-Gated Convex Mixing (Grammar-Safe Trimtab)
# ---------------------------------------------------------------------------
def syntax_confidence_gated_mix(
    p_syn: np.ndarray,
    p_eeg_mind: np.ndarray,
    delta_closed_thresh: float = 0.18,
    alpha_closed_max: float = 0.025,
    alpha_open_max: float = 0.65,
) -> Tuple[np.ndarray, float, float]:
    """
    Exact Lean 4 Wave 21 Thm 2a / Stage S8 (`d439_voice.py`) syntax-confidence-gated
    convex arbitration:
      delta = p_syn(w_(1)) - p_syn(w_(2))
      if delta >= delta_closed_thresh:
          alpha = min(alpha_closed_max, 0.5 * delta / (delta + 1.0))  # PROVABLY 0 grammar flips!
      else:
          alpha = alpha_open_max * (1.0 - delta / delta_closed_thresh) + alpha_closed_max
      p_mix = (1 - alpha) * p_syn + alpha * p_eeg_mind
    Returns (p_mix, delta, alpha).
    """
    ps = np.asarray(p_syn, dtype=np.float64)
    pm = np.asarray(p_eeg_mind, dtype=np.float64)
    top2 = np.partition(ps, -2)[-2:]
    delta = float(max(top2[1] - top2[0], 0.0))
    if delta >= delta_closed_thresh:
        safe_cap = 0.5 * delta / (delta + 1.0)
        alpha = min(alpha_closed_max, safe_cap)
    else:
        frac = 1.0 - delta / max(delta_closed_thresh, 1e-8)
        alpha = alpha_closed_max + (alpha_open_max - alpha_closed_max) * frac
    alpha = float(np.clip(alpha, 0.0, 1.0))
    p_mix = (1.0 - alpha) * ps + alpha * pm
    p_mix /= np.sum(p_mix) + EPS
    return p_mix, delta, alpha

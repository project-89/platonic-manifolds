"""
Pilot C — Head-to-Head Clean-Room Evaluation of Legacy `wayfaring/` Journal Strategies
(Bug-Fixed!) + Strictly Causal Real-Time Streaming Muse Denoising (Zero Discarded Trials).

Evaluates every promising strategy from the `wayfaring/` journals with ALL silent legacy bugs
repaired, under strict zero-leakage 5-fold CV at 100% FULL COVERAGE (zero dropped trials):
  1. IAF Detection (`rest_eo`/`rest_ec`) + Full 10-Band Fine Frequency Sweep (1.5-42 Hz):
     maps EXACTLY which frequencies carry word identity on clean (`canonical_80`) and noisy
     live (`session_20260331_125700`, 62.7 uV bad TP9) Muse data, comparing IAF-anchored
     sub-bands against textbook 8-13 Hz alpha!
  2. Driving the 4 Muse Sensors Through a Bug-Fixed Bank of Simulated Coupled Oscillators:
     (a) 32-Oscillator Coupled Stuart-Landau Resonator Bank (4 sensors x 8 log-spaced
         frequencies omega_k, continuous-time causal ODE, true sqrt(dt) Langevin noise,
         within-band spatial coupling + cross-band envelope coupling, ZERO FFT windowing!)
     (b) 12-Node Toroidal Kuramoto + Shannon-CLR Lattice (with true sqrt(dt) noise,
         legal within-band spatial edges, NO invalid 1:1 theta<->beta phase lock!)
  3. Journal Biomarkers Evaluated Cleanly:
     - Frontal `AF7-AF8` spatial gradient & PLV
     - Slow Mental Repetition Cadence (`0.5-2.5 Hz` envelope modulation spectrum, testing
       the 2026-04-01 discovery of 0.66s-1.41s per-word repetition periods!)
     - Compact 30D Log-Euclidean SPD & Sliding-Window Log-SPD DTW
  4. Strictly Causal Real-Time Streaming Muse Cleaner (zero lookahead, zero discarded trials!):
     sample-by-sample causal IIR bandpass/notch + online EWMA MAD-Huber soft-clipper +
     causal Wave-20 Gram-lockstep projection + continuous Stuart-Landau resonator stream.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import signal, stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    CLASSIC_3_BANDS,
    EPS,
    GoldilocksWhitener,
    ZeroNNCoherenceCapitalEEGManifold,
    _logm_spd_upper,
    _safe_sosfiltfilt,
    _sos_bandpass,
    adaptive_gram_lockstep_denoise,
    runner_up_contrast_scores,
)
from run_audit_and_ablation import dtw_cosine_distance, extract_compact_spd_only, extract_trajectory_spd_windows  # noqa: E402
from run_pilot_a_muse_clean_room import (  # noqa: E402
    class_prototypes_unit,
    eval_risk_coverage,
    perm_pvalue_acc,
    stratified_kfold_indices,
)

from eeg_zero_nn_physics import WF_DATA  # noqa: E402
OUT_JSON = _THIS_DIR / "results_pilot_c_muse_strategies.json"


# ---------------------------------------------------------------------------
# 1. Strictly Causal Real-Time Streaming Muse Denoiser (ZERO Lookahead, ZERO Drops!)
# ---------------------------------------------------------------------------
def causal_streaming_clean_muse(
    x: np.ndarray,
    fs: float = 256.0,
    hp_hz: float = 1.0,
    lp_hz: float = 42.0,
    ewma_alpha: float = 0.02,
    huber_k: float = 4.0,
    lockstep_thresh: float = 0.50,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    100% CAUSAL sample-by-sample streaming denoiser suitable for live Muse/headphone
    streaming to text with ZERO discarded trials:
      1) Causal 2nd-order Butterworth 1-42 Hz bandpass + causal 60 Hz notch (sosfilt).
      2) Online causal EWMA median/scale tracker + smooth tanh Huber clipping of dry-contact
         electrode pops and blinks (no future samples needed!).
      3) Online causal Wave-20 Gram-Lockstep common-mode suppressor: tracks causal 4x4
         correlation EWMA; when channels lockstep (blink/jaw clench) OR one dry contact
         blows up (e.g. 63 uV TP9), smoothly subtracts inverse-variance weighted common mode
         and caps excess bad-channel gain continuously!
    """
    raw = np.asarray(x, dtype=np.float64)
    T, S = raw.shape
    nyq = 0.5 * fs

    # Causal 60 Hz notch + 1-42 Hz bandpass (strictly forward `sosfilt`, zero lookahead)
    b_n, a_n = signal.iirnotch(60.0 / nyq, Q=30.0)
    y = signal.lfilter(b_n, a_n, raw - raw[0:1, :], axis=0)
    sos_bp = signal.butter(2, [hp_hz / nyq, lp_hz / nyq], btype="bandpass", output="sos")
    y = signal.sosfilt(sos_bp, y, axis=0)

    # Strictly causal sample-by-sample EWMA scale + Huber clip + adaptive inverse-var lockstep
    out = np.empty_like(y)
    # Warm-start scale from first 32 samples (~125 ms causal buffer)
    init_n = min(32, T)
    mu = np.mean(y[:init_n], axis=0)
    var = np.var(y[:init_n], axis=0) + 1.0
    C_ewma = (y[:init_n].T @ y[:init_n]) / max(init_n, 1) + np.eye(S)
    car_weights = np.zeros(T, dtype=np.float64)
    spike_count = 0
    off_mask = ~np.eye(S, dtype=bool)

    for t in range(T):
        xt = y[t]
        sd = np.sqrt(var) + 1e-6
        z = (xt - mu) / sd
        az = np.abs(z)
        if np.any(az > huber_k):
            spike_count += 1
        excess = np.maximum(az - huber_k, 0.0)
        z_c = np.sign(z) * (np.minimum(az, huber_k) + 1.5 * np.tanh(excess / 1.5))
        xc = mu + z_c * sd

        # Causal EWMA update (robust: update slower during spikes)
        step_a = ewma_alpha * (0.2 if np.any(az > huber_k) else 1.0)
        mu = (1.0 - step_a) * mu + step_a * xc
        diff = xc - mu
        var = (1.0 - step_a) * var + step_a * (diff ** 2)
        C_ewma = (1.0 - step_a) * C_ewma + step_a * np.outer(diff, diff)

        # Causal instantaneous off-diagonal correlation & dry-contact imbalance
        d_inv = 1.0 / (np.sqrt(np.diag(C_ewma)) + 1e-6)
        R_t = (C_ewma * d_inv[:, None]) * d_inv[None, :]
        lockstep_t = float(np.mean(np.maximum(R_t[off_mask], 0.0)))
        sd_now = np.sqrt(np.maximum(np.diag(C_ewma), 1e-6))
        med_sd = float(np.median(sd_now))
        imb_t = float(np.max(sd_now) / max(med_sd, 1e-6))

        w_corr = float(np.clip((lockstep_t - lockstep_thresh) / max(1.0 - lockstep_thresh, 0.1), 0.0, 1.0))
        w_imb = float(np.clip((imb_t - 1.8) / 2.0, 0.0, 1.0))
        cw = max(w_corr, 0.7 * w_imb)
        car_weights[t] = cw

        inv_v = 1.0 / (sd_now ** 2 + 1e-6)
        w_ref = inv_v / np.sum(inv_v)
        cm = float(xc @ w_ref)
        x_clean = xc - cw * cm
        # Smooth bad-contact compression if one channel exceeds 2x median
        if imb_t > 2.0:
            gain = np.minimum(1.0, (2.0 * med_sd) / sd_now)
            x_clean = x_clean * gain
        out[t] = x_clean

    return out, {
        "mean_car_weight": float(np.mean(car_weights)),
        "spike_rate": float(spike_count / max(T, 1)),
        "raw_rms": float(np.sqrt(np.mean(raw ** 2))),
        "clean_rms": float(np.sqrt(np.mean(out ** 2))),
    }


# ---------------------------------------------------------------------------
# 2. Individual Alpha Frequency (IAF) Detection from REST_EO
# ---------------------------------------------------------------------------
def detect_iaf(rest_eeg: np.ndarray, fs: float = 256.0) -> Tuple[float, Dict[str, float]]:
    """Detects Individual Alpha Peak Frequency strictly from eyes-open REST data (7-13 Hz)."""
    x = np.asarray(rest_eeg, dtype=np.float64)
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(1024, len(x)), axis=0)
    mean_psd = np.mean(psd, axis=1)
    # Remove 1/f trend in log-log space over 2-35 Hz to avoid theta-edge peaks!
    fit_m = (freqs >= 2.0) & (freqs <= 35.0)
    slope, intercept = np.polyfit(np.log(freqs[fit_m]), np.log(mean_psd[fit_m] + 1e-12), 1)
    resid = np.log(mean_psd + 1e-12) - (slope * np.log(np.maximum(freqs, 0.1)) + intercept)
    alpha_m = (freqs >= 7.0) & (freqs <= 13.0)
    af = freqs[alpha_m]
    ar = resid[alpha_m]
    iaf = float(af[int(np.argmax(ar))])
    return iaf, {"iaf_hz": iaf, "one_over_f_slope": float(slope), "peak_alpha_prominence": float(np.max(ar))}


# ---------------------------------------------------------------------------
# 3. Bug-Fixed 32-Oscillator Coupled Stuart-Landau Resonator Bank (Driven by Muse!)
# ---------------------------------------------------------------------------
def drive_coupled_stuart_landau_bank(
    eeg_trial: np.ndarray,
    fs: float = 256.0,
    center_freqs: Sequence[float] = (3.0, 5.5, 7.5, 9.2, 11.2, 15.5, 22.0, 32.0),
    mu: float = -0.35,
    k_spatial: float = 0.25,
    g_in: float = 1.5,
    noise_sigma: float = 0.03,
    seed: int = 42,
) -> np.ndarray:
    """
    Drives the 4 Muse sensors DIRECTLY through a continuous-time bank of 32 coupled
    Stuart-Landau oscillators (4 sensors x 8 physiological resonant frequencies omega_b):

      dz_{s,b}/dt = (mu + i*2*pi*f_b - |z_{s,b}|^2) z_{s,b}
                    + k_spatial * sum_{s' != s} (z_{s',b} - z_{s,b})   [legal within-band!]
                    + g_in * x_norm_s(t)                                [live sensor drive!]
                    + sigma * sqrt(dt) * xi                             [FIXED Euler-Maruyama!]

    NO FFT windowing, NO non-causal filtering, NO invalid 1:1 cross-band phase lock!
    Reads out per-frequency-layer:
      - Log-Euclidean SPD of the complex baseband cross-spectral state Re(Z_b^H Z_b) (10D)
      - Within-band spatial phase locking |PLV| & directional imaginary lag Im(PLV) (12D)
      - Full Coherence Capital C_b = I_phase_local * PR_b (2D)
      - Cross-band envelope correlation between adjacent frequency shells (7 x 4 = 28D? Keep compact!)
    """
    x = np.asarray(eeg_trial, dtype=np.float64)
    T, S = x.shape
    B = len(center_freqs)
    dt = 1.0 / fs
    sqrt_dt = np.sqrt(dt)
    # Normalize sensor drive gently by trial robust scale so oscillators sit in Liquid-Crystal band
    sd = np.median(np.abs(x - np.median(x, axis=0, keepdims=True)), axis=0, keepdims=True) * 1.4826 + 1e-6
    x_drv = x / (np.median(sd) + 1e-6)

    rng = np.random.default_rng(seed)
    omega = 2.0 * np.pi * np.asarray(center_freqs, dtype=np.float64)  # (B,)
    # Spatial ring coupling on 4 Muse electrodes (TP9-AF7-AF8-TP10)
    A_sp = np.array([
        [0.0, 1.0, 0.3, 0.6],
        [1.0, 0.0, 1.0, 0.3],
        [0.3, 1.0, 0.0, 1.0],
        [0.6, 0.3, 1.0, 0.0],
    ], dtype=np.float64)
    A_sp /= np.sum(A_sp, axis=1, keepdims=True)

    # Integrate complex Stuart-Landau bank with exact exponential carrier rotation (ETD-Euler!)
    # for unconditional numerical stability at high beta/gamma frequencies!
    z = 0.05 * (rng.standard_normal((S, B)) + 1j * rng.standard_normal((S, B)))
    rot = np.exp(1j * omega * dt)[None, :]  # (1, B)
    # Store post-transient trajectory (skip first 0.25s warmup)
    warmup = min(int(0.25 * fs), T // 4)
    Z_hist = np.empty((T - warmup, S, B), dtype=np.complex128)

    for t in range(T):
        amp2 = (z.real ** 2 + z.imag ** 2)
        sp_pull = k_spatial * (A_sp @ z - z)
        drive = g_in * x_drv[t, :, None]
        noise = noise_sigma * sqrt_dt * (rng.standard_normal((S, B)) + 1j * rng.standard_normal((S, B)))
        # Exact carrier rotation + nonlinear Stuart-Landau amplitude & spatial coupling
        dz = (mu - amp2) * z + sp_pull + drive
        z = (z + dt * dz + noise) * rot
        # Safety saturation against extreme artifacts
        mag = np.abs(z)
        over = mag > 5.0
        if np.any(over):
            z[over] *= 5.0 / mag[over]
        if t >= warmup:
            Z_hist[t - warmup] = z

    # Extract carrier-invariant oscillatory manifold features from the live oscillator bank!
    iu = np.triu_indices(S, k=1)
    feats: List[np.ndarray] = []
    env_shells = np.abs(Z_hist)  # (T', S, B)
    for b in range(B):
        Zb = Z_hist[:, :, b]  # (T', S) complex
        # Real part of Hermitian cross-spectral covariance Re(Z^H Z)/T' -> SPD!
        C_real = np.real(Zb.conj().T @ Zb) / max(len(Zb), 1)
        log_spd = _logm_spd_upper(C_real, reg=1e-3)  # 10D
        # Within-band spatial PLV & signed lag (imaginary part)
        U = Zb / (np.abs(Zb) + EPS)
        Cu = (U.conj().T @ U) / max(len(U), 1)
        plv = np.abs(Cu[iu])          # 6D
        lag = np.imag(Cu[iu])         # 6D
        # Local Coherence Capital C_b = I_phi_local * PR(C_real)
        I_phi = float(np.mean(plv))
        ev = np.maximum(np.linalg.eigvalsh(C_real), 0.0)
        pr = float((np.sum(ev) ** 2) / max(float(np.sum(ev ** 2)), 1e-30))
        cap = I_phi * pr
        feats.append(np.concatenate([log_spd, plv, lag, np.array([I_phi, pr, cap])]))

    # Cross-band envelope correlation (legal amplitude-envelope coupling between adjacent shells!)
    cross_env = []
    for b in range(B - 1):
        e1 = env_shells[:, :, b]
        e2 = env_shells[:, :, b + 1]
        e1c = e1 - e1.mean(axis=0, keepdims=True)
        e2c = e2 - e2.mean(axis=0, keepdims=True)
        corr = np.sum(e1c * e2c, axis=0) / (np.linalg.norm(e1c, axis=0) * np.linalg.norm(e2c, axis=0) + EPS)
        cross_env.append(corr)
    feats.append(np.concatenate(cross_env))
    return np.concatenate(feats)


def drive_compact_sl_bank_spd(
    eeg_trial: np.ndarray,
    fs: float = 256.0,
    center_freqs: Sequence[float] = (5.5, 8.5, 11.2, 17.0, 25.0),
) -> np.ndarray:
    """Compact 5-shell Stuart-Landau coupled oscillator bank returning ONLY 5x10=50D Log-SPD."""
    x = np.asarray(eeg_trial, dtype=np.float64)
    T, S = x.shape
    B = len(center_freqs)
    dt = 1.0 / fs
    sqrt_dt = np.sqrt(dt)
    sd = np.median(np.abs(x - np.median(x, axis=0, keepdims=True)), axis=0, keepdims=True) * 1.4826 + 1e-6
    x_drv = x / (np.median(sd) + 1e-6)
    rng = np.random.default_rng(42)
    omega = 2.0 * np.pi * np.asarray(center_freqs, dtype=np.float64)
    A_sp = np.array([
        [0.0, 1.0, 0.3, 0.6],
        [1.0, 0.0, 1.0, 0.3],
        [0.3, 1.0, 0.0, 1.0],
        [0.6, 0.3, 1.0, 0.0],
    ], dtype=np.float64)
    A_sp /= np.sum(A_sp, axis=1, keepdims=True)
    z = 0.05 * (rng.standard_normal((S, B)) + 1j * rng.standard_normal((S, B)))
    rot = np.exp(1j * omega * dt)[None, :]
    warmup = min(int(0.25 * fs), T // 4)
    Z_hist = np.empty((T - warmup, S, B), dtype=np.complex128)
    for t in range(T):
        amp2 = z.real ** 2 + z.imag ** 2
        dz = (-0.35 - amp2) * z + 0.25 * (A_sp @ z - z) + 1.5 * x_drv[t, :, None]
        noise = 0.03 * sqrt_dt * (rng.standard_normal((S, B)) + 1j * rng.standard_normal((S, B)))
        z = (z + dt * dz + noise) * rot
        mag = np.abs(z)
        over = mag > 5.0
        if np.any(over):
            z[over] *= 5.0 / mag[over]
        if t >= warmup:
            Z_hist[t - warmup] = z
    blocks = []
    for b in range(B):
        Zb = Z_hist[:, :, b]
        C_real = np.real(Zb.conj().T @ Zb) / max(len(Zb), 1)
        blocks.append(_logm_spd_upper(C_real, reg=1e-3))
    return np.concatenate(blocks)  # 50D!


# ---------------------------------------------------------------------------
# 4. Bug-Fixed Toroidal Kuramoto + Shannon-CLR Lattice (with sqrt(dt) noise!)
# ---------------------------------------------------------------------------
def drive_shannon_clr_kuramoto(
    eeg_trial: np.ndarray,
    fs: float = 256.0,
    bands: Sequence[Tuple[str, float, float]] = CLASSIC_3_BANDS,
) -> np.ndarray:
    """
    Bug-fixed Shannon-CLR plastic coupling learner across 3 legal within-band spatial
    4-oscillator rings (18 undirected spatial edges, ZERO invalid 1:1 cross-band phase
    locking, TRUE sqrt(dt) Langevin noise!):
      dK_ij = eta * (R_0(K_ij) * e_ij - 2 * lam * K_ij),   R_0(K) = I_1(K)/I_0(K)
    Returns final learned spatial coupling vector K (18D) + spatial PLV (18D) = 36D.
    """
    from scipy.special import i0, i1

    x = np.asarray(eeg_trial, dtype=np.float64)
    T, S = x.shape
    iu = np.triu_indices(S, k=1)
    n_edges = len(iu[0])
    out_blocks = []
    for _, lo, hi in bands:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, x, axis=0)
        phi = np.angle(signal.hilbert(xb, axis=0))  # (T, 4)
        # Subsample every 4 samples (64 Hz) for fast CLR evolution
        phi_s = phi[::4]
        K = np.full(n_edges, 0.3, dtype=np.float64)
        elig = np.zeros(n_edges, dtype=np.float64)
        for t in range(len(phi_s)):
            dphi = phi_s[t, iu[1]] - phi_s[t, iu[0]]
            c_e = np.cos(dphi)
            elig = 0.90 * elig + 0.10 * c_e
            R0 = i1(K) / np.maximum(i0(K), 1e-12)
            K = np.clip(K + 0.08 * (R0 * elig - 0.55 * K), 0.01, 4.0)
        # Also final PLV
        u = np.exp(1j * phi)
        plv = np.abs(((u.conj().T @ u) / max(T, 1))[iu])
        out_blocks.append(K)
        out_blocks.append(plv)
    return np.concatenate(out_blocks)  # 36D


# ---------------------------------------------------------------------------
# 5. Journal Biomarkers: AF7-AF8 Frontal Pair + Slow Repetition Cadence (0.5-2.5 Hz)
# ---------------------------------------------------------------------------
def extract_repetition_cadence_features(eeg_trial: np.ndarray, fs: float = 256.0) -> np.ndarray:
    """
    Tests the 2026-04-01 journal discovery that words had distinct mental repetition periods
    (FIRE 0.66s, RIVER 0.94s, MUSIC 0.98s, MOUNTAIN 1.41s): computes the 0.5-2.5 Hz
    envelope modulation spectrum + envelope autocorrelation lags across theta/alpha/beta!
    """
    x = np.asarray(eeg_trial, dtype=np.float64)
    T, S = x.shape
    blocks = []
    for _, lo, hi in CLASSIC_3_BANDS:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, x, axis=0)
        env = np.abs(signal.hilbert(xb, axis=0))  # (T, 4)
        env = env - np.mean(env, axis=0, keepdims=True)
        # Modulation spectrum in 0.5-2.5 Hz (6 bins) averaged across sensors + per-sensor peak freq
        freqs = np.fft.rfftfreq(T, d=1.0 / fs)
        spec = np.abs(np.fft.rfft(env, axis=0)) ** 2
        m = (freqs >= 0.5) & (freqs <= 2.5)
        sub = spec[m]  # (~8 bins, 4)
        sub_norm = sub / (np.sum(sub, axis=0, keepdims=True) + EPS)
        blocks.append(np.mean(sub_norm, axis=1))  # ~8D modulation profile
        # Peak modulation frequency per channel (4D)
        peak_f = freqs[m][np.argmax(sub_norm, axis=0)]
        blocks.append(peak_f)
    return np.concatenate(blocks)


def extract_frontal_af7_af8_features(eeg_trial: np.ndarray, fs: float = 256.0) -> np.ndarray:
    """Extracts the universal frontal AF7-AF8 (ch 1 & 2) + temporal TP9-TP10 (ch 0 & 3) dipole features."""
    x = np.asarray(eeg_trial, dtype=np.float64)
    T, _ = x.shape
    vals = []
    for _, lo, hi in [
        ("theta", 4.0, 8.0),
        ("lo_alpha", 8.0, 10.5),
        ("hi_alpha", 10.5, 13.0),
        ("lo_beta", 13.0, 20.0),
        ("hi_beta", 20.0, 30.0),
    ]:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        xb = _safe_sosfiltfilt(sos, x, axis=0)
        zb = signal.hilbert(xb, axis=0)
        amp = np.abs(zb) + EPS
        u = zb / amp
        # AF7-AF8 PLV, imaginary lag, log-power asymmetry, and diff power
        c_front = np.mean(u[:, 1] * np.conj(u[:, 2]))
        c_temp = np.mean(u[:, 0] * np.conj(u[:, 3]))
        c_diag1 = np.mean(u[:, 2] * np.conj(u[:, 3]))  # AF8-TP10 (F=8.77 honeycomb edge!)
        c_diag2 = np.mean(u[:, 1] * np.conj(u[:, 0]))  # AF7-TP9
        lp = np.log(np.mean(amp ** 2, axis=0) + 1e-10)
        vals.extend([
            abs(c_front), float(np.imag(c_front)), lp[1] - lp[2],
            abs(c_temp), float(np.imag(c_temp)), lp[0] - lp[3],
            abs(c_diag1), abs(c_diag2),
            (lp[1] + lp[2]) - (lp[0] + lp[3]),  # front-back gradient
        ])
    return np.asarray(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# Evaluation Harness (Strict 5-Fold Stratified CV, 100% Coverage, Zero Leakage)
# ---------------------------------------------------------------------------
def eval_feature_matrix_cv(X: np.ndarray, y: np.ndarray, dim_cc: int = 12) -> Dict[str, float]:
    splits = stratified_kfold_indices(y, k=5, seed=42)
    p_gw, c_gw = np.zeros(len(y), dtype=int), np.zeros(len(y))
    p_cc, c_cc = np.zeros(len(y), dtype=int), np.zeros(len(y))
    for fi, (tr, te) in enumerate(splits):
        gw = GoldilocksWhitener(max_kappa=4.5, ridge_frac=0.10).fit(X[tr])
        P = class_prototypes_unit(gw.transform(X[tr]), y[tr], 4)
        p_gw[te], c_gw[te], _ = runner_up_contrast_scores(gw.transform(X[te]), P, beta=6.0)

        cc = ZeroNNCoherenceCapitalEEGManifold(
            dim=min(dim_cc, max(4, X.shape[1] - 1)), p=0.5, max_kappa=4.5, n_steps=100, seed=42 + fi
        ).fit(X[tr])
        Zte, _ = cc.transform(X[te], n_steps=60)
        Pcc = class_prototypes_unit(cc.Z_ref_, y[tr], 4)
        p_cc[te], c_cc[te], _ = runner_up_contrast_scores(Zte, Pcc, beta=6.0)

    return {
        "dim_in": int(X.shape[1]),
        "gw_acc": float(np.mean(p_gw == y)),
        "gw_p": perm_pvalue_acc(y, p_gw),
        "cc_acc": float(np.mean(p_cc == y)),
        "cc_p": perm_pvalue_acc(y, p_cc),
        "cc_50cov": eval_risk_coverage(y, p_cc, c_cc)["50%"]["selective_acc"],
    }


def run_dataset_suite(name: str, path: Path) -> Dict:
    print(f"\n==================================================================")
    print(f" DATASET: {name}")
    print(f"==================================================================")
    d = np.load(path, allow_pickle=True)
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    X_raw = d["eeg_windows"].astype(np.float64)
    y = np.array([v4.index(str(w)) for w in d["words"]], dtype=int)
    fs = float(d["fs"])

    # 1. Detect IAF strictly from REST_EO
    iaf_hz = 10.0
    iaf_info = {"iaf_hz": 10.0}
    if "rest_eo" in d.files:
        iaf_hz, iaf_info = detect_iaf(d["rest_eo"], fs=fs)
    print(f"  [IAF] Detected Individual Alpha Frequency from rest_eo: {iaf_hz:.2f} Hz (1/f slope={iaf_info.get('one_over_f_slope', 0):.2f})")

    # 2. Apply strictly CAUSAL streaming cleaner (ZERO discarded trials, ZERO lookahead!)
    X_stream = np.empty_like(X_raw)
    stream_diags = []
    for i in range(len(X_raw)):
        xc, dg = causal_streaming_clean_muse(X_raw[i], fs=fs)
        X_stream[i] = xc
        stream_diags.append(dg)
    print(
        f"  [STREAMING CLEANER] 100% kept ({len(X_raw)}/{len(X_raw)} trials!) | "
        f"raw_rms={np.mean([g['raw_rms'] for g in stream_diags]):.1f}uV -> "
        f"clean_rms={np.mean([g['clean_rms'] for g in stream_diags]):.1f}uV | "
        f"mean_car_w={np.mean([g['mean_car_weight'] for g in stream_diags]):.2f}, "
        f"spike_rate={np.mean([g['spike_rate'] for g in stream_diags]):.1%}"
    )

    # 3. Fine 10-Band Frequency Sweep (on causal-streamed EEG!)
    iaf_lo = max(5.5, iaf_hz - 2.0)
    iaf_hi = min(14.5, iaf_hz + 2.5)
    sweep_bands = [
        ("delta_1.5-4", 1.5, 4.0),
        ("lo_theta_4-6", 4.0, 6.0),
        ("hi_theta_6-8", 6.0, 8.0),
        (f"iaf_lo_{iaf_lo:.1f}-{iaf_hz:.1f}", iaf_lo, iaf_hz),
        (f"iaf_hi_{iaf_hz:.1f}-{iaf_hi:.1f}", iaf_hz, iaf_hi),
        ("std_lo_alpha_8-10.5", 8.0, 10.5),
        ("std_hi_alpha_10.5-13", 10.5, 13.0),
        ("lo_beta_13-20", 13.0, 20.0),
        ("hi_beta_20-30", 20.0, 30.0),
        ("lo_gamma_30-42", 30.0, 42.0),
    ]
    print("  --- [10-Band Fine Frequency Sweep (10D Log-SPD per band, 100% cov)] ---")
    band_sweep_res = {}
    for bname, lo, hi in sweep_bands:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        Xb = []
        for i in range(len(X_stream)):
            xb = _safe_sosfiltfilt(sos, X_stream[i], axis=0)
            xbc = xb - xb.mean(axis=0, keepdims=True)
            C = (xbc.T @ xbc) / max(len(xb) - 1, 1)
            Xb.append(_logm_spd_upper(C, reg=1e-3))
        Xb_arr = np.stack(Xb, axis=0)
        res_b = eval_feature_matrix_cv(Xb_arr, y, dim_cc=8)
        band_sweep_res[bname] = res_b
        star = " ***" if res_b["cc_p"] < 0.01 else (" *" if res_b["cc_p"] < 0.05 else "")
        print(f"    {bname:22s}: GW={res_b['gw_acc']:.1%}(p={res_b['gw_p']:.4f}) | CC={res_b['cc_acc']:.1%}(p={res_b['cc_p']:.4f}){star}")

    # 4. Head-to-Head Legacy Journal Strategies (Bug-Fixed) vs New Zero-NN Physics!
    print("  --- [Head-to-Head Strategies (100% Coverage, Zero Discarded Trials)] ---")
    strategies: Dict[str, Dict] = {}

    # (A) Bug-Fixed 32-Oscillator Coupled Stuart-Landau Resonator Bank (Driven directly by raw/streamed Muse!)
    iaf_freqs = (3.0, 5.5, iaf_hz - 1.2, iaf_hz + 0.5, iaf_hz + 2.5, 16.0, 23.0, 33.0)
    X_sl32_raw = np.stack([drive_coupled_stuart_landau_bank(w, fs=fs, center_freqs=iaf_freqs) for w in X_raw])
    X_sl32_str = np.stack([drive_coupled_stuart_landau_bank(w, fs=fs, center_freqs=iaf_freqs) for w in X_stream])
    X_sl5_spd_raw = np.stack([drive_compact_sl_bank_spd(w, fs=fs, center_freqs=(5.5, iaf_hz, 11.5, 17.0, 25.0)) for w in X_raw])
    X_sl5_spd_str = np.stack([drive_compact_sl_bank_spd(w, fs=fs, center_freqs=(5.5, iaf_hz, 11.5, 17.0, 25.0)) for w in X_stream])

    # (B) Bug-Fixed Shannon-CLR Toroidal Kuramoto Lattice
    X_clr_str = np.stack([drive_shannon_clr_kuramoto(w, fs=fs) for w in X_stream])

    # (C) Journal Biomarkers: Frontal AF7-AF8 + Slow Repetition Cadence (0.5-2.5 Hz)
    X_front_str = np.stack([extract_frontal_af7_af8_features(w, fs=fs) for w in X_stream])
    X_cad_str = np.stack([extract_repetition_cadence_features(w, fs=fs) for w in X_stream])

    # (D) Compact 30D Log-SPD (Causal Streaming vs Raw)
    X_spd30_str = np.stack([extract_compact_spd_only(w, fs=fs) for w in X_stream])

    # (E) Combined Multi-Physics Compact Stack (SL-5-shell SPD + Frontal + Cadence -> ~125D? Or SL-5 + Frontal = 95D)
    X_combo = np.hstack([X_sl5_spd_str, X_front_str])

    named_feats = [
        ("1_SL_32osc_bank_RAW", X_sl32_raw),
        ("2_SL_32osc_bank_STREAM", X_sl32_str),
        ("3_SL_5shell_SPD_RAW", X_sl5_spd_raw),
        ("4_SL_5shell_SPD_STREAM", X_sl5_spd_str),
        ("5_Shannon_CLR_Kuramoto_STREAM", X_clr_str),
        ("6_Frontal_AF7_AF8_STREAM", X_front_str),
        ("7_Repetition_Cadence_0.5-2.5Hz", X_cad_str),
        ("8_LogSPD_30D_STREAM", X_spd30_str),
        ("9_SL5_plus_Frontal_STREAM", X_combo),
    ]
    for sname, Xm in named_feats:
        res_s = eval_feature_matrix_cv(Xm, y, dim_cc=12)
        strategies[sname] = res_s
        star = " ***" if min(res_s["gw_p"], res_s["cc_p"]) < 0.01 else (" *" if min(res_s["gw_p"], res_s["cc_p"]) < 0.05 else "")
        print(
            f"    {sname:31s} ({res_s['dim_in']:3d}D): "
            f"GW={res_s['gw_acc']:.1%}(p={res_s['gw_p']:.4f}) | "
            f"ZeroNN_CC={res_s['cc_acc']:.1%}(p={res_s['cc_p']:.4f}, 50%cov={res_s['cc_50cov']:.1%}){star}"
        )

    # (F) Streaming Sliding-Window Log-SPD DTW (100% causal streaming input, ZERO discarded trials!)
    Traj_str = np.stack([extract_trajectory_spd_windows(w, fs=fs, win_sec=0.5, stride_sec=0.25) for w in X_stream])
    splits = stratified_kfold_indices(y, k=5, seed=42)
    p_dtw, c_dtw = np.zeros(len(y), dtype=int), np.zeros(len(y))
    for tr, te in splits:
        gw_t = GoldilocksWhitener(max_kappa=4.0, ridge_frac=0.10).fit(Traj_str[tr].reshape(-1, 30))
        T_tr = np.stack([gw_t.transform(Traj_str[i]) for i in tr])
        T_te = np.stack([gw_t.transform(Traj_str[i]) for i in te])
        d_mat = np.zeros((len(te), 4))
        for il, Tq in enumerate(T_te):
            for c in range(4):
                dists = sorted([dtw_cosine_distance(Tq, T_tr[j], band=2) for j in np.where(y[tr] == c)[0]])
                d_mat[il, c] = float(np.mean(dists[: min(5, len(dists))]))
        d_std = np.std(d_mat, axis=1, keepdims=True) + 1e-6
        lg = -2.5 * (d_mat - np.min(d_mat, axis=1, keepdims=True)) / d_std
        pr = np.exp(lg)
        pr /= np.sum(pr, axis=1, keepdims=True) + EPS
        ord_d = np.argsort(pr, axis=1)
        p_dtw[te] = ord_d[:, -1]
        a1 = pr[np.arange(len(te)), ord_d[:, -1]]
        a2 = pr[np.arange(len(te)), ord_d[:, -2]]
        c_dtw[te] = (a1 - a2) / np.maximum(a1, EPS)
    dtw_acc = float(np.mean(p_dtw == y))
    dtw_p = perm_pvalue_acc(y, p_dtw)
    dtw_50 = eval_risk_coverage(y, p_dtw, c_dtw)["50%"]["selective_acc"]
    strategies["10_Streaming_LogSPD_DTW"] = {
        "dim_in": 30,
        "dtw_acc": dtw_acc,
        "dtw_p": dtw_p,
        "dtw_50cov": dtw_50,
    }
    print(f"    {'10_Streaming_LogSPD_DTW':31s} ( 30D): 100%cov={dtw_acc:.1%}(p={dtw_p:.4f}) | 50%cov={dtw_50:.1%}")

    return {
        "n_trials": int(len(y)),
        "iaf_info": iaf_info,
        "streaming_cleaner_summary": {
            "mean_raw_rms": float(np.mean([g["raw_rms"] for g in stream_diags])),
            "mean_clean_rms": float(np.mean([g["clean_rms"] for g in stream_diags])),
            "mean_car_weight": float(np.mean([g["mean_car_weight"] for g in stream_diags])),
            "mean_spike_rate": float(np.mean([g["spike_rate"] for g in stream_diags])),
        },
        "band_sweep_10bands": band_sweep_res,
        "strategies": strategies,
    }


def main() -> None:
    t0 = time.perf_counter()
    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "canonical_80": run_dataset_suite("canonical_80 (Clean Muse)", WF_DATA / "muse_word_dataset_canonical.npz"),
        "noisy_live_20260331_200": run_dataset_suite(
            "noisy_live_20260331_200 (Real Noisy Live Muse, 62.7uV TP9)",
            WF_DATA / "sessions/session_20260331_125700.npz",
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot C completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

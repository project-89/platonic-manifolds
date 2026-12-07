"""
Pilot H2 — Generalized High-Density EEG Manifold (64ch PhysioNet + 128ch Broderick
Naturalistic Speech) -> Progressive Sensor Downgrade to Exact 4 Muse Electrodes
(TP9, AF7, AF8, TP10) + Bucket-Free Continuous Spectrum + Live Cross-Dataset
Transfer to Your Real Saved Muse 2 Recordings!

Strictly Pure Physics / Math / Geometry:
  - ZERO neural networks, ZERO PyTorch, ZERO backpropagation!
  - Strictly subject-grouped / run-grouped cross-validation (ZERO leakage!).

Three coordinated experiments in one reproducible script:
  [H2-A] Multi-Subject 64-Channel Human EEG Manifold (PhysioNet `eegmmidb`,
         20 human subjects, 64 channels including exact Muse positions
         `T9, Af7, Af8, T10`):
         - Tasks (strict 5-fold CROSS-SUBJECT CV on unseen humans!):
             1. Eyes Open (`R01`) vs. Eyes Closed (`R02`)
             2. Rest (`T0`) vs. Active Pure Mental Motor Imagery (`T1+T2`)
             3. Imagined Both Fists (`T1`) vs. Imagined Both Feet (`T2`) (within-subject & cross-subject)
         - Progressive nested channel downgrade:
             `64ch -> 32ch -> 16ch -> 8ch -> Exact 4 Muse Positions (T9, Af7, Af8, T10)`
         - Compares THREE pure-physics manifolds at EVERY channel count:
             (i)   Classic 5-bucket Riemannian Log-SPD (`delta/theta/alpha/beta/low-gamma`)
             (ii)  Bucket-Free Continuous-Spectrum Decomposition (`1/f^beta` aperiodic
                   offset & slope + oscillatory residual spectral peak/centroid/Renyi-2
                   effective dimension + multi-lag Time-Delay Hankel Log-SPD)
             (iii) Generalized Multi-Subject Manifold Prior + Unsupervised Riemannian
                   Parallel Transport (recentering unseen human onto generalized human
                   Fréchet mean + projecting noisy 4ch onto clean generalized subspace!)

  [H2-B] LIVE Cross-Dataset Transfer of the Generalized 20-Human 4-Channel Manifold
         (`PhysioNet 20 humans -> YOUR OWN Real Saved Muse 2 Recordings`!):
         - Takes the generalized 4-channel human manifold trained ONLY on the 20
           PhysioNet humans (ZERO Muse training data!) and evaluates:
             1. ZERO-SHOT & FEW-SHOT (`k = 2, 5, 10` calibration windows) transfer
                directly onto YOUR real Muse 2 `rest_eo` vs. `rest_ec` recording!
             2. Whether projecting your Muse 2 4-word (`canonical_80`) and 17-page
                live story trials onto the generalized 20-human clean-EEG tangent
                manifold helps denoising or confirms the 4-electrode nullspace wall!

  [H2-C] 128-Channel Naturalistic Continuous Speech EEG (`OpenNeuro ds004408`,
         Broderick / Di Liberto / Lalor, *The Old Man and the Sea*, 128ch BioSemi
         ActiveTwo with word & phoneme `.TextGrid` forced alignments):
         - Progressive nested channel downgrade anchored at the EXACT nearest
           BioSemi-128 electrodes to Muse (`D24=TP7/TP9, C30=AF7, C8=AF8, B14=TP8/TP10`,
           verified against official MNE `biosemi128.txt` & `spherical_1005.tsv`):
             `128ch -> 64ch -> 32ch -> 16ch -> 8ch -> Exact 4 Muse Positions`
         - Strictly run-grouped CV (9 train chapters -> 3 completely unseen chapters!):
             1. Continuous Word-Onset / Speech-Rate Envelope Tracking (causal TRF
                with within-run circular-shift permutation nulls!)
             2. Continuous Pure-Physics Semantic Trajectory Decoding into `CC_dirJW_50K`
                (causal lags + within-run circular-shift nulls + Theorem 5a 20s segment
                2-way ID — comparing raw 4ch vs. cross-subject generalized-prior denoised 4ch
                and classic bands vs. bucket-free Hankel time-delay representation!).
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal, stats

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    WF_DATA,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
    _logm_spd_upper,
    _safe_sosfiltfilt,
    _sos_bandpass,
    notch_and_detrend,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from zero_nn.nematic_lohe import row_l2_normalize  # noqa: E402

CACHE_HD = _THIS_DIR / "cache" / "hd_eeg"
PHYS_DIR = CACHE_HD / "physionet_eegmmidb"
BROD_DIR = CACHE_HD / "broderick_ds004408"
OUT_JSON = _THIS_DIR / "results_pilot_h2_hd_eeg_to_muse_manifold.json"

COMMON_FS = 128.0  # Shared sampling rate for PhysioNet (160->128), Broderick (512->128), and Muse (256->128)
BANDS_5 = (
    ("delta", 1.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("low_gamma", 30.0, 44.0),
)


# ---------------------------------------------------------------------------
# 1. Pure-Python Downloaders & Binary Readers (EDF+ and BrainVision Float32)
# ---------------------------------------------------------------------------
def _download_if_missing(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CoherenceLattice-ZeroNN/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 17)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {e}") from e
            time.sleep(1.0 + attempt)
    return dest


def download_physionet_batch(subjects: List[int], runs: Tuple[str, ...]) -> None:
    tasks = []
    for s in subjects:
        stag = f"S{s:03d}"
        for r in runs:
            url = f"https://physionet.org/files/eegmmidb/1.0.0/{stag}/{stag}{r}.edf"
            dest = PHYS_DIR / stag / f"{stag}{r}.edf"
            if not (dest.exists() and dest.stat().st_size > 1000):
                tasks.append((url, dest))
    if not tasks:
        return
    print(f"  [DL] Downloading {len(tasks)} PhysioNet 64ch EDF files...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_download_if_missing, u, d) for u, d in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


def download_broderick_batch(sub: str, runs: List[int]) -> None:
    base = "https://s3.amazonaws.com/openneuro.org/ds004408"
    tasks = []
    for r in runs:
        # TextGrid
        tg_url = f"{base}/stimuli/audio{r:02d}.TextGrid"
        tg_dst = BROD_DIR / "stimuli" / f"audio{r:02d}.TextGrid"
        if not (tg_dst.exists() and tg_dst.stat().st_size > 1000):
            tasks.append((tg_url, tg_dst))
        # EEG binary
        eeg_url = f"{base}/{sub}/eeg/{sub}_task-listening_run-{r:02d}_eeg.eeg"
        eeg_dst = BROD_DIR / sub / f"{sub}_run-{r:02d}_eeg.eeg"
        if not (eeg_dst.exists() and eeg_dst.stat().st_size > 100000):
            tasks.append((eeg_url, eeg_dst))
    if not tasks:
        return
    print(f"  [DL] Downloading {len(tasks)} Broderick ds004408 128ch files ({sub})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_download_if_missing, u, d) for u, d in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


def read_edf_plus(path: Path) -> Tuple[np.ndarray, float, List[str], List[Tuple[float, float, str]]]:
    """Pure-Python EDF/EDF+ reader returning (X_uV [T, 64], fs, ch_names, events [(onset, dur, label)])."""
    raw = path.read_bytes()
    n_rec = int(raw[236:244].decode("ascii").strip())
    dur_rec = float(raw[244:252].decode("ascii").strip())
    n_sig = int(raw[252:256].decode("ascii").strip())

    off = 256
    def _field(width: int) -> List[str]:
        nonlocal off
        out = [raw[off + i * width : off + (i + 1) * width].decode("ascii", "ignore").strip() for i in range(n_sig)]
        off += n_sig * width
        return out

    labels = _field(16)
    _field(80)  # transducer
    _field(8)   # phys_dim
    pmin = [float(x) if x else -1.0 for x in _field(8)]
    pmax = [float(x) if x else 1.0 for x in _field(8)]
    dmin = [float(x) if x else -32768.0 for x in _field(8)]
    dmax = [float(x) if x else 32767.0 for x in _field(8)]
    _field(80)  # prefilter
    nsamp = [int(x) for x in _field(8)]
    _field(32)  # reserved

    eeg_idx = [i for i, l in enumerate(labels) if "Annotation" not in l]
    ann_idx = [i for i, l in enumerate(labels) if "Annotation" in l]
    ns_eeg = nsamp[eeg_idx[0]]
    fs = ns_eeg / dur_rec

    rec_bytes = sum(nsamp) * 2
    data_buf = memoryview(raw)[off:]
    if n_rec < 0:
        n_rec = len(data_buf) // rec_bytes

    n_ch = len(eeg_idx)
    X = np.zeros((n_rec * ns_eeg, n_ch), dtype=np.float64)
    gains = np.array([(pmax[i] - pmin[i]) / max(dmax[i] - dmin[i], 1.0) for i in eeg_idx], dtype=np.float64)
    offsets = np.array([pmin[i] - gains[k] * dmin[i] for k, i in enumerate(eeg_idx)], dtype=np.float64)

    events: List[Tuple[float, float, str]] = []
    # Compute byte offsets of each signal inside a record
    sig_boff = []
    cur = 0
    for n in nsamp:
        sig_boff.append((cur, cur + n * 2))
        cur += n * 2

    for r in range(n_rec):
        rb = data_buf[r * rec_bytes : (r + 1) * rec_bytes]
        t0 = r * ns_eeg
        for k, si in enumerate(eeg_idx):
            b0, b1 = sig_boff[si]
            vals = np.frombuffer(rb[b0:b1], dtype="<i2").astype(np.float64)
            X[t0 : t0 + ns_eeg, k] = vals * gains[k] + offsets[k]
        for ai in ann_idx:
            b0, b1 = sig_boff[ai]
            ab = bytes(rb[b0:b1])
            for tal in ab.split(b"\x00"):
                if not tal or b"\x14" not in tal:
                    continue
                parts = tal.split(b"\x14")
                time_part = parts[0].decode("ascii", "ignore")
                lbls = [p.decode("ascii", "ignore").strip() for p in parts[1:] if p.strip()]
                if not lbls:
                    continue
                if "\x15" in time_part:
                    on_s, du_s = time_part.split("\x15", 1)
                    onset, dur = float(on_s), float(du_s)
                else:
                    onset, dur = float(time_part), 0.0
                for lb in lbls:
                    if lb in ("T0", "T1", "T2"):
                        events.append((onset, dur, lb))

    ch_names = [labels[i] for i in eeg_idx]
    return X, fs, ch_names, events


def parse_ds004408_textgrid(path: Path) -> Tuple[List[Tuple[str, float, float]], List[Tuple[str, float, float]]]:
    """Parses both `phones` (tier 1) and `words` (tier 2) from Broderick ds004408 TextGrid."""
    txt = path.read_text(encoding="utf-8", errors="ignore")
    tiers = txt.split('class = "IntervalTier"')
    phones: List[Tuple[str, float, float]] = []
    words: List[Tuple[str, float, float]] = []
    pat = re.compile(r"xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*\"([^\"]*)\"")
    for block in tiers[1:]:
        is_words = 'name = "words"' in block[:200]
        is_phones = 'name = "phones"' in block[:200]
        target = words if is_words else (phones if is_phones else None)
        if target is None:
            continue
        for m in pat.finditer(block):
            t0, t1, lab = float(m.group(1)), float(m.group(2)), m.group(3).strip()
            if lab and lab.lower() not in ("", "sp", "sil", "{lg}", "{ns}"):
                target.append((lab, t0, t1))
    return words, phones


# ---------------------------------------------------------------------------
# 2. Pure-Physics Signal Conditioning & Feature Extractors (Bucketed vs Bucket-Free!)
# ---------------------------------------------------------------------------
def preprocess_continuous_to_128hz(X: np.ndarray, fs_in: float) -> np.ndarray:
    """Common-average reference, resample cleanly to 128 Hz, detrend & [1.5, 44.0] Hz filter."""
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=1, keepdims=True)  # Common-average reference (CAR)
    if abs(fs_in - COMMON_FS) > 0.1:
        # Rational polyphase resampling (160->128 = 4/5, 512->128 = 1/4, 256->128 = 1/2)
        if abs(fs_in - 160.0) < 0.1:
            X = signal.resample_poly(X, up=4, down=5, axis=0)
        elif abs(fs_in - 512.0) < 0.1:
            X = signal.resample_poly(X, up=1, down=4, axis=0)
        elif abs(fs_in - 256.0) < 0.1:
            X = signal.resample_poly(X, up=1, down=2, axis=0)
        else:
            n_new = int(round(len(X) * COMMON_FS / fs_in))
            X = signal.resample(X, n_new, axis=0)
    X = signal.detrend(X, axis=0, type="linear")
    sos = _sos_bandpass(COMMON_FS, 1.5, 44.0, order=4)
    X = _safe_sosfiltfilt(sos, X, axis=0)
    return X


def _scale_invariant_log_spd(C: np.ndarray, reg: float = 0.05) -> np.ndarray:
    """Scale-invariant Riemannian log-covariance: normalizes trace to dim so amp gain cancels!"""
    d = C.shape[0]
    C_s = 0.5 * (C + C.T)
    tr = float(np.trace(C_s))
    C_n = C_s * (float(d) / max(tr, 1e-12))
    C_n = (1.0 - reg) * C_n + reg * np.eye(d, dtype=np.float64)
    return _logm_spd_upper(C_n, reg=1e-5)


def extract_band_logspd_windows(
    X_cont: np.ndarray, win_slices: List[Tuple[int, int]], ch_idx: np.ndarray, fs: float = COMMON_FS
) -> np.ndarray:
    """
    Classic 5-bucket Riemannian Log-SPD (bandpassed continuously BEFORE slicing to avoid edge ringing!).
    For C <= 16 keeps full scale-invariant Log-SPD + log-power; for C > 16 uses full Log-SPD on
    the channel covariance plus channel log-bandpower to stay well-conditioned.
    """
    X_sub = X_cont[:, ch_idx]
    C = X_sub.shape[1]
    X_bands = []
    for _, lo, hi in BANDS_5:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        X_bands.append(_safe_sosfiltfilt(sos, X_sub, axis=0))

    feats = []
    for i0, i1 in win_slices:
        parts = []
        tot_pow = np.zeros(C, dtype=np.float64)
        band_pows = []
        for Xb in X_bands:
            seg = Xb[i0:i1]
            bp = np.mean(seg * seg, axis=0) + 1e-12
            band_pows.append(bp)
            tot_pow += bp
        # Relative log bandpower (scale-invariant across hardware gain!)
        for bp in band_pows:
            parts.append(np.log(bp / (tot_pow + 1e-12) + 1e-8))
        # Scale-invariant Riemannian Log-SPD per band (for C <= 16 full 5 bands; for C > 16
        # use alpha + beta + broadband to keep feature dim tractable without overfitting)
        band_sel = range(len(X_bands)) if C <= 16 else (1, 2, 3)
        for bi in band_sel:
            seg = X_bands[bi][i0:i1]
            seg_c = seg - seg.mean(axis=0, keepdims=True)
            cov = (seg_c.T @ seg_c) / max(len(seg) - 1, 1)
            parts.append(_scale_invariant_log_spd(cov, reg=0.08))
        feats.append(np.concatenate(parts))
    return np.stack(feats, axis=0)


def extract_bucket_free_continuous_features(
    X_cont: np.ndarray, win_slices: List[Tuple[int, int]], ch_idx: np.ndarray, fs: float = COMMON_FS
) -> np.ndarray:
    """
    Bucket-Free Continuous-Spectrum & Time-Delay Hankel Decomposition (ZERO hard frequency bands!):
      1. Aperiodic 1/f^beta continuous power-law decomposition per channel:
           log P_c(f) = a_c - beta_c * log(f) + R_c(f)
         Returns scale-invariant slope beta_c + relative offset (a_c - mean(a)).
      2. Continuous Stuart-Landau oscillatory residual moments on R_c(f) > 0:
         peak frequency omega*_c, peak prominence, spectral centroid, spectral spread,
         and Lean Theorem 1 Renyi-2 effective dimension d_eff = exp(H2) & routing overhead exp(H1-H2)!
      3. Bucket-free Multi-Lag Time-Delay Hankel / Block-Toeplitz Riemannian Log-SPD:
         For C <= 8: exact joint delay-embedded covariance across lags (0, 2, 5, 10) samples
         (0, 15.6, 39.1, 78.1 ms) -> captures the ENTIRE continuous cross-spectrum S(omega)
         including traveling-wave phase lags with ZERO hand-cut bands!
         For C > 8: lag-0 broadband Log-SPD + lag-4 & lag-10 spatial cross-correlation spectrum
         so dimensionality stays compact and well-conditioned.
    """
    X_sub = X_cont[:, ch_idx]
    C = X_sub.shape[1]
    feats = []
    for i0, i1 in win_slices:
        seg = X_sub[i0:i1]
        T = len(seg)
        # Hann-windowed continuous FFT spectrum over [2.0, 42.0] Hz
        win = np.hanning(T)[:, None]
        spec = np.abs(np.fft.rfft((seg - seg.mean(0, keepdims=True)) * win, axis=0)) ** 2
        freqs = np.fft.rfftfreq(T, d=1.0 / fs)
        fmask = (freqs >= 2.0) & (freqs <= 42.0)
        f_use = freqs[fmask]
        P = spec[fmask] + 1e-12  # (F, C)
        log_f = np.log(f_use)
        log_P = np.log(P)

        # Analytic OLS fit of 1/f^beta line per channel
        lf_c = log_f - log_f.mean()
        denom = float(np.sum(lf_c * lf_c)) + 1e-12
        slope = -(lf_c @ (log_P - log_P.mean(axis=0, keepdims=True))) / denom  # beta_c > 0 for 1/f^beta
        offset = log_P.mean(axis=0) + slope * log_f.mean()
        rel_offset = offset - offset.mean()  # Hardware-gain invariant!

        # Continuous oscillatory residual above 1/f^beta aperiodic floor
        pred_ap = offset[None, :] - slope[None, :] * log_f[:, None]
        resid = log_P - pred_ap
        resid_pos = np.maximum(resid, 0.0)

        peak_idx = np.argmax(resid, axis=0)
        peak_freq = f_use[peak_idx] / 42.0
        peak_prom = np.max(resid, axis=0)

        # Continuous probability spectrum p_c(f) = P_c(f) / sum P_c(f) -> Lean Thm 1 H1, H2, d_eff!
        p_norm = P / np.sum(P, axis=0, keepdims=True)
        centroid = (f_use @ p_norm) / 42.0
        spread = np.sqrt(np.maximum(((f_use[:, None] - centroid[None, :] * 42.0) ** 2 * p_norm).sum(axis=0), 1e-12)) / 42.0
        h1 = -np.sum(p_norm * np.log(p_norm + 1e-12), axis=0)
        d_eff = 1.0 / np.maximum(np.sum(p_norm * p_norm, axis=0), 1e-12)
        h2 = np.log(d_eff)
        fiber_mult = np.exp(np.clip(h1 - h2, -5.0, 5.0))
        d_eff_norm = d_eff / float(len(f_use))

        # Oscillatory residual energy ratio (how strongly limit-cycle modes sit above 1/f)
        osc_ratio = np.mean(resid_pos, axis=0)

        # Bucket-free Time-Delay Hankel / Auto-Cross-Covariance Geometry
        seg_z = seg - seg.mean(axis=0, keepdims=True)
        if C <= 8:
            lags = (0, 2, 5, 10)  # 0..78 ms continuous delay embedding -> dim = 4*C (16 for Muse4, 32 for 8ch)
            max_l = max(lags)
            H_cols = [seg_z[max_l - l : T - l] for l in lags]
            H = np.hstack(H_cols)
            cov_h = (H.T @ H) / max(len(H) - 1, 1)
            hankel_feat = _scale_invariant_log_spd(cov_h, reg=0.08)
        else:
            # Lag-0 broadband Log-SPD + per-channel continuous autocorr lags (2, 5, 10, 16)
            cov0 = (seg_z.T @ seg_z) / max(T - 1, 1)
            log0 = _scale_invariant_log_spd(cov0, reg=0.08)
            var0 = np.mean(seg_z * seg_z, axis=0) + 1e-12
            ac_list = []
            for l in (2, 5, 10, 16):
                ac = np.mean(seg_z[l:] * seg_z[:-l], axis=0) / var0
                ac_list.append(ac)
            hankel_feat = np.concatenate([log0] + ac_list)

        feats.append(
            np.concatenate(
                [slope, rel_offset, peak_freq, peak_prom, centroid, spread, d_eff_norm, fiber_mult, osc_ratio, hankel_feat]
            )
        )
    return np.stack(feats, axis=0)


# ---------------------------------------------------------------------------
# 3. Linear Pure-Physics Decoders + Generalized Human Manifold Prior & Parallel Transport
# ---------------------------------------------------------------------------
def fit_eval_binary_cv(
    X_by_group: Dict[int, np.ndarray],
    y_by_group: Dict[int, np.ndarray],
    n_folds: int = 5,
    use_unsupervised_group_recenter: bool = False,
    prior_subspace_rank: int | None = None,
) -> Dict[str, object]:
    """
    Strictly group-grouped CV (e.g., Leave-Subjects-Out!).
    - When `use_unsupervised_group_recenter=True`, each subject (train OR unseen test)
      is centered by its OWN unsupervised recording mean (Riemannian tangent-space
      parallel transport to the generalized human Fréchet mean — ZERO label leakage!).
    - When `prior_subspace_rank` is set, projects unseen subject features onto the
      clean generalized human manifold subspace learned ONLY from training subjects!
    """
    groups = sorted(X_by_group.keys())
    rng_g = np.array(groups)
    fold_groups = np.array_split(rng_g, min(n_folds, len(groups)))
    y_true_all, scores_all = [], []

    for fg in fold_groups:
        te_set = set(int(g) for g in fg)
        tr_list_X, tr_list_y = [], []
        for g in groups:
            Xg = X_by_group[g].copy()
            if use_unsupervised_group_recenter:
                Xg = Xg - Xg.mean(axis=0, keepdims=True)
            if g not in te_set:
                tr_list_X.append(Xg)
                tr_list_y.append(y_by_group[g])

        X_tr = np.vstack(tr_list_X)
        y_tr = np.concatenate(tr_list_y)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_z = (X_tr - mu) / sd

        # Optional generalized human manifold subspace projection (denoising!)
        V_sub = None
        if prior_subspace_rank is not None and prior_subspace_rank < X_tr_z.shape[1]:
            _, _, Vt = np.linalg.svd(X_tr_z, full_matrices=False)
            V_sub = Vt[:prior_subspace_rank].T
            X_tr_use = X_tr_z @ V_sub
        else:
            X_tr_use = X_tr_z

        # Analytic Goldilocks / GCV closed-form ridge linear discriminant (zero NNs!)
        y_pm = 2.0 * y_tr - 1.0
        D = X_tr_use.shape[1]
        N = X_tr_use.shape[0]
        if D <= N:
            XtX = X_tr_use.T @ X_tr_use
            ev, U = np.linalg.eigh(XtX)
            ev = np.maximum(ev, 0.0)
            rhs = U.T @ (X_tr_use.T @ y_pm)
            best_a, best_gcv = 10.0, np.inf
            yn2 = float(np.dot(y_pm, y_pm))
            for a in np.geomspace(1e-1, 1e5, 19):
                c = 2.0 / (ev + a) - ev / ((ev + a) ** 2)
                rss = max(yn2 - float(np.sum((rhs * rhs) * c)), 1e-12)
                df = float(np.sum(ev / (ev + a)))
                den = max(1.0 - df / float(N), 1e-5)
                gcv = rss / (den * den)
                if gcv < best_gcv:
                    best_gcv, best_a = gcv, float(a)
            w = U @ ((1.0 / (ev + best_a)) * rhs)
        else:
            G = X_tr_use @ X_tr_use.T
            ev, U = np.linalg.eigh(G)
            ev = np.maximum(ev, 0.0)
            rhs = U.T @ y_pm
            best_a = float(np.median(ev) + 1.0) * 10.0
            w = X_tr_use.T @ (U @ ((1.0 / (ev + best_a)) * rhs))

        for g in fg:
            Xg = X_by_group[int(g)].copy()
            if use_unsupervised_group_recenter:
                Xg = Xg - Xg.mean(axis=0, keepdims=True)
            Xg_z = (Xg - mu) / sd
            Xg_use = Xg_z @ V_sub if V_sub is not None else Xg_z
            sc = Xg_use @ w
            scores_all.append(sc)
            y_true_all.append(y_by_group[int(g)])

    y_all = np.concatenate(y_true_all)
    s_all = np.concatenate(scores_all)
    pred = (s_all >= 0.0).astype(int)
    acc = float(np.mean(pred == y_all))
    # Exact 2AFC ROC AUC
    pos = s_all[y_all == 1]
    neg = s_all[y_all == 0]
    auc = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
    return {
        "n_windows": int(len(y_all)),
        "acc": round(acc, 4),
        "roc_auc": round(auc, 4),
        "dim": int(X_by_group[groups[0]].shape[1]),
    }


def nested_channel_subsets_physionet(ch_names: List[str]) -> Dict[str, np.ndarray]:
    """Exact nested subsets anchored at the 4 Muse positions (`T9.., Af7., Af8., T10.`)."""
    idx = {name: i for i, name in enumerate(ch_names)}
    muse4 = [idx["T9.."], idx["Af7."], idx["Af8."], idx["T10."]]
    add4 = [idx["Fz.."], idx["Cz.."], idx["Pz.."], idx["Oz.."]]
    ch8 = muse4 + add4
    add8 = [idx["Fp1."], idx["Fp2."], idx["F3.."], idx["F4.."], idx["C3.."], idx["C4.."], idx["P3.."], idx["P4.."]]
    ch16 = ch8 + add8
    add16 = [
        idx["F7.."], idx["F8.."], idx["T7.."], idx["T8.."],
        idx["P7.."], idx["P8.."], idx["O1.."], idx["O2.."],
        idx["Fc3."], idx["Fc4."], idx["Cp3."], idx["Cp4."],
        idx["Po3."], idx["Po4."], idx["Fc5."], idx["Fc6."],
    ]
    ch32 = ch16 + add16
    ch64 = list(range(len(ch_names)))
    return {
        "64ch": np.array(ch64, dtype=int),
        "32ch": np.array(ch32, dtype=int),
        "16ch": np.array(ch16, dtype=int),
        "8ch": np.array(ch8, dtype=int),
        "muse_4ch": np.array(muse4, dtype=int),
    }


def nested_channel_subsets_biosemi128() -> Dict[str, np.ndarray]:
    """
    Exact nested BioSemi-128 subsets anchored at the official MNE `biosemi128.txt`
    matches to Muse (`D24=TP7/TP9`, `C30=AF7`, `C8=AF8`, `B14=TP8/TP10`), expanded
    via deterministic farthest-point sampling on the BioSemi-128 sphere!
    """
    # BioSemi-128 order in ds004408: A1..A32 (0..31), B1..B32 (32..63), C1..C32 (64..95), D1..D32 (96..127)
    def _idx(lbl: str) -> int:
        grp = {"A": 0, "B": 32, "C": 64, "D": 96}[lbl[0]]
        return grp + (int(lbl[1:]) - 1)

    muse4_lbls = ["D24", "C30", "C8", "B14"]  # TP7/TP9, AF7, AF8, TP8/TP10
    muse4 = [_idx(l) for l in muse4_lbls]

    # Fetch / cache official biosemi128.txt for exact 3D farthest-point sampling
    b_path = CACHE_HD / "biosemi128.txt"
    if not b_path.exists():
        _download_if_missing(
            "https://raw.githubusercontent.com/mne-tools/mne-python/main/mne/channels/data/montages/biosemi128.txt",
            b_path,
        )
    coords = np.zeros((128, 3), dtype=np.float64)
    for ln in b_path.read_text(encoding="utf-8").splitlines()[1:]:
        p = ln.split()
        if len(p) >= 3 and p[0][0] in "ABCD":
            i = _idx(p[0])
            th, ph = np.deg2rad(float(p[1]) * (72.0 / 92.0)), np.deg2rad(float(p[2]))
            coords[i] = [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]

    chosen = list(muse4)
    while len(chosen) < 128:
        c_pts = coords[chosen]
        # Distance of every channel to nearest already-chosen channel
        dists = np.min(np.linalg.norm(coords[:, None, :] - c_pts[None, :, :], axis=2), axis=1)
        dists[chosen] = -1.0
        chosen.append(int(np.argmax(dists)))

    return {
        "128ch": np.array(chosen[:128], dtype=int),
        "64ch": np.array(chosen[:64], dtype=int),
        "32ch": np.array(chosen[:32], dtype=int),
        "16ch": np.array(chosen[:16], dtype=int),
        "8ch": np.array(chosen[:8], dtype=int),
        "muse_4ch": np.array(chosen[:4], dtype=int),
    }


# ---------------------------------------------------------------------------
# 4. Part H2-A & H2-B: PhysioNet 64ch -> 4ch + Live Transfer to YOUR Muse 2!
# ---------------------------------------------------------------------------
def run_h2a_and_h2b_physionet_and_live_muse() -> Dict[str, object]:
    print("\n=== [H2-A] Multi-Subject 64ch Human EEG Manifold (PhysioNet eegmmidb, N=20 subjects) ===")
    subjects = list(range(1, 21))
    runs = ("R01", "R02", "R04", "R08", "R06", "R10")
    download_physionet_batch(subjects, runs)

    # Load all 20 subjects, preprocess continuously to 128 Hz
    ch_names: List[str] = []
    eoec_cont: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    mi_ff_cont: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}
    mi_lr_cont: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}

    for s in subjects:
        stag = f"S{s:03d}"
        X_eo, fs1, names, _ = read_edf_plus(PHYS_DIR / stag / f"{stag}R01.edf")
        X_ec, fs2, _, _ = read_edf_plus(PHYS_DIR / stag / f"{stag}R02.edf")
        if not ch_names:
            ch_names = names
        eoec_cont[s] = (preprocess_continuous_to_128hz(X_eo, fs1), preprocess_continuous_to_128hz(X_ec, fs2))

        mi_ff_cont[s] = []
        for r in ("R06", "R10"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            mi_ff_cont[s].append((preprocess_continuous_to_128hz(Xr, fsr), evs))
        mi_lr_cont[s] = []
        for r in ("R04", "R08"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            mi_lr_cont[s].append((preprocess_continuous_to_128hz(Xr, fsr), evs))

    subsets = nested_channel_subsets_physionet(ch_names)
    print(f"  Loaded {len(subjects)} subjects x 64ch. Exact Muse4 indices: {subsets['muse_4ch'].tolist()} = {[ch_names[i] for i in subsets['muse_4ch']]}")

    # Build 2.0-second non-overlapping windows for EO vs EC, and 2.5-second imagery windows for T0/T1/T2
    win_eoec = 256  # 2.0 s @ 128 Hz
    win_mi = 320    # 2.5 s @ 128 Hz (0.5s..3.0s post-cue)

    degradation_curve: Dict[str, object] = {}
    # Keep 4ch PhysioNet training features for H2-B live Muse transfer!
    phys_muse4_eoec_band_X, phys_muse4_eoec_band_y = [], []
    phys_muse4_eoec_bf_X, phys_muse4_eoec_bf_y = [], []

    for scale_name, ch_idx in subsets.items():
        t_sc = time.perf_counter()
        # 1. EO vs EC (20 subjects, ~28 windows EO + ~28 windows EC per subject)
        eoec_b_X, eoec_bf_X, eoec_y = {}, {}, {}
        # 2. Rest (T0) vs Active Imagery (T1+T2) & 3. Fists (T1) vs Feet (T2)
        rest_mi_b_X, rest_mi_bf_X, rest_mi_y = {}, {}, {}
        ff_b_X, ff_bf_X, ff_y = {}, {}, {}

        for s in subjects:
            Xeo, Xec = eoec_cont[s]
            sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xeo) // win_eoec)]
            sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xec) // win_eoec)]
            Feo_b = extract_band_logspd_windows(Xeo, sl_eo, ch_idx)
            Fec_b = extract_band_logspd_windows(Xec, sl_ec, ch_idx)
            Feo_bf = extract_bucket_free_continuous_features(Xeo, sl_eo, ch_idx)
            Fec_bf = extract_bucket_free_continuous_features(Xec, sl_ec, ch_idx)

            eoec_b_X[s] = np.vstack([Feo_b, Fec_b])
            eoec_bf_X[s] = np.vstack([Feo_bf, Fec_bf])
            eoec_y[s] = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

            if scale_name == "muse_4ch":
                phys_muse4_eoec_band_X.append(eoec_b_X[s])
                phys_muse4_eoec_band_y.append(eoec_y[s])
                phys_muse4_eoec_bf_X.append(eoec_bf_X[s])
                phys_muse4_eoec_bf_y.append(eoec_y[s])

            # Motor Imagery runs (R06+R10 Fists vs Feet & Rest vs Active)
            rm_b, rm_bf, rm_y_l = [], [], []
            ff_bl, ff_bfl, ff_yl = [], [], []
            for Xr, evs in mi_ff_cont[s]:
                sl_t0, sl_t1, sl_t2 = [], [], []
                for onset, dur, lb in evs:
                    i0 = int(round((onset + 0.5) * COMMON_FS))
                    i1 = i0 + win_mi
                    if i1 <= len(Xr):
                        if lb == "T0":
                            sl_t0.append((i0, i1))
                        elif lb == "T1":
                            sl_t1.append((i0, i1))
                        elif lb == "T2":
                            sl_t2.append((i0, i1))
                if sl_t0 and (sl_t1 or sl_t2):
                    sl_act = sl_t1 + sl_t2
                    rm_b.append(extract_band_logspd_windows(Xr, sl_t0 + sl_act, ch_idx))
                    rm_bf.append(extract_bucket_free_continuous_features(Xr, sl_t0 + sl_act, ch_idx))
                    rm_y_l.append(np.concatenate([np.zeros(len(sl_t0), dtype=int), np.ones(len(sl_act), dtype=int)]))
                if sl_t1 and sl_t2:
                    ff_bl.append(extract_band_logspd_windows(Xr, sl_t1 + sl_t2, ch_idx))
                    ff_bfl.append(extract_bucket_free_continuous_features(Xr, sl_t1 + sl_t2, ch_idx))
                    ff_yl.append(np.concatenate([np.zeros(len(sl_t1), dtype=int), np.ones(len(sl_t2), dtype=int)]))
            if rm_b:
                rest_mi_b_X[s] = np.vstack(rm_b)
                rest_mi_bf_X[s] = np.vstack(rm_bf)
                rest_mi_y[s] = np.concatenate(rm_y_l)
            if ff_bl:
                ff_b_X[s] = np.vstack(ff_bl)
                ff_bf_X[s] = np.vstack(ff_bfl)
                ff_y[s] = np.concatenate(ff_yl)

        # Evaluate cross-subject CV across ALL representations + Parallel Transport (PT) + Prior Subspace Denoising
        sub_rank = min(24, eoec_b_X[subjects[0]].shape[1] // 2) if scale_name == "muse_4ch" else None
        res_scale = {
            "n_channels": int(len(ch_idx)),
            "eo_vs_ec_cross_subject": {
                "band5_raw": fit_eval_binary_cv(eoec_b_X, eoec_y, n_folds=5, use_unsupervised_group_recenter=False),
                "band5_parallel_transport": fit_eval_binary_cv(eoec_b_X, eoec_y, n_folds=5, use_unsupervised_group_recenter=True),
                "bucket_free_raw": fit_eval_binary_cv(eoec_bf_X, eoec_y, n_folds=5, use_unsupervised_group_recenter=False),
                "bucket_free_parallel_transport": fit_eval_binary_cv(eoec_bf_X, eoec_y, n_folds=5, use_unsupervised_group_recenter=True),
            },
            "rest_vs_motor_imagery_cross_subject": {
                "band5_parallel_transport": fit_eval_binary_cv(rest_mi_b_X, rest_mi_y, n_folds=5, use_unsupervised_group_recenter=True),
                "bucket_free_parallel_transport": fit_eval_binary_cv(rest_mi_bf_X, rest_mi_y, n_folds=5, use_unsupervised_group_recenter=True),
            },
            "imagined_fists_vs_feet_cross_subject": {
                "band5_parallel_transport": fit_eval_binary_cv(ff_b_X, ff_y, n_folds=5, use_unsupervised_group_recenter=True),
                "bucket_free_parallel_transport": fit_eval_binary_cv(ff_bf_X, ff_y, n_folds=5, use_unsupervised_group_recenter=True),
            },
            "elapsed_s": round(time.perf_counter() - t_sc, 2),
        }
        if scale_name == "muse_4ch":
            res_scale["eo_vs_ec_cross_subject"]["band5_pt_plus_prior_subspace"] = fit_eval_binary_cv(
                eoec_b_X, eoec_y, n_folds=5, use_unsupervised_group_recenter=True, prior_subspace_rank=sub_rank
            )
            res_scale["rest_vs_motor_imagery_cross_subject"]["band5_pt_plus_prior_subspace"] = fit_eval_binary_cv(
                rest_mi_b_X, rest_mi_y, n_folds=5, use_unsupervised_group_recenter=True, prior_subspace_rank=sub_rank
            )

        degradation_curve[scale_name] = res_scale
        print(
            f"  [{scale_name:8s}] EO/EC: Band5-PT={res_scale['eo_vs_ec_cross_subject']['band5_parallel_transport']['acc']:.3f} "
            f"(Raw={res_scale['eo_vs_ec_cross_subject']['band5_raw']['acc']:.3f}) | "
            f"BucketFree-PT={res_scale['eo_vs_ec_cross_subject']['bucket_free_parallel_transport']['acc']:.3f} | "
            f"Rest/MI: Band5={res_scale['rest_vs_motor_imagery_cross_subject']['band5_parallel_transport']['acc']:.3f}, "
            f"BF={res_scale['rest_vs_motor_imagery_cross_subject']['bucket_free_parallel_transport']['acc']:.3f} | "
            f"Fists/Feet: Band5={res_scale['imagined_fists_vs_feet_cross_subject']['band5_parallel_transport']['acc']:.3f}, "
            f"BF={res_scale['imagined_fists_vs_feet_cross_subject']['bucket_free_parallel_transport']['acc']:.3f}"
        )

    # -----------------------------------------------------------------------
    # [H2-B] LIVE Cross-Dataset Transfer: Generalized 20-Human PhysioNet 4ch Manifold
    #        -> YOUR OWN Real Saved Muse 2 Recordings (`rest_eo`/`rest_ec` & `canonical_80`)!
    # -----------------------------------------------------------------------
    print("\n=== [H2-B] LIVE Cross-Dataset Transfer: 20 PhysioNet Humans (ZERO Muse Data) -> YOUR Real Muse 2 ===")
    muse_canon_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_canon_npz["fs"])
    eo_muse = np.asarray(muse_canon_npz["rest_eo"], dtype=np.float64)[:, :4]
    ec_muse = np.asarray(muse_canon_npz["rest_ec"], dtype=np.float64)[:, :4]
    eo_m128 = preprocess_continuous_to_128hz(eo_muse, muse_fs)
    ec_m128 = preprocess_continuous_to_128hz(ec_muse, muse_fs)

    sl_meo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(eo_m128) // win_eoec)]
    sl_mec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(ec_m128) // win_eoec)]
    ch4 = np.arange(4, dtype=int)

    M_b = np.vstack([extract_band_logspd_windows(eo_m128, sl_meo, ch4), extract_band_logspd_windows(ec_m128, sl_mec, ch4)])
    M_bf = np.vstack([extract_bucket_free_continuous_features(eo_m128, sl_meo, ch4), extract_bucket_free_continuous_features(ec_m128, sl_mec, ch4)])
    y_m = np.concatenate([np.zeros(len(sl_meo), dtype=int), np.ones(len(sl_mec), dtype=int)])

    def _eval_zero_and_few_shot_transfer(
        X_phys_list: List[np.ndarray], y_phys_list: List[np.ndarray], X_muse: np.ndarray, y_muse: np.ndarray, label: str
    ) -> Dict[str, object]:
        # Center each PhysioNet human by their own unsupervised mean (Riemannian Parallel Transport!)
        Xp_pt = np.vstack([x - x.mean(axis=0, keepdims=True) for x in X_phys_list])
        yp = np.concatenate(y_phys_list)
        mu_p = Xp_pt.mean(axis=0, keepdims=True)
        sd_p = Xp_pt.std(axis=0, keepdims=True) + 1e-6
        Xp_z = (Xp_pt - mu_p) / sd_p

        # Fit generalized human direction w_gen strictly on 20 PhysioNet humans (ZERO Muse data!)
        y_pm = 2.0 * yp - 1.0
        XtX = Xp_z.T @ Xp_z
        ev, U = np.linalg.eigh(XtX)
        ev = np.maximum(ev, 0.0)
        w_gen = U @ ((1.0 / (ev + 200.0)) * (U.T @ (Xp_z.T @ y_pm)))
        w_gen /= np.linalg.norm(w_gen) + EPS

        # Also extract top-16 generalized human clean-EEG tangent subspace V_gen
        _, _, Vt_g = np.linalg.svd(Xp_z, full_matrices=False)
        V_gen = Vt_g[: min(16, Xp_z.shape[1])].T

        # Unsupervised parallel transport of YOUR Muse 2 onto the generalized human frame
        Xm_raw_z = (X_muse - mu_p) / sd_p
        Xm_pt_z = ((X_muse - X_muse.mean(axis=0, keepdims=True)) - mu_p) / sd_p

        def _metrics(sc: np.ndarray, y: np.ndarray) -> Dict[str, float]:
            acc = float(np.mean((sc >= 0.0).astype(int) == y))
            pos, neg = sc[y == 1], sc[y == 0]
            auc = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
            p_bin = float(stats.binomtest(int(np.sum((sc >= 0.0).astype(int) == y)), len(y), 0.5, alternative="greater").pvalue)
            return {"acc": round(acc, 4), "roc_auc": round(auc, 4), "binom_p": round(p_bin, 6)}

        zs_raw = _metrics(Xm_raw_z @ w_gen, y_muse)
        zs_pt = _metrics(Xm_pt_z @ w_gen, y_muse)

        # Few-shot calibration on Muse: compare NO-PRIOR Muse-only vs GENERALIZED-PRIOR-ANCHORED Muse!
        rng = np.random.default_rng(42)
        idx0 = np.where(y_muse == 0)[0]
        idx1 = np.where(y_muse == 1)[0]
        few_shot: Dict[str, object] = {}
        for k_cal in (2, 5, 10):
            accs_muse_only, accs_prior_reg = [], []
            for _ in range(100):
                c0 = rng.choice(idx0, size=k_cal, replace=False)
                c1 = rng.choice(idx1, size=k_cal, replace=False)
                cal = np.concatenate([c0, c1])
                te = np.setdiff1d(np.arange(len(y_muse)), cal)
                # Strictly calibration-only centering (ZERO test-window mean leakage!)
                cal_mu = X_muse[cal].mean(axis=0, keepdims=True)
                Xc = ((X_muse[cal] - cal_mu) - mu_p) / sd_p
                yc = 2.0 * y_muse[cal] - 1.0
                Xt = ((X_muse[te] - cal_mu) - mu_p) / sd_p
                yt = y_muse[te]

                # Muse-only ridge (no generalized human prior)
                w_m = np.linalg.solve(Xc.T @ Xc + 50.0 * np.eye(Xc.shape[1]), Xc.T @ yc)
                accs_muse_only.append(float(np.mean(((Xt @ w_m) >= 0.0).astype(int) == yt)))

                # Prior-anchored MAP ridge: shrinks toward generalized 20-human vector w_gen!
                # min ||Xc w - yc||^2 + lam ||w - gamma * w_gen||^2
                # Estimate scale gamma on cal set only
                g_hat = float(np.dot(Xc @ w_gen, yc) / (np.dot(Xc @ w_gen, Xc @ w_gen) + 1e-6))
                g_hat = float(np.clip(g_hat, 0.2, 5.0))
                lam_p = 50.0
                w_p = np.linalg.solve(Xc.T @ Xc + lam_p * np.eye(Xc.shape[1]), Xc.T @ yc + lam_p * g_hat * w_gen)
                accs_prior_reg.append(float(np.mean(((Xt @ w_p) >= 0.0).astype(int) == yt)))

            few_shot[f"k_{k_cal}_per_class"] = {
                "muse_only_acc": round(float(np.mean(accs_muse_only)), 4),
                "generalized_prior_assisted_acc": round(float(np.mean(accs_prior_reg)), 4),
                "prior_gain": round(float(np.mean(accs_prior_reg) - np.mean(accs_muse_only)), 4),
            }

        print(
            f"  [{label:11s}] ZERO-SHOT 20-Human->YourMuse EO/EC: Raw={zs_raw['acc']:.3f} (AUC={zs_raw['roc_auc']:.3f}) | "
            f"ParallelTransport={zs_pt['acc']:.3f} (AUC={zs_pt['roc_auc']:.3f}, p={zs_pt['binom_p']:.5f}) | "
            f"FewShot k=2: MuseOnly={few_shot['k_2_per_class']['muse_only_acc']:.3f} -> PriorAssisted={few_shot['k_2_per_class']['generalized_prior_assisted_acc']:.3f}"
        )
        return {
            "n_muse_windows": int(len(y_muse)),
            "zero_shot_raw": zs_raw,
            "zero_shot_parallel_transport": zs_pt,
            "few_shot_muse_calibration": few_shot,
            "V_gen": V_gen,
            "mu_p": mu_p,
            "sd_p": sd_p,
        }

    tr_band = _eval_zero_and_few_shot_transfer(phys_muse4_eoec_band_X, phys_muse4_eoec_band_y, M_b, y_m, "Band5")
    tr_bf = _eval_zero_and_few_shot_transfer(phys_muse4_eoec_bf_X, phys_muse4_eoec_bf_y, M_bf, y_m, "BucketFree")

    # Also test whether projecting YOUR Muse 2 4-word `canonical_80` trials onto the generalized
    # 20-human clean-EEG tangent subspace V_gen rescues 4-word semantic decoding or confirms the nullspace wall!
    muse_word_prior_check: Dict[str, object] = {}
    X80 = np.asarray(muse_canon_npz["eeg_windows"], dtype=np.float64)[:, :, :4]
    y80 = np.asarray(muse_canon_npz["words"])
    phases80 = np.asarray(muse_canon_npz["phases"])
    if X80 is not None and len(X80) >= 80:
        # Official 40 -> 40 split (`phase == 'train'` -> `phase == 'test'`): raw vs 20-human clean subspace V_gen!
        F80_b, F80_bf = [], []
        for tr in X80:
            tr128 = preprocess_continuous_to_128hz(tr, muse_fs)
            sl = [(0, len(tr128))]
            F80_b.append(extract_band_logspd_windows(tr128, sl, ch4)[0])
            F80_bf.append(extract_bucket_free_continuous_features(tr128, sl, ch4)[0])
        F80_b = np.stack(F80_b, axis=0)
        F80_bf = np.stack(F80_bf, axis=0)
        classes = sorted(set(str(v) for v in y80.tolist()))
        y_int = np.array([classes.index(str(v)) for v in y80], dtype=int)
        tr_m = np.array([str(p).lower().startswith("train") or str(p).lower().startswith("cal") for p in phases80])
        if tr_m.sum() != 40:
            tr_m = np.arange(len(X80)) < 40

        for tag, F80, tr_pack in (("band5", F80_b, tr_band), ("bucket_free", F80_bf, tr_bf)):
            # Raw 40->40 linear prototype
            Xtr, ytr = F80[tr_m], y_int[tr_m]
            Xte, yte = F80[~tr_m], y_int[~tr_m]
            mu_t, sd_t = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
            Xtr_z, Xte_z = (Xtr - mu_t) / sd_t, (Xte - mu_t) / sd_t

            def _proto_acc(A: np.ndarray, ya: np.ndarray, B: np.ndarray, yb: np.ndarray) -> float:
                P = row_l2_normalize(np.stack([A[ya == c].mean(0) for c in range(len(classes))], axis=0))
                preds = np.argmax(row_l2_normalize(B) @ P.T, axis=1)
                return round(float(np.mean(preds == yb)), 4)

            acc_raw = _proto_acc(Xtr_z, ytr, Xte_z, yte)
            # Project onto generalized 20-human clean-EEG subspace V_gen (denoised!)
            V_g = tr_pack["V_gen"]
            mu_p, sd_p = tr_pack["mu_p"], tr_pack["sd_p"]
            Xtr_g = ((Xtr - Xtr.mean(0, keepdims=True)) - mu_p) / sd_p @ V_g
            Xte_g = ((Xte - Xtr.mean(0, keepdims=True)) - mu_p) / sd_p @ V_g
            acc_den = _proto_acc(Xtr_g, ytr, Xte_g, yte)
            muse_word_prior_check[tag] = {
                "canonical_80_40to40_raw_acc": acc_raw,
                "canonical_80_40to40_20human_prior_denoised_acc": acc_den,
                "chance": 0.25,
            }
            print(f"  [Muse 4-Word Check {tag:11s}] Raw 40->40={acc_raw:.3f} | 20-Human Prior Denoised={acc_den:.3f} (chance=0.250)")

    # Strip numpy arrays before JSON serialization
    for d_tr in (tr_band, tr_bf):
        for k in ("V_gen", "mu_p", "sd_p"):
            d_tr.pop(k, None)

    return {
        "physionet_subjects": len(subjects),
        "muse4_channel_names": [ch_names[i] for i in subsets["muse_4ch"]],
        "h2a_64ch_to_muse4_degradation": degradation_curve,
        "h2b_live_transfer_20humans_to_your_muse2": {
            "eo_vs_ec_band5": tr_band,
            "eo_vs_ec_bucket_free": tr_bf,
            "canonical_80_4word_prior_denoise_check": muse_word_prior_check,
        },
    }


# ---------------------------------------------------------------------------
# 5. Part H2-C: 128-Channel Broderick Naturalistic Continuous Speech EEG
#    (`128ch -> 64ch -> 32ch -> 16ch -> 8ch -> Exact 4 Muse Electrodes`)
# ---------------------------------------------------------------------------
def build_speech_targets_at_step(
    words: List[Tuple[str, float, float]],
    phones: List[Tuple[str, float, float]],
    duration_s: float,
    atlas: PurePhysics50KAtlas,
    step_s: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aligns continuous audiobook word & phoneme events to a uniform `step_s` (4 Hz) timeline:
      - `speech_rate`: continuous word/phoneme onset density (Broderick/Di Liberto TRF target)
      - `Y_sem`: continuous `CC_dirJW_50K` pure-physics semantic trajectory (dim=64)
      - `mask_sem`: boolean mask where content words occurred in the bin
    """
    n_bins = int(np.floor(duration_s / step_s))
    D = atlas.Z_concat.shape[1]
    speech_rate = np.zeros(n_bins, dtype=np.float64)
    Y_sem = np.zeros((n_bins, D), dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.float64)

    for _, t0, _ in phones:
        b = int(t0 / step_s)
        if 0 <= b < n_bins:
            speech_rate[b] += 1.0

    for w, t0, _ in words:
        b = int(t0 / step_s)
        if 0 <= b < n_bins:
            wl = w.lower().strip()
            if wl not in CLOSED_CLASS_STOPWORDS:
                vec = atlas.embed_word(wl)
                if vec is not None:
                    Y_sem[b] += vec
                    counts[b] += 1.0

    mask_sem = counts > 0
    Y_sem[mask_sem] /= counts[mask_sem, None]
    # Smooth speech_rate lightly (0.5s Gaussian kernel) for continuous envelope tracking
    ker = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    speech_rate = np.convolve(speech_rate, ker, mode="same")
    return speech_rate, Y_sem, mask_sem


def eval_broderick_128ch_to_muse4() -> Dict[str, object]:
    print("\n=== [H2-C] 128-Channel Broderick Naturalistic Speech EEG (`ds004408`: 128ch -> 4ch Muse) ===")
    runs_sub1 = list(range(1, 13))  # 12 continuous audiobook runs (~36 min, sub-001)
    runs_sub2 = list(range(1, 7))   # 6 continuous audiobook runs (sub-002, for cross-subject prior!)
    download_broderick_batch("sub-001", runs_sub1)
    download_broderick_batch("sub-002", runs_sub2)

    subsets = nested_channel_subsets_biosemi128()
    atlas = PurePhysics50KAtlas()
    step_s = 0.25  # 4 Hz timeline (250 ms steps)
    step_samp = int(round(step_s * COMMON_FS))  # 32 samples @ 128 Hz

    # Load and preprocess sub-001 (12 runs) & sub-002 (6 runs) continuously to 128 Hz
    # Also downsample broadband [1.0, 15.0] Hz neural voltage (classic Broderick N400/delta-theta cortical tracking!)
    sos_trf = _sos_bandpass(COMMON_FS, 1.0, 15.0, order=4)
    sos_env = _sos_bandpass(COMMON_FS, 1.0, 8.0, order=4)

    def _load_sub_runs(sub: str, r_list: List[int]) -> Dict[int, Dict[str, np.ndarray]]:
        out = {}
        for r in r_list:
            raw = np.fromfile(BROD_DIR / sub / f"{sub}_run-{r:02d}_eeg.eeg", dtype="<f4").reshape(-1, 128)
            X128 = preprocess_continuous_to_128hz(raw, 512.0)
            # Clip extreme eye-blink / electrode spikes (5 MAD Huber-style)
            med = np.median(X128, axis=0, keepdims=True)
            mad = np.median(np.abs(X128 - med), axis=0, keepdims=True) + 1e-6
            X128 = np.clip(X128, med - 8.0 * mad, med + 8.0 * mad)

            words, phones = parse_ds004408_textgrid(BROD_DIR / "stimuli" / f"audio{r:02d}.TextGrid")
            audio_dur = max([t1 for _, _, t1 in words] + [t1 for _, _, t1 in phones])
            eeg_dur = len(X128) / COMMON_FS
            dur_use = min(audio_dur, eeg_dur)
            n_bins = int(np.floor(dur_use / step_s))
            X_trf = _safe_sosfiltfilt(sos_trf, X128[: n_bins * step_samp], axis=0)
            X_env = _safe_sosfiltfilt(sos_env, X128[: n_bins * step_samp], axis=0)
            # Bin to 4 Hz (mean low-freq cortical potential + log band envelope = pure physics!)
            X_trf_4hz = X_trf.reshape(n_bins, step_samp, 128).mean(axis=1)
            X_pow_4hz = np.log(np.mean(X_env.reshape(n_bins, step_samp, 128) ** 2, axis=1) + 1e-8)

            sr, Y_sem, m_sem = build_speech_targets_at_step(words, phones, dur_use, atlas, step_s=step_s)
            out[r] = {
                "X_trf": X_trf_4hz,  # (n_bins, 128)
                "X_pow": X_pow_4hz,  # (n_bins, 128)
                "speech_rate": sr,
                "Y_sem": Y_sem,
                "mask_sem": m_sem,
            }
        return out

    sub1 = _load_sub_runs("sub-001", runs_sub1)
    sub2 = _load_sub_runs("sub-002", runs_sub2)

    # Strictly run-grouped 4-fold CV across sub-001's 12 chapters (9 train -> 3 completely unseen chapters!)
    folds = [runs_sub1[i * 3 : (i + 1) * 3] for i in range(4)]
    lags_trf = (0, 1, 2, 3)  # 0..750 ms post-word causal cortical response lags (N400 peaks at 300-500ms!)

    def _make_lag_feats(X_trf: np.ndarray, X_pow: np.ndarray, ch_idx: np.ndarray) -> np.ndarray:
        A = X_trf[:, ch_idx]
        B = X_pow[:, ch_idx]
        T = len(A)
        cols = []
        for l in lags_trf:
            # Causal response at time t+l to word spoken at time t
            if l == 0:
                cols.append(A)
                cols.append(B)
            else:
                cols.append(np.vstack([A[l:], np.zeros((l, A.shape[1]))]))
                cols.append(np.vstack([B[l:], np.zeros((l, B.shape[1]))]))
        return np.hstack(cols)

    # Fit a cross-subject 4ch clean-EEG subspace prior strictly from sub-002 (completely different human!)
    F_sub2_m4 = np.vstack([_make_lag_feats(sub2[r]["X_trf"], sub2[r]["X_pow"], subsets["muse_4ch"]) for r in runs_sub2])
    mu_s2, sd_s2 = F_sub2_m4.mean(0, keepdims=True), F_sub2_m4.std(0, keepdims=True) + 1e-6
    _, _, Vt_s2 = np.linalg.svd((F_sub2_m4 - mu_s2) / sd_s2, full_matrices=False)
    V_prior_m4 = Vt_s2[:16].T  # Top-16 cross-subject clean-speech EEG subspace at Muse 4ch

    speech_curve: Dict[str, object] = {}
    rng = np.random.default_rng(2026)

    for scale_name, ch_idx in subsets.items():
        # Evaluate BOTH (1) Continuous Speech/Phoneme Rate Tracking and (2) CC_dirJW_50K Semantic Trajectory!
        sr_preds, sr_trues = [], []
        sem_preds_by_r: Dict[int, np.ndarray] = {}
        sem_trues_by_r: Dict[int, np.ndarray] = {}
        sem_ymu_by_r: Dict[int, np.ndarray] = {}

        # Also test cross-subject prior denoised version specifically at muse_4ch
        variants = [("raw", None)]
        if scale_name == "muse_4ch":
            variants.append(("cross_subject_prior_denoised", V_prior_m4))

        scale_out: Dict[str, object] = {"n_channels": int(len(ch_idx))}
        for vname, V_proj in variants:
            sr_preds, sr_trues = [], []
            sem_preds_by_r, sem_trues_by_r, sem_ymu_by_r = {}, {}, {}

            for te_runs in folds:
                tr_runs = [r for r in runs_sub1 if r not in te_runs]
                F_tr = np.vstack([_make_lag_feats(sub1[r]["X_trf"], sub1[r]["X_pow"], ch_idx) for r in tr_runs])
                sr_tr = np.concatenate([sub1[r]["speech_rate"] for r in tr_runs])
                Y_tr_all = np.vstack([sub1[r]["Y_sem"] for r in tr_runs])
                m_tr_all = np.concatenate([sub1[r]["mask_sem"] for r in tr_runs])

                mu_f = F_tr.mean(0, keepdims=True)
                sd_f = F_tr.std(0, keepdims=True) + 1e-6
                F_tr_z = (F_tr - mu_f) / sd_f
                if V_proj is not None:
                    F_tr_z = F_tr_z @ V_proj

                # 1. Closed-form GCV ridge for continuous speech/phoneme rate tracking
                sr_mu = float(sr_tr.mean())
                XtX = F_tr_z.T @ F_tr_z
                ev, U = np.linalg.eigh(XtX)
                ev = np.maximum(ev, 0.0)
                rhs_sr = U.T @ (F_tr_z.T @ (sr_tr - sr_mu))
                best_a_sr, best_g = 1e3, np.inf
                yn2 = float(np.sum((sr_tr - sr_mu) ** 2))
                for a in np.geomspace(1e1, 1e6, 17):
                    c = 2.0 / (ev + a) - ev / ((ev + a) ** 2)
                    rss = max(yn2 - float(np.sum((rhs_sr ** 2) * c)), 1e-12)
                    df = float(np.sum(ev / (ev + a)))
                    den = max(1.0 - df / float(len(sr_tr)), 1e-5)
                    if rss / (den * den) < best_g:
                        best_g, best_a_sr = rss / (den * den), float(a)
                w_sr = U @ ((1.0 / (ev + best_a_sr)) * rhs_sr)

                # 2. Closed-form GCV ridge for continuous CC_dirJW_50K semantic trajectory
                F_sem_tr = F_tr_z[m_tr_all]
                Y_sem_tr = Y_tr_all[m_tr_all]
                y_mu = Y_sem_tr.mean(0, keepdims=True)
                Y_sem_c = Y_sem_tr - y_mu
                XtX_s = F_sem_tr.T @ F_sem_tr
                ev_s, U_s = np.linalg.eigh(XtX_s)
                ev_s = np.maximum(ev_s, 0.0)
                rhs_s = U_s.T @ (F_sem_tr.T @ Y_sem_c)
                best_a_s, best_gs = 1e4, np.inf
                yn2_s = float(np.sum(Y_sem_c * Y_sem_c))
                s_proj = np.sum(rhs_s * rhs_s, axis=1)
                for a in np.geomspace(1e1, 1e7, 19):
                    c = 2.0 / (ev_s + a) - ev_s / ((ev_s + a) ** 2)
                    rss = max(yn2_s - float(np.sum(s_proj * c)), 1e-12)
                    df = float(np.sum(ev_s / (ev_s + a)))
                    den = max(1.0 - df / float(len(F_sem_tr)), 1e-5)
                    if rss / (den * den) < best_gs:
                        best_gs, best_a_s = rss / (den * den), float(a)
                W_sem = U_s @ ((1.0 / (ev_s + best_a_s))[:, None] * rhs_s)

                for r in te_runs:
                    F_te = _make_lag_feats(sub1[r]["X_trf"], sub1[r]["X_pow"], ch_idx)
                    F_te_z = (F_te - mu_f) / sd_f
                    if V_proj is not None:
                        F_te_z = F_te_z @ V_proj
                    sr_preds.append(F_te_z @ w_sr + sr_mu)
                    sr_trues.append(sub1[r]["speech_rate"])

                    m_r = sub1[r]["mask_sem"]
                    sem_preds_by_r[r] = F_te_z[m_r] @ W_sem + y_mu
                    sem_trues_by_r[r] = sub1[r]["Y_sem"][m_r]
                    sem_ymu_by_r[r] = y_mu.ravel()

            # Within-run circular-shift null (1,000 draws) for Speech-Rate Tracking
            Ps = [(p - p.mean()) / (p.std() + 1e-12) for p in sr_preds]
            Ts = [(t - t.mean()) / (t.std() + 1e-12) for t in sr_trues]
            tot_n = sum(len(t) for t in Ts)
            obs_sr = sum(float(np.dot(p, t)) for p, t in zip(Ps, Ts)) / float(tot_n)
            sh_sums = []
            for p, t in zip(Ps, Ts):
                vr = np.arange(20, len(t) - 20, 4)  # >= 5 sec circular shifts!
                sh_sums.append(np.array([float(np.dot(p, np.roll(t, int(s)))) for s in vr], dtype=np.float64))
            nulls = np.zeros(1000, dtype=np.float64)
            for ss in sh_sums:
                nulls += ss[rng.integers(0, len(ss), size=1000)]
            nulls /= float(tot_n)
            p_sr = float((1 + int(np.sum(nulls >= obs_sr))) / 1001.0)
            z_sr = float((obs_sr - float(nulls.mean())) / (float(nulls.std()) + 1e-12))

            # Within-run circular-shift null (1,000 draws) & 20s segment 2-way ID for CC_dirJW_50K Semantics!
            As, Bs, sh_sem = [], [], []
            tot_sem = 0
            P_segs, G_segs = [], []
            for r in runs_sub1:
                mu = sem_ymu_by_r[r][None, :]
                A = sem_preds_by_r[r] - mu
                B = sem_trues_by_r[r] - mu
                A = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
                B = B / (np.linalg.norm(B, axis=1, keepdims=True) + EPS)
                As.append(A)
                Bs.append(B)
                tot_sem += len(B)
                vr = np.arange(15, max(16, len(B) - 15), 2)
                sh_sem.append(np.array([float(np.sum(A * np.roll(B, int(s), axis=0))) for s in vr], dtype=np.float64))
                # Non-overlapping 20-content-bin (~15-20s) semantic trajectory segments
                seg_l = 20
                for k in range(len(B) // seg_l):
                    ps = A[k * seg_l : (k + 1) * seg_l].mean(0)
                    gs = B[k * seg_l : (k + 1) * seg_l].mean(0)
                    P_segs.append(ps / (np.linalg.norm(ps) + EPS))
                    G_segs.append(gs / (np.linalg.norm(gs) + EPS))

            obs_sem = sum(float(np.sum(A * B)) for A, B in zip(As, Bs)) / float(tot_sem)
            nulls_s = np.zeros(1000, dtype=np.float64)
            for ss in sh_sem:
                nulls_s += ss[rng.integers(0, len(ss), size=1000)]
            nulls_s /= float(tot_sem)
            p_sem = float((1 + int(np.sum(nulls_s >= obs_sem))) / 1001.0)
            z_sem = float((obs_sem - float(nulls_s.mean())) / (float(nulls_s.std()) + 1e-12))

            P_sm = np.stack(P_segs, axis=0)
            G_sm = np.stack(G_segs, axis=0)
            S_sm = P_sm @ G_sm.T
            n_sm = len(P_sm)
            acc2_sem = float(np.sum(np.diag(S_sm)[:, None] > S_sm)) / float(n_sm * (n_sm - 1))

            scale_out[vname] = {
                "speech_phoneme_rate_tracking": {
                    "pearson_r": round(obs_sr, 5),
                    "circ_z": round(z_sr, 3),
                    "circ_p": round(p_sr, 5),
                    "n_bins": int(tot_n),
                },
                "semantic_cc50k_trajectory": {
                    "content_bin_ccos": round(obs_sem, 5),
                    "circ_z": round(z_sem, 3),
                    "circ_p": round(p_sem, 5),
                    "seg_2way_acc": round(acc2_sem, 4),
                    "n_segments": int(n_sm),
                },
            }
            print(
                f"  [{scale_name:8s} {vname:28s}] Speech/Phoneme r={obs_sr:.4f} (z={z_sr:5.2f}, p={p_sr:.4f}) | "
                f"CC50K Sem ccos={obs_sem:.4f} (z={z_sem:5.2f}, p={p_sem:.4f}, 2way={acc2_sem:.3f})"
            )
        speech_curve[scale_name] = scale_out

    return {
        "dataset": "OpenNeuro ds004408 (Broderick/Di Liberto/Lalor, 128ch BioSemi ActiveTwo, The Old Man and the Sea)",
        "sub1_runs": len(runs_sub1),
        "sub2_prior_runs": len(runs_sub2),
        "muse4_biosemi_channels": ["D24 (TP7/TP9)", "C30 (AF7)", "C8 (AF8)", "B14 (TP8/TP10)"],
        "h2c_128ch_to_muse4_speech_and_semantics": speech_curve,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT H2] High-Density EEG (64ch + 128ch) -> Exact 4 Muse Electrodes & Live Transfer ===")
    res_ab = run_h2a_and_h2b_physionet_and_live_muse()
    res_c = eval_broderick_128ch_to_muse4()

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shared_fs_hz": COMMON_FS,
        "evaluation_invariants": {
            "h2a_cv": "strict_5fold_cross_subject_unseen_humans",
            "h2b_transfer": "zero_muse_training_data_for_zero_shot_20_physionet_humans_only",
            "h2c_cv": "strict_4fold_run_grouped_unseen_audiobook_chapters_plus_within_run_circular_shift",
        },
        **res_ab,
        **res_c,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()

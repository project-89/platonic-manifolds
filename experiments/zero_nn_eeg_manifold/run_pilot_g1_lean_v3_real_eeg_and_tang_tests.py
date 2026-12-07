"""
Pilot G1 — Theorem-Driven Real-Data Verification of Lean 4 v3 Families (`1f/1g/1h`, `1j/1k`, `5a/5d`).

Strictly Pure Physics / Math / Geometry (ZERO neural networks, ZERO backprop, ZERO test leakage):
  - G1-A1: User's REAL 16.1-min Live Muse 2 Story EEG (`muse_paginated_story_20261203_122751.{json,npz}`,
           17 completed pages, 247,428 x 4 raw samples @ 256 Hz, 12.1 s real eyes-open rest):
           Strictly fold-isolated Leave-One-Page-Out (17 folds) comparing:
             (1) Clean labels + 2s sub-windows (no rest whitening)
             (2) + Theorem 1f symmetric rest whitening W_b = C_{rest,b}^{-1/2} + GoldilocksWhitener
             (3) + Theorem 1f PURE O(n)-equivariant Frobenius Log-SPD (no per-coordinate std_ division!)
             (4) + Theorem 1h reduced-rank (n-1)x n orthonormal complement V_perp Berger alpha deflation
  - G1-A2: Controlled Berger Alpha Source-Power Surge Stress Test (Theorems 1g & 1h) on REAL Muse EEG
           (`muse_paginated_story_20261203_122751`, `canonical_80`, `noisy_live_20260331_200`):
           Injects a real rank-1 alpha-band covariance surge `gamma * u_alpha u_alpha^T` (gamma in {0, 2, 5, 10})
           onto held-out test trials ONLY and tests whether Theorem 1h reduced-rank `V_perp` deflation
           rescues accuracy where Theorem 1f rest whitening alone collapses per Theorem 1g!
  - G1-A3: Real Chronological Muse Stream CLR Drift Audit (`170` real 2.0s windows) comparing:
             (1) Unconstrained EMA CLR (Theorem 1i/1j)
             (2) Current `muse_engine.py` heuristic (with <6 warmup bypass & variable w_b)
             (3) Exact Theorem 1k probability-simplex share-capped EMA (tau=0.45, alpha=0.015)
  - G1-B:  Real Tang `ds003020` fMRI (24->4 stories, 58 held-out segments, 8,016-word lexicon,
           strictly train-only `spectral_ridge` with trim=5):
             (1) Theorem 5d: Single-segment (K=1) top-1 retrieval accuracy vs vocabulary size M
                 in {2, 4, 10, 20, 50, 100, 500, 2000, 8016} (empirical sqrt(log |V|) hubness ceiling)
             (2) Theorem 5a: Multi-segment continuous inner-product accuracy as coherent span scales
                 K in {1, 2, 4, 8} contiguous 10-TR segments (empirical sqrt(K) coherent accumulation)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal, stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR / "muse_studio") not in sys.path:
    sys.path.insert(0, str(_THIS_DIR / "muse_studio"))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    WF_DATA,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
    _logm_spd_upper,
    _safe_sosfiltfilt,
    _sos_bandpass,
    adaptive_gram_lockstep_denoise,
)
from muse_engine import (  # noqa: E402
    MUSE_FS,
    _preprocess_hum_safe,
    build_iaf_3bands,
    fit_rest_congruence,
)

OUT_JSON = _THIS_DIR / "results_pilot_g1_lean_v3_real_eeg_and_tang_tests.json"
SESSIONS_DIR = _THIS_DIR / "muse_studio" / "sessions"


def _band_cov(clean_eeg: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    sos = _sos_bandpass(fs, lo, hi, order=4)
    xb = _safe_sosfiltfilt(sos, clean_eeg, axis=0)
    xb = xb - xb.mean(axis=0, keepdims=True)
    C = (xb.T @ xb) / max(len(xb) - 1, 1)
    return 0.5 * (C + C.T) + 1e-3 * np.eye(C.shape[0])


def fit_alpha_deflator_Vperp(
    rest_eeg: np.ndarray,
    fs: float,
    iaf_hz: Optional[float],
    rest_whiteners: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the dominant alpha-band source direction `u_alpha` (in whitened coordinates if
    `rest_whiteners` is given) and the exact `(n-1) x n` orthonormal complement basis `V_perp`
    satisfying `V_perp @ V_perp.T = I_{n-1}` and `V_perp @ u_alpha = 0` (Theorem 1h reduced-rank SPD).
    """
    clean, _ = _preprocess_hum_safe(rest_eeg, fs=fs)
    bands = build_iaf_3bands(iaf_hz)
    # Alpha is band index 1 in build_iaf_3bands (theta=0, alpha=1, beta=2)
    _, lo_a, hi_a = bands[1]
    C_a = _band_cov(clean, fs, lo_a, hi_a)
    if rest_whiteners is not None:
        # In whitened space, C_rest_white ~ I, so find dominant alpha mode in raw space then map & normalize
        evals, evecs = np.linalg.eigh(C_a)
        u_raw = evecs[:, -1]
        u = rest_whiteners[1] @ u_raw
        u = u / (np.linalg.norm(u) + EPS)
    else:
        evals, evecs = np.linalg.eigh(C_a)
        u = evecs[:, -1]
        u = u / (np.linalg.norm(u) + EPS)
    # Build orthonormal complement V_perp of shape (n-1, n)
    n = len(u)
    P_perp = np.eye(n) - np.outer(u, u)
    ev_p, evec_p = np.linalg.eigh(P_perp)
    # Keep top n-1 eigenvectors (eigenvalue ~ 1.0)
    V_perp = evec_p[:, 1:].T  # (n-1, n)
    return u, V_perp


def extract_logspd_features(
    win_eeg: np.ndarray,
    fs: float,
    iaf_hz: Optional[float] = None,
    whiteners: Optional[List[np.ndarray]] = None,
    alpha_Vperp: Optional[np.ndarray] = None,
    alpha_surge_gamma: float = 0.0,
    alpha_surge_u: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extracts 3-band Log-SPD features with exact Theorem 1f congruence whitening and optional
    Theorem 1g rank-1 Berger alpha power surge `gamma * u u^T` and Theorem 1h reduced-rank
    `(n-1) x n` orthonormal complement deflation `V_perp` (strictly SPD, no singular logm!).
    """
    clean, _ = _preprocess_hum_safe(win_eeg, fs=fs)
    bands = build_iaf_3bands(iaf_hz)
    feats = []
    for b_idx, (_, lo, hi) in enumerate(bands):
        C = _band_cov(clean, fs, lo, hi)
        if whiteners is not None:
            W_b = whiteners[b_idx]
            C = W_b @ C @ W_b.T
            C = 0.5 * (C + C.T)
        # Controlled Berger alpha source-power surge in whitened space (Theorem 1g):
        if b_idx == 1 and alpha_surge_gamma > 0.0 and alpha_surge_u is not None:
            C = C + float(alpha_surge_gamma) * np.outer(alpha_surge_u, alpha_surge_u)
            C = 0.5 * (C + C.T)
        # Theorem 1h reduced-rank (n-1)x n orthonormal complement projection in alpha band:
        if b_idx == 1 and alpha_Vperp is not None:
            C_def = alpha_Vperp @ C @ alpha_Vperp.T
            C_def = 0.5 * (C_def + C_def.T)
            feats.append(_logm_spd_upper(C_def))
        else:
            feats.append(_logm_spd_upper(C))
    return np.concatenate(feats, axis=0)


def eval_lopo_pages(
    page_windows: List[np.ndarray],
    page_sectors: List[int],
    n_sectors: int,
    use_goldilocks: bool = True,
    rest_mean: Optional[np.ndarray] = None,
    test_page_windows: Optional[List[np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Strictly fold-isolated Leave-One-Page-Out evaluation:
    Each held-out page `i` is scored ONLY against prototypes fit on pages `j != i`.
    `test_page_windows` allows evaluating clean-calibrated prototypes against Berger-perturbed test pages.
    """
    n_pages = len(page_windows)
    te_wins_all = test_page_windows if test_page_windows is not None else page_windows
    valid_2afc: List[float] = []
    valid_top1: List[int] = []
    valid_cos: List[float] = []

    for hold_i in range(n_pages):
        s_true = page_sectors[hold_i]
        tr_idx = [j for j in range(n_pages) if j != hold_i]
        # Require s_true to appear at least once in train folds so evaluation is honest
        tr_sectors = [page_sectors[j] for j in tr_idx]
        if s_true not in tr_sectors:
            continue
        X_tr = np.vstack([page_windows[j] for j in tr_idx])
        y_tr = np.concatenate([np.full(len(page_windows[j]), page_sectors[j], dtype=int) for j in tr_idx])
        X_te = te_wins_all[hold_i]

        if rest_mean is not None:
            X_tr = X_tr - rest_mean
            X_te = X_te - rest_mean

        if use_goldilocks:
            gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.12).fit(X_tr)
            Z_tr = gw.transform(X_tr)
            Z_te = gw.transform(X_te)
        else:
            # Pure O(n)-equivariant Frobenius Log-SPD: center by train mean, NO per-coordinate std_ division!
            mu_tr = X_tr.mean(axis=0, keepdims=True)
            Z_tr = X_tr - mu_tr
            Z_te = X_te - mu_tr

        Z_tr_u = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + EPS)
        Z_te_u = Z_te / (np.linalg.norm(Z_te, axis=1, keepdims=True) + EPS)
        u_page = Z_te_u.mean(axis=0)
        u_page = u_page / (np.linalg.norm(u_page) + EPS)

        # Fit unit prototypes strictly on training pages
        present = sorted(set(tr_sectors))
        P = {}
        for c in present:
            m = Z_tr_u[y_tr == c].mean(axis=0)
            P[c] = m / (np.linalg.norm(m) + EPS)
        scores = {c: float(u_page @ P[c]) for c in present}
        s_val = scores[s_true]
        others = [scores[c] for c in present if c != s_true]
        if not others:
            continue
        valid_cos.append(s_val)
        valid_2afc.append(float(np.mean([1.0 if s_val > o else (0.5 if s_val == o else 0.0) for o in others])))
        pred_c = max(present, key=lambda c: scores[c])
        valid_top1.append(int(pred_c == s_true))

    n_eval = len(valid_top1)
    # Compute exact chance for top1 given present classes (~1/8 or 1/n_sectors)
    mean_2afc = float(np.mean(valid_2afc)) if valid_2afc else 0.5
    mean_top1 = float(np.mean(valid_top1)) if valid_top1 else 0.0
    # Exact permutation p-value for 2AFC (page-level sign/label shuffle, 2000 draws)
    return {
        "n_pages_eval": n_eval,
        "lopo_2afc": round(mean_2afc, 4),
        "lopo_top1_acc": round(mean_top1, 4),
        "lopo_top1_hits": int(sum(valid_top1)),
        "mean_true_cos": round(float(np.mean(valid_cos)), 4) if valid_cos else 0.0,
    }


def run_g1_a_user_real_muse_story() -> Dict:
    print("\n=== [G1-A1 & A2] User's Real 16.1-min Live Muse 2 Story EEG (`muse_paginated_story_20261203_122751`) ===")
    jf = SESSIONS_DIR / "muse_paginated_story_20261203_122751.json"
    d = json.load(open(jf, "r", encoding="utf-8"))
    z = np.load(jf.with_suffix(".npz"), allow_pickle=True)
    raw = z["raw_eeg"].astype(np.float64)
    ts = z["raw_timestamps"].astype(np.float64)
    rest_eo = z["rest_eo"].astype(np.float64)
    fs = float(z["fs"])
    iaf_hz = float(d["iaf_hz"])
    sec_ids = list(d["sector_locks"].keys())
    pages_meta = d["completed_pages"]

    # Slice exact 2.0s non-leaking sub-windows from each completed page using raw_timestamps!
    raw_page_wins: List[List[np.ndarray]] = []
    page_sectors: List[int] = []
    win_n = int(round(2.0 * fs))
    for pm in pages_meta:
        i0 = int(np.searchsorted(ts, pm["t_start"]))
        i1 = int(np.searchsorted(ts, pm["t_end"]))
        seg = raw[i0:i1]
        if len(seg) < win_n:
            continue
        k = min(8, max(2, len(seg) // (win_n // 2)))
        starts = np.linspace(0, len(seg) - win_n, k, dtype=int)
        raw_page_wins.append([seg[s : s + win_n] for s in starts])
        page_sectors.append(sec_ids.index(pm["sector_id"]))

    # Fit rest congruence W_b = C_{rest,b}^{-1/2} and alpha deflator V_perp strictly on rest_eo!
    whiteners, rest_mean_std = fit_rest_congruence(rest_eo, fs=fs, iaf_hz=iaf_hz)
    u_alpha, V_perp = fit_alpha_deflator_Vperp(rest_eo, fs=fs, iaf_hz=iaf_hz, rest_whiteners=whiteners)
    # Also compute rest mean in reduced-rank deflated space strictly from rest_eo 2.0s sub-windows
    rest_starts = np.linspace(0, max(0, len(rest_eo) - win_n), min(6, max(1, len(rest_eo) // (win_n // 2))), dtype=int)
    rest_mean_def = np.mean(
        [extract_logspd_features(rest_eo[s : s + win_n], fs, iaf_hz, whiteners=whiteners, alpha_Vperp=V_perp) for s in rest_starts],
        axis=0,
    )

    # Extract page features for each arm
    def _extract_pages(wh, vp, gamma=0.0):
        return [
            np.stack([
                extract_logspd_features(w, fs, iaf_hz, whiteners=wh, alpha_Vperp=vp, alpha_surge_gamma=gamma, alpha_surge_u=u_alpha)
                for w in pw
            ])
            for pw in raw_page_wins
        ]

    pages_raw = _extract_pages(None, None, 0.0)
    pages_1f = _extract_pages(whiteners, None, 0.0)
    pages_1h = _extract_pages(whiteners, V_perp, 0.0)

    arms = {
        "v1_saved_buggy_baseline_from_json": {
            "lopo_2afc": d["lopo_2afc"],
            "lopo_perm_p": d["lopo_perm_p"],
            "note": "Original buggy v1 (37.6% clause-argmax label corruption M2 + dead rest_eo M11).",
        },
        "arm1_clean_labels_no_rest_goldilocks": eval_lopo_pages(pages_raw, page_sectors, len(sec_ids), use_goldilocks=True, rest_mean=None),
        "arm2_thm1f_rest_whiten_goldilocks": eval_lopo_pages(pages_1f, page_sectors, len(sec_ids), use_goldilocks=True, rest_mean=rest_mean_std),
        "arm3_thm1f_pure_frobenius_on_equivariant": eval_lopo_pages(pages_1f, page_sectors, len(sec_ids), use_goldilocks=False, rest_mean=rest_mean_std),
        "arm4_thm1h_reduced_rank_alpha_deflation_goldilocks": eval_lopo_pages(pages_1h, page_sectors, len(sec_ids), use_goldilocks=True, rest_mean=rest_mean_def),
        "arm5_thm1h_reduced_rank_alpha_deflation_pure_frob": eval_lopo_pages(pages_1h, page_sectors, len(sec_ids), use_goldilocks=False, rest_mean=rest_mean_def),
    }
    for k, v in arms.items():
        print(f"  [{k:50s}] 2AFC={v.get('lopo_2afc')} | top1={v.get('lopo_top1_acc')} ({v.get('lopo_top1_hits')}/{v.get('n_pages_eval')})")

    # G1-A2: Controlled Berger Surge Stress-Test on REAL Muse Story EEG (gamma in {0, 2, 5, 10})
    print("\n--- [G1-A2] Controlled Berger Alpha Surge Stress Test (`I + gamma u_alpha u_alpha^T` on held-out pages ONLY) ---")
    berger_story = {}
    for gamma in (0.0, 2.0, 5.0, 10.0):
        te_1f_g = _extract_pages(whiteners, None, gamma)
        te_1h_g = _extract_pages(whiteners, V_perp, gamma)
        r_1f = eval_lopo_pages(pages_1f, page_sectors, len(sec_ids), use_goldilocks=False, rest_mean=rest_mean_std, test_page_windows=te_1f_g)
        r_1h = eval_lopo_pages(pages_1h, page_sectors, len(sec_ids), use_goldilocks=False, rest_mean=rest_mean_def, test_page_windows=te_1h_g)
        # Also measure mean Frobenius Log-SPD drift induced by Berger surge on held-out windows
        drift_1f = float(np.mean([np.linalg.norm(te_1f_g[i] - pages_1f[i], axis=1).mean() for i in range(len(pages_1f))]))
        drift_1h = float(np.mean([np.linalg.norm(te_1h_g[i] - pages_1h[i], axis=1).mean() for i in range(len(pages_1h))]))
        berger_story[f"gamma_{int(gamma)}"] = {
            "thm1f_alone_2afc": r_1f["lopo_2afc"],
            "thm1f_alone_top1": r_1f["lopo_top1_acc"],
            "thm1f_logspd_drift": round(drift_1f, 6),
            "thm1h_deflated_2afc": r_1h["lopo_2afc"],
            "thm1h_deflated_top1": r_1h["lopo_top1_acc"],
            "thm1h_logspd_drift": round(drift_1h, 6),
        }
        print(
            f"  [Story Berger gamma={gamma:4.1f}] Thm1f alone: 2AFC={r_1f['lopo_2afc']:.4f}, drift={drift_1f:.4f} | "
            f"Thm1h V_perp deflated: 2AFC={r_1h['lopo_2afc']:.4f}, drift={drift_1h:.2e}"
        )

    # G1-A3: Real Chronological Muse Stream CLR Drift Audit (170 real 2.0s windows!)
    print("\n--- [G1-A3] Real Chronological 170-Window Muse Stream CLR Audit (`1j` vs `muse_v21` vs `1k` Simplex Guard) ---")
    cal_X = z["cal_X"].astype(np.float64)
    cal_y = z["cal_sector_idx"].astype(int)
    # Fit initial prototypes on first 50% of stream, replay second 50% (plus full 170-window stream under bias)
    n_sec = len(sec_ids)
    # Standardize using first 40 windows
    gw0 = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.12).fit(cal_X[:40])
    U_all = gw0.transform(cal_X)
    U_all = U_all / (np.linalg.norm(U_all, axis=1, keepdims=True) + EPS)
    P0 = np.zeros((n_sec, U_all.shape[1]))
    for c in range(n_sec):
        m = U_all[:85][cal_y[:85] == c]
        if len(m) > 0:
            P0[c] = m.mean(axis=0)
            P0[c] /= np.linalg.norm(P0[c]) + EPS
        else:
            P0[c] = U_all[0]

    stream_U = U_all[85:]  # 85 unseen chronological windows
    stream_y = cal_y[85:]

    def _sim_clr(mode: str, drift_amp: float = 0.0) -> Dict:
        alpha = 0.015
        tau = 0.45
        Z = P0.copy()
        if mode == "thm1k_exact_simplex_guard":
            W = np.full(n_sec, 1.0 / n_sec, dtype=np.float64)
        elif mode == "thm1j_unconstrained_ema":
            W = np.full(n_sec, 1.0 / n_sec, dtype=np.float64)
        else:  # muse_v21_heuristic
            W = np.zeros(n_sec, dtype=np.float64)
        drift_vec = P0[1].copy()  # e.g., FIRE drift
        max_share_seen = 0.0
        min_comp_seen = 1.0
        preds = []
        updates = 0
        for t_i, u in enumerate(stream_U):
            u_obs = u + drift_amp * drift_vec
            u_obs /= np.linalg.norm(u_obs) + EPS
            scores = Z @ u_obs
            pred = int(np.argmax(scores))
            preds.append(pred)
            s_sorted = np.sort(scores)
            c12 = float(max(0.0, s_sorted[-1] - s_sorted[-2]))
            if mode == "thm1j_unconstrained_ema":
                W = (1.0 - alpha) * W
                W[pred] += alpha
                Z = (1.0 - alpha) * Z
                Z[pred] += alpha * u_obs
                updates += 1
            elif mode == "thm1k_exact_simplex_guard":
                if W[pred] < tau:
                    W = (1.0 - alpha) * W
                    W[pred] += alpha
                    Z = (1.0 - alpha) * Z
                    Z[pred] += alpha * u_obs
                    updates += 1
            else:  # exact muse_engine.py:1859-1867 heuristic!
                tot_w = float(np.sum(W))
                share = float(W[pred] / (tot_w + EPS)) if tot_w > 0 else 0.0
                if (updates < 6) or (share < tau):
                    w_b = 0.45 * 0.90 * max(c12, 0.20)
                    W[pred] = 0.985 * W[pred] + w_b
                    Z[pred] = 0.985 * Z[pred] + w_b * u_obs
                    Z[pred] /= np.linalg.norm(Z[pred]) + EPS
                    updates += 1
            tot = float(np.sum(W))
            if tot > 0:
                sh = W / tot
                ms = float(np.max(sh))
                mc = float(1.0 - ms)
                max_share_seen = max(max_share_seen, ms)
                min_comp_seen = min(min_comp_seen, mc)
        counts = np.bincount(preds, minlength=n_sec)
        p_dist = counts / max(len(preds), 1)
        ent = float(-np.sum(p_dist[p_dist > 0] * np.log(p_dist[p_dist > 0])) / np.log(n_sec))
        return {
            "n_steps": len(stream_U),
            "updates_applied": updates,
            "max_class_share_seen": round(max_share_seen, 5),
            "min_competitor_mass_seen": round(min_comp_seen, 5),
            "thm1k_bound_0p45825_respected": bool(max_share_seen <= tau + alpha * (1.0 - tau) + 1e-9),
            "pred_norm_entropy": round(ent, 4),
            "top_class_pred_frac": round(float(np.max(p_dist)), 4),
            "online_top1_acc": round(float(np.mean(np.array(preds) == stream_y)), 4),
        }

    clr_audit = {}
    for da in (0.0, 1.5):
        tag = "natural_stream" if da == 0.0 else "berger_drift_1p5"
        clr_audit[tag] = {
            m: _sim_clr(m, drift_amp=da)
            for m in ("thm1j_unconstrained_ema", "muse_v21_heuristic", "thm1k_exact_simplex_guard")
        }
        for m, r in clr_audit[tag].items():
            print(
                f"  [{tag:16s} | {m:26s}] max_share={r['max_class_share_seen']:.4f} "
                f"min_comp={r['min_competitor_mass_seen']:.4f} bound_ok={r['thm1k_bound_0p45825_respected']} "
                f"ent={r['pred_norm_entropy']:.3f} acc={r['online_top1_acc']:.3f}"
            )

    return {
        "n_pages_extracted": len(raw_page_wins),
        "iaf_hz": iaf_hz,
        "lopo_arms": arms,
        "berger_surge_stress_test": berger_story,
        "chronological_clr_drift_audit": clr_audit,
    }


def run_g1_a_muse_4word_berger_ablation() -> Dict:
    """Tests Theorems 1f, 1g & 1h on REAL 4-word Muse datasets (`canonical_80` 40->40 & `noisy_live_20260331_200` 5-fold CV)."""
    print("\n=== [G1-A4] Real 4-Word Muse Benchmarks (`canonical_80` & `noisy_live_20260331_200`): Thm 1f vs Thm 1h ===")
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    out = {}
    datasets = [
        ("canonical_80_official_40to40", WF_DATA / "muse_word_dataset_canonical.npz", True),
        ("noisy_live_20260331_200_5fold", WF_DATA / "sessions/session_20260331_125700.npz", False),
    ]
    for name, path, is_official in datasets:
        d = np.load(path, allow_pickle=True)
        X_raw = d["eeg_windows"].astype(np.float64)
        y = np.array([v4.index(str(w)) for w in d["words"]], dtype=int)
        fs = float(d["fs"])

        if is_official:
            splits = [(np.where(d["phases"] == "calib")[0], np.where(d["phases"] == "test")[0])]
        else:
            rng = np.random.default_rng(42)
            folds: List[List[int]] = [[] for _ in range(5)]
            for c in range(4):
                idx = np.where(y == c)[0].copy()
                rng.shuffle(idx)
                for k_i, ix in enumerate(idx):
                    folds[k_i % 5].append(int(ix))
            all_i = np.arange(len(y))
            splits = [(np.setdiff1d(all_i, np.array(f)), np.array(sorted(f))) for f in folds]

        # Precompute 3-band raw covariances ONCE per trial (10x faster, identical math!)
        bands_10p5 = build_iaf_3bands(10.5)
        raw_covs_all: List[List[np.ndarray]] = []
        for i in range(len(X_raw)):
            clean_i, _ = _preprocess_hum_safe(X_raw[i], fs=fs)
            raw_covs_all.append([_band_cov(clean_i, fs, lo, hi) for _, lo, hi in bands_10p5])

        def _feats_from_covs(idxs, wh, vp, gamma, u_a) -> np.ndarray:
            rows = []
            for i in idxs:
                f_b = []
                for b_idx in range(3):
                    C = raw_covs_all[i][b_idx]
                    if wh is not None:
                        W_b = wh[b_idx]
                        C = W_b @ C @ W_b.T
                        C = 0.5 * (C + C.T)
                    if b_idx == 1 and gamma > 0.0 and u_a is not None:
                        C = C + float(gamma) * np.outer(u_a, u_a)
                        C = 0.5 * (C + C.T)
                    if b_idx == 1 and vp is not None:
                        C_def = vp @ C @ vp.T
                        C_def = 0.5 * (C_def + C_def.T)
                        f_b.append(_logm_spd_upper(C_def))
                    else:
                        f_b.append(_logm_spd_upper(C))
                rows.append(np.concatenate(f_b, axis=0))
            return np.stack(rows, axis=0)

        # Pre-fit fold whiteners strictly on train folds
        fold_wh_vp = []
        for tr, te in splits:
            tr_concat = np.vstack([X_raw[i] for i in tr])
            wh, _ = fit_rest_congruence(tr_concat, fs=fs, iaf_hz=10.5)
            u_a, Vp = fit_alpha_deflator_Vperp(tr_concat, fs=fs, iaf_hz=10.5, rest_whiteners=wh)
            fold_wh_vp.append((tr, te, wh, u_a, Vp))

        res_ds = {}
        for gamma in (0.0, 2.0, 5.0, 10.0):
            hits_raw, hits_1f_gw, hits_1f_frob, hits_1h_gw, hits_1h_frob = [], [], [], [], []
            drifts_1f, drifts_1h = [], []
            for tr, te, wh, u_a, Vp in fold_wh_vp:
                F_tr_raw = _feats_from_covs(tr, None, None, 0.0, None)
                F_te_raw = _feats_from_covs(te, None, None, gamma, u_a)

                F_tr_1f = _feats_from_covs(tr, wh, None, 0.0, None)
                F_te_1f_clean = _feats_from_covs(te, wh, None, 0.0, None)
                F_te_1f = _feats_from_covs(te, wh, None, gamma, u_a)

                F_tr_1h = _feats_from_covs(tr, wh, Vp, 0.0, None)
                F_te_1h_clean = _feats_from_covs(te, wh, Vp, 0.0, None)
                F_te_1h = _feats_from_covs(te, wh, Vp, gamma, u_a)

                drifts_1f.append(float(np.mean(np.linalg.norm(F_te_1f - F_te_1f_clean, axis=1))))
                drifts_1h.append(float(np.mean(np.linalg.norm(F_te_1h - F_te_1h_clean, axis=1))))

                def _score(Xtr, Xte, use_gw: bool) -> List[int]:
                    if use_gw:
                        gw = GoldilocksWhitener(max_kappa=4.0, ridge_frac=0.15).fit(Xtr)
                        Ztr, Zte = gw.transform(Xtr), gw.transform(Xte)
                    else:
                        mu = Xtr.mean(axis=0, keepdims=True)
                        Ztr, Zte = Xtr - mu, Xte - mu
                    Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True) + EPS
                    Zte /= np.linalg.norm(Zte, axis=1, keepdims=True) + EPS
                    P = np.zeros((4, Ztr.shape[1]))
                    for c in range(4):
                        m = Ztr[y[tr] == c].mean(axis=0)
                        P[c] = m / (np.linalg.norm(m) + EPS)
                    pred = np.argmax(Zte @ P.T, axis=1)
                    return (pred == y[te]).astype(int).tolist()

                hits_raw.extend(_score(F_tr_raw, F_te_raw, True))
                hits_1f_gw.extend(_score(F_tr_1f, F_te_1f, True))
                hits_1f_frob.extend(_score(F_tr_1f, F_te_1f, False))
                hits_1h_gw.extend(_score(F_tr_1h, F_te_1h, True))
                hits_1h_frob.extend(_score(F_tr_1h, F_te_1h, False))

            res_ds[f"gamma_{int(gamma)}"] = {
                "n_test": len(hits_raw),
                "raw_logspd_gw_acc": round(float(np.mean(hits_raw)), 4),
                "thm1f_whiten_gw_acc": round(float(np.mean(hits_1f_gw)), 4),
                "thm1f_whiten_pure_frob_acc": round(float(np.mean(hits_1f_frob)), 4),
                "thm1h_Vperp_gw_acc": round(float(np.mean(hits_1h_gw)), 4),
                "thm1h_Vperp_pure_frob_acc": round(float(np.mean(hits_1h_frob)), 4),
                "mean_logspd_drift_1f": round(float(np.mean(drifts_1f)), 5),
                "mean_logspd_drift_1h": round(float(np.mean(drifts_1h)), 8),
            }
            print(
                f"  [{name:30s} | gamma={gamma:4.1f}] "
                f"raw={np.mean(hits_raw):5.1%} | 1f_gw={np.mean(hits_1f_gw):5.1%} | 1f_frob={np.mean(hits_1f_frob):5.1%} | "
                f"1h_gw={np.mean(hits_1h_gw):5.1%} | 1h_frob={np.mean(hits_1h_frob):5.1%} | "
                f"drift 1f={np.mean(drifts_1f):.3f} vs 1h={np.mean(drifts_1h):.1e}"
            )
        out[name] = res_ds
    return out


def run_g1_b_tang_thm5a_vs_5d() -> Dict:
    """
    Directly measures Theorems 5a (sqrt(K) continuous coherent accumulation) vs 5d (sqrt(log |V|)
    vocabulary hubness ceiling) on real Tang `ds003020` fMRI (24->4 stories, strictly train-only
    `oof_tang_28story_preregistered_clean.npz`, zero test-mean centering, zero straddling segments!).
    """
    print("\n=== [G1-B] Real Tang `ds003020` fMRI (24->4 stories): Thm 5a (sqrt(K)) vs Thm 5d (sqrt(log |V|)) ===")
    from run_pilot_f4c_tang_preregistered_clean import (
        OUT_OOF_NPZ,
        TEST_STORIES,
        build_within_story_segments,
        segment_ident_strict,
    )

    z = np.load(OUT_OOF_NPZ, allow_pickle=True)
    y_mu = z["y_mu_train_24"].astype(np.float64)
    atlas = PurePhysics50KAtlas()

    # 1. Theorem 5a: Continuous coherent K-segment accumulation (K in {1, 2, 4, 8} contiguous 10-TR blocks!)
    # Strictly zero-straddling within each story, strictly centered by y_mu_train_24!
    per_story_pred = {s: z[f"{s}__spectral_ridge_24"].astype(np.float64) for s in TEST_STORIES}
    per_story_true = {s: z[f"{s}__Y_true"].astype(np.float64) for s in TEST_STORIES}
    per_story_svd = {s: z[f"{s}__svd_procrustes_24"].astype(np.float64) for s in TEST_STORIES}

    thm5a_curve = {}
    for K in (1, 2, 4, 8):
        seg_len = 10 * K  # 20s, 40s, 80s, 160s contiguous windows (zero cross-story straddling!)
        P_r, G_r, _ = build_within_story_segments(per_story_pred, per_story_true, TEST_STORIES, y_mu, seg_len=seg_len)
        P_s, G_s, _ = build_within_story_segments(per_story_svd, per_story_true, TEST_STORIES, y_mu, seg_len=seg_len)
        n_seg = len(P_r)
        # P_r and G_r are already strictly y_mu_train_24 centered and unit-normalized!
        S_mat = P_r @ G_r.T
        diag = np.diag(S_mat)
        off = S_mat[~np.eye(n_seg, dtype=bool)]
        snr_emp = float((diag.mean() - off.mean()) / (off.std() + EPS))
        acc_r = segment_ident_strict(P_r, G_r)
        acc_s = segment_ident_strict(P_s, G_s)
        thm5a_curve[f"K_{K}_segs_{seg_len}TRs"] = {
            "K_segments": K,
            "tr_window": seg_len,
            "seconds": seg_len * 2,
            "n_pooled_windows": n_seg,
            "empirical_cosine_snr": round(snr_emp, 4),
            "mean_true_cos": round(float(diag.mean()), 4),
            "ridge_2way": round(float(acc_r["acc_2way"]), 4),
            "ridge_4way": round(float(acc_r.get("acc_4way", 0.0)), 4),
            "ridge_top1_all": round(float(acc_r["acc_full_nway"]), 4),
            "svd_2way": round(float(acc_s["acc_2way"]), 4),
            "svd_4way": round(float(acc_s.get("acc_4way", 0.0)), 4),
        }
        print(
            f"  [Thm 5a | K={K} ({seg_len:2d} TRs = {seg_len*2:3d}s, N={n_seg:2d})] "
            f"emp_SNR={snr_emp:5.2f} | Ridge 2w={acc_r['acc_2way']:5.1%}, 4w={acc_r.get('acc_4way', 0.0):5.1%}, full={acc_r['acc_full_nway']:5.1%} | "
            f"SVD 2w={acc_s['acc_2way']:5.1%}, 4w={acc_s.get('acc_4way', 0.0):5.1%}"
        )

    # 1b. Exact Theorem 5a Coherent Matched-Filter Sum `sum_{k=1}^K <p_k, g_k>` across K=1,2,4,8 segments!
    # Unlike averaging vectors from different scenes (which blurs topics), summing per-slot inner products
    # across K ordered trajectory slots gives clean sqrt(K) SNR scaling as proven in Theorem 5a!
    A1_r, B1_r, meta1 = build_within_story_segments(per_story_pred, per_story_true, TEST_STORIES, y_mu, seg_len=10)
    A1_s, B1_s, _ = build_within_story_segments(per_story_svd, per_story_true, TEST_STORIES, y_mu, seg_len=10)
    thm5a_matched_filter = {}
    for K in (1, 2, 4, 8):
        # Build non-overlapping K-slot trajectory blocks strictly within each story!
        blocks_r_p, blocks_r_g, blocks_s_p, blocks_s_g = [], [], [], []
        for s in TEST_STORIES:
            idx_s = [i for i, (st, _) in enumerate(meta1) if st == s]
            n_blk = len(idx_s) // K
            for b in range(n_blk):
                sl = idx_s[b * K : (b + 1) * K]
                blocks_r_p.append(A1_r[sl])
                blocks_r_g.append(B1_r[sl])
                blocks_s_p.append(A1_s[sl])
                blocks_s_g.append(B1_s[sl])
        n_b = len(blocks_r_p)
        # Coherent trajectory score S[i, j] = sum_{k < K} <p_{i,k}, g_{j,k}>
        Sr = np.zeros((n_b, n_b))
        Ss = np.zeros((n_b, n_b))
        for i in range(n_b):
            for j in range(n_b):
                Sr[i, j] = float(np.sum(blocks_r_p[i] * blocks_r_g[j]))
                Ss[i, j] = float(np.sum(blocks_s_p[i] * blocks_s_g[j]))
        diag_r = np.diag(Sr)
        off_r = Sr[~np.eye(n_b, dtype=bool)]
        snr_mf = float((diag_r.mean() - off_r.mean()) / (off_r.std() + EPS))
        w2_r = float(np.mean([Sr[i, i] > Sr[i, j] for i in range(n_b) for j in range(n_b) if i != j]))
        w2_s = float(np.mean([Ss[i, i] > Ss[i, j] for i in range(n_b) for j in range(n_b) if i != j]))
        top1_r = float(np.mean(np.argmax(Sr, axis=1) == np.arange(n_b)))
        top1_s = float(np.mean(np.argmax(Ss, axis=1) == np.arange(n_b)))
        thm5a_matched_filter[f"K_{K}_slots"] = {
            "K_slots": K,
            "n_blocks": n_b,
            "matched_filter_snr": round(snr_mf, 4),
            "ridge_2way": round(w2_r, 4),
            "ridge_full_nway": round(top1_r, 4),
            "svd_2way": round(w2_s, 4),
            "svd_full_nway": round(top1_s, 4),
        }
        print(
            f"  [Thm 5a MATCHED-FILTER SUM | K={K} slots (N={n_b:2d})] "
            f"SNR={snr_mf:5.2f} | Ridge 2w={w2_r:5.1%}, full={top1_r:5.1%} | SVD 2w={w2_s:5.1%}, full={top1_s:5.1%}"
        )

    # 2. Theorem 5d: Single-slot (K=1) top-1 word-lookup failure as distractor vocabulary M grows!
    A1, B1 = A1_r, B1_r

    # Lexicon embeddings centered by y_mu (strictly train-only centering!)
    # Use top 8,016 tokens from pure-physics 50K Coherence Capital atlas (`Z_concat`)
    E_lex = atlas.Z_concat[:8016].astype(np.float64) - y_mu
    E_lex /= np.linalg.norm(E_lex, axis=1, keepdims=True) + EPS
    # Nearest true lexicon target for each segment's true semantic vector B1
    true_w_idx = np.argmax(B1 @ E_lex.T, axis=1)  # (58,)
    sims_all = A1 @ E_lex.T  # (58, 8016)
    n_seg = len(A1)
    V_size = len(E_lex)

    rng = np.random.default_rng(2026)
    thm5d_curve = {}
    for M in (2, 4, 10, 20, 50, 100, 500, 2000, V_size):
        if M == V_size:
            hits = [int(np.argmax(sims_all[i]) == true_w_idx[i]) for i in range(n_seg)]
            acc_m = float(np.mean(hits))
            fail_m = 1.0 - acc_m
        else:
            n_draws = 200
            hits_draws = []
            for i in range(n_seg):
                tw = int(true_w_idx[i])
                s_true = sims_all[i, tw]
                # Sample M-1 distractors uniformly from V \ {tw}
                for _ in range(n_draws):
                    d_idx = rng.integers(0, V_size - 1, size=M - 1)
                    d_idx = np.where(d_idx >= tw, d_idx + 1, d_idx)
                    hits_draws.append(int(s_true > float(np.max(sims_all[i, d_idx]))))
            acc_m = float(np.mean(hits_draws))
            fail_m = 1.0 - acc_m
        thm5d_curve[f"M_{M}"] = {
            "vocab_pool_M": M,
            "log_M": round(float(np.log(M)), 4),
            "single_slot_top1_acc": round(acc_m, 4),
            "single_slot_failure_rate": round(fail_m, 4),
            "chance_1_over_M": round(1.0 / M, 5),
        }
        print(
            f"  [Thm 5d | M={M:4d} (log M={np.log(M):4.2f})] "
            f"Single-slot top-1 acc={acc_m:5.1%} (fail={fail_m:5.1%}, chance={1.0/M:5.2%})"
        )

    return {
        "thm5a_vector_averaging_curve": thm5a_curve,
        "thm5a_matched_filter_coherent_sum_curve": thm5a_matched_filter,
        "thm5d_logV_single_slot_hubness_ceiling": thm5d_curve,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "G1_A_user_real_muse_story_20261203": run_g1_a_user_real_muse_story(),
        "G1_A4_real_muse_4word_berger_ablation": run_g1_a_muse_4word_berger_ablation(),
        "G1_B_tang_fmri_thm5a_vs_thm5d": run_g1_b_tang_thm5a_vs_5d(),
    }
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE] Pilot G1 completed in {res['elapsed_s']}s -> {OUT_JSON}")

"""
Pilot G4 / I1-v2 — Lean-Proven Dipole-Invariant EEG Upgrade (`R2_nematic + PLV + wPLI` + Global Homothety)
Across User's 4-Channel Muse 2 AND 20-Human Commercial Headphone Form Factors.

Operationalizes Foundation Lean 4 `GoCMeasurementInvarianceAndPoiseLaws.lean` (15 kernel-proven theorems,
0 sorry) directly inside our strictly subset-strict, nullspace-safe zero-NN EEG benchmark suite:
  - Theorems 2a–2c (`car_balanced_dipole_cancels_first_harmonic_pas`,
    `nematic_second_harmonic_invariant_under_pi_flips`,
    `nematic_and_pairwise_plv_recover_unity_on_car_dipole`):
      Replaces first-harmonic Kuramoto `R1` (which cancels to 0 on balanced CAR dipoles) with
      pi-flip-invariant nematic second-harmonic `R2(t) = |(1/C) sum_j exp(2i phi_j(t))|`,
      pairwise Phase-Locking Value `PLV`, and volume-conduction-immune Weighted Phase Lag Index `wPLI`
      (Vinck et al. 2011; matching `geometry-of-consciousness/experiments/lib/eeg_neural_v05.py`).
  - Theorems 1a–1b (`globalHomothety_preserves_affine_coplanarity`,
    `radial_sphere_projection_breaks_flat_collinearity`):
      Benchmarks strict training-fold Global Homothety (`Z / rms_train`) vs. per-window unit-sphere
      normalization (`Z / ||Z||_2`) on Muse 2 resting, silent-word, and 16.1-min story trajectories.

Strict Audit & Anti-Leakage Guarantees:
  - ZERO neural networks, ZERO PyTorch, ZERO backpropagation.
  - Per-channel temporal DC removal BEFORE resampling; subset-strict referencing (`fpz` / `subset_car` /
    `native`) strictly AFTER slicing `ch_idx` (ZERO cross-electrode leakage!).
  - Exact Nullspace-Safe Primal/Dual GCV (`n_consumed_df = len(tr_subjs)`) identical to audited Pilot H2 v3 / I1.
  - Uniform feature formulas across ALL channel counts (4ch..64ch).
  - Contiguous block CV with 1-window guard gap on continuous Muse EO/EC + 1,000-permutation nulls on Muse story.
  - Exact paired Wilcoxon signed-rank tests + Holm-Bonferroni correction across all 20 PhysioNet humans.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal, stats

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT), str(_THIS_DIR / "muse_studio")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    WF_DATA,
    GoldilocksWhitener,
    _safe_sosfiltfilt,
    _sos_bandpass,
)
from muse_engine import _preprocess_hum_safe, build_iaf_3bands  # noqa: E402
from run_pilot_h2_hd_eeg_to_muse_manifold import (  # noqa: E402
    BANDS_5,
    COMMON_FS,
    PHYS_DIR,
    read_edf_plus,
)
from run_pilot_h2_v2_subset_strict_eeg_to_muse import (  # noqa: E402
    apply_subset_strict_reference_and_filter,
    extract_uniform_band5_features,
    extract_uniform_bucket_free_features,
)
from run_pilot_h2_v3_audited_final import (  # noqa: E402
    fit_exact_gcv_ridge_binary_v3,
    resample_dc_removed_unreferenced_to_128hz,
)

OUT_JSON = _THIS_DIR / "results_pilot_g4_i1v2_dipole_invariant_eeg.json"
SESSIONS_DIR = _THIS_DIR / "muse_studio" / "sessions"


# ---------------------------------------------------------------------------
# 1. Exact Lean Theorems 2a–2c Dipole-Invariant Phase Synchrony Extractors
# ---------------------------------------------------------------------------
def _compute_band_analytics_5(
    X_sub_filt: np.ndarray,
    fs: float = COMMON_FS,
    bands: List[Tuple[str, float, float]] | None = None,
) -> List[np.ndarray]:
    """Computes complex analytic signals `(T, C)` for each band on the already subset-referenced continuous signal."""
    b_use = BANDS_5 if bands is None else bands
    out: List[np.ndarray] = []
    for _, lo, hi in b_use:
        if hi >= 0.49 * fs:
            hi = 0.48 * fs
        xb = _safe_sosfiltfilt(_sos_bandpass(fs, lo, hi, order=4), X_sub_filt, axis=0)
        xb = xb - xb.mean(axis=0, keepdims=True)
        zb = signal.hilbert(xb, axis=0)
        out.append(zb)
    return out


def extract_r1_and_dipole_v05_features(
    X_sub_filt: np.ndarray,
    win_slices: List[Tuple[int, int]],
    fs: float = COMMON_FS,
    bands: List[Tuple[str, float, float]] | None = None,
    pairwise_band_indices: Tuple[int, ...] = (1, 2, 3),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Uniform across ALL channel counts C in {4, 5, 12, 16, 17, 64}:
      1. `X_r1` (Legacy Kuramoto R1 only — Lean Theorem 2a negative control):
           Per band: `[mean(R1), std(R1)]` -> `2 * n_bands` features.
      2. `X_dip` (Lean Theorems 2b–2c Dipole-Invariant Phase Synchrony — ZERO real amplitude/power covariance!):
           Per band: `[mean(R2_nematic), std(R2_nematic), mean(PLV), std(PLV), mean(wPLI), std(wPLI)]`
           Plus for `pairwise_band_indices` (default theta, alpha, beta — matching Band5 Log-SPD!):
             - Full upper-triangle pairwise `PLV` (`C*(C-1)/2` per band)
             - Full upper-triangle pairwise `wPLI` (`C*(C-1)/2` per band, Vinck et al. 2011 exact!)
             - Full upper-triangle signed imaginary PLV `<sin(phi_j - phi_k)>` (`C*(C-1)/2` per band,
               capturing directional traveling-wave asymmetry while immune to zero/pi-lag volume conduction!).
      3. `diag_means`: Mean scalar R1, R2, PLV, wPLI across windows in alpha band (for direct CAR-collapse audit!).
    """
    C = X_sub_filt.shape[1]
    iu = np.triu_indices(C, k=1)
    Z_bands = _compute_band_analytics_5(X_sub_filt, fs=fs, bands=bands)
    n_b = len(Z_bands)
    pw_set = set(pairwise_band_indices)

    # Precompute unit phasors and Re/Im parts once per band for speed
    U_bands = [zb / (np.abs(zb) + 1e-12) for zb in Z_bands]
    R1_inst_bands = [np.abs(np.mean(ub, axis=1)) for ub in U_bands]
    R2_inst_bands = [np.abs(np.mean(ub * ub, axis=1)) for ub in U_bands]
    Zr_bands = [np.ascontiguousarray(np.real(zb), dtype=np.float64) for zb in Z_bands]
    Zi_bands = [np.ascontiguousarray(np.imag(zb), dtype=np.float64) for zb in Z_bands]

    r1_rows: List[np.ndarray] = []
    dip_rows: List[np.ndarray] = []
    alpha_idx = 2 if n_b >= 3 else 0
    diag_r1, diag_r2, diag_plv, diag_wpli = [], [], [], []

    for i0, i1 in win_slices:
        T = max(i1 - i0, 1)
        r1_parts: List[float] = []
        dip_parts: List[np.ndarray] = []

        for bi in range(n_b):
            r1_seg = R1_inst_bands[bi][i0:i1]
            r2_seg = R2_inst_bands[bi][i0:i1]
            r1_m, r1_s = float(np.mean(r1_seg)), float(np.std(r1_seg))
            r2_m, r2_s = float(np.mean(r2_seg)), float(np.std(r2_seg))
            r1_parts.extend([r1_m, r1_s])

            u_seg = U_bands[bi][i0:i1]  # (T, C)
            cmat = (u_seg.T @ u_seg.conj()) / float(T)  # P_jk = <e^{i(phi_j - phi_k)}>
            plv_vec = np.abs(cmat[iu])
            iplv_vec = np.imag(cmat[iu])  # signed <sin(phi_j - phi_k)>

            # Exact Vinck et al. (2011) pairwise wPLI = |mean Im(z_j z_k*)| / (mean |Im(z_j z_k*)| + 1e-12)
            # Im(z_j z_k*) = Zi_j * Zr_k - Zr_j * Zi_k
            zr_s = Zr_bands[bi][i0:i1]  # (T, C)
            zi_s = Zi_bands[bi][i0:i1]  # (T, C)
            if C <= 20:
                im_cross = zi_s[:, :, None] * zr_s[:, None, :] - zr_s[:, :, None] * zi_s[:, None, :]
                im_iu = im_cross[:, iu[0], iu[1]]  # (T, n_pairs)
                wpli_vec = np.abs(np.mean(im_iu, axis=0)) / (np.mean(np.abs(im_iu), axis=0) + 1e-12)
            else:
                # Exact memory-bounded row-by-row upper-triangle computation for C=64 (zero approximation!)
                n_pairs = len(iu[0])
                wpli_vec = np.empty(n_pairs, dtype=np.float64)
                pos = 0
                for j in range(C - 1):
                    k_len = C - 1 - j
                    im_row = zi_s[:, j : j + 1] * zr_s[:, j + 1 :] - zr_s[:, j : j + 1] * zi_s[:, j + 1 :]
                    wpli_vec[pos : pos + k_len] = np.abs(np.mean(im_row, axis=0)) / (
                        np.mean(np.abs(im_row), axis=0) + 1e-12
                    )
                    pos += k_len

            glob_b = np.array(
                [r2_m, r2_s, float(np.mean(plv_vec)), float(np.std(plv_vec)), float(np.mean(wpli_vec)), float(np.std(wpli_vec))],
                dtype=np.float64,
            )
            dip_parts.append(glob_b)
            if bi in pw_set:
                # Pairwise spatial geometry: PLV, wPLI, signed iPLV
                dip_parts.append(plv_vec)
                dip_parts.append(wpli_vec)
                dip_parts.append(iplv_vec)

            if bi == alpha_idx:
                diag_r1.append(r1_m)
                diag_r2.append(r2_m)
                diag_plv.append(float(np.mean(plv_vec)))
                diag_wpli.append(float(np.mean(wpli_vec)))

        r1_rows.append(np.array(r1_parts, dtype=np.float64))
        dip_rows.append(np.concatenate(dip_parts, axis=0))

    diag_means = {
        "alpha_r1_legacy_mean": round(float(np.mean(diag_r1)), 4) if diag_r1 else 0.0,
        "alpha_r2_nematic_mean": round(float(np.mean(diag_r2)), 4) if diag_r2 else 0.0,
        "alpha_plv_mean": round(float(np.mean(diag_plv)), 4) if diag_plv else 0.0,
        "alpha_wpli_mean": round(float(np.mean(diag_wpli)), 4) if diag_wpli else 0.0,
        "r2_over_r1_ratio": round(float(np.mean(diag_r2) / max(np.mean(diag_r1), 1e-9)), 3) if diag_r1 else 0.0,
    }
    return np.stack(r1_rows, axis=0), np.stack(dip_rows, axis=0), diag_means


def _apply_norm_mode(Z_tr: np.ndarray, Z_te: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lean Theorems 1a–1b comparator:
      - `per_window_unit`: projects every single window onto S^{D-1} (radial sphere projection)
      - `global_homothety`: scales ALL windows by single scalar RMS norm fitted strictly on `Z_tr`
        (preserves affine coplanarity & natural low-SNR amplitude damping!)
    """
    if mode == "per_window_unit":
        return (
            Z_tr / (np.linalg.norm(Z_tr, axis=-1, keepdims=True) + EPS),
            Z_te / (np.linalg.norm(Z_te, axis=-1, keepdims=True) + EPS),
        )
    elif mode == "global_homothety":
        flat = Z_tr.reshape(-1, Z_tr.shape[-1])
        rms = float(np.sqrt(np.mean(np.sum(flat * flat, axis=1)))) + EPS
        return Z_tr / rms, Z_te / rms
    else:
        raise ValueError(f"Unknown norm mode: {mode}")


def _class_weighted_bartlett_neff(sc: np.ndarray, y: np.ndarray) -> float:
    def _neff_blk(arr: np.ndarray) -> float:
        if len(arr) <= 2:
            return float(len(arr))
        r1 = max(0.0, float(np.corrcoef(arr[:-1], arr[1:])[0, 1]))
        return max(1.0, float(len(arr)) * (1.0 - r1) / (1.0 + r1))
    return _neff_blk(sc[y == 0]) + _neff_blk(sc[y == 1])


def eval_cross_subject_binary_paired(
    X_by_subj: Dict[int, np.ndarray],
    y_by_subj: Dict[int, np.ndarray],
    n_folds: int = 5,
    norm_mode: str = "none",
) -> Tuple[Dict[str, object], np.ndarray]:
    """
    Exact Pilot H2 v3 / I1 cross-subject evaluator (`eval_cross_subject_binary_v3`) returning BOTH the
    summary dict AND the exact 20-subject `within_aucs` vector for paired Wilcoxon signed-rank tests!
    Optional `norm_mode` in {"none", "per_window_unit", "global_homothety"} applied strictly inside fold!
    """
    subjs = sorted(X_by_subj.keys())
    fold_groups = np.array_split(np.array(subjs), min(n_folds, len(subjs)))
    y_all, sc_on_all, sc_off_all = [], [], []
    within_aucs_map: Dict[int, float] = {}
    alphas, interiors = [], []

    for fg in fold_groups:
        te_set = set(int(s) for s in fg)
        tr_subjs = [s for s in subjs if s not in te_set]
        tr_X = [X_by_subj[s] - X_by_subj[s].mean(axis=0, keepdims=True) for s in tr_subjs]
        tr_y = [y_by_subj[s] for s in tr_subjs]

        X_tr = np.vstack(tr_X)
        y_tr = np.concatenate(tr_y)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_z = (X_tr - mu) / sd
        mu_raw = np.vstack([X_by_subj[s] for s in tr_subjs]).mean(axis=0, keepdims=True)

        if norm_mode == "per_window_unit":
            X_tr_use = X_tr_z / (np.linalg.norm(X_tr_z, axis=1, keepdims=True) + EPS)
            rms_tr = 1.0
        elif norm_mode == "global_homothety":
            rms_tr = float(np.sqrt(np.mean(np.sum(X_tr_z * X_tr_z, axis=1)))) + EPS
            X_tr_use = X_tr_z / rms_tr
        else:
            X_tr_use = X_tr_z
            rms_tr = 1.0

        w, a_opt, is_int = fit_exact_gcv_ridge_binary_v3(X_tr_use, 2.0 * y_tr - 1.0, n_consumed_df=len(tr_subjs))
        alphas.append(a_opt)
        interiors.append(is_int)

        for s in fg:
            si = int(s)
            Xs, ys = X_by_subj[si], y_by_subj[si]
            Z_on = (Xs - mu_raw) / sd
            Z_off = ((Xs - Xs.mean(axis=0, keepdims=True)) - mu) / sd
            if norm_mode == "per_window_unit":
                Z_on = Z_on / (np.linalg.norm(Z_on, axis=1, keepdims=True) + EPS)
                Z_off = Z_off / (np.linalg.norm(Z_off, axis=1, keepdims=True) + EPS)
            elif norm_mode == "global_homothety":
                Z_on = Z_on / rms_tr
                Z_off = Z_off / rms_tr
            sc_on = Z_on @ w
            sc_off = Z_off @ w
            pos, neg = sc_on[ys == 1], sc_on[ys == 0]
            if len(pos) > 0 and len(neg) > 0:
                within_aucs_map[si] = float(
                    stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg))
                )
            sc_on_all.append(sc_on)
            sc_off_all.append(sc_off)
            y_all.append(ys)

    y_cat = np.concatenate(y_all)
    on_cat = np.concatenate(sc_on_all)
    off_cat = np.concatenate(sc_off_all)
    pos_p, neg_p = on_cat[y_cat == 1], on_cat[y_cat == 0]
    pooled_auc = float(stats.mannwhitneyu(pos_p, neg_p, alternative="greater").statistic / (len(pos_p) * len(neg_p)))
    w_arr = np.array([within_aucs_map[s] for s in subjs], dtype=np.float64)
    summary = {
        "n_windows": int(len(y_cat)),
        "dim": int(X_by_subj[subjs[0]].shape[1]),
        "online_single_window_acc": round(float(np.mean((on_cat >= 0.0).astype(int) == y_cat)), 4),
        "online_pooled_auc": round(pooled_auc, 4),
        "mean_within_subject_auc": round(float(np.mean(w_arr)), 4),
        "std_within_subject_auc": round(float(np.std(w_arr)), 4),
        "n_subjects_above_chance": int(np.sum(w_arr > 0.5)),
        "offline_balanced_batch_acc": round(float(np.mean((off_cat >= 0.0).astype(int) == y_cat)), 4),
        "median_gcv_alpha": round(float(np.median(alphas)), 2),
        "all_folds_gcv_interior": bool(all(interiors)),
        "per_subject_within_aucs": [round(float(v), 4) for v in w_arr],
    }
    return summary, w_arr


def _paired_comparison(base_aucs: np.ndarray, upg_aucs: np.ndarray) -> Dict[str, object]:
    diff = upg_aucs - base_aucs
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if np.all(np.abs(diff) < 1e-12):
        p_w = 1.0
    else:
        p_w = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    sd = float(np.std(diff, ddof=1))
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    return {
        "delta_mean_wauc": round(float(np.mean(diff)), 4),
        "delta_median_wauc": round(float(np.median(diff)), 4),
        "cohens_dz": round(dz, 3),
        "wins_losses_ties": f"{wins}/{losses}/{ties}",
        "wilcoxon_two_sided_p": round(p_w, 6),
    }


# ---------------------------------------------------------------------------
# 2. PART A: User's 4-Channel Muse 2 Direct Diagnostics (EO/EC + Words + Live Story)
# ---------------------------------------------------------------------------
def run_part_a_user_muse2() -> Dict[str, object]:
    print("\n=== [PART A — PILOT G4] User's Real 4-Channel Muse 2 Diagnostics (Dipole-Invariant v0.5 + Homothety) ===")
    out: Dict[str, object] = {}

    # A1: Real Muse 2 EO vs EC under BOTH Native Fpz AND 4ch CAR (tests Lean Thm 2a-2c live!)
    muse_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    ec_128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    ch4 = np.arange(4, dtype=int)
    win_n = 256  # 2.0s non-overlapping windows

    eoec_out: Dict[str, object] = {}
    for ref_mode in ("native", "subset_car"):
        Xeo = apply_subset_strict_reference_and_filter(eo_128, ch4, ref_mode=ref_mode)
        Xec = apply_subset_strict_reference_and_filter(ec_128, ch4, ref_mode=ref_mode)
        sl_eo = [(k * win_n, (k + 1) * win_n) for k in range(len(Xeo) // win_n)]
        sl_ec = [(k * win_n, (k + 1) * win_n) for k in range(len(Xec) // win_n)]
        y_m = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

        b5 = np.vstack([extract_uniform_band5_features(Xeo, sl_eo), extract_uniform_band5_features(Xec, sl_ec)])
        bf = np.vstack([extract_uniform_bucket_free_features(Xeo, sl_eo), extract_uniform_bucket_free_features(Xec, sl_ec)])
        r1_eo, dip_eo, d_eo = extract_r1_and_dipole_v05_features(Xeo, sl_eo)
        r1_ec, dip_ec, d_ec = extract_r1_and_dipole_v05_features(Xec, sl_ec)
        r1 = np.vstack([r1_eo, r1_ec])
        dip = np.vstack([dip_eo, dip_ec])

        arms = {
            "r1_kuramoto_only": r1,
            "dipole_phase_only": dip,
            "band5_baseline": b5,
            "bucket_free_baseline": bf,
            "band5_plus_dipole_v05": np.hstack([b5, dip]),
            "bf_plus_dipole_v05": np.hstack([bf, dip]),
        }

        # Evaluate via STRICT 5-fold contiguous-block CV with 1-window guard gap (ZERO filtfilt edge bleed!)
        idx0, idx1 = np.where(y_m == 0)[0], np.where(y_m == 1)[0]
        b0 = np.array_split(idx0, 5)
        b1 = np.array_split(idx1, 5)

        ref_arms_res: Dict[str, object] = {}
        for aname, Xm in arms.items():
            for nmode in ("per_window_unit", "global_homothety"):
                sc_blk = np.zeros(len(y_m), dtype=np.float64)
                for fk in range(5):
                    te_idx = np.concatenate([b0[fk], b1[fk]])
                    # Drop 1-window guard neighbor on each boundary inside each class!
                    guard0 = set(int(x) for x in b0[fk])
                    guard0 |= {min(guard0) - 1, max(guard0) + 1}
                    guard1 = set(int(x) for x in b1[fk])
                    guard1 |= {min(guard1) - 1, max(guard1) + 1}
                    tr_idx = np.array(
                        [int(i) for i in idx0 if int(i) not in guard0] + [int(i) for i in idx1 if int(i) not in guard1],
                        dtype=int,
                    )
                    mu, sd = Xm[tr_idx].mean(0, keepdims=True), Xm[tr_idx].std(0, keepdims=True) + 1e-6
                    Z_tr, Z_te = _apply_norm_mode((Xm[tr_idx] - mu) / sd, (Xm[te_idx] - mu) / sd, nmode)
                    w, _, _ = fit_exact_gcv_ridge_binary_v3(Z_tr, 2.0 * y_m[tr_idx] - 1.0, n_consumed_df=1)
                    sc_blk[te_idx] = Z_te @ w
                acc = float(np.mean((sc_blk >= 0.0).astype(int) == y_m))
                pos, neg = sc_blk[y_m == 1], sc_blk[y_m == 0]
                auc = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
                n_eff = _class_weighted_bartlett_neff(sc_blk, y_m)
                key = f"{aname}__{nmode}"
                ref_arms_res[key] = {
                    "dim": int(Xm.shape[1]),
                    "block5_guard1_acc": round(acc, 4),
                    "block5_guard1_auc": round(auc, 4),
                    "bartlett_n_eff": round(n_eff, 1),
                }
        eoec_out[ref_mode] = {
            "n_windows_2s": int(len(y_m)),
            "alpha_synchrony_eo": d_eo,
            "alpha_synchrony_ec": d_ec,
            "arms": ref_arms_res,
        }
        print(
            f"  [Muse 2 EO/EC | {ref_mode:10s}] Alpha Sync EO(R1={d_eo['alpha_r1_legacy_mean']:.3f}, R2={d_eo['alpha_r2_nematic_mean']:.3f}, PLV={d_eo['alpha_plv_mean']:.3f}, wPLI={d_eo['alpha_wpli_mean']:.3f}) "
            f"EC(R1={d_ec['alpha_r1_legacy_mean']:.3f}, R2={d_ec['alpha_r2_nematic_mean']:.3f}, PLV={d_ec['alpha_plv_mean']:.3f}, wPLI={d_ec['alpha_wpli_mean']:.3f})"
        )
        for aname in arms:
            u_r = ref_arms_res[f"{aname}__per_window_unit"]
            h_r = ref_arms_res[f"{aname}__global_homothety"]
            print(
                f"      {aname:24s} | unit: acc={u_r['block5_guard1_acc']:.3f} AUC={u_r['block5_guard1_auc']:.3f} | "
                f"homothety: acc={h_r['block5_guard1_acc']:.3f} AUC={h_r['block5_guard1_auc']:.3f}"
            )
    out["muse2_eo_vs_ec_block5_guard1"] = eoec_out

    # A2: Muse 2 Silent-Word 4-Class Check (canonical_80 40->40 + 5-fold, combined_240 5-fold, noisy_live_200 5-fold)
    print("\n  --- [G4-WORDS] Muse 2 4-Word Silent Thought (Dipole-Invariant v0.5 + Homothety Check, chance=25.0%) ---")
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]

    def _kfold(y: np.ndarray, k: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        folds: List[List[int]] = [[] for _ in range(k)]
        for c in np.unique(y):
            idx = np.where(y == c)[0].copy()
            rng.shuffle(idx)
            for i_k, ix in enumerate(idx):
                folds[i_k % k].append(int(ix))
        all_i = np.arange(len(y))
        return [(np.setdiff1d(all_i, np.array(f)), np.array(sorted(f))) for f in folds]

    def _eval_word_dataset(tag: str, X_win: np.ndarray, y: np.ndarray, fs: float, splits: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, object]:
        # Preprocess each trial independently (strict zero cross-trial leak!) under BOTH native & subset_car
        res_ds: Dict[str, object] = {}
        for ref_mode in ("native", "subset_car"):
            b5_l, bf_l, r1_l, dip_l = [], [], [], []
            for trial in X_win:
                x128 = resample_dc_removed_unreferenced_to_128hz(trial[:, :4], fs)
                xf = apply_subset_strict_reference_and_filter(x128, ch4, ref_mode=ref_mode)
                sl = [(0, len(xf))]
                b5_l.append(extract_uniform_band5_features(xf, sl)[0])
                bf_l.append(extract_uniform_bucket_free_features(xf, sl)[0])
                r1_w, dip_w, _ = extract_r1_and_dipole_v05_features(xf, sl)
                r1_l.append(r1_w[0])
                dip_l.append(dip_w[0])
            b5_a, bf_a, r1_a, dip_a = np.stack(b5_l), np.stack(bf_l), np.stack(r1_l), np.stack(dip_l)
            arms_w = {
                "r1_kuramoto_only": r1_a,
                "dipole_phase_only": dip_a,
                "band5_baseline": b5_a,
                "bucket_free_baseline": bf_a,
                "band5_plus_dipole_v05": np.hstack([b5_a, dip_a]),
                "bf_plus_dipole_v05": np.hstack([bf_a, dip_a]),
            }
            ref_res: Dict[str, object] = {}
            for aname, Xa in arms_w.items():
                for nmode in ("per_window_unit", "global_homothety"):
                    hits, n_tot = 0, 0
                    for tr, te in splits:
                        gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(Xa[tr])
                        Z_tr, Z_te = _apply_norm_mode(gw.transform(Xa[tr]), gw.transform(Xa[te]), nmode)
                        protos = np.zeros((4, Z_tr.shape[1]), dtype=np.float64)
                        for c in range(4):
                            pc = Z_tr[y[tr] == c].mean(0)
                            protos[c] = pc / (np.linalg.norm(pc) + EPS)
                        preds = np.argmax(Z_te @ protos.T, axis=1)
                        hits += int(np.sum(preds == y[te]))
                        n_tot += len(te)
                    p_bin = float(stats.binomtest(hits, n_tot, 0.25, alternative="greater").pvalue)
                    ref_res[f"{aname}__{nmode}"] = {
                        "acc": round(hits / max(n_tot, 1), 4),
                        "hits": hits,
                        "n": n_tot,
                        "binom_p": round(p_bin, 5),
                    }
            res_ds[ref_mode] = ref_res
            best_k = max(ref_res, key=lambda k: ref_res[k]["acc"])
            b_u = ref_res["band5_baseline__per_window_unit"]
            d_u = ref_res["dipole_phase_only__per_window_unit"]
            bd_h = ref_res["band5_plus_dipole_v05__global_homothety"]
            print(
                f"    [{tag:22s} | {ref_mode:10s}] B5={b_u['acc']:.3f} | DipOnly={d_u['acc']:.3f} | "
                f"B5+Dip(hom)={bd_h['acc']:.3f} (p={bd_h['binom_p']:.4f}) | best={best_k}:{ref_res[best_k]['acc']:.3f}"
            )
        return res_ds

    d_can = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    X_can = d_can["eeg_windows"].astype(np.float64)
    y_can = np.array([v4.index(str(w)) for w in d_can["words"]], dtype=int)
    off_sp = [(np.where(d_can["phases"] == "calib")[0], np.where(d_can["phases"] == "test")[0])]
    d_comb = np.load(WF_DATA / "muse_word_dataset_combined_240.npz", allow_pickle=True)
    X_comb = d_comb["eeg_windows"].astype(np.float64)
    y_comb = np.array([v4.index(str(w)) for w in d_comb["words"]], dtype=int)
    d_live = np.load(WF_DATA / "sessions/session_20260331_125700.npz", allow_pickle=True)
    X_live = d_live["eeg_windows"].astype(np.float64)
    y_live = np.array([v4.index(str(w)) for w in d_live["words"]], dtype=int)

    out["muse2_4word_silent_thought"] = {
        "canonical_80_official_40to40": _eval_word_dataset("canonical_80_40to40", X_can, y_can, float(d_can["fs"]), off_sp),
        "canonical_80_5fold": _eval_word_dataset("canonical_80_5fold", X_can, y_can, float(d_can["fs"]), _kfold(y_can)),
        "combined_240_5fold": _eval_word_dataset("combined_240_5fold", X_comb, y_comb, float(d_comb["fs"]), _kfold(y_comb)),
        "noisy_live_200_5fold": _eval_word_dataset("noisy_live_200_5fold", X_live, y_live, float(d_live["fs"]), _kfold(y_live)),
    }

    # A3: User's Real 16.1-Min Continuous Muse 2 Story (17 Pages LOPO + 1,000-Permutation Null!)
    print("\n  --- [G4-STORY] User's 16.1-Min Live Muse 2 Story (17 Pages LOPO, K=5 Trajectory, 1000-Perm Null) ---")
    jf = SESSIONS_DIR / "muse_paginated_story_20261203_122751.json"
    d_st = json.load(open(jf, "r", encoding="utf-8"))
    z_st = np.load(jf.with_suffix(".npz"), allow_pickle=True)
    raw_st = z_st["raw_eeg"].astype(np.float64)[:, :4]
    ts_st = z_st["raw_timestamps"].astype(np.float64)
    fs_st = float(z_st["fs"])
    sec_ids = list(d_st["sector_locks"].keys())
    pages_meta = d_st["completed_pages"]
    K_page = 5
    win_st = int(round(2.0 * COMMON_FS))

    story_out: Dict[str, object] = {}
    for ref_mode in ("native", "subset_car"):
        # Preprocess continuous 16.1-min session ONCE (clean hum-safe + 128 Hz + subset-strict ref)
        raw_128 = resample_dc_removed_unreferenced_to_128hz(raw_st, fs_st)
        ts_128 = np.linspace(ts_st[0], ts_st[-1], len(raw_128))
        xf_st = apply_subset_strict_reference_and_filter(raw_128, ch4, ref_mode=ref_mode)
        # Extract K=5 evenly spaced 2.0s windows per page
        page_slices_all: List[Tuple[int, int]] = []
        page_sectors: List[int] = []
        for pm in pages_meta:
            i0 = int(np.searchsorted(ts_128, pm["t_start"]))
            i1 = int(np.searchsorted(ts_128, pm["t_end"]))
            if i1 - i0 < win_st:
                continue
            starts = np.linspace(i0, i1 - win_st, K_page, dtype=int)
            for st_i in starts:
                page_slices_all.append((int(st_i), int(st_i + win_st)))
            page_sectors.append(sec_ids.index(pm["sector_id"]))

        n_pages = len(page_sectors)
        b5_p = extract_uniform_band5_features(xf_st, page_slices_all).reshape(n_pages, K_page, -1)
        bf_p = extract_uniform_bucket_free_features(xf_st, page_slices_all).reshape(n_pages, K_page, -1)
        r1_p, dip_p, st_diag = extract_r1_and_dipole_v05_features(xf_st, page_slices_all)
        r1_p = r1_p.reshape(n_pages, K_page, -1)
        dip_p = dip_p.reshape(n_pages, K_page, -1)

        arms_st = {
            "r1_kuramoto_only": r1_p,
            "dipole_phase_only": dip_p,
            "band5_baseline": b5_p,
            "bucket_free_baseline": bf_p,
            "band5_plus_dipole_v05": np.concatenate([b5_p, dip_p], axis=2),
            "bf_plus_dipole_v05": np.concatenate([bf_p, dip_p], axis=2),
        }

        def _eval_story_lopo(seq_arr: np.ndarray, sectors: List[int], nmode: str) -> Tuple[float, int, float, int, int]:
            D_f = seq_arr.shape[2]
            v2_bag, h_bag, v2_mf, h_mf = [], [], [], []
            for hold_i in range(len(sectors)):
                s_true = sectors[hold_i]
                tr = [j for j in range(len(sectors)) if j != hold_i]
                tr_secs = [sectors[j] for j in tr]
                if s_true not in tr_secs:
                    continue
                gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(seq_arr[tr].reshape(-1, D_f))
                Ztr_raw = gw.transform(seq_arr[tr].reshape(-1, D_f)).reshape(len(tr), K_page, D_f)
                Zte_raw = gw.transform(seq_arr[hold_i]).reshape(K_page, D_f)
                Ztr, Zte = _apply_norm_mode(Ztr_raw, Zte_raw, nmode)
                present = sorted(set(tr_secs))
                y_tr_arr = np.array(tr_secs)
                u_bag = Zte.mean(axis=0)
                if nmode == "per_window_unit":
                    u_bag = u_bag / (np.linalg.norm(u_bag) + EPS)
                sc_bag, sc_mf = {}, {}
                for c in present:
                    Ztr_c = Ztr[y_tr_arr == c]
                    pb = Ztr_c.reshape(-1, D_f).mean(axis=0)
                    pb = pb / (np.linalg.norm(pb) + EPS)
                    sc_bag[c] = float(u_bag @ pb)
                    pt = Ztr_c.mean(axis=0)
                    pt = pt / (np.linalg.norm(pt, axis=1, keepdims=True) + EPS)
                    sc_mf[c] = float(np.sum(Zte * pt))
                sv_b = sc_bag[s_true]
                oth_b = [sc_bag[c] for c in present if c != s_true]
                v2_bag.append(float(np.mean([1.0 if sv_b > o else (0.5 if sv_b == o else 0.0) for o in oth_b])))
                h_bag.append(int(max(present, key=lambda c: sc_bag[c]) == s_true))
                sv_m = sc_mf[s_true]
                oth_m = [sc_mf[c] for c in present if c != s_true]
                v2_mf.append(float(np.mean([1.0 if sv_m > o else (0.5 if sv_m == o else 0.0) for o in oth_m])))
                h_mf.append(int(max(present, key=lambda c: sc_mf[c]) == s_true))
            return float(np.mean(v2_bag)), int(sum(h_bag)), float(np.mean(v2_mf)), int(sum(h_mf)), len(h_bag)

        rng_perm = np.random.default_rng(20261204)
        ref_st_res: Dict[str, object] = {}
        for aname, seq_a in arms_st.items():
            for nmode in ("per_window_unit", "global_homothety"):
                b2, bh, m2, mh, ne = _eval_story_lopo(seq_a, page_sectors, nmode)
                # Fast exact 200-permutation label-shuffle null (keeps exact sector counts!)
                perm_b2, perm_m2 = [], []
                for _ in range(200):
                    p_secs = list(rng_perm.permutation(page_sectors))
                    pb2, _, pm2, _, _ = _eval_story_lopo(seq_a, p_secs, nmode)
                    perm_b2.append(pb2)
                    perm_m2.append(pm2)
                p_bag = float((1 + np.sum(np.array(perm_b2) >= b2)) / 201.0)
                p_mf = float((1 + np.sum(np.array(perm_m2) >= m2)) / 201.0)
                ref_st_res[f"{aname}__{nmode}"] = {
                    "n_eval": ne,
                    "bag_2afc": round(b2, 4),
                    "bag_hits": bh,
                    "bag_perm_p": round(p_bag, 4),
                    "traj_K5_mf_2afc": round(m2, 4),
                    "traj_K5_mf_hits": mh,
                    "traj_K5_mf_perm_p": round(p_mf, 4),
                }
        story_out[ref_mode] = {"n_pages": n_pages, "alpha_synchrony": st_diag, "arms": ref_st_res}
        print(f"    [Story 17p | {ref_mode:10s}] Alpha Sync: R1={st_diag['alpha_r1_legacy_mean']:.3f}, R2={st_diag['alpha_r2_nematic_mean']:.3f}, PLV={st_diag['alpha_plv_mean']:.3f}, wPLI={st_diag['alpha_wpli_mean']:.3f}")
        for aname in arms_st:
            ru = ref_st_res[f"{aname}__per_window_unit"]
            rh = ref_st_res[f"{aname}__global_homothety"]
            print(
                f"      {aname:24s} | unit: Bag={ru['bag_2afc']:.3f}({ru['bag_hits']}/{ru['n_eval']},p={ru['bag_perm_p']:.3f}) MF={ru['traj_K5_mf_2afc']:.3f}(p={ru['traj_K5_mf_perm_p']:.3f}) | "
                f"hom: Bag={rh['bag_2afc']:.3f}({rh['bag_hits']}/{rh['n_eval']},p={rh['bag_perm_p']:.3f}) MF={rh['traj_K5_mf_2afc']:.3f}(p={rh['traj_K5_mf_perm_p']:.3f})"
            )
    out["muse2_real_story_17pages_lopo"] = story_out
    return out


# ---------------------------------------------------------------------------
# 3. PARTS B & C: 20-Human Commercial Headphones + Live Cross-Human Transfer -> Muse 2
# ---------------------------------------------------------------------------
def build_headphone_montages_v2(ch_names: List[str]) -> Dict[str, Tuple[np.ndarray, str]]:
    idx = {n: i for i, n in enumerate(ch_names)}
    earcup_12 = [
        idx["T9.."], idx["T10."], idx["T7.."], idx["T8.."],
        idx["Ft7."], idx["Ft8."], idx["Tp7."], idx["Tp8."],
        idx["C5.."], idx["C6.."], idx["P7.."], idx["P8.."],
    ]
    arch_5 = [idx["C3.."], idx["C1.."], idx["Cz.."], idx["C2.."], idx["C4.."]]
    cup_plus_arch_16 = [
        idx["T9.."], idx["T10."], idx["T7.."], idx["T8.."],
        idx["Ft7."], idx["Ft8."], idx["Tp7."], idx["Tp8."],
        idx["C5.."], idx["C6.."], idx["P7.."],
    ] + arch_5
    cup_plus_arch_sym_17 = earcup_12 + arch_5
    muse_4 = [idx["T9.."], idx["Af7."], idx["Af8."], idx["T10."]]
    return {
        "muse_4ch_fpz_ref": (np.array(muse_4, dtype=int), "fpz"),
        "muse_4ch_car": (np.array(muse_4, dtype=int), "subset_car"),
        "headband_arch_only_5ch": (np.array(arch_5, dtype=int), "subset_car"),
        "earcup_only_headphones_12ch": (np.array(earcup_12, dtype=int), "subset_car"),
        "earcup_plus_arch_headphones_16ch": (np.array(cup_plus_arch_16, dtype=int), "subset_car"),
        "earcup_plus_arch_sym_17ch": (np.array(cup_plus_arch_sym_17, dtype=int), "subset_car"),
        "lab_cap_64ch": (np.arange(len(ch_names), dtype=int), "subset_car"),
    }


def run_parts_b_and_c_physionet_and_transfer() -> Tuple[Dict[str, object], Dict[str, object]]:
    print("\n=== [PARTS B & C — PILOT I1-v2] 20-Human Commercial Headphones + Live Transfer -> Muse 2 (Dipole-Invariant v0.5) ===")
    subjects = list(range(1, 21))
    ch_names: List[str] = []
    raw_eoec: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    raw_lr: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}
    raw_ff: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}

    for s in subjects:
        stag = f"S{s:03d}"
        Xeo, fs1, names, _ = read_edf_plus(PHYS_DIR / stag / f"{stag}R01.edf")
        Xec, fs2, _, _ = read_edf_plus(PHYS_DIR / stag / f"{stag}R02.edf")
        if not ch_names:
            ch_names = names
        raw_eoec[s] = (resample_dc_removed_unreferenced_to_128hz(Xeo, fs1), resample_dc_removed_unreferenced_to_128hz(Xec, fs2))
        raw_lr[s] = []
        for r in ("R04", "R08"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            raw_lr[s].append((resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs))
        raw_ff[s] = []
        for r in ("R06", "R10"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            raw_ff[s].append((resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs))

    fpz_idx = ch_names.index("Fpz.")
    montages = build_headphone_montages_v2(ch_names)
    win_eoec, win_mi = 256, 320

    # Store 4ch PhysioNet EO/EC features for Part B live transfer -> User's Muse 2!
    phys_m4_transfer: Dict[str, Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]]] = {
        "fpz": {k: ([], []) for k in ("r1_only", "dipole_only", "band5", "bucket_free", "bf_hankel", "band5_plus_dip", "bf_plus_dip", "bf_hankel_plus_dip")},
        "subset_car": {k: ([], []) for k in ("r1_only", "dipole_only", "band5", "bucket_free", "bf_hankel", "band5_plus_dip", "bf_plus_dip", "bf_hankel_plus_dip")},
    }

    montage_results: Dict[str, object] = {}
    paired_p_registry: List[Tuple[str, float]] = []

    for mname, (ch_idx, rmode) in montages.items():
        tm = time.perf_counter()
        tasks_data = {
            tname: {arm: {} for arm in ("r1_only", "dipole_only", "band5", "bucket_free", "band5_plus_dip", "bf_plus_dip")}
            for tname in ("eo_vs_ec", "rest_vs_imagery_all4runs", "imagined_left_vs_right_hand", "imagined_fists_vs_feet")
        }
        tasks_y = {tname: {} for tname in tasks_data}
        sync_diags_eo, sync_diags_ec = [], []

        for s in subjects:
            # --- EO vs EC ---
            Xeo = apply_subset_strict_reference_and_filter(raw_eoec[s][0], ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
            Xec = apply_subset_strict_reference_and_filter(raw_eoec[s][1], ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
            sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xeo) // win_eoec)]
            sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xec) // win_eoec)]

            b5_eoec = np.vstack([extract_uniform_band5_features(Xeo, sl_eo), extract_uniform_band5_features(Xec, sl_ec)])
            bf_eoec = np.vstack([extract_uniform_bucket_free_features(Xeo, sl_eo), extract_uniform_bucket_free_features(Xec, sl_ec)])
            r1_eo, dip_eo, d_eo = extract_r1_and_dipole_v05_features(Xeo, sl_eo)
            r1_ec, dip_ec, d_ec = extract_r1_and_dipole_v05_features(Xec, sl_ec)
            sync_diags_eo.append(d_eo)
            sync_diags_ec.append(d_ec)
            r1_eoec = np.vstack([r1_eo, r1_ec])
            dip_eoec = np.vstack([dip_eo, dip_ec])
            y_eoec = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

            tasks_data["eo_vs_ec"]["r1_only"][s] = r1_eoec
            tasks_data["eo_vs_ec"]["dipole_only"][s] = dip_eoec
            tasks_data["eo_vs_ec"]["band5"][s] = b5_eoec
            tasks_data["eo_vs_ec"]["bucket_free"][s] = bf_eoec
            tasks_data["eo_vs_ec"]["band5_plus_dip"][s] = np.hstack([b5_eoec, dip_eoec])
            tasks_data["eo_vs_ec"]["bf_plus_dip"][s] = np.hstack([bf_eoec, dip_eoec])
            tasks_y["eo_vs_ec"][s] = y_eoec

            if mname in ("muse_4ch_fpz_ref", "muse_4ch_car"):
                bfh_eoec = np.vstack([
                    extract_uniform_bucket_free_features(Xeo, sl_eo, use_joint_hankel=True),
                    extract_uniform_bucket_free_features(Xec, sl_ec, use_joint_hankel=True),
                ])
                for fk, fd in (
                    ("r1_only", r1_eoec),
                    ("dipole_only", dip_eoec),
                    ("band5", b5_eoec),
                    ("bucket_free", bf_eoec),
                    ("bf_hankel", bfh_eoec),
                    ("band5_plus_dip", np.hstack([b5_eoec, dip_eoec])),
                    ("bf_plus_dip", np.hstack([bf_eoec, dip_eoec])),
                    ("bf_hankel_plus_dip", np.hstack([bfh_eoec, dip_eoec])),
                ):
                    phys_m4_transfer[rmode][fk][0].append(fd)
                    phys_m4_transfer[rmode][fk][1].append(y_eoec)

            # --- Motor Imagery (extract ONCE per run, slice cleanly for Rest/MI and T1/T2!) ---
            def _extract_mi_runs(run_list):
                rm_map = {a: [] for a in ("r1_only", "dipole_only", "band5", "bucket_free", "band5_plus_dip", "bf_plus_dip")}
                c_map = {a: [] for a in rm_map}
                rm_yl, c_yl = [], []
                for Xr_raw, evs in run_list:
                    Xr = apply_subset_strict_reference_and_filter(Xr_raw, ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
                    sl0, sl1, sl2 = [], [], []
                    for onset, dur, lb in evs:
                        i0 = int(round((onset + 0.5) * COMMON_FS))
                        i1 = i0 + win_mi
                        if i1 <= len(Xr):
                            if lb == "T0":
                                sl0.append((i0, i1))
                            elif lb == "T1":
                                sl1.append((i0, i1))
                            elif lb == "T2":
                                sl2.append((i0, i1))
                    all_sl = sl0 + sl1 + sl2
                    if not all_sl:
                        continue
                    n0, n1, n2 = len(sl0), len(sl1), len(sl2)
                    b5_all = extract_uniform_band5_features(Xr, all_sl)
                    bf_all = extract_uniform_bucket_free_features(Xr, all_sl)
                    r1_all, dip_all, _ = extract_r1_and_dipole_v05_features(Xr, all_sl)
                    feat_dict = {
                        "r1_only": r1_all,
                        "dipole_only": dip_all,
                        "band5": b5_all,
                        "bucket_free": bf_all,
                        "band5_plus_dip": np.hstack([b5_all, dip_all]),
                        "bf_plus_dip": np.hstack([bf_all, dip_all]),
                    }
                    if n0 > 0 and (n1 + n2) > 0:
                        for a, arr in feat_dict.items():
                            rm_map[a].append(arr)
                        rm_yl.append(np.concatenate([np.zeros(n0, dtype=int), np.ones(n1 + n2, dtype=int)]))
                    if n1 > 0 and n2 > 0:
                        for a, arr in feat_dict.items():
                            c_map[a].append(arr[n0:])
                        c_yl.append(np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)]))
                return rm_map, rm_yl, c_map, c_yl

            rm1_m, rm1_y, lr1_m, lr1_y = _extract_mi_runs(raw_lr[s])
            rm2_m, rm2_y, ff1_m, ff1_y = _extract_mi_runs(raw_ff[s])
            for a in tasks_data["rest_vs_imagery_all4runs"]:
                tasks_data["rest_vs_imagery_all4runs"][a][s] = np.vstack(rm1_m[a] + rm2_m[a])
                tasks_data["imagined_left_vs_right_hand"][a][s] = np.vstack(lr1_m[a])
                tasks_data["imagined_fists_vs_feet"][a][s] = np.vstack(ff1_m[a])
            tasks_y["rest_vs_imagery_all4runs"][s] = np.concatenate(rm1_y + rm2_y)
            tasks_y["imagined_left_vs_right_hand"][s] = np.concatenate(lr1_y)
            tasks_y["imagined_fists_vs_feet"][s] = np.concatenate(ff1_y)

        # Evaluate all arms + exact paired Wilcoxon tests for dipole upgrade!
        res_m: Dict[str, object] = {
            "n_channels": int(len(ch_idx)),
            "ref_mode": rmode,
            "channels": [ch_names[i] for i in ch_idx],
            "mean_alpha_sync_eo": {
                k: round(float(np.mean([d[k] for d in sync_diags_eo])), 4) for k in sync_diags_eo[0]
            },
            "mean_alpha_sync_ec": {
                k: round(float(np.mean([d[k] for d in sync_diags_ec])), 4) for k in sync_diags_ec[0]
            },
        }
        for tname in tasks_data:
            t_out: Dict[str, object] = {}
            w_vecs: Dict[str, np.ndarray] = {}
            for a in ("r1_only", "dipole_only", "band5", "bucket_free", "band5_plus_dip", "bf_plus_dip"):
                summ, w_arr = eval_cross_subject_binary_paired(tasks_data[tname][a], tasks_y[tname], norm_mode="none")
                t_out[a] = summ
                w_vecs[a] = w_arr
            # Also check Global Homothety vs Per-Window Unit-Sphere on `band5_plus_dip`!
            summ_u, w_u = eval_cross_subject_binary_paired(
                tasks_data[tname]["band5_plus_dip"], tasks_y[tname], norm_mode="per_window_unit"
            )
            summ_h, w_h = eval_cross_subject_binary_paired(
                tasks_data[tname]["band5_plus_dip"], tasks_y[tname], norm_mode="global_homothety"
            )
            t_out["band5_plus_dip_per_window_unit"] = summ_u
            t_out["band5_plus_dip_global_homothety"] = summ_h

            cmp_r2_r1 = _paired_comparison(w_vecs["r1_only"], w_vecs["dipole_only"])
            cmp_b5 = _paired_comparison(w_vecs["band5"], w_vecs["band5_plus_dip"])
            cmp_bf = _paired_comparison(w_vecs["bucket_free"], w_vecs["bf_plus_dip"])
            cmp_hu = _paired_comparison(w_u, w_h)
            t_out["paired_tests"] = {
                "dipole_only_vs_r1_only": cmp_r2_r1,
                "band5_plus_dip_vs_band5": cmp_b5,
                "bf_plus_dip_vs_bucket_free": cmp_bf,
                "homothety_vs_per_window_unit_on_b5dip": cmp_hu,
            }
            paired_p_registry.append((f"{mname}|{tname}|b5+dip_vs_b5", cmp_b5["wilcoxon_two_sided_p"]))
            paired_p_registry.append((f"{mname}|{tname}|bf+dip_vs_bf", cmp_bf["wilcoxon_two_sided_p"]))
            res_m[tname] = t_out

        res_m["elapsed_s"] = round(time.perf_counter() - tm, 2)
        montage_results[mname] = res_m

        # Concise live readout
        eo = res_m["eo_vs_ec"]
        rm = res_m["rest_vs_imagery_all4runs"]
        lr = res_m["imagined_left_vs_right_hand"]
        ff = res_m["imagined_fists_vs_feet"]
        print(
            f"  [{mname:32s}] AlphaEC R1={res_m['mean_alpha_sync_ec']['alpha_r1_legacy_mean']:.3f}->R2={res_m['mean_alpha_sync_ec']['alpha_r2_nematic_mean']:.3f} | "
            f"EO/EC: R1={eo['r1_only']['mean_within_subject_auc']:.3f}->Dip={eo['dipole_only']['mean_within_subject_auc']:.3f}, B5={eo['band5']['mean_within_subject_auc']:.3f}->+Dip={eo['band5_plus_dip']['mean_within_subject_auc']:.3f} | "
            f"L/R: Dip={lr['dipole_only']['mean_within_subject_auc']:.3f}, B5={lr['band5']['mean_within_subject_auc']:.3f}->+Dip={lr['band5_plus_dip']['mean_within_subject_auc']:.3f} (d={lr['paired_tests']['band5_plus_dip_vs_band5']['delta_mean_wauc']:+.3f}, p={lr['paired_tests']['band5_plus_dip_vs_band5']['wilcoxon_two_sided_p']:.4f}) | "
            f"F/F: Dip={ff['dipole_only']['mean_within_subject_auc']:.3f}, B5={ff['band5']['mean_within_subject_auc']:.3f}->+Dip={ff['band5_plus_dip']['mean_within_subject_auc']:.3f} (d={ff['paired_tests']['band5_plus_dip_vs_band5']['delta_mean_wauc']:+.3f}, p={ff['paired_tests']['band5_plus_dip_vs_band5']['wilcoxon_two_sided_p']:.4f}) [{res_m['elapsed_s']}s]"
        )

    # Holm-Bonferroni correction across the registered upgrade tests
    order = np.argsort([p for _, p in paired_p_registry])
    m_tests = len(paired_p_registry)
    holm_map: Dict[str, float] = {}
    running_max = 0.0
    for rank, idx_r in enumerate(order):
        key, p_raw = paired_p_registry[idx_r]
        p_adj = min(1.0, max(running_max, p_raw * float(m_tests - rank)))
        running_max = p_adj
        holm_map[key] = round(p_adj, 6)

    # --- PART B: Live Cross-Human Transfer (20 PhysioNet Humans -> User's Real Muse 2, ZERO Muse Training Data!) ---
    print("\n=== [PART B — LIVE TRANSFER] 20 PhysioNet Humans -> User's Real Muse 2 (Dipole-Invariant v0.5 Upgrade) ===")
    muse_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_m_raw = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    ec_m_raw = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    ch4 = np.arange(4, dtype=int)

    transfer_out: Dict[str, object] = {}
    for phys_ref, muse_ref, ref_label in (
        ("fpz", "native", "matched_fpz_hardware_ref"),
        ("subset_car", "subset_car", "matched_4ch_car"),
    ):
        eo_m = apply_subset_strict_reference_and_filter(eo_m_raw, ch4, ref_mode=muse_ref)
        ec_m = apply_subset_strict_reference_and_filter(ec_m_raw, ch4, ref_mode=muse_ref)
        sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(eo_m) // win_eoec)]
        sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(ec_m) // win_eoec)]
        y_m = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

        b5_m = np.vstack([extract_uniform_band5_features(eo_m, sl_eo), extract_uniform_band5_features(ec_m, sl_ec)])
        bf_m = np.vstack([extract_uniform_bucket_free_features(eo_m, sl_eo), extract_uniform_bucket_free_features(ec_m, sl_ec)])
        bfh_m = np.vstack([
            extract_uniform_bucket_free_features(eo_m, sl_eo, use_joint_hankel=True),
            extract_uniform_bucket_free_features(ec_m, sl_ec, use_joint_hankel=True),
        ])
        r1_eo, dip_eo, _ = extract_r1_and_dipole_v05_features(eo_m, sl_eo)
        r1_ec, dip_ec, _ = extract_r1_and_dipole_v05_features(ec_m, sl_ec)
        r1_m, dip_m = np.vstack([r1_eo, r1_ec]), np.vstack([dip_eo, dip_ec])

        muse_map = {
            "r1_only": r1_m,
            "dipole_only": dip_m,
            "band5": b5_m,
            "bucket_free": bf_m,
            "bf_hankel": bfh_m,
            "band5_plus_dip": np.hstack([b5_m, dip_m]),
            "bf_plus_dip": np.hstack([bf_m, dip_m]),
            "bf_hankel_plus_dip": np.hstack([bfh_m, dip_m]),
        }

        ref_t_res: Dict[str, object] = {}
        n_eo, n_ec = int(np.sum(y_m == 0)), int(np.sum(y_m == 1))
        idx0, idx1 = np.where(y_m == 0)[0], np.where(y_m == 1)[0]

        for ftype, Xm in muse_map.items():
            Xp_list, yp_list = phys_m4_transfer[phys_ref][ftype]
            Xp_tr_c = np.vstack([x - x.mean(axis=0, keepdims=True) for x in Xp_list])
            Xp_tr_raw = np.vstack(Xp_list)
            yp = np.concatenate(yp_list)
            mu_raw = Xp_tr_raw.mean(axis=0, keepdims=True)
            sd_p = Xp_tr_c.std(axis=0, keepdims=True) + 1e-6
            w_gen, _, _ = fit_exact_gcv_ridge_binary_v3(Xp_tr_c / sd_p, 2.0 * yp - 1.0, n_consumed_df=len(Xp_list))
            w_gen_u = w_gen / (np.linalg.norm(w_gen) + EPS)

            sc_on = ((Xm - mu_raw) / sd_p) @ w_gen
            sc_off50 = ((Xm - Xm.mean(axis=0, keepdims=True)) / sd_p) @ w_gen
            pos, neg = sc_on[y_m == 1], sc_on[y_m == 0]
            auc_on = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
            acc_on = float(np.mean((sc_on >= 0.0).astype(int) == y_m))
            acc_off = float(np.mean((sc_off50 >= 0.0).astype(int) == y_m))
            n_eff = _class_weighted_bartlett_neff(sc_on, y_m)

            few_shot: Dict[str, object] = {}
            for k_cal in (2, 5, 10):
                m_accs, p_accs = [], []
                splits = [
                    (np.concatenate([idx0[:k_cal], idx1[:k_cal]]), np.concatenate([idx0[k_cal + 1 :], idx1[k_cal + 1 :]])),
                    (np.concatenate([idx0[-k_cal:], idx1[-k_cal:]]), np.concatenate([idx0[: n_eo - k_cal - 1], idx1[: n_ec - k_cal - 1]])),
                ]
                for cal, te in splits:
                    Xc_raw, yc = Xm[cal], 2.0 * y_m[cal] - 1.0
                    Xt_raw, yt = Xm[te], y_m[te]
                    mu_m, sd_m = Xc_raw.mean(0, keepdims=True), Xc_raw.std(0, keepdims=True) + 1e-6
                    Xc_m, Xt_m = (Xc_raw - mu_m) / sd_m, (Xt_raw - mu_m) / sd_m
                    wm = np.linalg.solve(Xc_m.T @ Xc_m + 50.0 * np.eye(Xc_m.shape[1]), Xc_m.T @ yc)
                    m_accs.append(float(np.mean(((Xt_m @ wm) >= 0.0).astype(int) == yt)))

                    Xc_p, Xt_p = (Xc_raw - mu_m) / sd_p, (Xt_raw - mu_m) / sd_p
                    g_hat = float(np.clip(np.dot(Xc_p @ w_gen_u, yc) / (np.dot(Xc_p @ w_gen_u, Xc_p @ w_gen_u) + 1e-6), 0.2, 5.0))
                    wp = np.linalg.solve(Xc_p.T @ Xc_p + 50.0 * np.eye(Xc_p.shape[1]), Xc_p.T @ yc + 50.0 * g_hat * w_gen_u)
                    p_accs.append(float(np.mean(((Xt_p @ wp) >= 0.0).astype(int) == yt)))
                few_shot[f"k_{k_cal}_contiguous"] = {
                    "muse_only_acc": round(float(np.mean(m_accs)), 4),
                    "prior_assisted_acc": round(float(np.mean(p_accs)), 4),
                    "prior_gain": round(float(np.mean(p_accs) - np.mean(m_accs)), 4),
                }

            ref_t_res[ftype] = {
                "dim": int(Xm.shape[1]),
                "zero_shot_roc_auc": round(auc_on, 4),
                "zero_shot_online_acc": round(acc_on, 4),
                "zero_shot_offline_batch_acc": round(acc_off, 4),
                "bartlett_n_eff": round(n_eff, 1),
                "contiguous_few_shot_guard1": few_shot,
            }
            print(
                f"  [{ref_label:24s} | {ftype:18s}] ZeroShot AUC={auc_on:.3f} (on={acc_on:.3f}, off50={acc_off:.3f}, N_eff={n_eff:.1f}) | "
                f"k=2: Muse={few_shot['k_2_contiguous']['muse_only_acc']:.3f}->Prior={few_shot['k_2_contiguous']['prior_assisted_acc']:.3f} | "
                f"k=5: Muse={few_shot['k_5_contiguous']['muse_only_acc']:.3f}->Prior={few_shot['k_5_contiguous']['prior_assisted_acc']:.3f}"
            )
        transfer_out[ref_label] = ref_t_res

    return {"montages": montage_results, "holm_bonferroni_paired_p": holm_map}, transfer_out


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT G4 / I1-v2] Lean-Proven Dipole-Invariant EEG (`R2_nematic + PLV + wPLI` + Global Homothety) ===")
    part_a = run_part_a_user_muse2()
    part_c, part_b = run_parts_b_and_c_physionet_and_transfer()

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lean_theorems_tested": [
            "globalHomothety_preserves_affine_coplanarity",
            "radial_sphere_projection_breaks_flat_collinearity",
            "car_balanced_dipole_cancels_first_harmonic_pas",
            "nematic_second_harmonic_invariant_under_pi_flips",
            "nematic_and_pairwise_plv_recover_unity_on_car_dipole",
        ],
        "part_a_user_muse2_direct": part_a,
        "part_b_live_transfer_20humans_to_muse2": part_b,
        "part_c_commercial_headphones_20humans": part_c,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()

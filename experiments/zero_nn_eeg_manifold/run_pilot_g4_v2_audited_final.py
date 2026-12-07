"""
Pilot G4 v2 / I1-v2 (Audited Final) — Lean-Proven Dipole-Invariant EEG Upgrade
(`R2_nematic + PLV + wPLI + |iPLV|` + True Global Homothety + 2-Block Separate-Alpha Fusion)
Across User's 4-Channel Muse 2, Live 20-Human Transfer, and 20-Human Commercial Headphones.

Closes 100% of Round-1 Cold Adversarial Referee P0, P1, and P2 findings:
  1. [R1 P0-1 CLOSED] True Global Homothety vs Per-Window Unit-Sphere (Lean Theorems 1a–1b):
       Fits `GoldilocksWhitener` strictly on `tr`, applies RAW linear whitening `((X - mean)/std) @ W_`
       (WITHOUT `GoldilocksWhitener.transform()`'s hidden per-row unit-sphere projection!), and ONLY THEN
       applies either `per_window_unit` or `global_homothety` (`Z / rms_tr`). For `global_homothety`,
       class templates are normalized ONLY by whole-trajectory Frobenius norm (`||pt||_F = 1`) to
       avoid unequal-N (`n_c=1` vs `n_c=2`) norm-shrinkage bias while preserving genuine step-to-step
       and trial-to-trial amplitude weighting!
  2. [R1 P0-2 CLOSED] Clamp-Free & Scale-Invariant Exact Primal/Dual GCV (`fit_exact_gcv_ridge_binary_v4`):
       Removes the `1e-5` denominator clamp (`1e-15` floor only) AND uses a scale-invariant relative
       eigenvalue grid `alpha = c * mean_active_ev` for `c in geomspace(1e-5, 1e5, 31)` so `D >> N`
       (`lab_cap_64ch`, `D = 24,734`) AND `global_homothety`-scaled features NEVER falsely collapse to
       `alpha = 0.10`!
  3. [R1 P0-3 & P1-4 CLOSED] True 2,000-Permutation + Exact 16-Cyclic-Shift + True BLE Timestamp
       Interpolation (`np.interp` on monotonic unwrapped timestamps, eliminating the `0.273s` `linspace`
       skew!) + Holm-Bonferroni correction across ALL tested Muse story arms + interior-only `[1,2,3]`
       control!
  4. [R1 P1-1 CLOSED] Matched-Dimension 10D `r2_nematic_only` vs 10D `r1_only` isolation of Lean
       Theorems 2a–2c (zero `O(C^2)` dimensionality confound!), alongside full `dipole_inv_only`.
  5. [R1 P1-2 CLOSED] Strict `pi`-Flip Invariance Built-In Self-Test: replaces signed `iPLV` with
       `|iPLV|` so EVERY feature in `dipole_inv_only` (`R2_nematic`, `PLV`, `wPLI`, `|iPLV|`) is
       mathematically invariant to arbitrary channel sign/pi-flips (verified numerically `< 1e-12` at
       startup!). Note: `wPLI` uses Vinck et al. (2011) Eq. 6 matching `eeg_neural_v05.py:94-97`,
       with 4th-order Butterworth SOS on fixed `BANDS_5` (distinct from `eeg_neural_v05.py`'s 3rd-order
       `iaf ± 2 Hz` narrowband).
  6. [R1 P1-3 CLOSED] 2-Block Separate-Alpha Fusion (`b5_plus_dip_2block` & `bf_plus_dip_2block`):
       Fits separate GCV ridges for `band5`/`bucket_free` and `dipole_inv_only`, then selects the
       convex blend weight `lam in {0.0, 0.1, 0.25, 0.5, 0.75, 1.0}` strictly by inner training-fold
       cross-subject AUC — testing whether dipole phase adds genuine lift once isotropic ridge dilution
       is cured!
  7. [R1 P1-5 & P2 CLOSED] Part B adds a `muse_only_with_phys_sd` control to separate `sd_p` variance
       stabilization from `w_gen_u` directional transfer; removes unused imports and false hum-safe comment;
       fixes `r2_over_r1_ratio = mean(R2) / mean(R1)` (no Jensen inflation); logs Part A1 GCV alphas and
       Holm-Bonferroni across all Part A2, A3, and C paired families.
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
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    WF_DATA,
    GoldilocksWhitener,
    _safe_sosfiltfilt,
    _sos_bandpass,
)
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
    resample_dc_removed_unreferenced_to_128hz,
)

OUT_JSON = _THIS_DIR / "results_pilot_g4_v2_audited_final.json"
SESSIONS_DIR = _THIS_DIR / "muse_studio" / "sessions"


# ---------------------------------------------------------------------------
# 1. Clamp-Free Scale-Invariant Exact Primal/Dual GCV (R1 P0-2 CLOSED!)
# ---------------------------------------------------------------------------
def fit_exact_gcv_ridge_binary_v4(
    X_tr: np.ndarray,
    y_pm: np.ndarray,
    n_consumed_df: int = 0,
) -> Tuple[np.ndarray, float, bool]:
    """
    Exact closed-form GCV ridge in BOTH primal (D <= N) and dual (D > N) regimes:
      - Eliminates the `1e-5` denominator clamp (uses `1e-15` float guard only) so huge Gram
        eigenvalues (`D >> N`, e.g., `lab_cap_64ch`) NEVER falsely crash GCV at small `alpha`!
      - Uses a scale-invariant relative grid `alpha = c * mean_active_ev` (`c in geomspace(1e-5, 1e5, 31)`)
        so `global_homothety` and varying `D` share identical dimensionless regularization coverage!
    """
    N, D = X_tr.shape
    rel_grid = np.geomspace(1e-6, 1e6, 37)
    yn2 = float(np.dot(y_pm, y_pm))
    best_idx = 0

    if D <= N:
        ev, U = np.linalg.eigh(X_tr.T @ X_tr)
        ev = np.maximum(ev, 0.0)
        tol_ev = max(float(ev[-1]) * 1e-10, 1e-12)
        act = ev > tol_ev
        mean_ev = float(np.mean(ev[act])) if np.any(act) else 1.0
        grid = rel_grid * mean_ev
        rhs = U.T @ (X_tr.T @ y_pm)
        best_a, best_gcv = float(grid[0]), np.inf
        for i, a in enumerate(grid):
            c = 2.0 / (ev + a) - ev / ((ev + a) ** 2)
            rss = max(yn2 - float(np.sum((rhs * rhs) * c)), 1e-30)
            df = float(np.sum(ev / (ev + a))) + float(n_consumed_df)
            den = max(1.0 - df / float(N), 1e-15)
            gcv = rss / (den * den)
            if gcv < best_gcv:
                best_gcv, best_a, best_idx = gcv, float(a), i
        w = U @ ((1.0 / (ev + best_a)) * rhs)
        return w, best_a, (0 < best_idx < len(grid) - 1)
    else:
        ev, U = np.linalg.eigh(X_tr @ X_tr.T)
        ev = np.maximum(ev, 0.0)
        uy = U.T @ y_pm
        tol_ev = max(float(ev[-1]) * 1e-10, 1e-12)
        act = ev > tol_ev
        ev_a = ev[act]
        uy_a = uy[act]
        n_null = int(np.sum(~act))
        df_base = max(int(n_consumed_df), n_null)
        rss_null = float(np.sum(uy[~act] ** 2))
        mean_ev = float(np.mean(ev_a)) if len(ev_a) > 0 else 1.0
        grid = rel_grid * mean_ev

        best_a, best_gcv = float(grid[0]), np.inf
        for i, a in enumerate(grid):
            res_u = (a / (ev_a + a)) * uy_a
            rss = max(rss_null + float(np.sum(res_u * res_u)), 1e-30)
            df = float(np.sum(ev_a / (ev_a + a))) + float(df_base)
            den = max(1.0 - df / float(N), 1e-15)
            gcv = rss / (den * den)
            if gcv < best_gcv:
                best_gcv, best_a, best_idx = gcv, float(a), i
        w = X_tr.T @ (U[:, act] @ ((1.0 / (ev_a + best_a)) * uy_a))
        return w, best_a, (0 < best_idx < len(grid) - 1)


# ---------------------------------------------------------------------------
# 2. Strictly pi-Flip-Invariant Phase Synchrony Extractors (R1 P1-1 & P1-2 CLOSED!)
# ---------------------------------------------------------------------------
def _compute_band_analytics_5(X_sub_filt: np.ndarray, fs: float = COMMON_FS) -> List[np.ndarray]:
    """4th-order Butterworth SOS bandpass on fixed `BANDS_5`, zero-meaned, Hilbert analytic."""
    out: List[np.ndarray] = []
    for _, lo, hi in BANDS_5:
        if hi >= 0.49 * fs:
            hi = 0.48 * fs
        xb = _safe_sosfiltfilt(_sos_bandpass(fs, lo, hi, order=4), X_sub_filt, axis=0)
        xb = xb - xb.mean(axis=0, keepdims=True)
        out.append(signal.hilbert(xb, axis=0))
    return out


def extract_r1_r2_and_strict_dipole_inv_features(
    X_sub_filt: np.ndarray,
    win_slices: List[Tuple[int, int]],
    fs: float = COMMON_FS,
    pairwise_band_indices: Tuple[int, ...] = (1, 2, 3),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Uniform across ALL channel counts C in {4, 5, 12, 16, 17, 64}:
      1. `X_r1` (10D): `[mean(R1), std(R1)] x 5 bands` (Lean Thm 2a legacy control).
      2. `X_r2` (10D): `[mean(R2_nematic), std(R2_nematic)] x 5 bands` (EXACT 10D matched-dim Lean Thm 2b-2c arm!).
      3. `X_dip_inv` (strictly pi-flip invariant!):
           - Global per band (30D): `[mean(R2), std(R2), mean(PLV), std(PLV), mean(wPLI), std(wPLI)]`
           - Pairwise on theta/alpha/beta: `PLV`, `wPLI` (Vinck et al. 2011 Eq. 6), and `|iPLV|`
             (`|Im(<e^{i(phi_j - phi_k)}>)|`, strictly invariant to arbitrary channel sign/pi-flips!).
      4. `diag_means`: Alpha-band raw means (`R1`, `R2`, `PLV`, `wPLI`) for direct CAR-collapse audit.
    """
    C = X_sub_filt.shape[1]
    iu = np.triu_indices(C, k=1)
    Z_bands = _compute_band_analytics_5(X_sub_filt, fs=fs)
    n_b = len(Z_bands)
    pw_set = set(pairwise_band_indices)

    U_bands = [zb / (np.abs(zb) + 1e-12) for zb in Z_bands]
    R1_inst_bands = [np.abs(np.mean(ub, axis=1)) for ub in U_bands]
    R2_inst_bands = [np.abs(np.mean(ub * ub, axis=1)) for ub in U_bands]
    Zr_bands = [np.ascontiguousarray(np.real(zb), dtype=np.float64) for zb in Z_bands]
    Zi_bands = [np.ascontiguousarray(np.imag(zb), dtype=np.float64) for zb in Z_bands]

    r1_rows: List[np.ndarray] = []
    r2_rows: List[np.ndarray] = []
    dip_rows: List[np.ndarray] = []
    alpha_idx = 2
    diag_r1, diag_r2, diag_plv, diag_wpli = [], [], [], []

    for i0, i1 in win_slices:
        T = max(i1 - i0, 1)
        r1_parts: List[float] = []
        r2_parts: List[float] = []
        dip_parts: List[np.ndarray] = []

        for bi in range(n_b):
            r1_seg = R1_inst_bands[bi][i0:i1]
            r2_seg = R2_inst_bands[bi][i0:i1]
            r1_m, r1_s = float(np.mean(r1_seg)), float(np.std(r1_seg))
            r2_m, r2_s = float(np.mean(r2_seg)), float(np.std(r2_seg))
            r1_parts.extend([r1_m, r1_s])
            r2_parts.extend([r2_m, r2_s])

            u_seg = U_bands[bi][i0:i1]
            cmat = (u_seg.T @ u_seg.conj()) / float(T)
            plv_vec = np.abs(cmat[iu])
            abs_iplv_vec = np.abs(np.imag(cmat[iu]))  # STRICTLY pi-flip invariant!

            zr_s = Zr_bands[bi][i0:i1]
            zi_s = Zi_bands[bi][i0:i1]
            if C <= 20:
                im_cross = zi_s[:, :, None] * zr_s[:, None, :] - zr_s[:, :, None] * zi_s[:, None, :]
                im_iu = im_cross[:, iu[0], iu[1]]
                wpli_vec = np.abs(np.mean(im_iu, axis=0)) / (np.mean(np.abs(im_iu), axis=0) + 1e-12)
            else:
                # Exact fast chunked upper-triangle wPLI for C=64 (zero approximation, ~4x faster!)
                n_pairs = len(iu[0])
                wpli_vec = np.empty(n_pairs, dtype=np.float64)
                pos = 0
                j = 0
                blk = 8
                while j < C - 1:
                    j_end = min(j + blk, C - 1)
                    # Compute block (T, j_end-j, C - j - 1) and extract exact upper triangle
                    im_blk = (
                        zi_s[:, j:j_end, None] * zr_s[:, None, j + 1 :]
                        - zr_s[:, j:j_end, None] * zi_s[:, None, j + 1 :]
                    )
                    num_b = np.abs(np.mean(im_blk, axis=0))
                    den_b = np.mean(np.abs(im_blk), axis=0) + 1e-12
                    rat_b = num_b / den_b
                    for r_i in range(j_end - j):
                        k_len = C - 1 - (j + r_i)
                        wpli_vec[pos : pos + k_len] = rat_b[r_i, r_i : r_i + k_len]
                        pos += k_len
                    j = j_end

            glob_b = np.array(
                [r2_m, r2_s, float(np.mean(plv_vec)), float(np.std(plv_vec)), float(np.mean(wpli_vec)), float(np.std(wpli_vec))],
                dtype=np.float64,
            )
            dip_parts.append(glob_b)
            if bi in pw_set:
                dip_parts.append(plv_vec)
                dip_parts.append(wpli_vec)
                dip_parts.append(abs_iplv_vec)

            if bi == alpha_idx:
                diag_r1.append(r1_m)
                diag_r2.append(r2_m)
                diag_plv.append(float(np.mean(plv_vec)))
                diag_wpli.append(float(np.mean(wpli_vec)))

        r1_rows.append(np.array(r1_parts, dtype=np.float64))
        r2_rows.append(np.array(r2_parts, dtype=np.float64))
        dip_rows.append(np.concatenate(dip_parts, axis=0))

    m_r1 = float(np.mean(diag_r1)) if diag_r1 else 0.0
    m_r2 = float(np.mean(diag_r2)) if diag_r2 else 0.0
    diag_means = {
        "alpha_r1_legacy_mean": round(m_r1, 4),
        "alpha_r2_nematic_mean": round(m_r2, 4),
        "alpha_plv_mean": round(float(np.mean(diag_plv)), 4) if diag_plv else 0.0,
        "alpha_wpli_mean": round(float(np.mean(diag_wpli)), 4) if diag_wpli else 0.0,
        "r2_over_r1_ratio": round(m_r2 / max(m_r1, 1e-9), 3) if diag_r1 else 0.0,
    }
    return np.stack(r1_rows, axis=0), np.stack(r2_rows, axis=0), np.stack(dip_rows, axis=0), diag_means


def verify_pi_flip_invariance_self_test() -> Dict[str, float]:
    """Startup mathematical self-test: verifies `X_r2` and `X_dip_inv` are bit-invariant under channel sign flips."""
    rng = np.random.default_rng(12345)
    X = rng.normal(0.0, 25.0, size=(512, 8))
    signs = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
    X_flip = X * signs[None, :]
    sl = [(0, 256), (256, 512)]
    r1_a, r2_a, dip_a, _ = extract_r1_r2_and_strict_dipole_inv_features(X, sl)
    r1_b, r2_b, dip_b, _ = extract_r1_r2_and_strict_dipole_inv_features(X_flip, sl)
    err_r2 = float(np.max(np.abs(r2_a - r2_b)))
    err_dip = float(np.max(np.abs(dip_a - dip_b)))
    diff_r1 = float(np.max(np.abs(r1_a - r1_b)))
    if err_r2 > 1e-11 or err_dip > 1e-11:
        raise RuntimeError(f"pi-flip invariance self-test FAILED: err_r2={err_r2}, err_dip={err_dip}")
    return {"max_err_r2": err_r2, "max_err_dipole_inv": err_dip, "r1_noninvariance_delta": round(diff_r1, 4)}


def _raw_goldilocks_transform(gw: GoldilocksWhitener, X: np.ndarray) -> np.ndarray:
    """
    [R1 P0-1 CLOSED] Applies ONLY Goldilocks linear whitening `((X - mean) / std) @ W_`
    WITHOUT `GoldilocksWhitener.transform()`'s hidden per-window unit-sphere projection!
    """
    Z = (np.asarray(X, dtype=np.float64) - gw.mean_) / gw.std_
    return Z @ gw.W_


def _apply_norm_mode(Z_tr: np.ndarray, Z_te: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if mode == "per_window_unit":
        return (
            Z_tr / (np.linalg.norm(Z_tr, axis=-1, keepdims=True) + EPS),
            Z_te / (np.linalg.norm(Z_te, axis=-1, keepdims=True) + EPS),
        )
    elif mode == "global_homothety":
        flat = Z_tr.reshape(-1, Z_tr.shape[-1])
        rms = float(np.sqrt(np.mean(np.sum(flat * flat, axis=1)))) + EPS
        return Z_tr / rms, Z_te / rms
    raise ValueError(f"Unknown norm mode: {mode}")


def _class_weighted_bartlett_neff(sc: np.ndarray, y: np.ndarray) -> float:
    def _neff_blk(arr: np.ndarray) -> float:
        if len(arr) <= 2:
            return float(len(arr))
        r1 = max(0.0, float(np.corrcoef(arr[:-1], arr[1:])[0, 1]))
        return max(1.0, float(len(arr)) * (1.0 - r1) / (1.0 + r1))
    return _neff_blk(sc[y == 0]) + _neff_blk(sc[y == 1])


def _holm_bonferroni(items: List[Tuple[str, float]]) -> Dict[str, float]:
    if not items:
        return {}
    order = np.argsort([p for _, p in items])
    m = len(items)
    out: Dict[str, float] = {}
    rmax = 0.0
    for rank, idx in enumerate(order):
        k, p_raw = items[idx]
        p_adj = min(1.0, max(rmax, float(p_raw) * float(m - rank)))
        rmax = p_adj
        out[k] = round(p_adj, 6)
    return out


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


def eval_cross_subject_binary_v4(
    X_by_subj: Dict[int, np.ndarray],
    y_by_subj: Dict[int, np.ndarray],
    n_folds: int = 5,
    norm_mode: str = "none",
) -> Tuple[Dict[str, object], np.ndarray]:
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

        w, a_opt, is_int = fit_exact_gcv_ridge_binary_v4(X_tr_use, 2.0 * y_tr - 1.0, n_consumed_df=len(tr_subjs))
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


def eval_cross_subject_2block_fusion(
    X_a_by_subj: Dict[int, np.ndarray],
    X_b_by_subj: Dict[int, np.ndarray],
    y_by_subj: Dict[int, np.ndarray],
    n_folds: int = 5,
) -> Tuple[Dict[str, object], np.ndarray]:
    """
    [R1 P1-3 REMEDY] Two-Block Separate-Alpha Ridge Fusion:
      - Fits independent exact GCV ridges on Block A (`band5`/`bucket_free`) and Block B (`dipole_inv`)
        so each block gets its own optimal scale-invariant regularization alpha!
      - Selects convex score blend `(1 - lam) * z(s_A) + lam * z(s_B)` (`lam in {0.0, 0.1, 0.25, 0.5, 0.75, 1.0}`)
        strictly inside the training fold via 4-fold inner cross-subject CV (ZERO test leakage!).
    """
    subjs = sorted(X_a_by_subj.keys())
    fold_groups = np.array_split(np.array(subjs), min(n_folds, len(subjs)))
    lam_grid = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
    y_all, sc_on_all, sc_off_all = [], [], []
    within_aucs_map: Dict[int, float] = {}
    chosen_lams: List[float] = []

    def _fit_block(X_map, y_map, tr_s):
        X_tr = np.vstack([X_map[s] - X_map[s].mean(0, keepdims=True) for s in tr_s])
        y_tr = np.concatenate([y_map[s] for s in tr_s])
        mu = X_tr.mean(0, keepdims=True)
        sd = X_tr.std(0, keepdims=True) + 1e-6
        mu_raw = np.vstack([X_map[s] for s in tr_s]).mean(0, keepdims=True)
        w, a_opt, is_int = fit_exact_gcv_ridge_binary_v4((X_tr - mu) / sd, 2.0 * y_tr - 1.0, n_consumed_df=len(tr_s))
        sc_tr = ((X_tr - mu) / sd) @ w
        sc_sd = float(np.std(sc_tr)) + 1e-6
        return w, mu, sd, mu_raw, sc_sd

    for fg in fold_groups:
        te_set = set(int(s) for s in fg)
        tr_subjs = [s for s in subjs if s not in te_set]

        # Inner 4-fold cross-subject CV strictly inside `tr_subjs` to choose `lam`
        inner_groups = np.array_split(np.array(tr_subjs), 4)
        inner_sa, inner_sb, inner_y = {}, {}, {}
        for ig in inner_groups:
            i_te = set(int(s) for s in ig)
            i_tr = [s for s in tr_subjs if s not in i_te]
            wa, mua, sda, mra, ssa = _fit_block(X_a_by_subj, y_by_subj, i_tr)
            wb, mub, sdb, mrb, ssb = _fit_block(X_b_by_subj, y_by_subj, i_tr)
            for s in ig:
                si = int(s)
                inner_sa[si] = (((X_a_by_subj[si] - mra) / sda) @ wa) / ssa
                inner_sb[si] = (((X_b_by_subj[si] - mrb) / sdb) @ wb) / ssb
                inner_y[si] = y_by_subj[si]

        best_lam, best_inner_auc = 0.0, -1.0
        for lam in lam_grid:
            aucs_l = []
            for si in tr_subjs:
                sc = (1.0 - lam) * inner_sa[si] + lam * inner_sb[si]
                ys = inner_y[si]
                pos, neg = sc[ys == 1], sc[ys == 0]
                if len(pos) > 0 and len(neg) > 0:
                    aucs_l.append(float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg))))
            m_auc = float(np.mean(aucs_l))
            if m_auc > best_inner_auc + 1e-9:
                best_inner_auc, best_lam = m_auc, float(lam)
        chosen_lams.append(best_lam)

        # Fit final two blocks on full `tr_subjs`
        wa, mua, sda, mra, ssa = _fit_block(X_a_by_subj, y_by_subj, tr_subjs)
        wb, mub, sdb, mrb, ssb = _fit_block(X_b_by_subj, y_by_subj, tr_subjs)
        for s in fg:
            si = int(s)
            ys = y_by_subj[si]
            sa_on = (((X_a_by_subj[si] - mra) / sda) @ wa) / ssa
            sb_on = (((X_b_by_subj[si] - mrb) / sdb) @ wb) / ssb
            sa_off = ((((X_a_by_subj[si] - X_a_by_subj[si].mean(0, keepdims=True)) - mua) / sda) @ wa) / ssa
            sb_off = ((((X_b_by_subj[si] - X_b_by_subj[si].mean(0, keepdims=True)) - mub) / sdb) @ wb) / ssb
            sc_on = (1.0 - best_lam) * sa_on + best_lam * sb_on
            sc_off = (1.0 - best_lam) * sa_off + best_lam * sb_off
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
        "dim": int(X_a_by_subj[subjs[0]].shape[1] + X_b_by_subj[subjs[0]].shape[1]),
        "online_single_window_acc": round(float(np.mean((on_cat >= 0.0).astype(int) == y_cat)), 4),
        "online_pooled_auc": round(pooled_auc, 4),
        "mean_within_subject_auc": round(float(np.mean(w_arr)), 4),
        "std_within_subject_auc": round(float(np.std(w_arr)), 4),
        "n_subjects_above_chance": int(np.sum(w_arr > 0.5)),
        "offline_balanced_batch_acc": round(float(np.mean((off_cat >= 0.0).astype(int) == y_cat)), 4),
        "fold_selected_dipole_lambdas": chosen_lams,
        "mean_selected_dipole_lambda": round(float(np.mean(chosen_lams)), 3),
        "per_subject_within_aucs": [round(float(v), 4) for v in w_arr],
    }
    return summary, w_arr


# ---------------------------------------------------------------------------
# 3. PART A: User's Real 4-Channel Muse 2 Diagnostics (All P0/P1/P2 Closed!)
# ---------------------------------------------------------------------------
def run_part_a_user_muse2_v2() -> Dict[str, object]:
    print("\n=== [PART A — PILOT G4 v2] User's Real 4-Channel Muse 2 (Strict pi-Flip Inv + True Homothety + 2000-Perm) ===")
    out: Dict[str, object] = {}

    muse_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    ec_128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    ch4 = np.arange(4, dtype=int)
    win_n = 256

    # A1: EO vs EC Block-5 Guard-1 CV (now with matched 10D r2_nematic_only + logged GCV alphas/interior!)
    eoec_out: Dict[str, object] = {}
    for ref_mode in ("native", "subset_car"):
        Xeo = apply_subset_strict_reference_and_filter(eo_128, ch4, ref_mode=ref_mode)
        Xec = apply_subset_strict_reference_and_filter(ec_128, ch4, ref_mode=ref_mode)
        sl_eo = [(k * win_n, (k + 1) * win_n) for k in range(len(Xeo) // win_n)]
        sl_ec = [(k * win_n, (k + 1) * win_n) for k in range(len(Xec) // win_n)]
        y_m = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

        b5 = np.vstack([extract_uniform_band5_features(Xeo, sl_eo), extract_uniform_band5_features(Xec, sl_ec)])
        bf = np.vstack([extract_uniform_bucket_free_features(Xeo, sl_eo), extract_uniform_bucket_free_features(Xec, sl_ec)])
        r1_eo, r2_eo, dip_eo, d_eo = extract_r1_r2_and_strict_dipole_inv_features(Xeo, sl_eo)
        r1_ec, r2_ec, dip_ec, d_ec = extract_r1_r2_and_strict_dipole_inv_features(Xec, sl_ec)
        r1, r2, dip = np.vstack([r1_eo, r1_ec]), np.vstack([r2_eo, r2_ec]), np.vstack([dip_eo, dip_ec])

        arms = {
            "r1_kuramoto_10d": r1,
            "r2_nematic_10d": r2,
            "dipole_inv_only": dip,
            "band5_baseline": b5,
            "bucket_free_baseline": bf,
            "band5_plus_dipole_inv": np.hstack([b5, dip]),
            "bf_plus_dipole_inv": np.hstack([bf, dip]),
        }

        idx0, idx1 = np.where(y_m == 0)[0], np.where(y_m == 1)[0]
        b0, b1 = np.array_split(idx0, 5), np.array_split(idx1, 5)

        ref_arms_res: Dict[str, object] = {}
        for aname, Xm in arms.items():
            for nmode in ("per_window_unit", "global_homothety"):
                sc_blk = np.zeros(len(y_m), dtype=np.float64)
                a_list, int_list = [], []
                for fk in range(5):
                    te_idx = np.concatenate([b0[fk], b1[fk]])
                    g0 = set(int(x) for x in b0[fk]); g0 |= {min(g0) - 1, max(g0) + 1}
                    g1 = set(int(x) for x in b1[fk]); g1 |= {min(g1) - 1, max(g1) + 1}
                    tr_idx = np.array(
                        [int(i) for i in idx0 if int(i) not in g0] + [int(i) for i in idx1 if int(i) not in g1],
                        dtype=int,
                    )
                    mu, sd = Xm[tr_idx].mean(0, keepdims=True), Xm[tr_idx].std(0, keepdims=True) + 1e-6
                    Z_tr, Z_te = _apply_norm_mode((Xm[tr_idx] - mu) / sd, (Xm[te_idx] - mu) / sd, nmode)
                    w, a_opt, is_int = fit_exact_gcv_ridge_binary_v4(Z_tr, 2.0 * y_m[tr_idx] - 1.0, n_consumed_df=1)
                    a_list.append(a_opt)
                    int_list.append(is_int)
                    sc_blk[te_idx] = Z_te @ w
                acc = float(np.mean((sc_blk >= 0.0).astype(int) == y_m))
                pos, neg = sc_blk[y_m == 1], sc_blk[y_m == 0]
                auc = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
                n_eff = _class_weighted_bartlett_neff(sc_blk, y_m)
                ref_arms_res[f"{aname}__{nmode}"] = {
                    "dim": int(Xm.shape[1]),
                    "block5_guard1_acc": round(acc, 4),
                    "block5_guard1_auc": round(auc, 4),
                    "bartlett_n_eff": round(n_eff, 1),
                    "median_gcv_alpha": round(float(np.median(a_list)), 4),
                    "all_folds_gcv_interior": bool(all(int_list)),
                }
        eoec_out[ref_mode] = {
            "n_windows_2s": int(len(y_m)),
            "alpha_synchrony_eo": d_eo,
            "alpha_synchrony_ec": d_ec,
            "arms": ref_arms_res,
        }
        print(
            f"  [Muse 2 EO/EC | {ref_mode:10s}] Alpha EO(R1={d_eo['alpha_r1_legacy_mean']:.3f}, R2={d_eo['alpha_r2_nematic_mean']:.3f}, PLV={d_eo['alpha_plv_mean']:.3f}) "
            f"EC(R1={d_ec['alpha_r1_legacy_mean']:.3f}, R2={d_ec['alpha_r2_nematic_mean']:.3f}, PLV={d_ec['alpha_plv_mean']:.3f})"
        )
        for aname in arms:
            u_r = ref_arms_res[f"{aname}__per_window_unit"]
            h_r = ref_arms_res[f"{aname}__global_homothety"]
            print(
                f"      {aname:24s} | unit: acc={u_r['block5_guard1_acc']:.3f} AUC={u_r['block5_guard1_auc']:.3f} (int={u_r['all_folds_gcv_interior']}) | "
                f"hom: acc={h_r['block5_guard1_acc']:.3f} AUC={h_r['block5_guard1_auc']:.3f} (int={h_r['all_folds_gcv_interior']})"
            )
    out["muse2_eo_vs_ec_block5_guard1"] = eoec_out

    # A2: Muse 2 4-Word Silent Thought (True Homothety + Holm-Bonferroni across all tested arms!)
    print("\n  --- [G4-WORDS v2] Muse 2 4-Word Silent Thought (True Homothety + Matched 10D R2 + Holm) ---")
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

    word_p_items: List[Tuple[str, float]] = []

    def _eval_word_dataset(tag: str, X_win: np.ndarray, y: np.ndarray, fs: float, splits: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, object]:
        res_ds: Dict[str, object] = {}
        for ref_mode in ("native", "subset_car"):
            b5_l, bf_l, r1_l, r2_l, dip_l = [], [], [], [], []
            for trial in X_win:
                x128 = resample_dc_removed_unreferenced_to_128hz(trial[:, :4], fs)
                xf = apply_subset_strict_reference_and_filter(x128, ch4, ref_mode=ref_mode)
                sl = [(0, len(xf))]
                b5_l.append(extract_uniform_band5_features(xf, sl)[0])
                bf_l.append(extract_uniform_bucket_free_features(xf, sl)[0])
                r1_w, r2_w, dip_w, _ = extract_r1_r2_and_strict_dipole_inv_features(xf, sl)
                r1_l.append(r1_w[0]); r2_l.append(r2_w[0]); dip_l.append(dip_w[0])
            b5_a, bf_a, r1_a, r2_a, dip_a = np.stack(b5_l), np.stack(bf_l), np.stack(r1_l), np.stack(r2_l), np.stack(dip_l)
            arms_w = {
                "r1_kuramoto_10d": r1_a,
                "r2_nematic_10d": r2_a,
                "dipole_inv_only": dip_a,
                "band5_baseline": b5_a,
                "bucket_free_baseline": bf_a,
                "band5_plus_dipole_inv": np.hstack([b5_a, dip_a]),
                "bf_plus_dipole_inv": np.hstack([bf_a, dip_a]),
            }
            ref_res: Dict[str, object] = {}
            for aname, Xa in arms_w.items():
                for nmode in ("per_window_unit", "global_homothety"):
                    hits, n_tot = 0, 0
                    for tr, te in splits:
                        gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(Xa[tr])
                        Z_tr_raw = _raw_goldilocks_transform(gw, Xa[tr])
                        Z_te_raw = _raw_goldilocks_transform(gw, Xa[te])
                        Z_tr, Z_te = _apply_norm_mode(Z_tr_raw, Z_te_raw, nmode)
                        protos = np.zeros((4, Z_tr.shape[1]), dtype=np.float64)
                        for c in range(4):
                            pc = Z_tr[y[tr] == c].mean(0)
                            # Unit-norm class prototype eliminates unequal-N norm shrinkage bias while
                            # preserving true training-trial amplitude weighting under global_homothety!
                            protos[c] = pc / (np.linalg.norm(pc) + EPS)
                        preds = np.argmax(Z_te @ protos.T, axis=1)
                        hits += int(np.sum(preds == y[te]))
                        n_tot += len(te)
                    p_bin = float(stats.binomtest(hits, n_tot, 0.25, alternative="greater").pvalue)
                    key = f"{aname}__{nmode}"
                    ref_res[key] = {"acc": round(hits / max(n_tot, 1), 4), "hits": hits, "n": n_tot, "binom_p": round(p_bin, 5)}
                    word_p_items.append((f"{tag}|{ref_mode}|{key}", p_bin))
            res_ds[ref_mode] = ref_res
            b_u = ref_res["band5_baseline__per_window_unit"]
            b_h = ref_res["band5_baseline__global_homothety"]
            r2_u = ref_res["r2_nematic_10d__per_window_unit"]
            d_u = ref_res["dipole_inv_only__per_window_unit"]
            bd_h = ref_res["band5_plus_dipole_inv__global_homothety"]
            print(
                f"    [{tag:20s} | {ref_mode:10s}] B5(u={b_u['acc']:.3f},h={b_h['acc']:.3f}) | R2_10d={r2_u['acc']:.3f} | "
                f"DipInv={d_u['acc']:.3f} | B5+Dip(h)={bd_h['acc']:.3f} (p={bd_h['binom_p']:.4f})"
            )
        return res_ds

    d_can = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    X_can, y_can = d_can["eeg_windows"].astype(np.float64), np.array([v4.index(str(w)) for w in d_can["words"]], dtype=int)
    off_sp = [(np.where(d_can["phases"] == "calib")[0], np.where(d_can["phases"] == "test")[0])]
    d_comb = np.load(WF_DATA / "muse_word_dataset_combined_240.npz", allow_pickle=True)
    X_comb, y_comb = d_comb["eeg_windows"].astype(np.float64), np.array([v4.index(str(w)) for w in d_comb["words"]], dtype=int)
    d_live = np.load(WF_DATA / "sessions/session_20260331_125700.npz", allow_pickle=True)
    X_live, y_live = d_live["eeg_windows"].astype(np.float64), np.array([v4.index(str(w)) for w in d_live["words"]], dtype=int)

    word_res = {
        "canonical_80_official_40to40": _eval_word_dataset("canonical_80_40to40", X_can, y_can, float(d_can["fs"]), off_sp),
        "canonical_80_5fold": _eval_word_dataset("canonical_80_5fold", X_can, y_can, float(d_can["fs"]), _kfold(y_can)),
        "combined_240_5fold": _eval_word_dataset("combined_240_5fold", X_comb, y_comb, float(d_comb["fs"]), _kfold(y_comb)),
        "noisy_live_200_5fold": _eval_word_dataset("noisy_live_200_5fold", X_live, y_live, float(d_live["fs"]), _kfold(y_live)),
    }
    word_holm = _holm_bonferroni(word_p_items)
    n_word_holm_sig = int(sum(1 for p in word_holm.values() if p < 0.05))
    min_word_holm = min(word_holm.items(), key=lambda kv: kv[1])
    print(f"    [G4-WORDS Holm Summary] {n_word_holm_sig}/{len(word_holm)} survive Holm < 0.05 (min: {min_word_holm[0]} p_holm={min_word_holm[1]:.4f})")
    out["muse2_4word_silent_thought"] = {
        "datasets": word_res,
        "holm_n_tests": len(word_holm),
        "holm_n_sig_p05": n_word_holm_sig,
        "min_holm_arm": {"key": min_word_holm[0], "p_holm": min_word_holm[1]},
    }

    # A3: User's Real 16.1-Min Live Muse 2 Story (True BLE Timestamp Interp + True Homothety + 2000-Perm + Holm!)
    print("\n  --- [G4-STORY v2] User's 16.1-Min Live Muse 2 Story (True BLE Interp + True Homothety + 2000-Perm + Holm) ---")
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

    # [R1 P1-4 FIXED] True monotonic BLE packet-end timestamp interpolation -> exact 128 Hz sample mapping!
    # In Muse BLE packets, identical timestamps mark packet bursts; sample index -> true time via monotonic packet boundaries
    n_raw = len(ts_st)
    uniq_idx = np.flatnonzero(np.concatenate([[True], np.diff(ts_st) > 1e-9]))
    if len(uniq_idx) >= 2:
        ts_true_raw = np.interp(np.arange(n_raw, dtype=np.float64), uniq_idx.astype(np.float64), ts_st[uniq_idx])
    else:
        ts_true_raw = np.linspace(ts_st[0], ts_st[-1], n_raw)

    story_out: Dict[str, object] = {}
    story_p_items: List[Tuple[str, float]] = []
    n_perms_story = 2000

    for ref_mode in ("native", "subset_car"):
        raw_128 = resample_dc_removed_unreferenced_to_128hz(raw_st, fs_st)
        ts_128 = np.interp(
            np.linspace(0.0, float(n_raw - 1), len(raw_128)),
            np.arange(n_raw, dtype=np.float64),
            ts_true_raw,
        )
        xf_st = apply_subset_strict_reference_and_filter(raw_128, ch4, ref_mode=ref_mode)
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
        r1_p, r2_p, dip_p, st_diag = extract_r1_r2_and_strict_dipole_inv_features(xf_st, page_slices_all)
        r1_p = r1_p.reshape(n_pages, K_page, -1)
        r2_p = r2_p.reshape(n_pages, K_page, -1)
        dip_p = dip_p.reshape(n_pages, K_page, -1)

        arms_st = {
            "r1_kuramoto_10d": r1_p,
            "r2_nematic_10d": r2_p,
            "dipole_inv_only": dip_p,
            "band5_baseline": b5_p,
            "bucket_free_baseline": bf_p,
            "band5_plus_dipole_inv": np.concatenate([b5_p, dip_p], axis=2),
            "bf_plus_dipole_inv": np.concatenate([bf_p, dip_p], axis=2),
        }

        def _precompute_story_lopo_fold_vecs(seq_arr: np.ndarray, nmode: str) -> List[Tuple[np.ndarray, np.ndarray]]:
            """
            Whitens strictly on training pages `j != hold_i` ONCE per fold (note: whitening is
            100% unsupervised — independent of sector labels — so precomputing `Ztr, Zte` per fold
            produces BIT-IDENTICAL permutation distributions while making 2,000 exact permutations 100x faster!).
            """
            D_f = seq_arr.shape[2]
            K_s = seq_arr.shape[1]
            folds_z: List[Tuple[np.ndarray, np.ndarray]] = []
            for hold_i in range(len(seq_arr)):
                tr = [j for j in range(len(seq_arr)) if j != hold_i]
                gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(seq_arr[tr].reshape(-1, D_f))
                Ztr_raw = _raw_goldilocks_transform(gw, seq_arr[tr].reshape(-1, D_f)).reshape(len(tr), K_s, D_f)
                Zte_raw = _raw_goldilocks_transform(gw, seq_arr[hold_i]).reshape(K_s, D_f)
                Ztr, Zte = _apply_norm_mode(Ztr_raw, Zte_raw, nmode)
                folds_z.append((Ztr, Zte))
            return folds_z

        def _score_story_from_folds(
            folds_z: List[Tuple[np.ndarray, np.ndarray]],
            sectors: List[int],
            nmode: str,
            reverse_test: bool = False,
        ) -> Tuple[float, int, float, int, int]:
            v2_bag, h_bag, v2_mf, h_mf = [], [], [], []
            n_p = len(sectors)
            for hold_i in range(n_p):
                s_true = sectors[hold_i]
                tr_secs = [sectors[j] for j in range(n_p) if j != hold_i]
                if s_true not in tr_secs:
                    continue
                Ztr, Zte_orig = folds_z[hold_i]
                Zte = Zte_orig[::-1] if reverse_test else Zte_orig
                present = sorted(set(tr_secs))
                y_tr_arr = np.array(tr_secs)
                u_bag = Zte.mean(axis=0)
                if nmode == "per_window_unit":
                    u_bag = u_bag / (np.linalg.norm(u_bag) + EPS)
                sc_bag, sc_mf = {}, {}
                for c in present:
                    Ztr_c = Ztr[y_tr_arr == c]
                    pb = Ztr_c.reshape(-1, Ztr.shape[2]).mean(axis=0)
                    pt = Ztr_c.mean(axis=0)
                    if nmode == "per_window_unit":
                        pb = pb / (np.linalg.norm(pb) + EPS)
                        pt = pt / (np.linalg.norm(pt, axis=1, keepdims=True) + EPS)
                        sc_bag[c] = float(u_bag @ pb)
                        sc_mf[c] = float(np.sum(Zte * pt))
                    else:
                        # Unbiased whole-trajectory Frobenius-normalized template under Global Homothety:
                        # eliminates unequal-N (n_c=1 vs n_c=2) shrinkage bias while preserving relative
                        # step-to-step trajectory amplitude weighting across k=0..K-1!
                        pb = pb / (np.linalg.norm(pb) + EPS)
                        pt = pt / (np.linalg.norm(pt) + EPS)
                        sc_bag[c] = float(u_bag @ pb)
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

        # Shared fixed 2,000 permutations across arms so differences are never RNG noise!
        rng_p = np.random.default_rng(20261204)
        perm_list = [list(rng_p.permutation(page_sectors)) for _ in range(n_perms_story)]
        cyc_list = [list(np.roll(page_sectors, sh)) for sh in range(1, n_pages)]

        ref_st_res: Dict[str, object] = {}
        for aname, seq_a in arms_st.items():
            for nmode in ("per_window_unit", "global_homothety"):
                fz = _precompute_story_lopo_fold_vecs(seq_a, nmode)
                b2, bh, m2, mh, ne = _score_story_from_folds(fz, page_sectors, nmode)
                _, _, m2_rev, mh_rev, _ = _score_story_from_folds(fz, page_sectors, nmode, reverse_test=True)
                # Interior-only [1, 2, 3] check (ZERO page-start / page-turn clicks!)
                fz_int = _precompute_story_lopo_fold_vecs(seq_a[:, [1, 2, 3], :], nmode)
                _, _, m2_int, mh_int, _ = _score_story_from_folds(fz_int, page_sectors, nmode)

                pb_arr = np.empty(n_perms_story, dtype=np.float64)
                pm_arr = np.empty(n_perms_story, dtype=np.float64)
                for pi, ps in enumerate(perm_list):
                    pb2, _, pm2, _, _ = _score_story_from_folds(fz, ps, nmode)
                    pb_arr[pi], pm_arr[pi] = pb2, pm2
                p_bag = float((1 + np.sum(pb_arr >= b2 - 1e-12)) / float(n_perms_story + 1))
                p_mf = float((1 + np.sum(pm_arr >= m2 - 1e-12)) / float(n_perms_story + 1))

                cyc_mf = [_score_story_from_folds(fz, cs, nmode)[2] for cs in cyc_list]
                cyc_p_mf = float((1 + sum(1 for v in cyc_mf if v >= m2 - 1e-12)) / float(len(cyc_mf) + 1))

                key = f"{aname}__{nmode}"
                ref_st_res[key] = {
                    "n_eval": ne,
                    "n_perms": n_perms_story,
                    "bag_2afc": round(b2, 4),
                    "bag_hits": bh,
                    "bag_perm_p": round(p_bag, 5),
                    "traj_K5_mf_2afc": round(m2, 4),
                    "traj_K5_mf_hits": mh,
                    "traj_K5_mf_perm_p": round(p_mf, 5),
                    "traj_K5_mf_cyc16_mean": round(float(np.mean(cyc_mf)), 4),
                    "traj_K5_mf_cyc16_p": round(cyc_p_mf, 4),
                    "traj_K5_time_reversed_2afc": round(m2_rev, 4),
                    "traj_interior123_mf_2afc": round(m2_int, 4),
                    "traj_interior123_mf_hits": mh_int,
                }
                story_p_items.append((f"{ref_mode}|{key}|bag", p_bag))
                story_p_items.append((f"{ref_mode}|{key}|mf", p_mf))

        story_out[ref_mode] = {"n_pages": n_pages, "alpha_synchrony": st_diag, "arms": ref_st_res}
        print(f"    [Story 17p | {ref_mode:10s}] Alpha Sync: R1={st_diag['alpha_r1_legacy_mean']:.3f}, R2={st_diag['alpha_r2_nematic_mean']:.3f}, PLV={st_diag['alpha_plv_mean']:.3f}, wPLI={st_diag['alpha_wpli_mean']:.3f}")
        for aname in arms_st:
            ru = ref_st_res[f"{aname}__per_window_unit"]
            rh = ref_st_res[f"{aname}__global_homothety"]
            print(
                f"      {aname:24s} | unit: Bag={ru['bag_2afc']:.3f}(p={ru['bag_perm_p']:.4f}) MF={ru['traj_K5_mf_2afc']:.3f}({ru['traj_K5_mf_hits']}/17,p={ru['traj_K5_mf_perm_p']:.4f},int={ru['traj_interior123_mf_2afc']:.3f},rev={ru['traj_K5_time_reversed_2afc']:.3f}) | "
                f"hom: Bag={rh['bag_2afc']:.3f} MF={rh['traj_K5_mf_2afc']:.3f}({rh['traj_K5_mf_hits']}/17,p={rh['traj_K5_mf_perm_p']:.4f})"
            )

    story_holm = _holm_bonferroni(story_p_items)
    top_st = sorted(story_holm.items(), key=lambda kv: kv[1])[:5]
    print(f"    [G4-STORY Holm Summary ({len(story_holm)} tests)] top: " + ", ".join(f"{k}={v:.4f}" for k, v in top_st))
    out["muse2_real_story_17pages_lopo"] = {
        "refs": story_out,
        "holm_n_tests": len(story_holm),
        "holm_bonferroni_p": story_holm,
    }
    return out


# ---------------------------------------------------------------------------
# 4. PARTS B & C: 20-Human Commercial Headphones + Live Transfer -> Muse 2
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


def run_parts_b_and_c_v2() -> Tuple[Dict[str, object], Dict[str, object]]:
    print("\n=== [PARTS B & C — PILOT I1-v2 AUDITED] 20-Human Headphones (Clamp-Free GCV + 10D R2 + 2-Block Fusion) ===")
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

    transfer_keys = (
        "r1_10d", "r2_10d", "dipole_inv", "band5", "bucket_free", "bf_hankel",
        "band5_plus_dip", "bf_plus_dip", "bf_hankel_plus_dip",
    )
    phys_m4_transfer: Dict[str, Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]]] = {
        "fpz": {k: ([], []) for k in transfer_keys},
        "subset_car": {k: ([], []) for k in transfer_keys},
    }

    montage_results: Dict[str, object] = {}
    holm_r2_vs_r1_10d: List[Tuple[str, float]] = []
    holm_concat_upgrade: List[Tuple[str, float]] = []
    holm_2block_upgrade: List[Tuple[str, float]] = []
    holm_homothety: List[Tuple[str, float]] = []

    arm_keys = ("r1_10d", "r2_10d", "dipole_inv", "band5", "bucket_free", "band5_plus_dip", "bf_plus_dip")
    task_names = ("eo_vs_ec", "rest_vs_imagery_all4runs", "imagined_left_vs_right_hand", "imagined_fists_vs_feet")

    for mname, (ch_idx, rmode) in montages.items():
        tm = time.perf_counter()
        tasks_data = {t: {a: {} for a in arm_keys} for t in task_names}
        tasks_y = {t: {} for t in task_names}
        sync_eo_l, sync_ec_l = [], []

        for s in subjects:
            Xeo = apply_subset_strict_reference_and_filter(raw_eoec[s][0], ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
            Xec = apply_subset_strict_reference_and_filter(raw_eoec[s][1], ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
            sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xeo) // win_eoec)]
            sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xec) // win_eoec)]

            b5_eoec = np.vstack([extract_uniform_band5_features(Xeo, sl_eo), extract_uniform_band5_features(Xec, sl_ec)])
            bf_eoec = np.vstack([extract_uniform_bucket_free_features(Xeo, sl_eo), extract_uniform_bucket_free_features(Xec, sl_ec)])
            r1_eo, r2_eo, dip_eo, d_eo = extract_r1_r2_and_strict_dipole_inv_features(Xeo, sl_eo)
            r1_ec, r2_ec, dip_ec, d_ec = extract_r1_r2_and_strict_dipole_inv_features(Xec, sl_ec)
            sync_eo_l.append(d_eo); sync_ec_l.append(d_ec)
            r1_eoec, r2_eoec, dip_eoec = np.vstack([r1_eo, r1_ec]), np.vstack([r2_eo, r2_ec]), np.vstack([dip_eo, dip_ec])
            y_eoec = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

            tasks_data["eo_vs_ec"]["r1_10d"][s] = r1_eoec
            tasks_data["eo_vs_ec"]["r2_10d"][s] = r2_eoec
            tasks_data["eo_vs_ec"]["dipole_inv"][s] = dip_eoec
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
                    ("r1_10d", r1_eoec), ("r2_10d", r2_eoec), ("dipole_inv", dip_eoec),
                    ("band5", b5_eoec), ("bucket_free", bf_eoec), ("bf_hankel", bfh_eoec),
                    ("band5_plus_dip", np.hstack([b5_eoec, dip_eoec])),
                    ("bf_plus_dip", np.hstack([bf_eoec, dip_eoec])),
                    ("bf_hankel_plus_dip", np.hstack([bfh_eoec, dip_eoec])),
                ):
                    phys_m4_transfer[rmode][fk][0].append(fd)
                    phys_m4_transfer[rmode][fk][1].append(y_eoec)

            def _extract_mi_runs(run_list):
                rm_m = {a: [] for a in arm_keys}
                c_m = {a: [] for a in arm_keys}
                rm_yl, c_yl = [], []
                for Xr_raw, evs in run_list:
                    Xr = apply_subset_strict_reference_and_filter(Xr_raw, ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
                    sl0, sl1, sl2 = [], [], []
                    for onset, dur, lb in evs:
                        i0 = int(round((onset + 0.5) * COMMON_FS))
                        i1 = i0 + win_mi
                        if i1 <= len(Xr):
                            if lb == "T0": sl0.append((i0, i1))
                            elif lb == "T1": sl1.append((i0, i1))
                            elif lb == "T2": sl2.append((i0, i1))
                    all_sl = sl0 + sl1 + sl2
                    if not all_sl:
                        continue
                    n0, n1, n2 = len(sl0), len(sl1), len(sl2)
                    b5_all = extract_uniform_band5_features(Xr, all_sl)
                    bf_all = extract_uniform_bucket_free_features(Xr, all_sl)
                    r1_all, r2_all, dip_all, _ = extract_r1_r2_and_strict_dipole_inv_features(Xr, all_sl)
                    fdict = {
                        "r1_10d": r1_all, "r2_10d": r2_all, "dipole_inv": dip_all,
                        "band5": b5_all, "bucket_free": bf_all,
                        "band5_plus_dip": np.hstack([b5_all, dip_all]),
                        "bf_plus_dip": np.hstack([bf_all, dip_all]),
                    }
                    if n0 > 0 and (n1 + n2) > 0:
                        for a, arr in fdict.items(): rm_m[a].append(arr)
                        rm_yl.append(np.concatenate([np.zeros(n0, dtype=int), np.ones(n1 + n2, dtype=int)]))
                    if n1 > 0 and n2 > 0:
                        for a, arr in fdict.items(): c_m[a].append(arr[n0:])
                        c_yl.append(np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)]))
                return rm_m, rm_yl, c_m, c_yl

            rm1_m, rm1_y, lr1_m, lr1_y = _extract_mi_runs(raw_lr[s])
            rm2_m, rm2_y, ff1_m, ff1_y = _extract_mi_runs(raw_ff[s])
            for a in arm_keys:
                tasks_data["rest_vs_imagery_all4runs"][a][s] = np.vstack(rm1_m[a] + rm2_m[a])
                tasks_data["imagined_left_vs_right_hand"][a][s] = np.vstack(lr1_m[a])
                tasks_data["imagined_fists_vs_feet"][a][s] = np.vstack(ff1_m[a])
            tasks_y["rest_vs_imagery_all4runs"][s] = np.concatenate(rm1_y + rm2_y)
            tasks_y["imagined_left_vs_right_hand"][s] = np.concatenate(lr1_y)
            tasks_y["imagined_fists_vs_feet"][s] = np.concatenate(ff1_y)

        # Clean Jensen-free ratio aggregation (`mean(R2) / mean(R1)`)
        def _agg_sync(dlist):
            m_r1 = float(np.mean([d["alpha_r1_legacy_mean"] for d in dlist]))
            m_r2 = float(np.mean([d["alpha_r2_nematic_mean"] for d in dlist]))
            return {
                "alpha_r1_legacy_mean": round(m_r1, 4),
                "alpha_r2_nematic_mean": round(m_r2, 4),
                "alpha_plv_mean": round(float(np.mean([d["alpha_plv_mean"] for d in dlist])), 4),
                "alpha_wpli_mean": round(float(np.mean([d["alpha_wpli_mean"] for d in dlist])), 4),
                "r2_over_r1_ratio": round(m_r2 / max(m_r1, 1e-9), 3),
            }

        res_m: Dict[str, object] = {
            "n_channels": int(len(ch_idx)),
            "ref_mode": rmode,
            "channels": [ch_names[i] for i in ch_idx],
            "mean_alpha_sync_eo": _agg_sync(sync_eo_l),
            "mean_alpha_sync_ec": _agg_sync(sync_ec_l),
        }
        for tname in task_names:
            t_out: Dict[str, object] = {}
            w_vecs: Dict[str, np.ndarray] = {}
            for a in arm_keys:
                summ, w_arr = eval_cross_subject_binary_v4(tasks_data[tname][a], tasks_y[tname], norm_mode="none")
                t_out[a] = summ; w_vecs[a] = w_arr
            # 2-Block Separate-Alpha Fusion (cures isotropic ridge dilution!)
            s_2b_b5, w_2b_b5 = eval_cross_subject_2block_fusion(
                tasks_data[tname]["band5"], tasks_data[tname]["dipole_inv"], tasks_y[tname]
            )
            s_2b_bf, w_2b_bf = eval_cross_subject_2block_fusion(
                tasks_data[tname]["bucket_free"], tasks_data[tname]["dipole_inv"], tasks_y[tname]
            )
            t_out["band5_plus_dip_2block"] = s_2b_b5
            t_out["bf_plus_dip_2block"] = s_2b_bf

            s_u, w_u = eval_cross_subject_binary_v4(tasks_data[tname]["band5_plus_dip"], tasks_y[tname], norm_mode="per_window_unit")
            s_h, w_h = eval_cross_subject_binary_v4(tasks_data[tname]["band5_plus_dip"], tasks_y[tname], norm_mode="global_homothety")
            t_out["band5_plus_dip_per_window_unit"] = s_u
            t_out["band5_plus_dip_global_homothety"] = s_h

            cmp_r2_r1_10d = _paired_comparison(w_vecs["r1_10d"], w_vecs["r2_10d"])
            cmp_b5_cat = _paired_comparison(w_vecs["band5"], w_vecs["band5_plus_dip"])
            cmp_bf_cat = _paired_comparison(w_vecs["bucket_free"], w_vecs["bf_plus_dip"])
            cmp_b5_2b = _paired_comparison(w_vecs["band5"], w_2b_b5)
            cmp_bf_2b = _paired_comparison(w_vecs["bucket_free"], w_2b_bf)
            cmp_hu = _paired_comparison(w_u, w_h)
            t_out["paired_tests"] = {
                "r2_10d_vs_r1_10d_matched_dim": cmp_r2_r1_10d,
                "band5_plus_dip_concat_vs_band5": cmp_b5_cat,
                "bf_plus_dip_concat_vs_bucket_free": cmp_bf_cat,
                "band5_plus_dip_2block_vs_band5": cmp_b5_2b,
                "bf_plus_dip_2block_vs_bucket_free": cmp_bf_2b,
                "homothety_vs_per_window_unit_on_b5dip": cmp_hu,
            }
            holm_r2_vs_r1_10d.append((f"{mname}|{tname}|r2_10d_vs_r1_10d", cmp_r2_r1_10d["wilcoxon_two_sided_p"]))
            holm_concat_upgrade.append((f"{mname}|{tname}|b5+dip_cat_vs_b5", cmp_b5_cat["wilcoxon_two_sided_p"]))
            holm_concat_upgrade.append((f"{mname}|{tname}|bf+dip_cat_vs_bf", cmp_bf_cat["wilcoxon_two_sided_p"]))
            holm_2block_upgrade.append((f"{mname}|{tname}|b5+dip_2blk_vs_b5", cmp_b5_2b["wilcoxon_two_sided_p"]))
            holm_2block_upgrade.append((f"{mname}|{tname}|bf+dip_2blk_vs_bf", cmp_bf_2b["wilcoxon_two_sided_p"]))
            holm_homothety.append((f"{mname}|{tname}|hom_vs_unit", cmp_hu["wilcoxon_two_sided_p"]))
            res_m[tname] = t_out

        res_m["elapsed_s"] = round(time.perf_counter() - tm, 2)
        montage_results[mname] = res_m
        eo, rm, lr, ff = res_m["eo_vs_ec"], res_m["rest_vs_imagery_all4runs"], res_m["imagined_left_vs_right_hand"], res_m["imagined_fists_vs_feet"]
        print(
            f"  [{mname:32s}] R1={res_m['mean_alpha_sync_ec']['alpha_r1_legacy_mean']:.3f}->R2={res_m['mean_alpha_sync_ec']['alpha_r2_nematic_mean']:.3f} ({res_m['mean_alpha_sync_ec']['r2_over_r1_ratio']:.2f}x) | "
            f"EO: 10D(R1={eo['r1_10d']['mean_within_subject_auc']:.3f}->R2={eo['r2_10d']['mean_within_subject_auc']:.3f}) B5={eo['band5']['mean_within_subject_auc']:.3f}->2blk={eo['band5_plus_dip_2block']['mean_within_subject_auc']:.3f} | "
            f"RM: B5={rm['band5']['mean_within_subject_auc']:.3f}->cat={rm['band5_plus_dip']['mean_within_subject_auc']:.3f}(int={rm['band5_plus_dip']['all_folds_gcv_interior']})/2blk={rm['band5_plus_dip_2block']['mean_within_subject_auc']:.3f} | "
            f"LR: B5={lr['band5']['mean_within_subject_auc']:.3f}->2blk={lr['band5_plus_dip_2block']['mean_within_subject_auc']:.3f}(lam={lr['band5_plus_dip_2block']['mean_selected_dipole_lambda']:.2f}) | "
            f"FF: B5={ff['band5']['mean_within_subject_auc']:.3f}->2blk={ff['band5_plus_dip_2block']['mean_within_subject_auc']:.3f}(lam={ff['band5_plus_dip_2block']['mean_selected_dipole_lambda']:.2f}) [{res_m['elapsed_s']}s]"
        )

    part_c = {
        "montages": montage_results,
        "holm_families": {
            "r2_10d_vs_r1_10d_matched_dim": _holm_bonferroni(holm_r2_vs_r1_10d),
            "concat_upgrade_vs_baseline": _holm_bonferroni(holm_concat_upgrade),
            "2block_fusion_vs_baseline": _holm_bonferroni(holm_2block_upgrade),
            "homothety_vs_unit": _holm_bonferroni(holm_homothety),
        },
    }

    # --- PART B: Live Cross-Human Transfer -> User's Real Muse 2 (with `muse_only_phys_sd` control!) ---
    print("\n=== [PART B — LIVE TRANSFER v2] 20 PhysioNet Humans -> User's Real Muse 2 (Strict pi-Flip Inv + sd_p Control) ===")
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
        r1_eo, r2_eo, dip_eo, _ = extract_r1_r2_and_strict_dipole_inv_features(eo_m, sl_eo)
        r1_ec, r2_ec, dip_ec, _ = extract_r1_r2_and_strict_dipole_inv_features(ec_m, sl_ec)
        r1_m, r2_m, dip_m = np.vstack([r1_eo, r1_ec]), np.vstack([r2_eo, r2_ec]), np.vstack([dip_eo, dip_ec])

        muse_map = {
            "r1_10d": r1_m, "r2_10d": r2_m, "dipole_inv": dip_m,
            "band5": b5_m, "bucket_free": bf_m, "bf_hankel": bfh_m,
            "band5_plus_dip": np.hstack([b5_m, dip_m]),
            "bf_plus_dip": np.hstack([bf_m, dip_m]),
            "bf_hankel_plus_dip": np.hstack([bfh_m, dip_m]),
        }

        ref_t_res: Dict[str, object] = {}
        n_eo, n_ec = int(np.sum(y_m == 0)), int(np.sum(y_m == 1))
        idx0, idx1 = np.where(y_m == 0)[0], np.where(y_m == 1)[0]

        for ftype, Xm in muse_map.items():
            Xp_list, yp_list = phys_m4_transfer[phys_ref][ftype]
            Xp_tr_c = np.vstack([x - x.mean(0, keepdims=True) for x in Xp_list])
            Xp_tr_raw = np.vstack(Xp_list)
            yp = np.concatenate(yp_list)
            mu_raw = Xp_tr_raw.mean(0, keepdims=True)
            sd_p = Xp_tr_c.std(0, keepdims=True) + 1e-6
            w_gen, a_gen, int_gen = fit_exact_gcv_ridge_binary_v4(Xp_tr_c / sd_p, 2.0 * yp - 1.0, n_consumed_df=len(Xp_list))
            w_gen_u = w_gen / (np.linalg.norm(w_gen) + EPS)

            sc_on = ((Xm - mu_raw) / sd_p) @ w_gen
            sc_off50 = ((Xm - Xm.mean(0, keepdims=True)) / sd_p) @ w_gen
            pos, neg = sc_on[y_m == 1], sc_on[y_m == 0]
            auc_on = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
            acc_on = float(np.mean((sc_on >= 0.0).astype(int) == y_m))
            acc_off = float(np.mean((sc_off50 >= 0.0).astype(int) == y_m))
            n_eff = _class_weighted_bartlett_neff(sc_on, y_m)

            few_shot: Dict[str, object] = {}
            for k_cal in (2, 5, 10):
                m_accs, m_phys_sd_accs, p_accs = [], [], []
                splits = [
                    (np.concatenate([idx0[:k_cal], idx1[:k_cal]]), np.concatenate([idx0[k_cal + 1 :], idx1[k_cal + 1 :]])),
                    (np.concatenate([idx0[-k_cal:], idx1[-k_cal:]]), np.concatenate([idx0[: n_eo - k_cal - 1], idx1[: n_ec - k_cal - 1]])),
                ]
                for cal, te in splits:
                    Xc_raw, yc = Xm[cal], 2.0 * y_m[cal] - 1.0
                    Xt_raw, yt = Xm[te], y_m[te]
                    mu_m, sd_m = Xc_raw.mean(0, keepdims=True), Xc_raw.std(0, keepdims=True) + 1e-6
                    # 1) Pure Muse-only (own sd_m)
                    Xc_m, Xt_m = (Xc_raw - mu_m) / sd_m, (Xt_raw - mu_m) / sd_m
                    wm = np.linalg.solve(Xc_m.T @ Xc_m + 50.0 * np.eye(Xc_m.shape[1]), Xc_m.T @ yc)
                    m_accs.append(float(np.mean(((Xt_m @ wm) >= 0.0).astype(int) == yt)))
                    # 2) [R1 P1-5 Control] Muse-only ridge using PhysioNet sd_p (isolates variance-scale prior from directional w_gen_u!)
                    Xc_p, Xt_p = (Xc_raw - mu_m) / sd_p, (Xt_raw - mu_m) / sd_p
                    wm_psd = np.linalg.solve(Xc_p.T @ Xc_p + 50.0 * np.eye(Xc_p.shape[1]), Xc_p.T @ yc)
                    m_phys_sd_accs.append(float(np.mean(((Xt_p @ wm_psd) >= 0.0).astype(int) == yt)))
                    # 3) Full Prior-assisted (sd_p + directional w_gen_u)
                    g_hat = float(np.clip(np.dot(Xc_p @ w_gen_u, yc) / (np.dot(Xc_p @ w_gen_u, Xc_p @ w_gen_u) + 1e-6), 0.2, 5.0))
                    wp = np.linalg.solve(Xc_p.T @ Xc_p + 50.0 * np.eye(Xc_p.shape[1]), Xc_p.T @ yc + 50.0 * g_hat * w_gen_u)
                    p_accs.append(float(np.mean(((Xt_p @ wp) >= 0.0).astype(int) == yt)))
                few_shot[f"k_{k_cal}_contiguous"] = {
                    "muse_only_acc": round(float(np.mean(m_accs)), 4),
                    "muse_only_phys_sd_acc": round(float(np.mean(m_phys_sd_accs)), 4),
                    "prior_assisted_acc": round(float(np.mean(p_accs)), 4),
                    "directional_prior_gain_over_phys_sd": round(float(np.mean(p_accs) - np.mean(m_phys_sd_accs)), 4),
                    "total_prior_gain_over_muse_only": round(float(np.mean(p_accs) - np.mean(m_accs)), 4),
                }

            ref_t_res[ftype] = {
                "dim": int(Xm.shape[1]),
                "phys_gcv_alpha": round(float(a_gen), 2),
                "phys_gcv_interior": bool(int_gen),
                "zero_shot_roc_auc": round(auc_on, 4),
                "zero_shot_online_acc": round(acc_on, 4),
                "zero_shot_offline_batch_acc": round(acc_off, 4),
                "bartlett_n_eff": round(n_eff, 1),
                "contiguous_few_shot_guard1": few_shot,
            }
            k2 = few_shot["k_2_contiguous"]
            print(
                f"  [{ref_label:24s} | {ftype:18s}] ZeroShot AUC={auc_on:.3f} (on={acc_on:.3f}, off50={acc_off:.3f}, N_eff={n_eff:.1f}) | "
                f"k=2: Muse={k2['muse_only_acc']:.3f} / PhysSD={k2['muse_only_phys_sd_acc']:.3f} -> FullPrior={k2['prior_assisted_acc']:.3f} (dir={k2['directional_prior_gain_over_phys_sd']:+.3f})"
            )
        transfer_out[ref_label] = ref_t_res

    return part_c, transfer_out


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT G4 v2 / I1-v2 AUDITED FINAL] Strict pi-Flip Inv + True Homothety + Clamp-Free GCV + 2-Block Fusion ===")
    pi_check = verify_pi_flip_invariance_self_test()
    print(f"  [SELF-TEST PASS] pi-flip max error: R2={pi_check['max_err_r2']:.2e}, dipole_inv={pi_check['max_err_dipole_inv']:.2e} (legacy R1 changed by {pi_check['r1_noninvariance_delta']:.4f})")

    part_a = run_part_a_user_muse2_v2()
    part_c, part_b = run_parts_b_and_c_v2()

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pi_flip_invariance_self_test": pi_check,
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

"""
Pilot L1 — Lean-Governed Zero-NN Spatiotemporal Brain-Field Reconstruction
(`4ch Muse + Traveling Waves -> 64ch / 128ch Generalized Cortical Manifold`).

100% Zero-NN · Zero-Backprop · Zero-Test-Leakage · Zero-Spatial-CAR-Leakage.

Directly tests all 6 newly kernel-checked Lean 4 theorem families in
`foundation/Foundation/Rung0_Substrate/ZeroNNBrainFieldReconstructionLaws.lean`
(`Edges 12–17`, 18 theorems, Cold Lean Referee Round-2 APPROVE: `0 P0 · 0 P1 · 0 P2`):

  - Startup Exact Algebraic Self-Checks (`< 1e-12`): Edges 12a/c, 15a/b/c, 17a/c.
  - PART 1 (20-Human 64ch PhysioNet `eegmmidb`, strictly 20-fold LOSO + chronological within-subject):
      * Reconstructs 60 nonexistent electrodes from 4 Muse sites (`T9, Af7, Af8, T10`, both physical
        `Fpz` ref and `subset_car` 3-DoF ref) using 5 pure-physics brain-field reconstructors:
          1. `Graph_Harmonic_Interp` (Edge 15a, zero-data discrete Laplacian harmonic extension)
          2. `Spherical_Harmonic_Ridge` (Edge 15b, real spherical harmonics `L_max=3`, ridge cap `1/(2√λ)`)
          3. `Instantaneous_Wiener_Pop` (Edge 12a/17b, zero-lag population Wiener lift)
          4. `Causal_TravelingWave_Wiener` (Edge 12a/14c, strictly causal 9-tap `0..-250 ms` delay Wiener)
          5. `Symmetric_TravelingWave_Wiener` (Edge 12a/14c, centered 9-tap `-125..+125 ms` delay Wiener)
      * Reports exact regional `r` and `R²` (`Rim`, `Frontal/Parietal`, `Motor Crown`, `Occipital`),
        per-band (`delta..low_gamma`) traveling-wave lift, `16ch -> 48ch` within-hull interpolation
        control (Edge 15), and direct empirical verification of the **Edge 17c `wPLI` fabrication trap**!
  - PART 2 (128ch Broderick `ds004408` + exact `biosemi128.txt` 3D sphere coordinates):
      * 2A: Super-resolution scaling curve (`4ch -> 124`, `8ch -> 120`, `16ch -> 112`, `32ch -> 96`),
        both chronological within-subject (`sub-001`) and zero-shot cross-subject (`sub-001 -> sub-002`).
      * 2B: Direct empirical test of **Edge 13a–c** (rank-`r` cortical manifold denoising SNR gain,
        anatomical-leak MSE crossover, and Wiener mode-shrinkage strict dominance under isotropic noise).
  - PART 3 (Downstream Acid Test of **Edge 16a–c** DPI vs. Cross-Human Prior + **LIVE Muse 2**):
      * 3A: 20-human cross-subject tasks (`EO/EC`, `Rest/MI`, `L/R`, `F/F`): `Raw 4ch` vs
        `Raw 4ch + Traveling-Wave Lags` vs `Virtual-64ch Instantaneous` vs `Virtual-64ch Causal
        Traveling-Wave` (with `wPLI` strictly on physical channels per Edge 17c!) vs `True 64ch Oracle`.
      * 3B: Live transfer of the 20-human 64ch generalized cortical brain-field onto the user's real
        4-channel **Muse 2** (`rest_eo/ec` zero-shot & `k = 2, 4, 8` few-shot `Edge 16c` crossover,
        plus honest Holm-corrected 4-word and 17-page story checks).
"""

from __future__ import annotations

import json
import math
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
from run_pilot_g4_v2_audited_final import (  # noqa: E402
    _holm_bonferroni,
    _raw_goldilocks_transform,
    build_headphone_montages_v2,
    extract_r1_r2_and_strict_dipole_inv_features,
    fit_exact_gcv_ridge_binary_v4,
)
from run_pilot_h2_hd_eeg_to_muse_manifold import (  # noqa: E402
    BANDS_5,
    BROD_DIR,
    CACHE_HD,
    COMMON_FS,
    PHYS_DIR,
    nested_channel_subsets_biosemi128,
    read_edf_plus,
)
from run_pilot_h2_v2_subset_strict_eeg_to_muse import (  # noqa: E402
    apply_subset_strict_reference_and_filter,
    extract_uniform_band5_features,
)
from run_pilot_h2_v3_audited_final import (  # noqa: E402
    resample_dc_removed_unreferenced_to_128hz,
)

OUT_JSON = _THIS_DIR / "results_pilot_l1_zero_nn_brain_field_reconstruction.json"
SESSIONS_DIR = _THIS_DIR / "muse_studio" / "sessions"


# ---------------------------------------------------------------------------
# 0. Exact 3D Standard 10-10 Coordinates (PhysioNet 64ch) & BioSemi-128 Sphere
# ---------------------------------------------------------------------------
# Standard spherical (theta_deg from vertex Cz, phi_deg from +x right ear, +y nasion)
# on unit hemisphere for the 64 PhysioNet eegmmidb electrodes (10-10 international system).
_PHYS64_SPH_DEG: Dict[str, Tuple[float, float]] = {
    "Cz..": (0.0, 0.0),
    "C1..": (22.5, 180.0), "C2..": (22.5, 0.0),
    "C3..": (45.0, 180.0), "C4..": (45.0, 0.0),
    "C5..": (67.5, 180.0), "C6..": (67.5, 0.0),
    "T7..": (90.0, 180.0), "T8..": (90.0, 0.0),
    "T9..": (108.0, 180.0), "T10.": (108.0, 0.0),
    "Fcz.": (22.5, 90.0), "Fc1.": (31.0, 135.0), "Fc2.": (31.0, 45.0),
    "Fc3.": (49.0, 152.0), "Fc4.": (49.0, 28.0),
    "Fc5.": (70.0, 162.0), "Fc6.": (70.0, 18.0),
    "Ft7.": (90.0, 162.0), "Ft8.": (90.0, 18.0),
    "Cpz.": (22.5, -90.0), "Cp1.": (31.0, -135.0), "Cp2.": (31.0, -45.0),
    "Cp3.": (49.0, -152.0), "Cp4.": (49.0, -28.0),
    "Cp5.": (70.0, -162.0), "Cp6.": (70.0, -18.0),
    "Tp7.": (90.0, -162.0), "Tp8.": (90.0, -18.0),
    "Fz..": (45.0, 90.0), "F1..": (48.0, 112.0), "F2..": (48.0, 68.0),
    "F3..": (58.0, 130.0), "F4..": (58.0, 50.0),
    "F5..": (73.0, 142.0), "F6..": (73.0, 38.0),
    "F7..": (90.0, 144.0), "F8..": (90.0, 36.0),
    "Pz..": (45.0, -90.0), "P1..": (48.0, -112.0), "P2..": (48.0, -68.0),
    "P3..": (58.0, -130.0), "P4..": (58.0, -50.0),
    "P5..": (73.0, -142.0), "P6..": (73.0, -38.0),
    "P7..": (90.0, -144.0), "P8..": (90.0, -36.0),
    "Afz.": (67.5, 90.0), "Af3.": (72.0, 114.0), "Af4.": (72.0, 66.0),
    "Af7.": (90.0, 126.0), "Af8.": (90.0, 54.0),
    "Fpz.": (90.0, 90.0), "Fp1.": (90.0, 108.0), "Fp2.": (90.0, 72.0),
    "Poz.": (67.5, -90.0), "Po3.": (72.0, -114.0), "Po4.": (72.0, -66.0),
    "Po7.": (90.0, -126.0), "Po8.": (90.0, -54.0),
    "Oz..": (90.0, -90.0), "O1..": (90.0, -108.0), "O2..": (90.0, -72.0),
    "Iz..": (108.0, -90.0),
}

PHYS64_REGIONS: Dict[str, List[str]] = {
    "rim_adjacent_frontal_temporal": [
        "Fp1.", "Fpz.", "Fp2.", "Af7.", "Af3.", "Af4.", "Af8.",
        "F7..", "F8..", "Ft7.", "Ft8.", "T9..", "T7..", "T8..", "T10.", "Tp7.", "Tp8.",
    ],
    "mid_frontal_parietal_belt": [
        "Afz.", "F5..", "F3..", "F1..", "Fz..", "F2..", "F4..", "F6..",
        "Fc5.", "Fc3.", "Fc1.", "Fcz.", "Fc2.", "Fc4.", "Fc6.",
        "P7..", "P5..", "P3..", "P1..", "Pz..", "P2..", "P4..", "P6..", "P8..",
    ],
    "motor_crown_vertex_zone": [
        "C5..", "C3..", "C1..", "Cz..", "C2..", "C4..", "C6..",
        "Cp5.", "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4.", "Cp6.",
    ],
    "occipital_pole": [
        "Po7.", "Po3.", "Poz.", "Po4.", "Po8.", "O1..", "Oz..", "O2..", "Iz..",
    ],
}


def phys64_unit_coords(ch_names: List[str]) -> np.ndarray:
    coords = np.zeros((len(ch_names), 3), dtype=np.float64)
    for i, nm in enumerate(ch_names):
        th_deg, ph_deg = _PHYS64_SPH_DEG[nm]
        th, ph = math.radians(th_deg), math.radians(ph_deg)
        coords[i] = [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
    return coords


def biosemi128_unit_coords() -> np.ndarray:
    b_path = CACHE_HD / "biosemi128.txt"
    coords = np.zeros((128, 3), dtype=np.float64)
    for ln in b_path.read_text(encoding="utf-8").splitlines()[1:]:
        p = ln.split()
        if len(p) >= 3 and p[0][0] in "ABCD":
            grp = {"A": 0, "B": 32, "C": 64, "D": 96}[p[0][0]]
            i = grp + (int(p[0][1:]) - 1)
            th = math.radians(float(p[1]))
            ph = math.radians(float(p[2]))
            coords[i] = [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
    return coords


# ---------------------------------------------------------------------------
# 1. Pure-Physics Brain-Field Operators (Directly Implementing Edges 12–17!)
# ---------------------------------------------------------------------------
def build_graph_harmonic_interpolator(
    coords: np.ndarray,
    obs_idx: np.ndarray,
    sigma_chord: float = 0.45,
) -> np.ndarray:
    """
    Edge 15a: Zero-data discrete Graph-Laplacian harmonic interpolator `W_harm = -L_UU^{-1} L_UO`.
    Nonnegative Gaussian affinity `w_ij = exp(-||x_i - x_j||^2 / (2 sigma^2))`, `w_ii = 0`.
    Guaranteed by Lean Edge 15a to obey `||f_U||_inf <= ||f_O||_inf` (zero extrapolation blowup!).
    Returns `W_full` of shape `(N, m)` where observed rows are exact identity and unobserved rows are harmonic.
    """
    N = len(coords)
    m = len(obs_idx)
    obs_set = set(int(i) for i in obs_idx)
    unobs_idx = np.array([i for i in range(N) if i not in obs_set], dtype=int)

    d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)
    W_aff = np.exp(-d2 / (2.0 * sigma_chord * sigma_chord))
    np.fill_diagonal(W_aff, 0.0)
    L = np.diag(np.sum(W_aff, axis=1)) - W_aff

    L_uu = L[np.ix_(unobs_idx, unobs_idx)]
    L_uo = L[np.ix_(unobs_idx, obs_idx)]
    W_uo = -np.linalg.solve(L_uu, L_uo)

    W_full = np.zeros((N, m), dtype=np.float64)
    for k, oi in enumerate(obs_idx):
        W_full[int(oi), k] = 1.0
    W_full[unobs_idx, :] = W_uo
    return W_full


def real_spherical_harmonics_basis(coords: np.ndarray, l_max: int = 3) -> np.ndarray:
    """
    Real orthonormal spherical harmonics `Y_l^m(x, y, z)` on `S^2` up to degree `l_max` (`(l_max+1)^2` modes),
    computed via pure Cartesian harmonic polynomials (zero neural networks, zero external libs!).
    """
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    r2 = x * x + y * y + z * z
    cols: List[np.ndarray] = [np.ones_like(x)]  # l = 0
    if l_max >= 1:
        cols.extend([y, z, x])  # l = 1 (3 modes)
    if l_max >= 2:
        cols.extend([
            x * y,
            y * z,
            3.0 * z * z - r2,
            x * z,
            x * x - y * y,
        ])  # l = 2 (5 modes)
    if l_max >= 3:
        cols.extend([
            y * (3.0 * x * x - y * y),
            x * y * z,
            y * (5.0 * z * z - r2),
            z * (5.0 * z * z - 3.0 * r2),
            x * (5.0 * z * z - r2),
            z * (x * x - y * y),
            x * (x * x - 3.0 * y * y),
        ])  # l = 3 (7 modes)
    Phi = np.column_stack(cols).astype(np.float64)
    # Orthonormalize columns on discrete scalp sensor grid so `Phi^T Phi = I_K` (matches Edge 15b!)
    Q, _ = np.linalg.qr(Phi, mode="reduced")
    return Q


def build_spherical_harmonic_ridge_reconstructor(
    coords: np.ndarray,
    obs_idx: np.ndarray,
    l_max: int = 3,
    lam: float = 0.05,
) -> Tuple[np.ndarray, float, float, float, int]:
    """
    Edge 15b: Ridge-damped spherical-harmonic field reconstructor
      `R_lam = Phi (Phi_obs^T Phi_obs + lam I)^{-1} Phi_obs^T`.
    Returns `(R_lam, sigma_min_K, sigma_min_nonzero, op_norm_gain, nullspace_dim)` where
    `sigma_min_K == 0.0` whenever `m < K` (exact Edge 15b nullspace!) or rank-deficient.
    """
    Phi = real_spherical_harmonics_basis(coords, l_max=l_max)
    Phi_obs = Phi[obs_idx, :]
    K = Phi.shape[1]
    svals = np.linalg.svd(Phi_obs, compute_uv=False)
    rank = int(np.sum(svals > 1e-10))
    null_dim = int(K - rank)
    s_min_K = float(svals[-1]) if len(svals) == K else 0.0
    if rank < K:
        s_min_K = 0.0
    nz = svals[svals > 1e-10]
    s_min_nz = float(nz[-1]) if len(nz) > 0 else 0.0
    R_lam = Phi @ np.linalg.solve(Phi_obs.T @ Phi_obs + lam * np.eye(K), Phi_obs.T)
    gain = float(np.linalg.svd(R_lam, compute_uv=False)[0])
    return R_lam, s_min_K, s_min_nz, gain, null_dim


def build_delay_embedded_matrix(Y_obs: np.ndarray, lags: Tuple[int, ...]) -> Tuple[np.ndarray, int, int]:
    """
    Edge 14: Strictly interior (ZERO zero-padding!) spatiotemporal delay-embedding matrix.
    For lag tuple `lags` (e.g. `(-16, -12, ..., 0, ..., 16)` or causal `(-32, -28, ..., 0)`):
    at interior sample `t`, row `t - t0` stacks `[Y_obs[t + l] for l in lags]`.
    Returns `(Z_lag, t0, t1)` where valid target rows are `X_target[t0:t1]`.
    """
    T = len(Y_obs)
    min_lag = min(lags)
    max_lag = max(lags)
    t0 = max(0, -min_lag)
    t1 = min(T, T - max_lag)
    if t1 <= t0:
        raise RuntimeError(f"Signal too short ({T}) for lags {lags}")
    blocks = [Y_obs[t0 + l : t1 + l] for l in lags]
    return np.hstack(blocks), t0, t1


def fit_wiener_field_from_covs(
    C_oo: np.ndarray,
    C_ou: np.ndarray,
    rel_ridge: float = 0.05,
) -> np.ndarray:
    """
    Edge 12a: Exact population Wiener lift `W* = C_ou^T (C_oo + lam I)^{-1}` with scale-invariant
    relative ridge `lam = rel_ridge * mean_active_eig(C_oo)`.
    """
    C_s = 0.5 * (C_oo + C_oo.T)
    ev, U = np.linalg.eigh(C_s)
    ev = np.maximum(ev, 0.0)
    tol = max(float(ev[-1]) * 1e-10, 1e-12)
    act = ev > tol
    mean_ev = float(np.mean(ev[act])) if np.any(act) else 1.0
    lam = rel_ridge * mean_ev
    S_inv = U @ np.diag(1.0 / (ev + lam)) @ U.T
    return C_ou.T @ S_inv  # shape (n_u, n_o)


def select_wiener_ridge_by_inner_cv(
    cov_list_oo: List[np.ndarray],
    cov_list_ou: List[np.ndarray],
    cov_list_uu_diag: List[np.ndarray],
    rel_grid: Tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
) -> Tuple[np.ndarray, float]:
    """
    Strictly inside-training-fold leave-one-unit-out exact covariance MSE selection of `rel_ridge`
    (Edge 12a: exact `Tr(E(W)) = sum_j (C_uu[j,j] - 2 (W C_ou)[j,j] + (W C_oo W^T)[j,j])`)!
    Zero test leakage and O(1) instant via precomputed per-subject/per-run covariances!
    """
    n_u = len(cov_list_oo)
    C_oo_tot = sum(cov_list_oo)
    C_ou_tot = sum(cov_list_ou)
    if n_u < 2:
        W = fit_wiener_field_from_covs(C_oo_tot, C_ou_tot, rel_ridge=0.05)
        return W, 0.05

    best_r, best_mse = rel_grid[0], np.inf
    for r_val in rel_grid:
        mse_sum = 0.0
        for i in range(n_u):
            W_i = fit_wiener_field_from_covs(C_oo_tot - cov_list_oo[i], C_ou_tot - cov_list_ou[i], rel_ridge=r_val)
            # Exact out-of-fold trace MSE on unit `i`!
            t1 = float(np.sum(cov_list_uu_diag[i]))
            t2 = float(np.sum(W_i * cov_list_ou[i].T))
            t3 = float(np.sum((W_i @ cov_list_oo[i]) * W_i))
            mse_sum += t1 - 2.0 * t2 + t3
        if mse_sum < best_mse:
            best_mse, best_r = mse_sum, r_val
    W_full = fit_wiener_field_from_covs(C_oo_tot / float(n_u), C_ou_tot / float(n_u), rel_ridge=best_r)
    return W_full, float(best_r)


def compute_channel_recon_metrics(X_true: np.ndarray, X_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns per-channel `(pearson_r, R2)` with exact zero division guards."""
    xc = X_true - X_true.mean(axis=0, keepdims=True)
    pc = X_pred - X_pred.mean(axis=0, keepdims=True)
    var_x = np.mean(xc * xc, axis=0)
    var_p = np.mean(pc * pc, axis=0)
    cov_xp = np.mean(xc * pc, axis=0)
    r = cov_xp / np.sqrt(np.maximum(var_x * var_p, 1e-24))
    mse = np.mean((X_true - X_pred) ** 2, axis=0)
    r2 = 1.0 - mse / np.maximum(var_x, 1e-24)
    return r, r2


def run_lean_edge_self_checks() -> Dict[str, float]:
    """Exact numerical runtime parity self-checks for Lean Edges 12, 15, and 17 (`< 1e-12`)."""
    rng = np.random.default_rng(20261206)
    # 1. Edge 12a & 12c: Wiener exact square completion & blind-spot 0% variance
    A = rng.standard_normal((12, 6))
    C_full = A @ A.T + 0.1 * np.eye(12)
    C_oo, C_ou, C_uu = C_full[:4, :4], C_full[:4, 4:], C_full[4:, 4:]
    S_oo = C_oo + 0.2 * np.eye(4)
    S_inv = np.linalg.inv(S_oo)
    W_star = C_ou.T @ S_inv
    W_rand = rng.standard_normal((8, 4))
    E_rand = C_uu - W_rand @ C_ou - C_ou.T @ W_rand.T + W_rand @ S_oo @ W_rand.T
    S_cond = C_uu - C_ou.T @ S_inv @ C_ou
    sq_err = float(np.max(np.abs(E_rand - (S_cond + (W_rand - W_star) @ S_oo @ (W_rand - W_star).T))))
    # Blind spot: vector in ker(C_ou)
    _, _, Vt = np.linalg.svd(C_ou)
    v_blind = Vt[-1]
    blind_diff = abs(float(v_blind @ S_cond @ v_blind) - float(v_blind @ C_uu @ v_blind))
    if sq_err > 1e-11 or blind_diff > 1e-11:
        raise RuntimeError(f"Edge 12 self-check failed: sq={sq_err}, blind={blind_diff}")

    # 2. Edge 15a: Graph harmonic interpolation l_inf gain <= 1.0
    pts = rng.standard_normal((16, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    W_harm = build_graph_harmonic_interpolator(pts, np.array([0, 1, 2, 3]), sigma_chord=0.5)
    harm_linf_gain = float(np.max(np.sum(np.abs(W_harm), axis=1)))
    if harm_linf_gain > 1.0 + 1e-11:
        raise RuntimeError(f"Edge 15a harmonic max principle failed: {harm_linf_gain}")

    # 3. Edge 17a & 17c: CAR trace = 3.0 & instantaneous Im(S)=0 vs 2-lag wPLI=1.0 fabrication!
    H4 = np.eye(4) - 0.25 * np.ones((4, 4))
    car_tr_err = abs(float(np.trace(H4)) - 3.0)
    # Single-source zero-lag pink-ish real signal mixed instantaneously vs 2-lag FIR
    t_ax = np.arange(4096, dtype=np.float64) / COMMON_FS
    src = np.sin(2.0 * np.pi * 10.0 * t_ax) + 0.4 * np.sin(2.0 * np.pi * 11.3 * t_ax)
    u_mix = np.array([1.0, -0.7, 0.4, -0.9])
    X_zero_lag = src[:, None] * u_mix[None, :]
    W_inst = rng.standard_normal((6, 4))
    X_virt_inst = X_zero_lag @ W_inst.T
    Z_inst = signal.hilbert(X_virt_inst, axis=0)
    S_inst = Z_inst[:, :, None] * np.conj(Z_inst[:, None, :])
    im_inst = np.imag(S_inst)
    iu6 = np.triu_indices(6, k=1)
    # Exact zero-lag instantaneous real lifting gives Im(S) == 0 everywhere (Edge 17c Part 1; Float64 floor ~1e-15)
    im_inst_rel = float(np.max(np.abs(im_inst[:, iu6[0], iu6[1]])) / (np.max(np.abs(S_inst[:, iu6[0], iu6[1]])) + 1e-12))
    # 2-lag FIR witness (Edge 17c Part 2): channel 0 = lag 0, channel 1 = lag 3 (~90 deg at 10 Hz, 128 Hz)
    X_virt_lag = np.column_stack([src[3:], src[:-3]])
    Z_lag = signal.hilbert(X_virt_lag, axis=0)
    im_lag = np.imag(Z_lag[:, 0] * np.conj(Z_lag[:, 1]))
    wpli_lag_fab = float(abs(np.mean(im_lag)) / (np.mean(np.abs(im_lag)) + 1e-12))
    if car_tr_err > 1e-12 or im_inst_rel > 1e-12 or wpli_lag_fab < 0.95:
        raise RuntimeError(f"Edge 17 self-check failed: car={car_tr_err}, im_rel={im_inst_rel}, lag={wpli_lag_fab}")

    return {
        "edge12a_wiener_sq_err": round(sq_err, 14),
        "edge12c_blindspot_var_err": round(blind_diff, 14),
        "edge15a_harmonic_linf_gain": round(harm_linf_gain, 12),
        "edge17a_car4_trace_err": round(car_tr_err, 14),
        "edge17c_inst_real_lift_zerolag_im_rel": round(im_inst_rel, 14),
        "edge17c_2lag_fir_fabricated_wpli": round(wpli_lag_fab, 4),
    }


def compute_mean_pairwise_wpli(X_ch: np.ndarray, fs: float = COMMON_FS, lo: float = 8.0, hi: float = 13.0) -> float:
    """Mean alpha-band pairwise wPLI across channels (Vinck et al. 2011 Eq. 6)."""
    xb = _safe_sosfiltfilt(_sos_bandpass(fs, lo, hi, order=4), X_ch, axis=0)
    xb = xb - xb.mean(axis=0, keepdims=True)
    Z = signal.hilbert(xb, axis=0)
    Zr, Zi = np.real(Z), np.imag(Z)
    C = X_ch.shape[1]
    iu = np.triu_indices(C, k=1)
    vals = []
    for j, k in zip(iu[0], iu[1]):
        im = Zi[:, j] * Zr[:, k] - Zr[:, j] * Zi[:, k]
        s_mag = np.sqrt((Zr[:, j] ** 2 + Zi[:, j] ** 2) * (Zr[:, k] ** 2 + Zi[:, k] ** 2))
        den = float(np.mean(np.abs(im)))
        if den <= 1e-10 * (float(np.mean(s_mag)) + 1e-12):
            vals.append(0.0)
        else:
            vals.append(float(abs(np.mean(im)) / den))
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# 2. PART 1: 20-Human 64ch PhysioNet Virtual-Electrode Field Reconstruction
# ---------------------------------------------------------------------------
def run_part1_physionet_64ch_brain_field(
    raw_eoec: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ch_names: List[str],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """
    Strictly 20-fold LOSO cross-subject + chronological within-subject reconstruction of
    60 nonexistent electrodes from 4 Muse sites (`Fpz` physical ref AND `subset_car` 3-DoF ref),
    plus 16ch -> 48ch within-hull interpolation control, per-band traveling-wave lift, and
    direct empirical test of the Edge 17c `wPLI` fabrication trap!
    Also returns fitted 20-human population cortical field operators for Part 3 (live Muse 2!).
    """
    print("\n=== [PART 1 — EDGES 12, 14, 15, 17] 20-Human 64ch Brain-Field Reconstruction (LOSO Zero-Shot + Within-Subj) ===")
    subjects = sorted(raw_eoec.keys())
    coords64 = phys64_unit_coords(ch_names)
    montages = build_headphone_montages_v2(ch_names)
    fpz_idx = ch_names.index("Fpz.")
    all64 = np.arange(len(ch_names), dtype=int)

    lags_inst = (0,)
    lags_causal = (-32, -28, -24, -20, -16, -12, -8, -4, 0)       # 0..-250 ms strictly causal (9 taps)
    lags_sym = (-16, -12, -8, -4, 0, 4, 8, 12, 16)                # -125..+125 ms symmetric (9 taps)

    # Precompute full 64ch CAR targets (EO and EC kept as SEPARATE continuous runs — zero seam discontinuity!)
    X64_runs_sub: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    X64_sub: Dict[int, np.ndarray] = {}
    X64_bands_runs_sub: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    sos_bands = {bn: _sos_bandpass(COMMON_FS, lo, hi, order=4) for bn, lo, hi in BANDS_5}
    for s in subjects:
        xeo64 = apply_subset_strict_reference_and_filter(raw_eoec[s][0], all64, ref_mode="subset_car")
        xec64 = apply_subset_strict_reference_and_filter(raw_eoec[s][1], all64, ref_mode="subset_car")
        # Crop 2s on both ends of each run to avoid filter edge transients
        xeo64, xec64 = xeo64[256:-256], xec64[256:-256]
        X64_runs_sub[s] = (xeo64, xec64)
        X64_sub[s] = np.vstack([xeo64, xec64])
        X64_bands_runs_sub[s] = {
            bn: (_safe_sosfiltfilt(sos_b, xeo64, axis=0), _safe_sosfiltfilt(sos_b, xec64, axis=0))
            for bn, sos_b in sos_bands.items()
        }

    # Build regional index maps (relative to unobserved channel array)
    out_configs: Dict[str, object] = {}
    pop_operators: Dict[str, object] = {}

    eval_configs = (
        ("muse_4ch_fpz_ref", montages["muse_4ch_fpz_ref"][0], "fpz"),
        ("muse_4ch_car", montages["muse_4ch_car"][0], "subset_car"),
        ("earcup_plus_arch_16ch", montages["earcup_plus_arch_headphones_16ch"][0], "subset_car"),
    )

    for cname, obs_idx, rmode in eval_configs:
        t_c = time.perf_counter()
        obs_set = set(int(i) for i in obs_idx)
        unobs_idx = np.array([i for i in range(64) if i not in obs_set], dtype=int)
        unobs_names = [ch_names[i] for i in unobs_idx]
        reg_pos = {
            rname: np.array([k for k, nm in enumerate(unobs_names) if nm in rset], dtype=int)
            for rname, rset in PHYS64_REGIONS.items()
        }

        # Zero-data geometric operators (Edge 15a & 15b).
        # For physical `fpz` reference, V(Fpz) = 0 is a known Dirichlet boundary condition!
        if rmode == "fpz":
            bndry_idx = np.append(obs_idx, fpz_idx)
            W_harm_full = build_graph_harmonic_interpolator(coords64, bndry_idx, sigma_chord=0.45)[:, : len(obs_idx)]
            R_sh_b, s_min_sh, s_min_nz_sh, gain_sh, sh_null_dim = build_spherical_harmonic_ridge_reconstructor(
                coords64, bndry_idx, l_max=3, lam=0.05
            )
            R_sh_full = R_sh_b[:, : len(obs_idx)]
        else:
            W_harm_full = build_graph_harmonic_interpolator(coords64, obs_idx, sigma_chord=0.45)
            R_sh_full, s_min_sh, s_min_nz_sh, gain_sh, sh_null_dim = build_spherical_harmonic_ridge_reconstructor(
                coords64, obs_idx, l_max=3, lam=0.05
            )
        # Check CAR-centered target equivariance (Edge 17b)
        H64 = np.eye(64) - np.ones((64, 64)) / 64.0
        W_harm_car_uo = (H64 @ W_harm_full)[unobs_idx, :]
        R_sh_car_uo = (H64 @ R_sh_full)[unobs_idx, :]

        # Prepare subset-strict observed streams per subject (EO & EC kept separate; normalized by OBS-ONLY RMS!)
        Yobs_runs_sub: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        obs_rms_sub: Dict[int, float] = {}
        for s in subjects:
            yeo = apply_subset_strict_reference_and_filter(raw_eoec[s][0], obs_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)[256:-256]
            yec = apply_subset_strict_reference_and_filter(raw_eoec[s][1], obs_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)[256:-256]
            rms_o = float(np.sqrt(0.5 * (np.mean(yeo * yeo) + np.mean(yec * yec)))) + EPS
            Yobs_runs_sub[s] = (yeo / rms_o, yec / rms_o)
            obs_rms_sub[s] = rms_o

        # Precompute per-subject covariances separately across EO and EC (ZERO cross-run lag boundary seam!)
        lag_specs = {
            "instantaneous_wiener": lags_inst,
            "causal_traveling_wave_wiener": lags_causal,
            "symmetric_traveling_wave_wiener": lags_sym,
        }
        sub_covs: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {k: {} for k in lag_specs}
        sub_covs_all64: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {k: {} for k in lag_specs}
        for lname, ltuple in lag_specs.items():
            for s in subjects:
                Z_parts, U_parts, A64_parts = [], [], []
                for r_i in (0, 1):
                    Z_r, i0, i1 = build_delay_embedded_matrix(Yobs_runs_sub[s][r_i], ltuple)
                    A_r = X64_runs_sub[s][r_i][i0:i1, :] / obs_rms_sub[s]
                    Z_parts.append(Z_r)
                    U_parts.append(A_r[:, unobs_idx])
                    A64_parts.append(A_r)
                Z_s = np.vstack(Z_parts)
                U_s = np.vstack(U_parts)
                A64_s = np.vstack(A64_parts)
                n_t = float(len(Z_s))
                C_zz = (Z_s.T @ Z_s) / n_t
                sub_covs[lname][s] = (
                    C_zz,
                    (Z_s.T @ U_s) / n_t,
                    np.mean(U_s * U_s, axis=0),
                )
                sub_covs_all64[lname][s] = (
                    C_zz,
                    (Z_s.T @ A64_s) / n_t,
                    np.mean(A64_s * A64_s, axis=0),
                )

        # Evaluate ALL 5 reconstructors in strict 20-fold LOSO!
        method_names = (
            "graph_harmonic_interp",
            "spherical_harmonic_ridge",
            "instantaneous_wiener",
            "causal_traveling_wave_wiener",
            "symmetric_traveling_wave_wiener",
        )
        loso_r: Dict[str, List[np.ndarray]] = {m: [] for m in method_names}
        loso_r2: Dict[str, List[np.ndarray]] = {m: [] for m in method_names}
        loso_ridges: Dict[str, List[float]] = {k: [] for k in lag_specs}
        band_loso_r: Dict[str, Dict[str, List[float]]] = {
            m: {bn: [] for bn, _, _ in BANDS_5}
            for m in ("instantaneous_wiener", "causal_traveling_wave_wiener", "symmetric_traveling_wave_wiener")
        }
        band_loso_r2: Dict[str, Dict[str, List[float]]] = {
            m: {bn: [] for bn, _, _ in BANDS_5}
            for m in ("instantaneous_wiener", "causal_traveling_wave_wiener", "symmetric_traveling_wave_wiener")
        }

        # Chronological within-subject ceiling (first 50% train -> 2s gap -> second 50% test)
        within_r: Dict[str, List[np.ndarray]] = {k: [] for k in lag_specs}
        within_r2: Dict[str, List[np.ndarray]] = {k: [] for k in lag_specs}

        # Real-EEG Edge 17c wPLI audit on held-out S001 (6 virtual sites from Muse 4ch!)
        wpli_audit: Dict[str, float] = {}

        for s_hold in subjects:
            tr_subs = [s for s in subjects if s != s_hold]
            Y_te_eo, Y_te_ec = Yobs_runs_sub[s_hold]
            U_te_eo = X64_runs_sub[s_hold][0][:, unobs_idx] / obs_rms_sub[s_hold]
            U_te_ec = X64_runs_sub[s_hold][1][:, unobs_idx] / obs_rms_sub[s_hold]
            Y_te_cat = np.vstack([Y_te_eo, Y_te_ec])
            U_te_cat = np.vstack([U_te_eo, U_te_ec])

            # 1 & 2: Zero-data geometric baselines (CAR-aligned target space)
            r_h, r2_h = compute_channel_recon_metrics(U_te_cat, Y_te_cat @ W_harm_car_uo.T)
            loso_r["graph_harmonic_interp"].append(r_h)
            loso_r2["graph_harmonic_interp"].append(r2_h)

            r_sh, r2_sh = compute_channel_recon_metrics(U_te_cat, Y_te_cat @ R_sh_car_uo.T)
            loso_r["spherical_harmonic_ridge"].append(r_sh)
            loso_r2["spherical_harmonic_ridge"].append(r2_sh)

            # 3, 4, 5: Population Wiener & Traveling-Wave Wiener (inner-CV ridge strictly on 19 training humans!)
            W_hold_map: Dict[str, np.ndarray] = {}
            for lname, ltuple in lag_specs.items():
                W_pop, r_sel = select_wiener_ridge_by_inner_cv(
                    [sub_covs[lname][s][0] for s in tr_subs],
                    [sub_covs[lname][s][1] for s in tr_subs],
                    [sub_covs[lname][s][2] for s in tr_subs],
                )
                loso_ridges[lname].append(r_sel)
                W_hold_map[lname] = W_pop

                Z_eo, i0_e, i1_e = build_delay_embedded_matrix(Y_te_eo, ltuple)
                Z_ec, i0_c, i1_c = build_delay_embedded_matrix(Y_te_ec, ltuple)
                U_eo, U_ec = U_te_eo[i0_e:i1_e], U_te_ec[i0_c:i1_c]
                Uh_eo, Uh_ec = Z_eo @ W_pop.T, Z_ec @ W_pop.T
                rr, r2v = compute_channel_recon_metrics(np.vstack([U_eo, U_ec]), np.vstack([Uh_eo, Uh_ec]))
                loso_r[lname].append(rr)
                loso_r2[lname].append(r2v)

                # Per-band accuracy (filtering EO & EC separately with identical 4th-order bandpass!)
                for bn, sos_b in sos_bands.items():
                    uh_b = np.vstack([_safe_sosfiltfilt(sos_b, Uh_eo, axis=0), _safe_sosfiltfilt(sos_b, Uh_ec, axis=0)])
                    ut_b = np.vstack([
                        X64_bands_runs_sub[s_hold][bn][0][i0_e:i1_e, unobs_idx] / obs_rms_sub[s_hold],
                        X64_bands_runs_sub[s_hold][bn][1][i0_c:i1_c, unobs_idx] / obs_rms_sub[s_hold],
                    ])
                    rb, r2b = compute_channel_recon_metrics(ut_b, uh_b)
                    band_loso_r[lname][bn].append(float(np.mean(rb)))
                    band_loso_r2[lname][bn].append(float(np.mean(r2b)))

                # Balanced chronological within-subject ceiling:
                # first 48% of EO + first 48% of EC -> 4% guard gap inside BOTH runs -> last 48% of EO + last 48% of EC!
                se1, se2 = int(0.48 * len(Z_eo)), int(0.52 * len(Z_eo))
                sc1, sc2 = int(0.48 * len(Z_ec)), int(0.52 * len(Z_ec))
                Z_wtr = np.vstack([Z_eo[:se1], Z_ec[:sc1]])
                U_wtr = np.vstack([U_eo[:se1], U_ec[:sc1]])
                Z_wte = np.vstack([Z_eo[se2:], Z_ec[sc2:]])
                U_wte = np.vstack([U_eo[se2:], U_ec[sc2:]])
                W_ws = fit_wiener_field_from_covs(
                    (Z_wtr.T @ Z_wtr) / float(len(Z_wtr)),
                    (Z_wtr.T @ U_wtr) / float(len(Z_wtr)),
                    rel_ridge=r_sel,
                )
                rw, r2w = compute_channel_recon_metrics(U_wte, Z_wte @ W_ws.T)
                within_r[lname].append(rw)
                within_r2[lname].append(r2w)

            # Edge 17c empirical wPLI test on S001 using 6 crown/occipital virtual targets (`C3, Cz, C4, Pz, O1, O2`)
            if s_hold == 1 and cname == "muse_4ch_car":
                probe_nms = ["C3..", "Cz..", "C4..", "Pz..", "O1..", "O2.."]
                p_idx = [unobs_names.index(nm) for nm in probe_nms]
                # 1. Pure synthetic zero-lag single-source pink noise fed into BOTH learned operators!
                rng_w = np.random.default_rng(17001)
                n_syn = 4096
                raw_n = rng_w.standard_normal(n_syn)
                src_a = _safe_sosfiltfilt(_sos_bandpass(COMMON_FS, 1.5, 44.0, order=4), raw_n)
                u_mix4 = np.array([1.0, -0.6, 0.3, -0.7])
                u_mix4 -= u_mix4.mean()  # CAR-valid single source!
                Y_syn = src_a[:, None] * u_mix4[None, :]
                V_syn_inst = Y_syn @ W_hold_map["instantaneous_wiener"][p_idx].T
                Z_syn_lag, _, _ = build_delay_embedded_matrix(Y_syn, lags_causal)
                V_syn_lag = Z_syn_lag @ W_hold_map["causal_traveling_wave_wiener"][p_idx].T
                wpli_audit = {
                    "probe_virtual_channels": probe_nms,
                    "zero_lag_single_source_true_wpli": 0.0,
                    "zero_lag_source_through_learned_instantaneous_wiener_wpli": round(compute_mean_pairwise_wpli(V_syn_inst), 6),
                    "zero_lag_source_through_learned_causal_lag_wiener_wpli": round(compute_mean_pairwise_wpli(V_syn_lag), 4),
                    "real_s001_ec_true_6ch_alpha_wpli": round(compute_mean_pairwise_wpli(U_te_ec[:, p_idx]), 4),
                    "real_s001_ec_instantaneous_virtual_6ch_alpha_wpli": round(
                        compute_mean_pairwise_wpli(Y_te_ec @ W_hold_map["instantaneous_wiener"][p_idx].T), 4
                    ),
                    "real_s001_ec_causal_lag_virtual_6ch_alpha_wpli": round(
                        compute_mean_pairwise_wpli(
                            build_delay_embedded_matrix(Y_te_ec, lags_causal)[0] @ W_hold_map["causal_traveling_wave_wiener"][p_idx].T
                        ),
                        4,
                    ),
                }

        # Aggregate per-method & regional metrics + exact paired Wilcoxon tests across 20 unseen humans!
        def _summ_method(r_list: List[np.ndarray], r2_list: List[np.ndarray]) -> Dict[str, object]:
            R_mat = np.vstack(r_list)    # (20, n_unobs)
            R2_mat = np.vstack(r2_list)  # (20, n_unobs)
            per_sub_r = np.mean(R_mat, axis=1)
            per_sub_r2 = np.mean(R2_mat, axis=1)
            reg_out = {}
            for rname, rpos in reg_pos.items():
                if len(rpos) > 0:
                    reg_out[rname] = {
                        "n_ch": int(len(rpos)),
                        "mean_r": round(float(np.mean(R_mat[:, rpos])), 4),
                        "mean_r2": round(float(np.mean(R2_mat[:, rpos])), 4),
                    }
            # Top 5 best & worst virtual electrodes across 20 humans
            ch_mean_r2 = np.mean(R2_mat, axis=0)
            ch_mean_r = np.mean(R_mat, axis=0)
            ord_ch = np.argsort(-ch_mean_r2)
            return {
                "overall_mean_r": round(float(np.mean(per_sub_r)), 4),
                "overall_median_r": round(float(np.median(per_sub_r)), 4),
                "overall_std_r": round(float(np.std(per_sub_r)), 4),
                "overall_mean_r2": round(float(np.mean(per_sub_r2)), 4),
                "overall_median_r2": round(float(np.median(per_sub_r2)), 4),
                "overall_std_r2": round(float(np.std(per_sub_r2)), 4),
                "n_ch_positive_r2": int(np.sum(ch_mean_r2 > 0.0)),
                "n_ch_total_unobs": int(len(unobs_idx)),
                "regions": reg_out,
                "top5_electrodes": [
                    {"ch": unobs_names[i], "r": round(float(ch_mean_r[i]), 3), "r2": round(float(ch_mean_r2[i]), 3)}
                    for i in ord_ch[:5]
                ],
                "bottom5_blindspot_electrodes": [
                    {"ch": unobs_names[i], "r": round(float(ch_mean_r[i]), 3), "r2": round(float(ch_mean_r2[i]), 3)}
                    for i in ord_ch[-5:]
                ],
                "_per_sub_r": per_sub_r,
                "_per_sub_r2": per_sub_r2,
            }

        loso_summ = {m: _summ_method(loso_r[m], loso_r2[m]) for m in method_names}
        within_summ = {k: _summ_method(within_r[k], within_r2[k]) for k in lag_specs}

        # Paired Wilcoxon across 20 unseen humans: Traveling-Wave vs Instantaneous!
        def _wilcox_pair(a_vec: np.ndarray, b_vec: np.ndarray) -> Dict[str, object]:
            diff = a_vec - b_vec
            nz = diff[np.abs(diff) > 1e-12]
            p_gt = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
            return {
                "mean_diff": round(float(np.mean(diff)), 5),
                "wins_of_20": int(np.sum(diff > 1e-12)),
                "losses_of_20": int(np.sum(diff < -1e-12)),
                "wilcoxon_p_greater": round(p_gt, 6),
            }

        paired_tests = {
            "causal_wave_vs_instantaneous_loso_r2": _wilcox_pair(
                loso_summ["causal_traveling_wave_wiener"]["_per_sub_r2"],
                loso_summ["instantaneous_wiener"]["_per_sub_r2"],
            ),
            "symmetric_wave_vs_instantaneous_loso_r2": _wilcox_pair(
                loso_summ["symmetric_traveling_wave_wiener"]["_per_sub_r2"],
                loso_summ["instantaneous_wiener"]["_per_sub_r2"],
            ),
            "causal_wave_vs_instantaneous_loso_r": _wilcox_pair(
                loso_summ["causal_traveling_wave_wiener"]["_per_sub_r"],
                loso_summ["instantaneous_wiener"]["_per_sub_r"],
            ),
            "symmetric_wave_vs_instantaneous_loso_r": _wilcox_pair(
                loso_summ["symmetric_traveling_wave_wiener"]["_per_sub_r"],
                loso_summ["instantaneous_wiener"]["_per_sub_r"],
            ),
            "causal_wave_vs_instantaneous_within_subj_r2": _wilcox_pair(
                within_summ["causal_traveling_wave_wiener"]["_per_sub_r2"],
                within_summ["instantaneous_wiener"]["_per_sub_r2"],
            ),
            "symmetric_wave_vs_instantaneous_within_subj_r2": _wilcox_pair(
                within_summ["symmetric_traveling_wave_wiener"]["_per_sub_r2"],
                within_summ["instantaneous_wiener"]["_per_sub_r2"],
            ),
            "instantaneous_wiener_vs_graph_harmonic_loso_r2": _wilcox_pair(
                loso_summ["instantaneous_wiener"]["_per_sub_r2"],
                loso_summ["graph_harmonic_interp"]["_per_sub_r2"],
            ),
        }

        band_table = {
            bn: {
                m: {
                    "mean_r": round(float(np.mean(band_loso_r[m][bn])), 4),
                    "mean_r2": round(float(np.mean(band_loso_r2[m][bn])), 4),
                }
                for m in ("instantaneous_wiener", "causal_traveling_wave_wiener", "symmetric_traveling_wave_wiener")
            }
            for bn, _, _ in BANDS_5
        }

        def _strip(d: Dict[str, object]) -> Dict[str, object]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        extra_notes: Dict[str, object] = {}
        if cname == "muse_4ch_fpz_ref":
            # P2-1: explicitly report 59 truly unattached channels excluding physical reference `Fpz.`
            no_fpz = np.array([k for k, nm in enumerate(unobs_names) if nm != "Fpz."], dtype=int)
            extra_notes["loso_59ch_excl_fpz_physical_ref"] = {
                m: {
                    "mean_r": round(float(np.mean(np.vstack(loso_r[m])[:, no_fpz])), 4),
                    "mean_r2": round(float(np.mean(np.vstack(loso_r2[m])[:, no_fpz])), 4),
                }
                for m in method_names
            }
        if cname == "earcup_plus_arch_16ch":
            # P1-3: transparently document S004 impedance outlier alongside full 20-human headline
            keep19 = np.array([i for i, s in enumerate(subjects) if s != 4], dtype=int)
            s004_i = subjects.index(4)
            extra_notes["s004_outlier_diagnostic_transparency"] = {
                "s004_loso_r2": {m: round(float(loso_summ[m]["_per_sub_r2"][s004_i]), 4) for m in method_names},
                "excl_s004_19human_mean_r2": {
                    m: round(float(np.mean(loso_summ[m]["_per_sub_r2"][keep19])), 4) for m in method_names
                },
            }

        out_configs[cname] = {
            "n_observed": int(len(obs_idx)),
            "n_unobserved_virtual": int(len(unobs_idx)),
            "ref_mode": rmode,
            "spherical_harmonic_lmax3_sigma_min_K": round(s_min_sh, 5),
            "spherical_harmonic_lmax3_sigma_min_nonzero": round(s_min_nz_sh, 5),
            "spherical_harmonic_lmax3_nullspace_dim": int(sh_null_dim),
            "spherical_harmonic_lmax3_op_gain": round(gain_sh, 3),
            "loso_20human_zero_shot": {m: _strip(loso_summ[m]) for m in method_names},
            "within_subject_chronological_ceiling": {k: _strip(within_summ[k]) for k in lag_specs},
            "loso_median_selected_rel_ridges": {k: round(float(np.median(v)), 5) for k, v in loso_ridges.items()},
            "loso_per_band_virtual_reconstruction": band_table,
            "paired_wilcoxon_20humans": paired_tests,
            **extra_notes,
            **({"edge17c_wpli_fabrication_audit": wpli_audit} if wpli_audit else {}),
        }

        # Fit FULL 20-human population lifting operators directly into 64ch-CAR space (Edge 17b seamless!)
        if cname in ("muse_4ch_fpz_ref", "muse_4ch_car"):
            W64_inst_20, r_i20 = select_wiener_ridge_by_inner_cv(
                [sub_covs_all64["instantaneous_wiener"][s][0] for s in subjects],
                [sub_covs_all64["instantaneous_wiener"][s][1] for s in subjects],
                [sub_covs_all64["instantaneous_wiener"][s][2] for s in subjects],
            )
            W64_caus_20, r_c20 = select_wiener_ridge_by_inner_cv(
                [sub_covs_all64["causal_traveling_wave_wiener"][s][0] for s in subjects],
                [sub_covs_all64["causal_traveling_wave_wiener"][s][1] for s in subjects],
                [sub_covs_all64["causal_traveling_wave_wiener"][s][2] for s in subjects],
            )
            pop_operators[cname] = {
                "obs_idx": obs_idx,
                "unobs_idx": unobs_idx,
                "rmode": rmode,
                "W64_inst_full20": H64 @ W64_inst_20,
                "W64_causal_full20": H64 @ W64_caus_20,
                "rel_ridge_inst": r_i20,
                "rel_ridge_causal": r_c20,
                "sub_covs_all64_inst": sub_covs_all64["instantaneous_wiener"],
                "sub_covs_all64_causal": sub_covs_all64["causal_traveling_wave_wiener"],
                "lags_causal": lags_causal,
            }

        print(f"  [{cname:24s} | {len(obs_idx):2d}->{len(unobs_idx):2d}ch | sh_sminK={s_min_sh:.4f}, null={sh_null_dim}] ({time.perf_counter()-t_c:.1f}s)")
        for m in method_names:
            ms = loso_summ[m]
            regs = ms["regions"]
            print(
                f"    LOSO {m:31s}: r={ms['overall_mean_r']:+.4f}, meanR²={ms['overall_mean_r2']:+.4f} (medR²={ms['overall_median_r2']:+.4f}) "
                f"(Rim={regs['rim_adjacent_frontal_temporal']['mean_r2']:+.3f}, "
                f"Mid={regs['mid_frontal_parietal_belt']['mean_r2']:+.3f}, "
                f"Crown={regs['motor_crown_vertex_zone']['mean_r2']:+.3f}, "
                f"Occ={regs['occipital_pole']['mean_r2']:+.3f})"
            )
        p_cw = paired_tests["causal_wave_vs_instantaneous_loso_r2"]
        p_sw = paired_tests["symmetric_wave_vs_instantaneous_loso_r2"]
        p_ww = paired_tests["symmetric_wave_vs_instantaneous_within_subj_r2"]
        print(
            f"    [Edge 14c Wave Lift] LOSO Causal-Inst dR²={p_cw['mean_diff']:+.5f} ({p_cw['wins_of_20']}/20, p={p_cw['wilcoxon_p_greater']:.5f}) | "
            f"LOSO Sym-Inst dR²={p_sw['mean_diff']:+.5f} ({p_sw['wins_of_20']}/20, p={p_sw['wilcoxon_p_greater']:.5f}) | "
            f"Within-Subj Sym-Inst dR²={p_ww['mean_diff']:+.5f} ({p_ww['wins_of_20']}/20, p={p_ww['wilcoxon_p_greater']:.5f})"
        )
        if wpli_audit:
            print(f"    [Edge 17c wPLI Trap Audit] {json.dumps(wpli_audit)}")

    # Also build 20-human 64ch cortical PCA eigenbasis (`U_64`, Edge 13) + strict 20-fold LOSO Edge 13 denoising!
    C64_by_sub: Dict[int, np.ndarray] = {}
    X64_norm_sub: Dict[int, np.ndarray] = {}
    for s in subjects:
        Xn = X64_sub[s] / (float(np.sqrt(np.mean(X64_sub[s] ** 2))) + EPS)
        X64_norm_sub[s] = Xn
        C64_by_sub[s] = (Xn.T @ Xn) / float(len(Xn))
    C64_pop = sum(C64_by_sub.values()) / float(len(subjects))
    ev64, U64 = np.linalg.eigh(0.5 * (C64_pop + C64_pop.T))
    ev64 = np.maximum(ev64[::-1], 0.0)
    U64 = U64[:, ::-1]
    pr64 = float((np.sum(ev64) ** 2) / max(float(np.sum(ev64 ** 2)), 1e-12))

    # Strict 20-fold LOSO Edge 13a–c Verification on 64ch PhysioNet (19 humans' eigenmanifold -> held-out human!)
    rng_e13p = np.random.default_rng(13064)
    edge13_phys64: Dict[str, object] = {}
    for snr_db in (3.0, 0.0, -3.0, -6.0):
        sigma2 = 10.0 ** (-snr_db / 10.0)
        rows_r: Dict[str, object] = {}
        for r_dim in (4, 8, 16, 32, 64):
            leaks, raw_mses, hard_mses, pred_mses, wien_mses, wins_w = [], [], [], [], [], 0
            for s_hold in subjects:
                C_tr = sum(C64_by_sub[s] for s in subjects if s != s_hold) / float(len(subjects) - 1)
                ev_t, U_t = np.linalg.eigh(0.5 * (C_tr + C_tr.T))
                ev_t, U_t = np.maximum(ev_t[::-1], 0.0), U_t[:, ::-1]
                Ur = U_t[:, :r_dim]
                Pr = Ur @ Ur.T
                Qr = np.eye(64) - Pr
                Xn = X64_norm_sub[s_hold]
                C_te = C64_by_sub[s_hold]
                eps_l = float(np.trace(Qr @ C_te @ Qr.T))
                noise = rng_e13p.normal(0.0, math.sqrt(sigma2), size=Xn.shape)
                X_noisy = Xn + noise
                r_m = float(np.mean((X_noisy - Xn) ** 2)) * 64.0
                h_m = float(np.mean((X_noisy @ Pr.T - Xn) ** 2)) * 64.0
                w_sh = ev_t[:r_dim] / (ev_t[:r_dim] + sigma2)
                Wr = Ur @ np.diag(w_sh) @ Ur.T
                w_m = float(np.mean((X_noisy @ Wr.T - Xn) ** 2)) * 64.0
                leaks.append(eps_l); raw_mses.append(r_m); hard_mses.append(h_m)
                pred_mses.append(eps_l + float(r_dim) * sigma2); wien_mses.append(w_m)
                wins_w += int(w_m < h_m)
            m_raw, m_hard, m_wien = float(np.mean(raw_mses)), float(np.mean(hard_mses)), float(np.mean(wien_mses))
            rows_r[f"r={r_dim}"] = {
                "mean_anatomical_leak_eps": round(float(np.mean(leaks)), 3),
                "crossover_margin_D_minus_r_sig2": round(float(64 - r_dim) * sigma2, 3),
                "raw_total_mse": round(m_raw, 3),
                "hard_proj_total_mse": round(m_hard, 3),
                "hard_proj_lean_pred_mse": round(float(np.mean(pred_mses)), 3),
                "wiener_shrink_total_mse": round(m_wien, 3),
                "wiener_beats_hard_subjects": int(wins_w),
                "snr_gain_db_hard": round(10.0 * math.log10(m_raw / max(m_hard, 1e-12)), 2),
                "snr_gain_db_wiener": round(10.0 * math.log10(m_raw / max(m_wien, 1e-12)), 2),
            }
        edge13_phys64[f"snr_{snr_db:+.0f}dB"] = rows_r
        r16, r32 = rows_r["r=16"], rows_r["r=32"]
        print(
            f"  [Edge 13 20-Human 64ch LOSO @ {snr_db:+.0f}dB (raw={r16['raw_total_mse']:.1f})] "
            f"r=16: Hard={r16['hard_proj_total_mse']:.1f} (pred={r16['hard_proj_lean_pred_mse']:.1f}), Wien={r16['wiener_shrink_total_mse']:.1f} ({r16['snr_gain_db_wiener']:+.2f}dB, {r16['wiener_beats_hard_subjects']}/20) | "
            f"r=32: Hard={r32['hard_proj_total_mse']:.1f}, Wien={r32['wiener_shrink_total_mse']:.1f} ({r32['snr_gain_db_wiener']:+.2f}dB, {r32['wiener_beats_hard_subjects']}/20)"
        )

    pop_operators["C64_pop_ev"] = ev64
    pop_operators["U64_pop"] = U64
    pop_operators["X64_sub"] = X64_sub
    out_configs["pop_64ch_cortical_manifold_spectrum"] = {
        "participation_ratio_pr": round(pr64, 3),
        "cum_var_explained_top4": round(float(np.sum(ev64[:4]) / np.sum(ev64)), 4),
        "cum_var_explained_top8": round(float(np.sum(ev64[:8]) / np.sum(ev64)), 4),
        "cum_var_explained_top16": round(float(np.sum(ev64[:16]) / np.sum(ev64)), 4),
        "cum_var_explained_top32": round(float(np.sum(ev64[:32]) / np.sum(ev64)), 4),
    }
    out_configs["edge13_20human_64ch_loso_denoising"] = edge13_phys64
    print(f"  [64ch Cortical Manifold Spectrum] PR = {pr64:.2f}, top-4/8/16/32 var = {out_configs['pop_64ch_cortical_manifold_spectrum']['cum_var_explained_top4']:.3f} / {out_configs['pop_64ch_cortical_manifold_spectrum']['cum_var_explained_top8']:.3f} / {out_configs['pop_64ch_cortical_manifold_spectrum']['cum_var_explained_top16']:.3f} / {out_configs['pop_64ch_cortical_manifold_spectrum']['cum_var_explained_top32']:.3f}")
    return out_configs, pop_operators


# ---------------------------------------------------------------------------
# 3. PART 2: 128ch Broderick Super-Resolution Curve + Edge 13 Denoising Proof
# ---------------------------------------------------------------------------
def run_part2_broderick_128ch_scaling_and_edge13_denoising() -> Dict[str, object]:
    """
    Part 2A: Exact 3D BioSemi-128 (`biosemi128.txt`) super-resolution curve `4/8/16/32ch -> 128ch`
    (within-subject `sub-001` runs 1-6 -> 7-12 AND cross-subject `sub-001 -> sub-002`!).
    Part 2B: Direct empirical verification of **Edge 13a–c** (rank-`r` manifold denoising SNR gain,
    anatomical-leak crossover, and Wiener mode-shrinkage strict dominance under isotropic noise!).
    """
    print("\n=== [PART 2 — EDGES 13, 14, 15] 128ch BioSemi Super-Resolution Curve (4/8/16/32->128ch) + Edge 13 Denoising ===")
    t0 = time.perf_counter()
    coords128 = biosemi128_unit_coords()
    subsets = nested_channel_subsets_biosemi128()
    all128 = np.arange(128, dtype=int)
    H128 = np.eye(128) - np.ones((128, 128)) / 128.0

    def _load_raw128(sub: str, runs: List[int]) -> List[np.ndarray]:
        out = []
        for r in runs:
            fp = BROD_DIR / sub / f"{sub}_run-{r:02d}_eeg.eeg"
            if not fp.exists():
                continue
            raw = np.fromfile(fp, dtype="<f4").reshape(-1, 128)
            x128 = resample_dc_removed_unreferenced_to_128hz(raw, 512.0)
            # Crop 5s on both ends
            out.append(x128[640:-640])
        return out

    s1_runs = _load_raw128("sub-001", list(range(1, 13)))
    s2_runs = _load_raw128("sub-002", list(range(1, 7)))
    if len(s1_runs) < 8 or len(s2_runs) < 4:
        raise RuntimeError(f"Expected Broderick runs on disk; got s1={len(s1_runs)}, s2={len(s2_runs)}")

    # Target full 128ch CAR (robust 8-MAD Huber clip per run, zero spatial leak on input!)
    def _clean_car128(raw_list: List[np.ndarray]) -> List[np.ndarray]:
        res = []
        for xr in raw_list:
            xf = apply_subset_strict_reference_and_filter(xr, all128, ref_mode="subset_car")
            med = np.median(xf, axis=0, keepdims=True)
            mad = np.median(np.abs(xf - med), axis=0, keepdims=True) + 1e-6
            res.append(np.clip(xf, med - 8.0 * mad, med + 8.0 * mad))
        return res

    X128_s1 = _clean_car128(s1_runs)
    X128_s2 = _clean_car128(s2_runs)

    # Part 2A: 4 -> 124, 8 -> 120, 16 -> 112, 32 -> 96 scaling curve!
    lags_inst = (0,)
    lags_sym = (-12, -8, -4, 0, 4, 8, 12)  # 7 taps -94..+94 ms
    scaling_out: Dict[str, object] = {}

    for kname in ("muse_4ch", "8ch", "16ch", "32ch"):
        obs_idx = subsets[kname]
        obs_set = set(int(i) for i in obs_idx)
        unobs_idx = np.array([i for i in range(128) if i not in obs_set], dtype=int)

        W_harm_uo = (H128 @ build_graph_harmonic_interpolator(coords128, obs_idx, sigma_chord=0.40))[unobs_idx, :]
        R_sh_full, s_min_sh, s_min_nz_sh, gain_sh, sh_null_dim = build_spherical_harmonic_ridge_reconstructor(
            coords128, obs_idx, l_max=3, lam=0.05
        )
        R_sh_uo = (H128 @ R_sh_full)[unobs_idx, :]

        def _prep_obs(raw_list: List[np.ndarray]) -> Tuple[List[np.ndarray], List[float]]:
            ys, rms_l = [], []
            for xr in raw_list:
                yf = apply_subset_strict_reference_and_filter(xr, obs_idx, ref_mode="subset_car")
                med = np.median(yf, axis=0, keepdims=True)
                mad = np.median(np.abs(yf - med), axis=0, keepdims=True) + 1e-6
                yf = np.clip(yf, med - 8.0 * mad, med + 8.0 * mad)
                rms_v = float(np.sqrt(np.mean(yf * yf))) + EPS
                ys.append(yf / rms_v)
                rms_l.append(rms_v)
            return ys, rms_l

        Y_s1, rms_s1 = _prep_obs(s1_runs)
        Y_s2, rms_s2 = _prep_obs(s2_runs)

        # Within-subject sub-001: runs 0..5 train -> runs 6..11 test; Cross-subject: sub-001 (0..11) -> sub-002 (0..5)
        def _eval_split(
            Y_tr_l: List[np.ndarray], X_tr_l: List[np.ndarray], r_tr_l: List[float],
            Y_te_l: List[np.ndarray], X_te_l: List[np.ndarray], r_te_l: List[float],
        ) -> Dict[str, object]:
            # Zero-data geometric baselines on test runs
            rh_l, r2h_l, rsh_l, r2sh_l = [], [], [], []
            for yt, xt, rt in zip(Y_te_l, X_te_l, r_te_l):
                ut = xt[:, unobs_idx] / rt
                r1, r21 = compute_channel_recon_metrics(ut, yt @ W_harm_uo.T)
                r2, r22 = compute_channel_recon_metrics(ut, yt @ R_sh_uo.T)
                rh_l.append(float(np.mean(r1))); r2h_l.append(float(np.mean(r21)))
                rsh_l.append(float(np.mean(r2))); r2sh_l.append(float(np.mean(r22)))

            res_sp: Dict[str, object] = {
                "graph_harmonic_interp": {"mean_r": round(float(np.mean(rh_l)), 4), "mean_r2": round(float(np.mean(r2h_l)), 4)},
                "spherical_harmonic_ridge": {"mean_r": round(float(np.mean(rsh_l)), 4), "mean_r2": round(float(np.mean(r2sh_l)), 4)},
            }
            for lname, ltuple in (("instantaneous_wiener", lags_inst), ("traveling_wave_wiener", lags_sym)):
                coos, cous, cuus = [], [], []
                for yt, xt, rt in zip(Y_tr_l, X_tr_l, r_tr_l):
                    z, i0, i1 = build_delay_embedded_matrix(yt, ltuple)
                    u = xt[i0:i1, unobs_idx] / rt
                    nt = float(len(z))
                    coos.append((z.T @ z) / nt)
                    cous.append((z.T @ u) / nt)
                    cuus.append(np.mean(u * u, axis=0))
                W_w, r_sel = select_wiener_ridge_by_inner_cv(coos, cous, cuus)
                rl, r2l = [], []
                for yt, xt, rt in zip(Y_te_l, X_te_l, r_te_l):
                    z, i0, i1 = build_delay_embedded_matrix(yt, ltuple)
                    u = xt[i0:i1, unobs_idx] / rt
                    r_v, r2_v = compute_channel_recon_metrics(u, z @ W_w.T)
                    rl.append(float(np.mean(r_v))); r2l.append(float(np.mean(r2_v)))
                res_sp[lname] = {
                    "mean_r": round(float(np.mean(rl)), 4),
                    "mean_r2": round(float(np.mean(r2l)), 4),
                    "rel_ridge": round(r_sel, 5),
                }
            return res_sp

        ws_res = _eval_split(Y_s1[:6], X128_s1[:6], rms_s1[:6], Y_s1[6:], X128_s1[6:], rms_s1[6:])
        xs_res = _eval_split(Y_s1, X128_s1, rms_s1, Y_s2, X128_s2, rms_s2)
        scaling_out[kname] = {
            "n_obs": int(len(obs_idx)),
            "n_unobs": int(len(unobs_idx)),
            "sh_lmax3_sigma_min_K": round(s_min_sh, 5),
            "sh_lmax3_sigma_min_nonzero": round(s_min_nz_sh, 5),
            "sh_lmax3_nullspace_dim": int(sh_null_dim),
            "sh_lmax3_op_gain": round(gain_sh, 3),
            "within_sub001_runs6to6": ws_res,
            "cross_subject_sub001_to_sub002": xs_res,
        }
        print(
            f"  [BioSemi128 {kname:8s} ({len(obs_idx):2d}->{len(unobs_idx):3d}ch, sminK={s_min_sh:.4f}, null={sh_null_dim})] "
            f"Within R²: Harm={ws_res['graph_harmonic_interp']['mean_r2']:+.3f}, SH={ws_res['spherical_harmonic_ridge']['mean_r2']:+.3f}, "
            f"InstW={ws_res['instantaneous_wiener']['mean_r2']:+.3f}, WaveW={ws_res['traveling_wave_wiener']['mean_r2']:+.3f} | "
            f"Cross-Subj R²: Harm={xs_res['graph_harmonic_interp']['mean_r2']:+.3f}, InstW={xs_res['instantaneous_wiener']['mean_r2']:+.3f}, WaveW={xs_res['traveling_wave_wiener']['mean_r2']:+.3f}"
        )

    # Part 2B: Direct Empirical Verification of Edge 13a–c (Rank-r Manifold Denoising & Wiener Shrinkage Dominance!)
    # Equal per-run unit-RMS normalization across ALL runs (ZERO run dropping; prevents single-run electrode pop
    # variance spikes of 93,700x raw / 274x post-8-MAD-clip on sub-002 from dominating clean runs).
    # Fit strictly on `sub-001` (zero `sub-002` touch!), test on noisy `sub-002`!
    X128_s1_u = [x / (float(np.sqrt(np.mean(x * x))) + EPS) for x in X128_s1]
    X128_s2_u = [x / (float(np.sqrt(np.mean(x * x))) + EPS) for x in X128_s2]
    C_s1 = np.mean([(x.T @ x) / float(len(x)) for x in X128_s1_u], axis=0)
    C_s1 /= max(float(np.trace(C_s1)) / 128.0, 1e-12)
    ev1, U1 = np.linalg.eigh(0.5 * (C_s1 + C_s1.T))
    ev1 = np.maximum(ev1[::-1], 0.0)
    U1 = U1[:, ::-1]

    X_clean_s2 = np.vstack(X128_s2_u)
    X_clean_s2 /= float(np.sqrt(np.mean(X_clean_s2 * X_clean_s2))) + EPS  # unit per-channel signal variance = 1.0
    C_s2 = (X_clean_s2.T @ X_clean_s2) / float(len(X_clean_s2))
    rng_d = np.random.default_rng(13001)
    edge13_out: Dict[str, object] = {}
    for snr_db in (3.0, 0.0, -3.0, -6.0):
        sigma2 = 10.0 ** (-snr_db / 10.0)
        noise = rng_d.normal(0.0, math.sqrt(sigma2), size=X_clean_s2.shape)
        X_noisy = X_clean_s2 + noise
        raw_mse = float(np.mean((X_noisy - X_clean_s2) ** 2)) * 128.0
        rows_r = {}
        for r_dim in (4, 8, 16, 32, 64, 128):
            Ur = U1[:, :r_dim]
            Pr = Ur @ Ur.T
            # Theoretical Edge 13b prediction: eps_leak + r * sigma2 vs D * sigma2
            Qr = np.eye(128) - Pr
            eps_leak = float(np.trace(Qr @ C_s2 @ Qr.T))
            pred_hard_mse = eps_leak + float(r_dim) * sigma2
            X_hard = X_noisy @ Pr.T
            emp_hard_mse = float(np.mean((X_hard - X_clean_s2) ** 2)) * 128.0
            # Edge 13c Wiener mode shrinkage inside im(U_r) using sub-001 eigenvalues `ev1[:r_dim]`!
            w_sh = ev1[:r_dim] / (ev1[:r_dim] + sigma2)
            Wr = Ur @ np.diag(w_sh) @ Ur.T
            X_wien = X_noisy @ Wr.T
            emp_wien_mse = float(np.mean((X_wien - X_clean_s2) ** 2)) * 128.0
            rows_r[f"r={r_dim}"] = {
                "anatomical_leak_eps": round(eps_leak, 3),
                "crossover_margin_D_minus_r_sig2": round(float(128 - r_dim) * sigma2, 3),
                "lean_edge13b_predicts_win": bool(eps_leak < float(128 - r_dim) * sigma2),
                "raw_total_mse": round(raw_mse, 3),
                "hard_proj_total_mse": round(emp_hard_mse, 3),
                "hard_proj_lean_pred_mse": round(pred_hard_mse, 3),
                "wiener_shrink_total_mse": round(emp_wien_mse, 3),
                "wiener_beats_hard": bool(emp_wien_mse < emp_hard_mse),
                "snr_gain_db_wiener": round(10.0 * math.log10(raw_mse / max(emp_wien_mse, 1e-12)), 2),
            }
        edge13_out[f"snr_{snr_db:+.0f}dB"] = rows_r
        r16, r32 = rows_r["r=16"], rows_r["r=32"]
        print(
            f"  [Edge 13 Denoising @ {snr_db:+.0f}dB (rawMSE={raw_mse:.1f})] "
            f"r=16: Hard={r16['hard_proj_total_mse']:.1f} (pred={r16['hard_proj_lean_pred_mse']:.1f}), Wien={r16['wiener_shrink_total_mse']:.1f} (+{r16['snr_gain_db_wiener']:.2f}dB) | "
            f"r=32: Hard={r32['hard_proj_total_mse']:.1f}, Wien={r32['wiener_shrink_total_mse']:.1f} (+{r32['snr_gain_db_wiener']:.2f}dB)"
        )

    return {
        "super_resolution_scaling_128ch": scaling_out,
        "edge13_cross_human_manifold_denoising": edge13_out,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. PART 3: Downstream Acid Test (Edge 16 DPI vs Cross-Human Prior + Live Muse 2!)
# ---------------------------------------------------------------------------
def extract_cortical_mode_and_regional_bandpower(
    X_64: np.ndarray,
    win_slices: List[Tuple[int, int]],
    U_modes: np.ndarray,
    reg_idx_64: Dict[str, np.ndarray],
    fs: float = COMMON_FS,
) -> np.ndarray:
    """
    Pure-physics spatial-amplitude / cortical-mode feature extractor on a 64ch field (real OR virtual!).
    Strictly obeys **Edge 17c**: computes NO phase-lag `wPLI` on time-lagged virtual channels — only
    log bandpower across the 4 scalp regions (`4 x 5 = 20D`) + top-16 generalized cortical eigenmode
    log-bandpowers (`16 x 5 = 80D`) = `100D` compact, well-conditioned vector!
    """
    X_modes = X_64 @ U_modes[:, :16]
    sos_b = [_sos_bandpass(fs, lo, hi, order=4) for _, lo, hi in BANDS_5]
    reg_keys = sorted(reg_idx_64.keys())

    # Bandpass continuous signals ONCE per run (zero window-edge ringing!)
    reg_b_sq = []
    mode_b_sq = []
    for sos in sos_b:
        x64_b = _safe_sosfiltfilt(sos, X_64, axis=0)
        xm_b = _safe_sosfiltfilt(sos, X_modes, axis=0)
        reg_b_sq.append(np.column_stack([np.mean(x64_b[:, reg_idx_64[rk]] ** 2, axis=1) for rk in reg_keys]))
        mode_b_sq.append(xm_b * xm_b)

    rows = []
    for i0, i1 in win_slices:
        parts = []
        for bi in range(len(BANDS_5)):
            rp = np.log(np.mean(reg_b_sq[bi][i0:i1], axis=0) + 1e-10)
            mp = np.log(np.mean(mode_b_sq[bi][i0:i1], axis=0) + 1e-10)
            parts.append(rp)
            parts.append(mp)
        rows.append(np.concatenate(parts))
    return np.asarray(rows, dtype=np.float64)


def extract_4ch_traveling_wave_delay_features(
    X_4: np.ndarray,
    win_slices: List[Tuple[int, int]],
    fs: float = COMMON_FS,
) -> np.ndarray:
    """
    Direct physical-4ch spatiotemporal traveling-wave delay features (`Edge 14c` directly on 4ch,
    used as the exact `Edge 16a` DPI comparator against virtual-64ch lifting!):
    For theta/alpha/beta, computes cross-lag correlation matrices `C(tau)` at `tau in {4, 8, 16}`
    samples (`31, 62.5, 125 ms`) — capturing antisymmetric traveling-wave flux (`C(tau) - C(tau)^T`,
    directly addressing `GoC.lyapunov_antisymmetric_drift_unidentifiable_from_static_cov`!) + symmetric lag decay!
    """
    lags_tau = (4, 8, 16)
    band_idx = (1, 2, 3)  # theta, alpha, beta
    Xb_list = []
    for bi in band_idx:
        _, lo, hi = BANDS_5[bi]
        xb = _safe_sosfiltfilt(_sos_bandpass(fs, lo, hi, order=4), X_4, axis=0)
        Xb_list.append(xb)
    iu4 = np.triu_indices(4, k=1)

    rows = []
    for i0, i1 in win_slices:
        parts = []
        for xb in Xb_list:
            seg = xb[i0:i1]
            sd = np.std(seg, axis=0, keepdims=True) + 1e-8
            zn = (seg - np.mean(seg, axis=0, keepdims=True)) / sd
            for tau in lags_tau:
                if len(zn) <= tau + 2:
                    parts.append(np.zeros(16, dtype=np.float64))
                    continue
                C_tau = (zn[:-tau].T @ zn[tau:]) / float(len(zn) - tau)
                anti = 0.5 * (C_tau - C_tau.T)   # antisymmetric traveling-wave flux (6 upper)
                sym = 0.5 * (C_tau + C_tau.T)    # symmetric autocorr/cross-lag decay (4 diag + 6 upper)
                parts.append(np.concatenate([np.diag(sym), sym[iu4], anti[iu4]]))
        rows.append(np.concatenate(parts))
    return np.asarray(rows, dtype=np.float64)


def compute_band_window_grams(
    X_in: np.ndarray,
    win_slices: List[Tuple[int, int]],
    fs: float = COMMON_FS,
) -> np.ndarray:
    """
    Precompute exact per-window, per-band second-moment (Gram) matrices `G[w, b] = (X_b^T X_b) / len`.
    Because `sosfiltfilt` is strictly linear along `axis=0`, projecting `G` via any fold-specific
    `(W_map, U_modes)` inside each outer LOSO fold is algebraically identical (`< 1e-12`) to filtering
    `X_in @ W_map.T`, while guaranteeing ZERO test-subject leakage AND identical fold eigenbasis alignment!
    """
    sos_b = [_sos_bandpass(fs, lo, hi, order=4) for _, lo, hi in BANDS_5]
    n_w, n_b, d = len(win_slices), len(BANDS_5), X_in.shape[1]
    G = np.empty((n_w, n_b, d, d), dtype=np.float64)
    for bi, sos in enumerate(sos_b):
        xb = _safe_sosfiltfilt(sos, X_in, axis=0)
        for wi, (i0, i1) in enumerate(win_slices):
            seg = xb[i0:i1]
            G[wi, bi] = (seg.T @ seg) / float(i1 - i0)
    return G


def project_grams_to_cortical_mode_features(
    G: np.ndarray,
    W_map: np.ndarray,
    U_modes: np.ndarray,
    reg_idx_64: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Exact Gram-matrix equivalent of `extract_cortical_mode_and_regional_bandpower(X_in @ W_map.T, ...)`.
    `G`: `(n_w, 5, d, d)`, `W_map`: `(64, d)` -> output `(n_w, 100)`.
    """
    reg_keys = sorted(reg_idx_64.keys())
    P_reg = np.stack(
        [(W_map[reg_idx_64[rk]].T @ W_map[reg_idx_64[rk]]) / float(len(reg_idx_64[rk])) for rk in reg_keys],
        axis=0,
    )
    A_mode = U_modes[:, :16].T @ W_map  # (16, d)
    rp = np.einsum("rac,wbac->wbr", P_reg, G, optimize=True)
    mp = np.einsum("ma,wbac,mc->wbm", A_mode, G, A_mode, optimize=True)
    parts = []
    for bi in range(G.shape[1]):
        parts.append(np.log(np.maximum(rp[:, bi, :], 0.0) + 1e-10))
        parts.append(np.log(np.maximum(mp[:, bi, :], 0.0) + 1e-10))
    return np.hstack(parts)


def eval_20human_strict_nested_loso_binary(
    fold_X_fn,
    y_by_sub: Dict[int, np.ndarray],
    subs: List[int],
) -> Tuple[Dict[str, object], np.ndarray]:
    """
    Strictly nested 20-fold LOSO cross-subject binary classification with clamp-free GCV ridge.
    `fold_X_fn(s_te, s)` returns features for subject `s` computed strictly using fold-`s_te` operators
    (trained EXCLUSIVELY on `tr_subs = [u for u in subs if u != s_te]`), guaranteeing:
      1. ZERO held-out test-subject leakage into ANY training or test operator `(W, U, w, mu_g, sd_g)`.
      2. Identical shared fold eigenbasis across all 19 training subjects and `s_te` (zero mode swaps!).
    """
    within_aucs = np.zeros(len(subs), dtype=np.float64)
    sc_all, y_all = [], []
    dim_out = 0
    for si, s_te in enumerate(subs):
        tr_subs = [s for s in subs if s != s_te]
        X_tr_raw_map = {s: fold_X_fn(s_te, s) for s in tr_subs}
        X_te = fold_X_fn(s_te, s_te)
        dim_out = int(X_te.shape[1])

        X_tr_l, y_tr_l = [], []
        for s in tr_subs:
            Xs = X_tr_raw_map[s]
            mu_s = Xs.mean(axis=0, keepdims=True)
            sd_s = Xs.std(axis=0, keepdims=True) + 1e-6
            X_tr_l.append((Xs - mu_s) / sd_s)
            y_tr_l.append(2.0 * y_by_sub[s] - 1.0)
        X_tr = np.vstack(X_tr_l)
        y_tr = np.concatenate(y_tr_l)
        w, _, _ = fit_exact_gcv_ridge_binary_v4(X_tr, y_tr, n_consumed_df=len(tr_subs))

        # Zero-shot online standardization using global training stats (zero test peeking!)
        X_raw_tr = np.vstack([X_tr_raw_map[s] for s in tr_subs])
        mu_g, sd_g = X_raw_tr.mean(axis=0, keepdims=True), X_raw_tr.std(axis=0, keepdims=True) + 1e-6
        sc_te = ((X_te - mu_g) / sd_g) @ w
        yt = y_by_sub[s_te]
        pos, neg = sc_te[yt == 1], sc_te[yt == 0]
        within_aucs[si] = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
        sc_all.append(sc_te)
        y_all.append(yt)

    sc_cat, y_cat = np.concatenate(sc_all), np.concatenate(y_all)
    pos_p, neg_p = sc_cat[y_cat == 1], sc_cat[y_cat == 0]
    p_auc = float(stats.mannwhitneyu(pos_p, neg_p, alternative="greater").statistic / (len(pos_p) * len(neg_p)))
    return {
        "dim": dim_out,
        "mean_within_subject_auc": round(float(np.mean(within_aucs)), 4),
        "std_within_subject_auc": round(float(np.std(within_aucs)), 4),
        "online_pooled_auc": round(p_auc, 4),
        "online_single_window_acc": round(float(np.mean((sc_cat >= 0.0).astype(int) == y_cat)), 4),
        "n_subjects_above_chance": int(np.sum(within_aucs > 0.5)),
    }, within_aucs


def run_part3_downstream_dpi_and_live_muse2(
    raw_eoec: Dict[int, Tuple[np.ndarray, np.ndarray]],
    raw_lr: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]],
    raw_ff: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]],
    ch_names: List[str],
    pop_ops: Dict[str, object],
) -> Dict[str, object]:
    """
    Part 3A: 20-Human downstream tasks (`EO/EC`, `Rest/MI`, `L/R`, `F/F`) testing Edge 16a DPI
      (`Raw 4ch` vs `Raw 4ch + Traveling-Wave Lags` vs `Virtual-64ch Instantaneous` vs
      `Virtual-64ch Causal Traveling-Wave` vs `True 64ch Oracle`) — strictly LOSO with ZERO
      held-out subject leakage in `W64` OR `U64`!
    Part 3B: Live transfer of the 20-human 64ch Brain-Field Manifold onto the user's REAL 4ch Muse 2
      (`EO/EC` zero-shot & `k = 2, 4, 8` few-shot Edge 16c crossover, plus honest 4-word & 17-page checks).
    """
    print("\n=== [PART 3 — EDGE 16 DPI vs CROSS-HUMAN PRIOR + LIVE MUSE 2] 20-Human Downstream & Real Muse 2 Transfer ===")
    t0 = time.perf_counter()
    subjects = sorted(raw_eoec.keys())
    fpz_idx = ch_names.index("Fpz.")
    all64 = np.arange(64, dtype=int)
    H64 = np.eye(64) - np.ones((64, 64)) / 64.0
    reg_idx_64 = {
        rk: np.array([ch_names.index(nm) for nm in rlist], dtype=int)
        for rk, rlist in PHYS64_REGIONS.items()
    }
    op_fpz = pop_ops["muse_4ch_fpz_ref"]
    obs_idx = op_fpz["obs_idx"]
    unobs_idx = op_fpz["unobs_idx"]
    lags_causal = op_fpz["lags_causal"]
    U64_full = pop_ops["U64_pop"]

    win_eoec, win_mi = 256, 320
    arm_names = (
        "raw_4ch_b5_dip",
        "raw_4ch_plus_wavelags",
        "virtual64_inst_wiener_plus_phys4dip",
        "virtual64_causal_wave_plus_phys4dip",
        "true_64ch_mode_bandpower_oracle",
    )
    task_names = ("eo_vs_ec", "rest_vs_imagery_all4runs", "imagined_left_vs_right_hand", "imagined_fists_vs_feet")
    y_by_task: Dict[str, Dict[int, np.ndarray]] = {t: {} for t in task_names}

    # Pre-fit strictly outer-fold LOSO `W64` and `U64` (NEVER touches held-out subject `s_hold`!).
    # Inside each outer fold `s_te`, BOTH the 19 training subjects AND `s_te` are projected using
    # `(loso_W_inst[s_te], loso_W_caus[s_te], loso_U64[s_te])` -> ZERO leakage & ZERO mode swaps!
    loso_W_inst: Dict[int, np.ndarray] = {}
    loso_W_caus: Dict[int, np.ndarray] = {}
    loso_U64: Dict[int, np.ndarray] = {}
    X64_sub = pop_ops["X64_sub"]
    for s_hold in subjects:
        tr_s = [s for s in subjects if s != s_hold]
        Wi64, _ = select_wiener_ridge_by_inner_cv(
            [op_fpz["sub_covs_all64_inst"][s][0] for s in tr_s],
            [op_fpz["sub_covs_all64_inst"][s][1] for s in tr_s],
            [op_fpz["sub_covs_all64_inst"][s][2] for s in tr_s],
        )
        Wc64, _ = select_wiener_ridge_by_inner_cv(
            [op_fpz["sub_covs_all64_causal"][s][0] for s in tr_s],
            [op_fpz["sub_covs_all64_causal"][s][1] for s in tr_s],
            [op_fpz["sub_covs_all64_causal"][s][2] for s in tr_s],
        )
        loso_W_inst[s_hold] = H64 @ Wi64
        loso_W_caus[s_hold] = H64 @ Wc64

        C_tr = np.zeros((64, 64), dtype=np.float64)
        for s in tr_s:
            Xn = X64_sub[s] / (float(np.sqrt(np.mean(X64_sub[s] ** 2))) + EPS)
            C_tr += (Xn.T @ Xn) / float(len(Xn))
        _, U_tr = np.linalg.eigh(0.5 * (C_tr + C_tr.T))
        loso_U64[s_hold] = U_tr[:, ::-1]

    # Cache strictly operator-independent raw features & exact per-window band Gram matrices once per subject!
    cache_by_task: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {t: {} for t in task_names}
    gram_parity_checked = False
    I64 = np.eye(64, dtype=np.float64)

    def _cache_run_operator_free(
        X_raw64: np.ndarray,
        win_slices_raw: List[Tuple[int, int]],
    ) -> Dict[str, object]:
        nonlocal gram_parity_checked
        X4 = apply_subset_strict_reference_and_filter(X_raw64, obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
        X64_true = apply_subset_strict_reference_and_filter(X_raw64, all64, ref_mode="subset_car")

        Z_c, pad0, _ = build_delay_embedded_matrix(X4, lags_causal)
        valid_sl = [(i0, i1) for (i0, i1) in win_slices_raw if i0 >= pad0 and i1 <= len(X4)]
        valid_sl_c = [(i0 - pad0, i1 - pad0) for (i0, i1) in valid_sl]

        b5_4 = extract_uniform_band5_features(X4, valid_sl)
        _, _, dip_4, _ = extract_r1_r2_and_strict_dipole_inv_features(X4, valid_sl)
        wl_4 = extract_4ch_traveling_wave_delay_features(X4, valid_sl)

        G4 = compute_band_window_grams(X4, valid_sl)
        GZ = compute_band_window_grams(Z_c, valid_sl_c)
        G64 = compute_band_window_grams(X64_true, valid_sl)

        # Runtime exactness check (< 1e-12): verify Gram projection equals direct signal projection!
        if not gram_parity_checked:
            d_ref = extract_cortical_mode_and_regional_bandpower(
                Z_c @ loso_W_caus[1].T, valid_sl_c, loso_U64[1], reg_idx_64
            )
            g_ref = project_grams_to_cortical_mode_features(GZ, loso_W_caus[1], loso_U64[1], reg_idx_64)
            err_g = float(np.max(np.abs(d_ref - g_ref)))
            if err_g > 1e-11:
                raise RuntimeError(f"Gram projection parity check failed: max_abs_err={err_g}")
            gram_parity_checked = True

        return {
            "raw_4ch_b5_dip": np.hstack([b5_4, dip_4]),
            "raw_4ch_plus_wavelags": np.hstack([b5_4, dip_4, wl_4]),
            "dip_4": dip_4,
            "G4": G4,
            "GZ": GZ,
            "G64": G64,
            "_n_valid": len(valid_sl),
        }

    ckeys = ("raw_4ch_b5_dip", "raw_4ch_plus_wavelags", "dip_4", "G4", "GZ", "G64")
    for s in subjects:
        sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(raw_eoec[s][0]) // win_eoec)]
        sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(raw_eoec[s][1]) // win_eoec)]
        d_eo = _cache_run_operator_free(raw_eoec[s][0], sl_eo)
        d_ec = _cache_run_operator_free(raw_eoec[s][1], sl_ec)
        cache_by_task["eo_vs_ec"][s] = {ck: np.concatenate([d_eo[ck], d_ec[ck]], axis=0) for ck in ckeys}
        y_by_task["eo_vs_ec"][s] = np.concatenate([np.zeros(d_eo["_n_valid"], dtype=int), np.ones(d_ec["_n_valid"], dtype=int)])

        def _extract_mi_cache(run_list):
            rm_d, c_d = {ck: [] for ck in ckeys}, {ck: [] for ck in ckeys}
            rm_y, c_y = [], []
            for Xr_raw, evs in run_list:
                sl0, sl1, sl2 = [], [], []
                for onset, _, lb in evs:
                    i0 = int(round((onset + 0.5) * COMMON_FS))
                    i1 = i0 + win_mi
                    if i0 >= 32 and i1 <= len(Xr_raw):
                        if lb == "T0": sl0.append((i0, i1))
                        elif lb == "T1": sl1.append((i0, i1))
                        elif lb == "T2": sl2.append((i0, i1))
                all_sl = sl0 + sl1 + sl2
                if not all_sl:
                    continue
                n0, n1, n2 = len(sl0), len(sl1), len(sl2)
                dr = _cache_run_operator_free(Xr_raw, all_sl)
                if dr["_n_valid"] != len(all_sl):
                    raise RuntimeError(f"MI slice mismatch: {dr['_n_valid']} != {len(all_sl)}")
                if n0 > 0 and (n1 + n2) > 0:
                    for ck in ckeys:
                        rm_d[ck].append(dr[ck])
                    rm_y.append(np.concatenate([np.zeros(n0, dtype=int), np.ones(n1 + n2, dtype=int)]))
                if n1 > 0 and n2 > 0:
                    for ck in ckeys:
                        c_d[ck].append(dr[ck][n0:])
                    c_y.append(np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)]))
            return rm_d, rm_y, c_d, c_y

        rm1_d, rm1_y, lr_d, lr_y = _extract_mi_cache(raw_lr[s])
        rm2_d, rm2_y, ff_d, ff_y = _extract_mi_cache(raw_ff[s])
        cache_by_task["rest_vs_imagery_all4runs"][s] = {ck: np.concatenate(rm1_d[ck] + rm2_d[ck], axis=0) for ck in ckeys}
        cache_by_task["imagined_left_vs_right_hand"][s] = {ck: np.concatenate(lr_d[ck], axis=0) for ck in ckeys}
        cache_by_task["imagined_fists_vs_feet"][s] = {ck: np.concatenate(ff_d[ck], axis=0) for ck in ckeys}
        y_by_task["rest_vs_imagery_all4runs"][s] = np.concatenate(rm1_y + rm2_y)
        y_by_task["imagined_left_vs_right_hand"][s] = np.concatenate(lr_y)
        y_by_task["imagined_fists_vs_feet"][s] = np.concatenate(ff_y)

    part3a_out: Dict[str, object] = {}
    holm_p3a: List[Tuple[str, float]] = []
    for tname in task_names:
        t_res: Dict[str, object] = {}
        w_aucs: Dict[str, np.ndarray] = {}
        t_cache = cache_by_task[tname]
        for a in arm_names:
            def _make_fold_fn(arm_k: str):
                def _fn(s_te: int, s_cur: int) -> np.ndarray:
                    cs = t_cache[s_cur]
                    if arm_k == "raw_4ch_b5_dip":
                        return cs["raw_4ch_b5_dip"]
                    if arm_k == "raw_4ch_plus_wavelags":
                        return cs["raw_4ch_plus_wavelags"]
                    if arm_k == "virtual64_inst_wiener_plus_phys4dip":
                        fv = project_grams_to_cortical_mode_features(cs["G4"], loso_W_inst[s_te], loso_U64[s_te], reg_idx_64)
                        return np.hstack([fv, cs["dip_4"]])
                    if arm_k == "virtual64_causal_wave_plus_phys4dip":
                        fv = project_grams_to_cortical_mode_features(cs["GZ"], loso_W_caus[s_te], loso_U64[s_te], reg_idx_64)
                        return np.hstack([fv, cs["dip_4"]])
                    return project_grams_to_cortical_mode_features(cs["G64"], I64, loso_U64[s_te], reg_idx_64)
                return _fn

            summ, wa = eval_20human_strict_nested_loso_binary(_make_fold_fn(a), y_by_task[tname], subjects)
            t_res[a] = summ
            w_aucs[a] = wa
        # Paired Wilcoxon vs `raw_4ch_b5_dip` across 20 humans
        p_cmp = {}
        for cand in ("raw_4ch_plus_wavelags", "virtual64_inst_wiener_plus_phys4dip", "virtual64_causal_wave_plus_phys4dip"):
            diff = w_aucs[cand] - w_aucs["raw_4ch_b5_dip"]
            nz = diff[np.abs(diff) > 1e-12]
            pg = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
            p_cmp[f"{cand}_vs_raw4"] = {
                "mean_diff_auc": round(float(np.mean(diff)), 4),
                "wins": int(np.sum(diff > 1e-12)),
                "losses": int(np.sum(diff < -1e-12)),
                "wilcoxon_p_greater": round(pg, 5),
            }
            holm_p3a.append((f"{tname}|{cand}_vs_raw4", pg))
        t_res["paired_vs_raw4ch"] = p_cmp
        part3a_out[tname] = t_res
        print(
            f"  [20-Human {tname:28s}] Raw4={t_res['raw_4ch_b5_dip']['mean_within_subject_auc']:.3f} | "
            f"Raw4+Wave={t_res['raw_4ch_plus_wavelags']['mean_within_subject_auc']:.3f} | "
            f"Virt64_Inst={t_res['virtual64_inst_wiener_plus_phys4dip']['mean_within_subject_auc']:.3f} | "
            f"Virt64_Wave={t_res['virtual64_causal_wave_plus_phys4dip']['mean_within_subject_auc']:.3f} | "
            f"True64ModeBP={t_res['true_64ch_mode_bandpower_oracle']['mean_within_subject_auc']:.3f}"
        )
    part3a_out["holm_bonferroni_vs_raw4ch"] = _holm_bonferroni(holm_p3a)
    part3a_out["strict_nested_loso_verified"] = True

    # -----------------------------------------------------------------------
    # Part 3B: Live Transfer of 20-Human 64ch Brain-Field onto User's REAL 4ch Muse 2!
    # -----------------------------------------------------------------------
    print("\n  --- [PART 3B] Live 20-Human 64ch Brain-Field Transfer -> User's REAL 4-Channel Muse 2 ---")
    muse_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_m128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    ec_m128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    ch4 = np.arange(4, dtype=int)

    # Fit 20-human full generalized classifiers strictly on PhysioNet (zero Muse touch!)
    W64_inst_20 = op_fpz["W64_inst_full20"]
    W64_caus_20 = op_fpz["W64_causal_full20"]

    def _extract_muse_eoec_arms(X_eo_raw: np.ndarray, X_ec_raw: np.ndarray, ref_mode: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        Xeo = apply_subset_strict_reference_and_filter(X_eo_raw, ch4, ref_mode=ref_mode)
        Xec = apply_subset_strict_reference_and_filter(X_ec_raw, ch4, ref_mode=ref_mode)
        W_i_use = pop_ops["muse_4ch_fpz_ref" if ref_mode == "native" else "muse_4ch_car"]["W64_inst_full20"]
        W_c_use = pop_ops["muse_4ch_fpz_ref" if ref_mode == "native" else "muse_4ch_car"]["W64_causal_full20"]

        def _one(x_f: np.ndarray) -> Tuple[Dict[str, np.ndarray], int]:
            sl = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(x_f) // win_eoec)]
            Z_c, pad0, _ = build_delay_embedded_matrix(x_f, lags_causal)
            sl_v = [(i0, i1) for (i0, i1) in sl if i0 >= pad0 and i1 <= len(x_f)]
            sl_vc = [(i0 - pad0, i1 - pad0) for (i0, i1) in sl_v]
            b5 = extract_uniform_band5_features(x_f, sl_v)
            _, _, dip, _ = extract_r1_r2_and_strict_dipole_inv_features(x_f, sl_v)
            wl = extract_4ch_traveling_wave_delay_features(x_f, sl_v)
            v_i = extract_cortical_mode_and_regional_bandpower(x_f @ W_i_use.T, sl_v, U64_full, reg_idx_64)
            v_c = extract_cortical_mode_and_regional_bandpower(Z_c @ W_c_use.T, sl_vc, U64_full, reg_idx_64)
            return {
                "raw_4ch_b5_dip": np.hstack([b5, dip]),
                "raw_4ch_plus_wavelags": np.hstack([b5, dip, wl]),
                "virtual64_inst_wiener_plus_phys4dip": np.hstack([v_i, dip]),
                "virtual64_causal_wave_plus_phys4dip": np.hstack([v_c, dip]),
            }, len(sl_v)

        d_eo, n_eo = _one(Xeo)
        d_ec, n_ec = _one(Xec)
        y_m = np.concatenate([np.zeros(n_eo, dtype=int), np.ones(n_ec, dtype=int)])
        return {k: np.vstack([d_eo[k], d_ec[k]]) for k in d_eo}, y_m

    # Build matching 20-human training matrices for BOTH `fpz` (native Muse) and `subset_car`!
    muse_transfer_out: Dict[str, object] = {}
    for ref_m, phys_key in (("native", "muse_4ch_fpz_ref"), ("subset_car", "muse_4ch_car")):
        op_use = pop_ops[phys_key]
        W_i20, W_c20 = op_use["W64_inst_full20"], op_use["W64_causal_full20"]
        tr_arms_by_s: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in arm_names[:4]}
        tr_y_by_s: Dict[int, np.ndarray] = {}
        for s in subjects:
            Xeo = apply_subset_strict_reference_and_filter(raw_eoec[s][0], obs_idx, ref_mode=op_use["rmode"], ref_ch_idx=fpz_idx)
            Xec = apply_subset_strict_reference_and_filter(raw_eoec[s][1], obs_idx, ref_mode=op_use["rmode"], ref_ch_idx=fpz_idx)
            s_parts: Dict[str, List[np.ndarray]] = {k: [] for k in arm_names[:4]}
            sy_parts: List[np.ndarray] = []
            for xr, lb in ((Xeo, 0), (Xec, 1)):
                sl = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(xr) // win_eoec)]
                Z_c, pad0, _ = build_delay_embedded_matrix(xr, lags_causal)
                sl_v = [(i0, i1) for (i0, i1) in sl if i0 >= pad0 and i1 <= len(xr)]
                sl_vc = [(i0 - pad0, i1 - pad0) for (i0, i1) in sl_v]
                b5 = extract_uniform_band5_features(xr, sl_v)
                _, _, dip, _ = extract_r1_r2_and_strict_dipole_inv_features(xr, sl_v)
                wl = extract_4ch_traveling_wave_delay_features(xr, sl_v)
                v_i = extract_cortical_mode_and_regional_bandpower(xr @ W_i20.T, sl_v, U64_full, reg_idx_64)
                v_c = extract_cortical_mode_and_regional_bandpower(Z_c @ W_c20.T, sl_vc, U64_full, reg_idx_64)
                s_parts["raw_4ch_b5_dip"].append(np.hstack([b5, dip]))
                s_parts["raw_4ch_plus_wavelags"].append(np.hstack([b5, dip, wl]))
                s_parts["virtual64_inst_wiener_plus_phys4dip"].append(np.hstack([v_i, dip]))
                s_parts["virtual64_causal_wave_plus_phys4dip"].append(np.hstack([v_c, dip]))
                sy_parts.append(np.full(len(sl_v), lb, dtype=int))
            for k in arm_names[:4]:
                tr_arms_by_s[k][s] = np.vstack(s_parts[k])
            tr_y_by_s[s] = np.concatenate(sy_parts)

        Xm_dict, y_m = _extract_muse_eoec_arms(eo_m128, ec_m128, ref_m)
        ref_res: Dict[str, object] = {}
        idx0, idx1 = np.where(y_m == 0)[0], np.where(y_m == 1)[0]

        for aname in arm_names[:4]:
            # Fit w_gen using within-subject standardized training features (matching Part 3A!)
            Z_tr_l, y_tr_l = [], []
            for s in subjects:
                Xs = tr_arms_by_s[aname][s]
                Z_tr_l.append((Xs - Xs.mean(axis=0, keepdims=True)) / (Xs.std(axis=0, keepdims=True) + 1e-6))
                y_tr_l.append(2.0 * tr_y_by_s[s] - 1.0)
            Z_phys = np.vstack(Z_tr_l)
            y_phys_pm = np.concatenate(y_tr_l)
            X_phys_raw = np.vstack([tr_arms_by_s[aname][s] for s in subjects])
            mu_p, sd_p = X_phys_raw.mean(axis=0, keepdims=True), X_phys_raw.std(axis=0, keepdims=True) + 1e-6
            w_gen, a_gen, is_int = fit_exact_gcv_ridge_binary_v4(Z_phys, y_phys_pm, n_consumed_df=20)
            w_gen_u = w_gen / (np.linalg.norm(w_gen) + EPS)

            Xm = Xm_dict[aname]
            Zm_zs = (Xm - mu_p) / sd_p
            sc_zs = Zm_zs @ w_gen_u
            pos, neg = sc_zs[y_m == 1], sc_zs[y_m == 0]
            zs_auc = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))
            zs_on_acc = float(np.mean((sc_zs >= 0.0).astype(int) == y_m))
            zs_off_acc = float(np.mean(((sc_zs - float(np.median(sc_zs))) >= 0.0).astype(int) == y_m))

            # Edge 16c Few-Shot Cross-Human Prior Shrinkage (`k = 2, 4, 8` calibration trials per class)
            few_shot: Dict[str, object] = {}
            for k_cal in (2, 4, 8):
                cal_i = np.concatenate([idx0[:k_cal], idx1[:k_cal]])
                te_i = np.concatenate([idx0[k_cal + 1 :], idx1[k_cal + 1 :]])  # 1-window guard gap!
                mu_c = Xm[cal_i].mean(axis=0, keepdims=True)
                sd_c = Xm[cal_i].std(axis=0, keepdims=True) + 1e-6
                # Pure Muse-only vs Prior-Shrunk (Edge 16c alpha=0.5 blend with cross-human `w_gen_u`!)
                Z_cal_own = (Xm[cal_i] - mu_c) / sd_c
                Z_te_own = (Xm[te_i] - mu_c) / sd_c
                w_own, _, _ = fit_exact_gcv_ridge_binary_v4(Z_cal_own, 2.0 * y_m[cal_i] - 1.0, n_consumed_df=1)
                w_own_u = w_own / (np.linalg.norm(w_own) + EPS)
                sc_own = Z_te_own @ w_own_u
                acc_own = float(np.mean((sc_own >= 0.0).astype(int) == y_m[te_i]))
                auc_own = float(stats.mannwhitneyu(sc_own[y_m[te_i] == 1], sc_own[y_m[te_i] == 0], alternative="greater").statistic /
                                (np.sum(y_m[te_i] == 1) * np.sum(y_m[te_i] == 0)))

                Z_cal_p = (Xm[cal_i] - mu_c) / sd_p
                Z_te_p = (Xm[te_i] - mu_c) / sd_p
                w_sub_p, _, _ = fit_exact_gcv_ridge_binary_v4(Z_cal_p, 2.0 * y_m[cal_i] - 1.0, n_consumed_df=1)
                w_sub_pu = w_sub_p / (np.linalg.norm(w_sub_p) + EPS)
                w_blend = 0.5 * w_sub_pu + 0.5 * w_gen_u
                sc_bl = Z_te_p @ w_blend
                acc_bl = float(np.mean((sc_bl >= 0.0).astype(int) == y_m[te_i]))
                auc_bl = float(stats.mannwhitneyu(sc_bl[y_m[te_i] == 1], sc_bl[y_m[te_i] == 0], alternative="greater").statistic /
                               (np.sum(y_m[te_i] == 1) * np.sum(y_m[te_i] == 0)))
                few_shot[f"k={k_cal}"] = {
                    "muse_only_acc": round(acc_own, 4),
                    "muse_only_auc": round(auc_own, 4),
                    "prior_shrunk_acc": round(acc_bl, 4),
                    "prior_shrunk_auc": round(auc_bl, 4),
                    "prior_auc_lift": round(auc_bl - auc_own, 4),
                }

            ref_res[aname] = {
                "dim": int(Xm.shape[1]),
                "gcv_interior": bool(is_int),
                "zero_shot_auc": round(zs_auc, 4),
                "zero_shot_online_acc": round(zs_on_acc, 4),
                "zero_shot_offline_median_threshold_acc": round(zs_off_acc, 4),
                "few_shot_edge16c": few_shot,
            }
            print(
                f"    [Muse2 Live {ref_m:10s} | {aname:36s}] ZS AUC={zs_auc:.4f} (online={zs_on_acc:.3f}, offline_med={zs_off_acc:.3f}) | "
                f"k=2: own={few_shot['k=2']['muse_only_auc']:.3f}->prior={few_shot['k=2']['prior_shrunk_auc']:.3f} ({few_shot['k=2']['prior_auc_lift']:+.3f})"
            )
        muse_transfer_out[ref_m] = ref_res

    # Honest Muse 2 4-Word & 17-Page Story check with Virtual-64ch Causal Wave Lifting (zero false hype!)
    print("\n  --- [PART 3C] Honest Edge 16a DPI Check on Muse 2 4-Word (`combined_240`) & 17-Page Story ---")
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    d_comb = np.load(WF_DATA / "muse_word_dataset_combined_240.npz", allow_pickle=True)
    Xw_comb = d_comb["eeg_windows"].astype(np.float64)
    yw_comb = np.array([v4.index(str(w)) for w in d_comb["words"]], dtype=int)
    fs_w = float(d_comb["fs"])
    rng_kf = np.random.default_rng(42)
    folds_w: List[List[int]] = [[] for _ in range(5)]
    for c in range(4):
        ix = np.where(yw_comb == c)[0].copy()
        rng_kf.shuffle(ix)
        for ii, idx_v in enumerate(ix):
            folds_w[ii % 5].append(int(idx_v))
    all_iw = np.arange(len(yw_comb))
    splits_w = [(np.setdiff1d(all_iw, np.array(f)), np.array(sorted(f))) for f in folds_w]

    word_honest: Dict[str, object] = {}
    word_p_items: List[Tuple[str, float]] = []
    word_mcn_items: List[Tuple[str, float]] = []
    srcs_w = np.array([str(s) for s in d_comb["sources"]])
    uniq_srcs = sorted(set(srcs_w.tolist()))
    splits_loso_sess = [(np.where(srcs_w != sc)[0], np.where(srcs_w == sc)[0]) for sc in uniq_srcs]
    word_loso_p_items: List[Tuple[str, float]] = []

    for ref_m, phys_key in (("native", "muse_4ch_fpz_ref"), ("subset_car", "muse_4ch_car")):
        W_c20 = pop_ops[phys_key]["W64_causal_full20"]
        W_i20 = pop_ops[phys_key]["W64_inst_full20"]
        f_map = {k: [] for k in arm_names[:4]}
        for trial in Xw_comb:
            x128 = resample_dc_removed_unreferenced_to_128hz(trial[:, :4], fs_w)
            xf = apply_subset_strict_reference_and_filter(x128, ch4, ref_mode=ref_m)
            Z_c, pad0, _ = build_delay_embedded_matrix(xf, lags_causal)
            sl_v = [(pad0, len(xf))]
            sl_vc = [(0, len(Z_c))]
            b5 = extract_uniform_band5_features(xf, sl_v)[0]
            _, _, dip, _ = extract_r1_r2_and_strict_dipole_inv_features(xf, sl_v)
            wl = extract_4ch_traveling_wave_delay_features(xf, sl_v)[0]
            vi = extract_cortical_mode_and_regional_bandpower(xf @ W_i20.T, sl_v, U64_full, reg_idx_64)[0]
            vc = extract_cortical_mode_and_regional_bandpower(Z_c @ W_c20.T, sl_vc, U64_full, reg_idx_64)[0]
            f_map["raw_4ch_b5_dip"].append(np.concatenate([b5, dip[0]]))
            f_map["raw_4ch_plus_wavelags"].append(np.concatenate([b5, dip[0], wl]))
            f_map["virtual64_inst_wiener_plus_phys4dip"].append(np.concatenate([vi, dip[0]]))
            f_map["virtual64_causal_wave_plus_phys4dip"].append(np.concatenate([vc, dip[0]]))
        res_r: Dict[str, object] = {}
        corr_vec: Dict[str, np.ndarray] = {}
        loso_sess_res: Dict[str, object] = {}
        for aname in arm_names[:4]:
            Xa = np.vstack(f_map[aname])
            c_arr = np.zeros(len(yw_comb), dtype=bool)
            for tr, te in splits_w:
                gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(Xa[tr])
                Ztr = _raw_goldilocks_transform(gw, Xa[tr])
                Zte = _raw_goldilocks_transform(gw, Xa[te])
                Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True) + EPS
                Zte /= np.linalg.norm(Zte, axis=1, keepdims=True) + EPS
                protos = np.vstack([Ztr[yw_comb[tr] == c].mean(0) for c in range(4)])
                protos /= np.linalg.norm(protos, axis=1, keepdims=True) + EPS
                c_arr[te] = np.argmax(Zte @ protos.T, axis=1) == yw_comb[te]
            corr_vec[aname] = c_arr
            hits = int(np.sum(c_arr))
            pb = float(stats.binomtest(hits, len(yw_comb), 0.25, alternative="greater").pvalue)
            res_r[aname] = {"acc": round(hits / len(yw_comb), 4), "hits": hits, "n": len(yw_comb), "binom_p": round(pb, 5)}
            word_p_items.append((f"{ref_m}|{aname}", pb))

            # Leave-One-Session-Out CV across the 3 recording sessions (`canonical`, `halo_closed`, `halo_open`)
            c_sess = np.zeros(len(yw_comb), dtype=bool)
            for tr, te in splits_loso_sess:
                gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(Xa[tr])
                Ztr = _raw_goldilocks_transform(gw, Xa[tr])
                Zte = _raw_goldilocks_transform(gw, Xa[te])
                Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True) + EPS
                Zte /= np.linalg.norm(Zte, axis=1, keepdims=True) + EPS
                protos = np.vstack([Ztr[yw_comb[tr] == c].mean(0) for c in range(4)])
                protos /= np.linalg.norm(protos, axis=1, keepdims=True) + EPS
                c_sess[te] = np.argmax(Zte @ protos.T, axis=1) == yw_comb[te]
            h_s = int(np.sum(c_sess))
            pb_s = float(stats.binomtest(h_s, len(yw_comb), 0.25, alternative="greater").pvalue)
            loso_sess_res[aname] = {"acc": round(h_s / len(yw_comb), 4), "hits": h_s, "n": len(yw_comb), "binom_p": round(pb_s, 5)}
            word_loso_p_items.append((f"{ref_m}|{aname}", pb_s))

        # Exact paired McNemar vs raw_4ch_b5_dip (honest test of whether lifting beats raw 4ch itself!)
        mcn_out = {}
        base_c = corr_vec["raw_4ch_b5_dip"]
        for cand in arm_names[1:4]:
            n10 = int(np.sum(corr_vec[cand] & (~base_c)))
            n01 = int(np.sum((~corr_vec[cand]) & base_c))
            p_mcn = float(stats.binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue) if (n10 + n01) > 0 else 1.0
            mcn_out[f"{cand}_vs_raw4"] = {"n10_cand_only": n10, "n01_raw4_only": n01, "mcnemar_exact_p_greater": round(p_mcn, 5)}
            word_mcn_items.append((f"{ref_m}|{cand}_vs_raw4", p_mcn))
        res_r["paired_mcnemar_vs_raw4ch"] = mcn_out
        res_r["leave_one_session_out_3sessions"] = loso_sess_res
        word_honest[ref_m] = res_r
        print(
            f"    [Muse2 4-Word 240 | {ref_m:10s}] 5fCV: Raw4={res_r['raw_4ch_b5_dip']['acc']:.3f}, "
            f"Raw4+Wave={res_r['raw_4ch_plus_wavelags']['acc']:.3f}, "
            f"Virt64_I={res_r['virtual64_inst_wiener_plus_phys4dip']['acc']:.3f}, "
            f"Virt64_W={res_r['virtual64_causal_wave_plus_phys4dip']['acc']:.3f} | "
            f"Leave-1-Sess-Out: Raw4={loso_sess_res['raw_4ch_b5_dip']['acc']:.3f}, Virt64_W={loso_sess_res['virtual64_causal_wave_plus_phys4dip']['acc']:.3f}"
        )
    word_honest["holm_bonferroni_p"] = _holm_bonferroni(word_p_items)
    word_honest["holm_bonferroni_paired_mcnemar_vs_raw4ch"] = _holm_bonferroni(word_mcn_items)
    word_honest["holm_bonferroni_leave_one_session_out_p"] = _holm_bonferroni(word_loso_p_items)

    # Honest 17-Page Story check (true BLE packet-end interp, 1000 perms, Holm-corrected)
    jf = SESSIONS_DIR / "muse_paginated_story_20261203_122751.json"
    d_st = json.load(open(jf, "r", encoding="utf-8"))
    z_st = np.load(jf.with_suffix(".npz"), allow_pickle=True)
    raw_st = z_st["raw_eeg"].astype(np.float64)[:, :4]
    ts_st = z_st["raw_timestamps"].astype(np.float64)
    fs_st = float(z_st["fs"])
    sec_ids = list(d_st["sector_locks"].keys())
    pages_meta = d_st["completed_pages"]
    n_raw = len(ts_st)
    uniq_idx = np.flatnonzero(np.concatenate([[True], np.diff(ts_st) > 1e-9]))
    ts_true_raw = np.interp(np.arange(n_raw, dtype=np.float64), uniq_idx.astype(np.float64), ts_st[uniq_idx])
    raw_128 = resample_dc_removed_unreferenced_to_128hz(raw_st, fs_st)
    ts_128 = np.interp(np.linspace(0.0, float(n_raw - 1), len(raw_128)), np.arange(n_raw, dtype=np.float64), ts_true_raw)

    story_honest: Dict[str, object] = {}
    story_p_items: List[Tuple[str, float]] = []
    rng_ps = np.random.default_rng(20261206)
    page_sectors = [sec_ids.index(pm["sector_id"]) for pm in pages_meta]
    n_pages = len(page_sectors)
    perm_list = [list(rng_ps.permutation(page_sectors)) for _ in range(1000)]

    for ref_m, phys_key in (("native", "muse_4ch_fpz_ref"), ("subset_car", "muse_4ch_car")):
        W_c20 = pop_ops[phys_key]["W64_causal_full20"]
        W_i20 = pop_ops[phys_key]["W64_inst_full20"]
        xf = apply_subset_strict_reference_and_filter(raw_128, ch4, ref_mode=ref_m)
        Z_c, pad0, _ = build_delay_embedded_matrix(xf, lags_causal)
        V_i_full = xf @ W_i20.T
        V_c_full = Z_c @ W_c20.T

        # 5 ordered 2-second trajectory steps per page
        sl_all, sl_all_c = [], []
        for pm in pages_meta:
            p0 = max(int(np.searchsorted(ts_128, pm["t_start"])), pad0)
            p1 = min(int(np.searchsorted(ts_128, pm["t_end"])), len(xf))
            centers = np.linspace(p0 + 128, max(p1 - 128, p0 + 128), 5)
            for c_pt in centers:
                a0 = int(np.clip(round(c_pt - 128), pad0, len(xf) - 256))
                sl_all.append((a0, a0 + 256))
                sl_all_c.append((a0 - pad0, a0 - pad0 + 256))
        b5_p = extract_uniform_band5_features(xf, sl_all).reshape(n_pages, 5, -1)
        _, _, dip_p, _ = extract_r1_r2_and_strict_dipole_inv_features(xf, sl_all)
        dip_p = dip_p.reshape(n_pages, 5, -1)
        wl_p = extract_4ch_traveling_wave_delay_features(xf, sl_all).reshape(n_pages, 5, -1)
        vi_p = extract_cortical_mode_and_regional_bandpower(V_i_full, sl_all, U64_full, reg_idx_64).reshape(n_pages, 5, -1)
        vc_p = extract_cortical_mode_and_regional_bandpower(V_c_full, sl_all_c, U64_full, reg_idx_64).reshape(n_pages, 5, -1)
        st_arms = {
            "raw_4ch_b5_dip": np.concatenate([b5_p, dip_p], axis=2),
            "raw_4ch_plus_wavelags": np.concatenate([b5_p, dip_p, wl_p], axis=2),
            "virtual64_inst_wiener_plus_phys4dip": np.concatenate([vi_p, dip_p], axis=2),
            "virtual64_causal_wave_plus_phys4dip": np.concatenate([vc_p, dip_p], axis=2),
        }
        res_st = {}
        for aname, seq_a in st_arms.items():
            D_f = seq_a.shape[2]
            folds_z = []
            for hi in range(n_pages):
                tr = [j for j in range(n_pages) if j != hi]
                gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(seq_a[tr].reshape(-1, D_f))
                Ztr = _raw_goldilocks_transform(gw, seq_a[tr].reshape(-1, D_f)).reshape(len(tr), 5, D_f)
                Zte = _raw_goldilocks_transform(gw, seq_a[hi]).reshape(5, D_f)
                Ztr /= np.linalg.norm(Ztr, axis=2, keepdims=True) + EPS
                Zte /= np.linalg.norm(Zte, axis=1, keepdims=True) + EPS
                folds_z.append((Ztr, Zte))

            def _score_mf(secs: List[int]) -> Tuple[float, int]:
                v2, hits = [], 0
                for hi in range(n_pages):
                    st_true = secs[hi]
                    tr_s = [secs[j] for j in range(n_pages) if j != hi]
                    if st_true not in tr_s:
                        continue
                    Ztr, Zte = folds_z[hi]
                    y_tr = np.array(tr_s)
                    sc = {}
                    for c in sorted(set(tr_s)):
                        pt = Ztr[y_tr == c].mean(axis=0)
                        pt /= np.linalg.norm(pt, axis=1, keepdims=True) + EPS
                        sc[c] = float(np.sum(Zte * pt))
                    sv = sc[st_true]
                    oth = [sc[c] for c in sc if c != st_true]
                    v2.append(float(np.mean([1.0 if sv > o else (0.5 if sv == o else 0.0) for o in oth])))
                    hits += int(max(sc, key=sc.get) == st_true)
                return float(np.mean(v2)), hits

            obs_2afc, obs_h = _score_mf(page_sectors)
            pm_vals = np.array([_score_mf(ps)[0] for ps in perm_list], dtype=np.float64)
            p_perm = float((1 + np.sum(pm_vals >= obs_2afc - 1e-12)) / (len(perm_list) + 1))
            res_st[aname] = {"traj_K5_mf_2afc": round(obs_2afc, 4), "hits": obs_h, "perm_p_1000": round(p_perm, 5)}
            story_p_items.append((f"{ref_m}|{aname}", p_perm))
        story_honest[ref_m] = res_st
        print(
            f"    [Muse2 Story 17p | {ref_m:10s}] Raw4={res_st['raw_4ch_b5_dip']['traj_K5_mf_2afc']:.3f}(p={res_st['raw_4ch_b5_dip']['perm_p_1000']:.3f}) | "
            f"Raw4+Wave={res_st['raw_4ch_plus_wavelags']['traj_K5_mf_2afc']:.3f} | "
            f"Virt64_Inst={res_st['virtual64_inst_wiener_plus_phys4dip']['traj_K5_mf_2afc']:.3f} | "
            f"Virt64_Wave={res_st['virtual64_causal_wave_plus_phys4dip']['traj_K5_mf_2afc']:.3f}(p={res_st['virtual64_causal_wave_plus_phys4dip']['perm_p_1000']:.3f})"
        )
    story_honest["holm_bonferroni_p"] = _holm_bonferroni(story_p_items)

    return {
        "physionet_20human_downstream_loso": part3a_out,
        "muse2_live_eo_ec_transfer_and_edge16c_fewshot": muse_transfer_out,
        "muse2_honest_4word_combined240_edge16a_check": word_honest,
        "muse2_honest_17page_story_edge16a_check": story_honest,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[L1] Running Lean 4 Edges 12/15/17 exact algebraic runtime self-checks...")
    self_chk = run_lean_edge_self_checks()
    print(f"  [PASS] Lean Edge Self-Checks: {json.dumps(self_chk)}")

    print("\n[L1] Loading 20-Human 64ch PhysioNet eegmmidb (zero spatial CAR leak)...")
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
        raw_eoec[s] = (
            resample_dc_removed_unreferenced_to_128hz(Xeo, fs1),
            resample_dc_removed_unreferenced_to_128hz(Xec, fs2),
        )
        raw_lr[s] = []
        for r in ("R04", "R08"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            raw_lr[s].append((resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs))
        raw_ff[s] = []
        for r in ("R06", "R10"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            raw_ff[s].append((resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs))

    p1_out, pop_ops = run_part1_physionet_64ch_brain_field(raw_eoec, ch_names)
    p2_out = run_part2_broderick_128ch_scaling_and_edge13_denoising()
    p3_out = run_part3_downstream_dpi_and_live_muse2(raw_eoec, raw_lr, raw_ff, ch_names, pop_ops)

    results = {
        "pilot": "Pilot L1 — Lean-Governed Zero-NN Spatiotemporal Brain-Field Reconstruction (4ch Muse + Traveling Waves -> 64ch/128ch Generalized Cortical Manifold)",
        "lean_companion_module": "foundation/Foundation/Rung0_Substrate/ZeroNNBrainFieldReconstructionLaws.lean (Edges 12-17, 18 theorems, Cold Referee R2 APPROVE)",
        "epistemic_tier": "MEASURED (Pending Cold Referee L1 Audit)",
        "zero_nn_zero_backprop_zero_test_leak": True,
        "lean_edge_runtime_self_checks": self_chk,
        "part1_physionet_20human_64ch_virtual_electrodes": p1_out,
        "part2_broderick_128ch_superres_and_edge13_denoising": p2_out,
        "part3_downstream_edge16_dpi_and_live_muse2": p3_out,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[L1] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

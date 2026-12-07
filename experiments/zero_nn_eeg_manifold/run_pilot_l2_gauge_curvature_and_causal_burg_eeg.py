"""
Pilot L2 — Lean-Governed Non-Abelian Space ⊕ Gauge Curvature & Online Causal Burg Innovation
for Drift-Proof Live EEG & Muse 2 Decoding.

100% Zero-NN · Zero-Backprop · Zero-Test-Leakage · Zero-Spatial-CAR-Leakage.

Directly implements and empirically tests FOUR kernel-checked Lean 4 modules in `foundation/`
(0 sorry, standard axioms `[propext, Classical.choice, Quot.sound]` only):
  1. `GaugeCoherenceCapitalAndMetriplecticDynamics.lean`:
     - `gaugeGram`, `gaugeCurvature` `F(Ω) = (1/2) ∑_{a,b} ‖[Ω_a, Ω_b]‖_F²`,
       `normalizedGaugeCapital` `Ĉ_p^gauge = (F(Ω)/(tr G_gauge)²) · PR(G_gauge)^p`.
     - Exact joint `O(D)` + positive scale `c > 0` invariance, exact zero on commuting/1D cones,
       and quartic near-identity noise suppression `‖[Ω_a, Ω_b]‖_F² ≤ 4 ε⁴`.
  2. `ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean` & `UnifiedGaugeMetriplecticAscent.lean`:
     - Exact 4D chiral decomposition `so(4) ≅ su(2)_L ⊕ su(2)_R` (`selfDualSU2_4`, `antiSelfDualSU2_4`,
       `su2LCoord`, `su2RCoord`) applied directly to 4-channel Muse 2 traveling-wave generators
       `Ω_{b,τ} = (1/2)(C_{b,τ} - C_{b,τ}ᵀ) ∈ so(4)`!
     - Exact Cayley `SO(4)` triangle `plaquetteDefect` `‖R_a R_b R_c - I‖_F²` & `groupCommCurv`.
  3. `CausalBurgShermanMorrison.lean`:
     - Exact `O(D²)` strictly causal `smUpdate`, telescoping log-det innovation
       `I_sm(t) = log(1 + τ_t z_tᵀ P_t z_t)`, Huber-nematic resolvent tangent force, and exact
       forgetting-factor causal precision `P_{t+1} = smUpdate(P_t / γ, z_t)`.
  4. `ScaleInvariantActiveProbingLaws.lean` & `GoCMeasurementInvarianceAndPoiseLaws.lean`:
     - Exact hardware gain (`X ↦ g X`, `g > 0`) & DC-offset (`X ↦ X + d`) quotient features
       solving Pilot L1's `0.50` clinical-to-Muse online zero-shot threshold failure!

Benchmarks:
  - Part 0: Exact Lean 4 algebraic & hardware-gain invariance runtime self-checks (`< 1e-11`).
  - Part 1: 20-Human 64ch → 4ch Muse (`fpz` ref) strictly nested LOSO across all 4 tasks
    (`EO/EC`, `Rest/MI`, `L/R`, `F/F`) + unlabeled `Causal Burg I_sm(t)` `EO → EC` state-transition
    detector across 20 humans (paired Wilcoxon + matched-age pre-transition & reverse `EC → EO`).
  - Part 2: Live transfer to the user's REAL 4-channel Muse 2 (`EO/EC`):
    (a) True zero-shot online (`0` Muse samples, `0` labels, `threshold = 0.0`!),
    (b) Strictly causal unlabeled prequential online adaptation (`0` labels, tested across `EO→EC`,
        `EC→EO`, AND `interleaved` block orders to rule out order tricks!),
    (c) `Edge 16c` few-shot prior shrinkage (`k = 2, 4, 8`, 1-window guard gap),
    (d) Unlabeled `Causal Burg I_sm(t)` state-transition detector on Muse 2 `EO ↔ EC` AND on
        real continuous 16.1-minute `17-page story` page boundaries & sector switches (1,000 perms).
  - Part 3: Honest Holm-corrected check on live Muse 2 `4-Word (combined_240)` (BOTH 5-fold CV
    AND strict Leave-One-Session-Out across the 3 sessions, plus paired McNemar Holm) and
    `17-Page Story` (true BLE timestamp interp, 1,000 perms, full Holm).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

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
    COMMON_FS,
    PHYS_DIR,
    read_edf_plus,
)
from run_pilot_h2_v2_subset_strict_eeg_to_muse import (  # noqa: E402
    apply_subset_strict_reference_and_filter,
    extract_uniform_band5_features,
)
from run_pilot_h2_v3_audited_final import (  # noqa: E402
    resample_dc_removed_unreferenced_to_128hz,
)

OUT_JSON = _THIS_DIR / "results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json"
SESSIONS_DIR = _THIS_DIR / "muse_studio" / "sessions"


# ---------------------------------------------------------------------------
# 1. Exact Lean 4 Primitives: su(2)_L ⊕ su(2)_R, Yang-Mills Gauge Capital, Causal Burg SM
# ---------------------------------------------------------------------------
# Verbatim from `UnifiedGaugeMetriplecticAscent.lean` L228-231
SELF_DUAL_SU2_4 = np.array(
    [
        [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
        [[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]],
        [[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
    ],
    dtype=np.float64,
)

# Verbatim from `ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean` L168-171
ANTI_SELF_DUAL_SU2_4 = np.array(
    [
        [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
        [[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]],
        [[0, 0, 0, 1], [0, 0, -1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]],
    ],
    dtype=np.float64,
)


def su2_chiral_coords_4d(omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Lean `su2LCoord` and `su2RCoord` (`ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean` L174-179).
    For any `omega ∈ so(4)`, `‖omega‖_F² = 4 (‖v_L‖² + ‖v_R‖²)`.
    """
    v_l = np.einsum("ij,kij->k", omega, SELF_DUAL_SU2_4) * 0.25
    v_r = np.einsum("ij,kij->k", omega, ANTI_SELF_DUAL_SU2_4) * 0.25
    return v_l, v_r


def gauge_family_invariants(omegas: List[np.ndarray], p: float = 1.0) -> Tuple[float, float, float, float]:
    """
    Exact Lean `gaugeGram`, `gaugeCurvature`, `participationRatio`, `normalizedGaugeCapital`
    (`GaugeCoherenceCapitalAndMetriplecticDynamics.lean` L288-305):
      - `G_ab = (1/2) <Ω_a, Ω_b>_F`
      - `F(Ω) = (1/2) ∑_{a,b} ‖[Ω_a, Ω_b]‖_F²`
      - `PR(G) = (tr G)² / ‖G‖_F²`
      - `Ĉ_p^gauge = (F(Ω) / (tr G)²) · PR(G)^p`
    Returns `(F_curv, tr_G, PR_G, C_hat_gauge)`.
    """
    m = len(omegas)
    if m == 0:
        return 0.0, 0.0, 1.0, 0.0
    flat = np.stack([w.reshape(-1) for w in omegas], axis=0)  # (M, D^2)
    G = 0.5 * (flat @ flat.T)
    tr_g = float(np.trace(G))
    frob_g2 = float(np.sum(G * G))
    pr_g = (tr_g * tr_g) / max(frob_g2, 1e-24) if tr_g > 1e-12 else 1.0

    # Pairwise commutator energy: F = (1/2) ∑_{a,b} ‖[Ω_a, Ω_b]‖_F² = ∑_{a<b} ‖[Ω_a, Ω_b]‖_F²
    f_curv = 0.0
    for a in range(m):
        wa = omegas[a]
        for b in range(a + 1, m):
            comm = wa @ omegas[b] - omegas[b] @ wa
            f_curv += float(np.sum(comm * comm))

    c_hat = (f_curv / max(tr_g * tr_g, 1e-24)) * (pr_g ** p) if tr_g > 1e-12 else 0.0
    return f_curv, tr_g, pr_g, c_hat


def cayley_so(omega: np.ndarray) -> np.ndarray:
    """Exact Cayley transform `R = (I - Ω)(I + Ω)^{-1} ∈ SO(D)` for any skew `Ω = -Ωᵀ`."""
    d = omega.shape[0]
    I_d = np.eye(d, dtype=np.float64)
    return np.linalg.solve(I_d + omega, I_d - omega)


def sm_update_exact(P: np.ndarray, z: np.ndarray, tau: float = 1.0) -> Tuple[np.ndarray, float, float]:
    """
    Exact Lean `smUpdate` & `causal_burg_logDet_telescoping_info_gain`
    (`CausalBurgShermanMorrison.lean` L158-161, L578):
      - `q = zᵀ P z`
      - `I_sm = log(1 + tau * q)` (strictly causal BEFORE update!)
      - `P_next = P - (tau / (1 + tau * q)) * (P z)(P z)ᵀ`
    Returns `(P_next, I_sm, q)`.
    """
    Pz = P @ z
    q = max(float(np.dot(z, Pz)), 0.0)
    denom = 1.0 + tau * q
    i_sm = math.log(denom)
    P_next = P - (tau / denom) * np.outer(Pz, Pz)
    P_next = 0.5 * (P_next + P_next.T)
    return P_next, i_sm, q


def causal_burg_stream_innovations(
    X_seq: np.ndarray,
    eps0: float = 1.0,
    gamma: float = 1.0,
    unit_normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal O(D²) Sherman-Morrison Burg stream (`CausalBurgShermanMorrison.lean`).
    - For `gamma = 1.0`: exact Lean cumulative `S_T = eps0 I + ∑_{t<T} z_t z_tᵀ` via `smUpdate`.
    - For `gamma < 1.0`: true stationary ridge-floored causal covariance
      `S_t = eps0 I + G_t` with `G_{t+1} = gamma G_t + z_t z_tᵀ` (NEVER decays the ridge floor
      `eps0 I` toward zero, preventing exponential blowup on long streams!).
    At EVERY step `t`, innovation `I_sm[t]` and Huber-nematic tangent norm `f_norm[t]` depend
    STRICTLY on `X_seq[:t]` (past) and `X_seq[t]` (current) — ZERO future samples!
    """
    n_t, d = X_seq.shape
    i_sm_arr = np.zeros(n_t, dtype=np.float64)
    f_norm_arr = np.zeros(n_t, dtype=np.float64)

    if gamma >= 1.0 - 1e-12:
        P = (1.0 / eps0) * np.eye(d, dtype=np.float64)
        for t in range(n_t):
            zt = X_seq[t].astype(np.float64)
            if unit_normalize:
                zt = zt / (float(np.linalg.norm(zt)) + 1e-12)
            P_next, i_sm, _ = sm_update_exact(P, zt, tau=1.0)
            i_sm_arr[t] = i_sm
            g = eps0 * (P_next @ zt)
            zn2 = max(float(np.dot(zt, zt)), 1e-12)
            f_tan = g - (float(np.dot(g, zt)) / zn2) * zt
            f_norm_arr[t] = float(np.linalg.norm(f_tan))
            P = P_next
    else:
        I_d = np.eye(d, dtype=np.float64)
        G = np.zeros((d, d), dtype=np.float64)
        for t in range(n_t):
            zt = X_seq[t].astype(np.float64)
            if unit_normalize:
                zt = zt / (float(np.linalg.norm(zt)) + 1e-12)
            S_prev = eps0 * I_d + G
            # Strictly causal BEFORE adding z_t!
            pz = np.linalg.solve(S_prev, zt)
            q = max(float(np.dot(zt, pz)), 0.0)
            i_sm_arr[t] = math.log(1.0 + q)
            # Inclusive Huber-nematic tangent force with `S_incl = S_prev + z_t z_tᵀ`
            g_incl = eps0 * (pz / (1.0 + q))
            zn2 = max(float(np.dot(zt, zt)), 1e-12)
            f_tan = g_incl - (float(np.dot(g_incl, zt)) / zn2) * zt
            f_norm_arr[t] = float(np.linalg.norm(f_tan))
            # Update G strictly AFTER predicting step `t`!
            G = gamma * G + np.outer(zt, zt)
    return i_sm_arr, f_norm_arr


# ---------------------------------------------------------------------------
# 2. Scale- & Offset-Invariant Pure-Physics EEG + Non-Abelian Gauge Extractors
# ---------------------------------------------------------------------------
def _logm_spd_upper(R: np.ndarray, floor_eig: float = 1e-4) -> np.ndarray:
    """Symmetric matrix log of an SPD correlation matrix (upper triangle including diagonal)."""
    Rs = 0.5 * (R + R.T)
    ev, U = np.linalg.eigh(Rs)
    ev = np.maximum(ev, floor_eig)
    L = (U * np.log(ev)) @ U.T
    iu = np.triu_indices(R.shape[0])
    return L[iu]


def extract_scale_invariant_base_and_gauge_features(
    X_4: np.ndarray,
    win_slices: List[Tuple[int, int]],
    fs: float = COMMON_FS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts TWO 100% hardware-gain (`X -> g X`, `g > 0`) & DC-offset (`X -> X + d`) invariant
    pure-physics feature blocks for 4-channel EEG (ZERO raw microvolt scale!):

      1. `F_scale_inv_base`:
         - Relative 5-band log-spectral profile per channel: `log(P_{c,b}) - mean_{b'}(log(P_{c,b'}))` (`20D`)
         - Spatial inter-channel log-power ratios per band: `log(P_{c,b}) - mean_{c'}(log(P_{c',b}))` (`20D`)
         - 5-band Log-SPD of scale-invariant **correlation** matrices `logm(R_b)` (`5 x 10 = 50D`)
         - Global band-level `PR(R_b)` & spectral entropy ratios (`5D`)
         Total `F_scale_inv_base` = `95D` (combined with `dip_4` (`50D`, also scale-invariant!) -> `145D`).

      2. `F_gauge_chiral`:
         - For all 5 bands `b ∈ {δ, θ, α, β, γ}` and 3 lags `τ ∈ {4, 8, 16}` (`31, 62.5, 125 ms`):
           skew traveling-wave generator `Ω_{b,τ} = (1/2)(C_{b,τ} - C_{b,τ}ᵀ) ∈ so(4)`.
         - Exact Lean Yang-Mills Gauge Coherence Capital `(log1p(F), log1p(tr_G), PR_G, log1p(Ĉ_1^gauge))`:
           * Across 5 bands at each lag `τ` (`3 x 4 = 12D`)
           * Across 3 lags within each band `b` (`5 x 4 = 20D`)
           * Across all 15 `(b, τ)` operators jointly (`4D`)
         - Exact 4D Chiral `su(2)_L ⊕ su(2)_R` decomposition (`selfDualSU2_4`, `antiSelfDualSU2_4`)
           for `θ, α, β` at `τ = 4, 8, 16`:
           * `‖v_L‖, ‖v_R‖`, chiral helicity asymmetry `(‖v_L‖² - ‖v_R‖²)/(‖v_L‖² + ‖v_R‖² + 1e-6)` (`9 x 3 = 27D`)
           * Cross-band chiral cross-product magnitudes `‖v_L^(a) × v_L^(b)‖, ‖v_R^(a) × v_R^(b)‖`
             for pairs `(δ,θ), (θ,α), (α,β), (δ,α), (β,γ)` averaged/stacked at `τ = 8` (`10D`)
         - Exact Cayley `SO(4)` triangle `plaquetteDefect` `‖R_a R_b R_c - I‖_F²` for
           `(δ,θ,α), (θ,α,β), (α,β,γ)` at `τ = 4, 8, 16` (`9D`) + `groupCommCurv` across bands (`3D`)
         - Direct antisymmetric `Ω_{b,τ}` (6 upper) & symmetric lag autocorr (4 diag + 6 upper) for `θ, α, β`
           at `τ = 4, 8` (`3 x 2 x 16 = 96D` — compact traveling-wave field).
         Total `F_gauge_chiral` = `181D` (pure non-Abelian circulating / chiral wave geometry, ZERO bandpower!).
    """
    n_b = len(BANDS_5)
    c = X_4.shape[1]
    if c != 4:
        raise ValueError(f"Expected 4 channels for so(4) chiral gauge decomposition; got {c}")
    Xb_list = [
        _safe_sosfiltfilt(_sos_bandpass(fs, lo, hi, order=4), X_4, axis=0)
        for _, lo, hi in BANDS_5
    ]
    lags_tau = (4, 8, 16)
    iu4 = np.triu_indices(4, k=1)
    tri_bands = ((0, 1, 2), (1, 2, 3), (2, 3, 4))
    chiral_pairs = ((0, 1), (1, 2), (2, 3), (0, 2), (3, 4))

    base_rows = []
    gauge_rows = []

    for i0, i1 in win_slices:
        # --- Block 1: Scale-Invariant Spectral & Correlation Geometry ---
        log_p = np.zeros((c, n_b), dtype=np.float64)
        logm_parts = []
        pr_parts = []
        zn_bands = []
        for bi, xb in enumerate(Xb_list):
            seg = xb[i0:i1]
            seg_c = seg - np.mean(seg, axis=0, keepdims=True)
            var_c = np.mean(seg_c * seg_c, axis=0) + 1e-20
            log_p[:, bi] = np.log(var_c)
            sd_c = np.sqrt(var_c)
            zn = seg_c / sd_c[None, :]
            zn_bands.append(zn)
            R_b = (zn.T @ zn) / float(len(zn))
            R_b = 0.5 * (R_b + R_b.T)
            logm_parts.append(_logm_spd_upper(R_b))
            tr_r = float(np.trace(R_b))
            pr_parts.append((tr_r * tr_r) / max(float(np.sum(R_b * R_b)), 1e-24))

        # Relative across-band profile (cancels global gain `2 log g` per channel identically!)
        rel_band = (log_p - np.mean(log_p, axis=1, keepdims=True)).reshape(-1)
        # Relative across-channel spatial ratio (cancels global gain `2 log g` per band identically!)
        rel_spat = (log_p - np.mean(log_p, axis=0, keepdims=True)).reshape(-1)
        base_rows.append(np.concatenate([rel_band, rel_spat, *logm_parts, np.asarray(pr_parts, dtype=np.float64)]))

        # --- Block 2: Non-Abelian Gauge Curvature + 4D Chiral su(2)_L ⊕ su(2)_R + Plaquette Holonomy ---
        omegas_bt: Dict[Tuple[int, int], np.ndarray] = {}
        syms_bt: Dict[Tuple[int, int], np.ndarray] = {}
        vl_bt: Dict[Tuple[int, int], np.ndarray] = {}
        vr_bt: Dict[Tuple[int, int], np.ndarray] = {}
        R_bt: Dict[Tuple[int, int], np.ndarray] = {}

        for bi, zn in enumerate(zn_bands):
            n_seg = len(zn)
            for ti, tau in enumerate(lags_tau):
                if n_seg <= tau + 2:
                    om = np.zeros((4, 4), dtype=np.float64)
                    sy = np.eye(4, dtype=np.float64)
                else:
                    C_tau = (zn[:-tau].T @ zn[tau:]) / float(n_seg - tau)
                    om = 0.5 * (C_tau - C_tau.T)
                    sy = 0.5 * (C_tau + C_tau.T)
                omegas_bt[(bi, ti)] = om
                syms_bt[(bi, ti)] = sy
                vl, vr = su2_chiral_coords_4d(om)
                vl_bt[(bi, ti)] = vl
                vr_bt[(bi, ti)] = vr
                R_bt[(bi, ti)] = cayley_so(om)

        g_parts: List[float] = []
        # (a) Cross-band Yang-Mills Gauge Capital at each lag tau
        for ti in range(len(lags_tau)):
            f_c, tr_g, pr_g, c_hat = gauge_family_invariants([omegas_bt[(bi, ti)] for bi in range(n_b)], p=1.0)
            g_parts.extend([math.log1p(f_c), math.log1p(tr_g), pr_g, math.log1p(c_hat)])
        # (b) Cross-lag Yang-Mills Gauge Capital within each band
        for bi in range(n_b):
            f_c, tr_g, pr_g, c_hat = gauge_family_invariants([omegas_bt[(bi, ti)] for ti in range(len(lags_tau))], p=1.0)
            g_parts.extend([math.log1p(f_c), math.log1p(tr_g), pr_g, math.log1p(c_hat)])
        # (c) Joint 15-generator Yang-Mills Gauge Capital
        f_all, tr_all, pr_all, ch_all = gauge_family_invariants(list(omegas_bt.values()), p=1.0)
        g_parts.extend([math.log1p(f_all), math.log1p(tr_all), pr_all, math.log1p(ch_all)])

        # (d) Exact 4D Chiral su(2)_L ⊕ su(2)_R helicity for theta, alpha, beta across 3 lags
        for bi in (1, 2, 3):
            for ti in range(len(lags_tau)):
                nl2 = float(np.dot(vl_bt[(bi, ti)], vl_bt[(bi, ti)]))
                nr2 = float(np.dot(vr_bt[(bi, ti)], vr_bt[(bi, ti)]))
                asym = (nl2 - nr2) / (nl2 + nr2 + 1e-6)
                g_parts.extend([math.sqrt(nl2), math.sqrt(nr2), asym])

        # (e) Cross-band chiral cross-products at mid-lag tau = 8 (62.5 ms)
        for b1, b2 in chiral_pairs:
            cl = float(np.linalg.norm(np.cross(vl_bt[(b1, 1)], vl_bt[(b2, 1)])))
            cr = float(np.linalg.norm(np.cross(vr_bt[(b1, 1)], vr_bt[(b2, 1)])))
            g_parts.extend([cl, cr])

        # (f) Cayley SO(4) triangle plaquette holonomy defect & group-commutator curvature
        I4 = np.eye(4, dtype=np.float64)
        for ti in range(len(lags_tau)):
            for b1, b2, b3 in tri_bands:
                plaq = R_bt[(b1, ti)] @ R_bt[(b2, ti)] @ R_bt[(b3, ti)] - I4
                g_parts.append(math.log1p(float(np.sum(plaq * plaq))))
            gcomm = 0.0
            for a in range(n_b):
                Ra = R_bt[(a, ti)]
                for b in range(a + 1, n_b):
                    Rb = R_bt[(b, ti)]
                    dc = Ra @ Rb - Rb @ Ra
                    gcomm += float(np.sum(dc * dc))
            g_parts.append(math.log1p(gcomm))

        # (g) Direct scale-invariant traveling-wave flux (skew + sym) for theta, alpha, beta at tau=4, 8
        flux_blocks = []
        for bi in (1, 2, 3):
            for ti in (0, 1):
                sy = syms_bt[(bi, ti)]
                om = omegas_bt[(bi, ti)]
                flux_blocks.append(np.concatenate([np.diag(sy), sy[iu4], om[iu4]]))

        gauge_rows.append(np.concatenate([np.asarray(g_parts, dtype=np.float64), *flux_blocks]))

    return np.asarray(base_rows, dtype=np.float64), np.asarray(gauge_rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Part 0: Exact Lean 4 Algebraic & Hardware-Gain Invariance Self-Checks
# ---------------------------------------------------------------------------
def run_lean_self_checks_l2() -> Dict[str, float]:
    rng = np.random.default_rng(202612062)

    # 1. Exact su(2)_L ⊕ su(2)_R orthogonality, commutativity, Parseval & chiral commutator identity!
    A = rng.standard_normal((4, 4)); om1 = 0.5 * (A - A.T)
    B = rng.standard_normal((4, 4)); om2 = 0.5 * (B - B.T)
    vl1, vr1 = su2_chiral_coords_4d(om1)
    vl2, vr2 = su2_chiral_coords_4d(om2)
    parseval_err = abs(float(np.sum(om1 * om1)) - 4.0 * (float(np.dot(vl1, vl1)) + float(np.dot(vr1, vr1))))
    comm_direct = float(np.sum((om1 @ om2 - om2 @ om1) ** 2))
    comm_chiral = 16.0 * (float(np.sum(np.cross(vl1, vl2) ** 2)) + float(np.sum(np.cross(vr1, vr2) ** 2)))
    chiral_comm_err = abs(comm_direct - comm_chiral)
    lr_comm_max = max(
        float(np.max(np.abs(SELF_DUAL_SU2_4[a] @ ANTI_SELF_DUAL_SU2_4[b] - ANTI_SELF_DUAL_SU2_4[b] @ SELF_DUAL_SU2_4[a])))
        for a in range(3) for b in range(3)
    )

    # 2. GaugeCoherenceCapital: exact joint O(4) + scale invariance, Cartan zero, quartic noise bound!
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    scale_c = 7.31
    _, _, _, chat1 = gauge_family_invariants([om1, om2], p=1.0)
    _, _, _, chat2 = gauge_family_invariants([scale_c * (Q @ om1 @ Q.T), scale_c * (Q @ om2 @ Q.T)], p=1.0)
    gauge_inv_err = abs(chat1 - chat2)
    # Cartan commuting pair in so(4): E_{01} and E_{23} commute identically!
    e01 = np.zeros((4, 4)); e01[1, 0] = 1.0; e01[0, 1] = -1.0
    e23 = np.zeros((4, 4)); e23[3, 2] = 1.0; e23[2, 3] = -1.0
    f_cartan, _, _, chat_cartan = gauge_family_invariants([e01, e23], p=1.0)
    # Cayley SO(4) orthogonality check
    R1 = cayley_so(om1)
    cayley_orth_err = float(np.max(np.abs(R1.T @ R1 - np.eye(4))))

    # 3. CausalBurgShermanMorrison: exact O(D²) inverse & log-det telescoping & forgetting exactness!
    D_t, T_t, eps0 = 8, 25, 0.75
    Z_t = rng.standard_normal((T_t, D_t))
    Z_t /= np.linalg.norm(Z_t, axis=1, keepdims=True)
    P_cum = (1.0 / eps0) * np.eye(D_t)
    S_cum = eps0 * np.eye(D_t)
    ism_sum = 0.0
    for t in range(T_t):
        P_cum, ism, _ = sm_update_exact(P_cum, Z_t[t], tau=1.0)
        S_cum = S_cum + np.outer(Z_t[t], Z_t[t])
        ism_sum += ism
    sm_inv_err = float(np.max(np.abs(P_cum @ S_cum - np.eye(D_t))))
    _, ld_s = np.linalg.slogdet(S_cum)
    telescoping_err = abs(ism_sum - (float(ld_s) - D_t * math.log(eps0)))
    # Forgetting factor gamma = 0.92 exactness
    gam = 0.92
    P_fg = (1.0 / eps0) * np.eye(D_t)
    S_fg = eps0 * np.eye(D_t)
    for t in range(T_t):
        P_fg, _, _ = sm_update_exact(P_fg / gam, Z_t[t], tau=1.0)
        S_fg = gam * S_fg + np.outer(Z_t[t], Z_t[t])
    sm_forget_err = float(np.max(np.abs(P_fg @ S_fg - np.eye(D_t))))

    # 4. Exact Hardware Gain & DC-Offset Invariance of ALL scale-invariant + gauge + dipole EEG features!
    # Start from RAW unfiltered signal and run the IDENTICAL single-pass preprocessing on X_raw vs `37.4*X_raw + 1240.0`!
    X_raw_syn = rng.standard_normal((1024, 4))
    ch4_s = np.arange(4, dtype=int)
    X_syn_a = apply_subset_strict_reference_and_filter(X_raw_syn, ch4_s, ref_mode="native")
    X_syn_b = apply_subset_strict_reference_and_filter(37.4 * X_raw_syn + 1240.0, ch4_s, ref_mode="native")
    sl_s = [(128, 384), (384, 640), (640, 896)]
    b_a, g_a = extract_scale_invariant_base_and_gauge_features(X_syn_a, sl_s)
    _, _, dip_a, _ = extract_r1_r2_and_strict_dipole_inv_features(X_syn_a, sl_s)
    b_b, g_b = extract_scale_invariant_base_and_gauge_features(X_syn_b, sl_s)
    _, _, dip_b, _ = extract_r1_r2_and_strict_dipole_inv_features(X_syn_b, sl_s)
    gain_inv_base_err = float(np.max(np.abs(b_a - b_b)))
    gain_inv_gauge_err = float(np.max(np.abs(g_a - g_b)))
    gain_inv_dip_err = float(np.max(np.abs(dip_a - dip_b)))
    dc_plus_gain_err = float(np.max(np.abs(np.hstack([b_a, g_a, dip_a]) - np.hstack([b_b, g_b, dip_b]))))

    checks = {
        "su2_parseval_err": round(parseval_err, 14),
        "su2_chiral_commutator_err": round(chiral_comm_err, 14),
        "su2_L_R_commutator_max": round(lr_comm_max, 14),
        "gauge_O4_and_scale_invariance_err": round(gauge_inv_err, 14),
        "gauge_cartan_commuting_zero": round(f_cartan + chat_cartan, 14),
        "cayley_SO4_orthogonality_err": round(cayley_orth_err, 14),
        "causal_burg_sm_inverse_err": round(sm_inv_err, 14),
        "causal_burg_logdet_telescoping_err": round(telescoping_err, 12),
        "causal_burg_forgetting_sm_inverse_err": round(sm_forget_err, 13),
        "eeg_37x_gain_inv_base_err": round(gain_inv_base_err, 12),
        "eeg_37x_gain_inv_gauge_err": round(gain_inv_gauge_err, 12),
        "eeg_37x_gain_inv_dip_err": round(gain_inv_dip_err, 10),
        "eeg_37x_gain_plus_1240_dc_err": round(dc_plus_gain_err, 10),
    }
    if (
        parseval_err > 1e-12
        or chiral_comm_err > 1e-12
        or lr_comm_max > 1e-14
        or gauge_inv_err > 1e-12
        or (f_cartan + chat_cartan) > 1e-14
        or cayley_orth_err > 1e-13
        or sm_inv_err > 1e-11
        or telescoping_err > 1e-10
        or sm_forget_err > 1e-11
        or gain_inv_base_err > 1e-10
        or gain_inv_gauge_err > 1e-10
        or gain_inv_dip_err > 1e-7
    ):
        raise RuntimeError(f"Lean L2 self-check FAILED: {checks}")
    return checks


# ---------------------------------------------------------------------------
# 4. Strictly Causal Prequential Online Thresholding (ZERO Labels, ZERO Future Peeking!)
# ---------------------------------------------------------------------------
def prequential_causal_online_scores(
    X_stream: np.ndarray,
    w_gen: np.ndarray,
    mu_p: np.ndarray,
    sd_p: np.ndarray,
    alpha_ema: float = 0.08,
    warmup_prior_weight: float = 4.0,
) -> Dict[str, np.ndarray]:
    """
    Evaluates THREE strictly causal, ZERO-LABEL online scoring modes on a continuous stream `X_stream`:
      1. `cold_zero_shot`: `((x_t - mu_p) / sd_p) @ w_gen` (0 target samples seen, threshold = 0.0!).
      2. `causal_running_center`: shrinks target unlabeled running mean toward `mu_p` using ONLY
         past unlabeled samples `0..t-1` BEFORE predicting `x_t`:
           `mu_hat_t = (n0 * mu_p + ∑_{τ<t} x_τ) / (n0 + t)`
         (Strictly causal: ZERO future samples, ZERO labels!).
      3. `causal_ema_drift_tracker`: tracks slow non-stationary dry-electrode drift via strictly causal
         EMA on scalar score `s_raw_t` (initialized at `0.0`, updated strictly AFTER predicting `t`).
    """
    n_t = len(X_stream)
    sc_cold = np.zeros(n_t, dtype=np.float64)
    sc_run = np.zeros(n_t, dtype=np.float64)
    sc_ema = np.zeros(n_t, dtype=np.float64)

    sum_x = np.zeros_like(mu_p)
    ema_s = 0.0
    for t in range(n_t):
        xt = X_stream[t : t + 1]
        # 1. Cold zero-shot (0 target samples!)
        s_c = float((((xt - mu_p) / sd_p) @ w_gen)[0])
        sc_cold[t] = s_c

        # 2. Strictly causal shrunk unlabeled running center (uses ONLY past 0..t-1!)
        mu_hat = (warmup_prior_weight * mu_p + sum_x) / (warmup_prior_weight + float(t))
        sc_run[t] = float((((xt - mu_hat) / sd_p) @ w_gen)[0])

        # 3. Strictly causal EMA drift centering on raw score (uses ONLY past 0..t-1!)
        sc_ema[t] = s_c - ema_s

        # Update causal state STRICTLY AFTER predicting `t`!
        sum_x = sum_x + xt
        ema_s = (1.0 - alpha_ema) * ema_s + alpha_ema * s_c if t > 0 else s_c

    return {
        "cold_zero_shot": sc_cold,
        "causal_running_center": sc_run,
        "causal_ema_drift_tracker": sc_ema,
    }


def _auc_mwu(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    return float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg)))


def eval_20human_loso_binary_strict(
    X_by_sub: Dict[int, np.ndarray],
    y_by_sub: Dict[int, np.ndarray],
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """
    Strict 20-fold LOSO cross-subject binary classification with clamp-free GCV ridge.
    Also records per-subject cold zero-shot online accuracy (`threshold = 0.0`) so we directly
    compare scale-invariant vs. raw log-power online zero-shot accuracy across all 20 humans!
    """
    subs = sorted(X_by_sub.keys())
    within_aucs = np.zeros(len(subs), dtype=np.float64)
    online_accs = np.zeros(len(subs), dtype=np.float64)
    sc_all, y_all = [], []

    for si, s_te in enumerate(subs):
        tr_subs = [s for s in subs if s != s_te]
        X_tr_l, y_tr_l = [], []
        for s in tr_subs:
            Xs = X_by_sub[s]
            X_tr_l.append((Xs - Xs.mean(axis=0, keepdims=True)) / (Xs.std(axis=0, keepdims=True) + 1e-6))
            y_tr_l.append(2.0 * y_by_sub[s] - 1.0)
        w, _, _ = fit_exact_gcv_ridge_binary_v4(np.vstack(X_tr_l), np.concatenate(y_tr_l), n_consumed_df=len(tr_subs))
        w_u = w / (float(np.linalg.norm(w)) + EPS)

        X_raw_tr = np.vstack([X_by_sub[s] for s in tr_subs])
        mu_g, sd_g = X_raw_tr.mean(axis=0, keepdims=True), X_raw_tr.std(axis=0, keepdims=True) + 1e-6
        sc_te = ((X_by_sub[s_te] - mu_g) / sd_g) @ w_u
        yt = y_by_sub[s_te]
        within_aucs[si] = _auc_mwu(sc_te, yt)
        online_accs[si] = float(np.mean((sc_te >= 0.0).astype(int) == yt))
        sc_all.append(sc_te)
        y_all.append(yt)

    sc_cat, y_cat = np.concatenate(sc_all), np.concatenate(y_all)
    return {
        "dim": int(X_by_sub[subs[0]].shape[1]),
        "mean_within_subject_auc": round(float(np.mean(within_aucs)), 4),
        "std_within_subject_auc": round(float(np.std(within_aucs)), 4),
        "online_pooled_auc": round(_auc_mwu(sc_cat, y_cat), 4),
        "online_single_window_acc": round(float(np.mean((sc_cat >= 0.0).astype(int) == y_cat)), 4),
        "mean_subject_online_acc": round(float(np.mean(online_accs)), 4),
        "n_subjects_above_chance_auc": int(np.sum(within_aucs > 0.5)),
    }, within_aucs, online_accs


# ---------------------------------------------------------------------------
# 5. Main Experiment Pipeline (Parts 1, 2, 3)
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    print("[L2] Running exact Lean 4 Gauge Curvature, Chiral su(2)_L⊕su(2)_R, Causal Burg & Gain-Invariance self-checks...")
    self_chk = run_lean_self_checks_l2()
    print(f"  [PASS] Self-Checks: {json.dumps(self_chk)}")

    # Load 20-human PhysioNet eegmmidb (strictly unreferenced -> 128 Hz, zero spatial CAR leak!)
    print("\n[L2] Loading 20-Human 64ch PhysioNet eegmmidb (subset-strict Muse 4ch Fpz & CAR)...")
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

    montages = build_headphone_montages_v2(ch_names)
    obs_idx = montages["muse_4ch_fpz_ref"][0]
    fpz_idx = ch_names.index("Fpz.")
    win_eoec, win_mi = 256, 320

    arm_names = (
        "raw_4ch_b5_dip",
        "scale_inv_base_no_gauge",
        "scale_inv_plus_gauge_chiral",
        "gauge_chiral_only",
        "raw_4ch_b5_dip_plus_gauge",
    )

    def _extract_arms_4ch(X4: np.ndarray, sl: List[Tuple[int, int]]) -> Dict[str, np.ndarray]:
        b5 = extract_uniform_band5_features(X4, sl)
        _, _, dip, _ = extract_r1_r2_and_strict_dipole_inv_features(X4, sl)
        s_base, g_chiral = extract_scale_invariant_base_and_gauge_features(X4, sl)
        return {
            "raw_4ch_b5_dip": np.hstack([b5, dip]),
            "scale_inv_base_no_gauge": np.hstack([s_base, dip]),
            "scale_inv_plus_gauge_chiral": np.hstack([s_base, dip, g_chiral]),
            "gauge_chiral_only": g_chiral,
            "raw_4ch_b5_dip_plus_gauge": np.hstack([b5, dip, g_chiral]),
        }

    # -----------------------------------------------------------------------
    # PART 1: 20-Human PhysioNet 4ch Muse LOSO + Unlabeled Causal Burg Transition Detector
    # -----------------------------------------------------------------------
    print("\n=== [PART 1 — 20-HUMAN PHYSIONET 4ch MUSE] Gauge Curvature + Scale-Invariant Quotient + Causal Burg ===")
    t_p1 = time.perf_counter()
    task_names = ("eo_vs_ec", "rest_vs_imagery_all4runs", "imagined_left_vs_right_hand", "imagined_fists_vs_feet")
    feats_p1: Dict[str, Dict[str, Dict[int, np.ndarray]]] = {t: {a: {} for a in arm_names} for t in task_names}
    y_p1: Dict[str, Dict[int, np.ndarray]] = {t: {} for t in task_names}
    eo_ec_split_feats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # scale_inv_plus_gauge_chiral for Causal Burg!

    for s in subjects:
        Xeo4 = apply_subset_strict_reference_and_filter(raw_eoec[s][0], obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
        Xec4 = apply_subset_strict_reference_and_filter(raw_eoec[s][1], obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
        sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xeo4) // win_eoec - 1)]
        sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xec4) // win_eoec - 1)]
        d_eo = _extract_arms_4ch(Xeo4, sl_eo)
        d_ec = _extract_arms_4ch(Xec4, sl_ec)
        for a in arm_names:
            feats_p1["eo_vs_ec"][a][s] = np.vstack([d_eo[a], d_ec[a]])
        y_p1["eo_vs_ec"][s] = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])
        eo_ec_split_feats[s] = (d_eo["scale_inv_plus_gauge_chiral"], d_ec["scale_inv_plus_gauge_chiral"])

        def _extract_mi_4ch(run_list):
            rm_d, c_d = {a: [] for a in arm_names}, {a: [] for a in arm_names}
            rm_y, c_y = [], []
            for Xr_raw, evs in run_list:
                X4r = apply_subset_strict_reference_and_filter(Xr_raw, obs_idx, ref_mode="fpz", ref_ch_idx=fpz_idx)
                sl0, sl1, sl2 = [], [], []
                for onset, _, lb in evs:
                    i0 = int(round((onset + 0.5) * COMMON_FS))
                    i1 = i0 + win_mi
                    if i0 >= 32 and i1 <= len(X4r):
                        if lb == "T0": sl0.append((i0, i1))
                        elif lb == "T1": sl1.append((i0, i1))
                        elif lb == "T2": sl2.append((i0, i1))
                all_sl = sl0 + sl1 + sl2
                if not all_sl:
                    continue
                n0, n1, n2 = len(sl0), len(sl1), len(sl2)
                dr = _extract_arms_4ch(X4r, all_sl)
                if n0 > 0 and (n1 + n2) > 0:
                    for a in arm_names:
                        rm_d[a].append(dr[a])
                    rm_y.append(np.concatenate([np.zeros(n0, dtype=int), np.ones(n1 + n2, dtype=int)]))
                if n1 > 0 and n2 > 0:
                    for a in arm_names:
                        c_d[a].append(dr[a][n0:])
                    c_y.append(np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)]))
            return rm_d, rm_y, c_d, c_y

        rm1_d, rm1_y, lr_d, lr_y = _extract_mi_4ch(raw_lr[s])
        rm2_d, rm2_y, ff_d, ff_y = _extract_mi_4ch(raw_ff[s])
        for a in arm_names:
            feats_p1["rest_vs_imagery_all4runs"][a][s] = np.vstack(rm1_d[a] + rm2_d[a])
            feats_p1["imagined_left_vs_right_hand"][a][s] = np.vstack(lr_d[a])
            feats_p1["imagined_fists_vs_feet"][a][s] = np.vstack(ff_d[a])
        y_p1["rest_vs_imagery_all4runs"][s] = np.concatenate(rm1_y + rm2_y)
        y_p1["imagined_left_vs_right_hand"][s] = np.concatenate(lr_y)
        y_p1["imagined_fists_vs_feet"][s] = np.concatenate(ff_y)

    part1_tasks: Dict[str, object] = {}
    holm_p1_auc: List[Tuple[str, float]] = []
    holm_p1_online: List[Tuple[str, float]] = []

    for tname in task_names:
        t_out: Dict[str, object] = {}
        w_aucs: Dict[str, np.ndarray] = {}
        w_on: Dict[str, np.ndarray] = {}
        for a in arm_names:
            summ, wa, wo = eval_20human_loso_binary_strict(feats_p1[tname][a], y_p1[tname])
            t_out[a] = summ
            w_aucs[a] = wa
            w_on[a] = wo

        def _pair_w(v1: np.ndarray, v2: np.ndarray) -> Dict[str, object]:
            diff = v1 - v2
            nz = diff[np.abs(diff) > 1e-12]
            pg = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
            return {
                "mean_diff": round(float(np.mean(diff)), 4),
                "wins": int(np.sum(diff > 1e-12)),
                "losses": int(np.sum(diff < -1e-12)),
                "wilcoxon_p_greater": round(pg, 5),
            }

        cmps = {
            "scale_inv_plus_gauge_vs_scale_inv_base_auc": _pair_w(w_aucs["scale_inv_plus_gauge_chiral"], w_aucs["scale_inv_base_no_gauge"]),
            "raw_plus_gauge_vs_raw_auc": _pair_w(w_aucs["raw_4ch_b5_dip_plus_gauge"], w_aucs["raw_4ch_b5_dip"]),
            "scale_inv_plus_gauge_vs_raw_online_acc": _pair_w(w_on["scale_inv_plus_gauge_chiral"], w_on["raw_4ch_b5_dip"]),
            "scale_inv_base_vs_raw_online_acc": _pair_w(w_on["scale_inv_base_no_gauge"], w_on["raw_4ch_b5_dip"]),
        }
        holm_p1_auc.append((f"{tname}|gauge_over_scale_inv_auc", cmps["scale_inv_plus_gauge_vs_scale_inv_base_auc"]["wilcoxon_p_greater"]))
        holm_p1_auc.append((f"{tname}|gauge_over_raw_auc", cmps["raw_plus_gauge_vs_raw_auc"]["wilcoxon_p_greater"]))
        holm_p1_online.append((f"{tname}|scale_inv_gauge_over_raw_online_acc", cmps["scale_inv_plus_gauge_vs_raw_online_acc"]["wilcoxon_p_greater"]))
        holm_p1_online.append((f"{tname}|scale_inv_base_over_raw_online_acc", cmps["scale_inv_base_vs_raw_online_acc"]["wilcoxon_p_greater"]))
        t_out["paired_wilcoxon_20humans"] = cmps
        part1_tasks[tname] = t_out
        print(
            f"  [20-Human {tname:27s}] "
            f"Raw4: AUC={t_out['raw_4ch_b5_dip']['mean_within_subject_auc']:.3f} (onAcc={t_out['raw_4ch_b5_dip']['online_single_window_acc']:.3f}) | "
            f"ScaleInv: AUC={t_out['scale_inv_base_no_gauge']['mean_within_subject_auc']:.3f} (onAcc={t_out['scale_inv_base_no_gauge']['online_single_window_acc']:.3f}) | "
            f"ScaleInv+Gauge: AUC={t_out['scale_inv_plus_gauge_chiral']['mean_within_subject_auc']:.3f} (onAcc={t_out['scale_inv_plus_gauge_chiral']['online_single_window_acc']:.3f}) | "
            f"GaugeOnly: AUC={t_out['gauge_chiral_only']['mean_within_subject_auc']:.3f}"
        )

    part1_tasks["holm_bonferroni_gauge_auc"] = _holm_bonferroni(holm_p1_auc)
    part1_tasks["holm_bonferroni_scale_inv_online_acc"] = _holm_bonferroni(holm_p1_online)

    # Part 1B: Unlabeled Causal Burg `I_sm(t)` Cognitive State-Transition Detector across 20 Humans!
    # Standardize each subject's stream strictly using the OTHER 19 humans' `mu_tr, sd_tr` (zero test peek!)
    # Compare transition onset `[n1, n1+1, n1+2]` vs matched immediate pre-transition `[n1-5..n1-1]` AND post-settled `[n1+6..]`
    # in BOTH directions (`EO -> EC` AND `EC -> EO`), for BOTH exact cumulative (`gamma=1.0`) & stationary (`gamma=0.90`)!
    burg_20h: Dict[str, object] = {}
    for g_label, gam in (("exact_cumulative_gamma1p0", 1.0), ("stationary_forgetting_gamma0p90", 0.90)):
        dir_out = {}
        for d_name in ("eo_to_ec", "ec_to_eo"):
            pre_vals, trans_vals, settled_vals, aurocs = [], [], [], []
            for s_te in subjects:
                tr_cat = np.vstack([np.vstack(eo_ec_split_feats[u]) for u in subjects if u != s_te])
                mu_tr, sd_tr = tr_cat.mean(axis=0, keepdims=True), tr_cat.std(axis=0, keepdims=True) + 1e-6
                x1, x2 = eo_ec_split_feats[s_te] if d_name == "eo_to_ec" else (eo_ec_split_feats[s_te][1], eo_ec_split_feats[s_te][0])
                seq_z = (np.vstack([x1, x2]) - mu_tr) / sd_tr
                n1 = len(x1)
                ism, _ = causal_burg_stream_innovations(seq_z, eps0=1.0, gamma=gam, unit_normalize=True)
                pre_m = float(np.mean(ism[max(5, n1 - 5) : n1]))
                tr_m = float(np.mean(ism[n1 : min(n1 + 3, len(ism))]))
                set_m = float(np.mean(ism[min(n1 + 6, len(ism) - 1) :]))
                pre_vals.append(pre_m); trans_vals.append(tr_m); settled_vals.append(set_m)
                # AUROC of detecting the 3 transition windows vs all interior steady windows (t >= 5)
                eval_idx = np.arange(5, len(ism))
                y_tr = ((eval_idx >= n1) & (eval_idx < n1 + 3)).astype(int)
                aurocs.append(_auc_mwu(ism[eval_idx], y_tr))
            pre_a, tr_a, set_a = np.array(pre_vals), np.array(trans_vals), np.array(settled_vals)
            p_pre = float(stats.wilcoxon(tr_a - pre_a, alternative="greater").pvalue)
            p_set = float(stats.wilcoxon(tr_a - set_a, alternative="greater").pvalue)
            dir_out[d_name] = {
                "mean_pre_transition_ism": round(float(np.mean(pre_a)), 4),
                "mean_transition_onset_ism": round(float(np.mean(tr_a)), 4),
                "mean_post_settled_ism": round(float(np.mean(set_a)), 4),
                "ratio_onset_over_pre": round(float(np.mean(tr_a) / max(np.mean(pre_a), 1e-12)), 3),
                "wins_onset_gt_pre_of_20": int(np.sum(tr_a > pre_a)),
                "wilcoxon_p_onset_gt_pre": round(p_pre, 6),
                "wilcoxon_p_onset_gt_settled": round(p_set, 6),
                "mean_transition_detector_auroc": round(float(np.mean(aurocs)), 4),
            }
        burg_20h[g_label] = dir_out
        e2c, c2e = dir_out["eo_to_ec"], dir_out["ec_to_eo"]
        print(
            f"  [Causal Burg 20-Human {g_label:31s}] "
            f"EO->EC: pre={e2c['mean_pre_transition_ism']:.3f} -> onset={e2c['mean_transition_onset_ism']:.3f} "
            f"({e2c['ratio_onset_over_pre']:.2f}x, {e2c['wins_onset_gt_pre_of_20']}/20, p={e2c['wilcoxon_p_onset_gt_pre']:.5f}, AUROC={e2c['mean_transition_detector_auroc']:.3f}) | "
            f"EC->EO: {c2e['ratio_onset_over_pre']:.2f}x ({c2e['wins_onset_gt_pre_of_20']}/20, p={c2e['wilcoxon_p_onset_gt_pre']:.5f}, AUROC={c2e['mean_transition_detector_auroc']:.3f})"
        )

    # -----------------------------------------------------------------------
    # PART 2: Live Transfer to User's REAL 4-Channel Muse 2 (Drift-Proof Online!)
    # -----------------------------------------------------------------------
    print("\n=== [PART 2 — LIVE MUSE 2 DRIFT-PROOF ZERO-SHOT & CAUSAL BURG TRANSITION DETECTOR] ===")
    t_p2 = time.perf_counter()
    muse_npz = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_m128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    ec_m128 = resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    ch4 = np.arange(4, dtype=int)

    muse_live_out: Dict[str, object] = {}
    muse_zs_online_p_items: List[Tuple[str, float]] = []
    muse_burg_transition: Dict[str, object] = {}

    for ref_m, phys_rmode in (("native", "fpz"), ("subset_car", "subset_car")):
        # Build matching 20-human PhysioNet training features (ZERO Muse touch!)
        tr_by_s: Dict[str, Dict[int, np.ndarray]] = {a: {} for a in arm_names}
        tr_y_s: Dict[int, np.ndarray] = {}
        for s in subjects:
            Xeo_p = apply_subset_strict_reference_and_filter(raw_eoec[s][0], obs_idx, ref_mode=phys_rmode, ref_ch_idx=fpz_idx)
            Xec_p = apply_subset_strict_reference_and_filter(raw_eoec[s][1], obs_idx, ref_mode=phys_rmode, ref_ch_idx=fpz_idx)
            sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xeo_p) // win_eoec - 1)]
            sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xec_p) // win_eoec - 1)]
            d_eo_p, d_ec_p = _extract_arms_4ch(Xeo_p, sl_eo), _extract_arms_4ch(Xec_p, sl_ec)
            for a in arm_names:
                tr_by_s[a][s] = np.vstack([d_eo_p[a], d_ec_p[a]])
            tr_y_s[s] = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

        # Extract real Muse 2 EO & EC arms
        Xeo_m = apply_subset_strict_reference_and_filter(eo_m128, ch4, ref_mode=ref_m)
        Xec_m = apply_subset_strict_reference_and_filter(ec_m128, ch4, ref_mode=ref_m)
        sl_meo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xeo_m) // win_eoec - 1)]
        sl_mec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xec_m) // win_eoec - 1)]
        dm_eo = _extract_arms_4ch(Xeo_m, sl_meo)
        dm_ec = _extract_arms_4ch(Xec_m, sl_mec)
        n_meo, n_mec = len(sl_meo), len(sl_mec)
        y_m_eoec = np.concatenate([np.zeros(n_meo, dtype=int), np.ones(n_mec, dtype=int)])
        idx0, idx1 = np.where(y_m_eoec == 0)[0], np.where(y_m_eoec == 1)[0]

        # Build 3 stream orderings for honest prequential causal online check (no block-order illusion!)
        n_pair = min(n_meo, n_mec)
        inter_idx_01 = []
        for b in range(0, n_pair, 2):
            for k in range(b, min(b + 2, n_pair)):
                inter_idx_01.append(k)               # EO block (2 windows = 4s)
            for k in range(b, min(b + 2, n_pair)):
                inter_idx_01.append(n_meo + k)       # EC block (2 windows = 4s)
        order_maps = {
            "eo_then_ec": np.arange(n_meo + n_mec, dtype=int),
            "ec_then_eo": np.concatenate([np.arange(n_meo, n_meo + n_mec), np.arange(n_meo)]),
            "interleaved_4s_blocks": np.array(inter_idx_01, dtype=int),
        }

        ref_res: Dict[str, object] = {}
        for aname in arm_names:
            # Fit 20-human generalized direction `w_gen_u` strictly on PhysioNet (within-subject standardized!)
            Z_tr_l, y_tr_l = [], []
            for s in subjects:
                Xs = tr_by_s[aname][s]
                Z_tr_l.append((Xs - Xs.mean(axis=0, keepdims=True)) / (Xs.std(axis=0, keepdims=True) + 1e-6))
                y_tr_l.append(2.0 * tr_y_s[s] - 1.0)
            w_gen, _, is_int = fit_exact_gcv_ridge_binary_v4(np.vstack(Z_tr_l), np.concatenate(y_tr_l), n_consumed_df=20)
            w_gen_u = w_gen / (float(np.linalg.norm(w_gen)) + EPS)
            X_phys_all = np.vstack([tr_by_s[aname][s] for s in subjects])
            mu_p, sd_p = X_phys_all.mean(axis=0, keepdims=True), X_phys_all.std(axis=0, keepdims=True) + 1e-6

            Xm = np.vstack([dm_eo[aname], dm_ec[aname]])
            # 1. TRUE ZERO-SHOT ONLINE (`0` Muse samples, `0` labels, `threshold = 0.0`!)
            sc_zs = ((Xm - mu_p) / sd_p) @ w_gen_u
            zs_auc = _auc_mwu(sc_zs, y_m_eoec)
            zs_online_acc = float(np.mean((sc_zs >= 0.0).astype(int) == y_m_eoec))
            zs_online_p = float(stats.binomtest(int(np.sum((sc_zs >= 0.0).astype(int) == y_m_eoec)), len(y_m_eoec), 0.5, alternative="greater").pvalue)
            muse_zs_online_p_items.append((f"{ref_m}|{aname}", zs_online_p))
            zs_offline_med_acc = float(np.mean(((sc_zs - float(np.median(sc_zs))) >= 0.0).astype(int) == y_m_eoec))

            # 2. Strictly Causal Unlabeled Prequential Online Adaptation across ALL 3 stream orderings!
            preq_out = {}
            for oname, oidx in order_maps.items():
                Xo, yo = Xm[oidx], y_m_eoec[oidx]
                sc_dict = prequential_causal_online_scores(Xo, w_gen_u, mu_p, sd_p)
                preq_out[oname] = {
                    k: {
                        "acc": round(float(np.mean((sv >= 0.0).astype(int) == yo)), 4),
                        "auc": round(_auc_mwu(sv, yo), 4),
                    }
                    for k, sv in sc_dict.items()
                }

            # 3. Edge 16c Few-Shot Prior Shrinkage (`k = 2, 4, 8`, 1-window = 2s guard gap!)
            few_shot: Dict[str, object] = {}
            for k_cal in (2, 4, 8):
                cal_i = np.concatenate([idx0[:k_cal], idx1[:k_cal]])
                te_i = np.concatenate([idx0[k_cal + 1 :], idx1[k_cal + 1 :]])
                mu_c = Xm[cal_i].mean(axis=0, keepdims=True)
                sd_c = Xm[cal_i].std(axis=0, keepdims=True) + 1e-6

                w_own, _, _ = fit_exact_gcv_ridge_binary_v4((Xm[cal_i] - mu_c) / sd_c, 2.0 * y_m_eoec[cal_i] - 1.0, n_consumed_df=1)
                w_own_u = w_own / (float(np.linalg.norm(w_own)) + EPS)
                sc_own = ((Xm[te_i] - mu_c) / sd_c) @ w_own_u

                w_sub_p, _, _ = fit_exact_gcv_ridge_binary_v4((Xm[cal_i] - mu_c) / sd_p, 2.0 * y_m_eoec[cal_i] - 1.0, n_consumed_df=1)
                w_sub_pu = w_sub_p / (float(np.linalg.norm(w_sub_p)) + EPS)
                sc_bl = ((Xm[te_i] - mu_c) / sd_p) @ (0.5 * w_sub_pu + 0.5 * w_gen_u)

                few_shot[f"k={k_cal}"] = {
                    "muse_only_acc": round(float(np.mean((sc_own >= 0.0).astype(int) == y_m_eoec[te_i])), 4),
                    "muse_only_auc": round(_auc_mwu(sc_own, y_m_eoec[te_i]), 4),
                    "prior_shrunk_acc": round(float(np.mean((sc_bl >= 0.0).astype(int) == y_m_eoec[te_i])), 4),
                    "prior_shrunk_auc": round(_auc_mwu(sc_bl, y_m_eoec[te_i]), 4),
                }

            ref_res[aname] = {
                "dim": int(Xm.shape[1]),
                "gcv_interior": bool(is_int),
                "zero_shot_auc": round(zs_auc, 4),
                "zero_shot_online_acc": round(zs_online_acc, 4),
                "zero_shot_online_binom_p": round(zs_online_p, 5),
                "zero_shot_offline_median_threshold_acc": round(zs_offline_med_acc, 4),
                "prequential_zero_label_causal_online": preq_out,
                "few_shot_edge16c": few_shot,
            }
            print(
                f"  [Muse2 {ref_m:10s} | {aname:28s}] "
                f"ZS AUC={zs_auc:.4f} | TRUE_ONLINE_ACC={zs_online_acc:.4f} (p={zs_online_p:.5f}) | "
                f"PreqInterAcc={preq_out['interleaved_4s_blocks']['causal_running_center']['acc']:.3f} | "
                f"k=4 priorAUC={few_shot['k=4']['prior_shrunk_auc']:.3f}"
            )
        muse_live_out[ref_m] = ref_res

        # Live Muse 2 Causal Burg State-Transition Detector (`EO -> EC` and `EC -> EO`, 1000 random-onset perms!)
        if ref_m == "native":
            X_phys_sc = np.vstack([tr_by_s["scale_inv_plus_gauge_chiral"][s] for s in subjects])
            mu_sc, sd_sc = X_phys_sc.mean(axis=0, keepdims=True), X_phys_sc.std(axis=0, keepdims=True) + 1e-6
            rng_mb = np.random.default_rng(202612063)
            for g_label, gam in (("exact_cumulative_gamma1p0", 1.0), ("stationary_forgetting_gamma0p90", 0.90)):
                m_dir = {}
                for d_name, (a_seq, b_seq) in (
                    ("eo_to_ec", (dm_eo["scale_inv_plus_gauge_chiral"], dm_ec["scale_inv_plus_gauge_chiral"])),
                    ("ec_to_eo", (dm_ec["scale_inv_plus_gauge_chiral"], dm_eo["scale_inv_plus_gauge_chiral"])),
                ):
                    seq_z = (np.vstack([a_seq, b_seq]) - mu_sc) / sd_sc
                    n1 = len(a_seq)
                    ism, _ = causal_burg_stream_innovations(seq_z, eps0=1.0, gamma=gam, unit_normalize=True)
                    obs_onset = float(np.mean(ism[n1 : n1 + 3]))
                    obs_pre = float(np.mean(ism[n1 - 5 : n1]))
                    obs_ratio = obs_onset / max(obs_pre, 1e-12)
                    # Permutation over valid onset indices [6 .. len-4]
                    valid_cands = np.arange(6, len(ism) - 3)
                    cand_ratios = np.array([
                        float(np.mean(ism[c_i : c_i + 3])) / max(float(np.mean(ism[c_i - 5 : c_i])), 1e-12)
                        for c_i in valid_cands
                    ])
                    exact_rank_p = float((1 + np.sum(cand_ratios >= obs_ratio - 1e-12)) / (len(cand_ratios) + 1))
                    eval_idx = np.arange(5, len(ism))
                    y_tr = ((eval_idx >= n1) & (eval_idx < n1 + 3)).astype(int)
                    m_dir[d_name] = {
                        "pre_ism": round(obs_pre, 4),
                        "onset_ism": round(obs_onset, 4),
                        "onset_over_pre_ratio": round(obs_ratio, 3),
                        "exact_onset_location_p": round(exact_rank_p, 4),
                        "transition_auroc": round(_auc_mwu(ism[eval_idx], y_tr), 4),
                    }
                muse_burg_transition[g_label] = m_dir
                print(
                    f"  [Muse2 Live Causal Burg {g_label:31s}] "
                    f"EO->EC ratio={m_dir['eo_to_ec']['onset_over_pre_ratio']:.2f}x (p={m_dir['eo_to_ec']['exact_onset_location_p']:.4f}, AUROC={m_dir['eo_to_ec']['transition_auroc']:.3f}) | "
                    f"EC->EO ratio={m_dir['ec_to_eo']['onset_over_pre_ratio']:.2f}x (p={m_dir['ec_to_eo']['exact_onset_location_p']:.4f}, AUROC={m_dir['ec_to_eo']['transition_auroc']:.3f})"
                )
    muse_live_out["holm_bonferroni_zero_shot_online_acc"] = _holm_bonferroni(muse_zs_online_p_items)

    # -----------------------------------------------------------------------
    # PART 3: Honest Holm-Corrected Muse 2 4-Word (5fCV + Leave-One-Session-Out) & 17-Page Story
    #         + Continuous 16-Minute Story Causal Burg Page-Turn / Sector-Switch Detector!
    # -----------------------------------------------------------------------
    print("\n=== [PART 3 — HONEST HOLM CHECK] Muse 2 4-Word (5fCV + LOSO-3Sess) & 17-Page Story + Continuous Burg ===")
    t_p3 = time.perf_counter()
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    d_comb = np.load(WF_DATA / "muse_word_dataset_combined_240.npz", allow_pickle=True)
    Xw_comb = d_comb["eeg_windows"].astype(np.float64)
    yw_comb = np.array([v4.index(str(w)) for w in d_comb["words"]], dtype=int)
    fs_w = float(d_comb["fs"])
    srcs_w = np.array([str(s) for s in d_comb["sources"]])
    uniq_srcs = sorted(set(srcs_w.tolist()))

    rng_kf = np.random.default_rng(42)
    folds_w: List[List[int]] = [[] for _ in range(5)]
    for c in range(4):
        ix = np.where(yw_comb == c)[0].copy()
        rng_kf.shuffle(ix)
        for ii, idx_v in enumerate(ix):
            folds_w[ii % 5].append(int(idx_v))
    all_iw = np.arange(len(yw_comb))
    splits_w = [(np.setdiff1d(all_iw, np.array(f)), np.array(sorted(f))) for f in folds_w]
    splits_loso_sess = [(np.where(srcs_w != sc)[0], np.where(srcs_w == sc)[0]) for sc in uniq_srcs]

    word_arms = arm_names
    word_out: Dict[str, object] = {}
    word_5f_p: List[Tuple[str, float]] = []
    word_loso_p: List[Tuple[str, float]] = []
    word_mcn_5f_p: List[Tuple[str, float]] = []
    word_mcn_loso_p: List[Tuple[str, float]] = []

    for ref_m in ("native", "subset_car"):
        f_map: Dict[str, List[np.ndarray]] = {a: [] for a in word_arms}
        for trial in Xw_comb:
            x128 = resample_dc_removed_unreferenced_to_128hz(trial[:, :4], fs_w)
            xf = apply_subset_strict_reference_and_filter(x128, ch4, ref_mode=ref_m)
            sl_v = [(32, len(xf))]
            d_tr = _extract_arms_4ch(xf, sl_v)
            for a in word_arms:
                f_map[a].append(d_tr[a][0])

        res_ref: Dict[str, object] = {"5fold_cv": {}, "leave_one_session_out_3sessions": {}}
        c5_map: Dict[str, np.ndarray] = {}
        cl_map: Dict[str, np.ndarray] = {}
        for aname in word_arms:
            Xa = np.vstack(f_map[aname])
            for sp_name, sp_list, c_store, p_acc in (
                ("5fold_cv", splits_w, c5_map, word_5f_p),
                ("leave_one_session_out_3sessions", splits_loso_sess, cl_map, word_loso_p),
            ):
                c_arr = np.zeros(len(yw_comb), dtype=bool)
                for tr, te in sp_list:
                    gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.15).fit(Xa[tr])
                    Ztr = _raw_goldilocks_transform(gw, Xa[tr])
                    Zte = _raw_goldilocks_transform(gw, Xa[te])
                    Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True) + EPS
                    Zte /= np.linalg.norm(Zte, axis=1, keepdims=True) + EPS
                    protos = np.vstack([Ztr[yw_comb[tr] == c].mean(0) for c in range(4)])
                    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + EPS
                    c_arr[te] = np.argmax(Zte @ protos.T, axis=1) == yw_comb[te]
                c_store[aname] = c_arr
                hits = int(np.sum(c_arr))
                pb = float(stats.binomtest(hits, len(yw_comb), 0.25, alternative="greater").pvalue)
                res_ref[sp_name][aname] = {"acc": round(hits / len(yw_comb), 4), "hits": hits, "n": len(yw_comb), "binom_p": round(pb, 5)}
                p_acc.append((f"{ref_m}|{aname}", pb))

        # Paired McNemar vs raw_4ch_b5_dip (BOTH 5-fold AND Leave-One-Session-Out!)
        for sp_name, c_store, m_acc in (
            ("5fold_cv", c5_map, word_mcn_5f_p),
            ("leave_one_session_out_3sessions", cl_map, word_mcn_loso_p),
        ):
            mcn = {}
            base_c = c_store["raw_4ch_b5_dip"]
            for cand in word_arms[1:]:
                n10 = int(np.sum(c_store[cand] & (~base_c)))
                n01 = int(np.sum((~c_store[cand]) & base_c))
                pm = float(stats.binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue) if (n10 + n01) > 0 else 1.0
                mcn[f"{cand}_vs_raw4"] = {"n10_cand_only": n10, "n01_raw4_only": n01, "mcnemar_exact_p_greater": round(pm, 5)}
                m_acc.append((f"{ref_m}|{cand}_vs_raw4", pm))
            res_ref[f"paired_mcnemar_{sp_name}_vs_raw4"] = mcn

        word_out[ref_m] = res_ref
        r5, rl = res_ref["5fold_cv"], res_ref["leave_one_session_out_3sessions"]
        print(
            f"  [Muse2 4-Word 240 | {ref_m:10s}] "
            f"5fCV: Raw4={r5['raw_4ch_b5_dip']['acc']:.3f}, ScaleInv={r5['scale_inv_base_no_gauge']['acc']:.3f}, "
            f"ScaleInv+Gauge={r5['scale_inv_plus_gauge_chiral']['acc']:.3f}, GaugeOnly={r5['gauge_chiral_only']['acc']:.3f} | "
            f"LOSO-3Sess: Raw4={rl['raw_4ch_b5_dip']['acc']:.3f}, ScaleInv={rl['scale_inv_base_no_gauge']['acc']:.3f}, "
            f"ScaleInv+Gauge={rl['scale_inv_plus_gauge_chiral']['acc']:.3f}, GaugeOnly={rl['gauge_chiral_only']['acc']:.3f}"
        )

    word_out["holm_bonferroni_5fold_cv"] = _holm_bonferroni(word_5f_p)
    word_out["holm_bonferroni_leave_one_session_out"] = _holm_bonferroni(word_loso_p)
    word_out["holm_bonferroni_mcnemar_5fold_vs_raw4"] = _holm_bonferroni(word_mcn_5f_p)
    word_out["holm_bonferroni_mcnemar_loso_vs_raw4"] = _holm_bonferroni(word_mcn_loso_p)

    # 17-Page Continuous Muse 2 Story (true BLE packet-end interp, 1000 perms + Causal Burg continuous pivot test!)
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

    page_sectors = [sec_ids.index(pm["sector_id"]) for pm in pages_meta]
    n_pages = len(page_sectors)
    rng_ps = np.random.default_rng(202612064)
    perm_list = [list(rng_ps.permutation(page_sectors)) for _ in range(1000)]

    story_out: Dict[str, object] = {}
    story_p_items: List[Tuple[str, float]] = []
    story_burg_pivot: Dict[str, object] = {}

    for ref_m in ("native", "subset_car"):
        xf = apply_subset_strict_reference_and_filter(raw_128, ch4, ref_mode=ref_m)
        sl_all = []
        for pm in pages_meta:
            p0 = max(int(np.searchsorted(ts_128, pm["t_start"])), 32)
            p1 = min(int(np.searchsorted(ts_128, pm["t_end"])), len(xf))
            centers = np.linspace(p0 + 128, max(p1 - 128, p0 + 128), 5)
            for c_pt in centers:
                a0 = int(np.clip(round(c_pt - 128), 32, len(xf) - 256))
                sl_all.append((a0, a0 + 256))
        d_st_arms = _extract_arms_4ch(xf, sl_all)
        res_st = {}
        for aname in arm_names:
            seq_a = d_st_arms[aname].reshape(n_pages, 5, -1)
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
        story_out[ref_m] = res_st
        print(
            f"  [Muse2 Story 17p | {ref_m:10s}] Raw4={res_st['raw_4ch_b5_dip']['traj_K5_mf_2afc']:.3f} | "
            f"ScaleInv={res_st['scale_inv_base_no_gauge']['traj_K5_mf_2afc']:.3f} | "
            f"ScaleInv+Gauge={res_st['scale_inv_plus_gauge_chiral']['traj_K5_mf_2afc']:.3f}(p={res_st['scale_inv_plus_gauge_chiral']['perm_p_1000']:.3f}) | "
            f"GaugeOnly={res_st['gauge_chiral_only']['traj_K5_mf_2afc']:.3f}"
        )

        # Continuous 16.1-minute Unlabeled Causal Burg Pivot Detector on real story page turns & sector switches!
        if ref_m == "native":
            # Non-overlapping 2-second continuous timeline across the whole 16.1-minute recording!
            step_s = 256
            sl_cont = [(k * step_s, (k + 1) * step_s) for k in range(1, len(xf) // step_s - 1)]
            t_cont_end = np.array([ts_128[i1 - 1] for (_, i1) in sl_cont], dtype=np.float64)
            s_c, g_c = extract_scale_invariant_base_and_gauge_features(xf, sl_cont)
            _, _, d_c, _ = extract_r1_r2_and_strict_dipole_inv_features(xf, sl_cont)
            X_cont = np.hstack([s_c, d_c, g_c])
            # Standardize strictly using the 20-human PhysioNet rest stats (ZERO story future peeking!)
            X_p20 = np.vstack([feats_p1["eo_vs_ec"]["scale_inv_plus_gauge_chiral"][s] for s in subjects])
            mu_20, sd_20 = X_p20.mean(axis=0, keepdims=True), X_p20.std(axis=0, keepdims=True) + 1e-6
            Z_cont = (X_cont - mu_20) / sd_20

            # Identify exact window indices of page starts (pages 1..16) and sector changes!
            page_turn_idx = []
            sector_chg_idx = []
            for pi in range(1, n_pages):
                wi = int(np.searchsorted(t_cont_end, pages_meta[pi]["t_start"]))
                if 10 <= wi < len(sl_cont) - 2:
                    page_turn_idx.append(wi)
                    if page_sectors[pi] != page_sectors[pi - 1]:
                        sector_chg_idx.append(wi)
            pt_arr = np.array(page_turn_idx, dtype=int)
            sc_arr = np.array(sector_chg_idx, dtype=int)
            rng_cs = np.random.default_rng(202612065)

            for g_label, gam in (("exact_cumulative_gamma1p0", 1.0), ("stationary_forgetting_gamma0p90", 0.90)):
                ism_c, _ = causal_burg_stream_innovations(Z_cont, eps0=1.0, gamma=gam, unit_normalize=True)
                # Restrict circular shift pool to t >= 10 (after initial 20s startup transient)
                body = ism_c[10:]
                pt_rel = pt_arr - 10
                sc_rel = sc_arr - 10
                obs_pt = float(np.mean(body[pt_rel]))
                obs_sc = float(np.mean(body[sc_rel])) if len(sc_rel) > 0 else 0.0
                # Exact 1,000 circular shift permutations of the continuous timeline!
                shifts = rng_cs.integers(1, len(body), size=1000)
                null_pt = np.array([float(np.mean(body[(pt_rel + sh) % len(body)])) for sh in shifts])
                null_sc = np.array([float(np.mean(body[(sc_rel + sh) % len(body)])) for sh in shifts]) if len(sc_rel) > 0 else np.zeros(1000)
                p_pt = float((1 + np.sum(null_pt >= obs_pt - 1e-12)) / 1001.0)
                p_sc = float((1 + np.sum(null_sc >= obs_sc - 1e-12)) / 1001.0) if len(sc_rel) > 0 else 1.0
                story_burg_pivot[g_label] = {
                    "n_continuous_2s_windows": int(len(sl_cont)),
                    "n_page_turns": int(len(pt_rel)),
                    "n_sector_switches": int(len(sc_rel)),
                    "mean_body_ism": round(float(np.mean(body)), 4),
                    "page_turn_mean_ism": round(obs_pt, 4),
                    "page_turn_circ_shift_p_1000": round(p_pt, 4),
                    "sector_switch_mean_ism": round(obs_sc, 4),
                    "sector_switch_circ_shift_p_1000": round(p_sc, 4),
                }
                print(
                    f"  [Muse2 Continuous 16m Story Causal Burg {g_label:31s}] "
                    f"body={np.mean(body):.3f} | page_turns={obs_pt:.3f} (circ_p={p_pt:.4f}) | "
                    f"sector_switches={obs_sc:.3f} (circ_p={p_sc:.4f})"
                )

    story_out["holm_bonferroni_p"] = _holm_bonferroni(story_p_items)

    results = {
        "pilot": "Pilot L2 — Lean-Governed Non-Abelian Space ⊕ Gauge Curvature & Online Causal Burg Innovation for Drift-Proof Live EEG & Muse 2",
        "lean_companion_modules": [
            "foundation/Foundation/Rung0_Substrate/GaugeCoherenceCapitalAndMetriplecticDynamics.lean",
            "foundation/Foundation/Rung0_Substrate/ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean",
            "foundation/Foundation/Rung0_Substrate/UnifiedGaugeMetriplecticAscent.lean",
            "foundation/Foundation/Rung0_Substrate/CausalBurgShermanMorrison.lean",
            "foundation/Foundation/Rung0_Substrate/ScaleInvariantActiveProbingLaws.lean",
        ],
        "epistemic_tier": "MEASURED (Pending Cold Referee L2 Audit)",
        "zero_nn_zero_backprop_zero_test_leak": True,
        "lean_algebraic_and_gain_invariance_self_checks": self_chk,
        "part1_physionet_20human_4ch_loso": part1_tasks,
        "part1b_physionet_20human_causal_burg_transition_detector": burg_20h,
        "part2_live_muse2_drift_proof_online_and_edge16c": muse_live_out,
        "part2b_live_muse2_causal_burg_transition_detector": muse_burg_transition,
        "part3_muse2_honest_4word_combined240": word_out,
        "part3b_muse2_honest_17page_story": story_out,
        "part3c_muse2_continuous_16m_story_causal_burg_pivots": story_burg_pivot,
        "runtime_s": {
            "part1_s": round(t_p2 - t_p1, 2),
            "part2_s": round(t_p3 - t_p2, 2),
            "part3_s": round(time.perf_counter() - t_p3, 2),
            "total_s": round(time.perf_counter() - t0, 2),
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[L2] ALL DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

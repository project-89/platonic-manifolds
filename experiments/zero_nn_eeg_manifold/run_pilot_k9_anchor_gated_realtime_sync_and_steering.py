"""
Pilot K9 (R2 Remediated) — Real-Time Anchor-Gated Brain <-> Living Mind Manifold Sync
& Closed-Loop Fiber-Gauge Steering (`Edge 25`: `ZeroNNAnchorGatedRealtimeSyncLaws.lean`, commit `e41b37b39`).

Core Philosophy: "No AI, No Neural Networks, All Physics / Math / Geometry."
- ZERO neural networks, ZERO backpropagation, ZERO SGD, ZERO `MKN-4` (generator OR evaluator),
  ZERO retired `CGAT`, ZERO bare `assert`, ZERO test-set leakage, ZERO host-path literals.
- **ALWAYS A LIVING LATTICE (`dK/dt != 0`):** Explicitly tests Anchor-Gated Dual-Timescale
  canonical `Foundation.Rung0.clrDrift` (`Edge 25a`) against Ungated Fast-EMA `CLR` (K8 baseline,
  which suffered heavy AUC collapse over 56s sustained single-state dwells) and Static Frozen
  alignment (`dK/dt = 0`), with fail-closed isotropic white-noise pruning verification in BOTH
  Part A (`N(0, I_D)`) and Part C1 (`N(0, I_16)`).

Five End-to-End Experimental Gates Mapped 1-for-1 to Kernel-Checked Lean `Edge 25a–25d`:
  - **Part 0 (`Edge 25a–25d` Startup Gate):** Exact numerical verification of every Lean Edge 25
    theorem conjunct (`< 1e-12` algebraic, `< 1e-7` FD covariance derivative), including pure
    unanchored `gate ≡ False` preservation and `Edge 25d` `p = 0.5` zero-SNR hard boundary.
  - **Part A (`Edge 25a` — Fixing K8's 56-Second Dwell Collapse + Genuine `150°` Full-SO(D) Drift):**
    20 real humans (`PhysioNet eegmmidb`, `64ch` & exact `muse_4ch` `[T9, Af7, Af8, T10]`,
    5-fold cross-subject CV, strictly disjoint calibration anchors vs held-out evaluation trials,
    gain-invariant ROC AUC on `dot(xc, w)` with live `K(t)` reported separately, counterbalanced
    across BOTH `EO -> EC` and `EC -> EO` chronological block orders!):
    * A1: Clean chronological 56s dwell (`EO -> EC` & `EC -> EO`) + chronological `Rest_vs_MI`;
    * A2: Hardest combined stress test — genuine coordinate-mixing full-`SO(D)` `150°` rotation
      (`||Q + I||_F/sqrt(D) > 0.50`, `||Q - diag(Q)||_F/sqrt(D) > 0.35`, `||Q^T Q - I||_F < 1e-10`
      fail-closed!) + `2.0 sigma` offset UNDER 56s dwell (`k in {1, 2, 4}`
      + `PureAnchorCentroid_k2` ablation) plus antipodal `180°` (`-I_D`) reference + `N(0, I_D)`
      white-noise CLR pruning control.
  - **Part B (`Edge 25b` — Individual Word Anchors vs. Contrasting Sentence Anchors & `r^2` Scaling):**
    * B1: Real live 4-channel Muse 2 hardware (`muse_sentence_dataset.npz` &
      `muse_sentence_dataset_canonical.npz`, 2 independent real sessions x 5 sentences) with
      zero-mean centered `S_emb4` + exact Umeyama scale matching vs. real live 4-channel Muse 2
      isolated 4-word sessions (synthetic fixtures strictly excluded);
    * B2: Broderick `ds004408` 24 cleanly-aligned speech chapters (`sub-002` x12, `sub-004` x6,
      `sub-005` x6, `128ch -> 32ch -> 16ch -> muse_4ch`) aligned strictly LOCO to Living Mind's
      real `Wave 14A` `Z_2048` semantic manifold (`preregistered_primary_rank = 8`, sweep
      `r in {4, 8, 16, 64}`) with non-cancelling Hermitian log-power + Kuramoto `R_b`, envelope
      deconfounding, A-optimal vs clustered anchors, and measured real-time CPU latency (`ms/tick`).
  - **Part C (`Edge 25c` — Actual Real-Time Brain-Synced Steering of Living Mind `Wave 14A + Edge 23`):**
    Drives the real Zero-NN `Wave14AFiberGaugeBrainVoice` (`fiber128`, Legendre KL-budget `kappa_max=2.0`,
    `beam=2`, `0%`-overlap `WT-103 CC_dirJW_50K` + `conv256` + `Wave14A expected_ce_ppl`, exact
    `fiberSkeletonKL = 0.0` verification, ZERO `MKN-4`) on:
    * C1: Real `Tang ds003020` `UTS01` 66 unseen 20s segments (4 sealed test stories) under unknown
      full-`SO(16)` `150°` drift + `1.5 sigma` offset, calibrated strictly from **out-of-sample 8-fold CV**
      `CAL_STORIES` predictions using exact Umeyama scale-matched centering `(B - mb) Q + s_scale * ml`
      (`M = 48` A-optimal 5-TR sentence anchors vs `Clustered` vs `1-TR Word` vs `Ungated_FastEMA` vs
      `Frozen_Drifted_StaticGain` vs **`Frozen_Drifted_LiveCLR_FailClosed`** vs
      **`SentenceAnchor_AOpt_LiveCLR_M48`** driven by strictly blind online subspace Rayleigh `CLR`
      `dK/dt != 0` with `N(0, I_16)` white-noise pruning guard!), plus fixed-`M=48` rank sweep;
    * C2: Real Broderick `ds004408` `sub-002` held-out speech EEG (`128ch` & `muse_4ch`, LOCO)
      directly steering Living Mind vs `CrossChapterShifted_Null`, `HalfChapterShifted_Null`, & `Severed`.
    Writes unedited verbatim outputs to `PILOT_K9_REALTIME_SYNC_GALLERY.md`.
  - **Part D (`Edge 25d` — `HYBRID REAL-EEG + SEQUENTIAL CLOSED-LOOP CLAUSE CONFIRMATION`):**
    Strictly causal training-fold / calibration thresholds (ZERO test-label threshold leakage!),
    per-subject evaluation across all 20 PhysioNet humans, all 3 Broderick humans (24 chapters),
    real live Muse 2 `EO/EC`, unshuffled Muse 2 single-word (causal calibration threshold), AND
    a genuine 50-permutation shuffled-label `p ≈ 0.50` Hard Boundary control!
"""

from __future__ import annotations

import gc
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
_COHERENCE_ROOT = _PM_ROOT.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import run_pilot_k6_wave14a_asymmetric_brain_language as k6  # noqa: E402
import run_pilot_k7_fiber_gauge_fluent_brain_voice as k7  # noqa: E402
import run_pilot_k8_phase_space_eeg_living_mind_coupling as k8  # noqa: E402

read_edf_plus = k8.read_edf_plus
nested_channel_subsets_physionet = k8.nested_channel_subsets_physionet

OUT_JSON = _THIS_DIR / "results_pilot_k9_anchor_gated_realtime_sync_and_steering.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K9_REALTIME_SYNC_GALLERY.md"


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[K9 FAIL-CLOSED CHECK] {msg}")


def _git_short_rev(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _git_branch(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _collect_provenance() -> Dict[str, Any]:
    wt_fnd = _COHERENCE_ROOT / "wt-foundation-bci-k6"
    wt_lm = _COHERENCE_ROOT / "wt-living-mind-bci-k6"
    return {
        "platonic_worktree": {
            "rel_dir": _PM_ROOT.name,
            "branch": _git_branch(_PM_ROOT),
            "head": _git_short_rev(_PM_ROOT),
        },
        "foundation_worktree": {
            "rel_dir": wt_fnd.name,
            "branch": _git_branch(wt_fnd),
            "head": _git_short_rev(wt_fnd),
            "lean_module": "Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.lean",
        },
        "living_mind_worktree": {
            "rel_dir": wt_lm.name,
            "branch": _git_branch(wt_lm),
            "head": _git_short_rev(wt_lm),
        },
        "datasets_used": {
            "physionet_eegmmidb": "PhysioNet eegmmidb 20 humans (S001-S020) 64ch & exact muse_4ch (counterbalanced EO->EC & EC->EO 56s dwell + Rest_vs_MI + genuine coordinate-mixing 150 deg SO(D) drift + 180 deg antipodal reference)",
            "real_muse2_hardware": "2 real live 4ch Muse 2 sentence sessions (muse_sentence_dataset.npz, muse_sentence_dataset_canonical.npz; 5 contrasting sentences x 2 reps) + 3 real live 4ch Muse 2 word sessions (canonical, halo_open_loop, halo_closed_loop); synthetic muse_autosave_core4 strictly EXCLUDED",
            "broderick_ds004408": "OpenNeuro ds004408 3 humans (sub-002 x12, sub-004 x6, sub-005 x6 = 24 cleanly-aligned chapters, 128ch->32ch->16ch->muse_4ch) + 12 TextGrid word & clause/sentence boundaries + 64Hz envelopes",
            "tang_ds003020": "OpenNeuro ds003020 UTS01 24 train stories (strictly OOS 8-fold CV on CAL_STORIES) + 4 sealed unseen test stories (66 x 20s segments) driving real Zero-NN Living Mind Wave 14A + Edge 23 128-fiber engine",
        },
    }


def _resolve_shared_cache_paths() -> None:
    """Point read-only shared caches cleanly to platonic-manifolds/cache when worktree omits large binaries."""
    shared_cache = _COHERENCE_ROOT / "platonic-manifolds" / "experiments" / "zero_nn_eeg_manifold" / "cache"
    if not Path(k6._k3_mod.OUT_ATLAS_NPZ).exists():
        cand = shared_cache / "k3_unified_conv" / "k3_conv_cc_dirjw_256d.npz"
        if cand.exists():
            k6._k3_mod.OUT_ATLAS_NPZ = cand
    if not Path(k6._j1_mod.TANG_DIR).exists():
        cand = shared_cache / "tang_ds003020"
        if cand.exists():
            k6._j1_mod.TANG_DIR = cand
            k6._j1_mod.MANIFEST_PATH = cand / "stories_28_manifest.json"
            k6._k3_mod.TANG_DIR = cand
            if hasattr(k6, "_f1_mod"):
                k6._f1_mod.TANG_DIR = cand


def _clr_drift_canonical(eta_K: float, r_coord: float, c_val: float, K: float) -> float:
    return float(eta_K * (c_val * float(k8.bessel_R0(K)) - 2.0 * K / r_coord))


def _c_rayleigh_sym(w_vec: np.ndarray, xc_vec: np.ndarray) -> float:
    """Strictly blind, symmetric Rayleigh-quotient alignment observable (K8 R3-approved)."""
    d_loc = float(len(w_vec))
    xc_n2 = float(np.dot(xc_vec, xc_vec)) + 1e-12
    wn = w_vec / (float(np.linalg.norm(w_vec)) + 1e-12)
    rq = float((np.dot(xc_vec, wn) ** 2) / xc_n2)
    return float(math.tanh((rq - (1.0 / d_loc)) / (2.0 / d_loc)))


def _unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def _unit_vec(x: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else np.zeros_like(x)


def _full_so_rotation_matrix(D: int, theta_rad: float, rng: np.random.Generator) -> np.ndarray:
    """
    Full-space block-2D rotation Q in SO(D) rotating EVERY 2D plane by `theta_rad`
    in a random orthonormal basis (genuine coordinate mixing for theta != 0, pi!).
    """
    A = rng.standard_normal((D, D))
    U, _ = np.linalg.qr(A)
    if np.linalg.det(U) < 0:
        U[:, 0] = -U[:, 0]
    B = np.eye(D, dtype=np.float64)
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    for k in range(0, D - 1, 2):
        B[k, k] = c
        B[k, k + 1] = -s
        B[k + 1, k] = s
        B[k + 1, k + 1] = c
    return U @ B @ U.T


def _orthogonal_procrustes(X_src: np.ndarray, Y_tgt: np.ndarray) -> np.ndarray:
    """Exact closed-form orthogonal Procrustes Q in O(r) maximizing Tr(Q^T Y^T X)."""
    M = X_src.T @ Y_tgt
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def _fit_umeyama_rigid(
    B_anc: np.ndarray, L_anc: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact Umeyama scale-matched rigid alignment from drifted brain anchors `B_anc` to
    Living Mind semantic anchors `L_anc`:
      B_c = B_anc - mb, L_c = L_anc - ml,
      Q = argmax_{O(r)} Tr(Q^T L_c^T B_c),
      s_scale = sqrt(mean(||B_c||^2) / mean(||L_c||^2)).
    Applying `(X - mb) @ Q + s_scale * ml` keeps the offset strictly in brain-prediction scale!
    """
    mb = B_anc.mean(axis=0)
    ml = L_anc.mean(axis=0)
    Bc = B_anc - mb
    Lc = L_anc - ml
    Q = _orthogonal_procrustes(Bc, Lc)
    s_scale = math.sqrt(float(np.mean(np.sum(Bc * Bc, axis=1))) / max(float(np.mean(np.sum(Lc * Lc, axis=1))), 1e-12))
    return mb, ml, Q, s_scale


def _fit_gcv_ridge_multi(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    alpha_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Exact closed-form multi-output GCV ridge supporting both D <= N and D > N with rank-aware df."""
    N, D = X_tr.shape
    Y2 = Y_tr[:, None] if Y_tr.ndim == 1 else Y_tr
    grid = np.geomspace(1e-1, 1e6, 24) if alpha_grid is None else np.asarray(alpha_grid, dtype=np.float64)
    if D <= N:
        ev, V = np.linalg.eigh(X_tr.T @ X_tr)
        ev = np.maximum(ev, 0.0)
        tol = max(float(ev[-1]) * 1e-10, 1e-12)
        act = ev > tol
        ev_a, V_a = ev[act], V[:, act]
        VtXty = V_a.T @ (X_tr.T @ Y2)
        y2_norm = float(np.sum(Y2 * Y2))
        proj_y2 = float(np.sum((VtXty * VtXty) / ev_a[:, None])) if ev_a.size > 0 else 0.0
        rss_null = max(y2_norm - proj_y2, 0.0)
        best_a, best_gcv = float(grid[0]), np.inf
        for a in grid:
            shrink = a / (ev_a + a)
            rss_act = float(np.sum(((shrink[:, None] * VtXty) ** 2) / ev_a[:, None])) if ev_a.size > 0 else 0.0
            rss = max(rss_null + rss_act, 1e-12)
            df = float(np.sum(ev_a / (ev_a + a)))
            den = max(1.0 - df / float(max(N, 1)), 1e-5)
            gcv = rss / (den * den)
            if gcv < best_gcv:
                best_gcv, best_a = gcv, float(a)
        W = V_a @ ((1.0 / (ev_a + best_a))[:, None] * VtXty) if ev_a.size > 0 else np.zeros((D, Y2.shape[1]))
    else:
        ev, U = np.linalg.eigh(X_tr @ X_tr.T)
        ev = np.maximum(ev, 0.0)
        tol = max(float(ev[-1]) * 1e-10, 1e-12)
        act = ev > tol
        ev_a, U_a = ev[act], U[:, act]
        UY = U.T @ Y2
        UY_a = UY[act]
        rss_null = float(np.sum(UY[~act] ** 2))
        best_a, best_gcv = float(grid[0]), np.inf
        for a in grid:
            res = (a / (ev_a + a))[:, None] * UY_a
            rss = max(rss_null + float(np.sum(res * res)), 1e-12)
            df = float(np.sum(ev_a / (ev_a + a)))
            den = max(1.0 - df / float(max(N, 1)), 1e-5)
            gcv = rss / (den * den)
            if gcv < best_gcv:
                best_gcv, best_a = gcv, float(a)
        W = X_tr.T @ (U_a @ ((1.0 / (ev_a + best_a))[:, None] * UY_a)) if ev_a.size > 0 else np.zeros((D, Y2.shape[1]))
    return (W[:, 0] if Y_tr.ndim == 1 else W), best_a


# =============================================================================
# 1. PART 0 — EXACT LEAN `Edge 25a-25d` NUMERICAL STARTUP GATE
# =============================================================================

def verify_edge25_lean_laws() -> Dict[str, Any]:
    """Fail-closed numerical verification of every Lean Edge 25a-25d identity (incl. P2-3 checks)."""
    max_25a = 0.0
    lam, lam_a, mu, s, m0, sigma = 0.08, 0.35, 2.3, 1.7, -1.4, 0.8
    m_u = mu
    # Also test pure unanchored `gate ≡ False` exact zero-erasure & zero-rebound (`P2-3`)
    m_unanch = mu
    for t in range(1, 50):
        m_u = (1.0 - lam) * m_u + lam * (mu + s)
        z_u = (mu + s) - m_u
        z_u_exact = ((1.0 - lam) ** t) * s
        reb = mu - m_u
        reb_exact = -((1.0 - (1.0 - lam) ** t) * s)
        # Unanchored hold: gate = False => m_unanch unchanged, z_unanch = s, rebound = 0
        z_g = (mu + s) - m_unanch
        max_25a = max(max_25a, abs(z_u - z_u_exact), abs(reb - reb_exact), abs(z_g - s), abs(mu - m_unanch))
        _check(abs(z_u) < abs(z_g) and s * reb < 0.0, f"25a erasure/preservation failed at t={t}")

    rng0 = np.random.default_rng(2501)
    gates = [bool(k % 4 == 0) for k in range(40)]
    anchors = rng0.standard_normal(40)
    m_g = m0
    cnt = 0
    for k in range(40):
        xk = (mu + anchors[k]) if gates[k] else (mu + s)
        if gates[k]:
            m_g = (1.0 - lam_a) * m_g + lam_a * (xk - anchors[k])
            cnt += 1
        err_exact = ((1.0 - lam_a) ** cnt) * (m0 - mu)
        max_25a = max(max_25a, abs((m_g - mu) - err_exact))
    eta_K, r_c, K0 = 0.20, 6.92, 0.60
    c_gate = s / math.sqrt(s * s + sigma * sigma)
    c_crit = 2.0 * K0 / (r_c * float(k8.bessel_R0(K0)))
    _check(c_gate > c_crit and _clr_drift_canonical(eta_K, r_c, c_gate, K0) > 0.0, "25a gated CLR > 0")
    z_late = ((1.0 - lam) ** 35) * s
    c_late = z_late / math.sqrt(z_late * z_late + sigma * sigma)
    _check(_clr_drift_canonical(eta_K, r_c, c_late, K0) < 0.0 and max_25a < 1e-12, f"25a err={max_25a}")

    # --- Edge 25b ---
    max_25b = 0.0
    r = 6
    Q_star = _full_so_rotation_matrix(r, 0.9, rng0)
    Q_other = _full_so_rotation_matrix(r, -1.3, rng0)
    A_full = rng0.standard_normal((12, r))
    err_sq = float(np.sum((A_full @ Q_other.T - A_full @ Q_star.T) ** 2))
    E_a = float(np.sum(A_full ** 2))
    J_q = float(np.sum((A_full @ Q_other.T) * (A_full @ Q_star.T)))
    max_25b = max(max_25b, abs(err_sq - (2.0 * E_a - 2.0 * J_q)))
    _check(J_q < E_a, "25b full-span strict suboptimality failed")
    A_def = A_full.copy()
    A_def[:, -2:] = 0.0
    u_bs = np.zeros(r); u_bs[-2] = 1.0
    v_bs = np.zeros(r); v_bs[-1] = 1.0
    Hu = np.eye(r) - 2.0 * np.outer(u_bs, u_bs)
    Hv = np.eye(r) - 2.0 * np.outer(v_bs, v_bs)
    Q1 = Q_star @ Hu
    Q2 = Q_star @ (Hu @ Hv)
    E_def = float(np.sum(A_def ** 2))
    max_25b = max(
        max_25b,
        abs(float(np.sum((A_def @ Q1.T) * (A_def @ Q_star.T))) - E_def),
        abs(float(np.sum((A_def @ Q2.T) * (A_def @ Q_star.T))) - E_def),
    )
    _check(np.linalg.norm(Q1 - Q_star) > 1.0 and np.linalg.norm(Q2 - Q_star) > 1.0, "25b Q1/Q2 != Q*")
    lam_unbal = np.array([0.4, 0.8, 1.5, 2.2, 3.1, 4.0])
    B_tot = float(np.sum(lam_unbal))
    lam_bal = np.full(r, B_tot / r)
    L_w, L_s, sig2 = 1.0, 12.0, 0.5
    mse_unbal = (sig2 / L_s) * float(np.sum(1.0 / lam_unbal))
    mse_bal = (sig2 / L_s) * float(np.sum(1.0 / lam_bal))
    mse_opt = sig2 * (r ** 2) / (L_s * B_tot)
    mse_word = sig2 * (r ** 2) / (L_w * B_tot)
    max_25b = max(max_25b, abs(mse_bal - mse_opt), abs((mse_opt / mse_word) - (L_w / L_s)))
    _check(mse_opt < mse_unbal and mse_opt < mse_word and max_25b < 1e-12, f"25b err={max_25b}")

    # --- Edge 25c ---
    max_25c_alg = 0.0
    V, R = 12, 3
    pi = np.array([i % R for i in range(V)])
    p0 = rng0.uniform(0.2, 1.0, size=V)
    p0 /= p0.sum()
    E_star = rng0.standard_normal(V)
    E_raw = rng0.standard_normal(V)

    def _fiber_means(E: np.ndarray) -> np.ndarray:
        return np.array([float(np.sum(p0[pi == rr] * E[pi == rr]) / np.sum(p0[pi == rr])) for rr in range(R)])

    def _fiber_cov(F: np.ndarray, G: np.ndarray) -> float:
        mf, mg = _fiber_means(F), _fiber_means(G)
        return float(sum(np.sum(p0[pi == rr] * (F[pi == rr] - mf[rr]) * (G[pi == rr] - mg[rr])) for rr in range(R)))

    V_s = _fiber_cov(E_star, E_star)
    E_perp = E_raw - (_fiber_cov(E_star, E_raw) / V_s) * E_star
    V_p = _fiber_cov(E_perp, E_perp)
    rho_val = 0.6
    eta_o = math.sqrt(1.0 - rho_val ** 2)
    E_mis = rho_val * E_star + eta_o * E_perp

    def _fiber_gauge(E: np.ndarray, beta: float) -> np.ndarray:
        q = np.zeros(V)
        for rr in range(R):
            m = pi == rr
            pm = p0[m]
            z = pm * np.exp(beta * E[m])
            q[m] = float(np.sum(pm)) * z / float(np.sum(z))
        return q

    eps_fd = 1e-6
    fd_slope = (float(np.sum(_fiber_gauge(E_mis, eps_fd) * E_star)) - float(np.sum(_fiber_gauge(E_mis, -eps_fd) * E_star))) / (2.0 * eps_fd)
    exact_slope = _fiber_cov(E_mis, E_star)
    max_25c_fd = abs(fd_slope - exact_slope)
    max_25c_alg = max(
        max_25c_alg,
        abs(exact_slope - rho_val * V_s),
        abs(_fiber_cov(E_mis, E_mis) - (rho_val ** 2 * V_s + eta_o ** 2 * V_p)),
    )
    q_neg = _fiber_gauge(-0.4 * E_star + math.sqrt(1.0 - 0.16) * E_perp, 0.5)
    for rr in range(R):
        max_25c_alg = max(max_25c_alg, abs(float(np.sum(q_neg[pi == rr])) - float(np.sum(p0[pi == rr]))))
    _check(float(np.sum(q_neg * np.log(q_neg / p0))) > 0.0, "25c drift-waste KL > 0")
    r_frz, r_syn, d_tgt = 0.35, 0.85, 0.1
    eff_f = (r_frz * V_s) / math.sqrt(r_frz ** 2 * V_s + (1.0 - r_frz ** 2) * V_p)
    eff_s = (r_syn * V_s) / math.sqrt(r_syn ** 2 * V_s + (1.0 - r_syn ** 2) * V_p)
    tax_f = (d_tgt ** 2 / 2.0) * (r_frz ** 2 * V_s + (1.0 - r_frz ** 2) * V_p) / ((r_frz * V_s) ** 2)
    tax_s = (d_tgt ** 2 / 2.0) * (r_syn ** 2 * V_s + (1.0 - r_syn ** 2) * V_p) / ((r_syn * V_s) ** 2)
    tax_f_iso = (d_tgt ** 2 / 2.0) * V_s / ((r_frz * V_s) ** 2)
    tax_s_iso = (d_tgt ** 2 / 2.0) * V_s / ((r_syn * V_s) ** 2)
    max_25c_alg = max(max_25c_alg, abs((tax_s_iso / tax_f_iso) - (r_frz / r_syn) ** 2))
    _check(eff_f < eff_s and tax_s < tax_f and max_25c_alg < 1e-12 and max_25c_fd < 1e-7, "25c failed")

    # --- Edge 25d (incl. explicit p = 0.5 hard boundary check `P2-3`) ---
    max_25d = 0.0
    p_cl, T_cl = 0.72, 10
    bits = ((np.arange(1 << T_cl)[:, None] >> np.arange(T_cl)) & 1).astype(np.float64)
    probs = np.prod(np.where(bits > 0.5, p_cl, 1.0 - p_cl), axis=1)
    llrs = np.sum(
        np.where(bits > 0.5, math.log(p_cl / (1.0 - p_cl)), math.log((1.0 - p_cl) / p_cl)),
        axis=1,
    )
    bh = 2.0 * math.sqrt(p_cl * (1.0 - p_cl))
    gap = (2.0 * p_cl - 1.0) * math.log(p_cl / (1.0 - p_cl))
    mgf = float(np.sum(probs * np.exp(-0.5 * llrs)))
    err_prob = float(np.sum(probs[llrs <= 1e-15]))
    # Explicit p = 0.5 hard boundary identity
    llrs_half = np.sum(np.where(bits > 0.5, math.log(0.5 / 0.5), math.log(0.5 / 0.5)), axis=1)
    gap_half = (2.0 * 0.5 - 1.0) * math.log(0.5 / 0.5)
    bh_half = 2.0 * math.sqrt(0.5 * 0.5)
    max_25d = max(
        max_25d,
        abs(float(np.sum(probs)) - 1.0),
        abs(float(np.sum(probs * llrs)) - T_cl * gap),
        abs(mgf - (bh ** T_cl)),
        abs(gap_half),
        abs(bh_half - 1.0),
        float(np.max(np.abs(llrs_half))),
    )
    _check(err_prob <= bh ** T_cl + 1e-15 and max_25d < 1e-12, f"25d err={max_25d}")

    return {
        "passed": True,
        "max_25a_err": float(f"{max_25a:.3e}"),
        "max_25b_err": float(f"{max_25b:.3e}"),
        "max_25c_alg_err": float(f"{max_25c_alg:.3e}"),
        "max_25c_fd_err": float(f"{max_25c_fd:.3e}"),
        "max_25d_err": float(f"{max_25d:.3e}"),
    }


# =============================================================================
# 2. PART A — `Edge 25a`: FIXING K8's 56-SECOND DWELL COLLAPSE + GENUINE 150° SO(D) DRIFT
# =============================================================================

def _fit_ridge_binary_clf(X_tr: np.ndarray, y_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fits binary ridge classifier and returns `(w, mu, sd, causal_train_thr)` strictly from training fold."""
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0) + 1e-6
    Z = (X_tr - mu) / sd
    y_pm = 2.0 * y_tr.astype(np.float64) - 1.0
    w, _ = _fit_gcv_ridge_multi(Z, y_pm, np.geomspace(1e-1, 1e5, 25))
    w_hat = _unit_vec(w)
    sc_tr = Z @ w_hat
    thr_tr = float(0.5 * (np.median(sc_tr[y_tr == 1]) + np.median(sc_tr[y_tr == 0])))
    return w, mu, sd, thr_tr


def _run_white_noise_clr_pruning_check(D: int, seed: int) -> Dict[str, Any]:
    """Fail-closed isotropic white-noise N(0, I_D) control confirming zero CLR tautology."""
    rng = np.random.default_rng(seed)
    w0 = _unit_vec(rng.standard_normal(D))
    K_frz, K_gate = 0.60, 0.60
    r_c, eta_K = 6.92, 0.20
    m_gate = np.zeros(D)
    for t in range(56):
        x = rng.standard_normal(D)
        c_f = _c_rayleigh_sym(w0, x)
        K_frz = float(np.clip(K_frz + _clr_drift_canonical(eta_K, r_c, c_f, K_frz), 0.05, 4.0))
        xc = x - m_gate
        c_g = _c_rayleigh_sym(w0, xc)
        K_gate = float(np.clip(K_gate + _clr_drift_canonical(eta_K, r_c, c_g, K_gate), 0.05, 4.0))
        if t < 4:
            m_gate = 0.65 * m_gate + 0.35 * x
    _check(K_frz < 0.50 and K_gate < 0.50, f"White-noise CLR failed to prune: K_frz={K_frz:.3f} K_gate={K_gate:.3f}")
    return {
        "dim": int(D),
        "K_init": 0.60,
        "K_frz_white_noise_end": round(K_frz, 4),
        "K_anchor_gated_white_noise_end": round(K_gate, 4),
        "both_pruned_below_init": bool(K_frz < 0.50 and K_gate < 0.50),
    }


def _anchor_gated_sync_direction_and_baseline(
    Z_anc: np.ndarray,
    y_anc: np.ndarray,
    w_prior: np.ndarray,
    prior_class_delta: np.ndarray,
    lam_base: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal `Edge 25a + 25b` anchor-gated calibration from `k_anc` matched anchor pairs
    (STRICTLY disjoint from held-out evaluation trials!):
    Returns `(m_live, w_sync, u_centroid)` where `u_centroid = unit(m1 - m0)` enables the
    honest `PureAnchorCentroid` ablation separating prior-rotation leverage from anchor centroid!
    """
    m0 = Z_anc[y_anc == 0].mean(axis=0)
    m1 = Z_anc[y_anc == 1].mean(axis=0)
    m_live = lam_base * (0.5 * (m0 + m1))
    d_emp = m1 - m0
    n_emp = float(np.linalg.norm(d_emp))
    w_hat = _unit_vec(w_prior)
    if n_emp < 1e-9:
        return m_live, w_hat, w_hat
    u_tgt = d_emp / n_emp
    k_pairs = float(min(int(np.sum(y_anc == 0)), int(np.sum(y_anc == 1))))
    if float(np.dot(w_hat, u_tgt)) > 0.0:
        alpha_pos = k_pairs / (k_pairs + 8.0)
        return m_live, _unit_vec((1.0 - alpha_pos) * w_hat + alpha_pos * u_tgt), u_tgt
    u_src = _unit_vec(prior_class_delta)
    c_ang = float(np.clip(np.dot(u_src, u_tgt), -1.0, 1.0))
    if c_ang > 1.0 - 1e-10:
        w_rot = w_hat.copy()
    elif c_ang < -1.0 + 1e-10:
        w_rot = w_hat - 2.0 * float(np.dot(u_src, w_hat)) * u_src
    else:
        v_orth = u_tgt - c_ang * u_src
        v_orth = v_orth / (float(np.linalg.norm(v_orth)) + 1e-12)
        s_ang = math.sqrt(max(1.0 - c_ang * c_ang, 0.0))
        a_w = float(np.dot(u_src, w_hat))
        b_w = float(np.dot(v_orth, w_hat))
        w_perp = w_hat - a_w * u_src - b_w * v_orth
        w_rot = w_perp + (c_ang * a_w - s_ang * b_w) * u_src + (s_ang * a_w + c_ang * b_w) * v_orth
    alpha_emp = k_pairs / (k_pairs + 2.0)
    w_sync = _unit_vec((1.0 - alpha_emp) * w_rot + alpha_emp * u_tgt)
    return m_live, w_sync, u_tgt


def _eval_stream_gain_invariant(
    Z_seq: np.ndarray,
    y_seq: np.ndarray,
    eval_mask: np.ndarray,
    w_vec: np.ndarray,
    m_fixed: Optional[np.ndarray],
    ema_lam: float,
    oja_lr: float,
) -> Tuple[float, float, float]:
    """
    [R2 P1-2 FIXED] Runs causal stream and evaluates ROC AUC STRICTLY on the gain-invariant
    signed coordinate `dot(xc, w)` (NO `* K(t)` multiplication inside ROC ranking!), reporting
    canonical `CLR` live `K_end` and mean symmetric Rayleigh `c` separately!
    """
    D = Z_seq.shape[1]
    m_live = np.zeros(D) if m_fixed is None else m_fixed.copy()
    w_live = _unit_vec(w_vec).copy()
    K_live = 0.60
    c_l = []
    sc = np.zeros(len(y_seq), dtype=np.float64)
    for t in range(len(y_seq)):
        xc = Z_seq[t] - m_live
        proj = float(np.dot(xc, w_live))
        sc[t] = proj  # STRICTLY gain-invariant signed coordinate (no `* K_live` order bias!)
        c_t = _c_rayleigh_sym(w_live, xc)
        c_l.append(c_t)
        K_live = float(np.clip(K_live + _clr_drift_canonical(0.20, 6.92, c_t, K_live), 0.05, 4.0))
        if ema_lam > 0.0:
            m_live = (1.0 - ema_lam) * m_live + ema_lam * Z_seq[t]
        if oja_lr > 0.0:
            xn2 = float(np.dot(xc, xc)) + 1e-12
            w_live = _unit_vec(w_live + oja_lr * proj * (xc - proj * w_live) / xn2)
    return k8.roc_auc_binary(y_seq[eval_mask], sc[eval_mask]), K_live, float(np.mean(c_l))


def run_part_a_physionet_dwell_fix_and_drift(cache_hd: Path) -> Dict[str, Any]:
    """
    [R2 P1-1, P1-2, P1-4 FIXED] Part A (`Edge 25a`): 20-Human PhysioNet (`64ch` & `muse_4ch`).
    - Gain-invariant ROC AUC (`dot(xc, w)`, no `* K(t)` temporal-order artifact!);
    - Counterbalanced BOTH chronological block orders (`EO -> EC` AND `EC -> EO`);
    - Genuine coordinate-mixing full-`SO(D)` `150°` drift (`||Q + I||_F/sqrt(D) > 0.50`,
      `||Q - diag(Q)||_F/sqrt(D) > 0.35`, `||Q^T Q - I||_F < 1e-10` verified fail-closed!)
      + `2.0 sigma` offset + `PureAnchorCentroid_k2` ablation, plus antipodal `180°` (`-I_D`) reference;
    - Per-subject held-out causal margins `(score - thr_train_fold)` cached cleanly for Part D!
    """
    print("\n=== PART A: PhysioNet 20-Human 56s Dwell Fix & Genuine 150° Full-SO(D) Drift (`Edge 25a`) ===", flush=True)
    phys_dir = cache_hd / "physionet_eegmmidb"
    subjs = list(range(1, 21))
    _, sample_fs, ch_names, _ = read_edf_plus(phys_dir / "S001" / "S001R01.edf")
    _check(abs(sample_fs - 160.0) < 0.5, f"Unexpected PhysioNet fs={sample_fs}")
    subsets = nested_channel_subsets_physionet(ch_names)
    win_len = int(round(2.0 * 160.0))

    eo_ec_raw: Dict[int, Tuple[List[np.ndarray], np.ndarray]] = {}
    mi_raw: Dict[int, Tuple[List[np.ndarray], np.ndarray]] = {}
    for s in subjs:
        stag = f"S{s:03d}"
        X_eo, _, _, _ = read_edf_plus(phys_dir / stag / f"{stag}R01.edf")
        X_ec, _, _, _ = read_edf_plus(phys_dir / stag / f"{stag}R02.edf")
        n_eo = min(len(X_eo) // win_len, 28)
        n_ec = min(len(X_ec) // win_len, 28)
        eo_ec_raw[s] = (
            [X_eo[i * win_len : (i + 1) * win_len] for i in range(n_eo)]
            + [X_ec[i * win_len : (i + 1) * win_len] for i in range(n_ec)],
            np.array([0] * n_eo + [1] * n_ec, dtype=int),
        )
        mi_wins, mi_lbls = [], []
        for rtag in ("R04", "R06", "R08", "R10"):
            X_mi, fs_mi, _, evs = read_edf_plus(phys_dir / stag / f"{stag}{rtag}.edf")
            for onset, dur, lbl in evs:
                if dur < 2.0 or lbl not in ("T0", "T1", "T2"):
                    continue
                i0 = int(round((onset + 0.5) * fs_mi))
                i1 = i0 + win_len
                if i1 <= len(X_mi):
                    mi_wins.append(X_mi[i0:i1])
                    mi_lbls.append(0 if lbl == "T0" else 1)
        mi_raw[s] = (mi_wins, np.array(mi_lbls, dtype=int))

    fold_groups = np.array_split(np.array(subjs), 5)
    out: Dict[str, Any] = {"by_montage": {}, "closed_loop_per_subject_cache": {}}
    raw_pvals: Dict[str, float] = {}
    p_refs: Dict[str, Dict[str, Any]] = {}

    for m_name in ("64ch", "muse_4ch"):
        ch_idx = subsets[m_name]
        feats_eo: Dict[int, np.ndarray] = {}
        feats_mi: Dict[int, np.ndarray] = {}
        for s in subjs:
            feats_eo[s] = np.stack(
                [k8._window_phase_space_descriptor(w[:, ch_idx], 160.0, "LivingMind_PhaseSpace_Observer")[0] for w in eo_ec_raw[s][0]],
                axis=0,
            )
            feats_mi[s] = np.stack(
                [k8._window_phase_space_descriptor(w[:, ch_idx], 160.0, "LivingMind_PhaseSpace_Observer")[0] for w in mi_raw[s][0]],
                axis=0,
            )
        D = int(feats_eo[1].shape[1])
        wn_ctrl = _run_white_noise_clr_pruning_check(D, seed=2900 + D)

        # Clean 56s dwell counterbalanced (`EO->EC` & `EC->EO`)
        clean_arms = ("Frozen_PhaseSpace", "Ungated_FastEMA_CLR", "AnchorGated_DualTimescale_CLR_k2")
        eo_fwd: Dict[str, List[float]] = {a: [] for a in clean_arms}
        eo_rev: Dict[str, List[float]] = {a: [] for a in clean_arms}
        eo_cb: Dict[str, List[float]] = {a: [] for a in clean_arms}
        mi_aucs: Dict[str, List[float]] = {a: [] for a in clean_arms}

        # Combined drift stress test: Primary = Genuine Coordinate-Mixing 150° SO(D) + 2.0σ Offset + 56s Dwell!
        drift_arms = (
            "Frozen_PhaseSpace",
            "Ungated_BlindOja_CLR",
            "PureAnchorCentroid_k2",
            "AnchorGated_DualTimescale_CLR_k1",
            "AnchorGated_DualTimescale_CLR_k2",
            "AnchorGated_DualTimescale_CLR_k4",
        )
        d150_fwd: Dict[str, List[float]] = {a: [] for a in drift_arms}
        d150_rev: Dict[str, List[float]] = {a: [] for a in drift_arms}
        d150_cb: Dict[str, List[float]] = {a: [] for a in drift_arms}
        d150_K: Dict[str, List[float]] = {a: [] for a in drift_arms}
        d150_c: Dict[str, List[float]] = {a: [] for a in drift_arms}
        d180_cb: Dict[str, List[float]] = {a: [] for a in ("Frozen_PhaseSpace", "Ungated_BlindOja_CLR", "PureAnchorCentroid_k2", "AnchorGated_DualTimescale_CLR_k2", "AnchorGated_DualTimescale_CLR_k4")}

        per_subj_cl: Dict[int, Dict[str, np.ndarray]] = {}

        for te_subjs in fold_groups:
            tr_subjs = [s for s in subjs if s not in te_subjs]
            Xtr_eo = np.vstack([feats_eo[s] for s in tr_subjs])
            ytr_eo = np.concatenate([eo_ec_raw[s][1] for s in tr_subjs])
            w_eo, mu_eo, sd_eo, thr_eo_tr = _fit_ridge_binary_clf(Xtr_eo, ytr_eo)
            Ztr_eo = (Xtr_eo - mu_eo) / sd_eo
            delta_eo_prior = Ztr_eo[ytr_eo == 1].mean(axis=0) - Ztr_eo[ytr_eo == 0].mean(axis=0)
            w_eo_hat = _unit_vec(w_eo)

            Xtr_mi = np.vstack([feats_mi[s] for s in tr_subjs])
            ytr_mi = np.concatenate([mi_raw[s][1] for s in tr_subjs])
            w_mi, mu_mi, sd_mi, thr_mi_tr = _fit_ridge_binary_clf(Xtr_mi, ytr_mi)
            Ztr_mi = (Xtr_mi - mu_mi) / sd_mi
            delta_mi_prior = Ztr_mi[ytr_mi == 1].mean(axis=0) - Ztr_mi[ytr_mi == 0].mean(axis=0)
            w_mi_hat = _unit_vec(w_mi)

            for s in te_subjs:
                Z_te = (feats_eo[s] - mu_eo) / sd_eo
                y_te = eo_ec_raw[s][1]
                eo_idx = np.where(y_te == 0)[0]
                ec_idx = np.where(y_te == 1)[0]
                # Disjoint 48 eval windows (last 24 of each class); anchors strictly in first 4 of each class!
                eval_mask = np.zeros(len(y_te), dtype=bool)
                eval_mask[eo_idx[4:]] = True
                eval_mask[ec_idx[4:]] = True

                # Reversed chronological block order `EC (56s) -> EO (56s)`
                rev_ord = np.concatenate([ec_idx, eo_idx])
                Z_rev, y_rev, ev_rev = Z_te[rev_ord], y_te[rev_ord], eval_mask[rev_ord]

                # Save strictly causal held-out signed margins `(dot(Z, w) - thr_tr)` per subject for Part D!
                sc_eo_causal = (Z_te[eval_mask] @ w_eo_hat) - thr_eo_tr

                # --- A1: Clean 56s Dwell (`EO->EC` & `EC->EO`, gain-invariant AUC!) ---
                a_f, _, _ = _eval_stream_gain_invariant(Z_te, y_te, eval_mask, w_eo_hat, None, 0.0, 0.0)
                a_fr, _, _ = _eval_stream_gain_invariant(Z_rev, y_rev, ev_rev, w_eo_hat, None, 0.0, 0.0)
                eo_fwd["Frozen_PhaseSpace"].append(a_f)
                eo_rev["Frozen_PhaseSpace"].append(a_fr)
                eo_cb["Frozen_PhaseSpace"].append(0.5 * (a_f + a_fr))

                a_u, _, _ = _eval_stream_gain_invariant(Z_te, y_te, eval_mask, w_eo_hat, None, 0.10, 0.0)
                a_ur, _, _ = _eval_stream_gain_invariant(Z_rev, y_rev, ev_rev, w_eo_hat, None, 0.10, 0.0)
                eo_fwd["Ungated_FastEMA_CLR"].append(a_u)
                eo_rev["Ungated_FastEMA_CLR"].append(a_ur)
                eo_cb["Ungated_FastEMA_CLR"].append(0.5 * (a_u + a_ur))

                anc2_idx = np.concatenate([eo_idx[:2], ec_idx[:2]])
                m_g, w_g, _ = _anchor_gated_sync_direction_and_baseline(Z_te[anc2_idx], y_te[anc2_idx], w_eo_hat, delta_eo_prior, lam_base=0.80)
                a_g, _, _ = _eval_stream_gain_invariant(Z_te, y_te, eval_mask, w_g, m_g, 0.0, 0.0)
                a_gr, _, _ = _eval_stream_gain_invariant(Z_rev, y_rev, ev_rev, w_g, m_g, 0.0, 0.0)
                eo_fwd["AnchorGated_DualTimescale_CLR_k2"].append(a_g)
                eo_rev["AnchorGated_DualTimescale_CLR_k2"].append(a_gr)
                eo_cb["AnchorGated_DualTimescale_CLR_k2"].append(0.5 * (a_g + a_gr))

                # --- A1: Clean Chronological Rest_vs_MI (gain-invariant AUC!) ---
                Zm_te = (feats_mi[s] - mu_mi) / sd_mi
                ym_te = mi_raw[s][1]
                r0_idx = np.where(ym_te == 0)[0]
                r1_idx = np.where(ym_te == 1)[0]
                anc_mi = np.concatenate([r0_idx[:2], r1_idx[:2]])
                eval_mi = np.ones(len(ym_te), dtype=bool)
                eval_mi[anc_mi] = False
                sc_mi_causal = (Zm_te[eval_mi] @ w_mi_hat) - thr_mi_tr
                per_subj_cl[s] = {
                    "eo_margins": sc_eo_causal,
                    "eo_y": y_te[eval_mask],
                    "mi_margins": sc_mi_causal,
                    "mi_y": ym_te[eval_mi],
                }
                mi_aucs["Frozen_PhaseSpace"].append(_eval_stream_gain_invariant(Zm_te, ym_te, eval_mi, w_mi_hat, None, 0.0, 0.0)[0])
                mi_aucs["Ungated_FastEMA_CLR"].append(_eval_stream_gain_invariant(Zm_te, ym_te, eval_mi, w_mi_hat, None, 0.06, 0.0)[0])
                m_mg, w_mg, _ = _anchor_gated_sync_direction_and_baseline(Zm_te[anc_mi], ym_te[anc_mi], w_mi_hat, delta_mi_prior, lam_base=0.80)
                mi_aucs["AnchorGated_DualTimescale_CLR_k2"].append(_eval_stream_gain_invariant(Zm_te, ym_te, eval_mi, w_mg, m_mg, 0.0, 0.0)[0])

                # --- A2: GENUINE Coordinate-Mixing 150° Full-SO(D) Drift + 2.0σ Offset UNDER 56s Dwell (`P1-1`!) ---
                rng_d = np.random.default_rng(9100 + s * 37 + D)
                Q_150 = _full_so_rotation_matrix(D, math.radians(150.0), rng_d)
                # Fail-closed check: verify Q_150 is genuine coordinate-mixing SO(D) rotation (NOT -I_D or diagonal!)
                _check(
                    float(np.linalg.norm(Q_150 + np.eye(D), ord="fro")) / math.sqrt(D) > 0.50
                    and float(np.linalg.norm(Q_150 - np.diag(np.diag(Q_150)), ord="fro")) / math.sqrt(D) > 0.35
                    and float(np.linalg.norm(Q_150.T @ Q_150 - np.eye(D), ord="fro")) < 1e-10,
                    "Q_150 degenerated or failed SO(D) coordinate-mixing check!",
                )
                mu_offset = rng_d.normal(0.0, 2.0, size=D)
                Z_d150 = Z_te @ Q_150.T + mu_offset[None, :]
                Z_d150_r = Z_d150[rev_ord]

                for tag, w_use, m_use, el, ol in (
                    ("Frozen_PhaseSpace", w_eo_hat, None, 0.0, 0.0),
                    ("Ungated_BlindOja_CLR", w_eo_hat, None, 0.10, 0.15),
                ):
                    af, Kf, cf = _eval_stream_gain_invariant(Z_d150, y_te, eval_mask, w_use, m_use, el, ol)
                    ar, Kr, cr = _eval_stream_gain_invariant(Z_d150_r, y_rev, ev_rev, w_use, m_use, el, ol)
                    d150_fwd[tag].append(af)
                    d150_rev[tag].append(ar)
                    d150_cb[tag].append(0.5 * (af + ar))
                    d150_K[tag].append(0.5 * (Kf + Kr))
                    d150_c[tag].append(0.5 * (cf + cr))

                for k_anc in (1, 2, 4):
                    aidx = np.concatenate([eo_idx[:k_anc], ec_idx[:k_anc]])
                    m_ag, w_ag, u_cent = _anchor_gated_sync_direction_and_baseline(Z_d150[aidx], y_te[aidx], w_eo_hat, delta_eo_prior, lam_base=1.0)
                    aname = f"AnchorGated_DualTimescale_CLR_k{k_anc}"
                    af, Kf, cf = _eval_stream_gain_invariant(Z_d150, y_te, eval_mask, w_ag, m_ag, 0.0, 0.0)
                    ar, Kr, cr = _eval_stream_gain_invariant(Z_d150_r, y_rev, ev_rev, w_ag, m_ag, 0.0, 0.0)
                    d150_fwd[aname].append(af)
                    d150_rev[aname].append(ar)
                    d150_cb[aname].append(0.5 * (af + ar))
                    d150_K[aname].append(0.5 * (Kf + Kr))
                    d150_c[aname].append(0.5 * (cf + cr))
                    if k_anc == 2:
                        afc, Kfc, cfc = _eval_stream_gain_invariant(Z_d150, y_te, eval_mask, u_cent, m_ag, 0.0, 0.0)
                        arc, Krc, crc = _eval_stream_gain_invariant(Z_d150_r, y_rev, ev_rev, u_cent, m_ag, 0.0, 0.0)
                        d150_fwd["PureAnchorCentroid_k2"].append(afc)
                        d150_rev["PureAnchorCentroid_k2"].append(arc)
                        d150_cb["PureAnchorCentroid_k2"].append(0.5 * (afc + arc))
                        d150_K["PureAnchorCentroid_k2"].append(0.5 * (Kfc + Krc))
                        d150_c["PureAnchorCentroid_k2"].append(0.5 * (cfc + crc))

                # Also keep antipodal 180° (`-I_D`) reference explicitly labeled!
                Z_d180 = -Z_te + mu_offset[None, :]
                Z_d180_r = Z_d180[rev_ord]
                d180_cb["Frozen_PhaseSpace"].append(
                    0.5 * (_eval_stream_gain_invariant(Z_d180, y_te, eval_mask, w_eo_hat, None, 0.0, 0.0)[0]
                           + _eval_stream_gain_invariant(Z_d180_r, y_rev, ev_rev, w_eo_hat, None, 0.0, 0.0)[0])
                )
                d180_cb["Ungated_BlindOja_CLR"].append(
                    0.5 * (_eval_stream_gain_invariant(Z_d180, y_te, eval_mask, w_eo_hat, None, 0.10, 0.15)[0]
                           + _eval_stream_gain_invariant(Z_d180_r, y_rev, ev_rev, w_eo_hat, None, 0.10, 0.15)[0])
                )
                for k_anc in (2, 4):
                    aidx = np.concatenate([eo_idx[:k_anc], ec_idx[:k_anc]])
                    m_a18, w_a18, uc18 = _anchor_gated_sync_direction_and_baseline(Z_d180[aidx], y_te[aidx], w_eo_hat, delta_eo_prior, lam_base=1.0)
                    d180_cb[f"AnchorGated_DualTimescale_CLR_k{k_anc}"].append(
                        0.5 * (_eval_stream_gain_invariant(Z_d180, y_te, eval_mask, w_a18, m_a18, 0.0, 0.0)[0]
                               + _eval_stream_gain_invariant(Z_d180_r, y_rev, ev_rev, w_a18, m_a18, 0.0, 0.0)[0])
                    )
                    if k_anc == 2:
                        d180_cb["PureAnchorCentroid_k2"].append(
                            0.5 * (_eval_stream_gain_invariant(Z_d180, y_te, eval_mask, uc18, m_a18, 0.0, 0.0)[0]
                                   + _eval_stream_gain_invariant(Z_d180_r, y_rev, ev_rev, uc18, m_a18, 0.0, 0.0)[0])
                        )

        # Paired 20-human Wilcoxon on counterbalanced gain-invariant AUCs
        eo_pairs = {
            "AnchorGated_k2_vs_Ungated_FastEMA_CleanDwell": k8.paired_wilcoxon_and_boot_ci(
                np.array(eo_cb["AnchorGated_DualTimescale_CLR_k2"]), np.array(eo_cb["Ungated_FastEMA_CLR"]), seed=9201
            ),
            "AnchorGated_k2_vs_Frozen_CleanDwell": k8.paired_wilcoxon_and_boot_ci(
                np.array(eo_cb["AnchorGated_DualTimescale_CLR_k2"]), np.array(eo_cb["Frozen_PhaseSpace"]), seed=9202
            ),
        }
        mi_pairs = {
            "AnchorGated_k2_vs_Frozen_RestMI": k8.paired_wilcoxon_and_boot_ci(
                np.array(mi_aucs["AnchorGated_DualTimescale_CLR_k2"]), np.array(mi_aucs["Frozen_PhaseSpace"]), seed=9203
            ),
            "AnchorGated_k2_vs_Ungated_RestMI": k8.paired_wilcoxon_and_boot_ci(
                np.array(mi_aucs["AnchorGated_DualTimescale_CLR_k2"]), np.array(mi_aucs["Ungated_FastEMA_CLR"]), seed=9204
            ),
        }
        drift_pairs = {
            "AnchorGated_k2_vs_Frozen_Drift150_56sDwell": k8.paired_wilcoxon_and_boot_ci(
                np.array(d150_cb["AnchorGated_DualTimescale_CLR_k2"]), np.array(d150_cb["Frozen_PhaseSpace"]), seed=9205
            ),
            "AnchorGated_k2_vs_UngatedBlindOja_Drift150_56sDwell": k8.paired_wilcoxon_and_boot_ci(
                np.array(d150_cb["AnchorGated_DualTimescale_CLR_k2"]), np.array(d150_cb["Ungated_BlindOja_CLR"]), seed=9206
            ),
            "AnchorGated_k2_vs_PureAnchorCentroid_k2_Drift150": k8.paired_wilcoxon_and_boot_ci(
                np.array(d150_cb["AnchorGated_DualTimescale_CLR_k2"]), np.array(d150_cb["PureAnchorCentroid_k2"]), seed=9207
            ),
            "AnchorGated_k4_vs_Frozen_Drift150_56sDwell": k8.paired_wilcoxon_and_boot_ci(
                np.array(d150_cb["AnchorGated_DualTimescale_CLR_k4"]), np.array(d150_cb["Frozen_PhaseSpace"]), seed=9208
            ),
        }
        for grp_name, pdict in (("eo", eo_pairs), ("mi", mi_pairs), ("drift150", drift_pairs)):
            for pk, pv in pdict.items():
                key = f"{m_name}__{grp_name}__{pk}"
                raw_pvals[key] = float(pv["p_wilcoxon_2s"])
                p_refs[key] = pv

        out["by_montage"][m_name] = {
            "dim": D,
            "n_humans": 20,
            "auc_protocol": "Gain-invariant ROC AUC strictly on signed coordinate dot(xc, w) (no *K(t) order inflation), counterbalanced across both EO->EC and EC->EO chronological 56s block orders; live canonical CLR K(t) reported separately.",
            "n_heldout_unanchored_eval_windows_per_human_eo_ec": 48,
            "white_noise_pruning_control": wn_ctrl,
            "a1_clean_chronological_56s_dwell_eo_ec": {
                "counterbalanced_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in eo_cb.items()},
                "forward_EO_to_EC_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in eo_fwd.items()},
                "reversed_EC_to_EO_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in eo_rev.items()},
                "paired_20human_wilcoxon": eo_pairs,
            },
            "a1_clean_chronological_rest_vs_mi": {
                "mean_subject_auc": {a: round(float(np.mean(v)), 4) for a, v in mi_aucs.items()},
                "median_subject_auc": {a: round(float(np.median(v)), 4) for a, v in mi_aucs.items()},
                "paired_20human_wilcoxon": mi_pairs,
            },
            "a2_genuine_150deg_full_soD_drift_plus_2sigma_offset_under_56s_dwell": {
                "rotation_note": "Genuine coordinate-mixing full-SO(D) 150-degree block rotation (verified ||Q + I||_F/sqrt(D) > 0.50, ||Q - diag(Q)||_F/sqrt(D) > 0.35, ||Q^T Q - I||_F < 1e-10, NOT degenerate -I_D) + 2.0 sigma per-feature offset under counterbalanced 56s dwell.",
                "counterbalanced_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in d150_cb.items()},
                "forward_EO_to_EC_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in d150_fwd.items()},
                "reversed_EC_to_EO_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in d150_rev.items()},
                "mean_sym_live_K_end": {a: round(float(np.mean(v)), 4) for a, v in d150_K.items()},
                "mean_sym_rayleigh_c": {a: round(float(np.mean(v)), 4) for a, v in d150_c.items()},
                "paired_20human_wilcoxon": drift_pairs,
            },
            "a2_antipodal_180deg_minus_I_reference": {
                "note": "Explicitly labeled antipodal sign-flip (-I_D) + 2.0 sigma offset reference (zero coordinate mixing for even D).",
                "counterbalanced_mean_auc": {a: round(float(np.mean(v)), 4) for a, v in d180_cb.items()},
            },
        }
        out["closed_loop_per_subject_cache"][m_name] = per_subj_cl
        print(
            f"  [A {m_name:8s}] Clean 56s CB: Frz={np.mean(eo_cb['Frozen_PhaseSpace']):.4f} | "
            f"Ung={np.mean(eo_cb['Ungated_FastEMA_CLR']):.4f} | AncG(k2)={np.mean(eo_cb['AnchorGated_DualTimescale_CLR_k2']):.4f} | "
            f"150°SO(D)+2σ+56s CB: Frz={np.mean(d150_cb['Frozen_PhaseSpace']):.4f} | UngOja={np.mean(d150_cb['Ungated_BlindOja_CLR']):.4f} | "
            f"PureCent(k2)={np.mean(d150_cb['PureAnchorCentroid_k2']):.4f} | "
            f"AncG(k1/k2/k4)={np.mean(d150_cb['AnchorGated_DualTimescale_CLR_k1']):.4f}/"
            f"{np.mean(d150_cb['AnchorGated_DualTimescale_CLR_k2']):.4f}/"
            f"{np.mean(d150_cb['AnchorGated_DualTimescale_CLR_k4']):.4f} "
            f"(K_frz={np.mean(d150_K['Frozen_PhaseSpace']):.2f} vs K_anc2={np.mean(d150_K['AnchorGated_DualTimescale_CLR_k2']):.2f}, WN={wn_ctrl['K_anchor_gated_white_noise_end']:.2f})",
            flush=True,
        )

    holm_all = k8.holm_bonferroni(raw_pvals)
    for key, adj_p in holm_all.items():
        p_refs[key]["p_holm_family16_2s"] = float(adj_p)
    return out


# =============================================================================
# 3. PART B — `Edge 25b`: WORD ANCHORS VS. SENTENCE ANCHORS + A-OPTIMAL + `r^2` SCALING
# =============================================================================

def _parse_broderick_textgrid_words_and_sentences(
    tg_path: Path,
    pause_gap_sec: float = 0.25,
    min_sent_words: int = 5,
    max_sent_sec: float = 6.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    txt = tg_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'name\s*=\s*"words".*', txt, re.S)
    _check(m is not None, f"Could not find words tier in {tg_path.name}")
    block = m.group(0)
    raw_iv = re.findall(
        r"xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*\"([^\"]*)\"",
        block,
    )
    words: List[Dict[str, Any]] = []
    sentences: List[Dict[str, Any]] = []
    cur_words: List[str] = []
    cur_t0: Optional[float] = None
    cur_t1: float = 0.0

    def _flush() -> None:
        nonlocal cur_words, cur_t0, cur_t1
        if cur_t0 is not None and len(cur_words) >= min_sent_words and (cur_t1 - cur_t0) >= 1.5:
            sentences.append(
                {
                    "words": list(cur_words),
                    "text": " ".join(cur_words),
                    "t0": float(cur_t0),
                    "t1": float(cur_t1),
                    "dur": float(cur_t1 - cur_t0),
                }
            )
        cur_words = []
        cur_t0 = None

    for s_t0, s_t1, label in raw_iv:
        t0, t1 = float(s_t0), float(s_t1)
        w = label.strip().lower()
        if w in ("", "sil", "sp", "{lg}", "{ns}", "{cg}") or not re.match(r"^[a-z']+$", w):
            if (t1 - t0) >= pause_gap_sec:
                _flush()
            continue
        dur = t1 - t0
        if 0.08 <= dur <= 1.20:
            words.append({"word": w, "t0": t0, "t1": t1, "dur": dur})
        if cur_t0 is None:
            cur_t0 = t0
        cur_words.append(w)
        cur_t1 = t1
        if (cur_t1 - cur_t0) >= max_sent_sec and len(cur_words) >= min_sent_words:
            _flush()
    _flush()
    return words, sentences


def _embed_words_wave14a(
    words: Sequence[str],
    eng: k6.Wave14APurePhysicsEngine,
    Z_basis: np.ndarray,
    Z_mu: np.ndarray,
) -> Optional[np.ndarray]:
    vecs = []
    for w in words:
        tid = eng.word_to_tid(w)
        if tid is not None and 0 <= tid < Z_basis.shape[0]:
            vecs.append(Z_basis[tid] - Z_mu)
    if not vecs:
        return None
    return np.mean(vecs, axis=0)


def _eval_muse2_real_sentences_vs_words(
    way_dir: Path,
    eng: k6.Wave14APurePhysicsEngine,
    Z_pca_16: np.ndarray,
    Z_mu_16: np.ndarray,
) -> Dict[str, Any]:
    """
    [R2 P0-1, P0-3 FIXED] B1: Real live 4-channel Muse 2 hardware sentence anchors vs isolated words:
      - Zero-mean centers `S_raw` BEFORE unit normalization (`||S_emb4.mean(0)|| < 0.20`) and uses
        exact Umeyama scale-matched centering (NO degenerate `+ ml_u` collapse or `0.8486` mirage!);
      - Extracts strictly CAUSAL fold-train / calibration margins for Part D (`muse_eo_margins`,
        `muse_word_bin_margins` with ZERO test-label threshold peeking!).
    """
    s_paths = {
        "session_1": way_dir / "muse_sentence_dataset.npz",
        "session_2_canonical": way_dir / "muse_sentence_dataset_canonical.npz",
    }
    sent_order = [
        "The cat sleeps on the chair.",
        "A river flows through the valley.",
        "Music fills the quiet room.",
        "The sky is bright and clear.",
        "Fire warms the mountain cabin.",
    ]
    sent_to_id = {s: i for i, s in enumerate(sent_order)}

    # P0-3 FIX: Zero-mean center the 5 sentence embeddings BEFORE unit normalizing!
    S_raw = np.zeros((5, 4), dtype=np.float64)
    for i, st in enumerate(sent_order):
        toks = re.findall(r"[a-z]+", st.lower())
        v = _embed_words_wave14a(toks, eng, Z_pca_16[:, :4], Z_mu_16[:4])
        _check(v is not None, f"Failed to embed sentence {st}")
        S_raw[i] = v
    S_emb4 = _unit_rows(S_raw - S_raw.mean(axis=0, keepdims=True))
    _check(float(np.linalg.norm(S_emb4.mean(axis=0))) < 0.20, "S_emb4 must be approximately zero-mean centered!")

    sess_feats: Dict[str, Dict[str, np.ndarray]] = {}
    sess_y: Dict[str, np.ndarray] = {}
    for sname, spath in s_paths.items():
        z = np.load(spath, allow_pickle=True)
        trajs = z["eeg_trajs"]
        sents = [str(x) for x in z["sentences"]]
        fs = float(z["fs"])
        y = np.array([sent_to_id[s] for s in sents], dtype=int)
        f_stat, f_ps = [], []
        for tr in trajs:
            win_ps = np.stack(
                [k8._window_phase_space_descriptor(tr[w], fs, "LivingMind_PhaseSpace_Observer")[0] for w in range(len(tr))],
                axis=0,
            )
            win_st = np.stack(
                [k8._window_phase_space_descriptor(tr[w], fs, "Static_Snapshot_Cov")[0] for w in range(len(tr))],
                axis=0,
            )
            mid = len(tr) // 2
            f_ps.append(np.concatenate([win_ps.mean(axis=0), win_ps[mid:].mean(axis=0) - win_ps[:mid].mean(axis=0)]))
            f_stat.append(win_st.mean(axis=0))
        sess_feats[sname] = {
            "Static_Snapshot_Cov": np.stack(f_stat, axis=0),
            "LivingMind_PhaseSpace_Traj": np.stack(f_ps, axis=0),
        }
        sess_y[sname] = y

    def _eval_5way_and_pairwise(
        X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
        X_anc_tgt: Optional[np.ndarray] = None, y_anc_tgt: Optional[np.ndarray] = None,
        seed: int = 3100,
    ) -> Dict[str, Any]:
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-6
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        Y_tr_emb = S_emb4[y_tr]
        W, _ = _fit_gcv_ridge_multi(Z_tr, Y_tr_emb, np.geomspace(1e-1, 1e5, 25))
        U_te = Z_te @ W
        if X_anc_tgt is not None and y_anc_tgt is not None:
            # P0-3 FIX: Exact Umeyama scale-matched centering `(U_te - mb) @ Q + s_scale * ml`!
            U_anc = ((X_anc_tgt - mu) / sd) @ W
            mb_u, ml_u, Q_sync, s_u = _fit_umeyama_rigid(U_anc, S_emb4[y_anc_tgt])
            U_te = (U_te - mb_u) @ Q_sync + s_u * ml_u
        U_te_u = _unit_rows(U_te)
        sims = U_te_u @ S_emb4.T
        preds = np.argmax(sims, axis=1)
        acc5 = float(np.mean(preds == y_te))
        true_cos = np.array([sims[i, y_te[i]] for i in range(len(y_te))])
        pw_wins = [
            1.0 if sims[i, y_te[i]] > sims[i, j] else (0.5 if sims[i, y_te[i]] == sims[i, j] else 0.0)
            for i in range(len(y_te))
            for j in range(5)
            if j != y_te[i]
        ]
        pw_auc = float(np.mean(pw_wins))
        # Also verify non-degenerate prediction diversity (P0-3 fail-closed guard!)
        pair_cos = U_te_u @ U_te_u.T
        min_pair_cos = float(np.min(pair_cos))
        rng = np.random.default_rng(seed)
        null_acc, null_pw = [], []
        for _ in range(2000):
            yp = rng.permutation(y_te)
            null_acc.append(float(np.mean(preds == yp)))
            pw_n = [1.0 if sims[i, yp[i]] > sims[i, j] else 0.0 for i in range(len(yp)) for j in range(5) if j != yp[i]]
            null_pw.append(float(np.mean(pw_n)))
        return {
            "acc_5way": round(acc5, 4),
            "chance_5way": 0.20,
            "p_perm_acc_1s": round(float((1 + sum(a >= acc5 - 1e-12 for a in null_acc)) / 2001), 4),
            "pairwise_2way_auc": round(pw_auc, 4),
            "p_perm_2way_1s": round(float((1 + sum(a >= pw_auc - 1e-12 for a in null_pw)) / 2001), 4),
            "mean_true_cos": round(float(np.mean(true_cos)), 4),
            "min_pred_pairwise_cos": round(min_pair_cos, 4),
            "n_eval": int(len(y_te)),
        }

    within_sent: Dict[str, Any] = {}
    for sname in ("session_1", "session_2_canonical"):
        within_sent[sname] = {}
        y = sess_y[sname]
        rep0 = np.arange(0, len(y), 2)
        rep1 = np.arange(1, len(y), 2)
        for fk in ("Static_Snapshot_Cov", "LivingMind_PhaseSpace_Traj"):
            X = sess_feats[sname][fk]
            r01 = _eval_5way_and_pairwise(X[rep0], y[rep0], X[rep1], y[rep1], seed=3101)
            r10 = _eval_5way_and_pairwise(X[rep1], y[rep1], X[rep0], y[rep0], seed=3102)
            within_sent[sname][fk] = {
                "mean_acc_5way": round(0.5 * (r01["acc_5way"] + r10["acc_5way"]), 4),
                "mean_pairwise_2way_auc": round(0.5 * (r01["pairwise_2way_auc"] + r10["pairwise_2way_auc"]), 4),
                "mean_true_cos": round(0.5 * (r01["mean_true_cos"] + r10["mean_true_cos"]), 4),
                "rep0_to_rep1": r01,
                "rep1_to_rep0": r10,
            }

    cross_sent: Dict[str, Any] = {}
    for src, dst in (("session_1", "session_2_canonical"), ("session_2_canonical", "session_1")):
        pair_k = f"{src}_to_{dst}"
        cross_sent[pair_k] = {}
        y_src, y_dst = sess_y[src], sess_y[dst]
        rep0_d = np.arange(0, len(y_dst), 2)
        rep1_d = np.arange(1, len(y_dst), 2)
        for fk in ("Static_Snapshot_Cov", "LivingMind_PhaseSpace_Traj"):
            X_s, X_d = sess_feats[src][fk], sess_feats[dst][fk]
            frz_r1 = _eval_5way_and_pairwise(X_s, y_src, X_d[rep1_d], y_dst[rep1_d], seed=3201)
            frz_r0 = _eval_5way_and_pairwise(X_s, y_src, X_d[rep0_d], y_dst[rep0_d], seed=3202)
            anc_r1 = _eval_5way_and_pairwise(X_s, y_src, X_d[rep1_d], y_dst[rep1_d], X_d[rep0_d], y_dst[rep0_d], seed=3203)
            anc_r0 = _eval_5way_and_pairwise(X_s, y_src, X_d[rep0_d], y_dst[rep0_d], X_d[rep1_d], y_dst[rep1_d], seed=3204)
            _check(anc_r1["min_pred_pairwise_cos"] < 0.95 and anc_r0["min_pred_pairwise_cos"] < 0.95, "P0-3 collapse guard!")
            cross_sent[pair_k][f"{fk}__Frozen"] = {
                "mean_acc_5way": round(0.5 * (frz_r1["acc_5way"] + frz_r0["acc_5way"]), 4),
                "mean_pairwise_2way_auc": round(0.5 * (frz_r1["pairwise_2way_auc"] + frz_r0["pairwise_2way_auc"]), 4),
                "mean_true_cos": round(0.5 * (frz_r1["mean_true_cos"] + frz_r0["mean_true_cos"]), 4),
                "eval_rep1": frz_r1,
                "eval_rep0": frz_r0,
            }
            cross_sent[pair_k][f"{fk}__AnchorGated_O4_Umeyama"] = {
                "mean_acc_5way": round(0.5 * (anc_r1["acc_5way"] + anc_r0["acc_5way"]), 4),
                "mean_pairwise_2way_auc": round(0.5 * (anc_r1["pairwise_2way_auc"] + anc_r0["pairwise_2way_auc"]), 4),
                "mean_true_cos": round(0.5 * (anc_r1["mean_true_cos"] + anc_r0["mean_true_cos"]), 4),
                "eval_rep1_cal_rep0": anc_r1,
                "eval_rep0_cal_rep1": anc_r0,
            }

    word_sess = k8._eval_muse2_cross_session_hardware_drift(way_dir)
    eo_ec_muse = k8._eval_muse2_blocked_eo_ec(way_dir)

    # Strictly CAUSAL fold-train margins for Part D (P0-1 FIXED: ZERO test-label threshold leakage!)
    z_can = np.load(way_dir / "muse_word_dataset_canonical.npz", allow_pickle=True)
    X_eo_raw = np.asarray(z_can["rest_eo"], dtype=np.float64)
    X_ec_raw = np.asarray(z_can["rest_ec"], dtype=np.float64)
    fs_m = float(z_can["fs"])
    wlen_m = int(round(2.0 * fs_m))
    eo_m_f = np.stack(
        [k8._window_phase_space_descriptor(X_eo_raw[i * wlen_m : (i + 1) * wlen_m], fs_m, "LivingMind_PhaseSpace_Observer")[0] for i in range(len(X_eo_raw) // wlen_m)],
        axis=0,
    )
    ec_m_f = np.stack(
        [k8._window_phase_space_descriptor(X_ec_raw[i * wlen_m : (i + 1) * wlen_m], fs_m, "LivingMind_PhaseSpace_Observer")[0] for i in range(len(X_ec_raw) // wlen_m)],
        axis=0,
    )
    X_m_eoec = np.vstack([eo_m_f, ec_m_f])
    y_m_eoec = np.array([0] * len(eo_m_f) + [1] * len(ec_m_f), dtype=int)
    m_eo_margins = np.zeros(len(y_m_eoec), dtype=np.float64)
    n_eo_m, n_ec_m = len(eo_m_f), len(ec_m_f)
    for f in range(5):
        te = np.zeros(len(y_m_eoec), dtype=bool)
        te[np.array_split(np.arange(n_eo_m), 5)[f]] = True
        te[np.array_split(np.arange(n_ec_m), 5)[f] + n_eo_m] = True
        tr = ~te
        wm, mum, sdm, thr_tr = _fit_ridge_binary_clf(X_m_eoec[tr], y_m_eoec[tr])
        m_eo_margins[te] = (((X_m_eoec[te] - mum) / sdm) @ _unit_vec(wm)) - thr_tr

    # Real Muse 2 single-word held-out causal calibration-threshold margins (P0-1 FIXED!)
    X_w_can = np.asarray(z_can["eeg_windows"][:, :1024, :], dtype=np.float64)
    vocab_map = {"FIRE": 0, "MOUNTAIN": 1, "MUSIC": 2, "RIVER": 3}
    y_w_can = np.array([vocab_map[str(w)] for w in z_can["words"]], dtype=int)
    ph_w_can = np.array([str(p) for p in z_can["phases"]])
    f_w_can = np.stack(
        [k8._window_phase_space_descriptor(X_w_can[i], fs_m, "LivingMind_PhaseSpace_Observer")[0] for i in range(len(X_w_can))],
        axis=0,
    )
    tr_w = ph_w_can == "calib"
    te_w = ph_w_can == "test"
    yb_w = (y_w_can >= 2).astype(int)
    ww_b, muw_b, sdw_b, thr_w_cal = _fit_ridge_binary_clf(f_w_can[tr_w], yb_w[tr_w])
    muse_word_bin_margins = (((f_w_can[te_w] - muw_b) / sdw_b) @ _unit_vec(ww_b)) - thr_w_cal
    muse_word_bin_y = yb_w[te_w]

    print(
        f"  [B1 Real Muse 2 Sentences (centered S_emb4, Umeyama)] Within PS: "
        f"S1={within_sent['session_1']['LivingMind_PhaseSpace_Traj']['mean_acc_5way']:.2f} "
        f"(2w={within_sent['session_1']['LivingMind_PhaseSpace_Traj']['mean_pairwise_2way_auc']:.3f}), "
        f"S2={within_sent['session_2_canonical']['LivingMind_PhaseSpace_Traj']['mean_acc_5way']:.2f} "
        f"(2w={within_sent['session_2_canonical']['LivingMind_PhaseSpace_Traj']['mean_pairwise_2way_auc']:.3f}) | "
        f"Cross S1->S2 Frz 2w={cross_sent['session_1_to_session_2_canonical']['LivingMind_PhaseSpace_Traj__Frozen']['mean_pairwise_2way_auc']:.3f} vs "
        f"UmeyO4 2w={cross_sent['session_1_to_session_2_canonical']['LivingMind_PhaseSpace_Traj__AnchorGated_O4_Umeyama']['mean_pairwise_2way_auc']:.3f} "
        f"(cos={cross_sent['session_1_to_session_2_canonical']['LivingMind_PhaseSpace_Traj__AnchorGated_O4_Umeyama']['mean_true_cos']:+.3f})",
        flush=True,
    )
    return {
        "n_sentences_per_session": 5,
        "n_reps_per_sentence": 2,
        "sentences": sent_order,
        "sentence_embedding_mean_norm_after_centering": round(float(np.linalg.norm(S_emb4.mean(axis=0))), 4),
        "within_session_leave_one_rep_out": within_sent,
        "cross_session_transfer": cross_sent,
        "real_muse2_isolated_4word_cross_session_ref": word_sess["cross_session_summary"],
        "real_muse2_eo_ec_ref": eo_ec_muse["arms"]["LivingMind_PhaseSpace_Observer"],
        "_part_d_cache": {
            "muse_eo_margins": m_eo_margins,
            "muse_eo_y": y_m_eoec,
            "muse_word_bin_margins": muse_word_bin_margins,
            "muse_word_bin_y": muse_word_bin_y,
        },
    }


def _select_a_optimal_anchors(Y: np.ndarray, M: int, seed: int = 4100) -> Tuple[np.ndarray, float, float]:
    """Greedy A-optimal farthest-leverage anchor selector minimizing Tr((Y_S^T Y_S + eps I)^-1)."""
    N, r = Y.shape
    M_use = min(M, N)
    norms = np.sum(Y * Y, axis=1)
    chosen = [int(np.argmax(norms))]
    used = np.zeros(N, dtype=bool)
    used[chosen[0]] = True
    G_inv = np.linalg.inv(np.outer(Y[chosen[0]], Y[chosen[0]]) + 1e-2 * np.eye(r))
    for _ in range(1, M_use):
        GY = Y @ G_inv
        num = np.sum(GY * GY, axis=1)
        den = 1.0 + np.sum(GY * Y, axis=1)
        gain = np.where(used, -1.0, num / np.maximum(den, 1e-9))
        best = int(np.argmax(gain))
        chosen.append(best)
        used[best] = True
        y = Y[best]
        Gy = G_inv @ y
        G_inv = G_inv - np.outer(Gy, Gy) / (1.0 + float(np.dot(y, Gy)))
    idx = np.array(chosen, dtype=int)
    G = Y[idx].T @ Y[idx] + 1e-3 * np.eye(r)
    ev = np.linalg.eigvalsh(G)
    return idx, float(np.sum(1.0 / np.maximum(ev, 1e-9))), float(ev[-1] / max(ev[0], 1e-9))


def _select_clustered_unbalanced_anchors(Y: np.ndarray, M: int, seed: int = 4100) -> Tuple[np.ndarray, float, float]:
    """Unbalanced clustered anchor baseline (M sentences nearest to one semantic hub)."""
    N, r = Y.shape
    M_use = min(M, N)
    rng = np.random.default_rng(seed)
    hub = _unit_vec(rng.standard_normal(r))
    idx = np.argsort(-(_unit_rows(Y) @ hub))[:M_use]
    G = Y[idx].T @ Y[idx] + 1e-3 * np.eye(r)
    ev = np.linalg.eigvalsh(G)
    return idx, float(np.sum(1.0 / np.maximum(ev, 1e-9))), float(ev[-1] / max(ev[0], 1e-9))


def run_part_b2_broderick_word_vs_sentence_anchors(
    cache_hd: Path,
    audio_dir: Path,
    eng: k6.Wave14APurePhysicsEngine,
    Z_pca_64: np.ndarray,
    Z_mu_64: np.ndarray,
) -> Dict[str, Any]:
    """
    [R2 P1-4, P2-3 FIXED] B2 (`Edge 25b`): Broderick ds004408 24 chapters (`sub-002` x12, `sub-004` x6,
    `sub-005` x6, `128ch -> 32ch -> 16ch -> muse_4ch`) with non-cancelling Hermitian log-power +
    Kuramoto spatial synchrony `R_b`; explicitly marks `r = 8` as `preregistered_primary_rank` and
    exports ALL 3 humans' (24 chapters!) held-out causal speech-match margins for Part D!
    """
    print("\n=== PART B2: Broderick 24ch Word vs. Sentence vs. A-Optimal Anchors into Living Mind (`Edge 25b`) ===", flush=True)
    tg_dir = cache_hd / "broderick_ds004408" / "stimuli"
    subsets = k8.load_biosemi128_subsets(cache_hd)
    cohort = [("sub-002", list(range(1, 13))), ("sub-004", list(range(1, 7))), ("sub-005", list(range(1, 7)))]

    tg_parsed = {rnum: _parse_broderick_textgrid_words_and_sentences(tg_dir / f"audio{rnum:02d}.TextGrid") for rnum in range(1, 13)}
    brod_dir = cache_hd / "broderick_ds004408"
    clean64_dir = k8._resolve_broderick_clean64_cache()
    raw_runs: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sub, rnums in cohort:
        for rnum in rnums:
            X64, env_bp, env_onset, _, _ = k8.load_broderick_run_64hz_raw(brod_dir, audio_dir, sub, rnum, clean64_dir=clean64_dir)
            raw_runs[(sub, rnum)] = (X64, env_bp, env_onset)

    fs = 64.0
    lag_samp = 10
    freqs_ps = (1.2, 2.0, 3.2, 5.0, 7.8, 11.5, 16.5, 23.0)
    out: Dict[str, Any] = {
        "preregistered_primary_rank": 8,
        "holm_note": "Family-12 Holm-Bonferroni covers the 3 primary paired contrasts x 4 montages at pre-registered primary rank r=8; auxiliary ranks r=4, 16, 64 report exploratory unadjusted Wilcoxon p-values.",
        "by_montage": {},
        "_part_c2_eeg_cache": {},
        "_part_d_brod_cache": {},
    }
    raw_pvals: Dict[str, float] = {}
    p_refs: Dict[str, Dict[str, Any]] = {}

    for m_name in ("muse_4ch", "16ch", "32ch", "128ch"):
        t_m = time.perf_counter()
        ch_idx = subsets[m_name]
        sent_X: Dict[Tuple[str, int], np.ndarray] = {}
        sent_Y64: Dict[Tuple[str, int], np.ndarray] = {}
        sent_acoust: Dict[Tuple[str, int], np.ndarray] = {}
        sent_meta: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        word_X: Dict[Tuple[str, int], np.ndarray] = {}
        word_Y64: Dict[Tuple[str, int], np.ndarray] = {}
        snap_sent_X: Dict[Tuple[str, int], np.ndarray] = {}

        lat_ms_per_step = 0.0
        for sub, rnums in cohort:
            for rnum in rnums:
                X64_full, env_bp, env_onset = raw_runs[(sub, rnum)]
                t_lat0 = time.perf_counter()
                X_bp = k8.subset_strict_causal_bandpass_64hz(X64_full, ch_idx)
                U_ps = k8.causal_complex_phase_space_bank(X_bp, fs=fs, freqs_hz=freqs_ps, q_factor=3.0)
                mag2 = (U_ps.real * U_ps.real) + (U_ps.imag * U_ps.imag)
                log_p = np.log(mag2 + 1e-6).reshape(len(X_bp), -1)
                kur_R = np.abs(np.mean(U_ps / np.sqrt(mag2 + 1e-9), axis=2))
                F_ps = np.hstack([log_p, kur_R])
                F_snap = np.log(X_bp * X_bp + 1e-6)
                if sub == "sub-002" and rnum == 1:
                    proj_dummy = np.ones((F_ps.shape[1], 16), dtype=np.float64) / math.sqrt(F_ps.shape[1])
                    _ = F_ps @ proj_dummy
                    lat_ms_per_step = 1000.0 * (time.perf_counter() - t_lat0) / max(len(X_bp), 1)
                T_len = len(F_ps)
                w_list, s_list = tg_parsed[rnum]

                sx, sy, sa, sm, sx_snap = [], [], [], [], []
                for s_item in s_list:
                    i0 = int(round(s_item["t0"] * fs)) + lag_samp
                    i1 = int(round(s_item["t1"] * fs)) + lag_samp
                    if i0 < 320 or i1 > T_len - 320 or i1 <= i0 + 16:
                        continue
                    emb = _embed_words_wave14a(s_item["words"], eng, Z_pca_64, Z_mu_64)
                    if emb is None:
                        continue
                    sx.append(F_ps[i0:i1].mean(axis=0))
                    sx_snap.append(F_snap[i0:i1].mean(axis=0))
                    sy.append(emb)
                    e_seg = env_bp[max(i0 - lag_samp, 0) : max(i1 - lag_samp, 1)]
                    o_seg = env_onset[max(i0 - lag_samp, 0) : max(i1 - lag_samp, 1)]
                    sa.append(
                        np.array(
                            [float(np.mean(e_seg)), float(np.std(e_seg)), float(np.mean(o_seg)), float(len(s_item["words"]) / max(s_item["dur"], 0.1)), float(s_item["dur"])],
                            dtype=np.float64,
                        )
                    )
                    sm.append(s_item)
                sent_X[(sub, rnum)] = np.stack(sx, axis=0)
                snap_sent_X[(sub, rnum)] = np.stack(sx_snap, axis=0)
                sent_Y64[(sub, rnum)] = np.stack(sy, axis=0)
                sent_acoust[(sub, rnum)] = np.stack(sa, axis=0)
                sent_meta[(sub, rnum)] = sm

                wx, wy = [], []
                for w_item in w_list:
                    i0 = int(round(w_item["t0"] * fs)) + lag_samp
                    i1 = max(i0 + 4, int(round(w_item["t1"] * fs)) + lag_samp)
                    if i0 < 320 or i1 > T_len - 320:
                        continue
                    emb = _embed_words_wave14a([w_item["word"]], eng, Z_pca_64, Z_mu_64)
                    if emb is None:
                        continue
                    wx.append(F_ps[i0:i1].mean(axis=0))
                    wy.append(emb)
                word_X[(sub, rnum)] = np.stack(wx, axis=0)
                word_Y64[(sub, rnum)] = np.stack(wy, axis=0)

        rank_results: Dict[str, Any] = {}
        sub002_r16_preds: Dict[int, Dict[str, Any]] = {}
        # P1-4 FIX: Collect ALL 3 subjects (24 chapters!) per-subject causal cosine margins for Part D!
        brod_all3_cl: Dict[str, Dict[str, List[float]]] = {
            sub: {"margins": [], "y": []} for sub, _ in cohort
        }

        for rank_r in (4, 8, 16, 64):
            arms_cos: Dict[str, List[float]] = {
                "StaticSnap_SentenceAnchors": [],
                "PhaseSpace_IsolatedWordAnchors": [],
                "PhaseSpace_SentenceAnchors_Full": [],
                "PhaseSpace_SentenceAnchors_Deconfounded": [],
                "PhaseSpace_AOptimal_M24": [],
                "PhaseSpace_Clustered_M24": [],
            }
            arms_2way: Dict[str, List[float]] = {k: [] for k in arms_cos}
            tr_inv_aopt_l, tr_inv_clus_l = [], []
            cond_aopt_l, cond_clus_l = [], []

            for sub, rnums in cohort:
                for hold_r in rnums:
                    tr_rs = [r for r in rnums if r != hold_r]
                    Xte_s = sent_X[(sub, hold_r)]
                    Xte_snap = snap_sent_X[(sub, hold_r)]
                    Yte_s = sent_Y64[(sub, hold_r)][:, :rank_r]
                    Ate_s = sent_acoust[(sub, hold_r)]

                    Xtr_s = np.vstack([sent_X[(sub, r)] for r in tr_rs])
                    Xtr_snap = np.vstack([snap_sent_X[(sub, r)] for r in tr_rs])
                    Ytr_s = np.vstack([sent_Y64[(sub, r)][:, :rank_r] for r in tr_rs])
                    Atr_s = np.vstack([sent_acoust[(sub, r)] for r in tr_rs])
                    Xtr_w = np.vstack([word_X[(sub, r)] for r in tr_rs])
                    Ytr_w = np.vstack([word_Y64[(sub, r)][:, :rank_r] for r in tr_rs])

                    mu_s, sd_s = Xtr_s.mean(axis=0), Xtr_s.std(axis=0) + 1e-6
                    mu_y = Ytr_s.mean(axis=0)
                    Ztr_s = (Xtr_s - mu_s) / sd_s
                    Zte_s = (Xte_s - mu_s) / sd_s
                    Ytr_sc = Ytr_s - mu_y
                    Yte_sc = Yte_s - mu_y

                    mu_a, sd_a = Atr_s.mean(axis=0), Atr_s.std(axis=0) + 1e-6
                    A_tr_z = (Atr_s - mu_a) / sd_a
                    A_te_z = (Ate_s - mu_a) / sd_a
                    W_ac, _ = _fit_gcv_ridge_multi(A_tr_z, Ytr_sc, np.geomspace(1e-2, 1e3, 15))
                    Ytr_deconf = Ytr_sc - A_tr_z @ W_ac
                    Yte_deconf = Yte_sc - A_te_z @ W_ac

                    def _score_pred(Y_hat: np.ndarray, Y_true: np.ndarray) -> Tuple[float, float]:
                        Uh = _unit_rows(Y_hat)
                        Ut = _unit_rows(Y_true)
                        sim = Uh @ Ut.T
                        diag = np.diag(sim)
                        n_s = len(diag)
                        if n_s < 2:
                            return float(np.mean(diag)), 0.5
                        wins = (diag[:, None] > sim).astype(np.float64) + 0.5 * (diag[:, None] == sim).astype(np.float64)
                        np.fill_diagonal(wins, 0.0)
                        return float(np.mean(diag)), float(np.sum(wins) / (n_s * (n_s - 1)))

                    mu_sn, sd_sn = Xtr_snap.mean(axis=0), Xtr_snap.std(axis=0) + 1e-6
                    W_sn, _ = _fit_gcv_ridge_multi((Xtr_snap - mu_sn) / sd_sn, Ytr_sc, np.geomspace(1e-1, 1e5, 21))
                    c_sn, a_sn = _score_pred(((Xte_snap - mu_sn) / sd_sn) @ W_sn, Yte_sc)
                    arms_cos["StaticSnap_SentenceAnchors"].append(c_sn)
                    arms_2way["StaticSnap_SentenceAnchors"].append(a_sn)

                    if len(Xtr_w) > 1500:
                        step_w = max(1, len(Xtr_w) // 1500)
                        Xw_use, Yw_use = Xtr_w[::step_w], Ytr_w[::step_w]
                    else:
                        Xw_use, Yw_use = Xtr_w, Ytr_w
                    mu_w, sd_w = Xw_use.mean(axis=0), Xw_use.std(axis=0) + 1e-6
                    mu_yw = Yw_use.mean(axis=0)
                    W_w, _ = _fit_gcv_ridge_multi((Xw_use - mu_w) / sd_w, Yw_use - mu_yw, np.geomspace(1e-1, 1e5, 21))
                    c_w, a_w = _score_pred(((Xte_s - mu_w) / sd_w) @ W_w, Yte_sc)
                    arms_cos["PhaseSpace_IsolatedWordAnchors"].append(c_w)
                    arms_2way["PhaseSpace_IsolatedWordAnchors"].append(a_w)

                    W_s, _ = _fit_gcv_ridge_multi(Ztr_s, Ytr_sc, np.geomspace(1e-1, 1e5, 21))
                    Yhat_s = Zte_s @ W_s
                    c_s, a_s = _score_pred(Yhat_s, Yte_sc)
                    arms_cos["PhaseSpace_SentenceAnchors_Full"].append(c_s)
                    arms_2way["PhaseSpace_SentenceAnchors_Full"].append(a_s)

                    if rank_r == 16 and m_name in ("128ch", "muse_4ch"):
                        if sub == "sub-002":
                            sub002_r16_preds[hold_r] = {
                                "Yhat_s": Yhat_s,
                                "Ytrue_s": Yte_sc,
                                "sent_meta": sent_meta[(sub, hold_r)],
                            }
                        # Causal fixed prior threshold = 0.0 on centered unit cosine (ZERO test threshold leak!)
                        Uh = _unit_rows(Yhat_s)
                        Ut = _unit_rows(Yte_sc)
                        pos_sc = np.sum(Uh * Ut, axis=1)
                        neg_sc = np.sum(Uh * np.roll(Ut, len(Ut) // 2, axis=0), axis=1)
                        brod_all3_cl[sub]["margins"].extend(pos_sc.tolist() + neg_sc.tolist())
                        brod_all3_cl[sub]["y"].extend([1] * len(pos_sc) + [0] * len(neg_sc))

                    W_dec, _ = _fit_gcv_ridge_multi(Ztr_s, Ytr_deconf, np.geomspace(1e-1, 1e5, 21))
                    c_d, a_d = _score_pred(Zte_s @ W_dec, Yte_deconf)
                    arms_cos["PhaseSpace_SentenceAnchors_Deconfounded"].append(c_d)
                    arms_2way["PhaseSpace_SentenceAnchors_Deconfounded"].append(a_d)

                    idx_ao, tr_ao, cond_ao = _select_a_optimal_anchors(Ytr_sc, M=24, seed=4100 + hold_r)
                    idx_cl, tr_cl, cond_cl = _select_clustered_unbalanced_anchors(Ytr_sc, M=24, seed=4100 + hold_r)
                    tr_inv_aopt_l.append(tr_ao); tr_inv_clus_l.append(tr_cl)
                    cond_aopt_l.append(cond_ao); cond_clus_l.append(cond_cl)

                    W_ao, _ = _fit_gcv_ridge_multi(Ztr_s[idx_ao], Ytr_sc[idx_ao], np.geomspace(1e-1, 1e5, 21))
                    c_ao, a_ao = _score_pred(Zte_s @ W_ao, Yte_sc)
                    arms_cos["PhaseSpace_AOptimal_M24"].append(c_ao)
                    arms_2way["PhaseSpace_AOptimal_M24"].append(a_ao)

                    W_cl, _ = _fit_gcv_ridge_multi(Ztr_s[idx_cl], Ytr_sc[idx_cl], np.geomspace(1e-1, 1e5, 21))
                    c_cl, a_cl = _score_pred(Zte_s @ W_cl, Yte_sc)
                    arms_cos["PhaseSpace_Clustered_M24"].append(c_cl)
                    arms_2way["PhaseSpace_Clustered_M24"].append(a_cl)

            p_sent_vs_word = k8.paired_wilcoxon_and_boot_ci(
                np.array(arms_2way["PhaseSpace_SentenceAnchors_Full"]), np.array(arms_2way["PhaseSpace_IsolatedWordAnchors"]), seed=4201 + rank_r
            )
            p_aopt_vs_clus = k8.paired_wilcoxon_and_boot_ci(
                np.array(arms_2way["PhaseSpace_AOptimal_M24"]), np.array(arms_2way["PhaseSpace_Clustered_M24"]), seed=4202 + rank_r
            )
            p_sent_vs_snap = k8.paired_wilcoxon_and_boot_ci(
                np.array(arms_2way["PhaseSpace_SentenceAnchors_Full"]), np.array(arms_2way["StaticSnap_SentenceAnchors"]), seed=4203 + rank_r
            )
            if rank_r == 8:
                for pk, pv in (("Sent_vs_Word", p_sent_vs_word), ("AOpt_vs_Clustered", p_aopt_vs_clus), ("Sent_vs_StaticSnap", p_sent_vs_snap)):
                    fkey = f"{m_name}__r8__{pk}"
                    raw_pvals[fkey] = float(pv["p_wilcoxon_2s"])
                    p_refs[fkey] = pv

            rank_results[f"r={rank_r}"] = {
                "is_preregistered_primary_rank": bool(rank_r == 8),
                "mean_cos_24ch": {k: round(float(np.mean(v)), 4) for k, v in arms_cos.items()},
                "mean_2way_auc_24ch": {k: round(float(np.mean(v)), 4) for k, v in arms_2way.items()},
                "a_optimal_gram_tr_inv_mean": round(float(np.mean(tr_inv_aopt_l)), 3),
                "clustered_gram_tr_inv_mean": round(float(np.mean(tr_inv_clus_l)), 3),
                "a_optimal_gram_cond_mean": round(float(np.mean(cond_aopt_l)), 2),
                "clustered_gram_cond_mean": round(float(np.mean(cond_clus_l)), 2),
                "paired_24ch_2way_auc": {
                    "Sentence_vs_Word": p_sent_vs_word,
                    "AOptimal_M24_vs_Clustered_M24": p_aopt_vs_clus,
                    "Sentence_vs_StaticSnap": p_sent_vs_snap,
                    "Sentence_Full_vs_Chance05": k8.paired_wilcoxon_and_boot_ci(np.array(arms_2way["PhaseSpace_SentenceAnchors_Full"]), np.full(24, 0.50), seed=4204 + rank_r),
                    "Deconfounded_SemanticResid_vs_Chance05": k8.paired_wilcoxon_and_boot_ci(np.array(arms_2way["PhaseSpace_SentenceAnchors_Deconfounded"]), np.full(24, 0.50), seed=4205 + rank_r),
                },
            }

        out["by_montage"][m_name] = {
            "n_chapters": 24,
            "realtime_cpu_ms_per_64hz_tick": round(lat_ms_per_step, 4),
            "realtime_budget_ms_at_64hz": 15.625,
            "realtime_feasible": bool(lat_ms_per_step < 15.625),
            "by_rank": rank_results,
            "elapsed_sec": round(time.perf_counter() - t_m, 2),
        }
        if m_name in ("128ch", "muse_4ch"):
            out["_part_c2_eeg_cache"][m_name] = sub002_r16_preds
            out["_part_d_brod_cache"][m_name] = {
                sub: {"margins": np.array(v["margins"], dtype=np.float64), "y": np.array(v["y"], dtype=int)}
                for sub, v in brod_all3_cl.items()
            }
        r8 = rank_results["r=8"]["mean_2way_auc_24ch"]
        r64 = rank_results["r=64"]["mean_2way_auc_24ch"]
        print(
            f"  [B2 {m_name:8s}] ({time.perf_counter()-t_m:.1f}s, {lat_ms_per_step:.3f}ms/tick) r=8 2-way AUC: "
            f"Snap={r8['StaticSnap_SentenceAnchors']:.4f} | Word={r8['PhaseSpace_IsolatedWordAnchors']:.4f} | "
            f"Sent={r8['PhaseSpace_SentenceAnchors_Full']:.4f} | Deconf={r8['PhaseSpace_SentenceAnchors_Deconfounded']:.4f} | "
            f"AOpt24={r8['PhaseSpace_AOptimal_M24']:.4f} vs Clus24={r8['PhaseSpace_Clustered_M24']:.4f} | (r=64 Sent={r64['PhaseSpace_SentenceAnchors_Full']:.4f})",
            flush=True,
        )

    holm_b2 = k8.holm_bonferroni(raw_pvals)
    for key, adj_p in holm_b2.items():
        p_refs[key]["p_holm_family12_2s"] = float(adj_p)
    return out


# =============================================================================
# 4. PART C — `Edge 25c`: LIVE ZERO-NN LIVING MIND `Wave 14A + Edge 23` STEERING
# =============================================================================

class PurePhysicsZeroMKN4Evaluator:
    """100% Zero-NN, Zero-`MKN-4` semantic evaluator in `0%`-overlap `WT-103 CC_dirJW_50K` & `conv256`."""

    def __init__(self, eng: k6.Wave14APurePhysicsEngine) -> None:
        self.eng = eng
        self.wt103_atlas = k6.PurePhysics50KAtlas()
        self.wt103_mu = self.wt103_atlas.Z_concat[:5000].mean(axis=0)
        da = np.load(k6._k3_mod.OUT_ATLAS_NPZ)
        self.conv_Z = np.hstack(
            [da["U_out"].astype(np.float64) / math.sqrt(2.0), da["W_in"].astype(np.float64) / math.sqrt(2.0)]
        )
        self.conv_cnt = da["tok_counts"].astype(np.float64)
        self.conv_idf = da["idf"].astype(np.float64)
        open_c = (self.conv_idf > 6.8) & (self.conv_cnt > 0)
        self.conv_mu = self.conv_Z[open_c].mean(axis=0)

    def _embed_wt103(self, text: str) -> np.ndarray:
        words = re.findall(r"[a-z]+", text.lower())
        vecs = []
        n_wt = len(self.wt103_atlas.Z_concat)
        for w in words:
            tid = self.wt103_atlas.word_to_token_id(w)
            if tid is not None and 0 <= tid < n_wt:
                vecs.append(self.wt103_atlas.Z_concat[tid] - self.wt103_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def _embed_conv256(self, text: str) -> np.ndarray:
        words = re.findall(r"[a-z]+", text.lower())
        vecs = []
        for w in words:
            tid = self.eng.word_to_tid(w)
            if tid is not None and self.conv_cnt[tid] > 0:
                vecs.append(self.conv_Z[tid] - self.conv_mu)
        return _unit_vec(np.mean(vecs, axis=0)) if vecs else np.zeros(256, dtype=np.float64)

    def evaluate_records(self, records: List[Dict[str, Any]], tel: Dict[str, Any]) -> Tuple[Dict[str, Any], np.ndarray]:
        n = len(records)
        H_wt = np.stack([self._embed_wt103(r["hyp_text"]) for r in records], axis=0)
        T_wt = np.stack([self._embed_wt103(r["gt_text"]) for r in records], axis=0)
        H_cv = np.stack([self._embed_conv256(r["hyp_text"]) for r in records], axis=0)
        T_cv = np.stack([self._embed_conv256(r["gt_text"]) for r in records], axis=0)

        sim_wt = H_wt @ T_wt.T
        cos_wt = np.diag(sim_wt)
        off_wt = (np.sum(sim_wt, axis=1) - cos_wt) / max(n - 1, 1)
        excess_wt = cos_wt - off_wt
        wins_wt = (cos_wt[:, None] > sim_wt).astype(np.float64) + 0.5 * (cos_wt[:, None] == sim_wt).astype(np.float64)
        np.fill_diagonal(wins_wt, 0.0)
        auc2_wt = float(np.sum(wins_wt) / max(n * (n - 1), 1))

        sim_cv = H_cv @ T_cv.T
        cos_cv = np.diag(sim_cv)
        off_cv = (np.sum(sim_cv, axis=1) - cos_cv) / max(n - 1, 1)
        excess_cv = cos_cv - off_cv
        wins_cv = (cos_cv[:, None] > sim_cv).astype(np.float64) + 0.5 * (cos_cv[:, None] == sim_cv).astype(np.float64)
        np.fill_diagonal(wins_cv, 0.0)
        auc2_cv = float(np.sum(wins_cv) / max(n * (n - 1), 1))

        gen_nlls = np.array([float(r["w14a_gen_nll"]) for r in records], dtype=np.float64)
        rep3_l = []
        for r in records:
            ws = re.findall(r"[a-z]+", r["hyp_text"].lower())
            if len(ws) >= 4:
                tris = [tuple(ws[i : i + 3]) for i in range(len(ws) - 2)]
                rep3_l.append(1.0 - len(set(tris)) / len(tris))
            else:
                rep3_l.append(0.0)

        summary = {
            "n_segments": int(n),
            "wt103_0pct_overlap_cos_mean": round(float(np.mean(cos_wt)), 4),
            "wt103_0pct_overlap_excess_mean": round(float(np.mean(excess_wt)), 4),
            "wt103_0pct_overlap_2way_auc": round(auc2_wt, 4),
            "conv256_0pct_overlap_cos_mean": round(float(np.mean(cos_cv)), 4),
            "conv256_0pct_overlap_excess_mean": round(float(np.mean(excess_cv)), 4),
            "conv256_0pct_overlap_2way_auc": round(auc2_cv, 4),
            "wave14a_expected_ce_ppl": tel["expected_ce_ppl"],
            "wave14a_realized_gen_ppl": round(float(math.exp(min(float(np.mean(gen_nlls)), 20.0))), 2),
            "kappa_budget_used": tel["kappa_budget"],
            "mean_slot_kl": tel["mean_slot_kl"],
            "max_skeleton_kl": tel["max_skeleton_kl"],
            "max_fiber_marginal_err": tel["max_fiber_marginal_err"],
            "edge23d_uniform_ceiling_holds": tel["edge23d_uniform_ceiling_holds"],
            "rep3_rate": round(float(np.mean(rep3_l)), 4),
        }
        return summary, excess_wt


def run_part_c_live_living_mind_steering(
    eng: k6.Wave14APurePhysicsEngine,
    ev_zero: PurePhysicsZeroMKN4Evaluator,
    Z_pca_16: np.ndarray,
    Z_mu_16: np.ndarray,
    brod_c2_cache: Dict[str, Dict[int, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    [R2 P0-2, P0-4, P1-3, P2-1, P2-2 FIXED] Part C (`Edge 25c`): Real-Time Brain-Synced Steering of
    Living Mind's REAL `Wave 14A + Edge 23` 128-Fiber Engine (`kappa_max = 2.0`, `beam = 2`, ZERO `MKN-4`).
      - Strictly out-of-sample 8-fold CV predictions on `CAL_STORIES` (`P2-2`);
      - Exact Umeyama scale-matched centering `(X - mb) @ Q + s_scale * ml` (`P0-2`);
      - Genuine strictly-blind online subspace Rayleigh `CLR` (`dK/dt != 0`) modulating live `kappa_eff`
        during Living Mind generation + `N(0, I_16)` white-noise pruning control (`P0-4`);
      - Oracle post-hoc diagnostics explicitly prefixed `oracle_posthoc_` (`P0-4`);
      - Full Holm-corrected C1 paired comparison matrix (`P1-3`).
    """
    print("\n=== PART C: Live Zero-NN Living Mind `Wave 14A + Edge 23` Fiber-Gauge Steering (`Edge 25c`) ===", flush=True)
    manifest = json.load(open(k6._j1_mod.MANIFEST_PATH, "r", encoding="utf-8"))
    all_28 = list(manifest["stories"])
    train24 = [s for s in all_28 if s not in k6.TEST_STORIES]
    fmri_a = k6.load_subject_fmri("UTS01", all_28)
    T_by_story = {s: len(fmri_a[s]) for s in all_28}
    S_2048: Dict[str, np.ndarray] = {}
    S_hk256: Dict[str, np.ndarray] = {}
    mask_a: Dict[str, np.ndarray] = {}
    for s in all_28:
        S_2048[s], mask_a[s] = eng.build_tr_series(s, T_by_story[s], eng.Z_2048_f32)
        S_hk256[s], _ = eng.build_tr_series(s, T_by_story[s], eng.hk256)

    r_steer = 16
    folds = [train24[i::8] for i in range(8)]
    oos_by_story: Dict[str, np.ndarray] = {}
    oos_p, oos_y = [], []
    for vf in folds:
        tf = [s for s in train24 if s not in vf]
        _, m2048 = k6._fit_uts01_stage2_dual(tf, fmri_a, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
        for s in vf:
            pr64 = m2048["predict_a"](s)[:, :64]
            oos_by_story[s] = pr64
            oos_p.append(pr64[mask_a[s], :r_steer])
            oos_y.append((S_2048[s] - m2048["y_mu"])[mask_a[s], :r_steer])
    P_cat, Y_cat = np.vstack(oos_p), np.vstack(oos_y)
    w_w = np.clip(np.mean(P_cat * Y_cat, axis=0) / (np.mean(P_cat * P_cat, axis=0) + 1e-12), 0.0, 1.5)
    w_sqrt = np.sqrt(np.maximum(w_w, 0.0))

    _, s2_full = k6._fit_uts01_stage2_dual(train24, fmri_a, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
    Z2k_c = eng.Z_2048_f32.astype(np.float64) - s2_full["y_mu"]
    E_tok_r16 = _unit_rows(Z2k_c[:, :r_steer] * w_sqrt[None, :])

    # P2-2 FIX: Strictly OUT-OF-SAMPLE 8-fold CV predictions on CAL_STORIES (zero in-sample calibration bias!)
    Z_cal_brain = {s: oos_by_story[s][:, :r_steer] * w_sqrt[None, :] for s in k6.CAL_STORIES}
    Z_cal_lang = {s: (S_2048[s] - s2_full["y_mu"])[:, :r_steer] * w_sqrt[None, :] for s in k6.CAL_STORIES}
    Z_te_true = {s: s2_full["predict_a"](s)[:, :r_steer] * w_sqrt[None, :] for s in k6.TEST_STORIES}

    rng_c1 = np.random.default_rng(9301)
    Q_secret_16 = _full_so_rotation_matrix(r_steer, math.radians(150.0), rng_c1)
    tr_std_16 = np.vstack([Z_cal_brain[s] for s in k6.CAL_STORIES]).std(axis=0)
    mu_drift_16 = 1.5 * tr_std_16 * np.sign(rng_c1.standard_normal(r_steer))
    Z_cal_drifted = {s: Z_cal_brain[s] @ Q_secret_16.T + mu_drift_16[None, :] for s in k6.CAL_STORIES}
    Z_te_drifted = {s: Z_te_true[s] @ Q_secret_16.T + mu_drift_16[None, :] for s in k6.TEST_STORIES}

    # Build sliding windows on OOS CAL_STORIES: 1-TR (2s short) vs 5-TR (10s sentence-passage)
    def _build_cal_windows(w_len: int) -> Tuple[np.ndarray, np.ndarray]:
        bs, ls = [], []
        for s in k6.CAL_STORIES:
            Zb, Zl = Z_cal_drifted[s][mask_a[s]], Z_cal_lang[s][mask_a[s]]
            for i in range(0, len(Zb) - w_len + 1):
                bs.append(Zb[i : i + w_len].mean(axis=0))
                ls.append(Zl[i : i + w_len].mean(axis=0))
        return np.stack(bs, axis=0), np.stack(ls, axis=0)

    cal_B_1tr, cal_L_1tr = _build_cal_windows(1)
    cal_B_5tr, cal_L_5tr = _build_cal_windows(5)

    # P0-2 FIX: Exact Umeyama scale-matched rigid alignment (`M = 48` matched across ALL anchor regimes!)
    M_anc = 48
    iw_aopt, tr_w_c1, cond_w_c1 = _select_a_optimal_anchors(cal_L_1tr, M=M_anc, seed=9302)
    mb_w, ml_w, Q_w, sw_w = _fit_umeyama_rigid(cal_B_1tr[iw_aopt], cal_L_1tr[iw_aopt])

    is_aopt, tr_ao_c1, cond_ao_c1 = _select_a_optimal_anchors(cal_L_5tr, M=M_anc, seed=9302)
    mb_s, ml_s, Q_s, sw_s = _fit_umeyama_rigid(cal_B_5tr[is_aopt], cal_L_5tr[is_aopt])

    is_clus, tr_cl_c1, cond_cl_c1 = _select_clustered_unbalanced_anchors(cal_L_5tr, M=M_anc, seed=9302)
    mb_c, ml_c, Q_c, sw_c = _fit_umeyama_rigid(cal_B_5tr[is_clus], cal_L_5tr[is_clus])

    Z_te_word_sync = {s: (Z_te_drifted[s] - mb_w) @ Q_w + sw_w * ml_w for s in k6.TEST_STORIES}
    Z_te_sent_sync = {s: (Z_te_drifted[s] - mb_s) @ Q_s + sw_s * ml_s for s in k6.TEST_STORIES}
    Z_te_clus_sync = {s: (Z_te_drifted[s] - mb_c) @ Q_c + sw_c * ml_c for s in k6.TEST_STORIES}

    # Ungated Fast-EMA ablation directly on top of scale-matched `Z_te_sent_sync` (pure Edge 25a test!)
    Z_te_ungated_ema: Dict[str, np.ndarray] = {}
    for s in k6.TEST_STORIES:
        Xs = Z_te_sent_sync[s]
        m_ema = np.zeros(r_steer)
        out_u = np.zeros_like(Xs)
        for t in range(len(Xs)):
            out_u[t] = Xs[t] - m_ema
            m_ema = 0.80 * m_ema + 0.20 * Xs[t]
        Z_te_ungated_ema[s] = out_u

    # P0-4 FIX: Strictly BLIND online subspace Rayleigh CLR observable (`V_top` from CAL_STORIES ONLY!)
    # PLUS fail-closed isotropic white-noise N(0, I_16) pruning control!
    L_cal_all = np.vstack([Z_cal_lang[s][mask_a[s]] for s in k6.CAL_STORIES])
    _, _, Vt_cal = np.linalg.svd(L_cal_all - L_cal_all.mean(axis=0), full_matrices=False)
    V_top4 = Vt_cal[:4]  # Top 4 principal semantic axes of Living Mind manifold (strictly from CAL_STORIES!)

    def _run_blind_subspace_clr(X_seq: np.ndarray, r_c: float = 6.92) -> Tuple[float, float, float]:
        """
        Strictly BLIND online canonical CLR (`dK/dt != 0`) using ONLY prior semantic subspace V_top4
        (ZERO oracle U_tr, ZERO test labels!). Returns `(mean_c_blind, K_end, live_kappa_eff)`.
        """
        K = 0.60
        cs = []
        for x in X_seq:
            n2 = float(np.dot(x, x)) + 1e-12
            rq = float(np.sum((V_top4 @ x) ** 2) / n2)
            c_b = math.tanh((rq - 4.0 / float(r_steer)) / (2.0 / float(r_steer)))
            cs.append(c_b)
            K = float(np.clip(K + _clr_drift_canonical(0.05, r_c, c_b, K), 0.05, 4.0))
        # Continuous fail-closed CLR gain gate: prunes kappa -> 0 when K <= 0.10, full 2.0 when K >= 0.90!
        kappa_live = 2.0 * float(np.clip((K - 0.10) / (0.90 - 0.10), 0.0, 1.0))
        return round(float(np.mean(cs)), 4), round(K, 4), round(kappa_live, 4)

    # Fail-closed white-noise control for C1 blind subspace CLR (`P0-4`)
    rng_wn16 = np.random.default_rng(9377)
    wn_c_b, wn_K_b, wn_kap_b = _run_blind_subspace_clr(rng_wn16.standard_normal((1200, r_steer)))
    _check(wn_K_b < 0.50 and wn_kap_b == 0.0, f"C1 white-noise blind CLR failed to prune: K={wn_K_b}")

    Z_te_cat_true = np.vstack([Z_te_true[s] for s in k6.TEST_STORIES])
    Ut_all = _unit_rows(Z_te_cat_true)

    def _diag_arm(Z_map: Dict[str, np.ndarray]) -> Dict[str, Any]:
        X_cat = np.vstack([Z_map[s] for s in k6.TEST_STORIES])
        cb, Kb, kap_b = _run_blind_subspace_clr(X_cat)
        # Post-hoc oracle evaluation diagnostics (explicitly prefixed `oracle_posthoc_`, NEVER fed to live steering!)
        cos_v = np.sum(_unit_rows(X_cat) * Ut_all, axis=1)
        K_orc = 0.60
        for c_t in cos_v:
            K_orc = float(np.clip(K_orc + _clr_drift_canonical(0.05, float(r_steer), float(c_t), K_orc), 0.05, 4.0))
        return {
            "blind_subspace_c_mean": cb,
            "blind_live_clr_K_end": Kb,
            "blind_live_clr_kappa_eff": kap_b,
            "oracle_posthoc_cos_mean": round(float(np.mean(cos_v)), 4),
            "oracle_posthoc_cos_median": round(float(np.median(cos_v)), 4),
            "oracle_posthoc_clr_K_end": round(K_orc, 4),
        }

    align_stats = {
        "Frozen_Drifted_150deg_1p5sigma": _diag_arm(Z_te_drifted),
        "Clustered_Sentence_M48": _diag_arm(Z_te_clus_sync),
        "WordAnchor_ShortTR_M48": _diag_arm(Z_te_word_sync),
        "Ungated_FastEMA_Ablation": _diag_arm(Z_te_ungated_ema),
        "SentenceAnchor_AOpt_M48": _diag_arm(Z_te_sent_sync),
        "Oracle_Undrifted_Ceiling": _diag_arm(Z_te_true),
    }

    # Edge 25b Empirical Rank-Scaling & M < r Blind-Spot Sweep (strictly OOS CAL_STORIES, exact Umeyama!)
    rank_sweep_c1: Dict[str, Any] = {}
    for rk in (4, 8, 16, 32, 64):
        rng_rk = np.random.default_rng(9350 + rk)
        Q_rk = _full_so_rotation_matrix(rk, math.radians(150.0), rng_rk)
        # Strictly 8-fold OOS predictions sliced to rk for ALL rk in (4, 8, 16, 32, 64)
        Zcb_rk = {s: oos_by_story[s][:, :rk] for s in k6.CAL_STORIES}
        Zcl_rk = {s: (S_2048[s] - s2_full["y_mu"])[:, :rk] for s in k6.CAL_STORIES}
        Zte_rk = {s: s2_full["predict_a"](s)[:, :rk] for s in k6.TEST_STORIES}
        sd_rk = np.vstack([Zcb_rk[s] for s in k6.CAL_STORIES]).std(axis=0)
        mu_rk = 1.5 * sd_rk * np.sign(rng_rk.standard_normal(rk))
        cb_s, cl_s = [], []
        for s in k6.CAL_STORIES:
            Zb = (Zcb_rk[s] @ Q_rk.T + mu_rk[None, :])[mask_a[s]]
            Zl = Zcl_rk[s][mask_a[s]]
            for i in range(0, len(Zb) - 5 + 1):
                cb_s.append(Zb[i : i + 5].mean(axis=0))
                cl_s.append(Zl[i : i + 5].mean(axis=0))
        cb_arr, cl_arr = np.stack(cb_s, axis=0), np.stack(cl_s, axis=0)
        idx_rk, tr_rk, cond_rk = _select_a_optimal_anchors(cl_arr, M=M_anc, seed=9350 + rk)
        mb_rk, ml_rk, Q_hat_rk, sc_rk = _fit_umeyama_rigid(cb_arr[idx_rk], cl_arr[idx_rk])
        ic_rk, _, _ = _select_clustered_unbalanced_anchors(cl_arr, M=M_anc, seed=9350 + rk)
        mb_crk, ml_crk, Q_crk, sc_crk = _fit_umeyama_rigid(cb_arr[ic_rk], cl_arr[ic_rk])
        Ut_rk = _unit_rows(np.vstack([Zte_rk[s] for s in k6.TEST_STORIES]))
        Ufrz_rk = _unit_rows(np.vstack([Zte_rk[s] @ Q_rk.T + mu_rk[None, :] for s in k6.TEST_STORIES]))
        Usyn_rk = _unit_rows(np.vstack([(Zte_rk[s] @ Q_rk.T + mu_rk[None, :] - mb_rk) @ Q_hat_rk + sc_rk * ml_rk for s in k6.TEST_STORIES]))
        Uclu_rk = _unit_rows(np.vstack([(Zte_rk[s] @ Q_rk.T + mu_rk[None, :] - mb_crk) @ Q_crk + sc_crk * ml_crk for s in k6.TEST_STORIES]))
        rank_sweep_c1[f"r={rk}"] = {
            "full_span_M_ge_r": bool(M_anc >= rk),
            "frozen_drifted_mean_cos": round(float(np.mean(np.sum(Ufrz_rk * Ut_rk, axis=1))), 4),
            "clustered_sentence_mean_cos": round(float(np.mean(np.sum(Uclu_rk * Ut_rk, axis=1))), 4),
            "aopt_sentence_synced_mean_cos": round(float(np.mean(np.sum(Usyn_rk * Ut_rk, axis=1))), 4),
            "a_optimal_gram_tr_inv": round(tr_rk, 4),
            "a_optimal_gram_cond": round(cond_rk, 2),
        }
    print(
        f"  [C1 OOS Umeyama + Blind CLR (WN K={wn_K_b:.3f})] "
        f"Frz: cos={align_stats['Frozen_Drifted_150deg_1p5sigma']['oracle_posthoc_cos_mean']:+.3f} (K_b={align_stats['Frozen_Drifted_150deg_1p5sigma']['blind_live_clr_K_end']:.3f}, kap={align_stats['Frozen_Drifted_150deg_1p5sigma']['blind_live_clr_kappa_eff']:.2f}) | "
        f"Clus48: cos={align_stats['Clustered_Sentence_M48']['oracle_posthoc_cos_mean']:+.3f} (K_b={align_stats['Clustered_Sentence_M48']['blind_live_clr_K_end']:.3f}) | "
        f"Word48: cos={align_stats['WordAnchor_ShortTR_M48']['oracle_posthoc_cos_mean']:+.3f} (K_b={align_stats['WordAnchor_ShortTR_M48']['blind_live_clr_K_end']:.3f}) | "
        f"UngEMA: cos={align_stats['Ungated_FastEMA_Ablation']['oracle_posthoc_cos_mean']:+.3f} | "
        f"SentAOpt48: cos={align_stats['SentenceAnchor_AOpt_M48']['oracle_posthoc_cos_mean']:+.3f} (K_b={align_stats['SentenceAnchor_AOpt_M48']['blind_live_clr_K_end']:.3f}, kap={align_stats['SentenceAnchor_AOpt_M48']['blind_live_clr_kappa_eff']:.2f})",
        flush=True,
    )

    # Run ACTUAL Living Mind Wave 14A + Edge 23 128-Fiber Voice across ALL 66 unseen segments (`beam = 2`)!
    segs_by_s = k6._build_story_20s_segments(k6.TEST_STORIES, T_by_story)
    seg_list = [seg for s in sorted(k6.TEST_STORIES) for seg in segs_by_s[s]]
    k7_voice = k7.Wave14AFiberGaugeBrainVoice(eng, E_tok_wiener=E_tok_r16, strike_u=0.65, strike_alpha=0.12)

    # Live blind CLR kappa_eff (strictly from blind online subspace CLR, ZERO oracle U_tr!)
    kap_frz_clr = align_stats["Frozen_Drifted_150deg_1p5sigma"]["blind_live_clr_kappa_eff"]
    kap_sent_clr = align_stats["SentenceAnchor_AOpt_M48"]["blind_live_clr_kappa_eff"]

    c1_arm_defs = [
        ("Severed_Voice", None, False, 0.0),
        ("Frozen_Drifted_StaticGain", Z_te_drifted, True, 2.0),
        ("Frozen_Drifted_LiveCLR_FailClosed", Z_te_drifted, kap_frz_clr > 1e-6, kap_frz_clr),
        ("Clustered_Sentence_M48", Z_te_clus_sync, True, 2.0),
        ("WordAnchor_ShortTR_M48", Z_te_word_sync, True, 2.0),
        ("Ungated_FastEMA_Ablation", Z_te_ungated_ema, True, 2.0),
        ("SentenceAnchor_AOpt_LiveCLR_M48", Z_te_sent_sync, kap_sent_clr > 1e-6, kap_sent_clr),
        ("Oracle_Undrifted_Ceiling", Z_te_true, True, 2.0),
    ]
    c1_arms_out: Dict[str, Any] = {}
    c1_excess: Dict[str, np.ndarray] = {}
    c1_recs_for_gallery: Dict[str, List[Dict[str, Any]]] = {}

    for aname, Z_map, use_br, kap_arm in c1_arm_defs:
        wins = None if (Z_map is None or not use_br) else [Z_map[sm["story"]][sm["tr_start"] : sm["tr_end"]] for sm in seg_list]
        recs, tel = k7_voice.generate_segments_batched(
            seg_list,
            wins,
            fiber_mode="fiber128",
            kappa=float(kap_arm) if use_br else 0.0,
            beam_width=2,
            use_brain=bool(use_br),
            seed_base=9400,
        )
        _check(tel["max_skeleton_kl"] < 1e-10, f"Edge 23/25c skeleton KL violated on {aname}: {tel['max_skeleton_kl']}")
        ev_s, exc_wt = ev_zero.evaluate_records(recs, tel)
        c1_arms_out[aname] = ev_s
        c1_excess[aname] = exc_wt
        c1_recs_for_gallery[aname] = recs
        print(
            f"  [C1 {aname:35s}] kap={kap_arm:.2f} | WT103 2w={ev_s['wt103_0pct_overlap_2way_auc']:.4f} "
            f"(cos={ev_s['wt103_0pct_overlap_cos_mean']:+.4f}, exc={ev_s['wt103_0pct_overlap_excess_mean']:+.4f}) | "
            f"CV256 2w={ev_s['conv256_0pct_overlap_2way_auc']:.4f} | W14A_PPL={ev_s['wave14a_expected_ce_ppl']:.1f} | skelKL={ev_s['max_skeleton_kl']:.1e}",
            flush=True,
        )

    # P1-3 FIX: Complete Holm-corrected C1 paired comparison matrix!
    c1_paired = {
        "SentenceAnchor_vs_FrozenDriftedStatic": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["SentenceAnchor_AOpt_LiveCLR_M48"], c1_excess["Frozen_Drifted_StaticGain"], seed=9501
        ),
        "SentenceAnchor_vs_Severed": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["SentenceAnchor_AOpt_LiveCLR_M48"], c1_excess["Severed_Voice"], seed=9502
        ),
        "SentenceAnchor_vs_Clustered": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["SentenceAnchor_AOpt_LiveCLR_M48"], c1_excess["Clustered_Sentence_M48"], seed=9503
        ),
        "SentenceAnchor_vs_WordAnchor": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["SentenceAnchor_AOpt_LiveCLR_M48"], c1_excess["WordAnchor_ShortTR_M48"], seed=9504
        ),
        "SentenceAnchor_vs_UngatedFastEMA": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["SentenceAnchor_AOpt_LiveCLR_M48"], c1_excess["Ungated_FastEMA_Ablation"], seed=9505
        ),
        "WordAnchor_vs_FrozenDriftedStatic": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["WordAnchor_ShortTR_M48"], c1_excess["Frozen_Drifted_StaticGain"], seed=9506
        ),
        "UngatedFastEMA_vs_FrozenDriftedStatic": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["Ungated_FastEMA_Ablation"], c1_excess["Frozen_Drifted_StaticGain"], seed=9507
        ),
        "Oracle_vs_FrozenDriftedStatic": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["Oracle_Undrifted_Ceiling"], c1_excess["Frozen_Drifted_StaticGain"], seed=9508
        ),
        "FrozenDriftedStatic_vs_Severed": k8.paired_wilcoxon_and_boot_ci(
            c1_excess["Frozen_Drifted_StaticGain"], c1_excess["Severed_Voice"], seed=9509
        ),
    }
    holm_c1 = k8.holm_bonferroni({k: float(v["p_wilcoxon_2s"]) for k, v in c1_paired.items()})
    for k, ap in holm_c1.items():
        c1_paired[k]["p_holm_family9_2s"] = float(ap)

    del fmri_a, S_2048, S_hk256
    gc.collect()

    # ---- C2: REAL Broderick `sub-002` Speech EEG (`128ch` & `muse_4ch`) Directly Steering Living Mind! ----
    print("  [C2] Running REAL Broderick sub-002 Speech EEG (`128ch` & `muse_4ch`) -> Living Mind Fiber-Gauge Voice...", flush=True)
    E_tok_pca16 = _unit_rows(Z_pca_16 - Z_mu_16[None, :])
    k7_eeg_voice = k7.Wave14AFiberGaugeBrainVoice(eng, E_tok_wiener=E_tok_pca16, strike_u=0.65, strike_alpha=0.12)

    c2_segs: List[Dict[str, Any]] = []
    wins_128: List[np.ndarray] = []
    wins_4ch: List[np.ndarray] = []
    wins_shuf: List[np.ndarray] = []
    for rnum in range(1, 13):
        d128 = brod_c2_cache["128ch"][rnum]
        d4 = brod_c2_cache["muse_4ch"][rnum]
        n_s = len(d128["sent_meta"])
        if n_s < 8:
            continue
        for a_i, b_i in ((0, n_s // 2), (n_s // 2, n_s)):
            mid = (a_i + b_i) // 2
            s0 = max(a_i, mid - 2)
            s1 = min(b_i, s0 + 4)
            gt_txt = " ".join(m["text"] for m in d128["sent_meta"][s0:s1])
            c2_segs.append(
                {
                    "story": f"broderick_ch{rnum:02d}",
                    "seg_idx": int(len(c2_segs)),
                    "tr_start": int(s0),
                    "tr_end": int(s1),
                    "t0_sec": round(float(d128["sent_meta"][s0]["t0"]), 2),
                    "t1_sec": round(float(d128["sent_meta"][s1 - 1]["t1"]), 2),
                    "gt_text": gt_txt,
                }
            )
            wins_128.append(d128["Yhat_s"][s0:s1])
            wins_4ch.append(d4["Yhat_s"][s0:s1])
            opp_mid = (n_s // 2 + mid) % n_s
            o0 = max(0, min(n_s - 4, opp_mid))
            wins_shuf.append(d128["Yhat_s"][o0 : o0 + (s1 - s0)])

    wins_xchap = [wins_128[(i + 12) % len(wins_128)] for i in range(len(wins_128))]
    c2_arms_out: Dict[str, Any] = {}
    c2_excess: Dict[str, np.ndarray] = {}
    c2_recs_for_gallery: Dict[str, List[Dict[str, Any]]] = {}
    for aname, w_in, use_br in (
        ("Severed_Voice", None, False),
        ("Broderick_EEG_128ch_CrossChapterShifted_Null", wins_xchap, True),
        ("Broderick_EEG_128ch_HalfChapterShifted_Null", wins_shuf, True),
        ("Broderick_EEG_muse4ch_SentenceSynced", wins_4ch, True),
        ("Broderick_EEG_128ch_SentenceSynced", wins_128, True),
    ):
        recs, tel = k7_eeg_voice.generate_segments_batched(
            c2_segs,
            w_in,
            fiber_mode="fiber128",
            kappa=2.0 if use_br else 0.0,
            beam_width=2,
            use_brain=use_br,
            seed_base=9600,
        )
        _check(tel["max_skeleton_kl"] < 1e-10, f"Edge 23/25c skeleton KL violated on C2 {aname}")
        ev_s, exc_wt = ev_zero.evaluate_records(recs, tel)
        c2_arms_out[aname] = ev_s
        c2_excess[aname] = exc_wt
        c2_recs_for_gallery[aname] = recs
        print(
            f"  [C2 {aname:44s}] WT103 2w={ev_s['wt103_0pct_overlap_2way_auc']:.4f} "
            f"(cos={ev_s['wt103_0pct_overlap_cos_mean']:+.4f}, exc={ev_s['wt103_0pct_overlap_excess_mean']:+.4f}) | "
            f"W14A_PPL={ev_s['wave14a_expected_ce_ppl']:.1f} | skelKL={ev_s['max_skeleton_kl']:.1e}",
            flush=True,
        )

    c2_paired = {
        "EEG128_vs_CrossChapterShifted": k8.paired_wilcoxon_and_boot_ci(
            c2_excess["Broderick_EEG_128ch_SentenceSynced"], c2_excess["Broderick_EEG_128ch_CrossChapterShifted_Null"], seed=9700
        ),
        "EEG128_vs_HalfChapterShifted": k8.paired_wilcoxon_and_boot_ci(
            c2_excess["Broderick_EEG_128ch_SentenceSynced"], c2_excess["Broderick_EEG_128ch_HalfChapterShifted_Null"], seed=9701
        ),
        "EEG128_vs_Severed": k8.paired_wilcoxon_and_boot_ci(
            c2_excess["Broderick_EEG_128ch_SentenceSynced"], c2_excess["Severed_Voice"], seed=9702
        ),
        "EEG4ch_vs_Severed": k8.paired_wilcoxon_and_boot_ci(
            c2_excess["Broderick_EEG_muse4ch_SentenceSynced"], c2_excess["Severed_Voice"], seed=9703
        ),
    }
    holm_c2 = k8.holm_bonferroni({k: float(v["p_wilcoxon_2s"]) for k, v in c2_paired.items()})
    for k, ap in holm_c2.items():
        c2_paired[k]["p_holm_family4_2s"] = float(ap)

    part_c_out = {
        "c1_real_tang_uts01_drift_sync_living_mind_steering": {
            "manifold_rank_r": r_steer,
            "unknown_drift_angle_deg": 150.0,
            "unknown_baseline_offset_sigma": 1.5,
            "calibration_protocol": "Strictly OUT-OF-SAMPLE 8-fold CV predictions on CAL_STORIES + exact Umeyama scale-matched rigid alignment `(X - mb) @ Q + s_scale * ml` (zero TEST_STORIES contact).",
            "n_calibration_anchors_M": M_anc,
            "umeyama_scale_factors": {"word_1tr": round(sw_w, 4), "sentence_5tr_aopt": round(sw_s, 4), "sentence_5tr_clustered": round(sw_c, 4)},
            "gram_conditioning": {
                "word_1tr_aopt_tr_inv": round(tr_w_c1, 4),
                "sentence_5tr_aopt_tr_inv": round(tr_ao_c1, 4),
                "sentence_5tr_clustered_tr_inv": round(tr_cl_c1, 4),
                "sentence_5tr_aopt_cond": round(cond_ao_c1, 2),
                "sentence_5tr_clustered_cond": round(cond_cl_c1, 2),
            },
            "blind_subspace_clr_white_noise_pruning_control": {
                "dim": r_steer,
                "K_init": 0.60,
                "c_blind_white_noise_mean": wn_c_b,
                "K_blind_white_noise_end": wn_K_b,
                "kappa_eff_white_noise": wn_kap_b,
                "pruned_fail_closed": bool(wn_K_b < 0.50 and wn_kap_b == 0.0),
            },
            "edge25b_fixed_M48_rank_scaling_and_blindspot_sweep": rank_sweep_c1,
            "alignment_and_clr_telemetry": align_stats,
            "arms": c1_arms_out,
            "paired_66seg_wt103_excess_wilcoxon": c1_paired,
        },
        "c2_real_broderick_speech_eeg_direct_living_mind_steering": {
            "epistemic_note": "Direct held-out LOCO scalp EEG (sub-002 128ch & muse_4ch) driving real Zero-NN Living Mind Wave 14A + Edge 23 128-fiber engine (ZERO MKN-4, ZERO NNs, 0%-overlap WT-103 evaluation).",
            "n_segments": len(c2_segs),
            "arms": c2_arms_out,
            "paired_24seg_wt103_excess_wilcoxon": c2_paired,
        },
    }
    return part_c_out, {"c1_recs": c1_recs_for_gallery, "c1_excess": c1_excess, "c2_recs": c2_recs_for_gallery, "c2_excess": c2_excess}


# =============================================================================
# 5. PART D — `Edge 25d`: STRICTLY CAUSAL PER-SUBJECT CLOSED-LOOP CLAUSE CONFIRMATION
# =============================================================================

def _eval_single_pool_closed_loop(
    margins: np.ndarray,
    y: np.ndarray,
    T_grid: Sequence[int],
    n_episodes: int,
    seed: int,
) -> Dict[str, Any]:
    """
    [R2 P0-1 FIXED] Evaluates sequential confirmation strictly on pre-centered CAUSAL margins
    (`margin > 0` iff predicted match, ZERO test-label threshold fitting!).
    """
    pos = margins[y == 1]
    neg = margins[y == 0]
    bits_pos = (pos > 0.0).astype(int)
    bits_neg = (neg <= 0.0).astype(int)
    p_emp = float(0.5 * (np.mean(bits_pos) + np.mean(bits_neg)))
    correct_pool = np.concatenate([bits_pos, bits_neg]).astype(int)
    auc_emp = k8.roc_auc_binary(y, margins)

    p_eff = float(np.clip(p_emp, 0.500001, 0.999))
    bh = 2.0 * math.sqrt(p_eff * (1.0 - p_eff)) if p_emp > 0.505 else 1.0
    gap_nats = (2.0 * p_eff - 1.0) * math.log(p_eff / (1.0 - p_eff)) if p_emp > 0.505 else 0.0

    rng = np.random.default_rng(seed)
    by_T: Dict[str, Any] = {}
    for T in T_grid:
        draws_b = rng.choice(correct_pool, size=(n_episodes, T), replace=True)
        err_bin = float(np.mean(np.sum(draws_b, axis=1) <= 0.5 * T))
        s_pos_d = rng.choice(pos, size=(n_episodes, T), replace=True)
        s_neg_d = rng.choice(neg, size=(n_episodes, T), replace=True)
        err_cont = float(np.mean(np.sum(s_pos_d - s_neg_d, axis=1) <= 0.0))
        bh_ceil = float(bh ** T) if p_emp > 0.505 else 1.0
        by_T[f"T={T}"] = {
            "empirical_binary_tie_incl_err": round(err_bin, 4),
            "lean_edge25d_bhattacharyya_ceil": round(bh_ceil, 4),
            "empirical_graded_score_err": round(err_cont, 4),
            "within_bhattacharyya_bound_plus_mc_se": bool(err_bin <= bh_ceil + 3.0 * math.sqrt(max(err_bin * (1.0 - err_bin), 1e-4) / n_episodes) + 1e-6),
        }
    return {
        "n_trials": int(len(margins)),
        "single_clause_roc_auc": round(auc_emp, 4),
        "single_clause_p_emp": round(p_emp, 4),
        "per_clause_expected_llr_nats": round(gap_nats, 4),
        "bhattacharyya_factor": round(bh, 4),
        "by_clause_rounds_T": by_T,
    }


def _eval_per_subject_closed_loop(
    subj_map: Dict[Any, Tuple[np.ndarray, np.ndarray]],
    T_grid: Sequence[int],
    n_episodes_per_subj: int,
    seed_base: int,
) -> Dict[str, Any]:
    """[R2 P1-4 FIXED] Runs closed-loop confirmation strictly WITHIN each human subject, then aggregates across humans."""
    per_s = []
    for idx, (_sk, (margins, y)) in enumerate(sorted(subj_map.items(), key=lambda kv: str(kv[0]))):
        per_s.append(_eval_single_pool_closed_loop(margins, y, T_grid, n_episodes_per_subj, seed_base + idx * 31))
    agg_T: Dict[str, Any] = {}
    for T in T_grid:
        tk = f"T={T}"
        eb = [r["by_clause_rounds_T"][tk]["empirical_binary_tie_incl_err"] for r in per_s]
        ec = [r["by_clause_rounds_T"][tk]["empirical_graded_score_err"] for r in per_s]
        bh = [r["by_clause_rounds_T"][tk]["lean_edge25d_bhattacharyya_ceil"] for r in per_s]
        agg_T[tk] = {
            "mean_subj_binary_tie_incl_err": round(float(np.mean(eb)), 4),
            "median_subj_binary_tie_incl_err": round(float(np.median(eb)), 4),
            "mean_subj_bhattacharyya_ceil": round(float(np.mean(bh)), 4),
            "mean_subj_graded_score_err": round(float(np.mean(ec)), 4),
            "median_subj_graded_score_err": round(float(np.median(ec)), 4),
            "frac_subjects_within_bh_bound": round(float(np.mean([r["by_clause_rounds_T"][tk]["within_bhattacharyya_bound_plus_mc_se"] for r in per_s])), 4),
        }
    return {
        "n_humans": int(len(per_s)),
        "total_real_heldout_trials": int(sum(r["n_trials"] for r in per_s)),
        "mean_subj_single_clause_roc_auc": round(float(np.mean([r["single_clause_roc_auc"] for r in per_s])), 4),
        "mean_subj_single_clause_p_emp": round(float(np.mean([r["single_clause_p_emp"] for r in per_s])), 4),
        "median_subj_single_clause_p_emp": round(float(np.median([r["single_clause_p_emp"] for r in per_s])), 4),
        "by_clause_rounds_T": agg_T,
    }


def run_part_d_closed_loop_clause_confirmation(
    phys_per_subj: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    muse_cache: Dict[str, np.ndarray],
    brod_all3: Dict[str, Dict[str, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    """
    [R2 P0-1, P1-4 FIXED] Part D (`Edge 25d`):
    - Strictly causal training-fold / calibration thresholds (`margin > 0`, ZERO test-label threshold leakage!);
    - Per-subject within-human evaluation across all 20 PhysioNet humans & all 3 Broderick humans (24 chapters);
    - Separate unshuffled Muse 2 single-word arm (causal calibration threshold) AND genuine 50-permutation
      shuffled-label `p ≈ 0.50` Hard Boundary control!
    """
    print("\n=== PART D: Causal Per-Subject Hybrid Real-EEG Closed-Loop Clause Confirmation (`Edge 25d`) ===", flush=True)
    T_grid = (1, 2, 4, 8, 12)
    sources_out: Dict[str, Any] = {}

    # 1. Single-human real live 4ch Muse 2 EO/EC (strictly causal 5-fold train-threshold margins!)
    sources_out["Real_Live_Muse2_4ch_EO_EC_Resonance"] = _eval_single_pool_closed_loop(
        muse_cache["muse_eo_margins"], muse_cache["muse_eo_y"], T_grid, n_episodes=2000, seed=9801
    )

    # 2. 20-Human PhysioNet per-subject within-human confirmation (`muse_4ch` & `64ch`, `EO/EC` & `Rest_vs_MI`)
    for m_name in ("muse_4ch", "64ch"):
        eo_map = {s: (d["eo_margins"], d["eo_y"]) for s, d in phys_per_subj[m_name].items()}
        mi_map = {s: (d["mi_margins"], d["mi_y"]) for s, d in phys_per_subj[m_name].items()}
        sources_out[f"Real_PhysioNet_20Human_{m_name}_EO_EC_PerSubject"] = _eval_per_subject_closed_loop(
            eo_map, T_grid, n_episodes_per_subj=500, seed_base=9810 if m_name == "muse_4ch" else 9820
        )
        sources_out[f"Real_PhysioNet_20Human_{m_name}_Rest_MI_PerSubject"] = _eval_per_subject_closed_loop(
            mi_map, T_grid, n_episodes_per_subj=500, seed_base=9830 if m_name == "muse_4ch" else 9840
        )

    # 3. All 3 Broderick humans (24 chapters!) per-subject speech match/mismatch (`128ch` & `muse_4ch`)
    for m_name in ("128ch", "muse_4ch"):
        b_map = {sub: (d["margins"], d["y"]) for sub, d in brod_all3[m_name].items()}
        sources_out[f"Real_Broderick_3Human_24ch_{m_name}_Speech_Match_PerSubject"] = _eval_per_subject_closed_loop(
            b_map, T_grid, n_episodes_per_subj=500, seed_base=9850 if m_name == "128ch" else 9860
        )

    # 4. Real Live Muse 2 Single-Word Unshuffled (strictly causal calibration threshold, NO test leak!)
    sources_out["Real_Live_Muse2_4ch_SingleWord_CausalThr_Unshuffled"] = _eval_single_pool_closed_loop(
        muse_cache["muse_word_bin_margins"], muse_cache["muse_word_bin_y"], T_grid, n_episodes=2000, seed=9870
    )

    # 5. TRUE Shuffled-Label Hard Boundary Control (`P0-1 FIXED`: 50 deterministic label permutations -> p ≈ 0.50!)
    rng_sh = np.random.default_rng(9899)
    sh_runs = []
    for k_p in range(50):
        y_perm = rng_sh.permutation(muse_cache["muse_word_bin_y"])
        sh_runs.append(_eval_single_pool_closed_loop(muse_cache["muse_word_bin_margins"], y_perm, T_grid, n_episodes=200, seed=9900 + k_p))
    sh_T: Dict[str, Any] = {}
    for T in T_grid:
        tk = f"T={T}"
        sh_T[tk] = {
            "mean_50perm_binary_tie_incl_err": round(float(np.mean([r["by_clause_rounds_T"][tk]["empirical_binary_tie_incl_err"] for r in sh_runs])), 4),
            "mean_50perm_graded_score_err": round(float(np.mean([r["by_clause_rounds_T"][tk]["empirical_graded_score_err"] for r in sh_runs])), 4),
        }
    sources_out["HardBoundary_Shuffled_50Perm_Muse2_SingleWord_p050"] = {
        "n_permutations": 50,
        "mean_50perm_single_clause_roc_auc": round(float(np.mean([r["single_clause_roc_auc"] for r in sh_runs])), 4),
        "mean_50perm_single_clause_p_emp": round(float(np.mean([r["single_clause_p_emp"] for r in sh_runs])), 4),
        "by_clause_rounds_T": sh_T,
    }

    # Concise console summary
    for nm, val in sources_out.items():
        if "mean_subj_single_clause_p_emp" in val:
            bt = val["by_clause_rounds_T"]
            print(
                f"  [D {nm:54s}] p_1={val['mean_subj_single_clause_p_emp']:.3f} (AUC={val['mean_subj_single_clause_roc_auc']:.3f}) | "
                f"BinErr(T=1/8/12)={bt['T=1']['mean_subj_binary_tie_incl_err']:.3f}->{bt['T=8']['mean_subj_binary_tie_incl_err']:.3f}->{bt['T=12']['mean_subj_binary_tie_incl_err']:.3f} "
                f"| Graded(T=8)={bt['T=8']['mean_subj_graded_score_err']:.3f}",
                flush=True,
            )
        elif "mean_50perm_single_clause_p_emp" in val:
            bt = val["by_clause_rounds_T"]
            print(
                f"  [D {nm:54s}] p_1={val['mean_50perm_single_clause_p_emp']:.3f} (AUC={val['mean_50perm_single_clause_roc_auc']:.3f}) | "
                f"BinErr(T=1/8/12)={bt['T=1']['mean_50perm_binary_tie_incl_err']:.3f}->{bt['T=8']['mean_50perm_binary_tie_incl_err']:.3f}->{bt['T=12']['mean_50perm_binary_tie_incl_err']:.3f} "
                f"| Graded(T=8)={bt['T=8']['mean_50perm_graded_score_err']:.3f}",
                flush=True,
            )
        else:
            bt = val["by_clause_rounds_T"]
            print(
                f"  [D {nm:54s}] p_1={val['single_clause_p_emp']:.3f} (AUC={val['single_clause_roc_auc']:.3f}) | "
                f"BinErr(T=1/8/12)={bt['T=1']['empirical_binary_tie_incl_err']:.3f}->{bt['T=8']['empirical_binary_tie_incl_err']:.3f}->{bt['T=12']['empirical_binary_tie_incl_err']:.3f} "
                f"| Graded(T=8)={bt['T=8']['empirical_graded_score_err']:.3f}",
                flush=True,
            )

    return {
        "epistemic_label": "HYBRID REAL-EEG + SEQUENTIAL CLOSED-LOOP CLAUSE CONFIRMATION (strictly causal training-fold / calibration thresholds, zero test-label peeking, per-subject evaluation across all 20 PhysioNet humans and all 3 Broderick humans, plus 50-permutation shuffled p≈0.50 Hard Boundary; NOT yet a live online closed-loop human stimulation session).",
        "sources": sources_out,
    }


def write_k9_gallery(gallery: Dict[str, Any]) -> None:
    """Write unedited verbatim Pilot K9 (R2) prose gallery including all arms & controls."""
    lines = [
        "# Pilot K9 (R2 Remediated) — Unedited Real-Time Anchor-Gated Sync & Living Mind Fiber-Gauge Steering Gallery (`Edge 25`)",
        "",
        "**Architecture:** 100% Zero-NN, Zero-LLM, Zero-`MKN-4` (generator AND evaluator), Zero-`CGAT`.",
        "Real Zero-NN `Wave14AFiberGaugeBrainVoice` (`fiber128`, Legendre KL-budget `kappa_max=2.0`, `beam=2`,",
        "`max_skeleton_kl = 0.0`, strictly blind online subspace `CLR` `dK/dt != 0`) evaluated strictly in",
        "corpus-disjoint `0%`-overlap `WT-103 CC_dirJW_50K`.",
        "**Honest Disclosure:** All generated sentences below are **UNEDITED verbatim outputs**, including",
        "top segments, median, and worst/honest-miss segments across BOTH C1 (`Tang UTS01`) and C2 (`Broderick EEG`).",
        "",
        "---",
        "",
        "## Part C1 — Real `Tang ds003020` `UTS01` (66 Sealed Unseen Segments Under Unknown `150°` `SO(16)` Drift + `1.5σ` Offset)",
        "",
    ]
    c1_r = gallery["c1_recs"]
    exc_sync = gallery["c1_excess"]["SentenceAnchor_AOpt_LiveCLR_M48"]
    order = np.argsort(-exc_sync)
    for title, idx in (
        ("Top-1 (Best `WT-103` Excess under A-Opt Sentence-Anchor Live-CLR Sync)", int(order[0])),
        ("Top-2", int(order[1])),
        ("Median Segment", int(order[len(order) // 2])),
        ("Worst-1 (Honest Miss)", int(order[-1])),
    ):
        gt = c1_r["SentenceAnchor_AOpt_LiveCLR_M48"][idx]["gt_text"]
        st = c1_r["SentenceAnchor_AOpt_LiveCLR_M48"][idx]["story"]
        lines.append(f"### {title} — `{st}` (seg #{idx}, `SentenceAnchor_LiveCLR WT-103 excess = {exc_sync[idx]:+.3f}`)")
        lines.append(f"- **Ground Truth (heard):** {gt}")
        for arm in (
            "Severed_Voice",
            "Frozen_Drifted_StaticGain",
            "Frozen_Drifted_LiveCLR_FailClosed",
            "Clustered_Sentence_M48",
            "WordAnchor_ShortTR_M48",
            "Ungated_FastEMA_Ablation",
            "SentenceAnchor_AOpt_LiveCLR_M48",
            "Oracle_Undrifted_Ceiling",
        ):
            rec = c1_r[arm][idx]
            ex = gallery["c1_excess"][arm][idx]
            lines.append(f"- **`{arm}`** *(WT103 exc `{ex:+.3f}`, W14A nll `{rec['w14a_gen_nll']:.2f}`)*: {rec['hyp_text']}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Part C2 — Real Broderick `ds004408` `sub-002` Held-Out Speech EEG (`128ch` & `muse_4ch`) Directly Steering Living Mind",
            "",
        ]
    )
    c2_r = gallery["c2_recs"]
    exc_128 = gallery["c2_excess"]["Broderick_EEG_128ch_SentenceSynced"]
    ord2 = np.argsort(-exc_128)
    for title, idx in (
        ("Top-1 (`128ch` Speech EEG)", int(ord2[0])),
        ("Median (`128ch` Speech EEG)", int(ord2[len(ord2) // 2])),
        ("Worst-1 (Honest Miss)", int(ord2[-1])),
    ):
        gt = c2_r["Broderick_EEG_128ch_SentenceSynced"][idx]["gt_text"]
        st = c2_r["Broderick_EEG_128ch_SentenceSynced"][idx]["story"]
        lines.append(f"### {title} — `{st}` (seg #{idx}, `128ch WT-103 excess = {exc_128[idx]:+.3f}`)")
        lines.append(f"- **Ground Truth (heard):** {gt}")
        for arm in (
            "Severed_Voice",
            "Broderick_EEG_128ch_CrossChapterShifted_Null",
            "Broderick_EEG_128ch_HalfChapterShifted_Null",
            "Broderick_EEG_muse4ch_SentenceSynced",
            "Broderick_EEG_128ch_SentenceSynced",
        ):
            rec = c2_r[arm][idx]
            ex = gallery["c2_excess"][arm][idx]
            lines.append(f"- **`{arm}`** *(WT103 exc `{ex:+.3f}`, W14A nll `{rec['w14a_gen_nll']:.2f}`)*: {rec['hyp_text']}")
        lines.append("")

    OUT_GALLERY.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 6. MAIN ENTRYPOINT
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== Pilot K9 (R2 Remediated): Real-Time Anchor-Gated Brain <-> Living Mind Sync (`Edge 25`) ===", flush=True)

    part0 = verify_edge25_lean_laws()
    print(
        f"  [Part 0 Lean Edge 25a-25d Gate PASSED] 25a={part0['max_25a_err']} 25b={part0['max_25b_err']} "
        f"25c_alg={part0['max_25c_alg_err']} 25c_fd={part0['max_25c_fd_err']} 25d={part0['max_25d_err']}",
        flush=True,
    )

    _resolve_shared_cache_paths()
    cache_hd = k8._resolve_hd_cache()
    audio_dir = k8._resolve_broderick_audio_env_cache()
    way_dir = k8._resolve_wayfaring_data()

    # Part A: 20-Human PhysioNet 56s Dwell Fix & Genuine 150° Full-SO(D) Drift
    part_a_full = run_part_a_physionet_dwell_fix_and_drift(cache_hd)
    phys_cl_cache = part_a_full.pop("closed_loop_per_subject_cache")

    # Load real Zero-NN Living Mind Wave 14A pure-physics engine + zero-MKN4 evaluators
    print("\n=== Loading Zero-NN Living Mind Wave 14A Pure-Physics Manifold & 0%-Overlap Evaluators ===", flush=True)
    t_lm = time.perf_counter()
    tok = k6.PureGPT2Tokenizer()
    eng = k6.Wave14APurePhysicsEngine(tok)
    ev_zero = PurePhysicsZeroMKN4Evaluator(eng)
    Z_open = eng.Z_2048_f32[eng.clean_open_ids].astype(np.float64)
    Z_vocab_mu = Z_open.mean(axis=0)
    _, _, Vt_64 = np.linalg.svd(Z_open - Z_vocab_mu[None, :], full_matrices=False)
    P_64 = Vt_64[:64].T
    Z_pca_64 = (eng.Z_2048_f32.astype(np.float64) - Z_vocab_mu[None, :]) @ P_64
    Z_mu_64 = Z_pca_64[eng.clean_open_ids].mean(axis=0)
    print(f"  Loaded Wave 14A + 64D semantic basis + 0%-overlap WT-103/conv256 in {time.perf_counter()-t_lm:.2f}s!", flush=True)

    # Part B1: Real Live 4-Channel Muse 2 Sentences (Centered + Umeyama) vs Words
    print("\n=== PART B1: Real Live 4-Channel Muse 2 Sentence Anchors vs. Isolated Words (`Edge 25b`) ===", flush=True)
    part_b1_full = _eval_muse2_real_sentences_vs_words(way_dir, eng, Z_pca_64[:, :16], Z_mu_64[:16])
    muse_cl_cache = part_b1_full.pop("_part_d_cache")

    # Part B2: Broderick 24 Chapters Word vs Sentence vs A-Optimal Anchors + r^2 Scaling
    part_b2_full = run_part_b2_broderick_word_vs_sentence_anchors(cache_hd, audio_dir, eng, Z_pca_64, Z_mu_64)
    brod_c2_cache = part_b2_full.pop("_part_c2_eeg_cache")
    brod_cl_cache = part_b2_full.pop("_part_d_brod_cache")

    # Part C: Live Zero-NN Living Mind Wave 14A + Edge 23 Fiber-Gauge Steering
    part_c, gallery_bundle = run_part_c_live_living_mind_steering(
        eng, ev_zero, Z_pca_64[:, :16], Z_mu_64[:16], brod_c2_cache
    )
    write_k9_gallery(gallery_bundle)

    # Part D: Strictly Causal Per-Subject Hybrid Real-EEG Closed-Loop Clause Confirmation (`Edge 25d`)
    part_d = run_part_d_closed_loop_clause_confirmation(phys_cl_cache, muse_cl_cache, brod_cl_cache)

    receipt = {
        "experiment": "Pilot K9 (R2 Remediated) — Real-Time Anchor-Gated Brain <-> Living Mind Manifold Sync & Steering (Edge 25)",
        "philosophy": "No AI, No Neural Networks, Zero MKN-4, All Physics / Math / Geometry (Living Lattice dK/dt != 0)",
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "worktree_provenance": _collect_provenance(),
        "part0_lean_edge25_startup_gate": part0,
        "part_a_physionet_20human_dwell_fix_and_drift": part_a_full,
        "part_b1_real_muse2_sentences_vs_words": part_b1_full,
        "part_b2_broderick_24ch_word_vs_sentence_anchors": part_b2_full,
        "part_c_live_living_mind_fiber_gauge_steering": part_c,
        "part_d_hybrid_real_eeg_closed_loop_clause_confirmation": part_d,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {OUT_JSON.name} & gallery -> {OUT_GALLERY.name} ({receipt['wall_clock_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

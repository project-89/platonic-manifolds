#!/usr/bin/env python3
"""PROT-P09 Stage 1: Native Ambient-Space Living Coherence-Capital Sphere (dK/dt != 0 on S^{D-1}).

WHY PROT-P09 EXISTS (REMOVING THE 64D SPECTRAL-LAPLACIAN BOTTLENECK FOUND IN PROT-P08):
  In PROT-P08, adding 92D of pure-physics localized 3D active-pocket + Pauling/Hol backbone-dipole
  + electric-field |E| descriptors pushed zero-weight spherical k-NN directly on native S^{212}
  to a new all-time overall writing record (53.3% RUB / 56.7% JDG; +16.7 pp JDG over amino-acid
  sequence composition, p_holm = 0.0235). However, compressing S^{212} through a 64D global
  Laplacian eigenbasis before running Bessel CLR cost 7.5-9.2 pp because low-rank spectral
  smoothing blurred sharp, localized active-site coordinates across unrelated superfamilies.

PROT-P09 EXACT VARIATIONAL LIVING-LATTICE PHYSICS DIRECTLY ON NATIVE S^{D-1}:
  ZERO neural networks, ZERO spectral truncation, ZERO label supervision during lattice dynamics!
  Every protein starts directly at its native physical unit vector u_i(0) = x_i in S^{D-1}
  (D = 213 for pure Surface+Pocket with ZERO backbone; D = 619 for Hybrid Surface+Pocket+Backbone).

  Exact smooth Free Coherence Capital functional (alignment + physical 3D tether - bond maintenance):
      C_free(U, K) = (1/N) * sum_{(i,j) in E} [ (u_i . u_j) * ln I_0(K_ij) - K_ij^2 / r_ij ]
                   + (gamma / N) * sum_i (x_i . u_i)

  Its exact coupled gradient flow IS the Mother Primitive + Unified Alignment-Coupled Bessel CLR:
      1. Live plastic couplings (dK/dt != 0):
           dK_e / dt = eta_K * [ c_e * (I_1(K_e) / I_0(K_e)) - 2 * K_e / r_e ],   c_e = u_i . u_j
         with exact supercritical bifurcation at r_eff = c_e * r_e > 4 (coherent catalytic pocket
         consensus edges self-amplify; noisy cross-family edges spontaneously prune toward K_e -> 0!).
      2. Coupled spin/oscillator relaxation on S^{D-1} (du/dt != 0):
           h_i = sum_{j in N(i)} ln I_0(K_ij) * u_j + gamma * x_i,   u_i <- normalize(u_i + eta_u * Pi_T(h_i))
      3. Strictly monotone ascent of C_free(U, K) verified numerically at every step!
      4. Direct ZERO-WEIGHT Living-Coupling Readout (Kreadout):
           Uses the evolved living couplings w_qj = ln I_0(K_qj^*) directly as physical transport
           weights to S^2 — ZERO learned parameters!

  Strict 3-Way Nested Causal Ladder on the EXACT same native S^{212} (and S^{618}):
    - Ambient Raw Static       (du/dt = 0, dK/dt = 0): frozen x_i and frozen bare RBF weights
    - Ambient Settled Fixed-K  (du/dt != 0, dK/dt = 0): oscillators relax on S^{D-1}, couplings frozen
    - Ambient Live Bessel CLR  (du/dt != 0, dK/dt != 0): joint C_free ascent + live supercritical CLR!
  All physical hyperparameters (k_knn, r0, gamma) are locked strictly via Superfamily-Grouped
  5-Fold CV inside CAL (ZERO test proteins touched!).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_scaled_physfield_pool import eval_probes_extended

SEED = 20261231
P07_DIR = ROOT / "results" / "protein_catalytic_domain"
P08_DIR = ROOT / "results" / "protein_surface_pocket"
OUT_DIR = ROOT / "results" / "protein_ambient_clr"


def log_i0(k: np.ndarray) -> np.ndarray:
    """Overflow-free exact ln I_0(K) = ln(i0e(K)) + |K| for all K >= 0."""
    ka = np.abs(k)
    return np.log(np.maximum(i0e(ka), 1e-300)) + ka


def bessel_ratio(k: np.ndarray) -> np.ndarray:
    """Exact R_G(K) = I_1(K) / I_0(K) = i1e(K) / i0e(K)."""
    return i1e(k) / np.maximum(i0e(k), 1e-300)


def build_sf_grouped_folds(sf_ids: list[str], n_folds: int = 5) -> list[np.ndarray]:
    """Deterministic balanced Superfamily-Grouped folds strictly inside CAL."""
    uniq_sf = sorted(set(sf_ids))
    sf_to_idxs: dict[str, list[int]] = {s: [] for s in uniq_sf}
    for i, s in enumerate(sf_ids):
        sf_to_idxs[s].append(i)
    uniq_sf.sort(key=lambda s: (-len(sf_to_idxs[s]), s))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for s in uniq_sf:
        tgt = int(np.argmin([len(f) for f in folds]))
        folds[tgt].extend(sf_to_idxs[s])
    return [np.array(f, dtype=int) for f in folds]


def settle_ambient_living_sphere(
    X_cal: np.ndarray,
    X_query: np.ndarray,
    k_knn: int = 25,
    r0: float = 4.6,
    gamma: float = 8.0,
    live_clr: bool = True,
    settle_steps: int = 80,
    query_steps: int = 80,
) -> dict:
    """Exact variational Ambient-Space Living Coherence-Capital Sphere directly on native S^{D-1}.

    Args:
      X_cal:      (N_cal, D) unit-norm calibration states on S^{D-1}
      X_query:    (N_q, D)   unit-norm query states on S^{D-1}
      k_knn:      sparse top-k physical neighbors per oscillator
      r0:         local coordination capacity multiplier around exact supercritical threshold r_eff = 4
      gamma:      physical 3D-structure tether strength (prevents sphere collapse without low-rank truncation)
      live_clr:   True -> live plastic dK/dt != 0 (exact Bessel CLR); False -> frozen K_e == K_e(0) control
      settle_steps: coupled variational ascent iterations on CAL
      query_steps:  coupled inductive query insertion iterations

    Returns dict with settled/live U_cal, U_query, evolved query couplings W_q_live = ln I_0(K_q^*),
    neighbor indices nb_q, exact free Coherence Capital monotonicity stats, and CLR edge pruning diagnostics.
    """
    Xc = X_cal.astype(np.float64)
    Xq = X_query.astype(np.float64)
    n_cal, dim = Xc.shape
    n_q = Xq.shape[0]
    k_use = min(k_knn, n_cal - 1)

    # 1. Build sparse top-k neighbor graph strictly on CAL (100% unsupervised, zero labels!)
    S_cc = Xc @ Xc.T
    np.fill_diagonal(S_cc, -2.0)
    nb_c = np.argpartition(-S_cc, kth=k_use - 1, axis=1)[:, :k_use]
    # Sort each row's neighbors by descending alignment for deterministic indexing
    row_idx = np.arange(n_cal)[:, None]
    s_top = S_cc[row_idx, nb_c]
    ord_c = np.argsort(-s_top, axis=1)
    nb_c = nb_c[row_idx, ord_c]
    c0_c = np.maximum(S_cc[row_idx, nb_c], 1e-6)  # (N_cal, k)

    # Symmetrized local scale: median neighbor alignment per calibration node
    c_med_c = np.maximum(np.median(c0_c, axis=1), 1e-4)  # (N_cal,)
    r_cal = r0 / (0.5 * (c_med_c[:, None] + c_med_c[nb_c]))  # (N_cal, k)

    # Initialize bare couplings K_0 smoothly from bare physical alignment (strictly > 0)
    # Use small-signal supercritical warm scale proportional to exp((c - max)/tau) mapped into [0.5, 3.0]
    K_c = 1.5 * np.exp((c0_c - c0_c[:, :1]) / 0.12)  # (N_cal, k)
    K_c = np.clip(K_c, 0.05, 8.0)
    K_c_init = K_c.copy()
    U_c = Xc.copy()

    def _eval_cal_capital(U_mat: np.ndarray, K_mat: np.ndarray) -> tuple[float, np.ndarray]:
        c_e = np.sum(U_mat[:, None, :] * U_mat[nb_c], axis=2)  # (N_cal, k)
        fi = log_i0(K_mat)
        align_term = float(np.sum(c_e * fi)) / float(n_cal)
        maint_term = float(np.sum((K_mat * K_mat) / r_cal)) / float(n_cal)
        tether_term = gamma * float(np.sum(Xc * U_mat)) / float(n_cal)
        return align_term - maint_term + tether_term, c_e

    cap0, c_e = _eval_cal_capital(U_c, K_c)
    cap = cap0
    lr_u = 0.08
    lr_k = 0.35
    steps_run = 0
    monotone_ok = True

    # 2. Exact coupled variational ascent of C_free(U, K) on native (S^{D-1})^{N_cal}
    for s in range(1, settle_steps + 1):
        # Spin gradient on S^{D-1}
        fi = log_i0(K_c)  # (N_cal, k)
        h_u = np.einsum("nk,nkd->nd", fi, U_c[nb_c]) + gamma * Xc
        g_u = h_u - np.sum(U_c * h_u, axis=1, keepdims=True) * U_c
        gn_u = float(np.linalg.norm(g_u))

        # Exact Bessel CLR gradient on K_e (zeroed when live_clr=False!)
        if live_clr:
            g_k = c_e * bessel_ratio(K_c) - (2.0 * K_c) / r_cal
            gn_k = float(np.linalg.norm(g_k))
        else:
            g_k = np.zeros_like(K_c)
            gn_k = 0.0

        if gn_u <= 1e-11 and gn_k <= 1e-11:
            break

        dir_u = g_u * (math.sqrt(float(n_cal)) / max(gn_u, 1e-12)) if gn_u > 1e-12 else np.zeros_like(U_c)
        # Backtracking line search guaranteeing strictly monotone Free Coherence Capital ascent!
        accepted = False
        su, sk = lr_u, lr_k
        for _ in range(10):
            U_try = U_c + su * dir_u
            U_try /= np.maximum(np.linalg.norm(U_try, axis=1, keepdims=True), 1e-12)
            K_try = np.clip(K_c + sk * g_k, 1e-6, 40.0) if live_clr else K_c
            cap_try, ce_try = _eval_cal_capital(U_try, K_try)
            if cap_try >= cap - 1e-12:
                if cap_try < cap - 1e-10:
                    monotone_ok = False
                U_c, K_c, cap, c_e = U_try, K_try, cap_try, ce_try
                lr_u = min(0.25, su * 1.15)
                lr_k = min(1.20, sk * 1.15)
                accepted = True
                break
            su *= 0.45
            sk *= 0.45
        if not accepted:
            break
        steps_run = s

    cal_k_motion = float(np.linalg.norm(K_c - K_c_init) / max(float(np.linalg.norm(K_c_init)), 1e-12))
    cal_pruned_frac = float(np.mean(K_c < 0.05))
    cal_u_shift = float(np.mean(np.linalg.norm(U_c - Xc, axis=1)))

    # 3. Inductive query insertion directly on native S^{D-1} (ZERO test-to-test coupling!)
    # Find top-k neighbors on the settled calibration sphere U_c
    S_qc = Xq @ U_c.T  # (N_q, N_cal)
    nb_q = np.argpartition(-S_qc, kth=k_use - 1, axis=1)[:, :k_use]
    q_row = np.arange(n_q)[:, None]
    s_qtop = S_qc[q_row, nb_q]
    ord_q = np.argsort(-s_qtop, axis=1)
    nb_q = nb_q[q_row, ord_q]
    c0_q = np.maximum(S_qc[q_row, nb_q], 1e-6)  # (N_q, k)

    # Local self-normalized coordination capacity r_qj = r0 / median(c0_q) -> guarantees supercritical top half!
    c_med_q = np.maximum(np.median(c0_q, axis=1, keepdims=True), 1e-4)
    r_q = r0 / c_med_q  # (N_q, 1) broadcast to (N_q, k)

    K_q = 1.5 * np.exp((c0_q - c0_q[:, :1]) / 0.12)
    K_q = np.clip(K_q, 0.05, 8.0)
    K_q_init = K_q.copy()
    U_q = Xq.copy()
    U_nb_q = U_c[nb_q]  # (N_q, k, D)

    # Per-query exact free coherence capital ascent!
    q_monotone = True
    q_cap_init_sum = 0.0
    q_cap_final_sum = 0.0

    for qi in range(n_q):
        uq = U_q[qi].copy()
        xq = Xq[qi]
        Unb = U_nb_q[qi]  # (k, D)
        kq = K_q[qi].copy()
        rq = float(r_q[qi, 0])

        def _q_cap(u_v: np.ndarray, k_v: np.ndarray) -> tuple[float, np.ndarray]:
            ce = Unb @ u_v
            val = float(np.sum(ce * log_i0(k_v) - (k_v * k_v) / rq)) + gamma * float(np.dot(xq, u_v))
            return val, ce

        qc, qce = _q_cap(uq, kq)
        q_cap_init_sum += qc
        su, sk = 0.10, 0.40
        for _ in range(query_steps):
            fi_q = log_i0(kq)
            hq = (fi_q @ Unb) + gamma * xq
            gu = hq - float(np.dot(uq, hq)) * uq
            gnu = float(np.linalg.norm(gu))
            gk = (qce * bessel_ratio(kq) - (2.0 * kq) / rq) if live_clr else np.zeros_like(kq)
            gnk = float(np.linalg.norm(gk))
            if gnu <= 1e-11 and gnk <= 1e-11:
                break
            du = gu / max(gnu, 1e-12) if gnu > 1e-12 else np.zeros_like(uq)
            acc_q = False
            tu, tk = su, sk
            for _ in range(10):
                u_try = uq + tu * du
                u_try /= max(float(np.linalg.norm(u_try)), 1e-12)
                k_try = np.clip(kq + tk * gk, 1e-6, 40.0) if live_clr else kq
                qc_try, qce_try = _q_cap(u_try, k_try)
                if qc_try >= qc - 1e-12:
                    if qc_try < qc - 1e-10:
                        q_monotone = False
                    uq, kq, qc, qce = u_try, k_try, qc_try, qce_try
                    su = min(0.30, tu * 1.15)
                    sk = min(1.40, tk * 1.15)
                    acc_q = True
                    break
                tu *= 0.45
                tk *= 0.45
            if not acc_q:
                break
        U_q[qi] = uq
        K_q[qi] = kq
        q_cap_final_sum += qc

    # Effective variational spin-coupling weights w_qj = ln I_0(K_qj^*) (exact coefficient in grad_u C_free!)
    W_q_eff = log_i0(K_q)  # (N_q, k)
    assert np.all(W_q_eff.sum(axis=1) > 1e-8), "Collapsed query couplings!"

    q_k_motion = float(np.linalg.norm(K_q - K_q_init) / max(float(np.linalg.norm(K_q_init)), 1e-12))
    q_pruned_frac = float(np.mean(K_q < 0.05))
    q_u_shift = float(np.mean(np.linalg.norm(U_q - Xq, axis=1)))
    # Effective surviving neighbors per query (inverse Simpson / participation ratio of W_q_eff!)
    w_norm = W_q_eff / np.maximum(W_q_eff.sum(axis=1, keepdims=True), 1e-12)
    q_eff_k = float(np.mean(1.0 / np.maximum(np.sum(w_norm * w_norm, axis=1), 1e-12)))

    return {
        "U_cal": U_c,
        "U_query": U_q,
        "nb_q": nb_q,
        "K_q": K_q,
        "W_q_eff": W_q_eff,
        "stats": {
            "dim": int(dim),
            "k_knn": int(k_use),
            "r0": float(r0),
            "gamma": float(gamma),
            "live_clr": bool(live_clr),
            "cal_cap_init": float(cap0),
            "cal_cap_final": float(cap),
            "cal_cap_monotone": bool(monotone_ok and cap >= cap0 - 1e-12),
            "query_cap_init_mean": float(q_cap_init_sum / max(n_q, 1)),
            "query_cap_final_mean": float(q_cap_final_sum / max(n_q, 1)),
            "query_cap_monotone": bool(q_monotone and q_cap_final_sum >= q_cap_init_sum - 1e-10),
            "settle_steps_run": int(steps_run),
            "cal_clr_rel_motion": cal_k_motion,
            "cal_pruned_edge_frac": cal_pruned_frac,
            "cal_u_mean_shift": cal_u_shift,
            "query_clr_rel_motion": q_k_motion,
            "query_pruned_edge_frac": q_pruned_frac,
            "query_u_mean_shift": q_u_shift,
            "query_eff_neighbors": q_eff_k,
        },
    }


def eval_kreadout(nb_q: np.ndarray, W_q: np.ndarray, y_cal: np.ndarray, y_test: np.ndarray, regimes: list[str]) -> dict:
    """Zero-weight direct living-coupling transport accuracy across All / RemHom / UnseenSF."""
    n_q = len(y_test)
    scores = np.zeros((n_q, 4), dtype=np.float64)
    for i in range(n_q):
        yn = y_cal[nb_q[i]]
        wi = W_q[i]
        for c in range(4):
            scores[i, c] = float(wi[yn == c].sum())
    pred = np.argmax(scores, axis=1)
    reg = np.array(regimes)
    m_rem = reg == "twilight_remote_homolog"
    m_uns = reg == "unseen_superfamily"
    return {
        "all_4way": float(np.mean(pred == y_test)),
        "per_class": [float(np.mean(pred[y_test == c] == c)) for c in range(4)],
        "remhom": float(np.mean(pred[m_rem] == y_test[m_rem])) if np.any(m_rem) else 0.0,
        "unseensf": float(np.mean(pred[m_uns] == y_test[m_uns])) if np.any(m_uns) else 0.0,
        "unseensf_per_class": [float(np.mean(pred[m_uns & (y_test == c)] == c)) for c in range(4)],
    }


def eval_centered_ridge_sf_cv(
    Zc: np.ndarray,
    y_cal: np.ndarray,
    Zt: np.ndarray,
    y_test: np.ndarray,
    cal_folds: list[np.ndarray],
    regimes: list[str],
    lams=(0.3, 1.0, 3.0, 10.0, 30.0),
) -> dict:
    """Strictly mean-centered Ridge with lambda chosen by Superfamily-Grouped 5-Fold CAL CV."""
    n = len(y_cal)
    Y_oh = np.eye(4, dtype=np.float64)[y_cal] * 2.0 - 1.0
    best_lam, best_cv = 3.0, -1.0
    for lam in lams:
        cor = 0
        for va in cal_folds:
            tr = np.setdiff1d(np.arange(n), va)
            mu = Zc[tr].mean(axis=0, keepdims=True)
            Xtr, Xva = Zc[tr] - mu, Zc[va] - mu
            W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Zc.shape[1]), Xtr.T @ Y_oh[tr])
            cor += int(np.sum(np.argmax(Xva @ W, axis=1) == y_cal[va]))
        acc = float(cor) / float(n)
        if acc > best_cv:
            best_cv, best_lam = acc, float(lam)

    mu = Zc.mean(axis=0, keepdims=True)
    Xtr, Xte = Zc - mu, Zt - mu
    W = np.linalg.solve(Xtr.T @ Xtr + best_lam * np.eye(Zc.shape[1]), Xtr.T @ Y_oh)
    pred = np.argmax(Xte @ W, axis=1)
    reg = np.array(regimes)
    m_rem = reg == "twilight_remote_homolog"
    m_uns = reg == "unseen_superfamily"
    return {
        "cal_sf_cv5_acc": best_cv,
        "cal_sf_cv5_lam": best_lam,
        "all_4way": float(np.mean(pred == y_test)),
        "per_class": [float(np.mean(pred[y_test == c] == c)) for c in range(4)],
        "remhom": float(np.mean(pred[m_rem] == y_test[m_rem])) if np.any(m_rem) else 0.0,
        "unseensf": float(np.mean(pred[m_uns] == y_test[m_uns])) if np.any(m_uns) else 0.0,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((P07_DIR / "catalytic_cohort_metadata.json").read_text())
    s1_p08 = json.loads((P08_DIR / "stage1_surface_pocket_summary.json").read_text())
    cal_recs = meta["cal_records"]
    test_recs = meta["test_records"]
    cal_sfs = [r["superfamily_id"] for r in cal_recs]
    test_regimes = [r["test_regime"] for r in test_recs]
    cal_folds = build_sf_grouped_folds(cal_sfs, n_folds=5)

    b8 = dict(np.load(P08_DIR / "surface_pocket_bundle.npz"))
    y_cal = b8["y_cal"].astype(int)
    y_test = b8["y_test"].astype(int)
    Xsp_c, Xsp_t = b8["Xsp_cal"].astype(np.float64), b8["Xsp_test"].astype(np.float64)
    Xph_c, Xph_t = b8["Xph_cal"].astype(np.float64), b8["Xph_test"].astype(np.float64)
    Xbb_c, Xbb_t = b8["Xbb_cal"].astype(np.float64), b8["Xbb_test"].astype(np.float64)
    Xaa_c, Xaa_t = b8["Xaa_cal"].astype(np.float64), b8["Xaa_test"].astype(np.float64)
    Xel_c, Xel_t = b8["Xel_cal"].astype(np.float64), b8["Xel_test"].astype(np.float64)
    Xbk_c, Xbk_t = b8["Xbk_cal"].astype(np.float64), b8["Xbk_test"].astype(np.float64)

    # Full 619D native ambient Hybrid sphere (unit-norm SurfPocket + unit-norm Backbone)
    Xhyb_c = np.concatenate([Xsp_c, Xbb_c], axis=1)
    Xhyb_t = np.concatenate([Xsp_t, Xbb_t], axis=1)
    Xhyb_c /= np.maximum(np.linalg.norm(Xhyb_c, axis=1, keepdims=True), 1e-12)
    Xhyb_t /= np.maximum(np.linalg.norm(Xhyb_t, axis=1, keepdims=True), 1e-12)

    print(
        f"[PROT-P09 Stage 1] Native Ambient-Space Living Coherence-Capital Sphere on S^212 (pure Surf+Pocket) "
        f"& S^618 (Hybrid) | CAL={len(y_cal)} -> TEST={len(y_test)} (ZERO 64D spectral bottleneck!)",
        flush=True,
    )

    # 1. Superfamily-Grouped 5-Fold CV STRICTLY INSIDE CAL to lock (k_knn, r0, gamma) — ZERO test peeking!
    print("\n[CAL-Only Superfamily-Grouped 5-Fold CV] Sweeping exact supercritical CLR parameters on native S^212...", flush=True)
    cv_rows = []
    for k_cand in (15, 25, 35):
        for r0_cand in (4.15, 4.40, 4.80, 5.50):
            for gam_cand in (4.0, 8.0, 16.0):
                cor_k = 0
                cor_nw = 0
                eff_ks = []
                pruned_fs = []
                for va in cal_folds:
                    tr = np.setdiff1d(np.arange(len(y_cal)), va)
                    res_f = settle_ambient_living_sphere(
                        Xsp_c[tr], Xsp_c[va],
                        k_knn=k_cand, r0=r0_cand, gamma=gam_cand,
                        live_clr=True, settle_steps=60, query_steps=60,
                    )
                    # Zero-weight Kreadout accuracy on held-out unseen-SF fold
                    nb_f, W_f = res_f["nb_q"], res_f["W_q_eff"]
                    y_tr = y_cal[tr]
                    sc = np.zeros((len(va), 4), dtype=np.float64)
                    for i in range(len(va)):
                        for c in range(4):
                            sc[i, c] = float(W_f[i][y_tr[nb_f[i]] == c].sum())
                    cor_k += int(np.sum(np.argmax(sc, axis=1) == y_cal[va]))
                    # Zero-weight NW15 on settled ambient U
                    S_f = res_f["U_query"] @ res_f["U_cal"].T
                    tk = np.argsort(-S_f, axis=1)[:, :15]
                    sc_nw = np.zeros((len(va), 4), dtype=np.float64)
                    for i in range(len(va)):
                        sims = S_f[i, tk[i]]
                        w = np.exp((sims - sims.max()) / 0.08)
                        for c in range(4):
                            sc_nw[i, c] = float(w[y_tr[tk[i]] == c].sum())
                    cor_nw += int(np.sum(np.argmax(sc_nw, axis=1) == y_cal[va]))
                    eff_ks.append(res_f["stats"]["query_eff_neighbors"])
                    pruned_fs.append(res_f["stats"]["query_pruned_edge_frac"])
                acc_k = float(cor_k) / float(len(y_cal))
                acc_nw = float(cor_nw) / float(len(y_cal))
                cv_rows.append({
                    "k_knn": k_cand,
                    "r0": r0_cand,
                    "gamma": gam_cand,
                    "cal_sf_cv5_kreadout": acc_k,
                    "cal_sf_cv5_nw15": acc_nw,
                    "mean_eff_k": float(np.mean(eff_ks)),
                    "mean_pruned_frac": float(np.mean(pruned_fs)),
                })

    cv_rows.sort(key=lambda r: (-r["cal_sf_cv5_kreadout"], -r["cal_sf_cv5_nw15"]))
    print("  Top 6 CAL SF-Grouped CV5 configs (by zero-weight Kreadout):")
    for row in cv_rows[:6]:
        print(
            f"    k={row['k_knn']:2d} r0={row['r0']:.2f} gam={row['gamma']:4.1f} | "
            f"CAL_SF_CV Kreadout={100*row['cal_sf_cv5_kreadout']:5.1f}% | NW15={100*row['cal_sf_cv5_nw15']:5.1f}% | "
            f"pruned={100*row['mean_pruned_frac']:4.1f}% eff_k={row['mean_eff_k']:.1f}",
            flush=True,
        )
    best = cv_rows[0]
    k_sel, r0_sel, gam_sel = int(best["k_knn"]), float(best["r0"]), float(best["gamma"])
    print(f"  -> LOCKED STRICTLY ON CAL: k_knn={k_sel}, r0={r0_sel}, gamma={gam_sel}\n", flush=True)

    # Also evaluate static bare NW15 on the exact same CAL SF-Grouped CV folds for direct CAL comparison!
    cor_raw_cv = 0
    for va in cal_folds:
        tr = np.setdiff1d(np.arange(len(y_cal)), va)
        S_f = Xsp_c[va] @ Xsp_c[tr].T
        tk = np.argsort(-S_f, axis=1)[:, :15]
        y_tr = y_cal[tr]
        for i in range(len(va)):
            sims = S_f[i, tk[i]]
            w = np.exp((sims - sims.max()) / 0.08)
            sc = [float(w[y_tr[tk[i]] == c].sum()) for c in range(4)]
            if int(np.argmax(sc)) == int(y_cal[va[i]]):
                cor_raw_cv += 1
    raw_nw15_cal_cv = float(cor_raw_cv) / float(len(y_cal))
    print(f"  [CAL SF-CV5 Comparison] Ambient Raw Static NW15 = {100*raw_nw15_cal_cv:.1f}% vs Ambient Live CLR Kreadout = {100*best['cal_sf_cv5_kreadout']:.1f}% (delta={100*(best['cal_sf_cv5_kreadout']-raw_nw15_cal_cv):+.1f} pp)", flush=True)

    # 2. Settle ALL Ambient Spheres with locked (k_sel, r0_sel, gam_sel): Live (dK/dt!=0) & Settled Fixed-K (dK/dt=0)
    sp_amb_live = settle_ambient_living_sphere(Xsp_c, Xsp_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=True, settle_steps=80, query_steps=80)
    sp_amb_fix = settle_ambient_living_sphere(Xsp_c, Xsp_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=False, settle_steps=80, query_steps=80)
    hyb_amb_live = settle_ambient_living_sphere(Xhyb_c, Xhyb_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=True, settle_steps=80, query_steps=80)
    hyb_amb_fix = settle_ambient_living_sphere(Xhyb_c, Xhyb_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=False, settle_steps=80, query_steps=80)
    s121_amb_live = settle_ambient_living_sphere(Xph_c, Xph_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=True, settle_steps=80, query_steps=80)

    for tag, obj in [
        ("surfpkt_amb_live", sp_amb_live),
        ("surfpkt_amb_fixK", sp_amb_fix),
        ("hybrid_amb_live", hyb_amb_live),
        ("hybrid_amb_fixK", hyb_amb_fix),
        ("surf121_amb_live", s121_amb_live),
    ]:
        st = obj["stats"]
        print(
            f"  [{tag:17s}] D={st['dim']:3d} | CAL Cap {st['cal_cap_init']:.2f}->{st['cal_cap_final']:.2f} (mono={st['cal_cap_monotone']}) | "
            f"Q Cap {st['query_cap_init_mean']:.2f}->{st['query_cap_final_mean']:.2f} (mono={st['query_cap_monotone']}) | "
            f"CLR_mot={st['query_clr_rel_motion']:.3f} pruned={100*st['query_pruned_edge_frac']:4.1f}% eff_k={st['query_eff_neighbors']:.1f} u_shift={st['query_u_mean_shift']:.3f}",
            flush=True,
        )

    # 3. Evaluate Stage 1 Geometry across ALL arms (ZERO-WEIGHT Kreadout, ZERO-WEIGHT NW15, Centered Ridge!)
    print("\n=== PROT-P09 STAGE 1: NATIVE AMBIENT-SPACE LIVING LATTICE ON SEALED 100% CATALYTIC TEST (33 RemHom + 87 UnseenSF) ===", flush=True)
    kread_results = {
        "surfpkt_amb_live_Kreadout": eval_kreadout(sp_amb_live["nb_q"], sp_amb_live["W_q_eff"], y_cal, y_test, test_regimes),
        "surfpkt_amb_fixK_Kreadout": eval_kreadout(sp_amb_fix["nb_q"], sp_amb_fix["W_q_eff"], y_cal, y_test, test_regimes),
        "hybrid_amb_live_Kreadout": eval_kreadout(hyb_amb_live["nb_q"], hyb_amb_live["W_q_eff"], y_cal, y_test, test_regimes),
        "hybrid_amb_fixK_Kreadout": eval_kreadout(hyb_amb_fix["nb_q"], hyb_amb_fix["W_q_eff"], y_cal, y_test, test_regimes),
        "surf121_amb_live_Kreadout": eval_kreadout(s121_amb_live["nb_q"], s121_amb_live["W_q_eff"], y_cal, y_test, test_regimes),
    }
    for kname, kr in kread_results.items():
        pc = "/".join(f"{100*x:.0f}" for x in kr["per_class"])
        upc = "/".join(f"{100*x:.0f}" for x in kr["unseensf_per_class"])
        print(
            f"  {kname:26s} | ZERO-WT All={100*kr['all_4way']:4.1f}% [{pc:11s}] Rem={100*kr['remhom']:4.1f}% Uns={100*kr['unseensf']:4.1f}% [{upc:11s}]",
            flush=True,
        )

    print("\n  [Spherical NW15 & Centered SF-CV Ridge Comparison]:", flush=True)
    probe_mats = {
        "surfpkt_amb_live": (sp_amb_live["U_cal"], sp_amb_live["U_query"]),
        "surfpkt_amb_fixK": (sp_amb_fix["U_cal"], sp_amb_fix["U_query"]),
        "surfpkt_raw_static": (Xsp_c, Xsp_t),
        "surfpkt_64d_live_p08": (b8["Z_sp_cal_live"].astype(np.float64), b8["Z_sp_test_live"].astype(np.float64)),
        "hybrid_amb_live": (hyb_amb_live["U_cal"], hyb_amb_live["U_query"]),
        "hybrid_amb_fixK": (hyb_amb_fix["U_cal"], hyb_amb_fix["U_query"]),
        "hybrid_raw_static": (Xhyb_c, Xhyb_t),
        "surf121_amb_live": (s121_amb_live["U_cal"], s121_amb_live["U_query"]),
        "surf121_raw_static": (Xph_c, Xph_t),
        "backbone_only_raw": (Xbb_c, Xbb_t),
        "aacomp20d_seq_only": (Xaa_c, Xaa_t),
        "elem_comp_5d": (Xel_c, Xel_t),
        "bulk4d_control": (Xbk_c, Xbk_t),
    }
    probe_eval = {}
    for pname, (Zc, Zt) in probe_mats.items():
        nw_r = eval_probes_extended(Zc, y_cal, Zt, y_test, test_regimes, lam=3.0)
        crd = eval_centered_ridge_sf_cv(Zc, y_cal, Zt, y_test, cal_folds, test_regimes)
        probe_eval[pname] = {
            "nw15_all": nw_r["nw15_4way"],
            "nw15_rem": nw_r["nw15_remhom"],
            "nw15_uns": nw_r["nw15_unseensf"],
            "nw15_per_class": nw_r["nw15_per_class"],
            "centered_ridge": crd,
        }
        print(
            f"  {pname:22s} | NW15 All={100*nw_r['nw15_4way']:4.1f}% Rem={100*nw_r['nw15_remhom']:4.1f}% Uns={100*nw_r['nw15_unseensf']:4.1f}% | "
            f"CentRidge(lam={crd['cal_sf_cv5_lam']:4.1f}, cv={100*crd['cal_sf_cv5_acc']:4.1f}%) All={100*crd['all_4way']:4.1f}% Rem={100*crd['remhom']:4.1f}% Uns={100*crd['unseensf']:4.1f}%",
            flush=True,
        )

    # 20-permutation shuffle null for zero-weight Kreadout on surfpkt_amb_live
    sh_all, sh_uns = [], []
    for si in range(20):
        rng_s = np.random.default_rng(SEED + 2000 + si)
        y_sh = y_cal[rng_s.permutation(len(y_cal))]
        rk = eval_kreadout(sp_amb_live["nb_q"], sp_amb_live["W_q_eff"], y_sh, y_test, test_regimes)
        sh_all.append(rk["all_4way"])
        sh_uns.append(rk["unseensf"])
    shuf_20 = {
        "n_perms": 20,
        "kreadout_all_mean": float(np.mean(sh_all)),
        "kreadout_all_std": float(np.std(sh_all)),
        "kreadout_uns_mean": float(np.mean(sh_uns)),
        "kreadout_uns_std": float(np.std(sh_uns)),
    }
    print(f"  {'shuffled_20perm_Kread':22s} | All={100*shuf_20['kreadout_all_mean']:4.1f}±{100*shuf_20['kreadout_all_std']:.1f}% | Uns={100*shuf_20['kreadout_uns_mean']:4.1f}±{100*shuf_20['kreadout_uns_std']:.1f}%", flush=True)

    # 4. Save Ambient Living-Sphere bundle & Stage 1 summary!
    np.savez_compressed(
        OUT_DIR / "ambient_clr_bundle.npz",
        y_cal=y_cal,
        y_test=y_test,
        Xsp_cal=Xsp_c.astype(np.float32),
        Xsp_test=Xsp_t.astype(np.float32),
        Xhyb_cal=Xhyb_c.astype(np.float32),
        Xhyb_test=Xhyb_t.astype(np.float32),
        Xph_cal=Xph_c.astype(np.float32),
        Xph_test=Xph_t.astype(np.float32),
        Xbb_cal=Xbb_c.astype(np.float32),
        Xbb_test=Xbb_t.astype(np.float32),
        Xaa_cal=Xaa_c.astype(np.float32),
        Xaa_test=Xaa_t.astype(np.float32),
        Xel_cal=Xel_c.astype(np.float32),
        Xel_test=Xel_t.astype(np.float32),
        Xbk_cal=Xbk_c.astype(np.float32),
        Xbk_test=Xbk_t.astype(np.float32),
        # Native Ambient S^212 (Pure Surface+Pocket, ZERO backbone, ZERO 64D bottleneck)
        U_sp_amb_cal_live=sp_amb_live["U_cal"].astype(np.float32),
        U_sp_amb_test_live=sp_amb_live["U_query"].astype(np.float32),
        nb_sp_amb_live=sp_amb_live["nb_q"].astype(np.int32),
        W_sp_amb_live=sp_amb_live["W_q_eff"].astype(np.float32),
        K_sp_amb_live=sp_amb_live["K_q"].astype(np.float32),
        U_sp_amb_cal_fix=sp_amb_fix["U_cal"].astype(np.float32),
        U_sp_amb_test_fix=sp_amb_fix["U_query"].astype(np.float32),
        nb_sp_amb_fix=sp_amb_fix["nb_q"].astype(np.int32),
        W_sp_amb_fix=sp_amb_fix["W_q_eff"].astype(np.float32),
        # Native Ambient S^618 (Hybrid Surf+Pocket+Backbone, ZERO 64D bottleneck)
        U_hyb_amb_cal_live=hyb_amb_live["U_cal"].astype(np.float32),
        U_hyb_amb_test_live=hyb_amb_live["U_query"].astype(np.float32),
        nb_hyb_amb_live=hyb_amb_live["nb_q"].astype(np.int32),
        W_hyb_amb_live=hyb_amb_live["W_q_eff"].astype(np.float32),
        U_hyb_amb_cal_fix=hyb_amb_fix["U_cal"].astype(np.float32),
        U_hyb_amb_test_fix=hyb_amb_fix["U_query"].astype(np.float32),
        nb_hyb_amb_fix=hyb_amb_fix["nb_q"].astype(np.int32),
        W_hyb_amb_fix=hyb_amb_fix["W_q_eff"].astype(np.float32),
        # Native Ambient S^120 (Old 121D Surface Only for direct comparison)
        U_s121_amb_cal_live=s121_amb_live["U_cal"].astype(np.float32),
        U_s121_amb_test_live=s121_amb_live["U_query"].astype(np.float32),
        nb_s121_amb_live=s121_amb_live["nb_q"].astype(np.int32),
        W_s121_amb_live=s121_amb_live["W_q_eff"].astype(np.float32),
        # Carry over PROT-P08 64D spectral live sphere for direct paired Stage 2 contrast!
        Z_sp_64d_cal_live=b8["Z_sp_cal_live"].astype(np.float32),
        Z_sp_64d_test_live=b8["Z_sp_test_live"].astype(np.float32),
    )

    summary = {
        "experiment": "PROT-P09 Stage 1 — Native Ambient-Space Living Coherence-Capital Sphere (S^{212} & S^{618})",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "seal_audit": s1_p08["seal_audit"],
        "cal_sf_cv5_raw_nw15": raw_nw15_cal_cv,
        "cal_sf_cv5_top10": cv_rows[:10],
        "locked_ambient_cfg": {"k_knn": k_sel, "r0": r0_sel, "gamma": gam_sel},
        "sphere_stats": {
            "surfpkt_amb_live": sp_amb_live["stats"],
            "surfpkt_amb_fixK": sp_amb_fix["stats"],
            "hybrid_amb_live": hyb_amb_live["stats"],
            "hybrid_amb_fixK": hyb_amb_fix["stats"],
            "surf121_amb_live": s121_amb_live["stats"],
        },
        "kreadout_results": kread_results,
        "probe_eval": probe_eval,
        "shuffled_20perm_kreadout": shuf_20,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_ambient_clr_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P09 Stage 1 saved to {OUT_DIR} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

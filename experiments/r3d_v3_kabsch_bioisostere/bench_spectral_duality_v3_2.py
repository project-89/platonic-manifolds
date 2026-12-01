#!/usr/bin/env python3
"""
R3D v3.2 Exploratory Follow-Up — Spectral Lohe-Nyström-Resolvent Duality 20x5 Benchmark
=======================================================================================
Strictly exploratory follow-up to frozen `R3D v3.1.1` (`results_r3d_v3_benchmark.json`).
Tests the exact analytical cures for Nematic Lohe γ-rank-saturation proved in
`Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean`:

  1. `lohe_g10`        : Fixed γ=10 Nematic Lohe (`R3D v3` rank-saturated baseline)
  2. `lohe_auto_gamma` : Exact water-filling trace-matched γ_Nys = Tr(K_+) Nematic Lohe
  3. `burg_lohe_a3`    : Purely local zero-eigendecomposition Burg Log-Det Lohe (α=3.0)
  4. `tikh_resolvent`  : Exact closed-form Graph Laplacian Resolvent (δ=1.0, η=0.05)
                         — exact spectral optimum of Burg Log-Det Lohe
  5. `tikh_heat_b2`    : Exact closed-form Graph Heat Kernel (β=2.0, η=0.05)
                         — exact spectral optimum of Von Neumann Entropic Lohe
  6. `tikh_nys_t00`    : Smooth Tikhonov-regularized Whitened Nyström (t=0.0, η=0.05)
                         — Schatten-p → ∞ limit
  7. `nys_t05`         : Exact `R3D v3` Diffusion Nyström (t=0.5, floor=0.05) baseline
  8. `rawknn`          : Unembedded raw kernel k=10 cosine/similarity baseline

Evaluated on BOTH strict novel-scaffold cohorts (`max OOF ECFP4 < 0.40` asserted on ALL
20/20 distinct repeats, identical splits to `bench_r3d_v3.py`):
  - Cohort B: Expanded ChEMBL `SINGLE PROTEIN` Bioisosteres (`N = 597`, `28` targets, `287` clusters)
  - Cohort A Tier 1: WHO ATC-2 (`N = 1,011`, `27` classes, `469` clusters)

Across ALL 8 kernels (including strict-PSD 3D + all 3 matched placebos):
  - `2D_E7c`, `R3D_v3_strict_PSD`, `R3D_v3_full`,
  - `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_full`,
  - `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal`, `FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE`,
  - `FUSE_PURE_SCHUR_2D_x_RAND`.

Asserts exact bit-for-bit inductive isolation (`tr_drift == 0.0`, `other_te_drift == 0.0`)
on EVERY solver before running the benchmark.

Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "r3d_v2_pharmacophore_field"
V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import build_e6_v4_manifolds as bv4
import r3d_v3_physics as v3p
from bench_r3d_v1 import (
    build_sym_loo_blocks,
    compute_2d_features_v1,
    holm_bonferroni,
    kernel_2d_e7c_train_only,
    knn10_predict_from_sim,
    rbf_kernel_train_only,
)
from bench_r3d_v3 import (
    make_distinct_splits_all20_checked,
    rbf_kernel_train_only_nonzero_med,
    ruzicka_cross_blocks,
    two_level_cluster_test_v3,
)

CACHE = HERE / "cache"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def row_norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


def participation_ratio(Z: np.ndarray) -> float:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Zc, compute_uv=False)
    p = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    return float(1.0 / np.sum(p ** 2))


def water_filling_diagnostics(Kt_tt: np.ndarray, gamma: float) -> Dict[str, float]:
    """Exact theoretical water-filling eigenvalues, Fiedler gap, and γ_Nys = Tr(K_+) on train graph."""
    ev = np.linalg.eigvalsh(Kt_tt)[::-1]
    lam_nt = ev[1:]  # non-trivial spectrum (excluding top stationary mode)
    pos = lam_nt[lam_nt > 0.0]
    gamma_nys = float(np.sum(pos))
    fiedler_gap = float(ev[0] - ev[1]) if len(ev) >= 2 else 0.0

    # Exact water-filling solution on positive non-trivial modes: sum_m (lam_m - tau)_+ = gamma
    # Find largest k such that sum_{m<k} (lam_m - lam_k) < gamma
    if len(lam_nt) == 0 or gamma <= 0.0:
        return {"gamma_nys": gamma_nys, "fiedler_gap": fiedler_gap, "wf_pr": 1.0, "wf_rank": 1}
    csum = np.cumsum(lam_nt)
    k_star = 1
    tau = float(lam_nt[0]) - gamma
    for k in range(1, len(lam_nt) + 1):
        cand_tau = (float(csum[k - 1]) - gamma) / float(k)
        if cand_tau < float(lam_nt[k - 1]) and (k == len(lam_nt) or cand_tau >= float(lam_nt[k])):
            k_star = k
            tau = cand_tau
            break
    sig = np.maximum(lam_nt - tau, 0.0)
    p = sig / max(float(sig.sum()), 1e-12)
    wf_pr = float(1.0 / max(float(np.sum(p ** 2)), 1e-12))
    return {
        "gamma_nys": round(gamma_nys, 4),
        "fiedler_gap": round(fiedler_gap, 5),
        "wf_pr_g10": round(wf_pr, 3),
        "wf_rank_g10": int(k_star),
    }


def inductive_lohe_det_query(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 192,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
    train_steps: int = 350,
    query_steps: int = 200,
    dt: float = 0.25,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Strictly-inductive Nematic Lohe with deterministic row-wise `att_all` query init
    (guarantees bit-for-bit 0.00e+00 transductive drift across arbitrary test batches!).
    """
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(seed)
    Z_tr = row_norm(rng.standard_normal((n_tr, D)))
    tr_run = 0
    tr_max = 1.0
    for st in range(train_steps):
        C = (Z_tr.T @ Z_tr) / float(n_tr)
        m = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) - gamma_nem * (Z_tr @ C) - gamma_mean * m
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Zn = row_norm(Z_tr + dt * V)
        tr_max = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        tr_run = st + 1
        if tr_max < tol and st >= 30:
            break

    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    att_all = Kt_at @ Z_tr
    iso = np.linalg.norm(att_all, axis=1) < 1e-12
    Z_all = row_norm(att_all)
    q_run = 0
    for st in range(query_steps):
        G = att_all - gamma_nem * (Z_all @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        Zn = row_norm(Z_all + dt * V)
        q_max = float(np.linalg.norm(Zn - Z_all, axis=1).max())
        Z_all = Zn
        q_run = st + 1
        if q_max < tol and st >= 20:
            break
    Z_all[iso] = 0.0
    return Z_all.astype(np.float32), {
        "gamma_nem": float(gamma_nem),
        "PR_train": round(participation_ratio(Z_tr), 3),
        "train_steps": tr_run,
        "query_steps": q_run,
    }


def inductive_burg_logdet_lohe(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 192,
    alpha: float = 3.0,
    eps_scale: float = 0.2,
    gamma_mean: float = 0.5,
    train_steps: int = 350,
    query_steps: int = 150,
    dt: float = 0.20,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Purely local, zero-eigendecomposition Burg Log-Det Lohe oscillator solver:
      E(Z) = -(1/2N) Tr(K Z Z^T) - (α / 2D) log det(C + ε I_D) + (γ_mean / 2) ||z̄||^2
    Its exact spectrahedron minimizer is the Graph Laplacian Resolvent (τI - K)^{-1}.
    Uses deterministic row-wise `att_all` query initialization for bit-for-bit inductive isolation.
    """
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(seed)
    Z_tr = row_norm(rng.standard_normal((n_tr, D)))
    eps = eps_scale / float(D)
    I_D = np.eye(D, dtype=np.float64)

    def _energy(Z: np.ndarray) -> float:
        C = (Z.T @ Z) / float(n_tr)
        _, ld = np.linalg.slogdet(C + eps * I_D)
        m = Z.mean(axis=0)
        return (
            (-0.5 / float(n_tr)) * float(np.sum(Z * (Kt_tt @ Z)))
            - 0.5 * (alpha / float(D)) * float(ld)
            + 0.5 * gamma_mean * float(m @ m)
        )

    e0 = _energy(Z_tr)
    tr_run = 0
    for st in range(train_steps):
        C = (Z_tr.T @ Z_tr) / float(n_tr)
        C_inv = np.linalg.inv(C + eps * I_D)
        m = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) + (alpha / float(D)) * (Z_tr @ C_inv) - gamma_mean * m
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(dt, 0.5 / max(vmax, 1e-12))
        Zn = row_norm(Z_tr + step * V)
        mx = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        tr_run = st + 1
        if mx < tol and st >= 30:
            break
    e1 = _energy(Z_tr)

    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    C_inv = np.linalg.inv(C_tr + eps * I_D)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    att_all = Kt_at @ Z_tr
    iso = np.linalg.norm(att_all, axis=1) < 1e-12

    Z_all = row_norm(att_all)
    q_run = 0
    for st in range(query_steps):
        G = att_all + (alpha / float(D)) * (Z_all @ C_inv) - gamma_mean * m_tr
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(dt, 0.5 / max(vmax, 1e-12))
        Zn = row_norm(Z_all + step * V)
        mx = float(np.linalg.norm(Zn - Z_all, axis=1).max())
        Z_all = Zn
        q_run = st + 1
        if mx < tol and st >= 20:
            break
    Z_all[iso] = 0.0
    return Z_all.astype(np.float32), {
        "alpha": float(alpha),
        "PR_train": round(participation_ratio(Z_tr), 3),
        "train_dE": round(float(e1 - e0), 5),
        "train_steps": tr_run,
        "query_steps": q_run,
    }


def spectral_tikhonov_bundle(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 192,
    delta_res: float = 1.0,
    beta_heat: float = 2.0,
    eta: float = 0.05,
) -> Dict[str, Tuple[np.ndarray, float]]:
    """
    Single shared partial eigendecomposition on Kt_tt returning ALL four closed-form spectral charts:
      - `nys_t05`: Exact `R3D v3` Diffusion Nyström (t=0.5, floor=0.05)
      - `tikh_resolvent`: Floor-free Graph Laplacian Resolvent (δ=1.0, η=0.05)
      - `tikh_heat_b2`: Floor-free Graph Heat Kernel (β=2.0, η=0.05)
      - `tikh_nys_t00`: Floor-free Whitened Nyström (t=0.0, η=0.05)
    """
    n_tr = Kt_tt.shape[0]
    d_eff = min(D, n_tr - 3)
    evals, evecs = eigh(Kt_tt, subset_by_index=[n_tr - (d_eff + 2), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : d_eff + 1]
    U_tr = evecs[:, 1 : d_eff + 1]
    proj = Kt_at @ U_tr  # shape (N_all, d_eff)

    # 1. Exact R3D v3 Diffusion Nyström (t=0.5, floor=0.05)
    safe_lam = np.where(lam > 0.05, lam, 0.05)
    w_nys05 = np.power(np.maximum(lam, 1e-6), 0.5) / safe_lam
    Z_nys05 = row_norm(proj * w_nys05[None, :]).astype(np.float32)

    # Smooth Tikhonov inverse factor (zero discontinuous floor!)
    tikh_inv = 1.0 / (np.maximum(lam, 0.0) + eta)

    # 2. Exact Graph Laplacian Resolvent (Burg Log-Det spectral optimum)
    tau = float(lam[0]) + delta_res
    w_res = tikh_inv / np.sqrt(np.maximum(tau - lam, 1e-6))
    Z_res = row_norm(proj * w_res[None, :]).astype(np.float32)

    # 3. Exact Graph Heat Kernel (Von Neumann Entropic Lohe optimum)
    w_heat = tikh_inv * np.exp(0.5 * beta_heat * lam)
    Z_heat = row_norm(proj * w_heat[None, :]).astype(np.float32)

    # 4. Smooth Whitened Nyström (t=0.0, Schatten p → ∞)
    Z_nys00 = row_norm(proj * tikh_inv[None, :]).astype(np.float32)

    return {
        "nys_t05": (Z_nys05, participation_ratio(Z_nys05[:n_tr])),
        "tikh_resolvent": (Z_res, participation_ratio(Z_res[:n_tr])),
        "tikh_heat_b2": (Z_heat, participation_ratio(Z_heat[:n_tr])),
        "tikh_nys_t00": (Z_nys00, participation_ratio(Z_nys00[:n_tr])),
    }


def verify_inductive_isolation_all_solvers(Kt_tt: np.ndarray, Kt_et: np.ndarray) -> Dict[str, Any]:
    """Strict CI Gate T_iso_duality: assert exact 0.00e+00 train & other-test drift for EVERY solver."""
    n_tr = Kt_tt.shape[0]
    K_at_ref = np.vstack([Kt_tt, Kt_et])
    Kt_et_pert = Kt_et.copy()
    Kt_et_pert[0] = np.roll(Kt_et_pert[0], 7) * 0.5
    K_at_pert = np.vstack([Kt_tt, Kt_et_pert])

    def _check(name: str, Z_ref: np.ndarray, Z_pert: np.ndarray) -> Dict[str, float]:
        tr_d = float(np.max(np.abs(Z_ref[:n_tr] - Z_pert[:n_tr])))
        other_d = float(np.max(np.abs(Z_ref[n_tr + 1 :] - Z_pert[n_tr + 1 :])))
        te0_d = float(np.max(np.abs(Z_ref[n_tr] - Z_pert[n_tr])))
        assert tr_d == 0.0, f"{name}: train drift {tr_d} != 0!"
        assert other_d == 0.0, f"{name}: other-test drift {other_d} != 0!"
        assert te0_d > 1e-3, f"{name}: perturbed test row did not respond ({te0_d})!"
        return {"tr_drift": tr_d, "other_te_drift": other_d, "pert_te0_diff": round(te0_d, 5)}

    out: Dict[str, Any] = {}
    b_ref = spectral_tikhonov_bundle(Kt_tt, K_at_ref, D=192)
    b_pert = spectral_tikhonov_bundle(Kt_tt, K_at_pert, D=192)
    for k in b_ref:
        out[k] = _check(k, b_ref[k][0], b_pert[k][0])

    # Cross-check nys_t05 bit-equivalence to bv4.inductive_nystrom_sym_loo
    Z_bv4 = bv4.inductive_nystrom_sym_loo(Kt_tt, K_at_ref, D=192, diffusion_t=0.5)
    out["nys_t05_vs_bv4_max_abs"] = float(np.max(np.abs(b_ref["nys_t05"][0] - Z_bv4)))
    assert out["nys_t05_vs_bv4_max_abs"] < 1e-6, "nys_t05 diverged from bv4 baseline!"

    Z_l1, _ = inductive_lohe_det_query(Kt_tt, K_at_ref, D=192, gamma_nem=10.0, seed=42)
    Z_l2, _ = inductive_lohe_det_query(Kt_tt, K_at_pert, D=192, gamma_nem=10.0, seed=42)
    out["lohe_g10"] = _check("lohe_g10", Z_l1, Z_l2)

    Z_b1, binfo = inductive_burg_logdet_lohe(Kt_tt, K_at_ref, D=192, alpha=3.0, seed=42)
    Z_b2, _ = inductive_burg_logdet_lohe(Kt_tt, K_at_pert, D=192, alpha=3.0, seed=42)
    out["burg_lohe_a3"] = {**_check("burg_lohe_a3", Z_b1, Z_b2), "train_dE": binfo["train_dE"]}
    assert binfo["train_dE"] < 0.0, f"Burg Lohe energy did not decrease: {binfo['train_dE']}"
    out["all_pass"] = True
    return out


_G: Dict[str, Any] = {}


def _init_worker(payload: Dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _G.update(payload)


def _pred_z_cos(Z: np.ndarray, n_tr: int, y_tr: np.ndarray, C_cls: int) -> np.ndarray:
    Z_tr = row_norm(Z[:n_tr].astype(np.float64))
    Z_te = row_norm(Z[n_tr:].astype(np.float64))
    return knn10_predict_from_sim(Z_te @ Z_tr.T, y_tr, C_cls, k=10)


KERNELS_EVAL = (
    "2D_E7c",
    "R3D_v3_strict_PSD",
    "R3D_v3_full",
    "FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD",
    "FUSE_PURE_SCHUR_2D_x_R3D_v3_full",
    "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal",
    "FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE",
    "FUSE_PURE_SCHUR_2D_x_RAND",
)

SOLVERS_EVAL = (
    "rawknn",
    "lohe_g10",
    "lohe_auto_gamma",
    "burg_lohe_a3",
    "nys_t05",
    "tikh_resolvent",
    "tikh_heat_b2",
    "tikh_nys_t00",
)


def _run_repeat(r: int) -> Dict[str, Any]:
    folds = _G["repeats"][r]
    y = _G["y"]
    C_cls = _G["C_cls"]
    N = len(y)
    item_bal_w = _G["item_bal_w"]
    cluster_members = _G["cluster_members"]

    feat2d_sub = _G["feat2d_sub"]
    D_pharm_2d_list = _G["D_pharm_2d_list"]
    fam_ids_list = _G["fam_ids_list"]
    median_ratios = _G["median_ratios"]

    K_Darboux_Field_PSD = _G["K_Darboux_Field_PSD"]
    K_Darboux_Field_Max = _G["K_Darboux_Field_Max"]
    K_P3D_3D_ens = _G["K_P3D_3D_ens"]
    K_P3D_3D_flex = _G["K_P3D_3D_flex"]
    X_P3D_4pt_chiral = _G["X_P3D_4pt_chiral"]
    X_R3D_v1_plusQ = _G["X_R3D_v1_plusQ"]
    X_SIZE_CHARGE = _G["X_SIZE_CHARGE"]

    # Exact same fresh multi-seed X_RAND_r and lohe_seed as bench_r3d_v3.py!
    X_RAND_r = np.random.default_rng(20261128 + 97 * r).standard_normal((N, 64))
    lohe_seed = 42 + 17 * r

    arm_preds: Dict[str, np.ndarray] = {
        f"{k}__{s}": np.zeros(N, dtype=np.int64) for k in KERNELS_EVAL for s in SOLVERS_EVAL
    }
    diag_logs: Dict[str, Dict[str, List[float]]] = {}

    def _log(key: str, metric: str, val: float) -> None:
        diag_logs.setdefault(key, {}).setdefault(metric, []).append(float(val))

    for tr, te in folds:
        n_tr = len(tr)
        K2_tt_raw, K2_et = kernel_2d_e7c_train_only(feat2d_sub, tr, te)
        K2_tt_1 = K2_tt_raw.copy()
        np.fill_diagonal(K2_tt_1, 1.0)

        K_v1q_raw, K_v1q_et = rbf_kernel_train_only(X_R3D_v1_plusQ[tr], X_R3D_v1_plusQ[te], zscore=True)
        K_v1q_1 = K_v1q_raw.copy(); np.fill_diagonal(K_v1q_1, 1.0)

        K_szq_raw, K_szq_et = rbf_kernel_train_only(X_SIZE_CHARGE[tr], X_SIZE_CHARGE[te], zscore=True)
        K_szq_1 = K_szq_raw.copy(); np.fill_diagonal(K_szq_1, 1.0)

        K_rnd_raw, K_rnd_et = rbf_kernel_train_only(X_RAND_r[tr], X_RAND_r[te], zscore=True)
        K_rnd_1 = K_rnd_raw.copy(); np.fill_diagonal(K_rnd_1, 1.0)

        K_4pt_1, K_4pt_et = rbf_kernel_train_only_nonzero_med(X_P3D_4pt_chiral[tr], X_P3D_4pt_chiral[te])

        scale_alpha = float(np.median(median_ratios[tr]))
        X_cal_tr = v3p.compute_calibrated_2d_topo_block(
            [D_pharm_2d_list[i] for i in tr], [fam_ids_list[i] for i in tr], scale_alpha
        )
        X_cal_te = v3p.compute_calibrated_2d_topo_block(
            [D_pharm_2d_list[i] for i in te], [fam_ids_list[i] for i in te], scale_alpha
        )
        Kp2cal_1, Kp2cal_et = ruzicka_cross_blocks(X_cal_tr, X_cal_te)

        Kdp_1, Kdp_et = K_Darboux_Field_PSD[np.ix_(tr, tr)], K_Darboux_Field_PSD[np.ix_(te, tr)]
        Kdm_1, Kdm_et = K_Darboux_Field_Max[np.ix_(tr, tr)], K_Darboux_Field_Max[np.ix_(te, tr)]
        Kp3e_1, Kp3e_et = K_P3D_3D_ens[np.ix_(tr, tr)], K_P3D_3D_ens[np.ix_(te, tr)]
        Kp3f_1, Kp3f_et = K_P3D_3D_flex[np.ix_(tr, tr)], K_P3D_3D_flex[np.ix_(te, tr)]

        Kfc_1 = 0.70 * Kp3f_1 + 0.30 * K_4pt_1
        Kfc_et = 0.70 * Kp3f_et + 0.30 * K_4pt_et

        Kv3_psd_1 = 0.35 * Kdp_1 + 0.35 * Kp3e_1 + 0.10 * Kfc_1 + 0.20 * K_v1q_1
        Kv3_psd_et = 0.35 * Kdp_et + 0.35 * Kp3e_et + 0.10 * Kfc_et + 0.20 * K_v1q_et

        Kv3_full_1 = 0.25 * Kdp_1 + 0.20 * Kdm_1 + 0.25 * Kp3e_1 + 0.10 * Kfc_1 + 0.20 * K_v1q_1
        Kv3_full_et = 0.25 * Kdp_et + 0.20 * Kdm_et + 0.25 * Kp3e_et + 0.10 * Kfc_et + 0.20 * K_v1q_et

        blocks = {
            "2D_E7c": (K2_tt_1, K2_et),
            "R3D_v3_strict_PSD": (Kv3_psd_1, Kv3_psd_et),
            "R3D_v3_full": (Kv3_full_1, Kv3_full_et),
            "FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD": (K2_tt_1 * Kv3_psd_1, K2_et * Kv3_psd_et),
            "FUSE_PURE_SCHUR_2D_x_R3D_v3_full": (K2_tt_1 * Kv3_full_1, K2_et * Kv3_full_et),
            "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal": (K2_tt_1 * Kp2cal_1, K2_et * Kp2cal_et),
            "FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE": (K2_tt_1 * K_szq_1, K2_et * K_szq_et),
            "FUSE_PURE_SCHUR_2D_x_RAND": (K2_tt_1 * K_rnd_1, K2_et * K_rnd_et),
        }

        for kname, (K1, Ket) in blocks.items():
            arm_preds[f"{kname}__rawknn"][te] = knn10_predict_from_sim(Ket, y[tr], C_cls, k=10)
            K0 = K1.copy()
            np.fill_diagonal(K0, 0.0)
            Kt_tt, Kt_et = build_sym_loo_blocks(K0, Ket, knn_k=25)
            K_at = np.vstack([Kt_tt, Kt_et])

            # 1. Exact analytical water-filling diagnostics & trace-matched gamma_Nys
            wf = water_filling_diagnostics(Kt_tt, gamma=10.0)
            _log(kname, "gamma_nys", wf["gamma_nys"])
            _log(kname, "fiedler_gap", wf["fiedler_gap"])
            _log(kname, "wf_pr_g10", wf["wf_pr_g10"])

            # 2. All 4 closed-form spectral charts from a single partial eigh
            spec_bundle = spectral_tikhonov_bundle(Kt_tt, K_at, D=192, delta_res=1.0, beta_heat=2.0, eta=0.05)
            for sname, (Zs, pr_s) in spec_bundle.items():
                arm_preds[f"{kname}__{sname}"][te] = _pred_z_cos(Zs, n_tr, y[tr], C_cls)
                _log(kname, f"PR_{sname}", pr_s)

            # 3. Fixed γ=10 Nematic Lohe
            Z_g10, info_g10 = inductive_lohe_det_query(Kt_tt, K_at, D=192, gamma_nem=10.0, seed=lohe_seed)
            arm_preds[f"{kname}__lohe_g10"][te] = _pred_z_cos(Z_g10, n_tr, y[tr], C_cls)
            _log(kname, "PR_lohe_g10", info_g10["PR_train"])

            # 4. Exact trace-matched γ_Nys = Tr(K_+) Nematic Lohe
            Z_auto, info_auto = inductive_lohe_det_query(
                Kt_tt, K_at, D=192, gamma_nem=max(wf["gamma_nys"], 1.0), seed=lohe_seed
            )
            arm_preds[f"{kname}__lohe_auto_gamma"][te] = _pred_z_cos(Z_auto, n_tr, y[tr], C_cls)
            _log(kname, "PR_lohe_auto_gamma", info_auto["PR_train"])

            # 5. Purely local zero-eigendecomposition Burg Log-Det Lohe (α=3.0)
            Z_burg, info_burg = inductive_burg_logdet_lohe(Kt_tt, K_at, D=192, alpha=3.0, seed=lohe_seed)
            arm_preds[f"{kname}__burg_lohe_a3"][te] = _pred_z_cos(Z_burg, n_tr, y[tr], C_cls)
            _log(kname, "PR_burg_lohe_a3", info_burg["PR_train"])
            _log(kname, "dE_burg_lohe_a3", info_burg["train_dE"])

    cbal_out: Dict[str, np.ndarray] = {}
    bal_out: Dict[str, float] = {}
    f1_out: Dict[str, float] = {}
    for aname, pred in arm_preds.items():
        correct = (pred == y).astype(np.float64)
        cbal = np.empty(len(cluster_members), dtype=np.float64)
        for cj, mems in enumerate(cluster_members):
            wm = item_bal_w[mems]
            cbal[cj] = float(np.sum(wm * correct[mems]) / np.sum(wm))
        cbal_out[aname] = cbal
        bal_out[aname] = float(balanced_accuracy_score(y, pred))
        f1_out[aname] = float(f1_score(y, pred, average="macro", zero_division=0))

    diag_mean = {k: {m: float(np.mean(v)) for m, v in md.items()} for k, md in diag_logs.items()}
    return {"r": r, "cbal": cbal_out, "bal": bal_out, "f1": f1_out, "diag": diag_mean}


def eval_cohort(
    cohort_key: str,
    cohort_name: str,
    sub_items: List[Dict[str, Any]],
    idxs: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    C_cls: int,
    v3_npz: Any,
    v3_dist: Dict[str, Any],
    X_v1q_full: np.ndarray,
    X_szq_full: np.ndarray,
    n_repeats: int = 20,
) -> Dict[str, Any]:
    t0 = time.time()
    feat2d_sub = compute_2d_features_v1(sub_items)
    repeats, split_diag = make_distinct_splits_all20_checked(y, clusters, feat2d_sub["T4"], n_repeats=n_repeats, n_splits=5)

    # Run strict inductive isolation CI gate on repeat 0, fold 0!
    tr0, te0 = repeats[0][0]
    K2_0, K2_et0 = kernel_2d_e7c_train_only(feat2d_sub, tr0, te0)
    np.fill_diagonal(K2_0, 0.0)
    Kt_tt0, Kt_et0 = build_sym_loo_blocks(K2_0, K2_et0, knn_k=25)
    iso_gate = verify_inductive_isolation_all_solvers(Kt_tt0, Kt_et0)
    print(f"[{cohort_key}] CI Gate T_iso_duality PASS (all solvers 0.00e+00 train & other-test drift!)", flush=True)

    cls_counts = np.bincount(y, minlength=C_cls).astype(np.float64)
    item_bal_w = 1.0 / (C_cls * np.maximum(cls_counts[y], 1.0))
    uniq_cl = np.unique(clusters)
    cluster_members = [np.where(clusters == c)[0] for c in uniq_cl]
    cluster_bal_w = np.array([float(item_bal_w[m].sum()) for m in cluster_members], dtype=np.float64)
    cluster_bal_w /= cluster_bal_w.sum()

    def _smat(K: np.ndarray) -> np.ndarray:
        return K[np.ix_(idxs, idxs)].astype(np.float64)

    payload: Dict[str, Any] = {
        "repeats": repeats,
        "y": y,
        "C_cls": C_cls,
        "item_bal_w": item_bal_w,
        "cluster_members": cluster_members,
        "feat2d_sub": feat2d_sub,
        "D_pharm_2d_list": [v3_dist["D_pharm_2d"][int(i)] for i in idxs],
        "fam_ids_list": [v3_dist["pharm_fam_ids"][int(i)] for i in idxs],
        "median_ratios": v3_npz["median_d3d_over_d2d"][idxs].astype(np.float64),
        "K_Darboux_Field_PSD": _smat(v3_npz["K_Darboux_Field_PSD"]),
        "K_Darboux_Field_Max": _smat(v3_npz["K_Darboux_Field_Max"]),
        "K_P3D_3D_ens": _smat(v3_npz["K_P3D_3D_ens"]),
        "K_P3D_3D_flex": _smat(v3_npz["K_P3D_3D_flex"]),
        "X_P3D_4pt_chiral": v3_npz["P3D_4pt_chiral"][idxs].astype(np.float64),
        "X_R3D_v1_plusQ": X_v1q_full[idxs].astype(np.float64),
        "X_SIZE_CHARGE": X_szq_full[idxs].astype(np.float64),
    }

    n_workers = min(8, os.cpu_count() or 4)
    res_list: List[Dict[str, Any]] = [None] * n_repeats  # type: ignore
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = {ex.submit(_run_repeat, r): r for r in range(n_repeats)}
        for fut in as_completed(futs):
            r = futs[fut]
            res_list[r] = fut.result()

    arms = sorted(res_list[0]["bal"].keys())
    cbal_by_arm = {a: np.stack([res_list[r]["cbal"][a] for r in range(n_repeats)], axis=0) for a in arms}
    arm_summary: Dict[str, Any] = {}
    for a in arms:
        bals = np.array([res_list[r]["bal"][a] for r in range(n_repeats)])
        f1s = np.array([res_list[r]["f1"][a] for r in range(n_repeats)])
        arm_summary[a] = {
            "bal_acc_mean": round(float(bals.mean()), 5),
            "bal_acc_split_sd": round(float(bals.std(ddof=1)), 5),
            "macro_f1_mean": round(float(f1s.mean()), 5),
        }

    diag_summary: Dict[str, Dict[str, float]] = {}
    for k in KERNELS_EVAL:
        diag_summary[k] = {}
        for m in res_list[0]["diag"][k].keys():
            diag_summary[k][m] = round(float(np.mean([res_list[r]["diag"][k][m] for r in range(n_repeats)])), 4)

    elapsed = round(time.time() - t0, 1)
    print(f"\n[{cohort_key}] {cohort_name} (N={len(idxs)}, C={C_cls}, clusters={len(uniq_cl)}, {elapsed}s):", flush=True)
    header = f"{'Solver':16s} | {'2D_E7c':>7s} | {'P2CAL':>7s} | {'SZ+Q':>7s} | {'RAND':>7s} | {'V3_PSD':>7s} | {'V3_FULL':>7s} | {'V3-2D':>7s} | {'V3-P2C':>7s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for s in SOLVERS_EVAL:
        s2 = arm_summary[f"2D_E7c__{s}"]["bal_acc_mean"] * 100
        sp = arm_summary[f"FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal__{s}"]["bal_acc_mean"] * 100
        sq = arm_summary[f"FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE__{s}"]["bal_acc_mean"] * 100
        sr = arm_summary[f"FUSE_PURE_SCHUR_2D_x_RAND__{s}"]["bal_acc_mean"] * 100
        sv_p = arm_summary[f"FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD__{s}"]["bal_acc_mean"] * 100
        sv_f = arm_summary[f"FUSE_PURE_SCHUR_2D_x_R3D_v3_full__{s}"]["bal_acc_mean"] * 100
        print(f"{s:16s} | {s2:6.2f}% | {sp:6.2f}% | {sq:6.2f}% | {sr:6.2f}% | {sv_p:6.2f}% | {sv_f:6.2f}% | {sv_f-s2:+6.2f} | {sv_f-sp:+6.2f}", flush=True)

    return {
        "name": cohort_name,
        "N": int(len(idxs)),
        "n_classes": int(C_cls),
        "n_clusters": int(len(uniq_cl)),
        "chance_bal_acc": round(1.0 / C_cls, 5),
        "split_diagnostics": split_diag,
        "inductive_isolation_gate": iso_gate,
        "spectral_diagnostics": diag_summary,
        "elapsed_s": elapsed,
        "arms": arm_summary,
        "_cbal_by_arm": cbal_by_arm,
        "_cluster_bal_w": cluster_bal_w,
    }


def main() -> None:
    t_all = time.time()
    print("=== R3D v3.2 Exploratory 20x5 Spectral Lohe-Nyström-Resolvent Duality Benchmark ===", flush=True)

    # Load Cohort B
    cohort_b_json = json.loads((CACHE / "r3d_v3_single_protein_cohort.json").read_text())
    items_b = cohort_b_json["items"]
    v3_b_npz = np.load(CACHE / "r3d_v3_cohort_b.npz")
    with open(CACHE / "r3d_v3_cohort_b_2d_dist.pkl", "rb") as f:
        v3_b_dist = pickle.load(f)
    tgt_ids_b = sorted(set(it["target_chembl_id"] for it in items_b))
    tgt_to_y_b = {t: i for i, t in enumerate(tgt_ids_b)}
    y_b = np.array([tgt_to_y_b[it["target_chembl_id"]] for it in items_b], dtype=np.int64)
    cl_b = np.array([int(it["cluster_id"]) for it in items_b], dtype=np.int64)
    X_szq_b = np.hstack([v3_b_npz["S_2D"], v3_b_npz["C_charge"]]).astype(np.float64)

    res_b = eval_cohort(
        cohort_key="cohort_b_single_protein",
        cohort_name="Cohort B — Expanded ChEMBL SINGLE PROTEIN Bioisosteres (N=597, 28 targets)",
        sub_items=items_b,
        idxs=np.arange(len(items_b), dtype=np.int64),
        y=y_b,
        clusters=cl_b,
        C_cls=len(tgt_ids_b),
        v3_npz=v3_b_npz,
        v3_dist=v3_b_dist,
        X_v1q_full=v3_b_npz["R3D_v1_plusQ"],
        X_szq_full=X_szq_b,
        n_repeats=20,
    )

    # Load Cohort A Tier 1 (WHO ATC-2)
    cohort_a_json = json.loads((V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())
    items_a = cohort_a_json["items"]
    tiers_a = json.loads((V2_DIR / "cache" / "r3d_v2_cohorts.json").read_text())
    v1_a_npz = np.load(V1_DIR / "cache" / "r3d_v1_1_spectra.npz")
    v3_a_npz = np.load(CACHE / "r3d_v3_cohort_a.npz")
    with open(CACHE / "r3d_v3_cohort_a_2d_dist.pkl", "rb") as f:
        v3_a_dist = pickle.load(f)
    X_szq_a = np.hstack([v1_a_npz["S_2D"], v1_a_npz["C_charge"]]).astype(np.float64)

    tc1 = tiers_a["tier1_atc2"]
    idxs_a1 = np.array(tc1["indices"], dtype=np.int64)
    res_a1 = eval_cohort(
        cohort_key="cohort_a_tier1_atc2",
        cohort_name=f"Cohort A — {tc1['name']}",
        sub_items=[items_a[int(i)] for i in idxs_a1],
        idxs=idxs_a1,
        y=np.array(tc1["y"], dtype=np.int64),
        clusters=np.array(tc1["clusters"], dtype=np.int64),
        C_cls=len(tc1["classes"]),
        v3_npz=v3_a_npz,
        v3_dist=v3_a_dist,
        X_v1q_full=v1_a_npz["R3D_v1_plusQ"],
        X_szq_full=X_szq_a,
        n_repeats=20,
    )

    # Exploratory Contrast Battery (Explicitly Labelled + Unified Holm-Bonferroni across all contrasts!)
    def _test(tres: Dict[str, Any], aa: str, ab: str, seed: int) -> Dict[str, Any]:
        t = two_level_cluster_test_v3(
            tres["_cbal_by_arm"][aa], tres["_cbal_by_arm"][ab], tres["_cluster_bal_w"], n_boot=10000, seed=seed
        )
        t["arm_a"] = aa
        t["arm_b"] = ab
        return t

    contrasts: Dict[str, Any] = {}
    specs: List[Tuple[str, Dict[str, Any], str, str, str]] = []
    for cname, tres in (("cohort_b_single_protein", res_b), ("cohort_a_tier1_atc2", res_a1)):
        k_v3 = "FUSE_PURE_SCHUR_2D_x_R3D_v3_full"
        k_psd = "FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD"
        k_2d = "2D_E7c"
        k_p2c = "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal"
        k_szq = "FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE"
        k_rnd = "FUSE_PURE_SCHUR_2D_x_RAND"

        # A. Solver-cure contrasts on FUSE_V3
        specs.extend([
            (f"{cname}__auto_gamma_gt_lohe_g10_on_V3", tres, cname, f"{k_v3}__lohe_auto_gamma", f"{k_v3}__lohe_g10"),
            (f"{cname}__burg_a3_gt_lohe_g10_on_V3", tres, cname, f"{k_v3}__burg_lohe_a3", f"{k_v3}__lohe_g10"),
            (f"{cname}__burg_a3_gt_nys_t05_on_V3", tres, cname, f"{k_v3}__burg_lohe_a3", f"{k_v3}__nys_t05"),
            (f"{cname}__burg_a3_gt_rawknn_on_V3", tres, cname, f"{k_v3}__burg_lohe_a3", f"{k_v3}__rawknn"),
            (f"{cname}__tikh_res_gt_nys_t05_on_V3", tres, cname, f"{k_v3}__tikh_resolvent", f"{k_v3}__nys_t05"),
            (f"{cname}__tikh_res_gt_rawknn_on_V3", tres, cname, f"{k_v3}__tikh_resolvent", f"{k_v3}__rawknn"),
            (f"{cname}__tikh_res_gt_lohe_g10_on_V3", tres, cname, f"{k_v3}__tikh_resolvent", f"{k_v3}__lohe_g10"),
            (f"{cname}__tikh_heat_gt_nys_t05_on_V3", tres, cname, f"{k_v3}__tikh_heat_b2", f"{k_v3}__nys_t05"),
            (f"{cname}__tikh_nys00_gt_nys_t05_on_V3", tres, cname, f"{k_v3}__tikh_nys_t00", f"{k_v3}__nys_t05"),
        ])

        # B. 3D vs 2D & best-placebo contrasts INSIDE each analytical-cure geometry
        for s in ("burg_lohe_a3", "tikh_resolvent", "tikh_heat_b2", "tikh_nys_t00"):
            plac_cands = [f"{k_2d}__{s}", f"{k_p2c}__{s}", f"{k_szq}__{s}", f"{k_rnd}__{s}"]
            best_plac = max(plac_cands, key=lambda a: tres["arms"][a]["bal_acc_mean"])
            specs.extend([
                (f"{cname}__{s}__V3_full_gt_2D", tres, cname, f"{k_v3}__{s}", f"{k_2d}__{s}"),
                (f"{cname}__{s}__V3_full_gt_best_placebo", tres, cname, f"{k_v3}__{s}", best_plac),
                (f"{cname}__{s}__V3_PSD_gt_best_placebo", tres, cname, f"{k_psd}__{s}", best_plac),
            ])

    for idx, (ename, tres, cname, aa, ab) in enumerate(specs):
        contrasts[ename] = {"cohort": cname, **_test(tres, aa, ab, seed=9100 + idx)}

    holm = holm_bonferroni({k: v["p_one_sided_signflip"] for k, v in contrasts.items()})
    for k, v in contrasts.items():
        v["p_holm_exp"] = holm[k]
        v["exploratory_sig"] = bool((v["diff"] > 0.0) and (v["ci95"][0] > 0.0) and (v["p_holm_exp"] < 0.05))

    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    payload_out = {
        "version": "r3d_v3_2_spectral_duality_exploratory_1.0.0",
        "status": "EXPLORATORY_FOLLOW_UP_TO_FROZEN_R3D_V3_1_1",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "n_repeats": 20,
        "n_splits": 5,
        "code_sha256": sha256_file(Path(__file__)),
        "cohorts": {
            "cohort_b_single_protein": _clean(res_b),
            "cohort_a_tier1_atc2": _clean(res_a1),
        },
        "exploratory_contrasts": contrasts,
        "exploratory_m": len(contrasts),
        "exploratory_n_sig": sum(1 for v in contrasts.values() if v["exploratory_sig"]),
    }

    out_p = HERE / "results_r3d_v3_2_spectral_duality.json"
    out_p.write_text(json.dumps(payload_out, indent=2) + "\n")

    print("\n================ EXPLORATORY CONTRAST SUMMARY (Holm m=%d) ================" % len(contrasts), flush=True)
    for k, v in contrasts.items():
        tag = "SIG " if v["exploratory_sig"] else "ns  "
        print(
            f"  [{tag}] {k:58s}: {v['mean_a']*100:5.2f}% vs {v['mean_b']*100:5.2f}% "
            f"(Δ={v['diff']*100:+6.2f} pp, CI=[{v['ci95'][0]*100:+5.2f}, {v['ci95'][1]*100:+5.2f}], "
            f"p={v['p_one_sided_signflip']:.6f}, p_holm={v['p_holm_exp']:.6f})",
            flush=True,
        )
    print(f"Saved -> {out_p} | total elapsed {payload_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

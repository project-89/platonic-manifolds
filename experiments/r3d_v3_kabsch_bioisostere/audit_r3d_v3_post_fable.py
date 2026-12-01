#!/usr/bin/env python3
"""
Post-Fable-5.2 Adversarial Audit Remediation & Verification Suite (`R3D v3.1`)
===============================================================================
Addresses EVERY P0, P1, and P2 finding from `FABLE_ADVERSARIAL_AUDIT_R3D_v3_2026-11-28.md`
without altering any frozen pre-audit raw JSON, `.npz`, or `r3d_v3_physics.py`:
  1. [P1-1, P1-2] Reproducible PSD eigenvalue audit directly on the DEPOSITED `.npz`
     files consumed by `bench_r3d_v3.py`, PLUS explicit `K_R3D_v3_full` indefiniteness
     audit, PLUS actual outer-CV train-fold `K_R3D_v3_strict_PSD` PSD audit.
  2. [P1-3] Clean de-confounded `V3-H1` pose-family ablation holding conformers,
     protonation, charges, and `0.25/0.30/0.45` channel weights 100% FIXED:
     `K_Darboux_Field_Max` vs `K_Inertial_Only_Max_v3` (`tau = -1` frames only)
     on BOTH Cohort A Tier 1 ATC-2 (`N=1,011`) and Cohort B (`N=597`).
  3. [P1-4, P1-5] `V3-H7` Nyström-floor sensitivity (`0.05` vs `0.01` vs `0.001`,
     exact count of eigenvalues `< 0.05` and `< 0`) AND Nematic Lohe convergence
     diagnostics (`train_steps`, `train_max_step`, `query_steps`, `query_max_step`,
     `n_isolated_zeroed`, `PR_train`) plus extended step budget (`1000/500` vs `350/200`)
     evaluated on BOTH `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` AND strictly PSD
     `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD` on Cohort B (`N=597`).
  4. [P1-6] Explicit Atom-Order Permutation Invariance Gate (`V3-T9`) on 20 diverse
     molecules + identification of the 1 chiral Cohort A molecule zeroed by 4-point
     key-degeneracy filtering.
  5. [P2-4, P2-7, P2-10] Exact cluster `n_eff = 1/sum(w^2)` & top-5 cluster weights,
     conformer-cap / single-conformer fractions, and all-zero pharmacophore count.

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
from rdkit import Chem
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score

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
    kernel_2d_e7c_train_only,
    knn10_predict_from_sim,
    rbf_kernel_train_only,
)
from bench_r3d_v3 import (
    make_distinct_splits_all20_checked,
    rbf_kernel_train_only_nonzero_med,
    two_level_cluster_test_v3,
)

CACHE = HERE / "cache"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inductive_nystrom_floor_param(
    Kt_tt: np.ndarray,
    K_stack: np.ndarray,
    D: int = 192,
    diffusion_t: float = 0.5,
    eig_floor: float = 0.05,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Exact parameterized replica of `bv4.inductive_nystrom_sym_loo` exposing eigenvalue
    diagnostics (fraction clamped by `eig_floor`, negative eigenvalue count in `Kt_tt`).
    """
    n_tr = Kt_tt.shape[0]
    evals, evecs = np.linalg.eigh(0.5 * (Kt_tt + Kt_tt.T))
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]

    n_neg_all = int(np.sum(evals < -1e-9))
    min_eig_all = float(evals[-1])

    # Drop top trivial eigenvector (index 0), take next D eigenvectors (matching bv4!)
    sel_evals = evals[1 : D + 1]
    sel_evecs = evecs[:, 1 : D + 1]
    n_clamped_floor = int(np.sum(sel_evals < eig_floor))
    n_neg_in_topD = int(np.sum(sel_evals < 0.0))

    denom = np.maximum(sel_evals, eig_floor)
    weights = np.maximum(sel_evals, 1e-6) ** diffusion_t
    Z = (K_stack @ sel_evecs) / denom[None, :]
    Z = Z * weights[None, :]
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = np.where(norms > 1e-12, Z / np.maximum(norms, 1e-12), 0.0)
    return Z, {
        "n_neg_all": n_neg_all,
        "min_eig_all": min_eig_all,
        "n_clamped_floor": n_clamped_floor,
        "n_neg_in_topD": n_neg_in_topD,
        "lambda_2": float(sel_evals[0]),
        "lambda_D1": float(sel_evals[-1]),
    }


def pred_z_cos(Z: np.ndarray, n_tr: int, y_tr: np.ndarray, C_cls: int) -> np.ndarray:
    Z_tr = Z[:n_tr]
    Z_te = Z[n_tr:]
    Z_tr = Z_tr / np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-12)
    Z_te = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-12)
    return knn10_predict_from_sim(Z_te @ Z_tr.T, y_tr, C_cls, k=10)


def audit_deposited_npz_psd(
    tag: str,
    npz_path: Path,
    items: List[Dict[str, Any]],
    X_v1q: np.ndarray,
    repeats: List[List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[str, Any]:
    """[P1-1, P1-2] Exact PSD audit on the DEPOSITED .npz matrices consumed by bench_r3d_v3.py."""
    z = np.load(npz_path)
    N = len(items)

    # Full-cohort 2D E7c (unit diag)
    f2 = compute_2d_features_v1(items)
    D15 = f2["RDKit15"]
    Dn = (D15 - D15.mean(0, keepdims=True)) / np.maximum(D15.std(0, keepdims=True), 1e-6)
    K_2D = 0.45 * f2["T4"] + 0.25 * f2["T6"] + 0.20 * f2["TM"] + 0.10 * np.exp(-cdist(Dn, Dn, "sqeuclidean") / 30.0)
    K_2D = 0.5 * (K_2D + K_2D.T); np.fill_diagonal(K_2D, 1.0)

    # Full-cohort RBF blocks for strict_PSD & full
    X4 = z["P3D_4pt_chiral"].astype(np.float64)
    d2_4 = cdist(X4, X4, metric="sqeuclidean")
    iu, ju = np.triu_indices(N, k=1)
    nz4 = d2_4[iu, ju][d2_4[iu, ju] > 1e-12]
    bw4 = max(float(np.median(nz4)) if len(nz4) > 0 else 1.0, 1e-6)
    K_4pt = np.exp(-d2_4 / (2.0 * bw4)); K_4pt = 0.5 * (K_4pt + K_4pt.T); np.fill_diagonal(K_4pt, 1.0)

    Xv = X_v1q.astype(np.float64)
    sdv = Xv.std(0, keepdims=True); sdv[sdv < 1e-12] = 1.0
    Xvn = (Xv - Xv.mean(0, keepdims=True)) / sdv
    d2_v = cdist(Xvn, Xvn, metric="sqeuclidean")
    bwv = max(float(np.median(d2_v[iu, ju])), 1e-6)
    K_v1q = np.exp(-d2_v / (2.0 * bwv)); K_v1q = 0.5 * (K_v1q + K_v1q.T); np.fill_diagonal(K_v1q, 1.0)

    K_dp = z["K_Darboux_Field_PSD"].astype(np.float64)
    K_dm = z["K_Darboux_Field_Max"].astype(np.float64)
    K_p3e = z["K_P3D_3D_ens"].astype(np.float64)
    K_p3f = z["K_P3D_3D_flex"].astype(np.float64)
    K_fc = 0.70 * K_p3f + 0.30 * K_4pt

    K_v3_psd = 0.35 * K_dp + 0.35 * K_p3e + 0.10 * K_fc + 0.20 * K_v1q
    K_v3_full = 0.25 * K_dp + 0.20 * K_dm + 0.25 * K_p3e + 0.10 * K_fc + 0.20 * K_v1q
    K_schur_psd = K_2D * K_v3_psd
    K_schur_full = K_2D * K_v3_full

    strict_psd_expected = {
        "K_Darboux_Shape_PSD",
        "K_Darboux_ESP_PSD",
        "K_Darboux_Color_PSD",
        "K_Darboux_Field_PSD",
        "K_P3D_3D_ens",
        "K_P3D_3D_flex",
        "K_P3D_2D_topo",
        "K_4pt_chiral_RBF",
        "K_2D_E7c_full",
        "K_R3D_v3_strict_PSD_full",
        "K_PURE_SCHUR_2D_x_R3D_v3_strict_PSD",
    }

    deposited_audit: Dict[str, Any] = {}
    for kname, Kmat in [
        ("K_Darboux_Shape_PSD", z["K_Darboux_Shape_PSD"].astype(np.float64)),
        ("K_Darboux_ESP_PSD", z["K_Darboux_ESP_PSD"].astype(np.float64)),
        ("K_Darboux_Color_PSD", z["K_Darboux_Color_PSD"].astype(np.float64)),
        ("K_Darboux_Field_PSD", K_dp),
        ("K_Darboux_Field_Max", K_dm),
        ("K_P3D_3D_ens", K_p3e),
        ("K_P3D_3D_flex", K_p3f),
        ("K_P3D_2D_topo", z["K_P3D_2D_topo"].astype(np.float64)),
        ("K_4pt_chiral_RBF", K_4pt),
        ("K_2D_E7c_full", K_2D),
        ("K_R3D_v3_strict_PSD_full", K_v3_psd),
        ("K_R3D_v3_full_indefinite", K_v3_full),
        ("K_PURE_SCHUR_2D_x_R3D_v3_strict_PSD", K_schur_psd),
        ("K_PURE_SCHUR_2D_x_R3D_v3_full_indefinite", K_schur_full),
    ]:
        ev = np.linalg.eigvalsh(0.5 * (Kmat + Kmat.T))
        deposited_audit[kname] = {
            "min_eig": float(ev[0]),
            "max_eig": float(ev[-1]),
            "n_neg_lt_m1e9": int(np.sum(ev < -1e-9)),
            "expected_strict_psd": kname in strict_psd_expected,
            "pass_prereg_m1e9": bool(ev[0] >= -1e-9),
        }

    # ALSO audit actual train-fold-fit `K_R3D_v3_strict_PSD` & `K_2D * K_R3D_v3_strict_PSD` across all 5 folds of repeat 0!
    fold_psd_min_v3 = []
    fold_psd_min_schur = []
    fold_full_min_v3 = []
    fold_full_min_schur = []
    for tr, te in repeats[0]:
        K2_tt, _ = kernel_2d_e7c_train_only(f2, tr, te)
        np.fill_diagonal(K2_tt, 1.0)
        Kv1_tt, _ = rbf_kernel_train_only(Xv[tr], Xv[te], zscore=True)
        np.fill_diagonal(Kv1_tt, 1.0)
        K4_tt, _ = rbf_kernel_train_only_nonzero_med(X4[tr], X4[te])
        Kfc_tt = 0.70 * K_p3f[np.ix_(tr, tr)] + 0.30 * K4_tt
        Kv3_p = 0.35 * K_dp[np.ix_(tr, tr)] + 0.35 * K_p3e[np.ix_(tr, tr)] + 0.10 * Kfc_tt + 0.20 * Kv1_tt
        Kv3_f = 0.25 * K_dp[np.ix_(tr, tr)] + 0.20 * K_dm[np.ix_(tr, tr)] + 0.25 * K_p3e[np.ix_(tr, tr)] + 0.10 * Kfc_tt + 0.20 * Kv1_tt
        fold_psd_min_v3.append(float(np.linalg.eigvalsh(0.5 * (Kv3_p + Kv3_p.T))[0]))
        fold_psd_min_schur.append(float(np.linalg.eigvalsh(0.5 * (K2_tt * Kv3_p + (K2_tt * Kv3_p).T))[0]))
        fold_full_min_v3.append(float(np.linalg.eigvalsh(0.5 * (Kv3_f + Kv3_f.T))[0]))
        fold_full_min_schur.append(float(np.linalg.eigvalsh(0.5 * (K2_tt * Kv3_f + (K2_tt * Kv3_f).T))[0]))

    all_expected_pass_m1e9 = all(
        v["pass_prereg_m1e9"] for v in deposited_audit.values() if v["expected_strict_psd"]
    )
    return {
        "tag": tag,
        "npz_sha256": sha256_file(npz_path),
        "all_deposited_strict_psd_pass_prereg_m1e9": bool(all_expected_pass_m1e9),
        "deposited_kernels": deposited_audit,
        "train_fold_r0_audit": {
            "K_R3D_v3_strict_PSD_min_eig_across_5folds": min(fold_psd_min_v3),
            "K_PURE_SCHUR_strict_PSD_min_eig_across_5folds": min(fold_psd_min_schur),
            "K_R3D_v3_full_min_eig_across_5folds": min(fold_full_min_v3),
            "K_PURE_SCHUR_full_min_eig_across_5folds": min(fold_full_min_schur),
            "all_train_fold_strict_psd_pass_m1e9": bool(min(fold_psd_min_v3) >= -1e-9 and min(fold_psd_min_schur) >= -1e-9),
        },
    }


def eval_deconfounded_h1_inertial_ablation(
    tag: str,
    ckpt_path: Path,
    npz_path: Path,
    y: np.ndarray,
    clusters: np.ndarray,
    C_cls: int,
    repeats: List[List[Tuple[np.ndarray, np.ndarray]]],
    cluster_members: List[np.ndarray],
    item_bal_w: np.ndarray,
    cluster_bal_w: np.ndarray,
    K_rocs_v2: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    [P1-3] Clean de-confounded pose-family ablation:
    Computes `K_Inertial_Only_Max_v3` using ONLY `tau = -1` frames from the EXACT same
    v3 aqueous Boltzmann conformers, charges, and `0.25/0.30/0.45` channel weights!
    """
    t0 = time.time()
    ck = pickle.loads(ckpt_path.read_bytes())
    inert_only_frames = [
        [fr for fr in r["darboux_frames"] if int(fr["tau"]) == -1]
        for r in ck["results"]
    ]
    print(f"  [P1-3 {tag}] Computing K_Inertial_Only_Max_v3 on {len(inert_only_frames)} mols (tau=-1 only)...", flush=True)
    inert_k = v3p.compute_darboux_field_kernels(inert_only_frames, use_mps=True, chunk_size=64, verbose=True)
    K_inert_max = inert_k["K_Darboux_Field_Max"].astype(np.float64)
    K_inert_psd = inert_k["K_Darboux_Field_PSD"].astype(np.float64)

    z = np.load(npz_path)
    K_darb_max = z["K_Darboux_Field_Max"].astype(np.float64)
    K_darb_psd = z["K_Darboux_Field_PSD"].astype(np.float64)

    arms = {
        "K_Darboux_Field_Max": K_darb_max,
        "K_Inertial_Only_Max_v3": K_inert_max,
        "K_Darboux_Field_PSD": K_darb_psd,
        "K_Inertial_Only_PSD_v3": K_inert_psd,
    }
    if K_rocs_v2 is not None:
        arms["K_ROCS_Combo_v2"] = K_rocs_v2.astype(np.float64)

    R = len(repeats)
    N = len(y)
    cbal_by_arm = {a: np.zeros((R, len(cluster_members)), dtype=np.float64) for a in arms}
    bal_by_arm = {a: [] for a in arms}

    for r, folds in enumerate(repeats):
        for aname, Kmat in arms.items():
            pred = np.zeros(N, dtype=np.int64)
            for tr, te in folds:
                pred[te] = knn10_predict_from_sim(Kmat[np.ix_(te, tr)], y[tr], C_cls, k=10)
            correct = (pred == y).astype(np.float64)
            bal_by_arm[aname].append(float(balanced_accuracy_score(y, pred)))
            for cj, mems in enumerate(cluster_members):
                wm = item_bal_w[mems]
                cbal_by_arm[aname][r, cj] = float(np.sum(wm * correct[mems]) / np.sum(wm))

    out: Dict[str, Any] = {
        "elapsed_s": round(time.time() - t0, 1),
        "arms": {
            a: {
                "bal_acc_mean": round(float(np.mean(v)), 5),
                "bal_acc_split_sd": round(float(np.std(v, ddof=1)), 5),
            }
            for a, v in bal_by_arm.items()
        },
        "contrasts": {
            "Darboux_Max_vs_Inertial_Only_Max_v3": two_level_cluster_test_v3(
                cbal_by_arm["K_Darboux_Field_Max"], cbal_by_arm["K_Inertial_Only_Max_v3"], cluster_bal_w, seed=501
            ),
            "Darboux_PSD_vs_Inertial_Only_PSD_v3": two_level_cluster_test_v3(
                cbal_by_arm["K_Darboux_Field_PSD"], cbal_by_arm["K_Inertial_Only_PSD_v3"], cluster_bal_w, seed=502
            ),
            "Darboux_Max_vs_Darboux_PSD": two_level_cluster_test_v3(
                cbal_by_arm["K_Darboux_Field_Max"], cbal_by_arm["K_Darboux_Field_PSD"], cluster_bal_w, seed=503
            ),
        },
    }
    if K_rocs_v2 is not None:
        out["contrasts"]["Inertial_Only_Max_v3_vs_ROCS_Combo_v2"] = two_level_cluster_test_v3(
            cbal_by_arm["K_Inertial_Only_Max_v3"], cbal_by_arm["K_ROCS_Combo_v2"], cluster_bal_w, seed=504
        )
    return out


_G_SPEC: Dict[str, Any] = {}


def _init_spec_worker(payload: Dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _G_SPEC.update(payload)


def _eval_spec_repeat(r: int) -> Dict[str, Any]:
    folds = _G_SPEC["repeats"][r]
    y = _G_SPEC["y"]
    C_cls = _G_SPEC["C_cls"]
    N = len(y)
    f2 = _G_SPEC["f2"]
    K_dp = _G_SPEC["K_dp"]
    K_dm = _G_SPEC["K_dm"]
    K_p3e = _G_SPEC["K_p3e"]
    K_p3f = _G_SPEC["K_p3f"]
    X4 = _G_SPEC["X4"]
    Xv1 = _G_SPEC["Xv1"]
    item_bal_w = _G_SPEC["item_bal_w"]
    cluster_members = _G_SPEC["cluster_members"]
    lohe_seed = 42 + 17 * r

    arm_preds: Dict[str, np.ndarray] = {}
    def _arm(name: str) -> np.ndarray:
        if name not in arm_preds:
            arm_preds[name] = np.zeros(N, dtype=np.int64)
        return arm_preds[name]

    nys_diags: Dict[str, List[Dict[str, Any]]] = {}
    lohe_diags: Dict[str, List[Dict[str, Any]]] = {}

    for f_i, (tr, te) in enumerate(folds):
        K2_tt, K2_et = kernel_2d_e7c_train_only(f2, tr, te)
        K2_1 = K2_tt.copy(); np.fill_diagonal(K2_1, 1.0)
        Kv1_raw, Kv1_et = rbf_kernel_train_only(Xv1[tr], Xv1[te], zscore=True)
        Kv1_1 = Kv1_raw.copy(); np.fill_diagonal(Kv1_1, 1.0)
        K4_1, K4_et = rbf_kernel_train_only_nonzero_med(X4[tr], X4[te])
        Kfc_1 = 0.70 * K_p3f[np.ix_(tr, tr)] + 0.30 * K4_1
        Kfc_et = 0.70 * K_p3f[np.ix_(te, tr)] + 0.30 * K4_et

        Kv3_psd_1 = 0.35 * K_dp[np.ix_(tr, tr)] + 0.35 * K_p3e[np.ix_(tr, tr)] + 0.10 * Kfc_1 + 0.20 * Kv1_1
        Kv3_psd_et = 0.35 * K_dp[np.ix_(te, tr)] + 0.35 * K_p3e[np.ix_(te, tr)] + 0.10 * Kfc_et + 0.20 * Kv1_et
        Kv3_full_1 = 0.25 * K_dp[np.ix_(tr, tr)] + 0.20 * K_dm[np.ix_(tr, tr)] + 0.25 * K_p3e[np.ix_(tr, tr)] + 0.10 * Kfc_1 + 0.20 * Kv1_1
        Kv3_full_et = 0.25 * K_dp[np.ix_(te, tr)] + 0.20 * K_dm[np.ix_(te, tr)] + 0.25 * K_p3e[np.ix_(te, tr)] + 0.10 * Kfc_et + 0.20 * Kv1_et

        for ktag, K_1, K_et in (
            ("schur_full", K2_1 * Kv3_full_1, K2_et * Kv3_full_et),
            ("schur_strict_PSD", K2_1 * Kv3_psd_1, K2_et * Kv3_psd_et),
        ):
            K_0 = K_1.copy(); np.fill_diagonal(K_0, 0.0)
            Kt_tt, Kt_et = build_sym_loo_blocks(K_0, K_et, knn_k=25)
            K_stack = np.vstack([Kt_tt, Kt_et])

            # Nyström floor sensitivity (0.05 vs 0.01 vs 0.001)
            for fl_s, fl_v in (("fl05", 0.05), ("fl01", 0.01), ("fl001", 0.001)):
                Z_n, nd = inductive_nystrom_floor_param(Kt_tt, K_stack, D=192, diffusion_t=0.5, eig_floor=fl_v)
                _arm(f"{ktag}_nys_{fl_s}")[te] = pred_z_cos(Z_n, len(tr), y[tr], C_cls)
                nys_diags.setdefault(f"{ktag}_{fl_s}", []).append(nd)

            # Standard Lohe (350/200 steps) + extended step budget (1000/500 steps) logging ALL convergence diagnostics!
            Z_l350, ld350 = bv4.inductive_lohe_ncm_sym_loo(
                Kt_tt, K_stack, D=192, gamma_nem=10.0, seed=lohe_seed, train_steps=350, query_steps=200
            )
            _arm(f"{ktag}_lohe_350")[te] = pred_z_cos(Z_l350, len(tr), y[tr], C_cls)
            lohe_diags.setdefault(f"{ktag}_lohe_350", []).append({k: float(v) for k, v in ld350.items()})

            if r < 5:  # Extended 1000/500 step-budget check across 5 full 5-fold repeats (25 folds!)
                Z_l1000, ld1000 = bv4.inductive_lohe_ncm_sym_loo(
                    Kt_tt, K_stack, D=192, gamma_nem=10.0, seed=lohe_seed, train_steps=1000, query_steps=500
                )
                _arm(f"{ktag}_lohe_1000")[te] = pred_z_cos(Z_l1000, len(tr), y[tr], C_cls)
                lohe_diags.setdefault(f"{ktag}_lohe_1000", []).append({k: float(v) for k, v in ld1000.items()})

    cbal_out = {}
    bal_out = {}
    for aname, pred in arm_preds.items():
        correct = (pred == y).astype(np.float64)
        bal_out[aname] = float(balanced_accuracy_score(y, pred))
        cbal = np.empty(len(cluster_members), dtype=np.float64)
        for cj, mems in enumerate(cluster_members):
            wm = item_bal_w[mems]
            cbal[cj] = float(np.sum(wm * correct[mems]) / np.sum(wm))
        cbal_out[aname] = cbal
    return {"r": r, "bal": bal_out, "cbal": cbal_out, "nys_diags": nys_diags, "lohe_diags": lohe_diags}


def audit_atom_permutation_gate_v3_t9(items_a: List[Dict[str, Any]], items_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    """[P1-6] Explicit Atom-Order Permutation Invariance Gate (`V3-T9`) on 20 diverse drugs."""
    rng = np.random.default_rng(20261128)
    sample_items = items_a[:10] + items_b[:10]
    max_p3d_ens_diff = 0.0
    max_p3d_flex_diff = 0.0
    max_4pt_diff = 0.0
    max_darb_psd_diff = 0.0
    max_darb_max_diff = 0.0
    n_frame_count_diff = 0
    per_mol_rows = []

    for idx, it in enumerate(sample_items):
        ens = v3p.embed_boltzmann_ensemble_v3(it["smiles"], seed=42)
        mh = ens["mol_h"]
        n_at = mh.GetNumAtoms()
        perm = [int(x) for x in rng.permutation(n_at)]
        mh_perm = Chem.RenumberAtoms(mh, perm)
        coords_perm = [c[perm] for c in ens["coords_list"]]
        Z_perm = ens["Z"][perm]
        q_perm = ens["charges"][perm]

        res0 = v3p.compute_single_molecule_v3(mh, ens["coords_list"], ens["weights"], ens["Z"], ens["charges"], ens["is_achiral_or_racemate"])
        res1 = v3p.compute_single_molecule_v3(mh_perm, coords_perm, ens["weights"], Z_perm, q_perm, ens["is_achiral_or_racemate"])

        d_ens = float(np.max(np.abs(res0["P3D_3D_ens_matched"] - res1["P3D_3D_ens_matched"])))
        d_flx = float(np.max(np.abs(res0["P3D_3D_flex"] - res1["P3D_3D_flex"])))
        d_4pt = float(np.max(np.abs(res0["P3D_4pt_chiral"] - res1["P3D_4pt_chiral"])))

        # Compare exact Darboux kernel self-cross overlap K(orig, perm) vs 1.0!
        dk = v3p.compute_darboux_field_kernels([res0["darboux_frames"], res1["darboux_frames"]], use_mps=False)
        d_psd = abs(1.0 - float(dk["K_Darboux_Field_PSD"][0, 1]))
        d_max = abs(1.0 - float(dk["K_Darboux_Field_Max"][0, 1]))
        fc_diff = abs(len(res0["darboux_frames"]) - len(res1["darboux_frames"]))
        if fc_diff > 0:
            n_frame_count_diff += 1

        max_p3d_ens_diff = max(max_p3d_ens_diff, d_ens)
        max_p3d_flex_diff = max(max_p3d_flex_diff, d_flx)
        max_4pt_diff = max(max_4pt_diff, d_4pt)
        max_darb_psd_diff = max(max_darb_psd_diff, d_psd)
        max_darb_max_diff = max(max_darb_max_diff, d_max)
        per_mol_rows.append({
            "idx": idx,
            "name": it.get("subject", ""),
            "n_atoms": n_at,
            "n_frames_orig": len(res0["darboux_frames"]),
            "n_frames_perm": len(res1["darboux_frames"]),
            "d_ens": d_ens,
            "d_4pt": d_4pt,
            "d_darb_psd": d_psd,
            "d_darb_max": d_max,
        })

    return {
        "n_tested": len(sample_items),
        "max_p3d_ens_diff": max_p3d_ens_diff,
        "max_p3d_flex_diff": max_p3d_flex_diff,
        "max_4pt_chiral_diff": max_4pt_diff,
        "max_darboux_psd_self_err": max_darb_psd_diff,
        "max_darboux_max_self_err": max_darb_max_diff,
        "n_molecules_with_frame_count_diff": n_frame_count_diff,
        "exact_perm_invariant_1e11": bool(
            max(max_p3d_ens_diff, max_p3d_flex_diff, max_4pt_diff, max_darb_psd_diff, max_darb_max_diff) < 1e-11
        ),
        "worst_molecule": max(per_mol_rows, key=lambda r: max(r["d_darb_psd"], r["d_darb_max"], r["d_ens"])),
    }


def main() -> None:
    t_all = time.time()
    print("=== R3D v3.1 Post-Fable-5.2 Adversarial Remediation Audit ===", flush=True)

    # Load cohorts
    cohort_a_json = json.loads((V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())
    items_a = cohort_a_json["items"]
    tiers_a = json.loads((V2_DIR / "cache" / "r3d_v2_cohorts.json").read_text())
    v1_a_npz = np.load(V1_DIR / "cache" / "r3d_v1_1_spectra.npz")
    v2_a_npz = np.load(V2_DIR / "cache" / "r3d_v2_features_and_kernels.npz")
    v3_a_npz = np.load(CACHE / "r3d_v3_cohort_a.npz")

    cohort_b_json = json.loads((CACHE / "r3d_v3_single_protein_cohort.json").read_text())
    items_b = cohort_b_json["items"]
    v3_b_npz = np.load(CACHE / "r3d_v3_cohort_b.npz")
    tgt_ids_b = sorted(set(it["target_chembl_id"] for it in items_b))
    tgt_to_y_b = {t: i for i, t in enumerate(tgt_ids_b)}
    y_b = np.array([tgt_to_y_b[it["target_chembl_id"]] for it in items_b], dtype=np.int64)
    cl_b = np.array([int(it["cluster_id"]) for it in items_b], dtype=np.int64)

    # Build exact same 20x5 splits & weights for Cohort A Tier 1 and Cohort B
    f2_a = compute_2d_features_v1(items_a)
    y_a = np.array(tiers_a["tier1_atc2"]["y"], dtype=np.int64)
    cl_a = np.array(tiers_a["tier1_atc2"]["clusters"], dtype=np.int64)
    C_a = len(tiers_a["tier1_atc2"]["classes"])
    rep_a, _ = make_distinct_splits_all20_checked(y_a, cl_a, f2_a["T4"], n_repeats=20, n_splits=5)

    f2_b = compute_2d_features_v1(items_b)
    C_b = len(tgt_ids_b)
    rep_b, _ = make_distinct_splits_all20_checked(y_b, cl_b, f2_b["T4"], n_repeats=20, n_splits=5)

    def _cl_weights(y: np.ndarray, cl: np.ndarray, C: int):
        cnt = np.bincount(y, minlength=C).astype(np.float64)
        ibw = 1.0 / (C * np.maximum(cnt[y], 1.0))
        u = np.unique(cl)
        mems = [np.where(cl == c)[0] for c in u]
        cw = np.array([float(ibw[m].sum()) for m in mems], dtype=np.float64)
        cw /= cw.sum()
        n_eff = float(1.0 / np.sum(cw ** 2))
        top5 = sorted(cw.tolist(), reverse=True)[:5]
        return ibw, mems, cw, {"n_clusters": len(u), "n_eff": round(n_eff, 2), "max_cluster_weight": round(top5[0], 5), "top5_sum_weight": round(sum(top5), 5)}

    ibw_a, mems_a, cw_a, cl_diag_a = _cl_weights(y_a, cl_a, C_a)
    ibw_b, mems_b, cw_b, cl_diag_b = _cl_weights(y_b, cl_b, C_b)
    print(f"  [P2-4] Cohort B cluster n_eff={cl_diag_b['n_eff']} / {cl_diag_b['n_clusters']} (max_w={cl_diag_b['max_cluster_weight']:.4f}, top5={cl_diag_b['top5_sum_weight']:.4f})", flush=True)
    print(f"  [P2-4] Cohort A Tier 1 cluster n_eff={cl_diag_a['n_eff']} / {cl_diag_a['n_clusters']} (max_w={cl_diag_a['max_cluster_weight']:.4f}, top5={cl_diag_a['top5_sum_weight']:.4f})", flush=True)

    # 1. [P1-1, P1-2] Deposited .npz PSD audit + train-fold PSD audit
    print("\n--- [1/5] Deposited .npz & Train-Fold PSD Audit (P1-1, P1-2) ---", flush=True)
    psd_dep_a = audit_deposited_npz_psd("cohort_a", CACHE / "r3d_v3_cohort_a.npz", items_a, v1_a_npz["R3D_v1_plusQ"], rep_a)
    psd_dep_b = audit_deposited_npz_psd("cohort_b", CACHE / "r3d_v3_cohort_b.npz", items_b, v3_b_npz["R3D_v1_plusQ"], rep_b)
    print(f"  Cohort A deposited all_strict_psd_pass(-1e-9): {psd_dep_a['all_deposited_strict_psd_pass_prereg_m1e9']} | train-fold min={psd_dep_a['train_fold_r0_audit']['K_R3D_v3_strict_PSD_min_eig_across_5folds']:+.3e}", flush=True)
    print(f"  Cohort B deposited all_strict_psd_pass(-1e-9): {psd_dep_b['all_deposited_strict_psd_pass_prereg_m1e9']} | train-fold min={psd_dep_b['train_fold_r0_audit']['K_R3D_v3_strict_PSD_min_eig_across_5folds']:+.3e}", flush=True)

    # 2. [P1-6, P2-7, P2-10] Ensemble diagnostics, all-zero pharmacophores, chiral degeneracy, and Atom-Order Permutation Gate (V3-T9)
    print("\n--- [2/5] Atom-Order Permutation Gate (V3-T9) & Cohort Diagnostics (P1-6, P2-7, P2-10) ---", flush=True)
    perm_t9 = audit_atom_permutation_gate_v3_t9(items_a, items_b)
    print(
        f"  [V3-T9] 20-drug atom permutation: max_ens={perm_t9['max_p3d_ens_diff']:.2e}, "
        f"max_4pt={perm_t9['max_4pt_chiral_diff']:.2e}, max_darb_psd={perm_t9['max_darboux_psd_self_err']:.2e}, "
        f"max_darb_max={perm_t9['max_darboux_max_self_err']:.2e}, exact_pass={perm_t9['exact_perm_invariant_1e11']}",
        flush=True,
    )

    def _ens_diag(z_npz, items):
        nc = z_npz["n_confs_kept"]
        p3 = z_npz["P3D_3D_ens_matched"]
        p4 = z_npz["P3D_4pt_chiral"]
        ach = z_npz["is_achiral_or_racemate"].astype(bool)
        chiral_zero_idx = [int(i) for i in range(len(items)) if (not ach[i]) and np.linalg.norm(p4[i]) <= 1e-12]
        zero_p3_idx = [int(i) for i in range(len(items)) if np.linalg.norm(p3[i]) <= 1e-12]
        return {
            "N": len(items),
            "frac_at_cap_8": round(float(np.mean(nc == 8)), 4),
            "frac_single_conf_1": round(float(np.mean(nc == 1)), 4),
            "n_single_conf_1": int(np.sum(nc == 1)),
            "n_all_zero_p3d": len(zero_p3_idx),
            "n_achiral_flag": int(np.sum(ach)),
            "n_zero_4pt_spectrum": int(np.sum(np.linalg.norm(p4, axis=1) <= 1e-12)),
            "chiral_flagged_but_zero_4pt_count": len(chiral_zero_idx),
            "chiral_flagged_but_zero_4pt_names": [items[i].get("subject", "") for i in chiral_zero_idx[:5]],
        }

    ens_diag_a = _ens_diag(v3_a_npz, items_a)
    ens_diag_b = _ens_diag(v3_b_npz, items_b)
    print(f"  Cohort A ens_diag: {ens_diag_a}", flush=True)
    print(f"  Cohort B ens_diag: {ens_diag_b}", flush=True)

    # 3. [P1-3] Clean De-Confounded V3-H1 Ablation (`Darboux_Max` vs `Inertial_Only_Max_v3`, matched v3 conformers/weights!)
    print("\n--- [3/5] Clean De-Confounded Pose-Family Ablation (P1-3) ---", flush=True)
    h1_abl_b = eval_deconfounded_h1_inertial_ablation(
        "cohort_b", CACHE / "r3d_v3_cohort_b_raw_checkpoint.pkl", CACHE / "r3d_v3_cohort_b.npz",
        y_b, cl_b, C_b, rep_b, mems_b, ibw_b, cw_b, K_rocs_v2=None,
    )
    h1_abl_a = eval_deconfounded_h1_inertial_ablation(
        "cohort_a_atc2", CACHE / "r3d_v3_cohort_a_raw_checkpoint.pkl", CACHE / "r3d_v3_cohort_a.npz",
        y_a, cl_a, C_a, rep_a, mems_a, ibw_a, cw_a, K_rocs_v2=v2_a_npz["K_ROCS_Combo"],
    )
    print(f"  [P1-3 Cohort A ATC-2] Darboux_Max vs Inertial_Only_Max_v3: {h1_abl_a['contrasts']['Darboux_Max_vs_Inertial_Only_Max_v3']}", flush=True)
    print(f"  [P1-3 Cohort A ATC-2] Inertial_Only_Max_v3 vs ROCS_v2:     {h1_abl_a['contrasts']['Inertial_Only_Max_v3_vs_ROCS_Combo_v2']}", flush=True)
    print(f"  [P1-3 Cohort B]       Darboux_Max vs Inertial_Only_Max_v3: {h1_abl_b['contrasts']['Darboux_Max_vs_Inertial_Only_Max_v3']}", flush=True)

    # 4. [P1-4, P1-5] Nyström Floor Sensitivity & Lohe Convergence + Strictly-PSD V3-H7 Audit on Cohort B
    print("\n--- [4/5] V3-H7 Nyström Floor & Lohe Convergence / Step-Budget Audit (P1-4, P1-5) ---", flush=True)
    t_s0 = time.time()
    spec_payload = {
        "repeats": rep_b,
        "y": y_b,
        "C_cls": C_b,
        "f2": f2_b,
        "K_dp": v3_b_npz["K_Darboux_Field_PSD"].astype(np.float64),
        "K_dm": v3_b_npz["K_Darboux_Field_Max"].astype(np.float64),
        "K_p3e": v3_b_npz["K_P3D_3D_ens"].astype(np.float64),
        "K_p3f": v3_b_npz["K_P3D_3D_flex"].astype(np.float64),
        "X4": v3_b_npz["P3D_4pt_chiral"].astype(np.float64),
        "Xv1": v3_b_npz["R3D_v1_plusQ"].astype(np.float64),
        "item_bal_w": ibw_b,
        "cluster_members": mems_b,
    }
    n_workers = min(10, os.cpu_count() or 8)
    sres: List[Dict[str, Any]] = [None] * 20  # type: ignore
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_spec_worker, initargs=(spec_payload,)) as ex:
        futs = {ex.submit(_eval_spec_repeat, r): r for r in range(20)}
        for fut in as_completed(futs):
            res = fut.result()
            sres[res["r"]] = res

    spec_arms_20 = [
        "schur_full_nys_fl05", "schur_full_nys_fl01", "schur_full_nys_fl001", "schur_full_lohe_350",
        "schur_strict_PSD_nys_fl05", "schur_strict_PSD_nys_fl01", "schur_strict_PSD_nys_fl001", "schur_strict_PSD_lohe_350",
    ]
    spec_summary: Dict[str, Any] = {}
    cbal_spec = {}
    for a in spec_arms_20:
        vals = [sres[r]["bal"][a] for r in range(20)]
        cbal_spec[a] = np.stack([sres[r]["cbal"][a] for r in range(20)], axis=0)
        spec_summary[a] = {
            "n_repeats": 20,
            "bal_acc_mean": round(float(np.mean(vals)), 5),
            "bal_acc_split_sd": round(float(np.std(vals, ddof=1)), 5),
        }
    for a in ("schur_full_lohe_1000", "schur_strict_PSD_lohe_1000"):
        vals5 = [sres[r]["bal"][a] for r in range(5)]
        base5 = [sres[r]["bal"][a.replace("_1000", "_350")] for r in range(5)]
        spec_summary[a] = {
            "n_repeats": 5,
            "bal_acc_mean_r0_4": round(float(np.mean(vals5)), 5),
            "matched_lohe_350_mean_r0_4": round(float(np.mean(base5)), 5),
            "delta_1000_minus_350_r0_4": round(float(np.mean(vals5) - np.mean(base5)), 5),
        }

    # Aggregate Nyström eigenvalue & Lohe convergence diagnostics
    nys_agg: Dict[str, Any] = {}
    for k in sres[0]["nys_diags"].keys():
        all_rows = [d for r in range(20) for d in sres[r]["nys_diags"][k]]
        nys_agg[k] = {
            "mean_n_neg_all": round(float(np.mean([d["n_neg_all"] for d in all_rows])), 2),
            "min_eig_all_worst": round(float(min(d["min_eig_all"] for d in all_rows)), 5),
            "mean_n_clamped_floor_of_192": round(float(np.mean([d["n_clamped_floor"] for d in all_rows])), 2),
            "mean_n_neg_in_top192": round(float(np.mean([d["n_neg_in_topD"] for d in all_rows])), 2),
            "mean_lambda_2": round(float(np.mean([d["lambda_2"] for d in all_rows])), 4),
            "mean_lambda_193": round(float(np.mean([d["lambda_D1"] for d in all_rows])), 4),
        }

    lohe_agg: Dict[str, Any] = {}
    for k in ("schur_full_lohe_350", "schur_strict_PSD_lohe_350", "schur_full_lohe_1000", "schur_strict_PSD_lohe_1000"):
        n_rep_k = 5 if k.endswith("_1000") else 20
        all_rows = [d for r in range(n_rep_k) for d in sres[r]["lohe_diags"][k]]
        keys0 = list(all_rows[0].keys())
        lohe_agg[k] = {
            dk: {
                "mean": round(float(np.mean([row[dk] for row in all_rows])), 5),
                "max": round(float(np.max([row[dk] for row in all_rows])), 5),
            }
            for dk in keys0
        }

    v3_h7_audits = {
        "strict_PSD_nys_fl05_vs_lohe_350": two_level_cluster_test_v3(
            cbal_spec["schur_strict_PSD_nys_fl05"], cbal_spec["schur_strict_PSD_lohe_350"], cw_b, seed=601
        ),
        "strict_PSD_nys_fl01_vs_lohe_350": two_level_cluster_test_v3(
            cbal_spec["schur_strict_PSD_nys_fl01"], cbal_spec["schur_strict_PSD_lohe_350"], cw_b, seed=602
        ),
        "full_nys_fl01_vs_lohe_350": two_level_cluster_test_v3(
            cbal_spec["schur_full_nys_fl01"], cbal_spec["schur_full_lohe_350"], cw_b, seed=603
        ),
        "full_nys_fl001_vs_lohe_350": two_level_cluster_test_v3(
            cbal_spec["schur_full_nys_fl001"], cbal_spec["schur_full_lohe_350"], cw_b, seed=604
        ),
    }
    print(f"  [P1-4/5] Spectral audit finished in {time.time() - t_s0:.1f}s", flush=True)
    for k, v in spec_summary.items():
        print(f"    {k:30s}: {v}", flush=True)
    print(f"  [P1-4] Nyström eigenvalue clamping: {nys_agg['schur_full_fl05']} | strict_PSD: {nys_agg['schur_strict_PSD_fl05']}", flush=True)
    print(f"  [P1-5] Lohe 350 vs 1000 convergence: 350={lohe_agg['schur_full_lohe_350']} | 1000={lohe_agg['schur_full_lohe_1000']}", flush=True)

    # Cohort B exact v1.1 reuse count (P2-5)
    a_ik = {it["inchikey"] for it in items_a if "inchikey" in it}
    n_b_reused = sum(1 for it in items_b if it.get("ik27") in a_ik)

    payload_out = {
        "version": "r3d_v3_post_fable_audit_3.1.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "code_hashes": {
            "audit_r3d_v3_post_fable_sha256": sha256_file(Path(__file__)),
            "r3d_v3_physics_sha256": sha256_file(HERE / "r3d_v3_physics.py"),
            "cohort_a_npz_sha256": sha256_file(CACHE / "r3d_v3_cohort_a.npz"),
            "cohort_b_npz_sha256": sha256_file(CACHE / "r3d_v3_cohort_b.npz"),
        },
        "p1_1_2_deposited_psd_audit": {
            "cohort_a": psd_dep_a,
            "cohort_b": psd_dep_b,
        },
        "p1_3_deconfounded_h1_ablation": {
            "cohort_a_tier1_atc2": h1_abl_a,
            "cohort_b_single_protein": h1_abl_b,
        },
        "p1_4_5_spectral_floor_and_lohe_convergence": {
            "arms": spec_summary,
            "nystrom_eigenvalue_diagnostics": nys_agg,
            "lohe_convergence_diagnostics": lohe_agg,
            "contrasts_cohort_b": v3_h7_audits,
        },
        "p1_6_atom_permutation_gate_v3_t9": perm_t9,
        "p2_diagnostics": {
            "cluster_n_eff_cohort_a_tier1": cl_diag_a,
            "cluster_n_eff_cohort_b": cl_diag_b,
            "ensemble_diagnostics_cohort_a": ens_diag_a,
            "ensemble_diagnostics_cohort_b": ens_diag_b,
            "cohort_b_v1_1_reused_from_cohort_a_exact_ik27": n_b_reused,
            "cohort_b_v1_1_computed_fresh": len(items_b) - n_b_reused,
        },
    }

    out_p = HERE / "results_r3d_v3_post_fable_audit.json"
    out_p.write_text(json.dumps(payload_out, indent=2) + "\n")
    print(f"\n[DONE] Saved post-Fable-5.2 audit -> {out_p} ({payload_out['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Post-Audit Spectral Diagonal Harmonization, Lohe Participation Ratio & Multi-Seed RAND Audit
=============================================================================================
Addresses Opus P1-11 (inconsistent kernel diagonals in spectral arms), P1-9 (discarded Lohe
participation ratio + gamma_nem sweep), and P1-14 (multi-seed X_RAND floor variance) on Tier 1
ATC-2 (N=1,011, 20 distinct 5-fold splits) WITHOUT modifying archived `results_r3d_v2_benchmark.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

HERE = Path(__file__).resolve().parent
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R3D_V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import build_e6_v4_manifolds as bv4
from bench_r3d_v1 import build_sym_loo_blocks, compute_2d_features_v1, kernel_2d_e7c_train_only, knn10_predict_from_sim, rbf_kernel_train_only

_G: Dict[str, Any] = {}


def _init(payload: Dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _G.update(payload)


def _eval_repeat(r: int) -> Dict[str, Any]:
    folds = _G["repeats"][r]
    y = _G["y"]
    C = _G["C"]
    N = len(y)
    feat2d = _G["feat2d"]
    K_rocs = _G["K_ROCS_Combo"]
    K_p3d = _G["K_P3D_3D"]
    X_tu = _G["X_TDA_USRCAT"]
    X_v1 = _G["R3D_v1_plusQ"]

    # Track predictions for BOTH harmonized diag=0.0 (LOO) AND harmonized diag=1.0!
    arms = [
        "2D_E7c_lohe_D64_diag0", "2D_E7c_lohe_D192_diag0", "2D_E7c_nys_D64_diag0", "2D_E7c_nys_D192_diag0",
        "R3D_v2_lohe_D64_diag0", "R3D_v2_lohe_D192_diag0", "R3D_v2_nys_D64_diag0", "R3D_v2_nys_D192_diag0",
        "FUSE_FIXED_W25_W50_lohe_D64_diag0", "FUSE_FIXED_W25_W50_lohe_D192_diag0", "FUSE_FIXED_W25_W50_nys_D192_diag0",
        "FUSE_PURE_SCHUR_nys_D192_diag0",
        "2D_E7c_lohe_D64_diag1", "2D_E7c_nys_D192_diag1",
        "R3D_v2_lohe_D64_diag1", "R3D_v2_nys_D192_diag1",
        "FUSE_FIXED_W25_W50_lohe_D64_diag1", "FUSE_FIXED_W25_W50_nys_D192_diag1",
        "R3D_v2_lohe_D192_gam1_diag0", "R3D_v2_lohe_D192_gam3_diag0",
        "RAND_multiseed_rawknn",
    ]
    preds = {a: np.zeros(N, dtype=np.int64) for a in arms}
    pr_logs: Dict[str, List[float]] = {k: [] for k in ("R3D_D64_gam10", "R3D_D192_gam10", "R3D_D192_gam3", "R3D_D192_gam1", "2D_D64_gam10", "2D_D192_gam10")}

    # Per-repeat independent random draw (P1-14!)
    X_rand_r = np.random.default_rng(9000 + r).standard_normal((N, 64))

    for f_i, (tr, te) in enumerate(folds):
        K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d, tr, te)
        Ktu_tt, Ktu_et = rbf_kernel_train_only(X_tu[tr], X_tu[te], zscore=True)
        Kv1_tt, Kv1_et = rbf_kernel_train_only(X_v1[tr], X_v1[te], zscore=True)
        Krand_tt, Krand_et = rbf_kernel_train_only(X_rand_r[tr], X_rand_r[te], zscore=True)
        preds["RAND_multiseed_rawknn"][te] = knn10_predict_from_sim(Krand_et, y[tr], C, k=10)

        Kro_tt, Kro_et = K_rocs[np.ix_(tr, tr)], K_rocs[np.ix_(te, tr)]
        Kp3_tt, Kp3_et = K_p3d[np.ix_(tr, tr)], K_p3d[np.ix_(te, tr)]

        # Build strictly harmonized UNIT-diag and ZERO-diag train matrices
        K2_1 = K2_tt.copy(); np.fill_diagonal(K2_1, 1.0)
        Ktu_1 = Ktu_tt.copy(); np.fill_diagonal(Ktu_1, 1.0)
        Kv1_1 = Kv1_tt.copy(); np.fill_diagonal(Kv1_1, 1.0)
        Kv2_1 = 0.30 * Kro_tt + 0.30 * Kp3_tt + 0.15 * Ktu_1 + 0.25 * Kv1_1
        Kv2_et = 0.30 * Kro_et + 0.30 * Kp3_et + 0.15 * Ktu_et + 0.25 * Kv1_et

        K2_0 = K2_1.copy(); np.fill_diagonal(K2_0, 0.0)
        Kv2_0 = Kv2_1.copy(); np.fill_diagonal(Kv2_0, 0.0)

        Kf_1 = 0.25 * K2_1 + 0.25 * Kv2_1 + 0.50 * (K2_1 * Kv2_1)
        Kf_0 = Kf_1.copy(); np.fill_diagonal(Kf_0, 0.0)
        Kf_et = 0.25 * K2_et + 0.25 * Kv2_et + 0.50 * (K2_et * Kv2_et)

        Kps_1 = K2_1 * Kv2_1
        Kps_0 = Kps_1.copy(); np.fill_diagonal(Kps_0, 0.0)
        Kps_et = K2_et * Kv2_et

        def _pred_z(Z: np.ndarray) -> np.ndarray:
            Z_tr = Z[: len(tr)]
            Z_te = Z[len(tr) :]
            Z_tr = Z_tr / np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-12)
            Z_te = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-12)
            return knn10_predict_from_sim(Z_te @ Z_tr.T, y[tr], C, k=10)

        # Harmonized diag=0.0 (LOO)
        for tag, K_tt, K_et in (("2D_E7c", K2_0, K2_et), ("R3D_v2", Kv2_0, Kv2_et), ("FUSE_FIXED_W25_W50", Kf_0, Kf_et)):
            Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
            K_cat = np.vstack([Kt_tt, Kt_et])
            Z64, pr64 = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_cat, D=64, gamma_nem=10.0, seed=42)
            Z192, pr192 = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_cat, D=192, gamma_nem=10.0, seed=42)
            preds[f"{tag}_lohe_D64_diag0"][te] = _pred_z(Z64)
            preds[f"{tag}_lohe_D192_diag0"][te] = _pred_z(Z192)
            if tag == "R3D_v2":
                pr_logs["R3D_D64_gam10"].append(float(pr64["PR_train"]))
                pr_logs["R3D_D192_gam10"].append(float(pr192["PR_train"]))
                # gamma_nem sweep on R3D_v2 D=192 (P1-9!)
                Zg3, prg3 = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_cat, D=192, gamma_nem=3.0, seed=42)
                Zg1, prg1 = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_cat, D=192, gamma_nem=1.0, seed=42)
                preds["R3D_v2_lohe_D192_gam3_diag0"][te] = _pred_z(Zg3)
                preds["R3D_v2_lohe_D192_gam1_diag0"][te] = _pred_z(Zg1)
                pr_logs["R3D_D192_gam3"].append(float(prg3["PR_train"]))
                pr_logs["R3D_D192_gam1"].append(float(prg1["PR_train"]))
            elif tag == "2D_E7c":
                pr_logs["2D_D64_gam10"].append(float(pr64["PR_train"]))
                pr_logs["2D_D192_gam10"].append(float(pr192["PR_train"]))
            Zn192 = bv4.inductive_nystrom_sym_loo(Kt_tt, K_cat, D=192, diffusion_t=0.5)
            preds[f"{tag}_nys_D192_diag0"][te] = _pred_z(Zn192)
            if tag in ("2D_E7c", "R3D_v2"):
                Zn64 = bv4.inductive_nystrom_sym_loo(Kt_tt, K_cat, D=64, diffusion_t=0.5)
                preds[f"{tag}_nys_D64_diag0"][te] = _pred_z(Zn64)

        # Pure Schur Nystrom D=192 (diag=0)
        Kt_ps, Ke_ps = build_sym_loo_blocks(Kps_0, Kps_et, knn_k=25)
        preds["FUSE_PURE_SCHUR_nys_D192_diag0"][te] = _pred_z(bv4.inductive_nystrom_sym_loo(Kt_ps, np.vstack([Kt_ps, Ke_ps]), D=192, diffusion_t=0.5))

        # Harmonized diag=1.0 (self-loop included identically on ALL arms)
        for tag, K_tt, K_et in (("2D_E7c", K2_1, K2_et), ("R3D_v2", Kv2_1, Kv2_et), ("FUSE_FIXED_W25_W50", Kf_1, Kf_et)):
            Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
            K_cat = np.vstack([Kt_tt, Kt_et])
            Z64, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_cat, D=64, gamma_nem=10.0, seed=42)
            Zn192 = bv4.inductive_nystrom_sym_loo(Kt_tt, K_cat, D=192, diffusion_t=0.5)
            preds[f"{tag}_lohe_D64_diag1"][te] = _pred_z(Z64)
            preds[f"{tag}_nys_D192_diag1"][te] = _pred_z(Zn192)

    bals = {a: float(balanced_accuracy_score(y, preds[a])) for a in arms}
    pr_mean = {k: float(np.mean(v)) for k, v in pr_logs.items()}
    return {"bals": bals, "pr": pr_mean}


def main() -> None:
    t0 = time.time()
    cohort = json.loads((R3D_V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())
    items = cohort["items"]
    classes = cohort["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_id[it["object"]] for it in items], dtype=np.int64)
    clusters = np.array([it["cluster_id"] for it in items], dtype=np.int64)
    N = len(items)

    feat2d = compute_2d_features_v1(items)
    v2_data = np.load(HERE / "cache" / "r3d_v2_features_and_kernels.npz")
    spec_v1 = np.load(R3D_V1_DIR / "cache" / "r3d_v1_1_spectra.npz")

    # Exact same 20 splits as bench_r3d_v2.py (asserting ECFP4 < 0.40 on ALL 20 repeats — P2-7!)
    T4 = feat2d["T4"]
    repeats = []
    max_ecfp4_all20 = 0.0
    for r in range(20):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + r)
        folds = []
        for tr, te in sgkf.split(np.arange(N), y, clusters):
            tr, te = np.sort(tr), np.sort(te)
            assert len(set(clusters[tr]) & set(clusters[te])) == 0
            mt = float(T4[np.ix_(te, tr)].max())
            max_ecfp4_all20 = max(max_ecfp4_all20, mt)
            assert mt < 0.40
            folds.append((tr, te))
        repeats.append(folds)

    payload = {
        "repeats": repeats,
        "y": y,
        "C": len(classes),
        "feat2d": feat2d,
        "K_ROCS_Combo": v2_data["K_ROCS_Combo"].astype(np.float64),
        "K_P3D_3D": v2_data["K_P3D_3D"].astype(np.float64),
        "X_TDA_USRCAT": np.hstack([v2_data["TDA_3D"], v2_data["USRCAT_ES_3D"]]).astype(np.float64),
        "R3D_v1_plusQ": spec_v1["R3D_v1_plusQ"].astype(np.float64),
    }

    n_workers = min(8, os.cpu_count() or 4)
    res_list = [None] * 20
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init, initargs=(payload,)) as ex:
        futs = {ex.submit(_eval_repeat, r): r for r in range(20)}
        for fut in as_completed(futs):
            res_list[futs[fut]] = fut.result()

    arms = list(res_list[0]["bals"].keys())
    summary = {
        "version": "r3d_v2_spectral_harmonized_audit_2.1.0",
        "elapsed_s": round(time.time() - t0, 1),
        "n_repeats": 20,
        "max_oof_ecfp4_verified_all_20_repeats": round(max_ecfp4_all20, 6),
        "harmonized_spectral_arms": {
            a: {
                "bal_acc_mean": round(float(np.mean([r["bals"][a] for r in res_list])), 4),
                "bal_acc_split_sd": round(float(np.std([r["bals"][a] for r in res_list], ddof=1)), 4),
            }
            for a in arms
        },
        "lohe_participation_ratio_mean": {
            k: round(float(np.mean([r["pr"][k] for r in res_list])), 3)
            for k in res_list[0]["pr"].keys()
        },
    }
    out_p = HERE / "results_r3d_v2_spectral_harmonized_audit.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

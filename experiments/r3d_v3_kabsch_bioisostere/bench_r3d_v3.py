#!/usr/bin/env python3
"""
R3D v3 Pre-Registered 20x5 Repeated Grouped CV Multi-Cohort Benchmark
=====================================================================
Evaluates ALL 7 confirmatory hypotheses (`V3-H1` .. `V3-H7`, unified `m = 7`
Holm-Bonferroni family, `alpha = 0.05`, exact frequentist 1-sided donor-cluster
sign-flip permutation `p` with separate RNG stream from two-level cluster-paired
bootstrap 95% CIs) across BOTH strict novel-scaffold cohorts (`max OOF ECFP4 < 0.40`
asserted on ALL `20/20` repeats!):
  - Cohort A Tier 1: WHO ATC-2 (`N = 1,011`, `27` classes, `469` clusters)
  - Cohort A Tier 2: WHO ATC-3 (`N = 709`, `29` classes)
  - Cohort A Tier 3: FDA Single-Protein Targets (`N = 352`, `20` targets)
  - Cohort B: Expanded ChEMBL `SINGLE PROTEIN` Bioisosteres (`N = 597`, `28` targets, `287` clusters)

Key methodological upgrades locked per `PREREGISTRATION_R3D_v3.md`:
  1. Strictly train-fold median-rescaled `P3D_2D_topo_cal` (zero test leakage!).
  2. Fresh multi-seed `X_RAND` drawn independently on every repeat `r = 0..19`.
  3. Pre-registered parameter-free pure Schur fusion `K_2D * K_3D` vs identical
     pure-Schur placebos (`P3D_2D_topo_cal`, `P3D_2D_topo`, `SIZE_CHARGE`, `GEOM_v2b`, `RAND`).
  4. Strictly harmonized `diag = 0.0` spectral embeddings (`Diffusion Nyström D=192, t=0.5`
     vs `Nematic Lohe D=192, gamma=10.0`, logging `PR_train`).
  5. Evaluates BOTH 100% Lean-4-certified strictly PSD `R3D_v3_strict_PSD` AND `R3D_v3_full`.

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
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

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
import r3d_v2_physics as v2p
import r3d_v3_physics as v3p
from bench_r3d_v1 import (
    build_sym_loo_blocks,
    compute_2d_features_v1,
    holm_bonferroni,
    kernel_2d_e7c_train_only,
    knn10_predict_from_sim,
    rbf_kernel_train_only,
)

CACHE = HERE / "cache"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rbf_kernel_train_only_nonzero_med(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train-only RBF kernel using median over non-zero pairwise distances (for sparse chiral 4pt)."""
    d_tt = cdist(X_tr, X_tr, metric="sqeuclidean")
    iu, ju = np.triu_indices(len(X_tr), k=1)
    vals = d_tt[iu, ju]
    nz = vals[vals > 1e-12]
    bw = max(float(np.median(nz)) if len(nz) > 0 else 1.0, 1e-6)
    K_tt = np.exp(-d_tt / (2.0 * bw))
    np.fill_diagonal(K_tt, 1.0)
    d_et = cdist(X_te, X_tr, metric="sqeuclidean")
    K_et = np.exp(-d_et / (2.0 * bw))
    return K_tt, K_et


def ruzicka_cross_blocks(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Mercer Ruzicka similarity K_tt (unit diag) and K_et on nonnegative vectors via C-speed cityblock."""
    K_tt = v2p.ruzicka_kernel(X_tr, X_tr)
    np.fill_diagonal(K_tt, 1.0)
    K_et = v2p.ruzicka_kernel(X_te, X_tr)
    return K_tt, K_et


def two_level_cluster_test_v3(
    score_a_rc: np.ndarray,
    score_b_rc: np.ndarray,
    weights_c: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> Dict[str, Any]:
    """
    Two-level cluster x repeat paired inference with STRICTLY SEPARATE RNG streams:
      - `rng_boot` (seed): two-level bootstrap 95% CI (resampling both clusters & repeats)
      - `rng_perm` (seed + 100003): exact frequentist 1-sided donor-cluster sign-flip permutation p
    """
    R, C = score_a_rc.shape
    w = weights_c / np.sum(weights_c)
    diff_rc = score_a_rc - score_b_rc
    mean_a = float(np.mean(score_a_rc @ w))
    mean_b = float(np.mean(score_b_rc @ w))
    obs_diff = mean_a - mean_b

    diff_c = np.mean(diff_rc, axis=0)

    rng_boot = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        c_idx = rng_boot.integers(0, C, size=C)
        r_idx = rng_boot.integers(0, R, size=R)
        sub = diff_rc[np.ix_(r_idx, c_idx)]
        wb = w[c_idx]
        wb = wb / np.sum(wb)
        boot_diffs[b] = float(np.mean(sub @ wb))
    ci_lo = float(np.quantile(boot_diffs, 0.025))
    ci_hi = float(np.quantile(boot_diffs, 0.975))

    rng_perm = np.random.default_rng(seed + 100003)
    signs = rng_perm.choice([-1.0, 1.0], size=(n_boot, C))
    perm_diffs = (signs * (w[None, :] * diff_c[None, :])).sum(axis=1)
    n_ge = int(np.sum(perm_diffs >= obs_diff))
    p_signflip = float((1 + n_ge) / (n_boot + 1))

    return {
        "mean_a": round(mean_a, 5),
        "mean_b": round(mean_b, 5),
        "diff": round(obs_diff, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "p_one_sided_signflip": round(p_signflip, 6),
        "n_perm_ge": n_ge,
        "n_perm": n_boot,
    }


def make_distinct_splits_all20_checked(
    y: np.ndarray,
    clusters: np.ndarray,
    T4_sub: np.ndarray,
    n_repeats: int = 20,
    n_splits: int = 5,
) -> Tuple[List[List[Tuple[np.ndarray, np.ndarray]]], Dict[str, Any]]:
    idx_all = np.arange(len(y))
    repeats: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    sigs = set()
    min_cls_test = 999
    min_cls_train = 999
    max_oof_ecfp4_all20 = 0.0

    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=100 + r)
        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        fsets = []
        for tr, te in sgkf.split(idx_all, y, clusters):
            tr, te = np.sort(tr), np.sort(te)
            assert len(set(clusters[tr]) & set(clusters[te])) == 0, "Cluster leaked!"
            mt = float(T4_sub[np.ix_(te, tr)].max())
            max_oof_ecfp4_all20 = max(max_oof_ecfp4_all20, mt)
            assert mt < 0.40, f"ECFP4 leak on repeat {r}: {mt}"
            folds.append((tr, te))
            fsets.append(frozenset(int(x) for x in te))
            min_cls_test = min(min_cls_test, int(len(np.unique(y[te]))))
            min_cls_train = min(min_cls_train, int(len(np.unique(y[tr]))))
        sigs.add(frozenset(fsets))
        repeats.append(folds)

    assert len(sigs) == n_repeats, f"Expected {n_repeats} distinct partitions, got {len(sigs)}"
    return repeats, {
        "n_unique_partitions": len(sigs),
        "min_classes_per_test_fold": min_cls_test,
        "min_classes_per_train_fold": min_cls_train,
        "max_oof_ecfp4_verified_all_20_repeats": round(max_oof_ecfp4_all20, 6),
    }


SCHUR_GRID: Tuple[Tuple[float, float], ...] = (
    (0.00, 0.25),
    (0.00, 0.50),
    (0.00, 0.75),
    (0.15, 0.35),
    (0.25, 0.25),
    (0.25, 0.50),
    (0.35, 0.15),
    (0.50, 0.00),
)


def tune_schur_inner_cv(
    K2_tt: np.ndarray,
    K3_tt: np.ndarray,
    y_tr: np.ndarray,
    cl_tr: np.ndarray,
    n_classes: int,
    seed: int,
) -> Tuple[float, float]:
    n_tr = len(y_tr)
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    inner_folds = list(sgkf.split(np.arange(n_tr), y_tr, cl_tr))
    best_pair = SCHUR_GRID[0]
    best_bal = -1.0
    K_prod = K2_tt * K3_tt
    for w_a, w_s in SCHUR_GRID:
        w_0 = 1.0 - w_a - w_s
        Kf = w_0 * K2_tt + w_a * K3_tt + w_s * K_prod
        oof = np.zeros(n_tr, dtype=np.int64)
        for itr, iva in inner_folds:
            oof[iva] = knn10_predict_from_sim(Kf[np.ix_(iva, itr)], y_tr[itr], n_classes, k=10)
        bal = float(balanced_accuracy_score(y_tr, oof))
        if bal > best_bal:
            best_bal = bal
            best_pair = (w_a, w_s)
    return best_pair


_G: Dict[str, Any] = {}


def _init_worker(payload: Dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _G.update(payload)


def _pred_z_cos(Z: np.ndarray, n_tr: int, y_tr: np.ndarray, C_cls: int) -> np.ndarray:
    Z_tr = Z[:n_tr]
    Z_te = Z[n_tr:]
    Z_tr = Z_tr / np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-12)
    Z_te = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-12)
    return knn10_predict_from_sim(Z_te @ Z_tr.T, y_tr, C_cls, k=10)


def _run_repeat(r: int) -> Dict[str, Any]:
    folds = _G["repeats"][r]
    y = _G["y"]
    clusters = _G["clusters"]
    C_cls = _G["C_cls"]
    N = len(y)
    item_bal_w = _G["item_bal_w"]
    cluster_members = _G["cluster_members"]
    sf_mask = _G["sf_mask"]
    run_spectral = _G["run_spectral"]
    has_v2 = _G["has_v2"]

    feat2d_sub = _G["feat2d_sub"]
    D_pharm_2d_list = _G["D_pharm_2d_list"]
    fam_ids_list = _G["fam_ids_list"]
    median_ratios = _G["median_ratios"]

    K_Darboux_Shape_PSD = _G["K_Darboux_Shape_PSD"]
    K_Darboux_ESP_PSD = _G["K_Darboux_ESP_PSD"]
    K_Darboux_Color_PSD = _G["K_Darboux_Color_PSD"]
    K_Darboux_Field_PSD = _G["K_Darboux_Field_PSD"]
    K_Darboux_Field_Max = _G["K_Darboux_Field_Max"]
    K_P3D_3D_ens = _G["K_P3D_3D_ens"]
    K_P3D_3D_single = _G["K_P3D_3D_single"]
    K_P3D_3D_flex = _G["K_P3D_3D_flex"]
    K_P3D_2D_topo = _G["K_P3D_2D_topo"]
    X_P3D_4pt_chiral = _G["X_P3D_4pt_chiral"]
    X_R3D_v1_plusQ = _G["X_R3D_v1_plusQ"]
    X_SIZE_CHARGE = _G["X_SIZE_CHARGE"]
    X_GEOM_v2b = _G["X_GEOM_v2b"]

    # Independent fresh multi-seed X_RAND per repeat (Opus P1-14!)
    X_RAND_r = np.random.default_rng(20261128 + 97 * r).standard_normal((N, 64))
    lohe_seed = 42 + 17 * r

    arm_preds: Dict[str, np.ndarray] = {}
    pr_logs: Dict[str, List[float]] = {}
    cal_alphas: List[float] = []

    def _init_arm(name: str) -> np.ndarray:
        if name not in arm_preds:
            arm_preds[name] = np.zeros(N, dtype=np.int64)
        return arm_preds[name]

    for f_idx, (tr, te) in enumerate(folds):
        # 1. Exact train-only 2D E7c kernel (with explicit unit-diag version for PSD fusion!)
        K2_tt_raw, K2_et = kernel_2d_e7c_train_only(feat2d_sub, tr, te)
        K2_tt_1 = K2_tt_raw.copy()
        np.fill_diagonal(K2_tt_1, 1.0)

        # 2. Exact train-only RBF kernels (with explicit unit-diag copies!)
        K_v1q_raw, K_v1q_et = rbf_kernel_train_only(X_R3D_v1_plusQ[tr], X_R3D_v1_plusQ[te], zscore=True)
        K_v1q_1 = K_v1q_raw.copy(); np.fill_diagonal(K_v1q_1, 1.0)

        K_szq_raw, K_szq_et = rbf_kernel_train_only(X_SIZE_CHARGE[tr], X_SIZE_CHARGE[te], zscore=True)
        K_szq_1 = K_szq_raw.copy(); np.fill_diagonal(K_szq_1, 1.0)

        K_g2b_raw, K_g2b_et = rbf_kernel_train_only(X_GEOM_v2b[tr], X_GEOM_v2b[te], zscore=True)
        K_g2b_1 = K_g2b_raw.copy(); np.fill_diagonal(K_g2b_1, 1.0)

        K_rnd_raw, K_rnd_et = rbf_kernel_train_only(X_RAND_r[tr], X_RAND_r[te], zscore=True)
        K_rnd_1 = K_rnd_raw.copy(); np.fill_diagonal(K_rnd_1, 1.0)

        K_4pt_1, K_4pt_et = rbf_kernel_train_only_nonzero_med(X_P3D_4pt_chiral[tr], X_P3D_4pt_chiral[te])

        # 3. Strictly train-fold median-rescaled P3D_2D_topo_cal (zero test leakage!)
        scale_alpha = float(np.median(median_ratios[tr]))
        cal_alphas.append(scale_alpha)
        X_cal_tr = v3p.compute_calibrated_2d_topo_block(
            [D_pharm_2d_list[i] for i in tr], [fam_ids_list[i] for i in tr], scale_alpha
        )
        X_cal_te = v3p.compute_calibrated_2d_topo_block(
            [D_pharm_2d_list[i] for i in te], [fam_ids_list[i] for i in te], scale_alpha
        )
        Kp2cal_1, Kp2cal_et = ruzicka_cross_blocks(X_cal_tr, X_cal_te)

        # 4. Precomputed sample-independent pairwise 3D kernels (unit diag)
        def _slice(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return K[np.ix_(tr, tr)], K[np.ix_(te, tr)]

        Kds_1, Kds_et = _slice(K_Darboux_Shape_PSD)
        Kde_1, Kde_et = _slice(K_Darboux_ESP_PSD)
        Kdc_1, Kdc_et = _slice(K_Darboux_Color_PSD)
        Kdp_1, Kdp_et = _slice(K_Darboux_Field_PSD)
        Kdm_1, Kdm_et = _slice(K_Darboux_Field_Max)
        Kp3e_1, Kp3e_et = _slice(K_P3D_3D_ens)
        Kp3s_1, Kp3s_et = _slice(K_P3D_3D_single)
        Kp3f_1, Kp3f_et = _slice(K_P3D_3D_flex)
        Kp2t_1, Kp2t_et = _slice(K_P3D_2D_topo)

        # Combined flexibility + chiral 4-pt strictly PSD block
        Kfc_1 = 0.70 * Kp3f_1 + 0.30 * K_4pt_1
        Kfc_et = 0.70 * Kp3f_et + 0.30 * K_4pt_et

        # Fixed a priori R3D_v3_strict_PSD and R3D_v3_full (PREREGISTRATION_R3D_v3.md!)
        Kv3_psd_1 = 0.35 * Kdp_1 + 0.35 * Kp3e_1 + 0.10 * Kfc_1 + 0.20 * K_v1q_1
        Kv3_psd_et = 0.35 * Kdp_et + 0.35 * Kp3e_et + 0.10 * Kfc_et + 0.20 * K_v1q_et

        Kv3_full_1 = 0.25 * Kdp_1 + 0.20 * Kdm_1 + 0.25 * Kp3e_1 + 0.10 * Kfc_1 + 0.20 * K_v1q_1
        Kv3_full_et = 0.25 * Kdp_et + 0.20 * Kdm_et + 0.25 * Kp3e_et + 0.10 * Kfc_et + 0.20 * K_v1q_et

        raw_kernels: Dict[str, np.ndarray] = {
            "2D_E7c_rawknn": K2_et,
            "R3D_v3_strict_PSD_rawknn": Kv3_psd_et,
            "R3D_v3_full_rawknn": Kv3_full_et,
            "K_Darboux_Field_PSD_rawknn": Kdp_et,
            "K_Darboux_Field_Max_rawknn": Kdm_et,
            "K_Darboux_Shape_PSD_rawknn": Kds_et,
            "K_Darboux_ESP_PSD_rawknn": Kde_et,
            "K_Darboux_Color_PSD_rawknn": Kdc_et,
            "P3D_3D_ens_matched_rawknn": Kp3e_et,
            "P3D_3D_single_matched_rawknn": Kp3s_et,
            "P3D_3D_flex_rawknn": Kp3f_et,
            "P3D_4pt_chiral_rawknn": K_4pt_et,
            "P3D_2D_topo_rawknn": Kp2t_et,
            "P3D_2D_topo_cal_rawknn": Kp2cal_et,
            "R3D_v1_plusQ_rawknn": K_v1q_et,
            "SIZE_CHARGE_NULL_rawknn": K_szq_et,
            "GEOM_v2b_rawknn": K_g2b_et,
            "RANDOM_NULL_rawknn": K_rnd_et,
            # Pre-registered parameter-free Pure Schur Fusion (K_2D * K_3D) & ALL matched placebos!
            "FUSE_PURE_SCHUR_2D_x_R3D_v3_full": K2_et * Kv3_full_et,
            "FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD": K2_et * Kv3_psd_et,
            "FUSE_PURE_SCHUR_2D_x_Darboux_PSD": K2_et * Kdp_et,
            "FUSE_PURE_SCHUR_2D_x_Darboux_Max": K2_et * Kdm_et,
            "FUSE_PURE_SCHUR_2D_x_P3D_3D_ens": K2_et * Kp3e_et,
            "FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ": K2_et * K_v1q_et,
            "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal": K2_et * Kp2cal_et,
            "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo": K2_et * Kp2t_et,
            "FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE": K2_et * K_szq_et,
            "FUSE_PURE_SCHUR_2D_x_GEOM_v2b": K2_et * K_g2b_et,
            "FUSE_PURE_SCHUR_2D_x_RAND": K2_et * K_rnd_et,
            "FUSE_ADD50_2D_plus_R3D_v3_full": 0.5 * K2_et + 0.5 * Kv3_full_et,
        }

        if has_v2:
            Kro2_1, Kro2_et = _slice(_G["K_ROCS_Combo_v2"])
            Kp3v2_1, Kp3v2_et = _slice(_G["K_P3D_3D_v2"])
            Kp3v2m_1, Kp3v2m_et = _slice(_G["K_P3D_3D_v2_matched"])
            Ktu_raw, Ktu_et = rbf_kernel_train_only(_G["X_TDA_USRCAT_v2"][tr], _G["X_TDA_USRCAT_v2"][te], zscore=True)
            Kv2_et = 0.30 * Kro2_et + 0.30 * Kp3v2_et + 0.15 * Ktu_et + 0.25 * K_v1q_et
            raw_kernels["K_ROCS_Combo_v2_rawknn"] = Kro2_et
            raw_kernels["P3D_3D_v2_matched_rawknn"] = Kp3v2m_et
            raw_kernels["R3D_v2_full_rawknn"] = Kv2_et
            raw_kernels["FUSE_PURE_SCHUR_2D_x_R3D_v2_full"] = K2_et * Kv2_et

        for aname, Ket in raw_kernels.items():
            _init_arm(aname)[te] = knn10_predict_from_sim(Ket, y[tr], C_cls, k=10)

        # Exploratory nested inner-CV conical fusion (comparing against parameter-free pure Schur!)
        for fname, K3_1, K3_et in (
            ("FUSE_INNER_CV_2D_x_R3D_v3_full", Kv3_full_1, Kv3_full_et),
            ("FUSE_INNER_CV_2D_x_P3D_2D_topo_cal", Kp2cal_1, Kp2cal_et),
        ):
            K2_0 = K2_tt_1.copy(); np.fill_diagonal(K2_0, 0.0)
            K3_0 = K3_1.copy(); np.fill_diagonal(K3_0, 0.0)
            wa, ws = tune_schur_inner_cv(K2_0, K3_0, y[tr], clusters[tr], C_cls, seed=9000 + 50 * r + f_idx)
            w0 = 1.0 - wa - ws
            Kf_et = w0 * K2_et + wa * K3_et + ws * (K2_et * K3_et)
            _init_arm(fname)[te] = knn10_predict_from_sim(Kf_et, y[tr], C_cls, k=10)

        # Harmonized diag=0.0 Spectral Arms (Diffusion Nyström D=192 vs Nematic Lohe D=192, gamma=10.0)
        if run_spectral:
            Kps_full_1 = K2_tt_1 * Kv3_full_1
            Kps_full_et = K2_et * Kv3_full_et
            Kps_psd_1 = K2_tt_1 * Kv3_psd_1
            Kps_psd_et = K2_et * Kv3_psd_et
            Kps_p2cal_1 = K2_tt_1 * Kp2cal_1
            Kps_p2cal_et = K2_et * Kp2cal_et

            spec_arms = [
                ("2D_E7c", K2_tt_1, K2_et, True),
                ("R3D_v3_strict_PSD", Kv3_psd_1, Kv3_psd_et, True),
                ("R3D_v3_full", Kv3_full_1, Kv3_full_et, True),
                ("FUSE_PURE_SCHUR_2D_x_R3D_v3_full", Kps_full_1, Kps_full_et, True),
                ("FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD", Kps_psd_1, Kps_psd_et, True),
                ("FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal", Kps_p2cal_1, Kps_p2cal_et, False),
            ]
            for tag, K_1, K_et, do_lohe in spec_arms:
                K_0 = K_1.copy()
                np.fill_diagonal(K_0, 0.0)
                Kt_tt, Kt_et = build_sym_loo_blocks(K_0, K_et, knn_k=25)
                K_stack = np.vstack([Kt_tt, Kt_et])
                Z_nys = bv4.inductive_nystrom_sym_loo(Kt_tt, K_stack, D=192, diffusion_t=0.5)
                _init_arm(f"{tag}_nys_D192_diag0")[te] = _pred_z_cos(Z_nys, len(tr), y[tr], C_cls)
                if do_lohe:
                    Z_lohe, pr_info = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_stack, D=192, gamma_nem=10.0, seed=lohe_seed)
                    _init_arm(f"{tag}_lohe_D192_diag0")[te] = _pred_z_cos(Z_lohe, len(tr), y[tr], C_cls)
                    pr_logs.setdefault(tag, []).append(float(pr_info["PR_train"]))

    cbal_out: Dict[str, np.ndarray] = {}
    bal_out: Dict[str, float] = {}
    micro_out: Dict[str, float] = {}
    f1_out: Dict[str, float] = {}
    sf_out: Dict[str, float] = {}
    for aname, pred in arm_preds.items():
        correct = (pred == y).astype(np.float64)
        cbal = np.empty(len(cluster_members), dtype=np.float64)
        for cj, mems in enumerate(cluster_members):
            wm = item_bal_w[mems]
            cbal[cj] = float(np.sum(wm * correct[mems]) / np.sum(wm))
        cbal_out[aname] = cbal
        bal_out[aname] = float(balanced_accuracy_score(y, pred))
        micro_out[aname] = float(correct.mean())
        f1_out[aname] = float(f1_score(y, pred, average="macro", zero_division=0))
        sf_out[aname] = float(balanced_accuracy_score(y[sf_mask], pred[sf_mask])) if np.any(sf_mask) else 0.0

    return {
        "r": r,
        "cbal": cbal_out,
        "bal": bal_out,
        "micro": micro_out,
        "f1": f1_out,
        "sf": sf_out,
        "pr_mean": {k: float(np.mean(v)) for k, v in pr_logs.items()},
        "cal_alpha_mean": float(np.mean(cal_alphas)),
    }


def eval_cohort_tier(
    tier_key: str,
    tier_name: str,
    sub_items: List[Dict[str, Any]],
    idxs: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    C_cls: int,
    sf_mask: np.ndarray,
    v3_npz: Any,
    v3_dist: Dict[str, Any],
    X_v1q_full: np.ndarray,
    X_szq_full: np.ndarray,
    X_g2b_full: np.ndarray,
    v2_npz: Any | None,
    run_spectral: bool,
    n_repeats: int = 20,
) -> Dict[str, Any]:
    t0 = time.time()
    N = len(idxs)
    feat2d_sub = compute_2d_features_v1(sub_items)
    repeats, split_diag = make_distinct_splits_all20_checked(y, clusters, feat2d_sub["T4"], n_repeats=n_repeats, n_splits=5)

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
        "clusters": clusters,
        "C_cls": C_cls,
        "item_bal_w": item_bal_w,
        "cluster_members": cluster_members,
        "sf_mask": sf_mask,
        "run_spectral": run_spectral,
        "has_v2": v2_npz is not None,
        "feat2d_sub": feat2d_sub,
        "D_pharm_2d_list": [v3_dist["D_pharm_2d"][int(i)] for i in idxs],
        "fam_ids_list": [v3_dist["pharm_fam_ids"][int(i)] for i in idxs],
        "median_ratios": v3_npz["median_d3d_over_d2d"][idxs].astype(np.float64),
        "K_Darboux_Shape_PSD": _smat(v3_npz["K_Darboux_Shape_PSD"]),
        "K_Darboux_ESP_PSD": _smat(v3_npz["K_Darboux_ESP_PSD"]),
        "K_Darboux_Color_PSD": _smat(v3_npz["K_Darboux_Color_PSD"]),
        "K_Darboux_Field_PSD": _smat(v3_npz["K_Darboux_Field_PSD"]),
        "K_Darboux_Field_Max": _smat(v3_npz["K_Darboux_Field_Max"]),
        "K_P3D_3D_ens": _smat(v3_npz["K_P3D_3D_ens"]),
        "K_P3D_3D_single": _smat(v3_npz["K_P3D_3D_single"]),
        "K_P3D_3D_flex": _smat(v3_npz["K_P3D_3D_flex"]),
        "K_P3D_2D_topo": _smat(v3_npz["K_P3D_2D_topo"]),
        "X_P3D_4pt_chiral": v3_npz["P3D_4pt_chiral"][idxs].astype(np.float64),
        "X_R3D_v1_plusQ": X_v1q_full[idxs].astype(np.float64),
        "X_SIZE_CHARGE": X_szq_full[idxs].astype(np.float64),
        "X_GEOM_v2b": X_g2b_full[idxs].astype(np.float64),
    }
    if v2_npz is not None:
        payload["K_ROCS_Combo_v2"] = _smat(v2_npz["K_ROCS_Combo"])
        payload["K_P3D_3D_v2"] = _smat(v2_npz["K_P3D_3D"])
        payload["K_P3D_3D_v2_matched"] = _smat(v2_npz["K_P3D_3D_matched"])
        payload["X_TDA_USRCAT_v2"] = np.hstack([v2_npz["TDA_3D"][idxs], v2_npz["USRCAT_ES_3D"][idxs]]).astype(np.float64)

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
        micros = np.array([res_list[r]["micro"][a] for r in range(n_repeats)])
        f1s = np.array([res_list[r]["f1"][a] for r in range(n_repeats)])
        sfs = np.array([res_list[r]["sf"][a] for r in range(n_repeats)])
        arm_summary[a] = {
            "bal_acc_mean": round(float(bals.mean()), 5),
            "bal_acc_split_sd": round(float(bals.std(ddof=1)), 5),
            "micro_acc_mean": round(float(micros.mean()), 5),
            "macro_f1_mean": round(float(f1s.mean()), 5),
            "stemfree_bal_acc_mean": round(float(sfs.mean()), 5) if np.any(sf_mask) else None,
        }

    pr_summary = {}
    if run_spectral and res_list[0]["pr_mean"]:
        for k in res_list[0]["pr_mean"].keys():
            pr_summary[k] = round(float(np.mean([res_list[r]["pr_mean"][k] for r in range(n_repeats)])), 3)

    elapsed = round(time.time() - t0, 1)
    print(f"\n[{tier_key}] {tier_name} (N={N}, C={C_cls}, clusters={len(uniq_cl)}, {elapsed}s):", flush=True)
    for a, st in sorted(arm_summary.items(), key=lambda kv: -kv[1]["bal_acc_mean"])[:14]:
        print(f"  {a:46s}: bal={st['bal_acc_mean']*100:5.2f}% ± {st['bal_acc_split_sd']*100:4.2f}%", flush=True)

    return {
        "name": tier_name,
        "N": N,
        "n_classes": C_cls,
        "n_clusters": len(uniq_cl),
        "chance_bal_acc": round(1.0 / C_cls, 5),
        "n_stemfree": int(sf_mask.sum()),
        "split_diagnostics": split_diag,
        "cal_alpha_mean": round(float(np.mean([res_list[r]["cal_alpha_mean"] for r in range(n_repeats)])), 4),
        "lohe_pr_train_mean": pr_summary,
        "elapsed_s": elapsed,
        "arms": arm_summary,
        "_cbal_by_arm": cbal_by_arm,
        "_cluster_bal_w": cluster_bal_w,
    }


def main() -> None:
    t_all = time.time()
    print("=== R3D v3 Pre-Registered 20x5 Multi-Cohort Benchmark ===", flush=True)

    # Load Cohort A
    cohort_a_json = json.loads((V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())
    items_a = cohort_a_json["items"]
    tiers_a = json.loads((V2_DIR / "cache" / "r3d_v2_cohorts.json").read_text())
    v1_a_npz = np.load(V1_DIR / "cache" / "r3d_v1_1_spectra.npz")
    v2_a_npz = np.load(V2_DIR / "cache" / "r3d_v2_features_and_kernels.npz")
    v3_a_npz = np.load(CACHE / "r3d_v3_cohort_a.npz")
    with open(CACHE / "r3d_v3_cohort_a_2d_dist.pkl", "rb") as f:
        v3_a_dist = pickle.load(f)

    X_szq_a = np.hstack([v1_a_npz["S_2D"], v1_a_npz["C_charge"]]).astype(np.float64)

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

    # Evaluate Cohort B FIRST (Primary single-protein bioisostere cohort!)
    res_b = eval_cohort_tier(
        tier_key="cohort_b_single_protein",
        tier_name="Cohort B — Expanded ChEMBL SINGLE PROTEIN Bioisosteres (N=597, 28 targets)",
        sub_items=items_b,
        idxs=np.arange(len(items_b), dtype=np.int64),
        y=y_b,
        clusters=cl_b,
        C_cls=len(tgt_ids_b),
        sf_mask=np.zeros(len(items_b), dtype=bool),
        v3_npz=v3_b_npz,
        v3_dist=v3_b_dist,
        X_v1q_full=v3_b_npz["R3D_v1_plusQ"],
        X_szq_full=X_szq_b,
        X_g2b_full=v3_b_npz["GEOM_v2b"],
        v2_npz=None,
        run_spectral=True,
    )

    # Evaluate Cohort A Tiers 1, 2, 3
    res_a = {}
    for tk in ("tier1_atc2", "tier2_atc3", "tier3_target"):
        tc = tiers_a[tk]
        idxs = np.array(tc["indices"], dtype=np.int64)
        sub_items = [items_a[int(i)] for i in idxs]
        sf_mask = np.array([not items_a[int(i)]["has_inn_stem_v3"] for i in idxs], dtype=bool)
        res_a[tk] = eval_cohort_tier(
            tier_key=f"cohort_a_{tk}",
            tier_name=f"Cohort A — {tc['name']}",
            sub_items=sub_items,
            idxs=idxs,
            y=np.array(tc["y"], dtype=np.int64),
            clusters=np.array(tc["clusters"], dtype=np.int64),
            C_cls=len(tc["classes"]),
            sf_mask=sf_mask,
            v3_npz=v3_a_npz,
            v3_dist=v3_a_dist,
            X_v1q_full=v1_a_npz["R3D_v1_plusQ"],
            X_szq_full=X_szq_a,
            X_g2b_full=v1_a_npz["GEOM_v2b"],
            v2_npz=v2_a_npz,
            run_spectral=True,
        )

    # =========================================================================
    # ONE Unified Confirmatory Holm-Bonferroni Family (m = 7, PREREGISTRATION!)
    # =========================================================================
    def _test(tier_res: Dict[str, Any], arm_a: str, arm_b: str, seed: int) -> Dict[str, Any]:
        t = two_level_cluster_test_v3(
            tier_res["_cbal_by_arm"][arm_a],
            tier_res["_cbal_by_arm"][arm_b],
            tier_res["_cluster_bal_w"],
            n_boot=10000,
            seed=seed,
        )
        t["arm_a"] = arm_a
        t["arm_b"] = arm_b
        return t

    # Determine exact best comparator for V3-H3 and V3-H6 on Cohort B
    p2_cands_b = ["P3D_2D_topo_rawknn", "P3D_2D_topo_cal_rawknn"]
    best_p2_b = max(p2_cands_b, key=lambda a: res_b["arms"][a]["bal_acc_mean"])

    placebo_cands_b = [
        "2D_E7c_rawknn",
        "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal",
        "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo",
        "FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE",
        "FUSE_PURE_SCHUR_2D_x_GEOM_v2b",
        "FUSE_PURE_SCHUR_2D_x_RAND",
    ]
    best_placebo_b = max(placebo_cands_b, key=lambda a: res_b["arms"][a]["bal_acc_mean"])

    confirmatory: Dict[str, Any] = {
        "V3_H1_darboux_max_gt_rocs_v2_atc2": {
            "cohort": "cohort_a_tier1_atc2",
            **_test(res_a["tier1_atc2"], "K_Darboux_Field_Max_rawknn", "K_ROCS_Combo_v2_rawknn", seed=301),
        },
        "V3_H2_p3d_ens_gt_p3d_v2_single_atc2": {
            "cohort": "cohort_a_tier1_atc2",
            **_test(res_a["tier1_atc2"], "P3D_3D_ens_matched_rawknn", "P3D_3D_v2_matched_rawknn", seed=302),
        },
        "V3_H3_p3d_ens_gt_best_2d_topo_cohort_b": {
            "cohort": "cohort_b_single_protein",
            "best_comparator_selected": best_p2_b,
            **_test(res_b, "P3D_3D_ens_matched_rawknn", best_p2_b, seed=303),
        },
        "V3_H4_r3d_v3_full_gt_r3d_v2_full_atc2": {
            "cohort": "cohort_a_tier1_atc2",
            **_test(res_a["tier1_atc2"], "R3D_v3_full_rawknn", "R3D_v2_full_rawknn", seed=304),
        },
        "V3_H5_pure_schur_v3_gt_2d_e7c_cohort_b": {
            "cohort": "cohort_b_single_protein",
            **_test(res_b, "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "2D_E7c_rawknn", seed=305),
        },
        "V3_H6_pure_schur_v3_gt_best_placebo_cohort_b": {
            "cohort": "cohort_b_single_protein",
            "best_comparator_selected": best_placebo_b,
            **_test(res_b, "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", best_placebo_b, seed=306),
        },
        "V3_H7_nystrom_D192_gt_lohe_D192_diag0_cohort_b": {
            "cohort": "cohort_b_single_protein",
            **_test(
                res_b,
                "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0",
                "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0",
                seed=307,
            ),
        },
    }

    holm7 = holm_bonferroni({k: v["p_one_sided_signflip"] for k, v in confirmatory.items()}, total_family_m=7)
    for k, v in confirmatory.items():
        v["p_holm7"] = holm7[k]
        v["pass"] = bool((v["diff"] > 0.0) and (v["ci95"][0] > 0.0) and (v["p_holm7"] < 0.05))

    # =========================================================================
    # Exploratory Contrast Battery (Explicitly Labelled + Full Holm Adjustment!)
    # =========================================================================
    exploratory: Dict[str, Any] = {}
    exp_specs: List[Tuple[str, Dict[str, Any], str, str, str]] = [
        # Darboux PSD vs ROCS v2 & strict PSD pure-3D upgrades
        ("EXP_darboux_psd_gt_rocs_v2_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "K_Darboux_Field_PSD_rawknn", "K_ROCS_Combo_v2_rawknn"),
        ("EXP_darboux_max_gt_darboux_psd_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "K_Darboux_Field_Max_rawknn", "K_Darboux_Field_PSD_rawknn"),
        ("EXP_darboux_max_gt_darboux_psd_cohort_b", res_b, "cohort_b_single_protein", "K_Darboux_Field_Max_rawknn", "K_Darboux_Field_PSD_rawknn"),
        ("EXP_r3d_v3_psd_gt_r3d_v2_full_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "R3D_v3_strict_PSD_rawknn", "R3D_v2_full_rawknn"),
        ("EXP_r3d_v3_full_gt_size_charge_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "R3D_v3_full_rawknn", "SIZE_CHARGE_NULL_rawknn"),
        ("EXP_r3d_v3_full_gt_size_charge_cohort_b", res_b, "cohort_b_single_protein", "R3D_v3_full_rawknn", "SIZE_CHARGE_NULL_rawknn"),
        ("EXP_r3d_v3_full_vs_2d_e7c_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "R3D_v3_full_rawknn", "2D_E7c_rawknn"),
        ("EXP_r3d_v3_full_vs_2d_e7c_cohort_b", res_b, "cohort_b_single_protein", "R3D_v3_full_rawknn", "2D_E7c_rawknn"),
        # Adverse (2D > 3D) explicit reporting!
        ("EXP_ADVERSE_2d_e7c_gt_r3d_v3_full_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "2D_E7c_rawknn", "R3D_v3_full_rawknn"),
        ("EXP_ADVERSE_2d_e7c_gt_r3d_v3_full_cohort_b", res_b, "cohort_b_single_protein", "2D_E7c_rawknn", "R3D_v3_full_rawknn"),
        # P3D 3D ensemble vs uncalibrated/calibrated 2D across ALL tiers
        ("EXP_p3d_ens_gt_p3d_2d_raw_cohort_b", res_b, "cohort_b_single_protein", "P3D_3D_ens_matched_rawknn", "P3D_2D_topo_rawknn"),
        ("EXP_p3d_ens_gt_p3d_2d_cal_cohort_b", res_b, "cohort_b_single_protein", "P3D_3D_ens_matched_rawknn", "P3D_2D_topo_cal_rawknn"),
        ("EXP_p3d_ens_gt_p3d_2d_cal_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "P3D_3D_ens_matched_rawknn", "P3D_2D_topo_cal_rawknn"),
        ("EXP_p3d_ens_gt_p3d_single_v3_cohort_b", res_b, "cohort_b_single_protein", "P3D_3D_ens_matched_rawknn", "P3D_3D_single_matched_rawknn"),
        # Pure Schur strict PSD & full across ALL tiers vs 2D_E7c and vs P3D_2D_topo_cal placebo
        ("EXP_pure_schur_psd_gt_2d_e7c_cohort_b", res_b, "cohort_b_single_protein", "FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD", "2D_E7c_rawknn"),
        ("EXP_pure_schur_psd_gt_p2cal_placebo_cohort_b", res_b, "cohort_b_single_protein", "FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD", "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal"),
        ("EXP_pure_schur_full_gt_2d_e7c_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "2D_E7c_rawknn"),
        ("EXP_pure_schur_full_gt_p2cal_placebo_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal"),
        ("EXP_pure_schur_full_gt_2d_e7c_atc3", res_a["tier2_atc3"], "cohort_a_tier2_atc3", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "2D_E7c_rawknn"),
        ("EXP_pure_schur_full_gt_p2cal_placebo_atc3", res_a["tier2_atc3"], "cohort_a_tier2_atc3", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal"),
        ("EXP_pure_schur_full_gt_2d_e7c_fda_tgt", res_a["tier3_target"], "cohort_a_tier3_target", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "2D_E7c_rawknn"),
        ("EXP_pure_schur_full_gt_p2cal_placebo_fda_tgt", res_a["tier3_target"], "cohort_a_tier3_target", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal"),
        # Pure Schur vs Inner-CV Conical Fusion
        ("EXP_pure_schur_gt_inner_cv_cohort_b", res_b, "cohort_b_single_protein", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "FUSE_INNER_CV_2D_x_R3D_v3_full"),
        ("EXP_pure_schur_gt_inner_cv_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full", "FUSE_INNER_CV_2D_x_R3D_v3_full"),
        # Harmonized diag=0 Nyström D=192 vs rawknn & vs 2D Nyström & vs Lohe across tiers
        ("EXP_nys_pure_schur_gt_rawknn_cohort_b", res_b, "cohort_b_single_protein", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full"),
        ("EXP_nys_pure_schur_gt_2d_nys_cohort_b", res_b, "cohort_b_single_protein", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "2D_E7c_nys_D192_diag0"),
        ("EXP_nys_pure_schur_gt_p2cal_nys_cohort_b", res_b, "cohort_b_single_protein", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal_nys_D192_diag0"),
        ("EXP_nys_pure_schur_gt_lohe_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0"),
        ("EXP_nys_pure_schur_gt_2d_nys_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "2D_E7c_nys_D192_diag0"),
        ("EXP_nys_pure_schur_gt_p2cal_nys_atc2", res_a["tier1_atc2"], "cohort_a_tier1_atc2", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal_nys_D192_diag0"),
        ("EXP_nys_pure_schur_gt_2d_nys_atc3", res_a["tier2_atc3"], "cohort_a_tier2_atc3", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "2D_E7c_nys_D192_diag0"),
        ("EXP_nys_pure_schur_gt_2d_nys_fda_tgt", res_a["tier3_target"], "cohort_a_tier3_target", "FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0", "2D_E7c_nys_D192_diag0"),
    ]
    for ei, (ename, tres, cname, aa, ab) in enumerate(exp_specs):
        exploratory[ename] = {"cohort": cname, **_test(tres, aa, ab, seed=700 + ei)}

    holm_exp = holm_bonferroni({k: v["p_one_sided_signflip"] for k, v in exploratory.items()})
    for k, v in exploratory.items():
        v["p_holm_exp"] = holm_exp[k]
        v["exploratory_sig"] = bool((v["diff"] > 0.0) and (v["ci95"][0] > 0.0) and (v["p_holm_exp"] < 0.05))

    # Strip internal numpy arrays before JSON dump
    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out_payload = {
        "version": "r3d_v3_benchmark_3.0.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "n_repeats": 20,
        "n_splits": 5,
        "code_hashes": {
            "prereg_v3_sha256": sha256_file(HERE / "PREREGISTRATION_R3D_v3.md"),
            "r3d_v3_physics_sha256": sha256_file(HERE / "r3d_v3_physics.py"),
            "bench_r3d_v3_sha256": sha256_file(Path(__file__)),
            "cohort_a_npz_sha256": sha256_file(CACHE / "r3d_v3_cohort_a.npz"),
            "cohort_b_npz_sha256": sha256_file(CACHE / "r3d_v3_cohort_b.npz"),
        },
        "cohorts": {
            "cohort_b_single_protein": _clean(res_b),
            "cohort_a_tier1_atc2": _clean(res_a["tier1_atc2"]),
            "cohort_a_tier2_atc3": _clean(res_a["tier2_atc3"]),
            "cohort_a_tier3_target": _clean(res_a["tier3_target"]),
        },
        "confirmatory_holm7": confirmatory,
        "confirmatory_n_pass": sum(1 for v in confirmatory.values() if v["pass"]),
        "exploratory_contrasts": exploratory,
        "exploratory_m": len(exploratory),
    }

    out_p = HERE / "results_r3d_v3_benchmark.json"
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n")

    print("\n================ CONFIRMATORY HOLM-7 SUMMARY ================", flush=True)
    for k, v in confirmatory.items():
        tag = "PASS" if v["pass"] else "FAIL"
        print(
            f"  [{tag}] {k}: {v['mean_a']*100:.2f}% vs {v['mean_b']*100:.2f}% "
            f"(Δ={v['diff']*100:+.2f} pp, CI=[{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}] pp, "
            f"p={v['p_one_sided_signflip']:.6f}, p_holm7={v['p_holm7']:.6f})",
            flush=True,
        )
    print(f"Total confirmatory PASS: {out_payload['confirmatory_n_pass']}/7 | saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

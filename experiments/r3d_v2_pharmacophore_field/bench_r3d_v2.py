#!/usr/bin/env python3
"""
R3D v2 Pre-Registered 20x5 Repeated Grouped CV Multi-Tier Benchmark
===================================================================
Evaluates ALL 7 offline pre-registered hypotheses (`V2-H1` .. `V2-H7` in
`PREREGISTRATION_R3D_v2.md`) across ALL THREE strict novel-scaffold tiers
(zero shared clusters, zero shared ik14, zero shared multi-ring BM scaffolds,
max OOF ECFP4 < 0.40) using `20` genuinely distinct `5`-fold
`StratifiedGroupKFold(shuffle=True, random_state=100 + r)` partitions:
  - Tier 1: WHO ATC-2 (`N=1,011`, `27` classes) — apples-to-apples vs R3D v1.1!
  - Tier 2: WHO ATC-3 Mechanism (`N=709`, `29` classes)
  - Tier 3: ChEMBL Single-Protein-Target Bioisosteres (`N=352`, `20` targets)

Strictly Nested Inner-CV Schur-Product Conical Fusion:
  K_fuse(w_a, w_s) = (1 - w_a - w_s) K_2D + w_a K_3D + w_s (K_2D * K_3D)
  tuned ONLY inside each outer training fold via 3-fold cluster-disjoint inner CV
  over the frozen 8-point PSD grid, applied IDENTICALLY to EVERY placebo control
  (`RAND`, `SIZE_CHARGE`, `GEOM_v2b`, `P3D_2D_topo`)!
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

HERE = Path(__file__).resolve().parent
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R3D_V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import build_e6_v4_manifolds as bv4
from bench_r3d_v1 import (
    build_sym_loo_blocks,
    compute_2d_features_v1,
    holm_bonferroni,
    kernel_2d_e7c_train_only,
    knn10_predict_from_sim,
    rbf_kernel_train_only,
    two_level_cluster_test,
)

CACHE_DIR = HERE / "cache"

# Frozen 8-point PSD conical + Schur-product grid (PREREGISTRATION_R3D_v2.md)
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


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_distinct_splits(
    y: np.ndarray,
    clusters: np.ndarray,
    T4_sub: np.ndarray,
    n_repeats: int = 20,
    n_splits: int = 5,
) -> Tuple[List[List[Tuple[np.ndarray, np.ndarray]]], Dict[str, Any]]:
    idx_all = np.arange(len(y))
    repeats: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    sigs = set()
    min_cls = 999
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=100 + r)
        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        fsets = []
        for tr, te in sgkf.split(idx_all, y, clusters):
            tr, te = np.sort(tr), np.sort(te)
            assert len(set(clusters[tr]) & set(clusters[te])) == 0, "Cluster leaked!"
            if r == 0:
                max_t = float(T4_sub[np.ix_(te, tr)].max())
                assert max_t < 0.40, f"ECFP4 leak: {max_t}"
            folds.append((tr, te))
            fsets.append(frozenset(int(x) for x in te))
            min_cls = min(min_cls, int(len(np.unique(y[te]))))
        sigs.add(frozenset(fsets))
        repeats.append(folds)
    assert len(sigs) == n_repeats, f"Expected {n_repeats} distinct partitions, got {len(sigs)}"
    return repeats, {"n_unique_partitions": len(sigs), "min_classes_per_fold": min_cls}


def tune_schur_fusion_inner_cv(
    K2_tt: np.ndarray,
    K3_tt: np.ndarray,
    y_tr: np.ndarray,
    cl_tr: np.ndarray,
    n_classes: int,
    seed: int,
) -> Tuple[float, float]:
    """Strictly train-only 3-fold cluster-disjoint inner CV selecting (w_a, w_s) in SCHUR_GRID."""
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

    feat2d_sub = _G["feat2d_sub"]
    K_ROCS_Shape = _G["K_ROCS_Shape"]
    K_ROCS_ESP = _G["K_ROCS_ESP"]
    K_ROCS_Color = _G["K_ROCS_Color"]
    K_ROCS_Combo = _G["K_ROCS_Combo"]
    K_P3D_3D = _G["K_P3D_3D"]
    K_P3D_3D_matched = _G["K_P3D_3D_matched"]
    K_P3D_2D_topo = _G["K_P3D_2D_topo"]
    X_TDA_USRCAT = _G["X_TDA_USRCAT"]
    X_TDA = _G["X_TDA"]
    X_USRCAT = _G["X_USRCAT"]
    X_R3D_v1_plusQ = _G["X_R3D_v1_plusQ"]
    X_SIZE_CHARGE = _G["X_SIZE_CHARGE"]
    X_GEOM_v2b = _G["X_GEOM_v2b"]
    X_RAND = _G["X_RAND"]

    lohe_seed = 42 + 17 * r
    arm_preds: Dict[str, np.ndarray] = {}

    def _init_arm(name: str) -> np.ndarray:
        if name not in arm_preds:
            arm_preds[name] = np.zeros(N, dtype=np.int64)
        return arm_preds[name]

    chosen_ws: List[Tuple[float, float]] = []

    for f_idx, (tr, te) in enumerate(folds):
        # 1. Exact train-only 2D E7c kernel
        K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d_sub, tr, te)
        # 2. Exact train-only RBF kernels for vector blocks
        K_tu_tt, K_tu_et = rbf_kernel_train_only(X_TDA_USRCAT[tr], X_TDA_USRCAT[te], zscore=True)
        K_tda_tt, K_tda_et = rbf_kernel_train_only(X_TDA[tr], X_TDA[te], zscore=True)
        K_usr_tt, K_usr_et = rbf_kernel_train_only(X_USRCAT[tr], X_USRCAT[te], zscore=True)
        K_v1q_tt, K_v1q_et = rbf_kernel_train_only(X_R3D_v1_plusQ[tr], X_R3D_v1_plusQ[te], zscore=True)
        K_szq_tt, K_szq_et = rbf_kernel_train_only(X_SIZE_CHARGE[tr], X_SIZE_CHARGE[te], zscore=True)
        K_g2b_tt, K_g2b_et = rbf_kernel_train_only(X_GEOM_v2b[tr], X_GEOM_v2b[te], zscore=True)
        K_rnd_tt, K_rnd_et = rbf_kernel_train_only(X_RAND[tr], X_RAND[te], zscore=True)

        # 3. Precomputed exact pairwise 3D kernels (strictly symmetric & sample-independent!)
        def _slice(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return K[np.ix_(tr, tr)], K[np.ix_(te, tr)]

        Krs_tt, Krs_et = _slice(K_ROCS_Shape)
        Kre_tt, Kre_et = _slice(K_ROCS_ESP)
        Krc_tt, Krc_et = _slice(K_ROCS_Color)
        Kro_tt, Kro_et = _slice(K_ROCS_Combo)
        Kp3_tt, Kp3_et = _slice(K_P3D_3D)
        Kp3m_tt, Kp3m_et = _slice(K_P3D_3D_matched)
        Kp2t_tt, Kp2t_et = _slice(K_P3D_2D_topo)

        # Fixed a priori R3D_v2_full pure-3D kernel (PREREGISTRATION_R3D_v2.md!)
        Kv2_tt = 0.30 * Kro_tt + 0.30 * Kp3_tt + 0.15 * K_tu_tt + 0.25 * K_v1q_tt
        Kv2_et = 0.30 * Kro_et + 0.30 * Kp3_et + 0.15 * K_tu_et + 0.25 * K_v1q_et

        # Evaluate raw-kernel kNN-10 for all standalone kernels
        raw_kernels = {
            "2D_E7c_rawknn": K2_et,
            "R3D_v2_full_rawknn": Kv2_et,
            "R3D_v1_plusQ_rawknn": K_v1q_et,
            "K_ROCS_Combo_rawknn": Kro_et,
            "K_ROCS_Shape_rawknn": Krs_et,
            "K_ROCS_ESP_rawknn": Kre_et,
            "K_ROCS_Color_rawknn": Krc_et,
            "P3D_3D_rawknn": Kp3_et,
            "P3D_3D_matched_rawknn": Kp3m_et,
            "P3D_2D_topo_rawknn": Kp2t_et,
            "TDA_3D_rawknn": K_tda_et,
            "USRCAT_ES_3D_rawknn": K_usr_et,
            "SIZE_CHARGE_NULL_rawknn": K_szq_et,
            "GEOM_v2b_rawknn": K_g2b_et,
            "RANDOM_NULL_rawknn": K_rnd_et,
            # Fixed additive 50/50 baseline & pure Schur product baseline
            "FUSE_ADD50_2D_plus_R3D_v2": 0.5 * K2_et + 0.5 * Kv2_et,
            "FUSE_PURE_SCHUR_2D_x_R3D_v2": K2_et * Kv2_et,
            "FUSE_GEOM_MEAN_2D_x_R3D_v2": np.sqrt(np.maximum(0.0, K2_et * Kv2_et)),
        }
        for aname, Ket in raw_kernels.items():
            _init_arm(aname)[te] = knn10_predict_from_sim(Ket, y[tr], C_cls, k=10)

        # Strictly nested train-only inner-CV Schur-product conical fusion (IDENTICAL for R3D_v2 and ALL placebos!)
        fuse_targets = [
            ("FUSE_SCHUR_2D_x_R3D_v2", Kv2_tt, Kv2_et),
            ("FUSE_SCHUR_2D_x_ROCS_Combo", Kro_tt, Kro_et),
            ("FUSE_SCHUR_2D_x_P3D_3D", Kp3_tt, Kp3_et),
            ("FUSE_SCHUR_2D_x_P3D_2D_topo", Kp2t_tt, Kp2t_et),
            ("FUSE_SCHUR_2D_x_R3D_v1_plusQ", K_v1q_tt, K_v1q_et),
            ("FUSE_SCHUR_2D_x_SIZE_CHARGE", K_szq_tt, K_szq_et),
            ("FUSE_SCHUR_2D_x_GEOM_v2b", K_g2b_tt, K_g2b_et),
            ("FUSE_SCHUR_2D_x_RAND", K_rnd_tt, K_rnd_et),
        ]
        for fname, K3_tt, K3_et in fuse_targets:
            wa, ws = tune_schur_fusion_inner_cv(K2_tt, K3_tt, y[tr], clusters[tr], C_cls, seed=9000 + 50 * r + f_idx)
            w0 = 1.0 - wa - ws
            Kf_et = w0 * K2_et + wa * K3_et + ws * (K2_et * K3_et)
            _init_arm(fname)[te] = knn10_predict_from_sim(Kf_et, y[tr], C_cls, k=10)
            if fname == "FUSE_SCHUR_2D_x_R3D_v2":
                chosen_ws.append((wa, ws))

        # High-rank spectral recovery test (Tier 1: D=192 vs D=64 for Lohe & Nystrom!)
        if run_spectral:
            for tag, K_tt, K_et in (
                ("R3D_v2_full", Kv2_tt, Kv2_et),
                ("2D_E7c", K2_tt, K2_et),
                ("FUSE_SCHUR_2D_x_R3D_v2", 0.25 * K2_tt + 0.25 * Kv2_tt + 0.50 * (K2_tt * Kv2_tt), 0.25 * K2_et + 0.25 * Kv2_et + 0.50 * (K2_et * Kv2_et)),
            ):
                Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
                K_stack = np.vstack([Kt_tt, Kt_et])
                for D_dim in (64, 192):
                    Z_lohe, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, K_stack, D=D_dim, gamma_nem=10.0, seed=lohe_seed)
                    _init_arm(f"{tag}_lohe_D{D_dim}")[te] = knn10_predict_from_sim(Z_lohe[len(tr) :] @ Z_lohe[: len(tr)].T, y[tr], C_cls, k=10)
                Z_nys = bv4.inductive_nystrom_sym_loo(Kt_tt, K_stack, D=192, diffusion_t=0.5)
                _init_arm(f"{tag}_nystrom_D192")[te] = knn10_predict_from_sim(Z_nys[len(tr) :] @ Z_nys[: len(tr)].T, y[tr], C_cls, k=10)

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
        "chosen_ws": chosen_ws,
    }


def eval_tier(
    tier_key: str,
    tier_cfg: Dict[str, Any],
    all_items: List[Dict[str, Any]],
    feat2d_all: Dict[str, Any],
    spec_v1: Any,
    v2_data: Any,
    run_spectral: bool,
    n_repeats: int = 20,
) -> Dict[str, Any]:
    t0 = time.time()
    idxs = np.array(tier_cfg["indices"], dtype=np.int64)
    y = np.array(tier_cfg["y"], dtype=np.int64)
    clusters = np.array(tier_cfg["clusters"], dtype=np.int64)
    C_cls = len(tier_cfg["classes"])
    N = len(idxs)
    sf_mask = np.array([not all_items[i]["has_inn_stem_v3"] for i in idxs], dtype=bool)

    # Slice all feature/kernel matrices cleanly to tier subset
    sub_items = [all_items[i] for i in idxs]
    feat2d_sub = compute_2d_features_v1(sub_items)
    T4_sub = feat2d_sub["T4"]

    repeats, split_diag = make_distinct_splits(y, clusters, T4_sub, n_repeats=n_repeats, n_splits=5)

    # Exact balanced-accuracy cluster weights
    cls_counts = np.bincount(y, minlength=C_cls).astype(np.float64)
    item_bal_w = 1.0 / (C_cls * np.maximum(cls_counts[y], 1.0))
    uniq_cl = np.unique(clusters)
    cluster_members = [np.where(clusters == c)[0] for c in uniq_cl]
    cluster_bal_w = np.array([float(item_bal_w[m].sum()) for m in cluster_members], dtype=np.float64)
    cluster_bal_w /= cluster_bal_w.sum()

    def _smat(K: np.ndarray) -> np.ndarray:
        return K[np.ix_(idxs, idxs)].astype(np.float64)

    X_TDA = v2_data["TDA_3D"][idxs].astype(np.float64)
    X_USRCAT = v2_data["USRCAT_ES_3D"][idxs].astype(np.float64)
    X_TDA_USRCAT = np.hstack([X_TDA, X_USRCAT])
    X_SIZE_CHARGE = np.hstack([spec_v1["S_2D"][idxs], spec_v1["C_charge"][idxs]]).astype(np.float64)
    X_RAND = np.random.default_rng(20261128).standard_normal((N, 64))

    payload = {
        "repeats": repeats,
        "y": y,
        "clusters": clusters,
        "C_cls": C_cls,
        "item_bal_w": item_bal_w,
        "cluster_members": cluster_members,
        "sf_mask": sf_mask,
        "run_spectral": run_spectral,
        "feat2d_sub": feat2d_sub,
        "K_ROCS_Shape": _smat(v2_data["K_ROCS_Shape"]),
        "K_ROCS_ESP": _smat(v2_data["K_ROCS_ESP"]),
        "K_ROCS_Color": _smat(v2_data["K_ROCS_Color"]),
        "K_ROCS_Combo": _smat(v2_data["K_ROCS_Combo"]),
        "K_P3D_3D": _smat(v2_data["K_P3D_3D"]),
        "K_P3D_3D_matched": _smat(v2_data["K_P3D_3D_matched"]),
        "K_P3D_2D_topo": _smat(v2_data["K_P3D_2D_topo"]),
        "X_TDA_USRCAT": X_TDA_USRCAT,
        "X_TDA": X_TDA,
        "X_USRCAT": X_USRCAT,
        "X_R3D_v1_plusQ": spec_v1["R3D_v1_plusQ"][idxs].astype(np.float64),
        "X_SIZE_CHARGE": X_SIZE_CHARGE,
        "X_GEOM_v2b": spec_v1["GEOM_v2b"][idxs].astype(np.float64),
        "X_RAND": X_RAND,
    }

    rep_res: List[Dict[str, Any]] = [None] * n_repeats  # type: ignore
    with ProcessPoolExecutor(max_workers=6, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_run_repeat, r) for r in range(n_repeats)]
        for f in as_completed(futs):
            rr = f.result()
            rep_res[rr["r"]] = rr

    arm_names = list(rep_res[0]["bal"].keys())
    cbal_mats = {a: np.stack([rr["cbal"][a] for rr in rep_res], axis=0) for a in arm_names}
    arm_table: Dict[str, Any] = {}
    for a in arm_names:
        bals = [rr["bal"][a] for rr in rep_res]
        arm_table[a] = {
            "bal_acc_mean": round(float(np.mean(bals)), 4),
            "bal_acc_split_sd": round(float(np.std(bals, ddof=1)), 4),
            "micro_acc_mean": round(float(np.mean([rr["micro"][a] for rr in rep_res])), 4),
            "macro_f1_mean": round(float(np.mean([rr["f1"][a] for rr in rep_res])), 4),
            "stemfree_bal_acc": round(float(np.mean([rr["sf"][a] for rr in rep_res])), 4),
        }

    # Verify split-level variance > 0 (Opus N-P0-1 regression guard!)
    assert arm_table["2D_E7c_rawknn"]["bal_acc_split_sd"] > 1e-4, "Split SD is zero!"

    # Find best comparator among 2D_E7c_rawknn and all matched nested placebos!
    placebos = [
        "2D_E7c_rawknn",
        "FUSE_SCHUR_2D_x_RAND",
        "FUSE_SCHUR_2D_x_SIZE_CHARGE",
        "FUSE_SCHUR_2D_x_GEOM_v2b",
        "FUSE_SCHUR_2D_x_P3D_2D_topo",
    ]
    best_ctrl = max(placebos, key=lambda k: arm_table[k]["bal_acc_mean"])

    contrasts = {
        "R3D_v2_vs_R3D_v1_plusQ": two_level_cluster_test(cbal_mats["R3D_v2_full_rawknn"], cbal_mats["R3D_v1_plusQ_rawknn"], cluster_bal_w, seed=2101),
        "R3D_v2_vs_SIZE_CHARGE": two_level_cluster_test(cbal_mats["R3D_v2_full_rawknn"], cbal_mats["SIZE_CHARGE_NULL_rawknn"], cluster_bal_w, seed=2102),
        "R3D_v2_vs_2D_E7c": two_level_cluster_test(cbal_mats["R3D_v2_full_rawknn"], cbal_mats["2D_E7c_rawknn"], cluster_bal_w, seed=2103),
        "P3D_3D_vs_P3D_2D_topo": two_level_cluster_test(cbal_mats["P3D_3D_rawknn"], cbal_mats["P3D_2D_topo_rawknn"], cluster_bal_w, seed=2104),
        "P3D_3D_matched_vs_P3D_2D_topo": two_level_cluster_test(cbal_mats["P3D_3D_matched_rawknn"], cbal_mats["P3D_2D_topo_rawknn"], cluster_bal_w, seed=2105),
        "FUSE_SCHUR_vs_best_ctrl": {
            "best_ctrl": best_ctrl,
            **two_level_cluster_test(cbal_mats["FUSE_SCHUR_2D_x_R3D_v2"], cbal_mats[best_ctrl], cluster_bal_w, seed=2106),
        },
        "FUSE_SCHUR_vs_2D_E7c": two_level_cluster_test(cbal_mats["FUSE_SCHUR_2D_x_R3D_v2"], cbal_mats["2D_E7c_rawknn"], cluster_bal_w, seed=2107),
        "FUSE_SCHUR_vs_FUSE_RAND": two_level_cluster_test(cbal_mats["FUSE_SCHUR_2D_x_R3D_v2"], cbal_mats["FUSE_SCHUR_2D_x_RAND"], cluster_bal_w, seed=2108),
        "FUSE_SCHUR_vs_FUSE_ADD50": two_level_cluster_test(cbal_mats["FUSE_SCHUR_2D_x_R3D_v2"], cbal_mats["FUSE_ADD50_2D_plus_R3D_v2"], cluster_bal_w, seed=2109),
        "ROCS_Combo_vs_SIZE_CHARGE": two_level_cluster_test(cbal_mats["K_ROCS_Combo_rawknn"], cbal_mats["SIZE_CHARGE_NULL_rawknn"], cluster_bal_w, seed=2110),
    }
    if run_spectral:
        contrasts["R3D_v2_Lohe_D192_vs_D64"] = two_level_cluster_test(cbal_mats["R3D_v2_full_lohe_D192"], cbal_mats["R3D_v2_full_lohe_D64"], cluster_bal_w, seed=2111)
        contrasts["2D_E7c_Lohe_D192_vs_D64"] = two_level_cluster_test(cbal_mats["2D_E7c_lohe_D192"], cbal_mats["2D_E7c_lohe_D64"], cluster_bal_w, seed=2112)
        contrasts["FUSE_Lohe_D192_vs_2D_Lohe_D192"] = two_level_cluster_test(cbal_mats["FUSE_SCHUR_2D_x_R3D_v2_lohe_D192"], cbal_mats["2D_E7c_lohe_D192"], cluster_bal_w, seed=2113)

    all_ws = [ws for rr in rep_res for ws in rr["chosen_ws"]]
    print(f"\n================ [{tier_key}] N={N}, C={C_cls}, clusters={len(uniq_cl)} ({time.time()-t0:.1f}s) ================", flush=True)
    for a, e in sorted(arm_table.items(), key=lambda kv: -kv[1]["bal_acc_mean"]):
        print(f"  {a:32s}: bal={e['bal_acc_mean']:.4f} ± {e['bal_acc_split_sd']:.4f} | micro={e['micro_acc_mean']:.4f} | sf={e['stemfree_bal_acc']:.4f}", flush=True)
    print(f"  Best ctrl vs FUSE_SCHUR: {best_ctrl} -> {contrasts['FUSE_SCHUR_vs_best_ctrl']}", flush=True)
    print(f"  R3D_v2 vs R3D_v1_plusQ: {contrasts['R3D_v2_vs_R3D_v1_plusQ']}", flush=True)
    print(f"  P3D_3D vs P3D_2D_topo:  {contrasts['P3D_3D_vs_P3D_2D_topo']}", flush=True)

    return {
        "N": N,
        "n_classes": C_cls,
        "n_clusters": len(uniq_cl),
        "chance_bal_acc": round(1.0 / C_cls, 4),
        "split_diag": split_diag,
        "elapsed_s": round(time.time() - t0, 1),
        "arm_table": arm_table,
        "contrasts": contrasts,
        "mean_chosen_wa_ws": [round(float(np.mean([x[0] for x in all_ws])), 3), round(float(np.mean([x[1] for x in all_ws])), 3)],
    }


def main() -> None:
    t_all = time.time()
    prov = json.loads((CACHE_DIR / "r3d_v2_provenance.json").read_text())
    cohorts = json.loads((CACHE_DIR / "r3d_v2_cohorts.json").read_text())
    all_items = json.loads((R3D_V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json").read_text())["items"]
    spec_v1 = np.load(R3D_V1_DIR / "cache" / "r3d_v1_1_spectra.npz")
    v2_data = np.load(CACHE_DIR / "r3d_v2_features_and_kernels.npz")
    feat2d_all = compute_2d_features_v1(all_items)

    t1 = eval_tier("tier1_atc2", cohorts["tier1_atc2"], all_items, feat2d_all, spec_v1, v2_data, run_spectral=True, n_repeats=20)
    t2 = eval_tier("tier2_atc3", cohorts["tier2_atc3"], all_items, feat2d_all, spec_v1, v2_data, run_spectral=False, n_repeats=20)
    t3 = eval_tier("tier3_target", cohorts["tier3_target"], all_items, feat2d_all, spec_v1, v2_data, run_spectral=False, n_repeats=20)

    # Preliminary m=7 offline slice of unified m=8 Holm family (final m=8 adds V2-H8 after GPU!)
    conf_m7 = {
        "V2_H1_R3Dv2_vs_R3Dv1_ATC2": t1["contrasts"]["R3D_v2_vs_R3D_v1_plusQ"],
        "V2_H2_R3Dv2_vs_SIZE_CHARGE_ATC2": t1["contrasts"]["R3D_v2_vs_SIZE_CHARGE"],
        "V2_H3_P3D_3D_vs_2D_topo_ATC2": t1["contrasts"]["P3D_3D_vs_P3D_2D_topo"],
        "V2_H4_FUSE_SCHUR_vs_best_ATC2": t1["contrasts"]["FUSE_SCHUR_vs_best_ctrl"],
        "V2_H5_FUSE_SCHUR_vs_best_ATC3": t2["contrasts"]["FUSE_SCHUR_vs_best_ctrl"],
        "V2_H6_FUSE_SCHUR_vs_best_TARGET": t3["contrasts"]["FUSE_SCHUR_vs_best_ctrl"],
        "V2_H7_Lohe_D192_vs_D64_ATC2": t1["contrasts"]["R3D_v2_Lohe_D192_vs_D64"],
    }
    p_holm8_offline = holm_bonferroni({k: float(v["p_one_sided"]) for k, v in conf_m7.items()}, total_family_m=8)
    for k, v in conf_m7.items():
        v["p_holm8_assuming_H8_worst"] = p_holm8_offline[k]

    out = {
        "version": "r3d_v2_benchmark_2.0.0",
        "elapsed_s": round(time.time() - t_all, 1),
        "bench_script_sha256": sha256_file(Path(__file__).resolve()),
        "prereg_v2_sha256": prov["code_hashes"]["prereg_v2_sha256"],
        "r3d_v2_physics_sha256": prov["code_hashes"]["r3d_v2_physics_sha256"],
        "features_and_kernels_sha256": prov["artifact_hashes"]["r3d_v2_features_and_kernels_sha256"],
        "tiers": {"tier1_atc2": t1, "tier2_atc3": t2, "tier3_target": t3},
        "confirmatory_offline_V2_H1_to_H7": conf_m7,
    }
    out_p = HERE / "results_r3d_v2_benchmark.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("\n================ R3D v2 OFFLINE SUMMARY (V2-H1 .. V2-H7, conservative m=8 Holm) ================", flush=True)
    for k, v in conf_m7.items():
        ok = (v["p_holm8_assuming_H8_worst"] < 0.05) and (v["diff"] > 0) and (v["ci95"][0] > 0)
        print(f"  {k:34s} | A={v['mean_a']:.4f} B={v['mean_b']:.4f} Δ={v['diff']:+.4f} CI={v['ci95']} p={v['p_one_sided']:.4f} p_holm8={v['p_holm8_assuming_H8_worst']:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()

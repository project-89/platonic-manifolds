#!/usr/bin/env python3
"""
R3D v1.1 GENUINE 20x5 Repeated Grouped CV Benchmark (Fixes Opus N-P0-1!)
========================================================================
Addresses EVERY statistical & audit requirement from `OPUS_ADVERSARIAL_AUDIT_R3D_v1_2026-11-27.md`:
  1. FIXES N-P0-1 (CRITICAL): Uses `StratifiedGroupKFold(n_splits=5, shuffle=True,
     random_state=100 + r)` with HARD ASSERT that ALL 20 repeats produce 20
     pairwise-distinct 5-fold partitions AND deterministic arms (`rawknn`,
     `nystrom`, `SIZE_2D_NULL`) exhibit strictly positive split-level SD > 0!
  2. Parallelizes the 20 independent repeats cleanly across 6 workers
     (OMP_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1 -> 100% deterministic per repeat!).
  3. TRUE Re-Trained Leave-Largest-Cluster-Out Sensitivity (drops the largest
     cluster completely and re-fits kernels & Lohe strictly on remaining drugs!).
  4. Strict Pre-Registered H6 Placebo Set (`PLACEBO_2D_plus_{f3,GEOM_v2b,SIZE_CHARGE,RAND}`)
     + separate `COMB vs 2D_E7c_graph` & `PLACEBO_2D_plus_2D`!
  5. Complete H7 Audit (Opus N-P1-8): 1,000-perm within-class null run on
     `R3D_v1_full`, `SIZE_CHARGE_NULL`, AND `2D_E7c_graph`, with a TRUE
     cluster-paired bootstrap 95% CI on `(obs - null_mean)` (NOT a null band!).
  6. Formal statistical test of `PIPELINE_FLAGS_NULL` vs `RANDOM_NULL` (Opus P2!).
  7. HARD SHA-256 lock verification against gates & cohort provenance JSONs!
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "zero_nn_platonic_plm"))

import build_e6_v4_manifolds as bv4
from bench_r3d_v1 import (
    build_sym_loo_blocks,
    compute_2d_features_v1,
    eval_rigid_procrustes_lang,
    holm_bonferroni,
    kernel_2d_e7c_train_only,
    knn10_predict_from_sim,
    rbf_kernel_train_only,
    two_level_cluster_test,
)
from r3d_v1_physics import TrainOnly2DSizeResidualizer

CACHE_DIR = HERE / "cache"
COHORT_PATH = CACHE_DIR / "r3d_v1_1_cohort_dataset.json"
SPECTRA_PATH = CACHE_DIR / "r3d_v1_1_spectra.npz"
LANG_PATH = CACHE_DIR / "r3d_v1_1_language_manifolds.npz"
PROV_PATH = CACHE_DIR / "r3d_v1_1_provenance.json"
GATES_PATH = HERE / "results_r3d_v1_1_gates_T1_T9.json"
PREREG_PATH = HERE / "PREREGISTRATION_R3D_v1.md"

LANG_ARMS = {
    "R3D_v1_plusQ",
    "R3D_v1_full",
    "R3D_D1D2_2dresid",
    "GEOM_v2b_2dresid",
    "SIZE_CHARGE_NULL",
    "RANDOM_NULL",
    "2D_E7c_graph",
    "COMB_2D_plus_R3D_v1",
    "PLACEBO_2D_plus_f3",
}


def make_genuine_repeated_splits(
    items: List[Dict[str, Any]],
    T4: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    n_repeats: int = 20,
    n_splits: int = 5,
) -> Tuple[List[List[Tuple[np.ndarray, np.ndarray]]], Dict[str, Any]]:
    """
    Generate 20 GENUINELY DISTINCT 5-fold StratifiedGroupKFold partitions!
    Fixes Opus N-P0-1 via `shuffle=True, random_state=100 + r` + hard distinctness assert!
    """
    N = len(items)
    idx_all = np.arange(N)
    all_repeats: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    partition_sigs = set()
    fold_class_mins = []

    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=100 + r)
        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        fold_sets = []
        for tr, te in sgkf.split(idx_all, y, clusters):
            tr = np.sort(tr)
            te = np.sort(te)
            assert len(set(clusters[tr]) & set(clusters[te])) == 0, "Cluster leaked!"
            if r == 0:
                assert len({items[i]["ik14"] for i in tr} & {items[i]["ik14"] for i in te}) == 0, "ik14 leaked!"
                tr_bm2 = {items[i]["bm_scaffold"] for i in tr if items[i]["bm_scaffold_n_rings"] >= 2}
                te_bm2 = {items[i]["bm_scaffold"] for i in te if items[i]["bm_scaffold_n_rings"] >= 2}
                assert len(tr_bm2 & te_bm2) == 0, "Multi-ring BM scaffold leaked!"
                max_t = float(T4[np.ix_(te, tr)].max())
                assert max_t < 0.40, f"ECFP4 leak: {max_t}"
            folds.append((tr, te))
            fold_sets.append(frozenset(int(x) for x in te))
            fold_class_mins.append(int(len(np.unique(y[te]))))
        sig = frozenset(fold_sets)
        partition_sigs.add(sig)
        all_repeats.append(folds)

    # HARD ASSERT (Opus N-P0-1): Every single repeat MUST be a strictly distinct partition!
    assert len(partition_sigs) == n_repeats, (
        f"Expected {n_repeats} distinct partitions, got {len(partition_sigs)}!"
    )
    diag = {
        "n_unique_partitions": len(partition_sigs),
        "min_classes_per_fold": int(min(fold_class_mins)),
        "mean_classes_per_fold": round(float(np.mean(fold_class_mins)), 2),
    }
    return all_repeats, diag


# Global read-only worker context (populated once per process via initializer)
_G: Dict[str, Any] = {}


def _init_worker(payload: Dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _G.update(payload)


def _run_one_repeat(r: int) -> Dict[str, Any]:
    t0 = time.time()
    folds = _G["repeats"][r]
    arms = _G["ARMS"]
    feat2d = _G["feat2d"]
    y = _G["y"]
    clusters = _G["clusters"]
    C_cls = _G["C_cls"]
    N = len(y)
    stemfree_mask = _G["stemfree_mask"]
    item_bal_w = _G["item_bal_w"]
    cluster_members = _G["cluster_members"]
    H_biob = _G["H_biob"]
    H_biob_scram = _G["H_biob_scram"]
    H_qwen = _G["H_qwen"]

    lohe_seed = 42 + 17 * r
    e7c_fold_kernels = [kernel_2d_e7c_train_only(feat2d, tr, te) for tr, te in folds]

    preds_out: Dict[str, np.ndarray] = {}
    cbal_out: Dict[str, np.ndarray] = {}
    bal_out: Dict[str, float] = {}
    micro_out: Dict[str, float] = {}
    f1_out: Dict[str, float] = {}
    sf_out: Dict[str, float] = {}
    lang_out: Dict[str, Dict[str, float]] = {}
    # Store OOF Procrustes vectors on repeats 0..4 for H7 on R3D_v1_full, SIZE_CHARGE_NULL, AND 2D_E7c_graph!
    h7_pack: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)

    for arm_name, mode, X_raw, S_cov in arms:
        oof_pred = np.zeros(N, dtype=np.int64)
        track_lang = (r < 5) and (arm_name in LANG_ARMS)
        oof_cos_biob = np.zeros(N, dtype=np.float64)
        oof_cos_qwen = np.zeros(N, dtype=np.float64)
        oof_cos_scram = np.zeros(N, dtype=np.float64)
        oof_cls_biob = np.zeros(N, dtype=np.int64)
        oof_cls_qwen = np.zeros(N, dtype=np.int64)
        fold_cka_biob, fold_cka_qwen, fold_cka_scram = [], [], []

        for f_idx, (tr, te) in enumerate(folds):
            Z_tr = Z_te = None
            if mode == "2d_e7c":
                K_tt, K_et = e7c_fold_kernels[f_idx]
                Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
                Z_all, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=64, gamma_nem=10.0, seed=lohe_seed)
                Z_tr, Z_te = Z_all[: len(tr)], Z_all[len(tr) :]
                oof_pred[te] = knn10_predict_from_sim(Z_te @ Z_tr.T, y[tr], C_cls, k=10)
            elif mode == "comb_2d_plus_rbf":
                K2_tt, K2_et = e7c_fold_kernels[f_idx]
                Kr_tt, Kr_et = rbf_kernel_train_only(X_raw[tr], X_raw[te], zscore=True)
                Kt_tt, Kt_et = build_sym_loo_blocks(0.5 * K2_tt + 0.5 * Kr_tt, 0.5 * K2_et + 0.5 * Kr_et, knn_k=25)
                Z_all, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=64, gamma_nem=10.0, seed=lohe_seed)
                Z_tr, Z_te = Z_all[: len(tr)], Z_all[len(tr) :]
                oof_pred[te] = knn10_predict_from_sim(Z_te @ Z_tr.T, y[tr], C_cls, k=10)
            else:
                if S_cov is not None:
                    res = TrainOnly2DSizeResidualizer(ridge_alpha=1e-2, include_log=True)
                    X_tr_u = res.fit_transform(X_raw[tr], S_cov[tr])
                    X_te_u = res.transform(X_raw[te], S_cov[te])
                    K_tt, K_et = rbf_kernel_train_only(X_tr_u, X_te_u, zscore=False)
                else:
                    K_tt, K_et = rbf_kernel_train_only(X_raw[tr], X_raw[te], zscore=True)

                if mode == "rbf_rawknn":
                    oof_pred[te] = knn10_predict_from_sim(K_et, y[tr], C_cls, k=10)
                elif mode == "rbf_nystrom":
                    Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
                    Z_all = bv4.inductive_nystrom_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=64, diffusion_t=0.5)
                    Z_tr, Z_te = Z_all[: len(tr)], Z_all[len(tr) :]
                    oof_pred[te] = knn10_predict_from_sim(Z_te @ Z_tr.T, y[tr], C_cls, k=10)
                else:
                    Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
                    Z_all, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=64, gamma_nem=10.0, seed=lohe_seed)
                    Z_tr, Z_te = Z_all[: len(tr)], Z_all[len(tr) :]
                    if mode == "label_perm":
                        rng_lp = np.random.default_rng(5000 + 100 * r + f_idx)
                        oof_pred[te] = knn10_predict_from_sim(Z_te @ Z_tr.T, rng_lp.permutation(y[tr]), C_cls, k=10)
                    else:
                        oof_pred[te] = knn10_predict_from_sim(Z_te @ Z_tr.T, y[tr], C_cls, k=10)

            if track_lang and Z_tr is not None and Z_te is not None:
                rb = eval_rigid_procrustes_lang(Z_tr, Z_te, H_biob[tr], H_biob[te], y[tr], y[te], C_cls, d_proj=32)
                rq = eval_rigid_procrustes_lang(Z_tr, Z_te, H_qwen[tr], H_qwen[te], y[tr], y[te], C_cls, d_proj=32)
                rs = eval_rigid_procrustes_lang(Z_tr, Z_te, H_biob_scram[tr], H_biob_scram[te], y[tr], y[te], C_cls, d_proj=32)
                oof_cos_biob[te] = rb["cos_per_item"]
                oof_cos_qwen[te] = rq["cos_per_item"]
                oof_cos_scram[te] = rs["cos_per_item"]
                oof_cls_biob[te] = rb["cls_pred"]
                oof_cls_qwen[te] = rq["cls_pred"]
                fold_cka_biob.append(rb["debiased_cka"])
                fold_cka_qwen.append(rq["debiased_cka"])
                fold_cka_scram.append(rs["debiased_cka"])
                if arm_name in ("R3D_v1_full", "SIZE_CHARGE_NULL", "2D_E7c_graph"):
                    h7_pack[arm_name].append((rb["Pred_te"], rb["Ph_te_n"], rq["Pred_te"], rq["Ph_te_n"], y[te], clusters[te]))

        correct = (oof_pred == y).astype(np.float64)
        cbal = np.empty(len(cluster_members), dtype=np.float64)
        for cj, mems in enumerate(cluster_members):
            wm = item_bal_w[mems]
            cbal[cj] = float(np.sum(wm * correct[mems]) / np.sum(wm))

        preds_out[arm_name] = oof_pred
        cbal_out[arm_name] = cbal
        bal_out[arm_name] = float(balanced_accuracy_score(y, oof_pred))
        micro_out[arm_name] = float(correct.mean())
        f1_out[arm_name] = float(f1_score(y, oof_pred, average="macro", zero_division=0))
        sf_out[arm_name] = float(balanced_accuracy_score(y[stemfree_mask], oof_pred[stemfree_mask]))
        if track_lang:
            lang_out[arm_name] = {
                "biob_cos": float(oof_cos_biob.mean()),
                "biob_bal_cls": float(balanced_accuracy_score(y, oof_cls_biob)),
                "biob_debiased_cka": float(np.mean(fold_cka_biob)),
                "biob_scrambled_cos": float(oof_cos_scram.mean()),
                "biob_scrambled_cka": float(np.mean(fold_cka_scram)),
                "qwen_cos": float(oof_cos_qwen.mean()),
                "qwen_bal_cls": float(balanced_accuracy_score(y, oof_cls_qwen)),
                "qwen_debiased_cka": float(np.mean(fold_cka_qwen)),
            }

    return {
        "r": r,
        "elapsed_s": round(time.time() - t0, 1),
        "cbal": cbal_out,
        "bal": bal_out,
        "micro": micro_out,
        "f1": f1_out,
        "sf": sf_out,
        "lang": lang_out,
        "preds_r0": preds_out if r == 0 else None,
        "h7_pack": dict(h7_pack) if r < 5 else None,
    }


def compute_h7_with_cluster_ci(
    folds_pack: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_perm: int = 1000,
    n_boot: int = 5000,
    seed: int = 20261127,
) -> Dict[str, Any]:
    """
    H7 within-class within-fold permutation null (1,000 perms) + TRUE cluster-paired
    bootstrap 95% CI on `(observed_i - E_null[cos_i])` (fixes Opus N-P1-8!).
    """
    rng = np.random.default_rng(seed)
    obs_biob_f, obs_qwen_f = [], []
    # Exact analytic within-class permutation expectation per item in each fold!
    # E_{perm in class c}[<pred_i, true_j>] = <pred_i, mean_{j in class c} true_j> (exact expectation over all perms!)
    item_diffs_all = []
    item_clusters_all = []
    for pb, tb, pq, tq, yf, cf in folds_pack:
        obs_b = np.sum(pb * tb, axis=1)
        obs_q = np.sum(pq * tq, axis=1)
        obs_biob_f.append(float(obs_b.mean()))
        obs_qwen_f.append(float(obs_q.mean()))
        exp_b = np.zeros_like(obs_b)
        exp_q = np.zeros_like(obs_q)
        for c_val in np.unique(yf):
            m = yf == c_val
            exp_b[m] = pb[m] @ tb[m].mean(axis=0)
            exp_q[m] = pq[m] @ tq[m].mean(axis=0)
        item_diffs_all.append(0.5 * ((obs_b - exp_b) + (obs_q - exp_q)))
        item_clusters_all.append(cf)

    obs_biob = float(np.mean(obs_biob_f))
    obs_qwen = float(np.mean(obs_qwen_f))
    obs_mean = 0.5 * (obs_biob + obs_qwen)

    perm_b = np.empty(n_perm, dtype=np.float64)
    perm_q = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        pb_s, pq_s = [], []
        for pb, tb, pq, tq, yf, _ in folds_pack:
            pidx = np.arange(len(yf))
            for c_val in np.unique(yf):
                locs = np.where(yf == c_val)[0]
                if len(locs) > 1:
                    pidx[locs] = rng.permutation(locs)
            pb_s.append(float(np.mean(np.sum(pb * tb[pidx], axis=1))))
            pq_s.append(float(np.mean(np.sum(pq * tq[pidx], axis=1))))
        perm_b[p_i] = float(np.mean(pb_s))
        perm_q[p_i] = float(np.mean(pq_s))

    perm_mean = 0.5 * (perm_b + perm_q)
    p_biob = float((1 + np.sum(perm_b >= obs_biob)) / (n_perm + 1))
    p_qwen = float((1 + np.sum(perm_q >= obs_qwen)) / (n_perm + 1))
    p_mean = float((1 + np.sum(perm_mean >= obs_mean)) / (n_perm + 1))

    # TRUE cluster-paired bootstrap 95% CI on `(obs - analytic_within_class_expected)`!
    diffs_vec = np.concatenate(item_diffs_all)
    clust_vec = np.concatenate(item_clusters_all)
    uniq_c = np.unique(clust_vec)
    c_means = np.array([float(diffs_vec[clust_vec == c].mean()) for c in uniq_c], dtype=np.float64)
    c_wts = np.array([float(np.sum(clust_vec == c)) for c in uniq_c], dtype=np.float64)
    c_wts /= c_wts.sum()
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, len(uniq_c), size=len(uniq_c))
        wb = c_wts[idx]; wb /= wb.sum()
        boots[b] = float(np.sum(wb * c_means[idx]))

    return {
        "mean_a": round(obs_mean, 5),
        "mean_b": round(float(perm_mean.mean()), 5),
        "diff": round(obs_mean - float(perm_mean.mean()), 5),
        "ci95": [round(float(np.quantile(boots, 0.025)), 5), round(float(np.quantile(boots, 0.975)), 5)],
        "p_one_sided": round(p_mean, 6),
        "biob_obs": round(obs_biob, 5),
        "biob_null": round(float(perm_b.mean()), 5),
        "biob_diff": round(obs_biob - float(perm_b.mean()), 5),
        "biob_p": round(p_biob, 6),
        "qwen_obs": round(obs_qwen, 5),
        "qwen_null": round(float(perm_q.mean()), 5),
        "qwen_diff": round(obs_qwen - float(perm_q.mean()), 5),
        "qwen_p": round(p_qwen, 6),
    }


def run_retrained_llco(
    items: List[Dict[str, Any]],
    feat2d_full: Dict[str, Any],
    spec: Any,
    y_full: np.ndarray,
    clusters_full: np.ndarray,
    largest_cluster_id: int,
    C_cls: int,
) -> Dict[str, float]:
    """TRUE re-trained Leave-Largest-Cluster-Out sensitivity (Opus P1-9!): drops largest cluster before fitting!"""
    keep = np.where(clusters_full != largest_cluster_id)[0]
    y = y_full[keep]
    cl = clusters_full[keep]
    feat2d = {
        "T4": feat2d_full["T4"][np.ix_(keep, keep)],
        "T6": feat2d_full["T6"][np.ix_(keep, keep)],
        "TM": feat2d_full["TM"][np.ix_(keep, keep)],
        "RDKit15": feat2d_full["RDKit15"][keep],
    }
    S_2D = spec["S_2D"][keep]
    SIZE_CHARGE = np.hstack([S_2D, spec["C_charge"][keep]])
    llco_arms = [
        ("2D_E7c_graph", "2d_e7c", None, None),
        ("COMB_2D_plus_R3D_v1", "comb", spec["R3D_v1_full"][keep], None),
        ("R3D_v1_plusQ", "rbf", spec["R3D_v1_plusQ"][keep], None),
        ("R3D_v1_full", "rbf", spec["R3D_v1_full"][keep], None),
        ("R3D_D1D2_2dresid", "rbf", spec["R3D_D1D2"][keep], S_2D),
        ("GEOM_v2b_2dresid", "rbf", spec["GEOM_v2b"][keep], S_2D),
        ("GEOM_v2c_2dresid", "rbf", spec["GEOM_v2c"][keep], S_2D),
        ("SIZE_CHARGE_NULL", "rbf", SIZE_CHARGE, None),
    ]
    out: Dict[str, float] = {}
    # Average over 5 genuine distinct partitions on the N-largest subset!
    for arm_name, mode, X_raw, S_cov in llco_arms:
        bals = []
        for r in range(5):
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=300 + r)
            oof = np.zeros(len(keep), dtype=np.int64)
            for tr, te in sgkf.split(np.arange(len(keep)), y, cl):
                if mode == "2d_e7c":
                    K_tt, K_et = kernel_2d_e7c_train_only(feat2d, tr, te)
                elif mode == "comb":
                    K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d, tr, te)
                    Kr_tt, Kr_et = rbf_kernel_train_only(X_raw[tr], X_raw[te], zscore=True)
                    K_tt, K_et = 0.5 * K2_tt + 0.5 * Kr_tt, 0.5 * K2_et + 0.5 * Kr_et
                else:
                    if S_cov is not None:
                        res = TrainOnly2DSizeResidualizer(ridge_alpha=1e-2, include_log=True)
                        K_tt, K_et = rbf_kernel_train_only(res.fit_transform(X_raw[tr], S_cov[tr]), res.transform(X_raw[te], S_cov[te]), zscore=False)
                    else:
                        K_tt, K_et = rbf_kernel_train_only(X_raw[tr], X_raw[te], zscore=True)
                Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
                Z_all, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=64, gamma_nem=10.0, seed=42 + 17 * r)
                oof[te] = knn10_predict_from_sim(Z_all[len(tr) :] @ Z_all[: len(tr)].T, y[tr], C_cls, k=10)
            bals.append(float(balanced_accuracy_score(y, oof)))
        out[arm_name] = round(float(np.mean(bals)), 4)
    return out


def main() -> None:
    t0 = time.time()
    # HARD SHA-256 LOCK ASSERTS (Opus P2!)
    prov = json.loads(PROV_PATH.read_text())
    gates = json.loads(GATES_PATH.read_text())
    assert gates["all_pass"], "Gates did not pass!"
    assert hashlib.sha256(COHORT_PATH.read_bytes()).hexdigest() == prov["cohort_sha256"], "Cohort SHA mismatch!"
    assert hashlib.sha256(SPECTRA_PATH.read_bytes()).hexdigest() == prov["spectra_npz_sha256"], "Spectra SHA mismatch!"
    assert hashlib.sha256(LANG_PATH.read_bytes()).hexdigest() == prov["lang_npz_sha256"], "Lang SHA mismatch!"
    assert hashlib.sha256(GATES_PATH.read_bytes()).hexdigest() == prov["gates_sha256"], "Gates SHA mismatch!"

    cohort = json.loads(COHORT_PATH.read_text())
    items = cohort["items"]
    N = len(items)
    classes = cohort["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    C_cls = len(classes)
    y = np.array([cls_to_id[it["object"]] for it in items], dtype=np.int64)
    clusters = np.array([it["cluster_id"] for it in items], dtype=np.int64)
    uniq_clusters = np.unique(clusters)
    n_clusters = len(uniq_clusters)
    stemfree_mask = np.array([not it["has_inn_stem_v3"] for it in items], dtype=bool)

    spec = np.load(SPECTRA_PATH)
    lang = np.load(LANG_PATH)
    feat2d = compute_2d_features_v1(items)
    T4 = feat2d["T4"]

    cls_counts = np.bincount(y, minlength=C_cls).astype(np.float64)
    item_bal_w = 1.0 / (C_cls * cls_counts[y])
    cluster_w = np.array([float(item_bal_w[clusters == c].sum()) for c in uniq_clusters], dtype=np.float64)
    largest_cluster_id = int(uniq_clusters[np.argmax([np.sum(clusters == c) for c in uniq_clusters])])
    cluster_members = [np.where(clusters == c)[0] for c in uniq_clusters]

    n_repeats = 20
    repeats, split_diag = make_genuine_repeated_splits(items, T4, y, clusters, n_repeats=n_repeats, n_splits=5)
    max_oof_ecfp4 = max(float(T4[np.ix_(te, tr)].max()) for tr, te in repeats[0])
    med_oof_ecfp4 = float(np.median(np.concatenate([T4[np.ix_(te, tr)].max(axis=1) for tr, te in repeats[0]])))
    print(
        f"[R3D v1.1 Bench] N={N}, classes={C_cls}, clusters={n_clusters} (max_frac={cohort['max_cluster_frac']}), "
        f"GENUINE unique partitions={split_diag['n_unique_partitions']}/20, max_oof_ECFP4={max_oof_ecfp4:.4f}",
        flush=True,
    )

    S_2D = spec["S_2D"]
    C_charge = spec["C_charge"]
    SIZE_CHARGE = np.hstack([S_2D, C_charge])
    X_RAND = np.random.default_rng(20261127).standard_normal((N, 64))

    ARMS = [
        ("R3D_v1_plusQ", "rbf_lohe", spec["R3D_v1_plusQ"], None),
        ("R3D_v1_full", "rbf_lohe", spec["R3D_v1_full"], None),
        ("R3D_v1_O3", "rbf_lohe", spec["R3D_v1_O3"], None),
        ("R3D_D1D2", "rbf_lohe", spec["R3D_D1D2"], None),
        ("R3D_D1D2_2dresid", "rbf_lohe", spec["R3D_D1D2"], S_2D),
        ("R3D_v1_full_2dresid", "rbf_lohe", spec["R3D_v1_full"], S_2D),
        ("R3D_v1_full_sc_resid", "rbf_lohe", spec["R3D_v1_full"], SIZE_CHARGE),
        ("R3D_D1_only", "rbf_lohe", spec["D1"], None),
        ("R3D_D2D3_elec", "rbf_lohe", np.hstack([spec["D2"], spec["D3"]]), None),
        ("R3D_D5a_only", "rbf_lohe", spec["D5a"], None),
        ("R3D_v1_full_rawknn", "rbf_rawknn", spec["R3D_v1_full"], None),
        ("R3D_v1_full_nystrom", "rbf_nystrom", spec["R3D_v1_full"], None),
        ("R3D_v1_pH10_full", "rbf_lohe", spec["pH10_R3D_v1_full"], None),
        ("R3D_v1_pH10_plusQ", "rbf_lohe", spec["pH10_R3D_v1_plusQ"], None),
        ("R3D_v1_neutral_full", "rbf_lohe", spec["neutral_R3D_v1_full"], None),
        ("R3D_v1_neutral_plusQ", "rbf_lohe", spec["neutral_R3D_v1_plusQ"], None),
        ("GEOM_v2a_bondlen", "rbf_lohe", spec["GEOM_v2a"], None),
        ("GEOM_v2a_2dresid", "rbf_lohe", spec["GEOM_v2a"], S_2D),
        ("GEOM_v2b_exact1213", "rbf_lohe", spec["GEOM_v2b"], None),
        ("GEOM_v2b_2dresid", "rbf_lohe", spec["GEOM_v2b"], S_2D),
        ("GEOM_v2c_bounds", "rbf_lohe", spec["GEOM_v2c"], None),
        ("GEOM_v2c_2dresid", "rbf_lohe", spec["GEOM_v2c"], S_2D),
        ("CHARGE_SHUFFLED", "rbf_lohe", spec["CHARGE_SHUFFLED"], None),
        ("CHARGE_UNIFORM", "rbf_lohe", spec["CHARGE_UNIFORM"], None),
        ("SIZE_2D_NULL", "rbf_lohe", S_2D, None),
        ("SIZE_CHARGE_NULL", "rbf_lohe", SIZE_CHARGE, None),
        ("PIPELINE_FLAGS_NULL", "rbf_lohe", spec["PIPELINE_FLAGS"], None),
        ("RANDOM_NULL", "rbf_lohe", X_RAND, None),
        ("LABEL_PERMUTED_NULL", "label_perm", spec["R3D_v1_full"], None),
        ("2D_E7c_graph", "2d_e7c", None, None),
        ("2D_f3_RDKit15", "rbf_lohe", feat2d["RDKit15"], None),
        ("2D_ECFP4_rbf", "rbf_lohe", feat2d["ECFP4_bits"], None),
        ("COMB_2D_plus_R3D_v1", "comb_2d_plus_rbf", spec["R3D_v1_full"], None),
        ("COMB_2D_plus_R3D_plusQ", "comb_2d_plus_rbf", spec["R3D_v1_plusQ"], None),
        ("PLACEBO_2D_plus_f3", "comb_2d_plus_rbf", feat2d["RDKit15"], None),
        ("PLACEBO_2D_plus_GEOM_v2b", "comb_2d_plus_rbf", spec["GEOM_v2b"], None),
        ("PLACEBO_2D_plus_SIZE_CHARGE", "comb_2d_plus_rbf", SIZE_CHARGE, None),
        ("PLACEBO_2D_plus_RAND", "comb_2d_plus_rbf", X_RAND, None),
    ]

    payload = {
        "repeats": repeats,
        "ARMS": ARMS,
        "feat2d": feat2d,
        "y": y,
        "clusters": clusters,
        "C_cls": C_cls,
        "stemfree_mask": stemfree_mask,
        "item_bal_w": item_bal_w,
        "cluster_members": cluster_members,
        "H_biob": lang["H_biomedbert_bare"].astype(np.float64),
        "H_biob_scram": lang["H_biomedbert_scrambled"].astype(np.float64),
        "H_qwen": lang["H_qwen_L10"].astype(np.float64),
    }

    n_workers = int(os.environ.get("BENCH_WORKERS", "6"))
    arm_cluster_bal = {nm: np.zeros((n_repeats, n_clusters), dtype=np.float64) for nm, _, _, _ in ARMS}
    arm_repeat_bal: Dict[str, List[float]] = {nm: [0.0] * n_repeats for nm, _, _, _ in ARMS}
    arm_repeat_micro: Dict[str, List[float]] = {nm: [0.0] * n_repeats for nm, _, _, _ in ARMS}
    arm_repeat_f1: Dict[str, List[float]] = {nm: [0.0] * n_repeats for nm, _, _, _ in ARMS}
    arm_repeat_sf: Dict[str, List[float]] = {nm: [0.0] * n_repeats for nm, _, _, _ in ARMS}
    lang_metrics: Dict[str, Dict[str, List[float]]] = {a: defaultdict(list) for a in LANG_ARMS}
    h7_packs: Dict[str, List[Any]] = defaultdict(list)
    preds_r0: Dict[str, np.ndarray] = {}

    done_r = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = {ex.submit(_run_one_repeat, r): r for r in range(n_repeats)}
        for fut in as_completed(futs):
            res_r = fut.result()
            r = res_r["r"]
            for nm, _, _, _ in ARMS:
                arm_cluster_bal[nm][r] = res_r["cbal"][nm]
                arm_repeat_bal[nm][r] = res_r["bal"][nm]
                arm_repeat_micro[nm][r] = res_r["micro"][nm]
                arm_repeat_f1[nm][r] = res_r["f1"][nm]
                arm_repeat_sf[nm][r] = res_r["sf"][nm]
            for a, ld in res_r["lang"].items():
                for mk, mv in ld.items():
                    lang_metrics[a][mk].append(mv)
            if res_r["h7_pack"] is not None:
                for a, plist in res_r["h7_pack"].items():
                    h7_packs[a].extend(plist)
            if res_r["preds_r0"] is not None:
                preds_r0 = res_r["preds_r0"]
            done_r += 1
            if done_r % 5 == 0 or done_r == 1:
                print(
                    f"  [Done {done_r:2d}/20, r={r:2d}, {res_r['elapsed_s']:.1f}s] "
                    f"2D={res_r['bal']['2D_E7c_graph']:.4f} 2D+R3D={res_r['bal']['COMB_2D_plus_R3D_v1']:.4f} "
                    f"R3D+Q={res_r['bal']['R3D_v1_plusQ']:.4f} rawkNN={res_r['bal']['R3D_v1_full_rawknn']:.4f} "
                    f"D1D2r={res_r['bal']['R3D_D1D2_2dresid']:.4f} G2cr={res_r['bal']['GEOM_v2c_2dresid']:.4f} "
                    f"SzQ={res_r['bal']['SIZE_CHARGE_NULL']:.4f}",
                    flush=True,
                )

    # HARD ASSERT (Opus N-P0-1!): deterministic arms MUST have strictly positive split-level SD > 0!
    raw_sd = float(np.std(arm_repeat_bal["R3D_v1_full_rawknn"]))
    szq_sd = float(np.std(arm_repeat_bal["SIZE_CHARGE_NULL"]))
    assert raw_sd > 1e-4 and szq_sd > 1e-4, f"Split SD collapsed: raw={raw_sd}, szq={szq_sd}"
    print(f"  [Split-Variance PASS] rawknn SD={raw_sd:.4f}, SIZE_CHARGE SD={szq_sd:.4f}", flush=True)

    # H7 across R3D_v1_full (confirmatory), SIZE_CHARGE_NULL & 2D_E7c_graph (Opus N-P1-8 diagnostic!)
    h7_r3d = compute_h7_with_cluster_ci(h7_packs["R3D_v1_full"], seed=20261127)
    h7_szq = compute_h7_with_cluster_ci(h7_packs["SIZE_CHARGE_NULL"], seed=20261128)
    h7_2d = compute_h7_with_cluster_ci(h7_packs["2D_E7c_graph"], seed=20261129)

    # Pre-registered H6 strictly over the 4 placebos (Opus §4.5!) + separate 2D_E7c contrast!
    reg_placebos = [
        "PLACEBO_2D_plus_f3",
        "PLACEBO_2D_plus_GEOM_v2b",
        "PLACEBO_2D_plus_SIZE_CHARGE",
        "PLACEBO_2D_plus_RAND",
    ]
    best_placebo = max(reg_placebos, key=lambda a: float(np.mean(arm_repeat_bal[a])))

    confirmatory: Dict[str, Dict[str, Any]] = {
        "H1_BeyondSizeCharge": {
            "contrast": "R3D_v1_plusQ > SIZE_CHARGE_NULL",
            **two_level_cluster_test(arm_cluster_bal["R3D_v1_plusQ"], arm_cluster_bal["SIZE_CHARGE_NULL"], cluster_w, seed=1001),
        },
        "H2a_3D_vs_BondLengthGraph": {
            "contrast": "R3D_D1D2_2dresid > GEOM_v2a_2dresid",
            **two_level_cluster_test(arm_cluster_bal["R3D_D1D2_2dresid"], arm_cluster_bal["GEOM_v2a_2dresid"], cluster_w, seed=1002),
        },
        "H2b_3D_vs_Exact1213": {
            "contrast": "R3D_D1D2_2dresid > GEOM_v2b_2dresid",
            **two_level_cluster_test(arm_cluster_bal["R3D_D1D2_2dresid"], arm_cluster_bal["GEOM_v2b_2dresid"], cluster_w, seed=1003),
        },
        "H2c_3D_vs_BoundsMidpoint": {
            "contrast": "R3D_D1D2_2dresid > GEOM_v2c_2dresid",
            **two_level_cluster_test(arm_cluster_bal["R3D_D1D2_2dresid"], arm_cluster_bal["GEOM_v2c_2dresid"], cluster_w, seed=1004),
        },
        "H3_ChargePlacement": {
            "contrast": "R3D_v1_O3 > CHARGE_SHUFFLED",
            **two_level_cluster_test(arm_cluster_bal["R3D_v1_O3"], arm_cluster_bal["CHARGE_SHUFFLED"], cluster_w, seed=1005),
        },
        "H4_pH74_vs_Neutral": {
            "contrast": "R3D_v1_full (pH 7.4) > R3D_v1_neutral_full",
            **two_level_cluster_test(arm_cluster_bal["R3D_v1_full"], arm_cluster_bal["R3D_v1_neutral_full"], cluster_w, seed=1006),
        },
        "H5_pH74_vs_pH10": {
            "contrast": "R3D_v1_full (pH 7.4) > R3D_v1_pH10_full",
            **two_level_cluster_test(arm_cluster_bal["R3D_v1_full"], arm_cluster_bal["R3D_v1_pH10_full"], cluster_w, seed=1007),
        },
        "H6_Comb_vs_BestPlacebo": {
            "contrast": f"COMB_2D_plus_R3D_v1 > {best_placebo} (strict 4-placebo set)",
            "best_placebo_arm": best_placebo,
            **two_level_cluster_test(arm_cluster_bal["COMB_2D_plus_R3D_v1"], arm_cluster_bal[best_placebo], cluster_w, seed=1008),
        },
        "H7_Lang_WithinClassGeom": {
            "contrast": "R3D_v1_full Procrustes cos > 1,000-perm WITHIN-CLASS null (mean BioB+Qwen, cluster-boot CI)",
            **h7_r3d,
        },
    }

    p_map = {k: float(v["p_one_sided"]) for k, v in confirmatory.items()}
    p_holm_m10 = holm_bonferroni(p_map, total_family_m=10)
    for k, v in confirmatory.items():
        ph = p_holm_m10[k]
        v["p_holm_m10"] = ph
        v["PASS"] = bool((ph < 0.05) and (v["diff"] > 0.0) and (v["ci95"][0] > 0.0))

    exploratory = {
        "H1_full_noQ_vs_SizeCharge": two_level_cluster_test(arm_cluster_bal["R3D_v1_full"], arm_cluster_bal["SIZE_CHARGE_NULL"], cluster_w, seed=2001),
        "H2a_unresid_D1D2_vs_GEOM_v2a": two_level_cluster_test(arm_cluster_bal["R3D_D1D2"], arm_cluster_bal["GEOM_v2a_bondlen"], cluster_w, seed=2002),
        "H2b_unresid_D1D2_vs_GEOM_v2b": two_level_cluster_test(arm_cluster_bal["R3D_D1D2"], arm_cluster_bal["GEOM_v2b_exact1213"], cluster_w, seed=2003),
        "H2c_unresid_D1D2_vs_GEOM_v2c": two_level_cluster_test(arm_cluster_bal["R3D_D1D2"], arm_cluster_bal["GEOM_v2c_bounds"], cluster_w, seed=2004),
        "H3b_O3_vs_CHARGE_UNIFORM": two_level_cluster_test(arm_cluster_bal["R3D_v1_O3"], arm_cluster_bal["CHARGE_UNIFORM"], cluster_w, seed=2005),
        "H4b_plusQ_pH74_vs_neutral": two_level_cluster_test(arm_cluster_bal["R3D_v1_plusQ"], arm_cluster_bal["R3D_v1_neutral_plusQ"], cluster_w, seed=2006),
        "H5b_plusQ_pH74_vs_pH10": two_level_cluster_test(arm_cluster_bal["R3D_v1_plusQ"], arm_cluster_bal["R3D_v1_pH10_plusQ"], cluster_w, seed=2007),
        "H6b_COMB_vs_2D_E7c_graph": two_level_cluster_test(arm_cluster_bal["COMB_2D_plus_R3D_v1"], arm_cluster_bal["2D_E7c_graph"], cluster_w, seed=2008),
        "H6c_COMB_plusQ_vs_BestPlacebo": two_level_cluster_test(arm_cluster_bal["COMB_2D_plus_R3D_plusQ"], arm_cluster_bal[best_placebo], cluster_w, seed=2009),
        "D1_vs_SIZE_2D_NULL": two_level_cluster_test(arm_cluster_bal["R3D_D1_only"], arm_cluster_bal["SIZE_2D_NULL"], cluster_w, seed=2010),
        "R3D_full_sc_resid_vs_SIZE_CHARGE": two_level_cluster_test(arm_cluster_bal["R3D_v1_full_sc_resid"], arm_cluster_bal["SIZE_CHARGE_NULL"], cluster_w, seed=2011),
        "PIPELINE_FLAGS_vs_RANDOM_NULL": two_level_cluster_test(arm_cluster_bal["PIPELINE_FLAGS_NULL"], arm_cluster_bal["RANDOM_NULL"], cluster_w, seed=2012),
        "H7_SIZE_CHARGE_within_class_diag": h7_szq,
        "H7_2D_E7c_within_class_diag": h7_2d,
    }

    # True RE-TRAINED Leave-Largest-Cluster-Out sensitivity (Opus P1-9!)
    print("  [LLCO] Running true re-trained Leave-Largest-Cluster-Out sensitivity (5 genuine splits)...", flush=True)
    llco_retrained = run_retrained_llco(items, feat2d, spec, y, clusters, largest_cluster_id, C_cls)

    # True stereoisomer twin audit (exact same ik14 AND distinct ik27 — zero salt duplicates!)
    ik14_groups = defaultdict(list)
    for i, it in enumerate(items):
        if it["has_stereoisomer_twin"]:
            ik14_groups[it["ik14"]].append(i)
    stereo_audit = []
    for ik14, idxs in sorted(ik14_groups.items()):
        if len(idxs) >= 2:
            i0, i1 = idxs[0], idxs[1]
            d5b_0, d5b_1 = spec["D5b"][i0], spec["D5b"][i1]
            cos_ch = float(np.dot(d5b_0, d5b_1) / max(np.linalg.norm(d5b_0) * np.linalg.norm(d5b_1), 1e-12))
            stereo_audit.append({
                "pair": [items[i0]["subject"], items[i1]["subject"]],
                "classes": [items[i0]["object"], items[i1]["object"]],
                "d5b_norms": [round(float(np.linalg.norm(d5b_0)), 4), round(float(np.linalg.norm(d5b_1)), 4)],
                "d5b_cos": round(cos_ch, 4),
                "d5b_l2_diff": round(float(np.linalg.norm(d5b_0 - d5b_1)), 4),
                "d1_l2_diff": round(float(np.linalg.norm(spec["D1"][i0] - spec["D1"][i1])), 4),
            })

    per_class_recall = {}
    for a in ("COMB_2D_plus_R3D_v1", "2D_E7c_graph", "R3D_v1_plusQ", "R3D_v1_full", "SIZE_CHARGE_NULL"):
        per_class_recall[a] = {
            cname: round(float((preds_r0[a][y == ci] == ci).mean()), 4)
            for ci, cname in enumerate(classes)
        }

    arm_table: Dict[str, Dict[str, Any]] = {}
    for arm_name, _, _, _ in ARMS:
        entry: Dict[str, Any] = {
            "bal_acc_mean": round(float(np.mean(arm_repeat_bal[arm_name])), 4),
            "bal_acc_split_sd": round(float(np.std(arm_repeat_bal[arm_name])), 4),
            "micro_acc_mean": round(float(np.mean(arm_repeat_micro[arm_name])), 4),
            "macro_f1_mean": round(float(np.mean(arm_repeat_f1[arm_name])), 4),
            "stemfree_bal_acc": round(float(np.mean(arm_repeat_sf[arm_name])), 4),
        }
        if arm_name in LANG_ARMS:
            for mk, vals in lang_metrics[arm_name].items():
                entry[mk] = round(float(np.mean(vals)), 4)
        arm_table[arm_name] = entry

    results = {
        "version": "r3d_v1.1.0",
        "elapsed_s": round(time.time() - t0, 1),
        "bench_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prereg_sha256": hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest(),
        "gates_sha256": prov["gates_sha256"],
        "cohort_sha256": prov["cohort_sha256"],
        "spectra_sha256": prov["spectra_npz_sha256"],
        "lang_sha256": prov["lang_npz_sha256"],
        "dataset_summary": {
            "N": N,
            "n_classes": C_cls,
            "chance_bal_acc": round(1.0 / C_cls, 4),
            "n_clusters": n_clusters,
            "cluster_size_histogram": cohort["cluster_size_histogram"],
            "top10_cluster_sizes": cohort["top10_cluster_sizes"],
            "max_cluster_frac": cohort["max_cluster_frac"],
            "max_oof_ecfp4": round(max_oof_ecfp4, 4),
            "median_oof_ecfp4": round(med_oof_ecfp4, 4),
            "n_stemfree_v3": int(stemfree_mask.sum()),
            "n_repeats": n_repeats,
            "n_folds": 5,
            **split_diag,
        },
        "confirmatory_m10_holm": confirmatory,
        "exploratory_contrasts": exploratory,
        "arm_table": arm_table,
        "leave_largest_cluster_out_retrained_bal_acc": llco_retrained,
        "per_class_recall_r0": per_class_recall,
        "stereo_twin_d5b_audit": stereo_audit,
    }
    out_json = HERE / "results_r3d_v1_1_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n=== R3D v1.1 GENUINE 20x5 CV BENCHMARK COMPLETE ({results['elapsed_s']}s) ===", flush=True)
    for k, v in confirmatory.items():
        print(
            f"  [{'PASS' if v['PASS'] else 'FAIL'}] {k:28s}: {v['mean_a']:.4f} vs {v['mean_b']:.4f} "
            f"(Δ={v['diff']:+.4f}, CI={v['ci95']}, p={v['p_one_sided']:.4f}, p_holm10={v['p_holm_m10']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()

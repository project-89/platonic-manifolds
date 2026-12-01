#!/usr/bin/env python3
"""
Build Frozen Zero-NN Bundle for Live 5-LLM E7c-3D Causal Steering (Opus G6)
===========================================================================
Creates a single strict cluster-disjoint train / val / test split of our
N=1,045 R3D v1 FDA drug cohort (ZERO shared InChIKey-14, ZERO shared multi-ring
Bemis-Murcko scaffolds, max test->train ECFP4 < 0.40!), builds ALL strictly
inductive Zero-NN Nematic Lohe manifolds (fit on train ONLY!), and builds
collision-free cross-class deranged (base, donor) steering pairs for both val
and test (including STEMFREE_v3 co-primary!).

Outputs:
  cache/e7c_3d_gpu_bundle.npz   (~2 MB, uploadable to Colab G4 in 1s)
  cache/e7c_3d_gpu_meta.json    (split, pairs, class list, exact SHA-256 locks)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "zero_nn_platonic_plm"))

import build_e6_v4_manifolds as bv4
from bench_r3d_v1 import (
    build_sym_loo_blocks,
    compute_2d_features_v1,
    kernel_2d_e7c_train_only,
    rbf_kernel_train_only,
)

CACHE_DIR = HERE / "cache"
COHORT_PATH = CACHE_DIR / "r3d_v1_cohort_dataset.json"
SPECTRA_PATH = CACHE_DIR / "r3d_v1_spectra.npz"


def build_deranged_pairs(
    items: List[Dict[str, Any]],
    indices: np.ndarray,
    seed: int = 20261127,
) -> List[Tuple[int, int]]:
    """Every item in `indices` serves once as donor paired with a different-class base in `indices`."""
    rng = np.random.default_rng(seed)
    idx_list = [int(i) for i in indices]
    pairs: List[Tuple[int, int]] = []
    by_cls = defaultdict(list)
    for i in idx_list:
        by_cls[items[i]["object"]].append(i)
    for donor in idx_list:
        d_cls = items[donor]["object"]
        d_cl = items[donor]["cluster_id"]
        # Pick base strictly from a different class AND different cluster!
        cands = [b for b in idx_list if items[b]["object"] != d_cls and items[b]["cluster_id"] != d_cl]
        base = int(rng.choice(cands))
        pairs.append((base, donor))
    return pairs


def main() -> None:
    cohort = json.loads(COHORT_PATH.read_text())
    items = cohort["items"]
    N = len(items)
    classes = cohort["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_id[it["object"]] for it in items], dtype=np.int64)
    clusters = np.array([it["cluster_id"] for it in items], dtype=np.int64)

    spec = np.load(SPECTRA_PATH)
    feat2d = compute_2d_features_v1(items)
    T4 = feat2d["T4"]

    # Deterministic 5-fold StratifiedGroupKFold: folds 0,1,2 -> train (~60%), fold 3 -> val (~20%), fold 4 -> test (~20%)!
    rng = np.random.default_rng(20261127)
    perm = rng.permutation(N)
    sgkf = StratifiedGroupKFold(n_splits=5)
    fold_te = [np.sort(perm[te]) for _, te in sgkf.split(perm, y[perm], clusters[perm])]
    tr_idx = np.sort(np.concatenate([fold_te[0], fold_te[1], fold_te[2]]))
    va_idx = fold_te[3]
    te_idx = fold_te[4]
    ev_idx = np.concatenate([va_idx, te_idx])

    # HARD NOVEL-SCAFFOLD LEAK ASSERTS!
    assert len(set(clusters[tr_idx]) & set(clusters[va_idx])) == 0
    assert len(set(clusters[tr_idx]) & set(clusters[te_idx])) == 0
    assert len(set(clusters[va_idx]) & set(clusters[te_idx])) == 0
    assert len({items[i]["ik14"] for i in tr_idx} & {items[i]["ik14"] for i in te_idx}) == 0
    tr_bm2 = {items[i]["bm_scaffold"] for i in tr_idx if items[i]["bm_scaffold_n_rings"] >= 2}
    te_bm2 = {items[i]["bm_scaffold"] for i in te_idx if items[i]["bm_scaffold_n_rings"] >= 2}
    assert len(tr_bm2 & te_bm2) == 0
    max_t_te = float(T4[np.ix_(te_idx, tr_idx)].max())
    assert max_t_te < 0.40, f"ECFP4 leak: {max_t_te}"

    # Build strictly train-only inductive Zero-NN Nematic Lohe (D=96, gamma=10) for ALL G6 arms!
    K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d, tr_idx, ev_idx)
    SIZE_CHARGE = np.hstack([spec["S_2D"], spec["C_charge"]])
    X_RAND = np.random.default_rng(20261127).standard_normal((N, 64))

    def _fit_lohe(K_tt: np.ndarray, K_et: np.ndarray, seed: int = 42) -> np.ndarray:
        Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
        Z_cat, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=96, gamma_nem=10.0, seed=seed)
        Z_full = np.zeros((N, 96), dtype=np.float32)
        Z_full[tr_idx] = Z_cat[: len(tr_idx)]
        Z_full[ev_idx] = Z_cat[len(tr_idx) :]
        return Z_full

    def _rbf_arm(X: np.ndarray) -> np.ndarray:
        K_tt, K_et = rbf_kernel_train_only(X[tr_idx], X[ev_idx], zscore=True)
        return _fit_lohe(K_tt, K_et)

    def _comb_arm(X: np.ndarray) -> np.ndarray:
        Kr_tt, Kr_et = rbf_kernel_train_only(X[tr_idx], X[ev_idx], zscore=True)
        return _fit_lohe(0.5 * K2_tt + 0.5 * Kr_tt, 0.5 * K2_et + 0.5 * Kr_et)

    Z_2d = _fit_lohe(K2_tt, K2_et)
    Z_r3d_full = _rbf_arm(spec["R3D_v1_full"])
    Z_r3d_plusQ = _rbf_arm(spec["R3D_v1_plusQ"])
    Z_comb_r3d = _comb_arm(spec["R3D_v1_full"])
    Z_comb_r3d_plusQ = _comb_arm(spec["R3D_v1_plusQ"])
    Z_comb_geom2b = _comb_arm(spec["GEOM_v2b"])
    Z_comb_f3 = _comb_arm(feat2d["RDKit15"])
    Z_geom2b = _rbf_arm(spec["GEOM_v2b"])
    Z_size_charge = _rbf_arm(SIZE_CHARGE)
    Z_rand = np.random.default_rng(99991).standard_normal((N, 96)).astype(np.float32)
    Z_rand /= np.maximum(np.linalg.norm(Z_rand, axis=1, keepdims=True), 1e-12)

    # Within-class shuffled R3D vector control on eval items (Opus G6!)
    rng_wc = np.random.default_rng(77777)
    Z_r3d_wc_shuf = Z_r3d_full.copy()
    for sp_idx in (va_idx, te_idx):
        for c_id in range(len(classes)):
            locs = sp_idx[y[sp_idx] == c_id]
            if len(locs) > 1:
                perm_l = rng_wc.permutation(locs)
                if np.array_equal(perm_l, locs):
                    perm_l = np.roll(locs, 1)
                Z_r3d_wc_shuf[locs] = Z_r3d_full[perm_l]

    va_pairs = build_deranged_pairs(items, va_idx, seed=20261127)
    te_pairs = build_deranged_pairs(items, te_idx, seed=20261128)
    te_sf_mask = [not items[d]["has_inn_stem_v3"] for _, d in te_pairs]

    npz_out = CACHE_DIR / "e7c_3d_gpu_bundle.npz"
    np.savez_compressed(
        npz_out,
        Z_COMB_2D_plus_R3D=Z_comb_r3d,
        Z_COMB_2D_plus_R3D_plusQ=Z_comb_r3d_plusQ,
        Z_2D_only=Z_2d,
        Z_R3D_v1_full=Z_r3d_full,
        Z_R3D_v1_plusQ=Z_r3d_plusQ,
        Z_COMB_2D_plus_GEOM_v2b=Z_comb_geom2b,
        Z_COMB_2D_plus_f3=Z_comb_f3,
        Z_GEOM_v2b_only=Z_geom2b,
        Z_SIZE_CHARGE_NULL=Z_size_charge,
        Z_R3D_within_class_shuf=Z_r3d_wc_shuf,
        Z_NORM_MATCHED_RANDOM=Z_rand,
    )

    meta_out = CACHE_DIR / "e7c_3d_gpu_meta.json"
    meta = {
        "version": "e7c_3d_gpu_v1.0.0",
        "bundle_sha256": hashlib.sha256(npz_out.read_bytes()).hexdigest(),
        "cohort_sha256": hashlib.sha256(COHORT_PATH.read_bytes()).hexdigest(),
        "spectra_sha256": hashlib.sha256(SPECTRA_PATH.read_bytes()).hexdigest(),
        "n_molecules": N,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "n_test_stemfree_v3": int(sum(te_sf_mask)),
        "max_test_to_train_ecfp4": round(max_t_te, 4),
        "classes": classes,
        "train_idx": tr_idx.tolist(),
        "val_idx": va_idx.tolist(),
        "test_idx": te_idx.tolist(),
        "val_pairs": [[a, b] for a, b in va_pairs],
        "test_pairs": [[a, b] for a, b in te_pairs],
        "items": [
            {
                "id": it["id"],
                "subject": it["subject"],
                "object": it["object"],
                "cluster_id": it["cluster_id"],
                "has_inn_stem_v3": it["has_inn_stem_v3"],
                "primary_prompt": it["primary_prompt"],
            }
            for it in items
        ],
    }
    meta_out.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[E7c-3D GPU Bundle] Ready: train={len(tr_idx)}, val={len(va_idx)}, "
        f"test={len(te_idx)} (STEMFREE_v3={sum(te_sf_mask)}, max_ECFP4={max_t_te:.4f}) -> {npz_out.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()

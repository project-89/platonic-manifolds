#!/usr/bin/env python3
"""
Build Frozen Zero-NN Bundle for Bug-Fixed Live 5-LLM E7c-3D Causal Steering (R3D v1.1)
======================================================================================
Creates a single strict cluster-disjoint train / val / test split of the clean,
deduplicated R3D v1.1 FDA drug cohort (N=1,011, 27 WHO ATC classes, 469 non-chaining
clusters; ZERO shared clusters, ZERO shared InChIKey-14, ZERO shared multi-ring
Bemis-Murcko scaffolds, max test->train ECFP4 < 0.40!), builds ALL strictly inductive
Zero-NN Nematic Lohe manifolds (fit on train ONLY!), and builds collision-free
cross-class deranged (base, donor) steering pairs for val and test (with STEMFREE_v3
co-primary flag).

Does NOT touch any archived v1.0 artifacts (`e7c_3d_gpu_bundle.npz` stays untouched!).

Outputs:
  cache/e7c_3d_v1_1_gpu_bundle.npz   (~4 MB, uploadable to Colab GPU in ~1s)
  cache/e7c_3d_v1_1_gpu_meta.json    (split, pairs, classes, full SHA-256 locks)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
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
COHORT_PATH = CACHE_DIR / "r3d_v1_1_cohort_dataset.json"
SPECTRA_PATH = CACHE_DIR / "r3d_v1_1_spectra.npz"
PROV_PATH = CACHE_DIR / "r3d_v1_1_provenance.json"
PREREG_PATH = HERE / "PREREGISTRATION_R3D_v1.md"
PRIMARY_TEMPLATE = "The pharmacological class of {} is"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_deranged_pairs(
    items: List[Dict[str, Any]],
    indices: np.ndarray,
    seed: int = 20261127,
) -> List[Tuple[int, int]]:
    """Every item in `indices` serves once as donor paired with a different-class, different-cluster base."""
    rng = np.random.default_rng(seed)
    idx_list = [int(i) for i in indices]
    pairs: List[Tuple[int, int]] = []
    for donor in idx_list:
        d_cls = items[donor]["object"]
        d_cl = items[donor]["cluster_id"]
        cands = [b for b in idx_list if items[b]["object"] != d_cls and items[b]["cluster_id"] != d_cl]
        assert len(cands) > 0, f"No valid base candidate for donor {donor}"
        base = int(rng.choice(cands))
        pairs.append((base, donor))
    return pairs


def within_class_shuffle_eval(
    Z: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Deranged within-class permutation on val & test splits (preserves exact class distribution!)."""
    rng = np.random.default_rng(seed)
    Z_shuf = Z.copy()
    for sp_idx in (va_idx, te_idx):
        for c_id in range(n_classes):
            locs = sp_idx[y[sp_idx] == c_id]
            if len(locs) > 1:
                perm_l = rng.permutation(locs)
                if np.array_equal(perm_l, locs):
                    perm_l = np.roll(locs, 1)
                Z_shuf[locs] = Z[perm_l]
    return Z_shuf


def main() -> None:
    cohort = json.loads(COHORT_PATH.read_text())
    prov = json.loads(PROV_PATH.read_text())
    items = cohort["items"]
    N = len(items)
    classes = cohort["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_id[it["object"]] for it in items], dtype=np.int64)
    clusters = np.array([it["cluster_id"] for it in items], dtype=np.int64)

    # Verify template consistency on all 1,011 items before bundling!
    for it in items:
        expected = PRIMARY_TEMPLATE.format(it["subject"])
        assert it["primary_prompt"] == expected, (
            f"Prompt template mismatch for id={it['id']}: {it['primary_prompt']!r} != {expected!r}"
        )

    spec = np.load(SPECTRA_PATH)
    feat2d = compute_2d_features_v1(items)
    T4 = feat2d["T4"]

    # Deterministic genuine shuffled StratifiedGroupKFold: folds 0,1,2 -> train (~60%), 3 -> val (~20%), 4 -> test (~20%)
    idx_all = np.arange(N)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261127)
    fold_te = [np.sort(te) for _, te in sgkf.split(idx_all, y, clusters)]
    tr_idx = np.sort(np.concatenate([fold_te[0], fold_te[1], fold_te[2]]))
    va_idx = fold_te[3]
    te_idx = fold_te[4]
    ev_idx = np.concatenate([va_idx, te_idx])

    # HARD NOVEL-SCAFFOLD LEAK ASSERTS!
    assert len(set(clusters[tr_idx]) & set(clusters[va_idx])) == 0, "Train/val cluster leak!"
    assert len(set(clusters[tr_idx]) & set(clusters[te_idx])) == 0, "Train/test cluster leak!"
    assert len(set(clusters[va_idx]) & set(clusters[te_idx])) == 0, "Val/test cluster leak!"
    assert len({items[i]["ik14"] for i in tr_idx} & {items[i]["ik14"] for i in te_idx}) == 0, "Train/test ik14 leak!"
    assert len({items[i]["ik14"] for i in tr_idx} & {items[i]["ik14"] for i in va_idx}) == 0, "Train/val ik14 leak!"
    tr_bm2 = {items[i]["bm_scaffold"] for i in tr_idx if items[i]["bm_scaffold_n_rings"] >= 2}
    va_bm2 = {items[i]["bm_scaffold"] for i in va_idx if items[i]["bm_scaffold_n_rings"] >= 2}
    te_bm2 = {items[i]["bm_scaffold"] for i in te_idx if items[i]["bm_scaffold_n_rings"] >= 2}
    assert len(tr_bm2 & te_bm2) == 0, "Train/test multi-ring BM scaffold leak!"
    assert len(tr_bm2 & va_bm2) == 0, "Train/val multi-ring BM scaffold leak!"
    max_t_te = float(T4[np.ix_(te_idx, tr_idx)].max())
    max_t_va = float(T4[np.ix_(va_idx, tr_idx)].max())
    assert max_t_te < 0.40, f"Test->Train ECFP4 leak: {max_t_te}"
    assert max_t_va < 0.40, f"Val->Train ECFP4 leak: {max_t_va}"
    assert len(np.unique(y[tr_idx])) == len(classes), "Train split missing a class!"

    # Build strictly train-only inductive Zero-NN Nematic Lohe (D=96, gamma=10, knn_k=25) for ALL arms!
    K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d, tr_idx, ev_idx)
    SIZE_CHARGE = np.hstack([spec["S_2D"], spec["C_charge"]])

    def _fit_lohe(K_tt: np.ndarray, K_et: np.ndarray, seed: int = 42) -> np.ndarray:
        Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
        Z_cat, _ = bv4.inductive_lohe_ncm_sym_loo(
            Kt_tt, np.vstack([Kt_tt, Kt_et]), D=96, gamma_nem=10.0, seed=seed
        )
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

    Z_r3d_wc_shuf = within_class_shuffle_eval(Z_r3d_full, y, len(classes), va_idx, te_idx, seed=77777)
    Z_2d_wc_shuf = within_class_shuffle_eval(Z_2d, y, len(classes), va_idx, te_idx, seed=77778)

    va_pairs = build_deranged_pairs(items, va_idx, seed=20261127)
    te_pairs = build_deranged_pairs(items, te_idx, seed=20261128)
    te_sf_mask = [not items[d]["has_inn_stem_v3"] for _, d in te_pairs]

    npz_out = CACHE_DIR / "e7c_3d_v1_1_gpu_bundle.npz"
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
        Z_2D_within_class_shuf=Z_2d_wc_shuf,
        Z_NORM_MATCHED_RANDOM=Z_rand,
    )

    # Verify provenance locks against on-disk v1.1 files
    cohort_sha = sha256_file(COHORT_PATH)
    spectra_sha = sha256_file(SPECTRA_PATH)
    assert cohort_sha == prov["cohort_sha256"], "Cohort SHA mismatch vs r3d_v1_1_provenance.json!"
    assert spectra_sha == prov["spectra_npz_sha256"], "Spectra SHA mismatch vs r3d_v1_1_provenance.json!"

    meta_out = CACHE_DIR / "e7c_3d_v1_1_gpu_meta.json"
    meta = {
        "version": "e7c_3d_v1_1_gpu_1.1.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).",
        "primary_template": PRIMARY_TEMPLATE,
        "bundle_sha256": sha256_file(npz_out),
        "cohort_sha256": cohort_sha,
        "spectra_sha256": spectra_sha,
        "prereg_sha256": sha256_file(PREREG_PATH),
        "r3d_v1_1_physics_sha256": prov["code_hashes"]["r3d_v1_1_physics_sha256"],
        "protonation_engine_v1_1_sha256": prov["code_hashes"]["protonation_engine_v1_1_sha256"],
        "prepare_script_sha256": sha256_file(Path(__file__).resolve()),
        "n_molecules": N,
        "n_classes": len(classes),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "n_val_classes": int(len(np.unique(y[va_idx]))),
        "n_test_classes": int(len(np.unique(y[te_idx]))),
        "n_test_stemfree_v3": int(sum(te_sf_mask)),
        "max_val_to_train_ecfp4": round(max_t_va, 4),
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
        f"[E7c-3D v1.1 GPU Bundle] Ready: N={N}, train={len(tr_idx)}, val={len(va_idx)} "
        f"({meta['n_val_classes']}/{len(classes)} cls, max_ECFP4={max_t_va:.4f}), "
        f"test={len(te_idx)} ({meta['n_test_classes']}/{len(classes)} cls, STEMFREE_v3={sum(te_sf_mask)}, "
        f"max_ECFP4={max_t_te:.4f}) -> {npz_out.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()

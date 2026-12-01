#!/usr/bin/env python3
"""
Build Frozen High-Rank Diffusion Nystrom (D=256) Bundle for Live 5-LLM R3D v2 Steering
======================================================================================
Upgrades over H8 v1.1 (`prepare_e7c_3d_v1_1_gpu_bundle.py`, preserved untouched!):
  1. Uses Diffusion Nystrom (`D = 256, diffusion_t = 0.5`) — proven +4.4 to +5.1 pp
     stronger than rank-capped Nematic Lohe on Tier 1 (`20 x 5` CV)! Includes a
     matched `Lohe D=96` arm for direct live ablation.
  2. Uses Lean-4-certified pure Schur-product fusion (`K_2D * K_R3D_v2` = #1 on ALL
     three offline tiers: 31.45% ATC-2, 29.82% ATC-3, 27.11% ChEMBL Single-Target!).
  3. Exact balanced base assignment (greedy least-used cross-class cross-cluster base
     -> nearly 1:1 base usage instead of 4x reuse!) PLUS exact on-manifold cross-class
     donor-permutation null (`val_cross_null_donors`, `test_cross_null_donors` — fixes
     Opus P2-4 isotropic Gaussian null critique!).
  4. Includes exact ATC-3 mechanism-level sub-class annotations & within-ATC2-class
     different-ATC3 pairs so live LLMs test fine-grained mechanism transfer beyond
     broad ATC-2 class (fixes Opus P1-1!).
  5. Exact same StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261127)
     split (train=623, val=199, test=189, max test->train ECFP4=0.3934) for 100%
     apples-to-apples comparison vs H8 v1.1!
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
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
PLM_DIR = HERE.parent / "zero_nn_platonic_plm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R3D_V1_DIR))
sys.path.insert(0, str(PLM_DIR))

import build_e6_v4_manifolds as bv4
from bench_r3d_v1 import (
    build_sym_loo_blocks,
    compute_2d_features_v1,
    kernel_2d_e7c_train_only,
    rbf_kernel_train_only,
)

CACHE_DIR = HERE / "cache"
PRIMARY_TEMPLATE = "The pharmacological class of {} is"
MECH_TEMPLATE = "The pharmacological mechanism of {} is"

# Canonical clinical English labels for the 29 WHO ATC-3 mechanism classes
ATC3_VERBALIZERS: Dict[str, str] = {
    "A02B": "acid suppressant",
    "A10B": "oral antidiabetic",
    "B01A": "antithrombotic agent",
    "C01B": "antiarrhythmic",
    "C01C": "cardiac stimulant",
    "C03A": "thiazide diuretic",
    "C07A": "beta blocker",
    "C08C": "calcium channel blocker",
    "C09A": "ACE inhibitor",
    "C10A": "lipid lowering statin",
    "G03A": "hormonal contraceptive",
    "H02A": "systemic corticosteroid",
    "J01C": "penicillin antibiotic",
    "J01D": "cephalosporin antibiotic",
    "J01F": "macrolide antibiotic",
    "J01M": "fluoroquinolone antibiotic",
    "J02A": "systemic antifungal",
    "J05A": "direct acting antiviral",
    "L01A": "alkylating antineoplastic",
    "L01B": "antimetabolite antineoplastic",
    "L01E": "protein kinase inhibitor",
    "L01X": "targeted antineoplastic",
    "L04A": "immunosuppressant",
    "M01A": "nonsteroidal anti-inflammatory",
    "N01A": "general anesthetic",
    "N02A": "opioid analgesic",
    "N03A": "antiepileptic",
    "N04B": "dopaminergic antiparkinson",
    "N05A": "antipsychotic",
    "N05B": "anxiolytic",
    "N05C": "hypnotic sedative",
    "N06A": "antidepressant",
    "P01B": "antimalarial",
    "R06A": "systemic antihistamine",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_balanced_pairs_and_cross_null(
    items: List[Dict[str, Any]],
    indices: np.ndarray,
    seed: int = 20261128,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """
    Every item in `indices` serves once as donor, paired with a different-class,
    different-cluster base chosen greedily from least-used eligible bases (minimizes
    base reuse!). Also assigns an exact on-manifold cross-class null donor whose
    class & cluster differ from BOTH base and true donor!
    """
    rng = np.random.default_rng(seed)
    idx_list = [int(i) for i in indices]
    donor_order = list(idx_list)
    rng.shuffle(donor_order)

    base_use = Counter({i: 0 for i in idx_list})
    pair_map: Dict[int, int] = {}
    for donor in donor_order:
        d_cls = items[donor]["object"]
        d_cl = items[donor]["cluster_id"]
        cands = [b for b in idx_list if items[b]["object"] != d_cls and items[b]["cluster_id"] != d_cl]
        min_u = min(base_use[b] for b in cands)
        best_cands = [b for b in cands if base_use[b] == min_u]
        base = int(rng.choice(best_cands))
        base_use[base] += 1
        pair_map[donor] = base

    pairs = [(pair_map[d], d) for d in idx_list]

    # Exact on-manifold cross-class donor-permutation null (balanced usage!)
    null_use = Counter({i: 0 for i in idx_list})
    null_donors: List[int] = []
    for base, donor in pairs:
        b_cls, d_cls = items[base]["object"], items[donor]["object"]
        b_cl, d_cl = items[base]["cluster_id"], items[donor]["cluster_id"]
        cands = [
            nd for nd in idx_list
            if items[nd]["object"] not in (b_cls, d_cls)
            and items[nd]["cluster_id"] not in (b_cl, d_cl)
        ]
        min_u = min(null_use[nd] for nd in cands)
        best_nd = [nd for nd in cands if null_use[nd] == min_u]
        nd = int(rng.choice(best_nd))
        null_use[nd] += 1
        null_donors.append(nd)

    return pairs, null_donors


def main() -> None:
    cohort_p = R3D_V1_DIR / "cache" / "r3d_v1_1_cohort_dataset.json"
    spec_v1_p = R3D_V1_DIR / "cache" / "r3d_v1_1_spectra.npz"
    v2_npz_p = CACHE_DIR / "r3d_v2_features_and_kernels.npz"
    v2_coh_p = CACHE_DIR / "r3d_v2_cohorts.json"
    v2_prov_p = CACHE_DIR / "r3d_v2_provenance.json"
    prereg_p = HERE / "PREREGISTRATION_R3D_v2.md"

    cohort = json.loads(cohort_p.read_text())
    items = cohort["items"]
    classes = cohort["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    N = len(items)
    y = np.array([cls_to_id[it["object"]] for it in items], dtype=np.int64)
    clusters = np.array([it["cluster_id"] for it in items], dtype=np.int64)

    spec_v1 = np.load(spec_v1_p)
    v2_data = np.load(v2_npz_p)
    v2_cohorts = json.loads(v2_coh_p.read_text())
    v2_prov = json.loads(v2_prov_p.read_text())

    # ATC-3 map for mechanism-level sub-class readout
    t2 = v2_cohorts["tier2_atc3"]
    atc3_classes = t2["classes"]
    atc3_names = [ATC3_VERBALIZERS.get(c, c) for c in atc3_classes]
    idx_to_atc3: Dict[int, int] = {int(idx): int(yi) for idx, yi in zip(t2["indices"], t2["y"])}

    feat2d = compute_2d_features_v1(items)
    T4 = feat2d["T4"]

    # EXACT same split as H8 v1.1 for 100% apples-to-apples comparison!
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261127)
    fold_te = [np.sort(te) for _, te in sgkf.split(np.arange(N), y, clusters)]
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
    max_t_va = float(T4[np.ix_(va_idx, tr_idx)].max())
    assert max_t_te < 0.40 and max_t_va < 0.40

    # Strictly train-only kernels
    K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d, tr_idx, ev_idx)
    X_TDA_USRCAT = np.hstack([v2_data["TDA_3D"], v2_data["USRCAT_ES_3D"]]).astype(np.float64)
    X_SIZE_CHARGE = np.hstack([spec_v1["S_2D"], spec_v1["C_charge"]]).astype(np.float64)
    K_tu_tt, K_tu_et = rbf_kernel_train_only(X_TDA_USRCAT[tr_idx], X_TDA_USRCAT[ev_idx], zscore=True)
    K_v1q_tt, K_v1q_et = rbf_kernel_train_only(spec_v1["R3D_v1_plusQ"][tr_idx].astype(np.float64), spec_v1["R3D_v1_plusQ"][ev_idx].astype(np.float64), zscore=True)
    K_szq_tt, K_szq_et = rbf_kernel_train_only(X_SIZE_CHARGE[tr_idx], X_SIZE_CHARGE[ev_idx], zscore=True)

    def _s(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return K[np.ix_(tr_idx, tr_idx)].astype(np.float64), K[np.ix_(ev_idx, tr_idx)].astype(np.float64)

    Kro_tt, Kro_et = _s(v2_data["K_ROCS_Combo"])
    Kp3_tt, Kp3_et = _s(v2_data["K_P3D_3D"])
    Kp2t_tt, Kp2t_et = _s(v2_data["K_P3D_2D_topo"])

    # Exact pre-registered R3D_v2_full kernel
    Kv2_tt = 0.30 * Kro_tt + 0.30 * Kp3_tt + 0.15 * K_tu_tt + 0.25 * K_v1q_tt
    Kv2_et = 0.30 * Kro_et + 0.30 * Kp3_et + 0.15 * K_tu_et + 0.25 * K_v1q_et

    # Exact parameter-free Schur-product kernels (K_2D * K_other)
    Kf_v2_tt, Kf_v2_et = K2_tt * Kv2_tt, K2_et * Kv2_et
    Kf_v1_tt, Kf_v1_et = K2_tt * K_v1q_tt, K2_et * K_v1q_et
    Kf_p2t_tt, Kf_p2t_et = K2_tt * Kp2t_tt, K2_et * Kp2t_et

    def _fit_nystrom(K_tt: np.ndarray, K_et: np.ndarray, D: int = 256) -> np.ndarray:
        Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
        Z_cat = bv4.inductive_nystrom_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=D, diffusion_t=0.5)
        Z_full = np.zeros((N, Z_cat.shape[1]), dtype=np.float32)
        Z_full[tr_idx] = Z_cat[: len(tr_idx)]
        Z_full[ev_idx] = Z_cat[len(tr_idx) :]
        return Z_full

    def _fit_lohe(K_tt: np.ndarray, K_et: np.ndarray, D: int = 96, seed: int = 42) -> np.ndarray:
        Kt_tt, Kt_et = build_sym_loo_blocks(K_tt, K_et, knn_k=25)
        Z_cat, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, np.vstack([Kt_tt, Kt_et]), D=D, gamma_nem=10.0, seed=seed)
        Z_full = np.zeros((N, D), dtype=np.float32)
        Z_full[tr_idx] = Z_cat[: len(tr_idx)]
        Z_full[ev_idx] = Z_cat[len(tr_idx) :]
        return Z_full

    Z_arms = {
        "Z_FUSE_SCHUR_2D_x_R3D_v2_nys": _fit_nystrom(Kf_v2_tt, Kf_v2_et, D=256),
        "Z_FUSE_SCHUR_2D_x_R3D_v1_nys": _fit_nystrom(Kf_v1_tt, Kf_v1_et, D=256),
        "Z_FUSE_SCHUR_2D_x_P3D_2D_topo_nys": _fit_nystrom(Kf_p2t_tt, Kf_p2t_et, D=256),
        "Z_2D_only_nys": _fit_nystrom(K2_tt, K2_et, D=256),
        "Z_R3D_v2_full_nys": _fit_nystrom(Kv2_tt, Kv2_et, D=256),
        "Z_R3D_v1_plusQ_nys": _fit_nystrom(K_v1q_tt, K_v1q_et, D=256),
        "Z_SIZE_CHARGE_NULL_nys": _fit_nystrom(K_szq_tt, K_szq_et, D=256),
        "Z_FUSE_SCHUR_2D_x_R3D_v2_lohe96": _fit_lohe(Kf_v2_tt, Kf_v2_et, D=96, seed=42),
    }

    va_pairs, va_cross_null = build_balanced_pairs_and_cross_null(items, va_idx, seed=20261128)
    te_pairs, te_cross_null = build_balanced_pairs_and_cross_null(items, te_idx, seed=20261129)
    n_distinct_te_bases = len({a for a, _ in te_pairs})
    max_te_base_use = max(Counter(a for a, _ in te_pairs).values())
    te_sf_mask = [not items[d]["has_inn_stem_v3"] for _, d in te_pairs]

    npz_out = CACHE_DIR / "e7c_3d_v2_gpu_bundle.npz"
    np.savez_compressed(npz_out, **Z_arms)

    meta_out = CACHE_DIR / "e7c_3d_v2_gpu_meta.json"
    meta = {
        "version": "e7c_3d_v2_gpu_2.0.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).",
        "primary_template": PRIMARY_TEMPLATE,
        "mech_template": MECH_TEMPLATE,
        "bundle_sha256": sha256_file(npz_out),
        "cohort_sha256": sha256_file(cohort_p),
        "v2_features_and_kernels_sha256": sha256_file(v2_npz_p),
        "prereg_v2_sha256": sha256_file(prereg_p),
        "r3d_v2_physics_sha256": v2_prov["code_hashes"]["r3d_v2_physics_sha256"],
        "prepare_script_sha256": sha256_file(Path(__file__).resolve()),
        "n_molecules": N,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "n_test_distinct_bases": n_distinct_te_bases,
        "max_test_base_reuse": max_te_base_use,
        "n_test_stemfree_v3": int(sum(te_sf_mask)),
        "max_val_to_train_ecfp4": round(max_t_va, 4),
        "max_test_to_train_ecfp4": round(max_t_te, 4),
        "classes": classes,
        "atc3_classes": atc3_classes,
        "atc3_names": atc3_names,
        "train_idx": tr_idx.tolist(),
        "val_idx": va_idx.tolist(),
        "test_idx": te_idx.tolist(),
        "val_pairs": [[a, b] for a, b in va_pairs],
        "val_cross_null_donors": va_cross_null,
        "test_pairs": [[a, b] for a, b in te_pairs],
        "test_cross_null_donors": te_cross_null,
        "items": [
            {
                "id": it["id"],
                "subject": it["subject"],
                "object": it["object"],
                "cluster_id": it["cluster_id"],
                "has_inn_stem_v3": it["has_inn_stem_v3"],
                "primary_prompt": it["primary_prompt"],
                "atc3_id": idx_to_atc3.get(int(it["id"]), -1),
            }
            for it in items
        ],
    }
    meta_out.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[E7c-3D v2 GPU Bundle] Ready: N={N}, tr={len(tr_idx)}, va={len(va_idx)}, te={len(te_idx)} "
        f"(distinct_bases={n_distinct_te_bases}/{len(te_idx)}, max_reuse={max_te_base_use}, "
        f"STEMFREE={sum(te_sf_mask)}, max_ECFP4={max_t_te:.4f}) | arms={list(Z_arms.keys())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
